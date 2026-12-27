"""Projected first-order non-negative matrix factorisation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import Any, Literal, Optional

import numpy as np
import torch
from tqdm.auto import trange

from .config import OptimizationConfig
from .evaluation import solve_coefficients_nnls
from .optim import (
    ScaledGradient,
    constrain_basis_,
    constrain_factors_,
    initialize_nmf,
    rescale_components_preserving_product,
)
from .regularizers import Regularizer


ProgressCallback = Callable[[int, "TopologicalNMF", dict[str, float]], None]


def _impute_masked_matrix(observed: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill unobserved entries using only observed row/column/global means."""
    row_sums = (observed * mask).sum(axis=1, keepdims=True)
    row_counts = mask.sum(axis=1, keepdims=True)
    row_means = np.divide(row_sums, row_counts, out=np.zeros_like(row_sums), where=row_counts > 0)
    col_sums = (observed * mask).sum(axis=0, keepdims=True)
    col_counts = mask.sum(axis=0, keepdims=True)
    col_means = np.divide(col_sums, col_counts, out=np.zeros_like(col_sums), where=col_counts > 0)
    total_count = float(mask.sum())
    global_mean = float((observed * mask).sum() / total_count) if total_count > 0.0 else 0.0
    fill = np.where(
        (row_means > 0) & (col_means > 0),
        0.5 * (row_means + col_means),
        np.where(row_means > 0, row_means, np.where(col_means > 0, col_means, global_mean)),
    )
    return np.where(mask > 0, observed, fill)


def _solve_masked_nnls(
    data: np.ndarray,
    mask: np.ndarray,
    basis: np.ndarray,
    *,
    initial_coefficients: np.ndarray | None = None,
) -> np.ndarray:
    """Solve per-sample NNLS using only observed entries where ``mask > 0``."""
    full_rows = np.all(mask == 1.0, axis=1)
    weights = np.zeros((len(data), len(basis)), dtype=float)
    if np.any(full_rows):
        init_full = None if initial_coefficients is None else initial_coefficients[full_rows]
        weights[full_rows] = solve_coefficients_nnls(
            data[full_rows], basis, initial_coefficients=init_full
        )
    for row_idx in np.flatnonzero(~full_rows):
        row_mask = mask[row_idx]
        obs = row_mask > 0.0
        if not np.any(obs):
            continue
        sqrt_w = np.sqrt(row_mask[obs])
        weighted_data = (data[row_idx, obs] * sqrt_w)[None, :]
        weighted_basis = basis[:, obs] * sqrt_w[None, :]
        weights[row_idx] = solve_coefficients_nnls(weighted_data, weighted_basis)[0]
    return weights


def _numpy_snapshot(tensor: torch.Tensor) -> np.ndarray:
    """Copy a fitted factor to a NumPy-compatible floating-point array.

    Parameters
    ----------
    tensor : torch.Tensor
        Factor on the fitting device.

    Returns
    -------
    np.ndarray
        Independent CPU array. Bfloat16 values are represented in float32.
    """
    snapshot = tensor.detach().cpu()
    if snapshot.dtype == torch.bfloat16:
        snapshot = snapshot.float()
    return snapshot.numpy().copy()


class TopologicalNMF:
    """NMF with a composable collection of basis or coefficient priors.

    The estimator solves

    ``reconstruction(X, W @ H) + sum(term.weight * term.penalty(W, H))``

    under non-negativity, with an optional unit-maximum constraint on every
    row of ``H``. Persistent-homology terms are ordinary
    :class:`~TopNMF.regularizers.Regularizer` objects; the model itself has no
    domain-specific branches.

    Parameters
    ----------
    n_components : int
        Factorisation rank.
    regularizers : sequence of Regularizer, optional
        Weighted objective terms. The empty default is plain NMF.
    optimization : OptimizationConfig, optional
        Numerical settings.
    device : str or torch.device, default="cpu"
        Device used for differentiable optimisation.
    random_state : int, optional
        Seed used by local initialisation only; global random state is not
        modified.
    """

    def __init__(
        self,
        n_components: int,
        *,
        regularizers: Optional[Sequence[Regularizer]] = None,
        optimization: Optional[OptimizationConfig] = None,
        device: str | torch.device = "cpu",
        random_state: Optional[int] = None,
    ) -> None:
        if n_components <= 0:
            raise ValueError("n_components must be positive")
        self.n_components = int(n_components)
        self.regularizers = tuple(regularizers or ())
        names = [term.name for term in self.regularizers]
        if len(names) != len(set(names)):
            raise ValueError("regularizer names must be unique")
        if {"reconstruction", "objective"}.intersection(names):
            raise ValueError("'reconstruction' and 'objective' are reserved history keys")
        self.optimization = optimization or OptimizationConfig()
        self._validate_optimization()
        self.device = torch.device(device)
        self.random_state = random_state

        self.components_: Optional[np.ndarray] = None
        self.coefficients_: Optional[np.ndarray] = None
        self.history_: dict[str, list[float]] = {}
        self.n_iter_: int = 0
        self.selected_iteration_: Optional[int] = None
        self.reconstruction_err_: Optional[float] = None
        self.effective_weights_: dict[str, float] = {}
        self.exact_evaluations_: list[bool] = []
        self.lr_history_: list[float] = []
        self.selection_result_: Optional[object] = None
        self._components_tensor: Optional[torch.Tensor] = None

    def _validate_optimization(self) -> None:
        """Check the numerical settings against the terms active during fitting.

        Returns
        -------
        None
            Raises ValueError for incompatible constraints or solver choices.
        """
        config = self.optimization
        config.validate()
        for term in self.regularizers:
            if term.weight == 0 or term.start_iteration >= config.max_iter:
                continue
            if term.requires_unit_max and config.basis_constraint not in {
                "unit_max",
                "scale",
                "scale_compensated",
            }:
                raise ValueError(
                    "scale-dependent regularizers require basis_constraint='unit_max', "
                    f"'scale', or 'scale_compensated': {term.name}"
                )
            if config.solver == "variable_projection" and term.factor != "components":
                raise ValueError(
                    "variable_projection requires component-only regularizers. "
                    f"{term.name!r} declares factor={term.factor!r}"
                )

    @staticmethod
    def _validate_matrix(matrix: np.ndarray) -> np.ndarray:
        data = np.asarray(matrix, dtype=float)
        if data.ndim != 2:
            raise ValueError(f"X must be two-dimensional, got shape {data.shape}")
        if data.shape[0] == 0 or data.shape[1] == 0:
            raise ValueError("X must not be empty")
        if not np.isfinite(data).all():
            raise ValueError("X must contain only finite values")
        if np.any(data < 0):
            raise ValueError("NMF requires non-negative input")
        return data

    @staticmethod
    def _validate_mask(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
        mask_arr = np.asarray(mask, dtype=float)
        if mask_arr.shape != data.shape:
            raise ValueError(
                f"mask shape {mask_arr.shape} must match X shape {data.shape}"
            )
        if not np.isfinite(mask_arr).all():
            raise ValueError("mask must contain only finite values")
        if np.any((mask_arr < 0.0) | (mask_arr > 1.0)):
            raise ValueError("mask values must lie in [0, 1]")
        if float(mask_arr.sum()) <= 0.0:
            raise ValueError("mask must contain at least one positive entry")
        return mask_arr

    def _initialize(
        self,
        data: np.ndarray,
        initial_factors: Optional[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray]:
        if initial_factors is None:
            coefficients, components = initialize_nmf(
                data,
                self.n_components,
                method=self.optimization.init,
                random_state=self.random_state,
            )
        else:
            coefficients = np.asarray(initial_factors[0], dtype=float).copy()
            components = np.asarray(initial_factors[1], dtype=float).copy()
            expected_w = (data.shape[0], self.n_components)
            expected_h = (self.n_components, data.shape[1])
            if coefficients.shape != expected_w or components.shape != expected_h:
                raise ValueError(
                    f"initial factor shapes must be {expected_w} and {expected_h}, "
                    f"got {coefficients.shape} and {components.shape}"
                )
            if not np.isfinite(coefficients).all() or not np.isfinite(components).all():
                raise ValueError("initial factors must be finite")
            if np.any(coefficients < 0) or np.any(components < 0):
                raise ValueError("initial factors must be non-negative")

        if self.optimization.basis_constraint in {"unit_max", "scale", "scale_compensated"}:
            coefficients, components = rescale_components_preserving_product(
                coefficients,
                components,
            )
        elif self.optimization.basis_constraint == "clip":
            # Rescale only rows outside the box, preserving their contribution.
            scales = np.maximum(1.0, components.max(axis=1))
            components /= scales[:, None]
            coefficients *= scales
        return coefficients, components

    def _reconstruction_loss(
        self,
        target: torch.Tensor,
        coefficients: torch.Tensor,
        components: torch.Tensor,
        mask_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = coefficients @ components - target
        sq = residual.square()
        if mask_tensor is not None:
            sq = sq * mask_tensor
            if self.optimization.reconstruction == "squared_frobenius":
                return sq.sum()
            return sq.sum() / mask_tensor.sum().clamp_min(1.0)
        if self.optimization.reconstruction == "squared_frobenius":
            return sq.sum()
        return sq.mean()

    def _apply_constraints(
        self,
        coefficients: torch.Tensor,
        components: torch.Tensor,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        with torch.no_grad():
            constrain_factors_(
                coefficients,
                components,
                self.optimization.basis_constraint,
                optimizer=optimizer,
            )

    def _objective(
        self,
        data: torch.Tensor,
        coefficients: torch.Tensor,
        components: torch.Tensor,
        iteration: int,
        *,
        mask_tensor: torch.Tensor | None = None,
        force_exact: bool = True,
        pairing_cache: dict[str, dict[Any, Any]] | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None, bool]:
        # The scaled update evaluates the least-squares gradients analytically.
        track_reconstruction = torch.is_grad_enabled() and self.optimization.solver != "scaled_gradient"
        with torch.set_grad_enabled(track_reconstruction):
            reconstruction = self._reconstruction_loss(data, coefficients, components, mask_tensor)
        values = {"reconstruction": reconstruction}
        regularization = None
        all_exact = True
        config = self.optimization
        use_cache = (
            pairing_cache is not None
            and not force_exact
            and config.pairing_cache_tolerance > 0.0
            and config.pairing_cache_max_steps > 1
        )
        for term in self.regularizers:
            base_eff = self.effective_weights_.get(term.name, term.weight)
            mult = term.weight_multiplier(iteration)
            eff_weight = base_eff * mult
            if eff_weight == 0.0:
                value = data.new_zeros(())
                term_exact = True
            else:
                term_cache = pairing_cache.setdefault(term.name, {}) if use_cache else None
                penalty_with_context = getattr(term, "penalty_with_context", None)
                if penalty_with_context is not None:
                    value, term_exact = penalty_with_context(
                        coefficients,
                        components,
                        iteration=iteration,
                        cache=term_cache,
                        tolerance=config.pairing_cache_tolerance if use_cache else 0.0,
                        max_steps=config.pairing_cache_max_steps if use_cache else 1,
                        force_exact=not use_cache,
                    )
                elif use_cache and term_cache is not None:
                    value, term_exact = term.penalty_with_cache(
                        coefficients,
                        components,
                        term_cache,
                        tolerance=config.pairing_cache_tolerance,
                        max_steps=config.pairing_cache_max_steps,
                        force_exact=False,
                    )
                else:
                    value = term.penalty(coefficients, components)
                    term_exact = True
                if value.ndim != 0:
                    raise ValueError(f"regularizer {term.name!r} returned a non-scalar tensor")
                weighted = eff_weight * value
                regularization = weighted if regularization is None else regularization + weighted
            all_exact = all_exact and term_exact
            values[term.name] = value
        values["objective"] = reconstruction if regularization is None else reconstruction + regularization
        return values, regularization, all_exact

    def fit(
        self,
        X: np.ndarray,
        *,
        initial_factors: Optional[tuple[np.ndarray, np.ndarray]] = None,
        callback: Optional[ProgressCallback] = None,
        mask: Optional[np.ndarray] = None,
    ) -> "TopologicalNMF":
        """Fit the factorisation.

        Parameters
        ----------
        X : np.ndarray
            Non-negative matrix with shape ``(n_samples, n_features)``.
        initial_factors : tuple of np.ndarray, optional
            Explicit ``(W, H)`` initial factors. Unit-maximum normalization, if
            enabled, preserves their product.
        callback : callable, optional
            Called before each optimizer step as ``callback(iteration, model,
            metrics)``. Iteration zero exposes the initialized basis through
            ``model.current_components_``. Metrics are ordinary floats for
            that same iterate. After fitting, ``selected_iteration_`` indexes
            the history entry for the returned factors.
        mask : np.ndarray, optional
            Entrywise observation weights in ``[0, 1]`` (or boolean mask).
            Unobserved entries (``mask == 0``) are never used during
            initialization, scaling, optimization, or RMSE evaluation.

        Returns
        -------
        TopologicalNMF
            Fitted estimator.
        """
        raw_data_np = self._validate_matrix(X)
        mask_np = None if mask is None else self._validate_mask(raw_data_np, mask)
        if mask_np is not None:
            data_np = np.where(mask_np > 0.0, raw_data_np, 0.0)
        else:
            data_np = raw_data_np
        self._validate_optimization()
        self.selection_result_ = None
        for regularizer in self.regularizers:
            regularizer.validate(self.n_components, data_np.shape[1])

        if initial_factors is None and mask_np is not None and np.any(mask_np == 0.0):
            init_matrix = _impute_masked_matrix(data_np, mask_np)
        else:
            init_matrix = data_np
        coefficients_np, components_np = self._initialize(init_matrix, initial_factors)

        config = self.optimization
        obs_count = float(mask_np.sum()) if mask_np is not None else float(data_np.size)
        if mask_np is not None:
            mean_sq = float(np.sum(np.square(data_np) * mask_np) / obs_count)
        else:
            mean_sq = float(np.mean(np.square(data_np)))
        rms_x = float(np.sqrt(mean_sq)) if mean_sq > 0.0 else 1.0

        self.effective_weights_ = {}
        for term in self.regularizers:
            if config.weight_scale == "absolute":
                eff_w = term.weight
            else:
                deg = int(getattr(term, "scale_degree", 0))
                eff_w = term.weight * (rms_x ** (2 - deg))
                if config.reconstruction == "squared_frobenius":
                    eff_w *= obs_count
            self.effective_weights_[term.name] = float(eff_w)

        data = torch.as_tensor(data_np, dtype=config.dtype, device=self.device)
        mask_tensor = (
            None
            if mask_np is None
            else torch.as_tensor(mask_np, dtype=config.dtype, device=self.device)
        )
        coefficients = torch.nn.Parameter(
            torch.as_tensor(coefficients_np, dtype=config.dtype, device=self.device)
        )
        components = torch.nn.Parameter(
            torch.as_tensor(components_np, dtype=config.dtype, device=self.device)
        )
        base_opt_options = {k: v for k, v in config.optimizer_options.items() if k != "lr"}
        _eps_optimizers = (
            torch.optim.Adam,
            torch.optim.AdamW,
            torch.optim.RMSprop,
            torch.optim.NAdam,
            torch.optim.RAdam,
        )
        scales_eps = issubclass(config.optimizer_cls, _eps_optimizers)
        base_eps = float(base_opt_options.get("eps", 1e-8)) if scales_eps else None
        group_base_opts = {k: v for k, v in base_opt_options.items() if k != "eps"} if scales_eps else base_opt_options

        def make_optimizer(params_mode: Literal["both", "components"], lr: float) -> torch.optim.Optimizer:
            if (
                params_mode == "both"
                and config.weight_scale == "data"
                and config.basis_constraint != "nonnegative"
            ):
                w_group: dict[str, Any] = {"params": [coefficients], "lr": lr * rms_x, "_lr_mult": rms_x}
                h_group: dict[str, Any] = {"params": [components], "lr": lr, "_lr_mult": 1.0}
                if scales_eps and base_eps is not None:
                    w_group["eps"] = base_eps * rms_x
                    h_group["eps"] = base_eps * (rms_x ** 2)
                groups: list[dict[str, Any]] = [w_group, h_group]
            else:
                params = [coefficients, components] if params_mode == "both" else [components]
                g: dict[str, Any] = {"params": params, "lr": lr, "_lr_mult": 1.0}
                if scales_eps and base_eps is not None:
                    if config.weight_scale == "data" and config.basis_constraint != "nonnegative":
                        g["eps"] = base_eps * (rms_x ** 2)
                    else:
                        g["eps"] = base_eps
                groups = [g]
            return config.optimizer_cls(groups, **group_base_opts)

        warmup = config.joint_warmup
        auto_warmup = warmup == "auto"
        warmup_int = 0 if auto_warmup else int(warmup)
        nnls_data = (
            data.to(device="cpu", dtype=torch.float64).numpy()
            if config.solver == "variable_projection"
            else None
        )
        trainable = [coefficients, components]
        optimizer: Optional[torch.optim.Optimizer] = None
        scaled_gradient: Optional[ScaledGradient] = None
        initial_lr = float(config.optimizer_options.get("lr", config.learning_rate))
        current_lr = initial_lr
        effective_min_lr = min(float(config.min_learning_rate), current_lr)
        if config.solver == "scaled_gradient":
            scaled_gradient = ScaledGradient(
                current_lr, config.max_iter, config.reconstruction, config.basis_constraint
            )
        elif nnls_data is None or auto_warmup or warmup_int > 0:
            optimizer = make_optimizer("both", current_lr)

        history = {
            "objective": [],
            "reconstruction": [],
            **{term.name: [] for term in self.regularizers},
        }
        self.history_ = history
        self.exact_evaluations_ = []
        self.lr_history_ = []
        max_iter = config.max_iter
        # Only iterates in the last scheduled phase share the objective we
        # intend to optimize and can qualify for stopping or model selection.
        scheduled = [
            term for term in self.regularizers if term.weight > 0 and term.start_iteration < max_iter
        ]
        scheduled_end = max(
            [0] + [min(max_iter - 1, term.full_activation_iteration) for term in scheduled]
        )
        if auto_warmup:
            vp_active = False
            final_stage_start = max_iter
        else:
            vp_active = False
            final_stage_start = max(warmup_int, scheduled_end)
        first_coupled = min(
            (term.start_iteration for term in scheduled if term.factor == "both"), default=max_iter
        )

        def reference_scale(metrics_dict: dict[str, float], it: int) -> float:
            scale = abs(metrics_dict["reconstruction"])
            for term in scheduled:
                scale += (
                    self.effective_weights_[term.name]
                    * term.weight_multiplier(it)
                    * abs(metrics_dict[term.name])
                )
            return scale

        best = float("inf")
        best_iteration = 0
        best_ref_scale = 0.0
        stopping_reference: Optional[float] = None
        stopping_ref_scale = 0.0
        stale = 0
        lr_reference: Optional[float] = None
        lr_ref_scale = 0.0
        lr_stale = 0
        best_factors: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        track_best = config.keep_best or config.lr_schedule == "plateau"
        pairing_cache: dict[str, dict[Any, Any]] | None = (
            {}
            if (config.pairing_cache_tolerance > 0.0 and config.pairing_cache_max_steps > 1)
            else None
        )
        dead_streak = np.zeros(self.n_components, dtype=np.int64)
        revivals = np.zeros(self.n_components, dtype=np.int64)
        zh_q = 1.0
        zh_c: Optional[float] = None
        prev_factors: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        dead_threshold = 1e-8 * max(rms_x, 1e-12)

        def solve_nnls_current(basis_np: np.ndarray, init_w_np: np.ndarray | None = None) -> np.ndarray:
            assert nnls_data is not None
            if mask_np is None:
                return solve_coefficients_nnls(nnls_data, basis_np, initial_coefficients=init_w_np)
            return _solve_masked_nnls(nnls_data, mask_np, basis_np, initial_coefficients=init_w_np)

        bt_slack = max(1e-12, 8.0 * float(torch.finfo(data.dtype).eps))
        auto_switch_fallback = max(1, max_iter // 2)
        iterator = trange(max_iter + 1, total=max_iter, disable=not config.verbose)
        for iteration in iterator:
            eval_iter = min(iteration, max_iter - 1)
            if nnls_data is not None and not vp_active:
                if auto_warmup:
                    if iteration == auto_switch_fallback or (iteration >= 25 and iteration % 25 == 0):
                        basis_np = components.detach().to(device="cpu", dtype=torch.float64).numpy()
                        curr_w_np = coefficients.detach().to(device="cpu", dtype=torch.float64).numpy()
                        trial_w = solve_nnls_current(basis_np, init_w_np=curr_w_np)
                        all_alive = bool(np.all(trial_w.max(axis=0) > dead_threshold))
                        if all_alive or iteration >= auto_switch_fallback:
                            vp_active = True
                            final_stage_start = max(iteration, scheduled_end)
                            coefficients.grad = None
                            coefficients.requires_grad_(False)
                            trainable = [components]
                            optimizer = make_optimizer("components", current_lr)
                            with torch.no_grad():
                                coefficients.copy_(
                                    torch.as_tensor(trial_w, device=self.device, dtype=data.dtype)
                                )
                elif iteration >= warmup_int:
                    vp_active = True
                    coefficients.grad = None
                    coefficients.requires_grad_(False)
                    trainable = [components]
                    optimizer = make_optimizer("components", current_lr)
            if vp_active:
                # Score, differentiate and store the same feasible pair, including
                # the terminal iterate after the last projected basis step.
                basis_np = components.detach().to(device="cpu", dtype=torch.float64).numpy()
                curr_w_np = coefficients.detach().to(device="cpu", dtype=torch.float64).numpy()
                optimal = solve_nnls_current(basis_np, init_w_np=curr_w_np)
                with torch.no_grad():
                    coefficients.copy_(torch.as_tensor(optimal, device=self.device, dtype=data.dtype))

            if config.lr_schedule == "cosine" and iteration >= final_stage_start and optimizer is not None:
                span = max(1, max_iter - final_stage_start)
                frac = min(1.0, (iteration - final_stage_start) / span)
                current_lr = effective_min_lr + 0.5 * (initial_lr - effective_min_lr) * (
                    1.0 + math.cos(math.pi * frac)
                )
                for group in optimizer.param_groups:
                    group["lr"] = current_lr * group.get("_lr_mult", 1.0)
            elif (
                config.lr_schedule == "cosine"
                and iteration >= final_stage_start
                and scaled_gradient is not None
            ):
                span = max(1, max_iter - final_stage_start)
                frac = min(1.0, (iteration - final_stage_start) / span)
                current_lr = effective_min_lr + 0.5 * (initial_lr - effective_min_lr) * (
                    1.0 + math.cos(math.pi * frac)
                )

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            need_grad = iteration < max_iter
            must_exact = iteration == 0 or iteration == max_iter
            with torch.set_grad_enabled(need_grad):
                values, regularization, is_exact = self._objective(
                    data,
                    coefficients,
                    components,
                    eval_iter,
                    mask_tensor=mask_tensor,
                    force_exact=must_exact,
                    pairing_cache=pairing_cache,
                )
            metrics = {name: float(value.detach().cpu()) for name, value in values.items()}
            current = metrics["objective"]
            if not np.isfinite(current):
                raise FloatingPointError(f"objective became non-finite at iteration {iteration}")

            # Zhang--Hager non-monotone backtracking for scaled_gradient.
            if (
                scaled_gradient is not None
                and config.backtracking
                and iteration > final_stage_start
                and prev_factors is not None
                and zh_c is not None
            ):
                cur_scale = reference_scale(metrics, eval_iter)
                if current > zh_c + bt_slack * cur_scale:
                    if not is_exact:
                        with torch.set_grad_enabled(need_grad):
                            values, regularization, is_exact = self._objective(
                                data,
                                coefficients,
                                components,
                                eval_iter,
                                mask_tensor=mask_tensor,
                                force_exact=True,
                                pairing_cache=pairing_cache,
                            )
                        metrics = {name: float(v.detach().cpu()) for name, v in values.items()}
                        current = metrics["objective"]
                        cur_scale = reference_scale(metrics, eval_iter)
                if current > zh_c + bt_slack * cur_scale:
                    curr_w = coefficients.detach().clone()
                    curr_h = components.detach().clone()
                    best_bt_obj = current
                    best_bt_state = (curr_w, curr_h)
                    accepted = False
                    for bt in range(1, 5):
                        frac = 0.5 ** bt
                        with torch.no_grad():
                            trial_w = prev_factors[0].lerp(curr_w, frac)
                            trial_h = prev_factors[1].lerp(curr_h, frac)
                            constrain_factors_(trial_w, trial_h, config.basis_constraint)
                            coefficients.copy_(trial_w)
                            components.copy_(trial_h)
                        with torch.set_grad_enabled(False):
                            bt_vals, _, _ = self._objective(
                                data,
                                coefficients,
                                components,
                                eval_iter,
                                mask_tensor=mask_tensor,
                                force_exact=True,
                                pairing_cache=pairing_cache,
                            )
                        bt_obj = float(bt_vals["objective"].detach().cpu())
                        if np.isfinite(bt_obj) and bt_obj < best_bt_obj:
                            best_bt_obj = bt_obj
                            best_bt_state = (
                                coefficients.detach().clone(),
                                components.detach().clone(),
                            )
                        if np.isfinite(bt_obj) and bt_obj <= zh_c + bt_slack * cur_scale:
                            accepted = True
                            break
                    if not accepted:
                        with torch.no_grad():
                            coefficients.copy_(best_bt_state[0])
                            components.copy_(best_bt_state[1])
                    # Rebuild autograd graph at the final chosen factors so
                    # version counters always match during step()/backward().
                    with torch.set_grad_enabled(need_grad):
                        values, regularization, is_exact = self._objective(
                            data,
                            coefficients,
                            components,
                            eval_iter,
                            mask_tensor=mask_tensor,
                            force_exact=True,
                            pairing_cache=pairing_cache,
                        )
                    metrics = {name: float(v.detach().cpu()) for name, v in values.items()}
                    current = metrics["objective"]

            # Never let cached surrogate values trigger decay or early stopping.
            if not is_exact and iteration >= final_stage_start:
                would_stop = (
                    config.patience > 0
                    and stopping_reference is not None
                    and stale + 1 >= config.patience
                )
                would_decay = (
                    config.lr_schedule == "plateau"
                    and lr_reference is not None
                    and lr_stale + 1 >= config.lr_patience
                )
                if would_stop or would_decay:
                    if optimizer is not None:
                        optimizer.zero_grad(set_to_none=True)
                    with torch.set_grad_enabled(need_grad):
                        values, regularization, is_exact = self._objective(
                            data,
                            coefficients,
                            components,
                            eval_iter,
                            mask_tensor=mask_tensor,
                            force_exact=True,
                            pairing_cache=pairing_cache,
                        )
                    metrics = {name: float(value.detach().cpu()) for name, value in values.items()}
                    current = metrics["objective"]
                    if not np.isfinite(current):
                        raise FloatingPointError(f"objective became non-finite at iteration {iteration}")

            # Dead-component revival attempt.
            if (
                config.revive_dead_components
                and iteration >= 10
                and iteration < max_iter
            ):
                col_max = coefficients.detach().amax(dim=0)
                row_max = components.detach().amax(dim=1)
                activity = (col_max * row_max).to(device="cpu", dtype=torch.float64).numpy()
                for j in range(self.n_components):
                    if activity[j] <= dead_threshold:
                        dead_streak[j] += 1
                    else:
                        dead_streak[j] = 0
                revive_indices = [
                    j
                    for j in range(self.n_components)
                    if dead_streak[j] >= 10 and revivals[j] < config.max_revivals
                ]
                if revive_indices:
                    if not is_exact:
                        with torch.set_grad_enabled(False):
                            cur_vals, _, _ = self._objective(
                                data,
                                coefficients,
                                components,
                                eval_iter,
                                mask_tensor=mask_tensor,
                                force_exact=True,
                                pairing_cache=pairing_cache,
                            )
                        cur_exact_obj = float(cur_vals["objective"].detach().cpu())
                    else:
                        cur_exact_obj = current
                    revival_mutated = False
                    anchor_cutoff = 1e-12 * max(rms_x, 1e-12)
                    for j in revive_indices:
                        with torch.no_grad():
                            resid = (data - coefficients @ components).clamp_min(0.0)
                            if mask_tensor is not None:
                                resid = resid * mask_tensor
                            row_norms = torch.linalg.vector_norm(resid, dim=1)
                            anchor = int(torch.argmax(row_norms).item())
                            anchor_norm = float(row_norms[anchor].item())
                            if anchor_norm <= anchor_cutoff:
                                dead_streak[j] = 0
                                continue
                            candidate_row = resid[anchor].clone()
                            constrain_basis_(candidate_row[None, :], config.basis_constraint)
                            cand_w_col = (resid @ candidate_row) / candidate_row.square().sum().clamp_min(1e-12)
                            cand_w_col = cand_w_col.clamp_min(0.0)
                            saved_w_all = coefficients.detach().clone() if vp_active else None
                            saved_w_col = coefficients[:, j].detach().clone()
                            saved_h_row = components[j].detach().clone()
                            coefficients[:, j].copy_(cand_w_col)
                            components[j].copy_(candidate_row)
                            revival_mutated = True
                            if vp_active:
                                basis_np = components.detach().to(device="cpu", dtype=torch.float64).numpy()
                                optimal = solve_nnls_current(basis_np)
                                coefficients.copy_(torch.as_tensor(optimal, device=self.device, dtype=data.dtype))
                        with torch.set_grad_enabled(False):
                            try_vals, _, _ = self._objective(
                                data,
                                coefficients,
                                components,
                                eval_iter,
                                mask_tensor=mask_tensor,
                                force_exact=True,
                                pairing_cache=pairing_cache,
                            )
                        try_obj = float(try_vals["objective"].detach().cpu())
                        if np.isfinite(try_obj) and try_obj < cur_exact_obj - 1e-12 * max(reference_scale(metrics, eval_iter), 1e-12):
                            revivals[j] += 1
                            dead_streak[j] = 0
                            cur_exact_obj = try_obj
                            if scaled_gradient is not None:
                                scaled_gradient.reset_state()
                            elif optimizer is not None:
                                optimizer = make_optimizer("components" if vp_active else "both", current_lr)
                        else:
                            with torch.no_grad():
                                if saved_w_all is not None:
                                    coefficients.copy_(saved_w_all)
                                else:
                                    coefficients[:, j].copy_(saved_w_col)
                                components[j].copy_(saved_h_row)
                            dead_streak[j] = 0
                    # Always rebuild the autograd graph after any in-place trial write
                    # so PyTorch's version counter matches during backward()/step().
                    if revival_mutated:
                        if optimizer is not None:
                            optimizer.zero_grad(set_to_none=True)
                        with torch.set_grad_enabled(need_grad):
                            values, regularization, is_exact = self._objective(
                                data,
                                coefficients,
                                components,
                                eval_iter,
                                mask_tensor=mask_tensor,
                                force_exact=True,
                                pairing_cache=pairing_cache,
                            )
                        metrics = {name: float(v.detach().cpu()) for name, v in values.items()}
                        current = metrics["objective"]

            for name in history:
                history[name].append(metrics[name])
            self.exact_evaluations_.append(bool(is_exact))
            self.lr_history_.append(float(current_lr))
            self.n_iter_ = iteration
            self._components_tensor = components.detach()
            if config.verbose:
                iterator.set_postfix(objective=f"{current:.6g}")

            if iteration >= final_stage_start:
                cur_scale = reference_scale(metrics, eval_iter)
                if scaled_gradient is not None and config.backtracking and is_exact:
                    if zh_c is None:
                        zh_c = current
                        zh_q = 1.0
                    else:
                        zh_q_new = 0.85 * zh_q + 1.0
                        zh_c = (0.85 * zh_q * zh_c + current) / zh_q_new
                        zh_q = zh_q_new
                if track_best and is_exact and current < best:
                    best = current
                    best_iteration = iteration
                    best_ref_scale = cur_scale
                    best_factors = (coefficients.detach().clone(), components.detach().clone())
                if is_exact:
                    if (
                        stopping_reference is None
                        or stopping_reference - current > config.tolerance * stopping_ref_scale
                    ):
                        stopping_reference = current
                        stopping_ref_scale = cur_scale
                        stale = 0
                    else:
                        stale += 1
                    if config.lr_schedule == "plateau":
                        if (
                            lr_reference is None
                            or lr_reference - current > max(config.tolerance, 1e-5) * lr_ref_scale
                        ):
                            lr_reference = current
                            lr_ref_scale = cur_scale
                            lr_stale = 0
                        else:
                            lr_stale += 1
                else:
                    if stopping_reference is not None:
                        stale += 1
                    if config.lr_schedule == "plateau" and lr_reference is not None:
                        lr_stale += 1

            at_min_lr = current_lr <= effective_min_lr * (1.0 + 1e-12)
            can_early_stop = (
                config.patience > 0
                and iteration >= config.min_iter
                and stale >= config.patience
                and (config.lr_schedule != "plateau" or at_min_lr)
            )
            if iteration == max_iter or can_early_stop:
                break

            if (
                config.lr_schedule == "plateau"
                and iteration >= final_stage_start
                and lr_stale >= config.lr_patience
                and not at_min_lr
            ):
                if best_factors is not None and best_iteration != iteration:
                    with torch.no_grad():
                        coefficients.copy_(best_factors[0])
                        components.copy_(best_factors[1])
                    if optimizer is not None:
                        optimizer.zero_grad(set_to_none=True)
                    with torch.set_grad_enabled(True):
                        values, regularization, is_exact = self._objective(
                            data,
                            coefficients,
                            components,
                            eval_iter,
                            mask_tensor=mask_tensor,
                            force_exact=True,
                            pairing_cache=pairing_cache,
                        )
                    metrics = {name: float(v.detach().cpu()) for name, v in values.items()}
                current_lr = max(effective_min_lr, current_lr * config.lr_decay_factor)
                if scaled_gradient is not None:
                    scaled_gradient.reset_state()
                elif optimizer is not None:
                    optimizer = make_optimizer("components" if vp_active else "both", current_lr)
                lr_stale = 0
                lr_reference = best
                lr_ref_scale = best_ref_scale
                stale = 0
                stopping_reference = best
                stopping_ref_scale = best_ref_scale
                zh_c = best if best_factors is not None else metrics["objective"]
                zh_q = 1.0

            if callback is not None:
                callback(iteration, self, metrics)
            if scaled_gradient is not None:
                if config.backtracking:
                    prev_factors = (coefficients.detach().clone(), components.detach().clone())
                disp_override = (
                    current_lr if config.lr_schedule in {"plateau", "cosine"} else None
                )
                if config.weight_scale == "data" and config.basis_constraint != "nonnegative":
                    base_disp = (
                        current_lr
                        if disp_override is not None
                        else config.learning_rate / (1 + 9 * (iteration / config.max_iter) ** 2)
                    )
                    disp_w_override: float | None = base_disp * rms_x
                else:
                    disp_w_override = None
                scaled_gradient.step(
                    data,
                    coefficients,
                    components,
                    regularization,
                    iteration + 1,
                    coupled=iteration >= first_coupled,
                    displacement_override=disp_override,
                    displacement_w_override=disp_w_override,
                    mask=mask_tensor,
                )
            else:
                assert optimizer is not None
                values["objective"].backward()
                if config.gradient_clip is not None:
                    torch.nn.utils.clip_grad_norm_(trainable, config.gradient_clip)
                optimizer.step()
                self._apply_constraints(coefficients, components, optimizer=optimizer)
        iterator.close()
        if best_factors is not None:
            self.selected_iteration_ = best_iteration
            with torch.no_grad():
                coefficients.copy_(best_factors[0])
                components.copy_(best_factors[1])
        else:
            self.selected_iteration_ = self.n_iter_

        self.coefficients_ = _numpy_snapshot(coefficients)
        self.components_ = _numpy_snapshot(components)
        self._components_tensor = components.detach().clone()
        residual = data_np - self.coefficients_ @ self.components_
        if mask_np is not None:
            self.reconstruction_err_ = float(
                np.sqrt(np.sum(np.square(residual) * mask_np) / float(mask_np.sum()))
            )
        else:
            self.reconstruction_err_ = float(np.sqrt(np.mean(np.square(residual))))
        return self

    def fit_auto(
        self,
        X: np.ndarray,
        *,
        weights: Optional[Sequence[float]] = None,
        n_weights: int = 7,
        criterion: Literal["auto", "masked_cv", "noise_budget", "pareto"] = "auto",
        n_starts: int = 2,
        cv_folds: int = 3,
        callback: Optional[ProgressCallback] = None,
    ) -> "TopologicalNMF":
        """Fit the model with automatic hyperparameter selection.

        When regularizers are present, runs a warm-started regularization path
        with free exact lower-envelope cross-rescoring and selects a weight
        using ``criterion``. ``self.regularizers`` retains its original
        configuration; the selected weight is recorded in
        ``self.selection_result_.selected_weight``. When no active regularizers
        are present, runs multi-start NMF with successive halving.

        Parameters
        ----------
        X : np.ndarray
            Non-negative sample-by-feature matrix.
        weights : sequence of float, optional
            Explicit candidate regularization weights or global multipliers.
        n_weights : int, default=7
            Number of automatically generated log-spaced candidate weights.
        criterion : {"auto", "masked_cv", "noise_budget", "pareto"}, default="auto"
            Unsupervised weight selection criterion.
        n_starts : int, default=2
            Number of initialization starts.
        cv_folds : int, default=3
            Number of block-masked folds when ``criterion`` resolves to
            ``"masked_cv"``.
        callback : callable, optional
            Optional callback forwarded to the final fit (or multi-start runs).

        Returns
        -------
        TopologicalNMF
            Fitted estimator with ``selection_result_`` populated.
        """
        from .selection import fit_multistart, select_regularization_weight

        data_np = self._validate_matrix(X)
        has_active_reg = any(term.weight > 0.0 for term in self.regularizers) or weights is not None
        opt = (
            OptimizationConfig.adaptive()
            if self.optimization == OptimizationConfig()
            else self.optimization
        )
        if not has_active_reg:
            ms_result = fit_multistart(
                data_np,
                self.n_components,
                regularizers=self.regularizers,
                optimization=opt,
                n_starts=max(int(n_starts), 3),
                device=self.device,
                random_state=self.random_state,
            )
            winner = ms_result.model
            self.selection_result_ = ms_result
        else:
            sel_result = select_regularization_weight(
                data_np,
                self.n_components,
                self.regularizers,
                weights=weights,
                n_weights=n_weights,
                criterion=criterion,
                optimization=opt,
                n_starts=n_starts,
                cv_folds=cv_folds,
                device=self.device,
                random_state=self.random_state,
            )
            winner = sel_result.selected_model
            self.selection_result_ = sel_result

        assert winner is not None
        self.coefficients_ = None if winner.coefficients_ is None else winner.coefficients_.copy()
        self.components_ = None if winner.components_ is None else winner.components_.copy()
        self.history_ = {k: v.copy() for k, v in winner.history_.items()}
        self.n_iter_ = winner.n_iter_
        self.selected_iteration_ = winner.selected_iteration_
        self.reconstruction_err_ = winner.reconstruction_err_
        self.effective_weights_ = dict(winner.effective_weights_)
        self.exact_evaluations_ = list(winner.exact_evaluations_)
        self.lr_history_ = list(winner.lr_history_)
        self._components_tensor = (
            None if winner._components_tensor is None else winner._components_tensor.detach().clone()
        )
        if callback is not None and self.selected_iteration_ is not None:
            metrics = {k: v[self.selected_iteration_] for k, v in self.history_.items()}
            callback(self.selected_iteration_, self, metrics)
        return self

    def fit_transform(
        self,
        X: np.ndarray,
        *,
        initial_factors: Optional[tuple[np.ndarray, np.ndarray]] = None,
        callback: Optional[ProgressCallback] = None,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Fit the model and return training coefficients.

        Parameters
        ----------
        X : np.ndarray
            Non-negative sample-by-feature matrix.
        initial_factors : tuple of np.ndarray, optional
            Explicit initial ``(W, H)`` factors.
        callback : callable, optional
            Per-iteration progress callback.
        mask : np.ndarray, optional
            Optional entrywise observation mask in ``[0, 1]``.

        Returns
        -------
        np.ndarray
            Learned sample-by-component coefficients.
        """
        self.fit(X, initial_factors=initial_factors, callback=callback, mask=mask)
        assert self.coefficients_ is not None
        return self.coefficients_.copy()

    def transform(self, X: np.ndarray, *, max_iter: int | None = None) -> np.ndarray:
        """Minimize each new observation's reconstruction error by NNLS.

        Parameters
        ----------
        X : np.ndarray
            New sample-by-feature matrix.
        max_iter : int, optional
            Iteration limit for each CPU NNLS solve. By default SciPy chooses
            the limit from the number of active basis rows.

        Returns
        -------
        np.ndarray
            Sample-by-component coefficients for the fixed fitted basis.
            Training regularizers apply only during fitting.
        """
        data_np = self._validate_matrix(X)
        if self.components_ is None:
            raise ValueError("fit the model before calling transform")
        if data_np.shape[1] != self.components_.shape[1]:
            raise ValueError(
                f"X has {data_np.shape[1]} features, expected {self.components_.shape[1]}"
            )
        return solve_coefficients_nnls(data_np, self.components_, max_iter=max_iter)

    def inverse_transform(self, coefficients: Optional[np.ndarray] = None) -> np.ndarray:
        """Reconstruct observations from coefficients.

        Parameters
        ----------
        coefficients : np.ndarray, optional
            Sample-by-component matrix. Training coefficients are used when
            omitted.

        Returns
        -------
        np.ndarray
            Reconstructed sample-by-feature matrix.
        """
        if self.components_ is None:
            raise ValueError("fit the model before calling inverse_transform")
        values = self.coefficients_ if coefficients is None else np.asarray(coefficients, dtype=float)
        if values is None:
            raise ValueError("training coefficients are unavailable")
        if values.ndim != 2 or values.shape[1] != self.n_components:
            raise ValueError("coefficients have an incompatible shape")
        return values @ self.components_

    def get_components(self) -> np.ndarray:
        """Return a copy of learned component rows.

        Returns
        -------
        np.ndarray
            Component-by-feature matrix.
        """
        if self.components_ is None:
            raise ValueError("fit the model before requesting components")
        return self.components_.copy()

    def get_losses(self) -> dict[str, list[float]]:
        """Return a copy of the per-iteration objective history.

        Returns
        -------
        dict of str to list of float
            Unweighted term values plus the weighted total objective.
        """
        return {name: values.copy() for name, values in self.history_.items()}

    @property
    def current_components_(self) -> np.ndarray:
        """Return component rows during a callback or after fitting.

        Returns
        -------
        np.ndarray
            Snapshot of the current component-by-feature tensor.
        """
        if self._components_tensor is None:
            raise ValueError("components are unavailable before fitting starts")
        return _numpy_snapshot(self._components_tensor)


__all__ = ["ProgressCallback", "TopologicalNMF"]
