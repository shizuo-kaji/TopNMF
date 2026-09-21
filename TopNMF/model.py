"""Projected first-order non-negative matrix factorisation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Optional

import numpy as np
import torch
from tqdm.auto import trange

from .config import OptimizationConfig
from .optim import (
    initialize_nmf,
    project_rows_max_norm,
    rescale_components_preserving_product,
    scale_rows_max_norm,
    solve_coefficients_mu,
)
from .regularizers import Regularizer


ProgressCallback = Callable[[int, "TopologicalNMF", dict[str, float]], None]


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
        self.optimization = optimization or OptimizationConfig()
        self.optimization.validate()
        if (
            self.optimization.basis_constraint not in {"unit_max", "scale"}
            and any(term.requires_unit_max and term.weight > 0 for term in self.regularizers)
        ):
            names = [term.name for term in self.regularizers if term.requires_unit_max]
            raise ValueError(
                "scale-dependent regularizers require basis_constraint='unit_max' "
                "or 'scale': " + ", ".join(names)
            )
        self.device = torch.device(device)
        self.random_state = random_state

        self.components_: Optional[np.ndarray] = None
        self.coefficients_: Optional[np.ndarray] = None
        self.history_: dict[str, list[float]] = {}
        self.n_iter_: int = 0
        self.reconstruction_err_: Optional[float] = None
        self._components_tensor: Optional[torch.Tensor] = None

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

        if self.optimization.basis_constraint in {"unit_max", "scale", "clip"}:
            # Enter the feasible set by rescaling rather than clipping: a
            # clipped initialiser whose row maxima exceed one would have its
            # shape flattened before the first step.
            coefficients, components = rescale_components_preserving_product(
                coefficients,
                components,
            )
        return coefficients, components

    def _reconstruction_loss(
        self,
        target: torch.Tensor,
        coefficients: torch.Tensor,
        components: torch.Tensor,
    ) -> torch.Tensor:
        residual = coefficients @ components - target
        if self.optimization.reconstruction == "squared_frobenius":
            return residual.square().sum()
        return residual.square().mean()

    def _apply_constraints(
        self,
        coefficients: torch.Tensor,
        components: torch.Tensor,
    ) -> None:
        with torch.no_grad():
            coefficients.clamp_(min=0.0)
            constraint = self.optimization.basis_constraint
            if constraint == "unit_max":
                components.copy_(project_rows_max_norm(components))
            elif constraint == "scale":
                components.copy_(scale_rows_max_norm(components.clamp(min=0.0)))
            elif constraint == "clip":
                components.clamp_(min=0.0, max=1.0)
            else:
                components.clamp_(min=0.0)

    def _objective(
        self,
        data: torch.Tensor,
        coefficients: torch.Tensor,
        components: torch.Tensor,
        iteration: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        values: dict[str, torch.Tensor] = {
            "reconstruction": self._reconstruction_loss(data, coefficients, components)
        }
        objective = values["reconstruction"]
        for term in self.regularizers:
            if term.weight == 0.0 or iteration < term.start_iteration:
                value = data.new_zeros(())
            else:
                value = term.penalty(coefficients, components)
                if value.ndim != 0:
                    raise ValueError(f"regularizer {term.name!r} returned a non-scalar tensor")
            values[term.name] = value
            objective = objective + term.weight * value
        values["objective"] = objective
        return objective, values

    def fit(
        self,
        X: np.ndarray,
        *,
        initial_factors: Optional[tuple[np.ndarray, np.ndarray]] = None,
        callback: Optional[ProgressCallback] = None,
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
            Called after each iteration as ``callback(iteration, model,
            metrics)``. Metrics are ordinary floats.

        Returns
        -------
        TopologicalNMF
            Fitted estimator.
        """
        data_np = self._validate_matrix(X)
        for regularizer in self.regularizers:
            regularizer.validate(self.n_components, data_np.shape[1])
        coefficients_np, components_np = self._initialize(data_np, initial_factors)
        data = torch.as_tensor(data_np, dtype=self.optimization.dtype, device=self.device)
        coefficients = torch.nn.Parameter(
            torch.as_tensor(coefficients_np, dtype=self.optimization.dtype, device=self.device)
        )
        components = torch.nn.Parameter(
            torch.as_tensor(components_np, dtype=self.optimization.dtype, device=self.device)
        )
        options = dict(self.optimization.optimizer_options)
        options.setdefault("lr", self.optimization.learning_rate)
        optimizer = self.optimization.optimizer_cls([coefficients, components], **options)

        history = {
            "objective": [],
            "reconstruction": [],
            **{term.name: [] for term in self.regularizers},
        }
        self.history_ = history
        best = float("inf")
        stale = 0
        best_factors: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        iterator = trange(self.optimization.max_iter, disable=not self.optimization.verbose)
        for iteration in iterator:
            if iteration > 0 and any(
                term.weight > 0 and term.start_iteration == iteration
                for term in self.regularizers
            ):
                # The objective itself changes when a delayed term activates;
                # pre-activation values are not a valid early-stopping baseline.
                best = float("inf")
                stale = 0
            optimizer.zero_grad(set_to_none=True)
            objective, values = self._objective(data, coefficients, components, iteration)
            if not torch.isfinite(objective):
                raise FloatingPointError(f"objective became non-finite at iteration {iteration}")
            metrics = {name: float(value.detach().cpu()) for name, value in values.items()}
            for name in history:
                history[name].append(metrics[name])
            self._components_tensor = components.detach()
            if self.optimization.keep_best:
                evaluated_coefficients = coefficients.detach().clone()
                evaluated_components = components.detach().clone()
            if callback is not None:
                callback(iteration, self, metrics)
            objective.backward()
            if self.optimization.gradient_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    (coefficients, components),
                    self.optimization.gradient_clip,
                )
            optimizer.step()
            self._apply_constraints(coefficients, components)
            self.n_iter_ = iteration + 1
            if self.optimization.verbose:
                iterator.set_postfix(objective=f"{metrics['objective']:.6g}")

            current = metrics["objective"]
            threshold = self.optimization.tolerance * max(1.0, abs(best))
            if not np.isfinite(best) or best - current > threshold:
                stale = 0
            else:
                stale += 1
            if not np.isfinite(best) or current < best:
                best = current
                if self.optimization.keep_best:
                    best_factors = (evaluated_coefficients, evaluated_components)
            if (
                self.optimization.patience > 0
                and self.n_iter_ >= self.optimization.min_iter
                and stale >= self.optimization.patience
            ):
                break

        # The loop scores the iterate *before* its step, so the final point has
        # not been evaluated yet. Score it so that the history and the returned
        # factors describe the same iterate.
        with torch.no_grad():
            _, values = self._objective(data, coefficients, components, self.n_iter_)
            final_metrics = {name: float(value.detach().cpu()) for name, value in values.items()}
        for name in history:
            history[name].append(final_metrics[name])
        if self.optimization.keep_best and (
            best_factors is None or final_metrics["objective"] < best
        ):
            best_factors = None
        if best_factors is not None:
            with torch.no_grad():
                coefficients.copy_(best_factors[0])
                components.copy_(best_factors[1])

        self.coefficients_ = coefficients.detach().cpu().numpy().copy()
        self.components_ = components.detach().cpu().numpy().copy()
        self._components_tensor = components.detach().clone()
        self.history_ = history
        residual = data_np - self.coefficients_ @ self.components_
        self.reconstruction_err_ = float(np.sqrt(np.mean(np.square(residual))))
        return self

    def fit_transform(
        self,
        X: np.ndarray,
        *,
        initial_factors: Optional[tuple[np.ndarray, np.ndarray]] = None,
        callback: Optional[ProgressCallback] = None,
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

        Returns
        -------
        np.ndarray
            Learned sample-by-component coefficients.
        """
        self.fit(X, initial_factors=initial_factors, callback=callback)
        assert self.coefficients_ is not None
        return self.coefficients_.copy()

    def transform(self, X: np.ndarray, *, n_iterations: int = 300) -> np.ndarray:
        """Infer non-negative coefficients for new observations.

        Parameters
        ----------
        X : np.ndarray
            New sample-by-feature matrix.
        n_iterations : int, default=300
            Batched multiplicative-update iterations.

        Returns
        -------
        np.ndarray
            Sample-by-component coefficient matrix.
        """
        data_np = self._validate_matrix(X)
        if self.components_ is None:
            raise ValueError("fit the model before calling transform")
        if data_np.shape[1] != self.components_.shape[1]:
            raise ValueError(
                f"X has {data_np.shape[1]} features, expected {self.components_.shape[1]}"
            )
        data = torch.as_tensor(data_np, dtype=self.optimization.dtype, device=self.device)
        components = torch.as_tensor(
            self.components_, dtype=self.optimization.dtype, device=self.device
        )
        with torch.no_grad():
            coefficients = solve_coefficients_mu(
                data,
                components,
                n_iterations=n_iterations,
            )
        return coefficients.cpu().numpy()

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
        return self._components_tensor.cpu().numpy().copy()


__all__ = ["ProgressCallback", "TopologicalNMF"]
