"""Automatic hyperparameter selection, warm-started paths, and multi-start fitting."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import math
from typing import Any, Literal, Optional, Sequence

import numpy as np
from sklearn.decomposition import NMF as SklearnNMF
import torch

from .config import OptimizationConfig
from .evaluation import basis_stability_score
from .model import TopologicalNMF, _impute_masked_matrix
from .optim import initialize_nmf, rescale_components_preserving_product, solve_coefficients_mu
from .periodicity import SlidingWindowFiltration, _lag_agreement_profile
from .regularizers import Regularizer


SelectionCriterion = Literal["auto", "masked_cv", "noise_budget", "pareto"]


@dataclass(frozen=True)
class SlidingWindowSuggestion:
    """Suggested sliding-window delay embedding inferred from signal data.

    Attributes
    ----------
    embedding_dimension : int
        Suggested embedding dimension.
    delay : int
        Suggested delay spacing in samples.
    dominant_period : int
        Estimated fundamental period in samples.
    period_range : tuple of int
        Suggested inclusive lag bounds around the dominant period.
    confidence : float
        Pooled YIN-normalized repetition score in ``[0, 1]`` at
        ``dominant_period``.
    filtration : SlidingWindowFiltration
        Ready-to-use filtration configured with ``(embedding_dimension, delay)``.
    """

    embedding_dimension: int
    delay: int
    dominant_period: int
    period_range: tuple[int, int]
    confidence: float
    filtration: SlidingWindowFiltration


@dataclass(frozen=True)
class MultiStartCandidate:
    """Summary of one initialization start in :func:`fit_multistart`."""

    index: int
    label: str
    objective: float
    reconstruction: float
    penalties: tuple[float, ...]
    n_iter: int
    is_admissible: bool


@dataclass(frozen=True)
class MultiStartResult:
    """Result returned by :func:`fit_multistart`."""

    model: TopologicalNMF
    best_index: int
    candidates: tuple[MultiStartCandidate, ...]


@dataclass(frozen=True)
class PathCandidate:
    """One feasible factorisation evaluated along a regularization path."""

    coefficients: np.ndarray
    components: np.ndarray
    reconstruction: float
    penalties: tuple[float, ...]
    source_weight: float
    objective_at_source: float
    is_admissible: bool
    label: str = ""


@dataclass(frozen=True)
class RegularizationPathResult:
    """Full regularization path, lower envelope, and optional selected weight."""

    weights: tuple[float, ...]
    candidates: tuple[PathCandidate, ...]
    envelope_indices: tuple[int, ...]
    envelope_objectives: tuple[float, ...]
    breakpoints: tuple[float, ...]
    baseline_reconstruction: float
    reconstruction_budget: float
    has_negative_penalty: bool
    selected_weight: Optional[float] = None
    selected_index: Optional[int] = None
    selected_model: Optional[TopologicalNMF] = None
    criterion: Optional[str] = None
    cv_scores: Optional[dict[str, np.ndarray]] = None


@dataclass(frozen=True)
class RankCandidate:
    """Evaluation summary for one candidate factorisation rank."""

    rank: int
    cv_rmse_mean: float
    cv_rmse_se: float
    stability: float


@dataclass(frozen=True)
class RankSelectionResult:
    """Result returned by :func:`select_n_components`."""

    selected_rank: int
    candidates: tuple[RankCandidate, ...]


def _validate_data(X: np.ndarray) -> np.ndarray:
    data = np.asarray(X, dtype=float)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"X must be a non-empty 2-D matrix, got shape {data.shape}")
    if not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("X must be finite and non-negative")
    return data


def _data_stats(
    data: np.ndarray,
    mask: Optional[np.ndarray],
) -> tuple[float, float, float]:
    """Return ``(obs_count, mean_sq, rms_x)`` computed only on observed entries."""
    if mask is None:
        obs_count = float(data.size)
        mean_sq = float(np.mean(np.square(data)))
    else:
        mask_arr = np.asarray(mask, dtype=float)
        obs_count = float(mask_arr.sum())
        mean_sq = float(np.sum(np.square(data) * mask_arr) / max(obs_count, 1.0))
    rms_x = float(np.sqrt(mean_sq)) if mean_sq > 0.0 else 1.0
    return obs_count, mean_sq, rms_x


def _weight_ratios(regularizers: Sequence[Regularizer]) -> tuple[float, ...]:
    """Normalize positive regularizer weights relative to the first active term."""
    positive = [term.weight for term in regularizers if term.weight > 0.0]
    if not positive:
        return tuple(1.0 for _ in regularizers)
    ref = positive[0]
    return tuple(term.weight / ref if term.weight > 0.0 else 0.0 for term in regularizers)


def _clone_regularizers_with_scale(
    regularizers: Sequence[Regularizer],
    scale: float,
    ratios: Sequence[float],
) -> tuple[Regularizer, ...]:
    """Return shallow copies of ``regularizers`` with scaled weights."""
    cloned: list[Regularizer] = []
    for term, ratio in zip(regularizers, ratios):
        new_term = copy.copy(term)
        new_term.weight = float(scale * ratio)
        cloned.append(new_term)
    return tuple(cloned)


def _effective_multipliers(
    regularizers: Sequence[Regularizer],
    ratios: Sequence[float],
    config: OptimizationConfig,
    obs_count: float,
    rms_x: float,
) -> np.ndarray:
    """Return multipliers mapping ``scale * R_j`` to the fitted objective term."""
    mults = np.empty(len(regularizers), dtype=float)
    for idx, (term, ratio) in enumerate(zip(regularizers, ratios)):
        if config.weight_scale == "absolute":
            mults[idx] = ratio
        else:
            deg = int(getattr(term, "scale_degree", 0))
            m = ratio * (rms_x ** (2 - deg))
            if config.reconstruction == "squared_frobenius":
                m *= obs_count
            mults[idx] = m
    return mults


def _adjust_regularizer_schedules(
    regularizers: Sequence[Regularizer],
    max_steps: int,
    *,
    immediate: bool = False,
) -> tuple[Regularizer, ...]:
    """Return shallow copies with activation schedules scaled to ``max_steps``."""
    adjusted: list[Regularizer] = []
    cap = max(0, max_steps - max(1, max_steps // 4))
    for term in regularizers:
        t_copy = copy.copy(term)
        if immediate:
            t_copy.start_iteration = 0
            t_copy.ramp_iterations = 0
            if hasattr(t_copy, "repetition_warmup"):
                setattr(t_copy, "repetition_warmup", 0)
        else:
            t_copy.start_iteration = min(term.start_iteration, cap)
            rem = max(0, cap - t_copy.start_iteration)
            t_copy.ramp_iterations = min(term.ramp_iterations, rem)
            if hasattr(t_copy, "repetition_warmup"):
                setattr(t_copy, "repetition_warmup", min(int(getattr(term, "repetition_warmup")), rem))
        adjusted.append(t_copy)
    return tuple(adjusted)


def _evaluate_exact_factors(
    data: np.ndarray,
    coefficients: np.ndarray,
    components: np.ndarray,
    regularizers: Sequence[Regularizer],
    config: OptimizationConfig,
    *,
    mask: Optional[np.ndarray] = None,
    device: str | torch.device = "cpu",
) -> tuple[float, tuple[float, ...]]:
    """Compute exact reconstruction loss and unweighted regularizer penalties."""
    obs_data = data if mask is None else np.where(np.asarray(mask, dtype=float) > 0.0, data, 0.0)
    residual = coefficients @ components - obs_data
    sq = np.square(residual)
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=float)
        sq = sq * mask_arr
        recon = float(sq.sum()) if config.reconstruction == "squared_frobenius" else float(sq.sum() / mask_arr.sum())
    else:
        recon = float(sq.sum()) if config.reconstruction == "squared_frobenius" else float(sq.mean())
    target_device = torch.device(device)
    w_t = torch.as_tensor(coefficients, dtype=config.dtype, device=target_device)
    h_t = torch.as_tensor(components, dtype=config.dtype, device=target_device)
    penalties: list[float] = []
    with torch.no_grad():
        for term in regularizers:
            val = float(term.penalty(w_t, h_t).detach().cpu())
            penalties.append(val)
    return recon, tuple(penalties)


def _fast_baseline_fit(
    data: np.ndarray,
    n_components: int,
    config: OptimizationConfig,
    *,
    mask: Optional[np.ndarray] = None,
    device: str | torch.device = "cpu",
    random_state: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a fast unregularized feasible baseline factorisation."""
    obs_data = data if mask is None else np.where(np.asarray(mask, dtype=float) > 0.0, data, 0.0)
    init_data = (
        _impute_masked_matrix(obs_data, np.asarray(mask, dtype=float))
        if mask is not None and np.any(np.asarray(mask, dtype=float) == 0.0)
        else obs_data
    )
    if n_components <= min(init_data.shape) and mask is None:
        try:
            seed = 0 if random_state is None else int(random_state)
            sk = SklearnNMF(
                n_components=n_components,
                init="nndsvda",
                solver="cd",
                max_iter=300,
                tol=1e-5,
                random_state=seed,
            )
            w_np = np.asarray(sk.fit_transform(init_data), dtype=float)
            h_np = np.asarray(sk.components_, dtype=float)
            if np.isfinite(w_np).all() and np.isfinite(h_np).all():
                if config.basis_constraint in {"unit_max", "scale", "scale_compensated"}:
                    w_np, h_np = rescale_components_preserving_product(w_np, h_np)
                elif config.basis_constraint == "clip":
                    scales = np.maximum(1.0, h_np.max(axis=1))
                    h_np = h_np / scales[:, None]
                    w_np = w_np * scales
                return w_np, h_np
        except Exception:
            pass
    fallback_init = (
        "random"
        if n_components > min(obs_data.shape) and config.init in {"nndsvd", "nndsvda", "nndsvdar"}
        else config.init
    )
    base_cfg = replace(
        config,
        init=fallback_init,
        solver="scaled_gradient",
        joint_warmup=0,
        optimizer_cls=torch.optim.Adam,
        optimizer_options={},
        gradient_clip=None,
        max_iter=min(config.max_iter, 150),
        patience=30,
        lr_schedule="constant",
        backtracking=False,
        revive_dead_components=False,
        keep_best=True,
    )
    model = TopologicalNMF(
        n_components,
        regularizers=(),
        optimization=base_cfg,
        device=device,
        random_state=random_state,
    ).fit(obs_data, mask=mask)
    assert model.coefficients_ is not None and model.components_ is not None
    return model.coefficients_.copy(), model.components_.copy()


def _compute_reconstruction_budget(
    baseline_recon: float,
    data_shape: tuple[int, int],
    n_components: int,
    config: OptimizationConfig,
    obs_count: float,
    mean_sq: float,
    *,
    noise_factor: float = 0.25,
    reconstruction_floor: float = 1e-3,
) -> float:
    """Compute a noise-adjusted upper bound on admissible reconstruction loss."""
    n_samples, n_features = data_shape
    if n_samples > n_components and n_features > n_components:
        dof_ratio = (n_samples * n_features) / float((n_samples - n_components) * (n_features - n_components))
    else:
        dof_ratio = 1.0
    sigma_sq_hat = baseline_recon * dof_ratio
    mean_sq_scaled = mean_sq * obs_count if config.reconstruction == "squared_frobenius" else mean_sq
    extra = max(noise_factor * max(sigma_sq_hat - baseline_recon, 0.25 * baseline_recon), reconstruction_floor * mean_sq_scaled)
    return float(baseline_recon + extra)


def suggest_sliding_window(
    X: np.ndarray,
    *,
    embedding_dimension: Optional[int] = None,
    period_range: Optional[tuple[int, int]] = None,
    min_cycles: float = 1.5,
) -> SlidingWindowSuggestion:
    """Infer sliding-window embedding parameters from sampled signals.

    Uses the pooled YIN-normalized lag agreement profile across non-constant
    rows of ``X`` and selects the earliest strong peak to avoid choosing
    harmonic multiples of the fundamental period.

    Parameters
    ----------
    X : np.ndarray
        One- or two-dimensional finite real signal array (time on the last axis).
    embedding_dimension : int, optional
        Fixed embedding dimension. When omitted, selects a value in ``[4, 12]``
        compatible with ``min_cycles`` and the signal length.
    period_range : tuple of int, optional
        Inclusive candidate period bounds in samples.
    min_cycles : float, default=1.5
        Target minimum cycles spanning the signal length when choosing
        ``embedding_dimension``.

    Returns
    -------
    SlidingWindowSuggestion
        Suggested embedding dimension, delay, dominant period, lag range,
        confidence, and configured :class:`SlidingWindowFiltration`.
    """
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"X must be 1-D or 2-D and non-empty, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("X must contain only finite values")
    length = arr.shape[1]
    if length < 8:
        raise ValueError(f"signal length must be at least 8, got {length}")

    tensor = torch.as_tensor(arr, dtype=torch.float64)
    profile, first, last = _lag_agreement_profile(tensor, period_range)
    if first > last or profile.shape[-1] == 0:
        raise ValueError("no observable lags for the given signal length and period_range")
    row_std = tensor.std(dim=1)
    active = row_std > 1e-12
    pooled = (profile[active].mean(dim=0) if bool(active.any()) else profile.mean(dim=0)).numpy()
    max_score = float(pooled.max())
    if max_score <= 0.0:
        dominant_idx = int(np.argmax(pooled))
    else:
        threshold = 0.85 * max_score
        peaks: list[int] = []
        for idx in range(len(pooled)):
            left_ok = idx == 0 or pooled[idx] >= pooled[idx - 1]
            right_ok = idx == len(pooled) - 1 or pooled[idx] >= pooled[idx + 1]
            if left_ok and right_ok and pooled[idx] >= threshold:
                peaks.append(idx)
        dominant_idx = peaks[0] if peaks else int(np.argmax(pooled))
    dominant_period = first + dominant_idx
    confidence = float(np.clip(pooled[dominant_idx], 0.0, 1.0))

    if embedding_dimension is not None:
        d_emb = int(embedding_dimension)
        if d_emb < 2:
            raise ValueError("embedding_dimension must be at least 2")
        if d_emb > length - 1:
            raise ValueError(f"embedding_dimension {d_emb} exceeds signal length - 1 ({length - 1})")
    else:
        d_emb = min(12, max(4, min(dominant_period, 8)))
        while d_emb > 2:
            cand_delay = max(1, int(round(dominant_period / d_emb)))
            needed = (d_emb - 1) * cand_delay + int(round(max(0.0, min_cycles - 1.0) * dominant_period))
            if needed < length:
                break
            d_emb -= 1
    delay = max(1, int(round(dominant_period / d_emb)))
    max_delay = max(1, (length - 2) // (d_emb - 1))
    delay = min(delay, max_delay)

    lo = max(2, int(round(0.75 * dominant_period)))
    hi = min(length // 2, max(int(round(1.25 * dominant_period)), dominant_period))
    if period_range is not None:
        lo = max(lo, int(period_range[0]))
        hi = min(hi, int(period_range[1]))
    if lo > hi:
        lo = hi = max(2, min(length // 2, dominant_period))
    suggested_range = (lo, hi)
    return SlidingWindowSuggestion(
        embedding_dimension=d_emb,
        delay=delay,
        dominant_period=dominant_period,
        period_range=suggested_range,
        confidence=confidence,
        filtration=SlidingWindowFiltration(d_emb, delay),
    )


def _generate_initial_starts(
    data: np.ndarray,
    n_components: int,
    config: OptimizationConfig,
    n_starts: int,
    *,
    mask: Optional[np.ndarray] = None,
    device: str | torch.device = "cpu",
    random_state: Optional[int] = None,
) -> list[tuple[str, tuple[np.ndarray, np.ndarray]]]:
    """Generate genuinely diverse non-negative starting factor pairs."""
    rng = np.random.default_rng(random_state)
    obs_data = data if mask is None else np.where(np.asarray(mask, dtype=float) > 0.0, data, 0.0)
    init_data = (
        _impute_masked_matrix(obs_data, np.asarray(mask, dtype=float))
        if mask is not None and np.any(np.asarray(mask, dtype=float) == 0.0)
        else obs_data
    )

    def normalize_pair(w: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if config.basis_constraint in {"unit_max", "scale", "scale_compensated"}:
            return rescale_components_preserving_product(w, h)
        if config.basis_constraint == "clip":
            scales = np.maximum(1.0, h.max(axis=1))
            return w * scales, h / scales[:, None]
        return np.maximum(w, 0.0), np.maximum(h, 0.0)

    starts: list[tuple[str, tuple[np.ndarray, np.ndarray]]] = []
    if n_components <= min(init_data.shape):
        w_svd, h_svd = initialize_nmf(init_data, n_components, method="nndsvda", random_state=int(rng.integers(0, 2**31 - 1)))
    else:
        w_svd, h_svd = initialize_nmf(init_data, n_components, method="random", random_state=int(rng.integers(0, 2**31 - 1)))
    starts.append(("nndsvda", normalize_pair(w_svd, h_svd)))
    if len(starts) >= n_starts:
        return starts

    if n_components <= min(init_data.shape):
        w_base, h_base = _fast_baseline_fit(
            obs_data,
            n_components,
            config,
            mask=mask,
            device=device,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        starts.append(("plain_nmf", normalize_pair(w_base, h_base)))
    else:
        w_r, h_r = initialize_nmf(init_data, n_components, method="random", random_state=int(rng.integers(0, 2**31 - 1)))
        starts.append(("random_0", normalize_pair(w_r, h_r)))

    data_t = torch.as_tensor(init_data, dtype=torch.float64)
    for idx in range(2, n_starts):
        seed = int(rng.integers(0, 2**31 - 1))
        if idx % 2 == 0:
            w_p = np.maximum(w_svd * rng.uniform(0.6, 1.4, size=w_svd.shape), 0.0)
            h_p = np.maximum(h_svd * rng.uniform(0.6, 1.4, size=h_svd.shape), 0.0)
            w_p, h_p = normalize_pair(w_p, h_p)
            with torch.no_grad():
                w_p = solve_coefficients_mu(data_t, torch.as_tensor(h_p, dtype=torch.float64), n_iterations=15).numpy()
            starts.append((f"perturbed_svd_{idx}", normalize_pair(w_p, h_p)))
        else:
            w_r, h_r = initialize_nmf(init_data, n_components, method="random", random_state=seed)
            w_r, h_r = normalize_pair(w_r, h_r)
            with torch.no_grad():
                w_r = solve_coefficients_mu(data_t, torch.as_tensor(h_r, dtype=torch.float64), n_iterations=25).numpy()
            starts.append((f"random_{idx}", normalize_pair(w_r, h_r)))
    return starts


def fit_multistart(
    X: np.ndarray,
    n_components: int,
    *,
    regularizers: Optional[Sequence[Regularizer]] = None,
    optimization: Optional[OptimizationConfig] = None,
    n_starts: int = 4,
    stage_fractions: Optional[Sequence[float]] = None,
    max_reconstruction_ratio: float = 2.5,
    mask: Optional[np.ndarray] = None,
    device: str | torch.device = "cpu",
    random_state: Optional[int] = None,
) -> MultiStartResult:
    """Fit TopNMF from multiple diverse initializations with successive halving.

    Parameters
    ----------
    X : np.ndarray
        Non-negative sample-by-feature data matrix.
    n_components : int
        Factorisation rank.
    regularizers : sequence of Regularizer, optional
        Objective regularizers.
    optimization : OptimizationConfig, optional
        Numerical settings used across stages.
    n_starts : int, default=4
        Number of distinct starting points.
    stage_fractions : sequence of float, optional
        Increasing cumulative budget fractions ending in ``1.0``.
    max_reconstruction_ratio : float, default=2.5
        Admissibility cap relative to the unregularized baseline reconstruction
        loss when reward-type (negative) penalties are present.
    mask : np.ndarray, optional
        Optional entrywise observation mask in ``[0, 1]``.
    device : str or torch.device, default="cpu"
        Fitting device.
    random_state : int, optional
        Seed for reproducible initialization generation.

    Returns
    -------
    MultiStartResult
        Winning fitted estimator and per-start summary records.
    """
    if n_starts <= 0:
        raise ValueError("n_starts must be positive")
    data = _validate_data(X)
    regs = tuple(regularizers or ())
    config = optimization or OptimizationConfig()
    config.validate()
    obs_count, mean_sq, _ = _data_stats(data, mask)

    if stage_fractions is None:
        if n_starts >= 3 and config.max_iter >= 60:
            fractions: tuple[float, ...] = (0.2, 0.5, 1.0)
        else:
            fractions = (1.0,)
    else:
        fractions = tuple(float(f) for f in stage_fractions)
        if not fractions or fractions[-1] != 1.0 or any(f <= 0.0 or f > 1.0 for f in fractions):
            raise ValueError("stage_fractions must be positive, increasing, and end with 1.0")
        if any(fractions[i] <= fractions[i - 1] for i in range(1, len(fractions))):
            raise ValueError("stage_fractions must be strictly increasing")

    starts = _generate_initial_starts(
        data,
        n_components,
        config,
        n_starts,
        mask=mask,
        device=device,
        random_state=random_state,
    )
    base_w, base_h = _fast_baseline_fit(
        data, n_components, config, mask=mask, device=device, random_state=random_state
    )
    baseline_recon, _ = _evaluate_exact_factors(data, base_w, base_h, (), config, mask=mask, device=device)
    mean_sq_scaled = mean_sq * obs_count if config.reconstruction == "squared_frobenius" else mean_sq
    recon_cap = max_reconstruction_ratio * max(baseline_recon, 1e-3 * mean_sq_scaled)

    # Track active candidates across successive-halving stages.
    active_ids = list(range(len(starts)))
    factors: dict[int, tuple[np.ndarray, np.ndarray]] = {i: starts[i][1] for i in active_ids}
    models: dict[int, TopologicalNMF] = {}
    prev_frac = 0.0
    total_budget = config.max_iter

    for stage_idx, frac in enumerate(fractions):
        stage_steps = max(1, int(round((frac - prev_frac) * total_budget)))
        is_final = stage_idx == len(fractions) - 1
        prev_frac = frac

        stage_scores: list[tuple[int, float, float, tuple[float, ...]]] = []
        for cid in active_ids:
            stage_regs = _adjust_regularizer_schedules(
                regs, stage_steps, immediate=(stage_idx > 0)
            )
            warmup = config.joint_warmup
            if isinstance(warmup, int) and warmup >= stage_steps:
                warmup = max(0, stage_steps - 1)
            elif warmup == "auto" and stage_steps < 2:
                warmup = 0
            stage_cfg = replace(
                config,
                max_iter=stage_steps,
                joint_warmup=warmup,
                keep_best=True if not is_final else config.keep_best,
                patience=config.patience if is_final else 0,
            )
            seed = None if random_state is None else int(random_state + cid * 1009 + stage_idx)
            model = TopologicalNMF(
                n_components,
                regularizers=stage_regs,
                optimization=stage_cfg,
                device=device,
                random_state=seed,
            ).fit(data, initial_factors=factors[cid], mask=mask)
            assert model.coefficients_ is not None and model.components_ is not None
            factors[cid] = (model.coefficients_.copy(), model.components_.copy())
            models[cid] = model
            recon, penalties = _evaluate_exact_factors(
                data, model.coefficients_, model.components_, regs, config, mask=mask, device=device
            )
            obj = recon + sum(model.effective_weights_.get(t.name, t.weight) * p for t, p in zip(regs, penalties))
            stage_scores.append((cid, obj, recon, penalties))

        has_neg = any(p < -1e-12 for _, _, _, pens in stage_scores for p in pens)
        def rank_key(item: tuple[int, float, float, tuple[float, ...]]) -> tuple[int, float]:
            _, obj, recon, _ = item
            admissible = (not has_neg) or (recon <= recon_cap)
            return (0 if admissible else 1, obj if admissible else recon)

        stage_scores.sort(key=rank_key)
        if not is_final:
            keep = max(1, (len(stage_scores) + 1) // 2)
            active_ids = [item[0] for item in stage_scores[:keep]]

    all_has_neg = any(
        p < -1e-12
        for cid in models
        for p in _evaluate_exact_factors(data, *factors[cid], regs, config, mask=mask, device=device)[1]
    )
    candidates: list[MultiStartCandidate] = []
    for cid in range(len(starts)):
        if cid not in models:
            continue
        model = models[cid]
        recon, penalties = _evaluate_exact_factors(data, *factors[cid], regs, config, mask=mask, device=device)
        obj = recon + sum(model.effective_weights_.get(t.name, t.weight) * p for t, p in zip(regs, penalties))
        admissible = (not all_has_neg) or (recon <= recon_cap)
        candidates.append(
            MultiStartCandidate(
                index=cid,
                label=starts[cid][0],
                objective=obj,
                reconstruction=recon,
                penalties=penalties,
                n_iter=model.n_iter_,
                is_admissible=admissible,
            )
        )
    admissible_cands = [c for c in candidates if c.is_admissible]
    pool = admissible_cands if admissible_cands else candidates
    winner = min(pool, key=lambda c: c.objective if admissible_cands else c.reconstruction)
    return MultiStartResult(
        model=models[winner.index],
        best_index=winner.index,
        candidates=tuple(candidates),
    )


def suggest_weight_grid(
    X: np.ndarray,
    n_components: int,
    regularizers: Sequence[Regularizer],
    *,
    optimization: Optional[OptimizationConfig] = None,
    n_weights: int = 7,
    mask: Optional[np.ndarray] = None,
    device: str | torch.device = "cpu",
    random_state: Optional[int] = None,
) -> tuple[tuple[float, ...], tuple[np.ndarray, np.ndarray], float]:
    """Generate a data-calibrated log-spaced regularization weight grid.

    Parameters
    ----------
    X : np.ndarray
        Non-negative sample-by-feature data matrix.
    n_components : int
        Factorisation rank.
    regularizers : sequence of Regularizer
        Objective regularizers whose relative weights define the path ray.
    optimization : OptimizationConfig, optional
        Numerical settings.
    n_weights : int, default=7
        Number of positive grid weights.
    mask : np.ndarray, optional
        Optional entrywise observation mask in ``[0, 1]``.
    device : str or torch.device, default="cpu"
        Device used for exact evaluation and fallback baseline fitting.
    random_state : int, optional
        Seed for the baseline initialization.

    Returns
    -------
    weights, baseline_factors, baseline_reconstruction : tuple
        Suggested log-spaced weights, unregularized baseline ``(W_0, H_0)``,
        and its reconstruction loss.
    """
    if n_weights <= 0:
        raise ValueError("n_weights must be positive")
    data = _validate_data(X)
    config = optimization or OptimizationConfig()
    config.validate()
    obs_count, mean_sq, rms_x = _data_stats(data, mask)
    w0, h0 = _fast_baseline_fit(
        data, n_components, config, mask=mask, device=device, random_state=random_state
    )
    baseline_recon, raw_pens = _evaluate_exact_factors(
        data, w0, h0, regularizers, config, mask=mask, device=device
    )
    ratios = _weight_ratios(regularizers)
    eff_mults = _effective_multipliers(regularizers, ratios, config, obs_count, rms_x)
    r0 = float(sum(abs(m * p) for m, p in zip(eff_mults, raw_pens)))
    if r0 <= 1e-12:
        rng = np.random.default_rng(0 if random_state is None else random_state)
        h_rand = rng.uniform(0.0, 1.0, size=h0.shape)
        w_rand = np.maximum(w0, 1e-3)
        if config.basis_constraint in {"unit_max", "scale", "scale_compensated"}:
            w_rand, h_rand = rescale_components_preserving_product(w_rand, h_rand)
        _, rand_pens = _evaluate_exact_factors(
            data, w_rand, h_rand, regularizers, config, mask=mask, device=device
        )
        r0 = float(sum(abs(m * p) for m, p in zip(eff_mults, rand_pens)))
    mean_sq_scaled = mean_sq * obs_count if config.reconstruction == "squared_frobenius" else mean_sq
    e_scale = max(baseline_recon, 1e-3 * mean_sq_scaled, 1e-12)
    lambda_center = e_scale / max(r0, 1e-8)
    grid = np.geomspace(1e-2 * lambda_center, 10.0 * lambda_center, n_weights)
    return tuple(float(v) for v in grid), (w0, h0), baseline_recon


def _lower_envelope_breakpoints(
    candidates: Sequence[PathCandidate],
    eff_mults: np.ndarray,
    w_max: float,
) -> tuple[float, ...]:
    """Compute exact piecewise-linear lower-envelope breakpoints on ``[0, w_max]``."""
    lines: list[tuple[float, float]] = [
        (
            float(c.reconstruction),
            float(np.dot(eff_mults, np.asarray(c.penalties, dtype=float))),
        )
        for c in candidates
    ]
    if len(lines) < 2:
        return ()
    # Sort by decreasing slope r_i, breaking ties by smaller intercept E_i.
    lines.sort(key=lambda pair: (-pair[1], pair[0]))
    unique_lines: list[tuple[float, float]] = []
    for e_val, r_val in lines:
        if not unique_lines:
            unique_lines.append((e_val, r_val))
            continue
        _, prev_r = unique_lines[-1]
        if abs(r_val - prev_r) <= 1e-14 * max(1.0, abs(prev_r)):
            continue
        unique_lines.append((e_val, r_val))
    if len(unique_lines) < 2:
        return ()
    stack: list[tuple[float, float, float]] = []
    for e_val, r_val in unique_lines:
        while stack:
            e_top, r_top, start_top = stack[-1]
            w_int = (e_val - e_top) / (r_top - r_val)
            if w_int <= start_top + 1e-14 * max(1.0, abs(start_top)):
                stack.pop()
            else:
                stack.append((e_val, r_val, w_int))
                break
        if not stack:
            stack.append((e_val, r_val, -math.inf))
    return tuple(
        float(sw)
        for _, _, sw in stack[1:]
        if math.isfinite(sw) and 0.0 <= sw <= w_max * (1.0 + 1e-12)
    )


def regularization_path(
    X: np.ndarray,
    n_components: int,
    regularizers: Sequence[Regularizer],
    *,
    weights: Optional[Sequence[float]] = None,
    n_weights: int = 7,
    optimization: Optional[OptimizationConfig] = None,
    directions: Sequence[Literal["up", "down"]] = ("up",),
    noise_factor: float = 0.25,
    reconstruction_floor: float = 1e-3,
    mask: Optional[np.ndarray] = None,
    device: str | torch.device = "cpu",
    random_state: Optional[int] = None,
) -> RegularizationPathResult:
    """Trace a warm-started regularization path with exact lower-envelope rescoring.

    Parameters
    ----------
    X : np.ndarray
        Non-negative sample-by-feature data matrix.
    n_components : int
        Factorisation rank.
    regularizers : sequence of Regularizer
        Regularizer terms defining the penalty ray.
    weights : sequence of float, optional
        Explicit candidate weights (or global multipliers when multiple terms
        are supplied). Automatically calibrated when omitted.
    n_weights : int, default=7
        Number of auto-generated candidate weights.
    optimization : OptimizationConfig, optional
        Numerical settings used along the path.
    directions : sequence of {"up", "down"}, default=("up",)
        Warm-start sweep directions.
    noise_factor : float, default=0.25
        Fraction of the DoF-adjusted noise surplus added to baseline
        reconstruction loss to form the admissibility budget.
    reconstruction_floor : float, default=1e-3
        Minimum relative floor (times ``mean(X^2)``) for the budget.
    mask : np.ndarray, optional
        Optional entrywise observation mask in ``[0, 1]``.
    device : str or torch.device, default="cpu"
        Fitting device.
    random_state : int, optional
        Seed for reproducible initialization.

    Returns
    -------
    RegularizationPathResult
        Collected candidates, exact lower-envelope winners, and breakpoints.
    """
    data = _validate_data(X)
    regs = tuple(regularizers)
    if not regs:
        raise ValueError("regularizers must be non-empty for regularization_path")
    config = optimization or OptimizationConfig.adaptive()
    config.validate()
    obs_count, mean_sq, rms_x = _data_stats(data, mask)
    ratios = _weight_ratios(regs)
    eff_mults = _effective_multipliers(regs, ratios, config, obs_count, rms_x)

    if weights is None:
        grid, (w0, h0), baseline_recon = suggest_weight_grid(
            data,
            n_components,
            regs,
            optimization=config,
            n_weights=n_weights,
            mask=mask,
            device=device,
            random_state=random_state,
        )
    else:
        grid_list = sorted(set(float(w) for w in weights))
        if not grid_list or any(not math.isfinite(w) or w < 0.0 for w in grid_list):
            raise ValueError("weights must be non-empty, finite, and non-negative")
        grid = tuple(grid_list)
        w0, h0 = _fast_baseline_fit(
            data, n_components, config, mask=mask, device=device, random_state=random_state
        )
        baseline_recon, _ = _evaluate_exact_factors(
            data, w0, h0, (), config, mask=mask, device=device
        )

    recon_budget = _compute_reconstruction_budget(
        baseline_recon,
        data.shape,
        n_components,
        config,
        obs_count,
        mean_sq,
        noise_factor=noise_factor,
        reconstruction_floor=reconstruction_floor,
    )

    candidates: list[PathCandidate] = []
    direct_best: dict[int, int] = {}

    # Include the unregularized baseline candidate at weight 0.
    base_e, base_pens = _evaluate_exact_factors(
        data, w0, h0, regs, config, mask=mask, device=device
    )
    candidates.append(
        PathCandidate(
            coefficients=w0.copy(),
            components=h0.copy(),
            reconstruction=base_e,
            penalties=base_pens,
            source_weight=0.0,
            objective_at_source=base_e,
            is_admissible=base_e <= recon_budget,
            label="baseline",
        )
    )

    def fit_at_weight(
        w_val: float,
        init_pair: tuple[np.ndarray, np.ndarray],
        label: str,
        *,
        max_iter_override: Optional[int] = None,
        immediate: bool = False,
    ) -> PathCandidate:
        scaled_regs = _clone_regularizers_with_scale(regs, w_val, ratios)
        step_cfg = config if max_iter_override is None else replace(config, max_iter=max_iter_override)
        scaled_regs = _adjust_regularizer_schedules(
            scaled_regs, step_cfg.max_iter, immediate=immediate
        )
        if step_cfg.solver == "variable_projection":
            if isinstance(step_cfg.joint_warmup, int) and step_cfg.joint_warmup >= step_cfg.max_iter:
                step_cfg = replace(step_cfg, joint_warmup=max(0, step_cfg.max_iter - 1))
            elif step_cfg.joint_warmup == "auto" and step_cfg.max_iter < 2:
                step_cfg = replace(step_cfg, joint_warmup=0)
        # Ensure we keep the best exact iterate along each warm-started step.
        step_cfg = replace(step_cfg, keep_best=True)
        model = TopologicalNMF(
            n_components,
            regularizers=scaled_regs,
            optimization=step_cfg,
            device=device,
            random_state=random_state,
        ).fit(data, initial_factors=init_pair, mask=mask)
        assert model.coefficients_ is not None and model.components_ is not None
        e_val, pens = _evaluate_exact_factors(
            data, model.coefficients_, model.components_, regs, config, mask=mask, device=device
        )
        obj_val = float(e_val + w_val * np.dot(eff_mults, np.asarray(pens, dtype=float)))
        return PathCandidate(
            coefficients=model.coefficients_.copy(),
            components=model.components_.copy(),
            reconstruction=e_val,
            penalties=pens,
            source_weight=w_val,
            objective_at_source=obj_val,
            is_admissible=e_val <= recon_budget,
            label=label,
        )

    def score_candidate(cand: PathCandidate, w_val: float) -> float:
        return float(cand.reconstruction + w_val * np.dot(eff_mults, np.asarray(cand.penalties, dtype=float)))

    if "up" in directions:
        current_pair = (w0, h0)
        for idx, w_val in enumerate(grid):
            cand = fit_at_weight(w_val, current_pair, f"up[{idx}]", immediate=False)
            cand_idx = len(candidates)
            candidates.append(cand)
            direct_best[idx] = cand_idx
            if cand.is_admissible:
                current_pair = (cand.coefficients, cand.components)

    if "down" in directions:
        admissible_up = [c for c in candidates if c.is_admissible and c.source_weight > 0.0]
        if admissible_up:
            top = max(admissible_up, key=lambda c: c.source_weight)
            current_pair = (top.coefficients, top.components)
        else:
            current_pair = (candidates[-1].coefficients, candidates[-1].components)
        for idx in range(len(grid) - 1, -1, -1):
            w_val = grid[idx]
            cand = fit_at_weight(w_val, current_pair, f"down[{idx}]", immediate=False)
            candidates.append(cand)
            if cand.is_admissible:
                current_pair = (cand.coefficients, cand.components)

    def admissible_pool() -> list[int]:
        adm = [i for i, c in enumerate(candidates) if c.is_admissible]
        return adm if adm else list(range(len(candidates)))

    # Cross-rescore and polish where an admissible candidate from another weight beats the direct fit.
    polish_steps = max(40, config.max_iter // 4)
    for idx, w_val in enumerate(grid):
        pool = admissible_pool()
        best_i = min(pool, key=lambda i: score_candidate(candidates[i], w_val))
        best_score = score_candidate(candidates[best_i], w_val)
        dir_idx = direct_best.get(idx)
        if dir_idx is not None and dir_idx != best_i:
            dir_score = score_candidate(candidates[dir_idx], w_val)
            ref = max(abs(best_score), abs(dir_score), 1e-12)
            if best_score < dir_score - 1e-10 * ref or not candidates[dir_idx].is_admissible:
                cand_best = candidates[best_i]
                polished = fit_at_weight(
                    w_val,
                    (cand_best.coefficients, cand_best.components),
                    f"polish[{idx}]",
                    max_iter_override=polish_steps,
                    immediate=True,
                )
                candidates.append(polished)

    has_negative = any(p < -1e-12 for c in candidates for p in c.penalties)
    # Use the unrestricted global minimizer over ALL collected candidates so
    # genuinely over-regularized weights remain visibly marked inadmissible.
    all_ids = list(range(len(candidates)))
    envelope_indices: list[int] = []
    envelope_objectives: list[float] = []
    for w_val in grid:
        best_i = min(all_ids, key=lambda i: score_candidate(candidates[i], w_val))
        envelope_indices.append(best_i)
        envelope_objectives.append(score_candidate(candidates[best_i], w_val))

    breakpoints = _lower_envelope_breakpoints(candidates, eff_mults, grid[-1])

    return RegularizationPathResult(
        weights=grid,
        candidates=tuple(candidates),
        envelope_indices=tuple(envelope_indices),
        envelope_objectives=tuple(envelope_objectives),
        breakpoints=breakpoints,
        baseline_reconstruction=baseline_recon,
        reconstruction_budget=recon_budget,
        has_negative_penalty=has_negative,
    )


def _make_block_cv_masks(
    shape: tuple[int, int],
    *,
    n_folds: int = 3,
    holdout_fraction: float = 0.15,
    random_state: Optional[int] = None,
) -> list[np.ndarray]:
    """Generate boolean holdout masks from contiguous 2-D blocks."""
    n_rows, n_cols = shape
    rng = np.random.default_rng(random_state)
    bh = max(1, min(n_rows, max(1, n_rows // 4)))
    bw = max(1, min(n_cols, max(1, n_cols // 4)))
    blocks: list[tuple[int, int, int, int]] = []
    for r0 in range(0, n_rows, bh):
        for c0 in range(0, n_cols, bw):
            blocks.append((r0, min(n_rows, r0 + bh), c0, min(n_cols, c0 + bw)))
    order = rng.permutation(len(blocks))
    target = max(1, int(round(holdout_fraction * n_rows * n_cols)))
    masks: list[np.ndarray] = []
    for fold in range(n_folds):
        holdout = np.zeros(shape, dtype=bool)
        row_obs = np.full(n_rows, n_cols, dtype=int)
        col_obs = np.full(n_cols, n_rows, dtype=int)
        min_row = max(1, (n_cols + 1) // 2)
        min_col = max(1, (n_rows + 1) // 2)
        for offset in range(len(order)):
            b_idx = int(order[(fold * max(1, len(order) // n_folds) + offset) % len(order)])
            r0, r1, c0, c1 = blocks[b_idx]
            if holdout[r0:r1, c0:c1].all():
                continue
            new_row = row_obs[r0:r1] - (c1 - c0)
            new_col = col_obs[c0:c1] - (r1 - r0)
            if np.any(new_row < min_row) or np.any(new_col < min_col):
                continue
            holdout[r0:r1, c0:c1] = True
            row_obs[r0:r1] = new_row
            col_obs[c0:c1] = new_col
            if int(holdout.sum()) >= target:
                break
        if not holdout.any():
            r0, c0 = int(rng.integers(0, n_rows)), int(rng.integers(0, n_cols))
            holdout[r0, c0] = True
        masks.append(holdout)
    return masks


def _select_pareto_knee(
    weights: Sequence[float],
    candidates: Sequence[PathCandidate],
    envelope_indices: Sequence[int],
    admissible_positions: Sequence[int],
    eff_mults: np.ndarray,
) -> int:
    """Select the knee position along the normalized reconstruction--penalty trade-off."""
    del weights
    if len(admissible_positions) <= 2:
        return admissible_positions[-1]
    recons = np.array(
        [candidates[envelope_indices[p]].reconstruction for p in admissible_positions],
        dtype=float,
    )
    pens = np.array(
        [
            float(np.dot(eff_mults, np.asarray(candidates[envelope_indices[p]].penalties, dtype=float)))
            for p in admissible_positions
        ],
        dtype=float,
    )
    r_span = recons.max() - recons.min()
    p_span = pens.max() - pens.min()
    if r_span <= 1e-15 or p_span <= 1e-15:
        return admissible_positions[-1]
    x = (recons - recons.min()) / r_span
    y = (pens - pens.min()) / p_span
    p0 = np.array([x[0], y[0]])
    p1 = np.array([x[-1], y[-1]])
    line = p1 - p0
    norm = float(np.linalg.norm(line))
    if norm <= 1e-15:
        return admissible_positions[-1]
    pts = np.stack([x, y], axis=1)
    # Signed distance favoring points strictly below the chord (lower penalty for given recon).
    cross = line[0] * (pts[:, 1] - p0[1]) - line[1] * (pts[:, 0] - p0[0])
    dist = -cross / norm
    best_rel = int(np.argmax(dist))
    if dist[best_rel] <= 1e-6:
        return admissible_positions[-1]
    return admissible_positions[best_rel]


def _model_from_candidate(
    data: np.ndarray,
    n_components: int,
    cand: PathCandidate,
    selected_regs: Sequence[Regularizer],
    final_cfg: OptimizationConfig,
    *,
    device: str | torch.device,
    random_state: Optional[int],
) -> TopologicalNMF:
    """Wrap an existing feasible candidate in a fitted ``TopologicalNMF`` instance."""
    wrap_cfg = replace(
        final_cfg,
        max_iter=1,
        learning_rate=1e-12,
        joint_warmup=0 if final_cfg.solver == "variable_projection" else final_cfg.joint_warmup,
        patience=0,
        keep_best=True,
        lr_schedule="constant",
        pairing_cache_tolerance=0.0,
        pairing_cache_max_steps=1,
        revive_dead_components=False,
        backtracking=False,
        optimizer_options=(
            {k: v for k, v in final_cfg.optimizer_options.items() if k != "lr"}
            if final_cfg.optimizer_options
            else {}
        ),
    )
    wrap_regs = _adjust_regularizer_schedules(selected_regs, 1, immediate=True)
    return TopologicalNMF(
        n_components,
        regularizers=wrap_regs,
        optimization=wrap_cfg,
        device=device,
        random_state=random_state,
    ).fit(data, initial_factors=(cand.coefficients, cand.components))


def select_regularization_weight(
    X: np.ndarray,
    n_components: int,
    regularizers: Sequence[Regularizer],
    *,
    weights: Optional[Sequence[float]] = None,
    n_weights: int = 7,
    criterion: SelectionCriterion = "auto",
    optimization: Optional[OptimizationConfig] = None,
    n_starts: int = 2,
    cv_folds: int = 3,
    directions: Sequence[Literal["up", "down"]] = ("up",),
    device: str | torch.device = "cpu",
    random_state: Optional[int] = None,
) -> RegularizationPathResult:
    """Select a regularization weight without ground-truth atoms.

    Parameters
    ----------
    X : np.ndarray
        Non-negative sample-by-feature data matrix.
    n_components : int
        Factorisation rank.
    regularizers : sequence of Regularizer
        Regularizer terms defining the penalty ray.
    weights : sequence of float, optional
        Explicit candidate weights or global multipliers.
    n_weights : int, default=7
        Number of auto-generated log-spaced weights.
    criterion : {"auto", "masked_cv", "noise_budget", "pareto"}, default="auto"
        Unsupervised selection rule. ``"auto"`` uses block-masked
        cross-validation when ``X`` is large enough, else ``"noise_budget"``.
    optimization : OptimizationConfig, optional
        Numerical settings.
    n_starts : int, default=2
        Starts used when fitting the final selected model.
    cv_folds : int, default=3
        Number of block-masked folds for ``criterion="masked_cv"``.
    directions : sequence of {"up", "down"}, default=("up",)
        Warm-start sweep directions for the full-data path.
    device : str or torch.device, default="cpu"
        Fitting device.
    random_state : int, optional
        Seed for reproducibility.

    Returns
    -------
    RegularizationPathResult
        Path result populated with ``selected_weight``, ``selected_index``,
        ``selected_model``, ``criterion``, and (when applicable) ``cv_scores``.
    """
    data = _validate_data(X)
    regs = tuple(regularizers)
    if not regs:
        raise ValueError("regularizers must be non-empty for select_regularization_weight")
    if criterion not in {"auto", "masked_cv", "noise_budget", "pareto"}:
        raise ValueError(f"unknown selection criterion: {criterion!r}")
    config = optimization or OptimizationConfig.adaptive()
    config.validate()
    ratios = _weight_ratios(regs)
    obs_count, _, rms_x = _data_stats(data, None)
    eff_mults = _effective_multipliers(regs, ratios, config, obs_count, rms_x)

    resolved: str = criterion
    if resolved == "auto":
        if data.shape[0] >= max(6, n_components + 2) and data.shape[1] >= max(6, n_components + 2):
            resolved = "masked_cv"
        else:
            resolved = "noise_budget"

    path_res = regularization_path(
        data,
        n_components,
        regs,
        weights=weights,
        n_weights=n_weights,
        optimization=config,
        directions=directions,
        device=device,
        random_state=random_state,
    )
    adm_positions = [
        pos for pos, cid in enumerate(path_res.envelope_indices) if path_res.candidates[cid].is_admissible
    ]
    if not adm_positions:
        least_violating = int(
            np.argmin([path_res.candidates[cid].reconstruction for cid in path_res.envelope_indices])
        )
        adm_positions = [least_violating]

    cv_scores: Optional[dict[str, np.ndarray]] = None
    if resolved == "masked_cv":
        holdouts = _make_block_cv_masks(data.shape, n_folds=cv_folds, random_state=random_state)
        fold_mse = np.empty((len(holdouts), len(path_res.weights)), dtype=float)
        cv_max_iter = min(config.max_iter, 250)
        cv_warmup = config.joint_warmup
        if isinstance(cv_warmup, int) and cv_warmup >= cv_max_iter:
            cv_warmup = max(0, cv_max_iter - 1)
        cv_cfg = replace(
            config,
            max_iter=cv_max_iter,
            joint_warmup=cv_warmup,
            patience=min(config.patience, 40) if config.patience > 0 else 40,
            lr_patience=min(config.lr_patience, 30),
        )
        for fold_idx, holdout in enumerate(holdouts):
            train_mask = (~holdout).astype(float)
            fold_path = regularization_path(
                data,
                n_components,
                regs,
                weights=path_res.weights,
                optimization=cv_cfg,
                directions=("up",),
                mask=train_mask,
                device=device,
                random_state=None if random_state is None else int(random_state + fold_idx * 97),
            )
            for w_pos, cid in enumerate(fold_path.envelope_indices):
                cand = fold_path.candidates[cid]
                pred = cand.coefficients @ cand.components
                fold_mse[fold_idx, w_pos] = float(np.mean(np.square(pred[holdout] - data[holdout])))
        mean_mse = fold_mse.mean(axis=0)
        se_mse = fold_mse.std(axis=0, ddof=1) / math.sqrt(len(holdouts)) if len(holdouts) > 1 else np.zeros_like(mean_mse)
        best_pos = min(adm_positions, key=lambda p: float(mean_mse[p]))
        limit = float(mean_mse[best_pos] + se_mse[best_pos])
        within_1se = [p for p in adm_positions if float(mean_mse[p]) <= limit + 1e-15]
        selected_pos = max(within_1se) if within_1se else best_pos
        cv_scores = {"mean_mse": mean_mse, "se_mse": se_mse, "fold_mse": fold_mse}
    elif resolved == "noise_budget":
        selected_pos = adm_positions[-1]
    else:  # pareto
        selected_pos = _select_pareto_knee(
            path_res.weights,
            path_res.candidates,
            path_res.envelope_indices,
            adm_positions,
            eff_mults,
        )

    selected_weight = path_res.weights[selected_pos]
    selected_regs = _clone_regularizers_with_scale(regs, selected_weight, ratios)
    env_cand = path_res.candidates[path_res.envelope_indices[selected_pos]]
    final_cfg = replace(config, keep_best=True)
    warm_regs = _adjust_regularizer_schedules(selected_regs, final_cfg.max_iter, immediate=True)
    warm_model = TopologicalNMF(
        n_components,
        regularizers=warm_regs,
        optimization=final_cfg,
        device=device,
        random_state=random_state,
    ).fit(data, initial_factors=(env_cand.coefficients, env_cand.components))
    assert warm_model.coefficients_ is not None and warm_model.components_ is not None
    warm_e, warm_pens = _evaluate_exact_factors(
        data, warm_model.coefficients_, warm_model.components_, selected_regs, final_cfg, device=device
    )
    warm_obj = warm_e + sum(warm_model.effective_weights_.get(t.name, t.weight) * p for t, p in zip(selected_regs, warm_pens))
    warm_ok = (not env_cand.is_admissible) or (warm_e <= path_res.reconstruction_budget)
    if not warm_ok:
        warm_model = _model_from_candidate(
            data,
            n_components,
            env_cand,
            selected_regs,
            final_cfg,
            device=device,
            random_state=random_state,
        )
        assert warm_model.coefficients_ is not None and warm_model.components_ is not None
        warm_e, warm_pens = _evaluate_exact_factors(
            data, warm_model.coefficients_, warm_model.components_, selected_regs, final_cfg, device=device
        )
        warm_obj = warm_e + sum(
            warm_model.effective_weights_.get(t.name, t.weight) * p for t, p in zip(selected_regs, warm_pens)
        )

    selected_model = warm_model
    if n_starts > 1:
        ms = fit_multistart(
            data,
            n_components,
            regularizers=selected_regs,
            optimization=final_cfg,
            n_starts=n_starts,
            device=device,
            random_state=random_state,
        )
        ms_model = ms.model
        assert ms_model.coefficients_ is not None and ms_model.components_ is not None
        ms_e, ms_pens = _evaluate_exact_factors(
            data, ms_model.coefficients_, ms_model.components_, selected_regs, final_cfg, device=device
        )
        ms_obj = ms_e + sum(ms_model.effective_weights_.get(t.name, t.weight) * p for t, p in zip(selected_regs, ms_pens))
        ms_ok = (not env_cand.is_admissible) or (ms_e <= path_res.reconstruction_budget)
        if ms_ok and ms_obj < warm_obj:
            selected_model = ms_model

    return replace(
        path_res,
        selected_weight=selected_weight,
        selected_index=selected_pos,
        selected_model=selected_model,
        criterion=resolved,
        cv_scores=cv_scores,
    )


def select_n_components(
    X: np.ndarray,
    ranks: Optional[Sequence[int]] = None,
    *,
    n_folds: int = 3,
    n_repeats: int = 4,
    noise_level: float = 0.05,
    random_state: Optional[int] = None,
) -> RankSelectionResult:
    """Select factorisation rank via block-masked CV and perturbation stability.

    Parameters
    ----------
    X : np.ndarray
        Non-negative sample-by-feature data matrix.
    ranks : sequence of int, optional
        Candidate ranks. Defaults to ``range(2, min(8, min(X.shape)) + 1)``
        (or ``(1,)`` when ``min(X.shape) == 1``).
    n_folds : int, default=3
        Number of block-masked cross-validation folds.
    n_repeats : int, default=4
        Number of perturbed fits used to measure basis stability.
    noise_level : float, default=0.05
        Relative Gaussian perturbation scale for stability evaluation.
    random_state : int, optional
        Seed for reproducible folds and perturbations.

    Returns
    -------
    RankSelectionResult
        Selected rank and per-rank CV/stability summaries.
    """
    data = _validate_data(X)
    min_dim = min(data.shape)
    if ranks is None:
        if min_dim == 1:
            cand_ranks = [1]
        else:
            cand_ranks = list(range(2, min(8, min_dim) + 1))
    else:
        cand_ranks = [int(r) for r in ranks]
        if not cand_ranks or any(r <= 0 for r in cand_ranks):
            raise ValueError("ranks must contain positive integers")

    holdouts = _make_block_cv_masks(data.shape, n_folds=n_folds, random_state=random_state)
    rng = np.random.default_rng(random_state)
    data_rms = float(np.sqrt(np.mean(np.square(data))))
    perturb_scale = noise_level * (data_rms if data_rms > 0.0 else 1.0)
    perturbed_sets = [
        np.maximum(0.0, data + rng.normal(0.0, perturb_scale, size=data.shape))
        for _ in range(max(2, n_repeats))
    ]
    cv_cfg = OptimizationConfig(solver="scaled_gradient", max_iter=250, patience=30, keep_best=True)
    stab_cfg = OptimizationConfig(solver="scaled_gradient", max_iter=200, patience=25, keep_best=True)

    candidates: list[RankCandidate] = []
    for rank in cand_ranks:
        fold_rmses: list[float] = []
        for fold_idx, holdout in enumerate(holdouts):
            train_mask = (~holdout).astype(float)
            model = TopologicalNMF(
                rank,
                optimization=cv_cfg,
                random_state=None if random_state is None else int(random_state + fold_idx * 31 + rank),
            ).fit(data, mask=train_mask)
            assert model.coefficients_ is not None and model.components_ is not None
            pred = model.coefficients_ @ model.components_
            fold_rmses.append(float(np.sqrt(np.mean(np.square(pred[holdout] - data[holdout])))))
        rmse_arr = np.asarray(fold_rmses, dtype=float)
        rmse_mean = float(rmse_arr.mean())
        rmse_se = float(rmse_arr.std(ddof=1) / math.sqrt(len(rmse_arr))) if len(rmse_arr) > 1 else 0.0

        bases: list[np.ndarray] = []
        for rep_idx, x_pert in enumerate(perturbed_sets):
            m_rep = TopologicalNMF(
                rank,
                optimization=stab_cfg,
                random_state=None if random_state is None else int(random_state + rep_idx * 101 + rank),
            ).fit(x_pert)
            assert m_rep.components_ is not None
            bases.append(m_rep.components_)
        stability = float(basis_stability_score(bases))
        candidates.append(
            RankCandidate(
                rank=rank,
                cv_rmse_mean=rmse_mean,
                cv_rmse_se=rmse_se,
                stability=stability,
            )
        )

    best_cv = min(candidates, key=lambda c: c.cv_rmse_mean)
    limit = best_cv.cv_rmse_mean + best_cv.cv_rmse_se
    within_1se = [c for c in candidates if c.cv_rmse_mean <= limit + 1e-12]
    selected = max(within_1se, key=lambda c: (c.stability, -c.rank))
    return RankSelectionResult(selected_rank=selected.rank, candidates=tuple(candidates))


__all__ = [
    "MultiStartCandidate",
    "MultiStartResult",
    "PathCandidate",
    "RankCandidate",
    "RankSelectionResult",
    "RegularizationPathResult",
    "SelectionCriterion",
    "SlidingWindowSuggestion",
    "fit_multistart",
    "regularization_path",
    "select_n_components",
    "select_regularization_weight",
    "suggest_sliding_window",
    "suggest_weight_grid",
]
