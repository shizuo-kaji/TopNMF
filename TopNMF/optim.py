"""Initialization, projection, and inference utilities for NMF."""

from __future__ import annotations

from math import sqrt
from typing import TypeVar

import numpy as np
import torch

from .config import BasisConstraint, ReconstructionLoss


def initialize_nmf(
    matrix: np.ndarray,
    n_components: int,
    *,
    method: str = "nndsvda",
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Initialize non-negative factors without relying on private APIs.

    Parameters
    ----------
    matrix : np.ndarray
        Non-negative sample-by-feature matrix.
    n_components : int
        Factorisation rank.
    method : {"random", "nndsvd", "nndsvda", "nndsvdar"}
        Initialisation strategy. When the requested rank exceeds the
        numerical rank, the NNDSVD variants seed additional components from
        positive reconstruction residuals. The average-fill variants use
        the data mean in units where the maximum observation is one, then
        scale both factors back by the square root of that maximum.
    random_state : int, optional
        Seed for local random draws.

    Returns
    -------
    coefficients, components : tuple of np.ndarray
        Initial factors with shapes ``(n_samples, n_components)`` and
        ``(n_components, n_features)``.
    """
    data = np.asarray(matrix, dtype=float)
    if data.ndim != 2 or min(data.shape) == 0:
        raise ValueError("matrix must be non-empty and two-dimensional")
    if n_components <= 0:
        raise ValueError("n_components must be positive")
    if np.any(data < 0) or not np.isfinite(data).all():
        raise ValueError("matrix must be finite and non-negative")
    data_max = float(data.max())
    if data_max != 0.0 and data_max != 1.0:
        data = data / data_max
    factor_scale = np.sqrt(data_max)
    rng = np.random.default_rng(random_state)
    if method == "random":
        scale = factor_scale * np.sqrt(float(data.mean()) / n_components)
        return (
            rng.random((data.shape[0], n_components)) * scale,
            rng.random((n_components, data.shape[1])) * scale,
        )
    if method not in {"nndsvd", "nndsvda", "nndsvdar"}:
        raise ValueError(f"unknown NMF initialisation: {method!r}")
    if n_components > min(data.shape):
        raise ValueError("NNDSVD requires n_components <= min(matrix.shape)")

    left, singular_values, right_t = np.linalg.svd(data, full_matrices=False)
    coefficients = np.zeros((data.shape[0], n_components), dtype=float)
    components = np.zeros((n_components, data.shape[1]), dtype=float)
    if singular_values[0] == 0:
        return coefficients, components
    relative_cutoff = max(data.shape) * np.finfo(data.dtype).eps
    singular_cutoff = singular_values[0] * relative_cutoff
    rank = int(np.count_nonzero(singular_values[:n_components] > singular_cutoff))
    coefficients[:, 0] = np.sqrt(singular_values[0]) * np.abs(left[:, 0])
    components[0] = np.sqrt(singular_values[0]) * np.abs(right_t[0])
    for index in range(1, rank):
        left_positive = np.maximum(left[:, index], 0.0)
        left_negative = np.maximum(-left[:, index], 0.0)
        right_positive = np.maximum(right_t[index], 0.0)
        right_negative = np.maximum(-right_t[index], 0.0)
        positive_product = np.linalg.norm(left_positive) * np.linalg.norm(right_positive)
        negative_product = np.linalg.norm(left_negative) * np.linalg.norm(right_negative)
        if positive_product >= negative_product:
            left_part, right_part, norm_product = left_positive, right_positive, positive_product
        else:
            left_part, right_part, norm_product = left_negative, right_negative, negative_product
        if norm_product <= np.finfo(float).eps:
            continue
        scale = np.sqrt(singular_values[index] * norm_product)
        coefficients[:, index] = scale * left_part / np.linalg.norm(left_part)
        components[index] = scale * right_part / np.linalg.norm(right_part)

    fill = float(data.mean())
    for factor, axis in ((coefficients[:, :rank], 0), (components[:rank], 1)):
        # Roundoff in a singular vector would otherwise evade zero filling.
        factor[factor < relative_cutoff * factor.max(axis=axis, keepdims=True)] = 0.0
        zeros = factor == 0
        if method == "nndsvda":
            factor[zeros] = fill
        elif method == "nndsvdar":
            factor[zeros] = fill / 100.0 * rng.random(np.count_nonzero(zeros))

    if rank < n_components:
        # A null singular vector is arbitrary. Its entries can become
        # order-one features after maximum-normalizing a nearly zero row.
        residual = (data - coefficients[:, :rank] @ components[:rank]) / singular_values[0]
        for index in range(rank, n_components):
            positive = np.maximum(residual, 0.0)
            norms = np.linalg.norm(positive, axis=1)
            anchor = np.argmax(norms)
            if norms[anchor] <= relative_cutoff:
                break
            direction = positive[anchor] / norms[anchor]
            # Exact non-negative least-squares coefficients on this direction.
            weights = np.maximum(residual @ direction, 0.0)
            magnitude = np.linalg.norm(weights)
            scale = np.sqrt(singular_values[0]) * np.sqrt(magnitude)
            coefficients[:, index] = (weights / magnitude) * scale
            components[index] = direction * scale
            residual -= weights[:, None] * direction
    coefficients *= factor_scale
    components *= factor_scale
    return coefficients, components


def rescale_components_preserving_product(
    coefficients: np.ndarray,
    components: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Maximum-normalize component rows without changing their product.

    A zero component is replaced by a feasible unit vector while its matching
    coefficient column is set to zero, which also preserves the product.

    Parameters
    ----------
    coefficients, components : np.ndarray
        NMF factors ``W`` and ``H``.

    Returns
    -------
    coefficients, components : tuple of np.ndarray
        New arrays satisfying ``W_new @ H_new == W @ H`` up to rounding.
    """
    weights = np.asarray(coefficients, dtype=float).copy()
    basis = np.asarray(components, dtype=float).copy()
    if weights.ndim != 2 or basis.ndim != 2 or weights.shape[1] != basis.shape[0]:
        raise ValueError("coefficient and component shapes are incompatible")
    maxima = basis.max(axis=1)
    active = maxima > 0
    basis[active] /= maxima[active, None]
    weights[:, active] *= maxima[active]
    inactive = ~active
    if inactive.any():
        basis[inactive] = 0.0
        basis[inactive, 0] = 1.0
        weights[:, inactive] = 0.0
    return weights, basis


def project_rows_max_norm(components: torch.Tensor) -> torch.Tensor:
    """Project rows onto ``{h >= 0 : max(h) = 1}`` in Euclidean distance.

    The target set is the union of the faces of the unit cube. Projection onto
    a face clips all coordinates to ``[0, 1]`` and pins that face's coordinate
    to one. A face indexed by an original row maximum is always optimal.

    Parameters
    ----------
    components : torch.Tensor
        Matrix whose rows may have arbitrary signs and scales.

    Returns
    -------
    torch.Tensor
        Projected matrix; the input is not modified.
    """
    if components.ndim != 2 or components.shape[1] == 0:
        raise ValueError("components must be a non-empty two-dimensional matrix")
    maxima = torch.argmax(components, dim=1, keepdim=True)
    return components.clamp(min=0.0, max=1.0).scatter(1, maxima, 1.0)


def scale_rows_max_norm(components: torch.Tensor) -> torch.Tensor:
    """Divide non-negative rows by their maxima.

    Every positive row keeps its shape. A zero row takes the first coordinate
    unit vector, matching the zero-row convention used by
    :func:`rescale_components_preserving_product`.

    Parameters
    ----------
    components : torch.Tensor
        Non-negative component matrix.

    Returns
    -------
    torch.Tensor
        Row-rescaled matrix.
    """
    if components.ndim != 2 or components.shape[1] == 0:
        raise ValueError("components must be a non-empty two-dimensional matrix")
    maxima = components.max(dim=1, keepdim=True).values
    positive = maxima > 0
    scaled = components / torch.where(positive, maxima, 1.0)
    unit = components.new_zeros(components.shape[1])
    unit[0] = 1.0
    return torch.where(positive, scaled, unit)


@torch.no_grad()
def constrain_basis_(
    components: torch.Tensor,
    basis_constraint: BasisConstraint,
    *,
    metric: torch.Tensor | None = None,
) -> None:
    """Return component rows to the configured feasible set in place.

    Parameters
    ----------
    components : torch.Tensor
        Matrix of proposed component rows.
    basis_constraint : BasisConstraint
        Basis constraint or rescaling rule.
    metric : torch.Tensor, optional
        Positive diagonal weights for a squared-distance projection. These
        weights affect the choice of face under the unit-maximum constraint.

    Returns
    -------
    None
        The supplied matrix contains the constrained components.
    """
    if basis_constraint == "unit_max":
        if metric is None or metric.ndim == 0:
            components.copy_(project_rows_max_norm(components))
        else:
            clipped = components.clamp(0, 1)
            # Extra squared distance for pinning a coordinate to one after
            # clipping. The piecewise form avoids subtracting large squares.
            extra = torch.where(components < 0, 1 - 2 * components, (1 - clipped).square())
            pinned = (metric * extra).argmin(dim=1, keepdim=True)
            components.copy_(clipped.scatter_(1, pinned, 1.0))
    elif basis_constraint in {"scale", "scale_compensated"}:
        components.copy_(scale_rows_max_norm(components.clamp_min(0)))
    elif basis_constraint == "clip":
        components.clamp_(0, 1)
    elif basis_constraint == "nonnegative":
        components.clamp_min_(0)
    else:
        raise ValueError(f"unknown basis constraint: {basis_constraint!r}")


@torch.no_grad()
def constrain_factors_(
    coefficients: torch.Tensor,
    components: torch.Tensor,
    basis_constraint: BasisConstraint,
    *,
    metric: torch.Tensor | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Return both NMF factors to their feasible set in place.

    For ``basis_constraint="scale_compensated"``, each basis row is divided by
    its maximum and the matching coefficient column is multiplied by the same
    scale so ``coefficients @ components`` is preserved. Any existing Adam
    moment buffers on the optimizer are rescaled accordingly.

    Parameters
    ----------
    coefficients, components : torch.Tensor
        Proposed coefficient and component factor matrices.
    basis_constraint : BasisConstraint
        Basis constraint or rescaling rule.
    metric : torch.Tensor, optional
        Positive diagonal weights for ``"unit_max"`` projection.
    optimizer : torch.optim.Optimizer, optional
        Optional optimizer whose per-parameter moment buffers should be
        rescaled under ``"scale_compensated"``.

    Returns
    -------
    None
        Both matrices are modified in place.
    """
    coefficients.clamp_min_(0)
    if basis_constraint == "scale_compensated":
        components.clamp_min_(0)
        maxima = components.max(dim=1).values
        positive = maxima > 0
        safe_s = torch.where(positive, maxima, torch.ones_like(maxima))
        unit = components.new_zeros(components.shape[1])
        unit[0] = 1.0
        components.copy_(torch.where(positive[:, None], components / safe_s[:, None], unit))
        w_mult = torch.where(positive, maxima, torch.zeros_like(maxima))
        coefficients.mul_(w_mult[None, :])
        if optimizer is not None:
            w_state = optimizer.state.get(coefficients)
            if w_state:
                for buf_name, power in (("exp_avg", 1), ("exp_avg_sq", 2)):
                    buf = w_state.get(buf_name)
                    if isinstance(buf, torch.Tensor) and buf.shape == coefficients.shape:
                        scale = safe_s.pow(power).to(dtype=buf.dtype, device=buf.device)
                        pos = positive.to(device=buf.device)
                        buf.copy_(torch.where(pos[None, :], buf / scale[None, :], torch.zeros_like(buf)))
            h_state = optimizer.state.get(components)
            if h_state:
                for buf_name, power in (("exp_avg", 1), ("exp_avg_sq", 2)):
                    buf = h_state.get(buf_name)
                    if isinstance(buf, torch.Tensor) and buf.shape == components.shape:
                        scale = safe_s.pow(power).to(dtype=buf.dtype, device=buf.device)
                        pos = positive.to(device=buf.device)
                        buf.copy_(torch.where(pos[:, None], buf * scale[:, None], torch.zeros_like(buf)))
    else:
        constrain_basis_(components, basis_constraint, metric=metric)


class ScaledGradient:
    """Projected NMF updates with curvature and regularizer-gradient scaling.

    For each factor, divide the full objective gradient by the block curvature
    of the reconstruction loss plus a coordinatewise running RMS of the
    weighted penalty gradient divided by the current displacement scale. The
    RMS uses decay 0.975 and starts at the first active gradient magnitude.
    The effective scale uses ``max(rms, |penalty_gradient|)`` so newly active
    sparse penalty coordinates cannot overshoot the displacement scale. Both
    parts of the gradient therefore keep their objective weights.

    Parameters
    ----------
    learning_rate : float
        Initial displacement scale for coordinates driven by a regularizer.
    max_iter : int
        Update budget. At fractional progress ``t``, the displacement scale is
        ``learning_rate / (1 + 9 * t**2)``.
    reconstruction : ReconstructionLoss
        Reduction for the squared residuals.
    basis_constraint : BasisConstraint
        Constraint applied to each updated basis row.
    """

    def __init__(
        self,
        learning_rate: float,
        max_iter: int,
        reconstruction: ReconstructionLoss,
        basis_constraint: BasisConstraint,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.reconstruction = reconstruction
        self.basis_constraint = basis_constraint
        self._rms_w: torch.Tensor | None = None
        self._rms_h: torch.Tensor | None = None

    def reset_state(self) -> None:
        """Clear accumulated running RMS statistics.

        Returns
        -------
        None
            Both running RMS buffers are reset to ``None``.
        """
        self._rms_w = None
        self._rms_h = None

    @staticmethod
    def _update(
        factor: torch.Tensor,
        gradient: torch.Tensor,
        gram: torch.Tensor,
        loss_scale: float,
        penalty_gradient: torch.Tensor | None,
        rms: torch.Tensor | None,
        displacement: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Take one diagonally scaled gradient step before projection.

        Parameters
        ----------
        factor, gradient : torch.Tensor
            Current factor and its reconstruction gradient.
        gram : torch.Tensor
            Rank-by-rank Gram matrix of the opposite factor.
        loss_scale : float
            Multiplier converting the Gram matrix to a block Hessian.
        penalty_gradient, rms : torch.Tensor, optional
            Weighted regularizer gradient and its previous running RMS.
        displacement : float
            Current regularization displacement scale.

        Returns
        -------
        proposal, metric, rms : tuple
            Proposed factor, diagonal metric and updated running RMS.
        """
        if gram.device.type == "mps":
            # The maximum absolute row sum bounds the spectral norm and uses
            # native Metal operations on versions without an eigensolver.
            curvature = gram.abs().sum(dim=1).amax()
        else:
            curvature = torch.linalg.eigvalsh(gram)[-1].clamp_min(0)
        metric = loss_scale * curvature
        if penalty_gradient is not None:
            penalty_gradient = penalty_gradient.to(gradient.dtype)
            abs_penalty = penalty_gradient.abs()
            if rms is None:
                rms = abs_penalty
            else:
                # hypot evaluates the RMS without squaring large gradients.
                rms = torch.hypot(sqrt(0.975) * rms, sqrt(0.025) * penalty_gradient)
            # Bound newly active sparse penalty coordinates by displacement.
            effective_rms = torch.maximum(rms, abs_penalty)
            gradient = gradient + penalty_gradient
            metric = metric + effective_rms / displacement
        # With a zero-curvature block the reconstruction gradient vanishes.
        # Coordinates with neither curvature nor penalty stay where they are.
        metric = torch.where(metric > 0, metric, torch.ones_like(metric))
        return factor - gradient / metric, metric, rms

    @torch.no_grad()
    def step(
        self,
        data: torch.Tensor,
        coefficients: torch.Tensor,
        components: torch.Tensor,
        regularization: torch.Tensor | None,
        iteration: int,
        *,
        coupled: bool = True,
        displacement_override: float | None = None,
        displacement_w_override: float | None = None,
        mask: torch.Tensor | None = None,
    ) -> None:
        """Update both factors using one evaluation of all active penalties.

        Parameters
        ----------
        data, coefficients, components : torch.Tensor
            Data and current feasible factors. The two factors are the leaves
            used to evaluate the penalty.
        regularization : torch.Tensor, optional
            Scalar sum of weighted active penalties with its autograd graph.
        iteration : int
            One-based update index within the configured budget.
        coupled : bool, default=True
            Whether an active penalty may depend jointly on both factors.
            Set to false for a sum of separately applied factor penalties.
        displacement_override : float, optional
            Explicit displacement scale replacing the default taper schedule.
        displacement_w_override : float, optional
            Optional coefficient-block displacement scale for data-unit
            covariance. Defaults to ``displacement_override`` (or the taper).
        mask : torch.Tensor, optional
            Non-negative entrywise observation weights in ``[0, 1]``.

        Returns
        -------
        None
            The supplied factors contain the updated feasible iterate.
        """
        penalty_w = penalty_h = None
        if regularization is not None and regularization.requires_grad:
            penalty_w, penalty_h = torch.autograd.grad(
                regularization, (coefficients, components), allow_unused=True
            )
        dtype = torch.promote_types(data.dtype, torch.float32)
        target, weights, basis = (tensor.to(dtype) for tensor in (data, coefficients, components))
        mask_t = None if mask is None else mask.to(dtype)
        if mask_t is None:
            loss_scale = 2 / data.numel() if self.reconstruction == "mean_squared" else 2.0
        else:
            denom = float(mask_t.sum().clamp_min(1.0).item())
            loss_scale = 2.0 / denom if self.reconstruction == "mean_squared" else 2.0
        if displacement_override is not None:
            displacement_h = float(displacement_override)
        else:
            progress = (iteration - 1) / self.max_iter
            displacement_h = self.learning_rate / (1 + 9 * progress**2)
        displacement_w = (
            float(displacement_w_override)
            if displacement_w_override is not None
            else displacement_h
        )
        gram = basis @ basis.T
        if mask_t is None:
            gradient = loss_scale * (weights @ gram - target @ basis.T)
        else:
            gradient = loss_scale * (((weights @ basis - target) * mask_t) @ basis.T)
        next_w, _, self._rms_w = self._update(
            weights, gradient, gram, loss_scale, penalty_w, self._rms_w, displacement_w
        )
        # A coupled penalty has both derivatives at the old common iterate.
        # For a single-factor prior the H gradient is valid after updating W.
        use_common_iterate = coupled and penalty_w is not None and penalty_h is not None
        basis_weights = weights if use_common_iterate else next_w.clamp_min_(0)
        gram = basis_weights.T @ basis_weights
        if mask_t is None:
            gradient = loss_scale * (basis_weights.T @ (basis_weights @ basis - target))
        else:
            gradient = loss_scale * (basis_weights.T @ ((basis_weights @ basis - target) * mask_t))
        next_h, metric, self._rms_h = self._update(
            basis, gradient, gram, loss_scale, penalty_h, self._rms_h, displacement_h
        )
        if use_common_iterate:
            # Two full simultaneous steps can overcorrect the same residual.
            # Backtrack on the exact reconstruction plus the linearized
            # regularizer, reprojecting each trial to keep the factors feasible.
            residual = weights @ basis - target
            fraction = 0.5
            for _ in range(40):
                trial_w = weights.lerp(next_w, fraction)
                trial_h = basis.lerp(next_h, fraction)
                constrain_factors_(trial_w, trial_h, self.basis_constraint, metric=metric)
                trial_residual = trial_w @ trial_h - target
                diff_sq = (trial_residual - residual) * (trial_residual + residual)
                if mask_t is not None:
                    diff_sq = diff_sq * mask_t
                rec_change = diff_sq.sum()
                change = (
                    0.5 * loss_scale * rec_change
                    + (penalty_w * (trial_w - weights)).sum()
                    + (penalty_h * (trial_h - basis)).sum()
                )
                if (torch.isfinite(change) & (change <= 0)).item():
                    next_w, next_h = trial_w, trial_h
                    break
                fraction *= 0.5
            else:
                return
        else:
            constrain_factors_(next_w, next_h, self.basis_constraint, metric=metric)
        coefficients.copy_(next_w)
        components.copy_(next_h)


_Array = TypeVar("_Array", np.ndarray, torch.Tensor)


def _restore_coefficient_scale(
    weights: _Array, sample_scales: _Array, basis_scales: _Array
) -> _Array:
    """Restore each coefficient's units without overflow in intermediate ratios.

    Parameters
    ----------
    weights : np.ndarray or torch.Tensor
        Coefficients for the normalized samples and basis.
    sample_scales, basis_scales : np.ndarray or torch.Tensor
        Non-negative sample scales and positive basis scales broadcastable
        along the sample and component axes, respectively.

    Returns
    -------
    np.ndarray or torch.Tensor
        Coefficients in the original units.
    """
    if isinstance(weights, torch.Tensor):
        dtype_info = torch.finfo(weights.dtype)
    else:
        dtype_info = np.finfo(weights.dtype)
    # The lower cutoff is the square root of the smallest subnormal.
    # The middle band's maximum ratio is the reciprocal of the smallest normal.
    lower = sqrt(float(dtype_info.tiny) * float(dtype_info.eps))
    upper = lower / float(dtype_info.tiny)
    # Split sample/basis into three bounded ratios. All nontrivial ratios
    # move the coefficient in the same direction, so even a subnormal scale
    # cannot zero or overflow an intermediate when the result is representable.
    for low, high in ((None, lower), (lower, upper), (upper, None)):
        weights = weights * (sample_scales.clip(low, high) / basis_scales.clip(low, high))
    return weights


def solve_coefficients_mu(
    matrix: torch.Tensor,
    components: torch.Tensor,
    *,
    n_iterations: int = 300,
) -> torch.Tensor:
    """Solve non-negative coefficients for a fixed basis by batched MU.

    Parameters
    ----------
    matrix : torch.Tensor
        Sample-by-feature data matrix.
    components : torch.Tensor
        Component-by-feature basis matrix.
    n_iterations : int, default=300
        Number of multiplicative updates.

    Returns
    -------
    torch.Tensor
        Non-negative sample-by-component coefficient matrix.
    """
    if matrix.ndim != 2 or components.ndim != 2 or matrix.shape[1] != components.shape[1]:
        raise ValueError("matrix and components must be feature-compatible 2-D tensors")
    if n_iterations <= 0:
        raise ValueError("n_iterations must be positive")
    if matrix.shape[1] == 0:
        raise ValueError("matrix and components must have at least one feature")
    if not matrix.is_floating_point() or matrix.dtype != components.dtype:
        raise ValueError("matrix and components must use the same floating dtype")
    if not torch.isfinite(matrix).all() or not torch.isfinite(components).all():
        raise ValueError("MU inputs must be finite")
    if torch.any(matrix < 0) or torch.any(components < 0):
        raise ValueError("MU inputs must be non-negative")

    sample_scales = matrix.amax(dim=1, keepdim=True)
    basis_scales = components.amax(dim=1, keepdim=True)
    safe_basis_scales = torch.where(basis_scales > 0, basis_scales, 1.0)
    data = matrix / torch.where(sample_scales > 0, sample_scales, 1.0)
    basis = components / safe_basis_scales
    numerator = data @ basis.T
    gram = basis @ basis.T
    coefficients = torch.ones_like(numerator)
    for _ in range(n_iterations):
        denominator = coefficients @ gram
        # A unit-maximum row has squared norm >= 1, hence this ratio
        # is bounded by one for every nonzero component.
        coefficients = (coefficients / torch.where(denominator > 0, denominator, 1.0)) * numerator
    return _restore_coefficient_scale(coefficients, sample_scales, safe_basis_scales.T)


__all__ = [
    "ScaledGradient",
    "constrain_basis_",
    "constrain_factors_",
    "initialize_nmf",
    "project_rows_max_norm",
    "rescale_components_preserving_product",
    "scale_rows_max_norm",
    "solve_coefficients_mu",
]
