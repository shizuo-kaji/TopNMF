"""Initialization, projection, and inference utilities for NMF."""

from __future__ import annotations

import numpy as np
import torch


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
        Initialisation strategy.
    random_state : int, optional
        Seed for local random draws.

    Returns
    -------
    coefficients, components : tuple of np.ndarray
        Initial factors with shapes ``(n_samples, n_components)`` and
        ``(n_components, n_features)``.
    """
    data = np.asarray(matrix, dtype=float)
    if data.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    if n_components <= 0:
        raise ValueError("n_components must be positive")
    if np.any(data < 0) or not np.isfinite(data).all():
        raise ValueError("matrix must be finite and non-negative")
    rng = np.random.default_rng(random_state)
    if method == "random":
        scale = np.sqrt(max(float(data.mean()), np.finfo(float).eps) / n_components)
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
    coefficients[:, 0] = np.sqrt(singular_values[0]) * np.abs(left[:, 0])
    components[0] = np.sqrt(singular_values[0]) * np.abs(right_t[0])
    for index in range(1, n_components):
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

    if method == "nndsvda":
        fill = float(data.mean())
        coefficients[coefficients == 0] = fill
        components[components == 0] = fill
    elif method == "nndsvdar":
        fill = float(data.mean()) / 100.0
        coefficient_zeros = coefficients == 0
        component_zeros = components == 0
        coefficients[coefficient_zeros] = fill * rng.random(np.count_nonzero(coefficient_zeros))
        components[component_zeros] = fill * rng.random(np.count_nonzero(component_zeros))
    return coefficients, components


def rescale_components_preserving_product(
    coefficients: np.ndarray,
    components: np.ndarray,
    *,
    epsilon: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Maximum-normalize component rows without changing their product.

    A zero component is replaced by a feasible unit vector while its matching
    coefficient column is set to zero, which also preserves the product.

    Parameters
    ----------
    coefficients, components : np.ndarray
        NMF factors ``W`` and ``H``.
    epsilon : float, default=1e-12
        Threshold below which a component is treated as zero.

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
    active = maxima > epsilon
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


def scale_rows_max_norm(
    components: torch.Tensor,
    epsilon: float = 1e-10,
) -> torch.Tensor:
    """Divide non-negative rows by their maxima.

    This maps scaling orbits to the unit-maximum set but is not a Euclidean
    projection and maps zero rows to zero. Use
    :func:`project_rows_max_norm` for projected optimization.

    Parameters
    ----------
    components : torch.Tensor
        Non-negative component matrix.
    epsilon : float, default=1e-10
        Denominator floor.

    Returns
    -------
    torch.Tensor
        Row-rescaled matrix.
    """
    if components.ndim != 2:
        raise ValueError("components must be two-dimensional")
    maxima = components.max(dim=1, keepdim=True).values
    return torch.where(maxima > epsilon, components / maxima, torch.zeros_like(components))


def solve_coefficients_mu(
    matrix: torch.Tensor,
    components: torch.Tensor,
    *,
    n_iterations: int = 300,
    epsilon: float = 1e-10,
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
    epsilon : float, default=1e-10
        Numerical denominator floor.

    Returns
    -------
    torch.Tensor
        Non-negative sample-by-component coefficient matrix.
    """
    if matrix.ndim != 2 or components.ndim != 2 or matrix.shape[1] != components.shape[1]:
        raise ValueError("matrix and components must be feature-compatible 2-D tensors")
    if n_iterations <= 0:
        raise ValueError("n_iterations must be positive")
    numerator = matrix @ components.T
    gram = components @ components.T
    scale = float(matrix.mean().clamp_min(epsilon).sqrt())
    coefficients = torch.full(
        (matrix.shape[0], components.shape[0]),
        scale,
        dtype=matrix.dtype,
        device=matrix.device,
    )
    for _ in range(n_iterations):
        coefficients.mul_(numerator / (coefficients @ gram).clamp_min(epsilon))
    return coefficients


__all__ = [
    "initialize_nmf",
    "project_rows_max_norm",
    "rescale_components_preserving_product",
    "scale_rows_max_norm",
    "solve_coefficients_mu",
]
