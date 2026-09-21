"""Shared factorisation metrics extracted from the example notebooks."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment, nnls
from sklearn.metrics import average_precision_score
import torch

from .regularizers import CliqueRegularizer
from .utils import compute_periodicity_score


def normalize_rows(
    matrix: np.ndarray,
    *,
    norm: Literal["max", "l2"] = "max",
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Normalize matrix rows with a safe zero-row convention.

    Parameters
    ----------
    matrix : np.ndarray
        Matrix whose first axis indexes rows.
    norm : {"max", "l2"}, default="max"
        Row scale to use.
    epsilon : float, default=1e-12
        Rows below this scale are left at zero.

    Returns
    -------
    np.ndarray
        Normalized copy.
    """
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    if norm == "max":
        scales = values.max(axis=1, keepdims=True)
    elif norm == "l2":
        scales = np.linalg.norm(values, axis=1, keepdims=True)
    else:
        raise ValueError("norm must be 'max' or 'l2'")
    return np.divide(values, scales, out=np.zeros_like(values), where=scales > epsilon)


def solve_coefficients_nnls(matrix: np.ndarray, components: np.ndarray) -> np.ndarray:
    """Fit non-negative coefficients independently for a fixed basis.

    Parameters
    ----------
    matrix : np.ndarray
        Sample-by-feature data matrix.
    components : np.ndarray
        Component-by-feature basis matrix.

    Returns
    -------
    np.ndarray
        Sample-by-component coefficient matrix.
    """
    data = np.asarray(matrix, dtype=float)
    basis = np.asarray(components, dtype=float)
    if data.ndim != 2 or basis.ndim != 2:
        raise ValueError("matrix and components must be two-dimensional")
    if data.shape[1] != basis.shape[1]:
        raise ValueError("matrix and components must have the same feature count")
    if np.any(data < 0) or np.any(basis < 0):
        raise ValueError("NNLS inputs must be non-negative")
    return np.vstack([nnls(basis.T, row)[0] for row in data])


def reconstruction_rmse(
    matrix: np.ndarray,
    coefficients: np.ndarray,
    components: np.ndarray,
) -> float:
    """Compute pooled entrywise reconstruction RMSE.

    Parameters
    ----------
    matrix, coefficients, components : np.ndarray
        Matrices ``X``, ``W``, and ``H`` in ``X ~= W @ H`` orientation.

    Returns
    -------
    float
        ``sqrt(mean((X - W @ H) ** 2))`` over all entries.
    """
    data = np.asarray(matrix, dtype=float)
    residual = data - np.asarray(coefficients, dtype=float) @ np.asarray(components, dtype=float)
    if residual.shape != data.shape:
        raise ValueError("factor shapes do not reconstruct the data shape")
    return float(np.sqrt(np.mean(np.square(residual))))


def positive_entry_rmse(
    matrix: np.ndarray,
    coefficients: np.ndarray,
    components: np.ndarray,
) -> float:
    """Compute RMSE only where the observed matrix is positive.

    Parameters
    ----------
    matrix, coefficients, components : np.ndarray
        Matrices ``X``, ``W``, and ``H``.

    Returns
    -------
    float
        Root mean squared residual over positive entries.
    """
    data = np.asarray(matrix, dtype=float)
    reconstruction = np.asarray(coefficients, dtype=float) @ np.asarray(components, dtype=float)
    if reconstruction.shape != data.shape:
        raise ValueError("factor shapes do not reconstruct the data shape")
    positive = data > 0
    if not np.any(positive):
        raise ValueError("positive-entry RMSE is undefined for an all-zero matrix")
    return float(np.sqrt(np.mean(np.square(data[positive] - reconstruction[positive]))))


def sampled_average_precision(
    matrix: np.ndarray,
    coefficients: np.ndarray,
    components: np.ndarray,
    *,
    negative_ratio: int = 10,
    random_state: int = 0,
) -> float:
    """Score positive entries against a fixed seeded sample of zero entries.

    Parameters
    ----------
    matrix, coefficients, components : np.ndarray
        Matrices ``X``, ``W``, and ``H``. Positive entries are cases and zero
        entries are candidate controls.
    negative_ratio : int, default=10
        Maximum sampled zero entries per positive entry.
    random_state : int, default=0
        Seed defining the common negative candidate set.

    Returns
    -------
    float
        Average precision based on reconstructed entry scores.
    """
    if negative_ratio <= 0:
        raise ValueError("negative_ratio must be positive")
    data = np.asarray(matrix, dtype=float)
    reconstruction = np.asarray(coefficients, dtype=float) @ np.asarray(components, dtype=float)
    if reconstruction.shape != data.shape:
        raise ValueError("factor shapes do not reconstruct the data shape")
    positive = np.flatnonzero(data.ravel() > 0)
    negative = np.flatnonzero(data.ravel() == 0)
    if positive.size == 0 or negative.size == 0:
        raise ValueError("average precision requires both positive and zero entries")
    n_negative = min(negative.size, negative_ratio * positive.size)
    generator = np.random.default_rng(random_state)
    sampled_negative = generator.choice(negative, size=n_negative, replace=False)
    candidates = np.concatenate((positive, sampled_negative))
    labels = np.concatenate((np.ones(positive.size, dtype=int), np.zeros(n_negative, dtype=int)))
    return float(average_precision_score(labels, reconstruction.ravel()[candidates]))


def per_sample_relative_reconstruction_error(
    matrix: np.ndarray,
    coefficients: np.ndarray,
    components: np.ndarray,
    *,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Compute one relative Euclidean reconstruction error per sample.

    Parameters
    ----------
    matrix, coefficients, components : np.ndarray
        Matrices ``X``, ``W``, and ``H``.
    epsilon : float, default=1e-12
        Denominator floor for zero rows.

    Returns
    -------
    np.ndarray
        Sample-level residual norm divided by data norm.
    """
    data = np.asarray(matrix, dtype=float)
    reconstruction = np.asarray(coefficients, dtype=float) @ np.asarray(components, dtype=float)
    if reconstruction.shape != data.shape:
        raise ValueError("factor shapes do not reconstruct the data shape")
    denominators = np.maximum(np.linalg.norm(data, axis=1), epsilon)
    return np.linalg.norm(data - reconstruction, axis=1) / denominators


def relative_reconstruction_error(
    matrix: np.ndarray,
    coefficients: np.ndarray,
    components: np.ndarray,
    *,
    epsilon: float = 1e-12,
) -> float:
    """Compute relative Frobenius reconstruction error.

    Parameters
    ----------
    matrix, coefficients, components : np.ndarray
        Matrices ``X``, ``W``, and ``H``.
    epsilon : float, default=1e-12
        Denominator floor for an all-zero data matrix.

    Returns
    -------
    float
        Relative Frobenius error.
    """
    data = np.asarray(matrix, dtype=float)
    residual = data - np.asarray(coefficients, dtype=float) @ np.asarray(components, dtype=float)
    if residual.shape != data.shape:
        raise ValueError("factor shapes do not reconstruct the data shape")
    return float(np.linalg.norm(residual) / max(np.linalg.norm(data), epsilon))


def hoyer_sparsity(matrix: np.ndarray, *, epsilon: float = 1e-12) -> float:
    """Return mean rowwise Hoyer sparsity.

    Parameters
    ----------
    matrix : np.ndarray
        Matrix whose rows are scored.
    epsilon : float, default=1e-12
        Zero-row threshold. Zero rows receive score zero.

    Returns
    -------
    float
        Mean score in ``[0, 1]``.
    """
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    width = values.shape[1]
    if width <= 1:
        return 1.0
    l1 = np.abs(values).sum(axis=1)
    l2 = np.linalg.norm(values, axis=1)
    ratio = np.divide(l1, l2, out=np.full_like(l1, np.sqrt(width)), where=l2 > epsilon)
    scores = (np.sqrt(width) - ratio) / (np.sqrt(width) - 1.0)
    return float(np.clip(scores, 0.0, 1.0).mean())


def atom_recovery_score(estimated: np.ndarray, reference: np.ndarray) -> float:
    """Mean cosine similarity under optimal one-to-one assignment.

    Parameters
    ----------
    estimated, reference : np.ndarray
        Component matrices. Structured components may have trailing spatial
        dimensions and are flattened before comparison.

    Returns
    -------
    float
        Mean matched cosine similarity. If ranks differ, the smaller rank
        determines the number of matches.
    """
    left = np.asarray(estimated, dtype=float).reshape(len(estimated), -1)
    right = np.asarray(reference, dtype=float).reshape(len(reference), -1)
    if left.shape[1] != right.shape[1]:
        raise ValueError("estimated and reference atoms must have the same size")
    left = normalize_rows(left, norm="l2")
    right = normalize_rows(right, norm="l2")
    rows, columns = linear_sum_assignment(-(left @ right.T))
    return float((left @ right.T)[rows, columns].mean())


def basis_stability_score(component_sets: Sequence[np.ndarray]) -> float:
    """Average pairwise Hungarian-matched cosine similarity across seeds.

    Parameters
    ----------
    component_sets : sequence of np.ndarray
        Repeated component-by-feature bases. Ranks may differ, as for seeded
        community-detection baselines, but feature counts must agree.

    Returns
    -------
    float
        Mean atom-recovery score over every pair of repetitions.
    """
    values = [np.asarray(components, dtype=float) for components in component_sets]
    if len(values) < 2 or any(components.ndim != 2 for components in values):
        raise ValueError("component_sets must contain at least two 2-D bases")
    if len({components.shape[1] for components in values}) != 1:
        raise ValueError("all component sets must have the same feature count")
    similarities = [
        atom_recovery_score(values[left], values[right])
        for left in range(len(values))
        for right in range(left + 1, len(values))
    ]
    return float(np.mean(similarities))


def component_within_label_mass(
    components: np.ndarray,
    edges: Sequence[tuple[int, int]],
    labels: Sequence[object],
    *,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Measure edge mass joining nodes with the same external label.

    Parameters
    ----------
    components : np.ndarray
        Component-by-edge basis matrix.
    edges : sequence of tuple of int
        Node-index endpoints for the feature columns.
    labels : sequence of object
        External node labels withheld during fitting. ``None`` endpoints are
        excluded from both numerator and denominator.
    epsilon : float, default=1e-12
        Denominator floor for empty components.

    Returns
    -------
    np.ndarray
        Within-label mass fraction for each component.
    """
    basis = np.asarray(components, dtype=float)
    if basis.ndim != 2 or basis.shape[1] != len(edges):
        raise ValueError("components must have one column per edge")
    if edges and max(max(edge) for edge in edges) >= len(labels):
        raise ValueError("labels do not cover every edge endpoint")
    labelled = np.asarray(
        [labels[left] is not None and labels[right] is not None for left, right in edges],
        dtype=bool,
    )
    within = np.asarray(
        [labels[left] is not None and labels[left] == labels[right] for left, right in edges],
        dtype=bool,
    )
    denominators = basis[:, labelled].sum(axis=1)
    numerators = basis[:, within].sum(axis=1)
    return np.divide(numerators, denominators, out=np.zeros_like(numerators), where=denominators > epsilon)


def clique_quality_score(
    components: np.ndarray,
    edges: Sequence[tuple[int, int]],
    *,
    alpha: float = 1.0,
) -> float:
    """Evaluate the mean clique-promoting score used by TopNMF.

    Parameters
    ----------
    components : np.ndarray
        Component-by-edge basis matrix.
    edges : sequence of tuple of int
        Graph edge order matching the feature columns.
    alpha : float, default=1
        Relative non-tree term in the clique objective.

    Returns
    -------
    float
        Negated regularizer penalty, so larger values indicate more strongly
        clique-like components under the package objective.
    """
    basis = normalize_rows(np.asarray(components, dtype=float), norm="max")
    tensor = torch.as_tensor(basis, dtype=torch.float32)
    regularizer = CliqueRegularizer(edges, weight=1.0, alpha=alpha, reduction="mean")
    value = regularizer.penalty(torch.ones((1, len(basis))), tensor)
    return float(-value.detach().cpu())


def periodicity_scores(
    components: np.ndarray,
    *,
    embedding_dimension: int,
    delay: int,
) -> np.ndarray:
    """Compute the sliding-window periodicity score of each component.

    Parameters
    ----------
    components : np.ndarray
        Component-by-time matrix.
    embedding_dimension : int
        Number of delayed coordinates, ``M + 1`` in the manuscript.
    delay : int
        Delay between coordinates.

    Returns
    -------
    np.ndarray
        One score per component.
    """
    basis = normalize_rows(np.asarray(components, dtype=float), norm="max")
    return np.asarray(
        [
            compute_periodicity_score(
                row,
                embedding_dim=embedding_dimension,
                tau=delay,
            )
            for row in basis
        ],
        dtype=float,
    )


def periodicity_target_loss(scores: np.ndarray, n_periodic: int) -> float:
    """Return mean sorted assignment error to binary periodicity targets.

    Parameters
    ----------
    scores : np.ndarray
        Per-component periodicity scores.
    n_periodic : int
        Number of targets equal to one; remaining targets are zero.

    Returns
    -------
    float
        Mean squared sorted target error.
    """
    values = np.asarray(scores, dtype=float).reshape(-1)
    if not 0 <= n_periodic <= len(values):
        raise ValueError("n_periodic must lie between zero and the number of scores")
    targets = np.concatenate((np.zeros(len(values) - n_periodic), np.ones(n_periodic)))
    return float(np.mean(np.square(np.sort(values) - targets)))


def periodicity_gap(scores: np.ndarray, n_periodic: int) -> float:
    """Return separation between high- and low-periodicity groups.

    Parameters
    ----------
    scores : np.ndarray
        Per-component periodicity scores.
    n_periodic : int
        Size of the high-score group.

    Returns
    -------
    float
        High-group mean minus low-group mean, or zero if either is empty.
    """
    values = np.sort(np.asarray(scores, dtype=float).reshape(-1))
    if not 0 <= n_periodic <= len(values):
        raise ValueError("n_periodic must lie between zero and the number of scores")
    split = len(values) - n_periodic
    low, high = values[:split], values[split:]
    return float(high.mean() - low.mean()) if low.size and high.size else 0.0


def evaluate_basis(
    matrix: np.ndarray,
    components: np.ndarray,
    *,
    refit_coefficients: bool = True,
    coefficients: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate a basis with common scale-independent metrics.

    Parameters
    ----------
    matrix : np.ndarray
        Evaluation data.
    components : np.ndarray
        Learned basis rows.
    refit_coefficients : bool, default=True
        Refit coefficients with NNLS. This compares basis quality independently
        of an implementation's factor scaling and coefficient solver.
    coefficients : np.ndarray, optional
        Existing coefficients, required when ``refit_coefficients=False``.

    Returns
    -------
    dict of str to float
        RMSE, relative error, and component/coefficient sparsity.
    """
    basis = normalize_rows(components, norm="max")
    if refit_coefficients:
        weights = solve_coefficients_nnls(matrix, basis)
    elif coefficients is None:
        raise ValueError("coefficients are required when refit_coefficients=False")
    else:
        weights = np.asarray(coefficients, dtype=float)
        basis = np.asarray(components, dtype=float)
    return {
        "rmse": reconstruction_rmse(matrix, weights, basis),
        "relative_error": relative_reconstruction_error(matrix, weights, basis),
        "component_sparsity": hoyer_sparsity(basis),
        "coefficient_sparsity": hoyer_sparsity(weights),
    }


__all__ = [
    "atom_recovery_score",
    "basis_stability_score",
    "clique_quality_score",
    "component_within_label_mass",
    "evaluate_basis",
    "hoyer_sparsity",
    "normalize_rows",
    "periodicity_gap",
    "periodicity_scores",
    "periodicity_target_loss",
    "per_sample_relative_reconstruction_error",
    "positive_entry_rmse",
    "reconstruction_rmse",
    "relative_reconstruction_error",
    "sampled_average_precision",
    "solve_coefficients_nnls",
]
