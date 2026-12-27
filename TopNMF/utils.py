"""Utility functions: sparsity metrics, initialisation, point-cloud helpers."""

import numpy as np
import torch
from typing import Union

from .periodicity import (
    SQRT3,
    center_point_cloud_torch,
    compute_periodicity_score,
    compute_persistence_diagram,
    periodicity_from_diagram,
)


def _row_hoyer_sparsity(rows: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute Hoyer sparsity for each row.

    Parameters
    ----------
    rows : torch.Tensor
        Matrix with one vector per row.
    eps : float
        Treat rows of norm at most this threshold as dense.

    Returns
    -------
    torch.Tensor
        Sparsity scores, with a zero gradient for dead rows.
    """
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and non-negative")
    if not rows.is_floating_point():
        rows = rows.to(torch.get_default_dtype())
    width = rows.shape[1]
    if width <= 1:
        return rows.sum(dim=1) * 0.0 + 1.0
    l2 = torch.linalg.vector_norm(rows, dim=1)
    active = l2 > eps
    denominator = torch.where(active, l2, 1.0)
    ratio = rows.abs().sum(dim=1) / denominator
    root_width = np.sqrt(width)
    scores = ((root_width - ratio) / (root_width - 1.0)).clamp(0.0, 1.0)
    return torch.where(active, scores, 0.0)


def sparsity_score(v: torch.Tensor, eps: float = 1e-10) -> Union[float, torch.Tensor]:
    """
    Hoyer sparsity score in [0, 1] (0 = dense, 1 = maximally sparse).

    Parameters
    ----------
    v : torch.Tensor
        Input vector.
    eps : float
        Numerical stability constant (avoids 0/0 for all-zero vectors).

    Returns
    -------
    float or torch.Tensor
        Sparsity score. Returns a tensor when ``v`` requires gradients.
    """
    score = _row_hoyer_sparsity(v.reshape(1, -1), eps)[0]
    if score.requires_grad:
        return score
    return float(score.item())


# ---------------------------------------------------------------------------
# Point-cloud centring
# ---------------------------------------------------------------------------

def center_point_cloud(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Centre coordinate rows and L2-normalize them.

    Parameters
    ----------
    X : np.ndarray
        Point-by-coordinate matrix.
    eps : float, default=1e-12
        Zero-norm threshold.

    Returns
    -------
    np.ndarray
        Centered point cloud with constant rows mapped to zero.
    """
    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError("X must be a point-by-coordinate matrix with at least one coordinate")
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and non-negative")
    if not np.issubdtype(X.dtype, np.inexact):
        X = X.astype(float)
    # Remove the common offset before taking the mean. This keeps constant
    # windows exactly zero even when the sum of their entries rounds.
    shifted = X - X[:, :1]
    centered = shifted - shifted.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, norms, out=np.zeros_like(centered), where=norms > eps)
