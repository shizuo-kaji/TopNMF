"""Utility functions: sparsity metrics, initialisation, point-cloud helpers."""

import numpy as np
import torch
from typing import Optional, Union

from gudhi.point_cloud.timedelay import TimeDelayEmbedding

# Maximum H1 persistence of a perfectly circular point cloud after centring and
# L2-normalisation; used to map periodicity scores into [0, 1].
SQRT3 = float(np.sqrt(3.0))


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
    n = v.numel()
    if n <= 1:
        score = torch.ones((), dtype=v.dtype, device=v.device)
        return score if v.requires_grad else float(score)
    l1_norm = v.abs().sum()
    l2_norm = (v ** 2).sum().sqrt()
    dense_ratio = torch.as_tensor(np.sqrt(n), dtype=v.dtype, device=v.device)
    ratio = torch.where(l2_norm > eps, l1_norm / l2_norm, dense_ratio)
    score = ((np.sqrt(n) - ratio) / (np.sqrt(n) - 1)).clamp(0.0, 1.0)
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
    if X.ndim != 2:
        raise ValueError("X must be a point-by-coordinate matrix")
    one = np.ones(X.shape[1], dtype=X.dtype)
    projection = (X @ one) / (one @ one)
    centered = X - np.outer(projection, one)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, norms, out=np.zeros_like(centered), where=norms > eps)


def center_point_cloud_torch(X: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Centre coordinate rows and L2-normalize them differentiably.

    Parameters
    ----------
    X : torch.Tensor
        Point-by-coordinate matrix.
    eps : float, default=1e-12
        Norm floor.

    Returns
    -------
    torch.Tensor
        Centered and normalized point cloud.
    """
    if X.ndim != 2:
        raise ValueError("X must be a point-by-coordinate matrix")
    device = X.device
    one = torch.ones(X.shape[1], dtype=X.dtype, device=device)
    projection = (X @ one) / (one @ one)
    centered = X - projection.unsqueeze(1) * one.unsqueeze(0)
    norms = torch.norm(centered, dim=1, keepdim=True).clamp_min(eps)
    return centered / norms


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def periodicity_from_diagram(diagram: Union[torch.Tensor, object],
                             eps: float = 1e-12) -> torch.Tensor:
    """
    Periodicity score: ``max(death - birth) / sqrt(3)`` over a persistence diagram.

    Parameters
    ----------
    diagram : torch.Tensor or PersistenceInfo
        Birth-death pairs of shape (n, 2), or an object exposing a ``diagram``
        attribute (e.g. :class:`~TopNMF.persistence.PersistenceInfo`).
    eps : float
        Unused placeholder kept for signature symmetry with other helpers.

    Returns
    -------
    torch.Tensor
        Scalar periodicity score (0 if the diagram is empty).
    """
    pd = diagram.diagram if hasattr(diagram, "diagram") else diagram
    essential = getattr(diagram, "essential", None)
    if essential is not None:
        pd = pd[~essential]
    if pd.shape[0] > 0:
        pd = pd[torch.isfinite(pd).all(dim=1)]
    if pd.shape[0] == 0:
        return torch.zeros((), dtype=pd.dtype, device=pd.device)
    persistence = (pd[:, 1] - pd[:, 0])
    return persistence.max() / SQRT3


def compute_persistence_diagram(signal: np.ndarray, embedding_dim: int = 30,
                                tau: int = 1, max_dim: int = 1) -> dict:
    """
    Compute persistence diagrams for a 1-D signal via time-delay embedding.

    Uses :class:`~TopNMF.persistence.GudhiVietorisRipsComplex` as the single
    persistence backend (shared with training and visualisation).

    Parameters
    ----------
    signal : np.ndarray
        1-D time-series signal.
    embedding_dim : int
        Number of delayed copies in the time-delay embedding.
    tau : int
        Time delay.
    max_dim : int
        Maximum homology dimension.

    Returns
    -------
    dict
        Keys: 'dgms' (list of (n, 2) NumPy birth-death arrays per dimension),
        'info' (the backend :class:`~TopNMF.persistence.PersistenceInfo` list,
        which also carries the essential mask), 'embedded', 'centered'.
    """
    from .persistence import GudhiVietorisRipsComplex

    embedder = TimeDelayEmbedding(dim=embedding_dim, delay=tau)
    embedded = np.asarray(embedder(signal))
    centered = center_point_cloud(embedded)

    complex_fn = GudhiVietorisRipsComplex(dim=max_dim, p=2)
    pers_info = complex_fn(torch.as_tensor(centered, dtype=torch.float))
    dgms = [info.diagram.detach().cpu().numpy() for info in pers_info]
    return {
        'dgms': dgms,
        'info': pers_info,
        'embedded': embedded,
        'centered': centered,
    }


def compute_periodicity_score(signal: np.ndarray, embedding_dim: int = 30,
                              tau: int = 1, max_dim: int = 1) -> float:
    """
    Periodicity score in [0, 1] from max H1 persistence normalised by sqrt(3).

    Parameters
    ----------
    signal : np.ndarray
        1-D time-series signal.
    embedding_dim : int
        Number of delayed copies in the time-delay embedding.
    tau : int
        Time delay.
    max_dim : int
        Maximum homology dimension.

    Returns
    -------
    float
        Normalised periodicity score.
    """
    result = compute_persistence_diagram(
        signal, embedding_dim=embedding_dim, tau=tau, max_dim=max_dim)
    # Pass the backend object, not a bare array: the essential mask has to be
    # honoured so that this score matches the one the regularizer optimises.
    info = next((entry for entry in result['info'] if entry.dimension == 1), None)
    if info is None or info.diagram.shape[0] == 0:
        return 0.0
    return float(periodicity_from_diagram(info))
