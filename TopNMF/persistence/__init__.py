"""Persistence computation backends for topological data analysis."""

from typing import Any, NamedTuple, Optional

import torch


class PersistenceInfo(NamedTuple):
    """
    Container for persistence diagram information.

    Attributes
    ----------
    diagram : torch.Tensor
        Persistence diagram of shape (n_pairs, 2) with birth-death pairs.
    pairing : object
        Coordinate pairings for creator/destroyer simplices.
    dimension : int
        Homology dimension (0, 1, 2, ...).
    essential : torch.Tensor, optional
        Boolean mask marking essential pairs. Backends may retain a finite
        proxy death coordinate so plots remain finite; objective functions use
        this mask to exclude those pairs from finite-persistence scores.
    """

    diagram: torch.Tensor
    pairing: Any
    dimension: int
    essential: Optional[torch.Tensor] = None


try:
    from .cubical import CubicalComplex
except ImportError:
    CubicalComplex = None

try:
    from .rips import GudhiVietorisRipsComplex, TimeDelayEmbeddingTorch
except ImportError:
    GudhiVietorisRipsComplex = None
    TimeDelayEmbeddingTorch = None

try:
    from .graph import GraphFiltrationPH
except ImportError:
    GraphFiltrationPH = None

__all__ = [
    "PersistenceInfo",
    "CubicalComplex",
    "GudhiVietorisRipsComplex",
    "TimeDelayEmbeddingTorch",
    "GraphFiltrationPH",
]
