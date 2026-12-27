"""Vietoris--Rips persistence and time-delay embedding."""

from dataclasses import dataclass
from numbers import Integral
from typing import List, Optional

import gudhi
import numpy as np
import torch
from scipy.spatial.distance import pdist, squareform

try:
    from gudhi.sklearn.rips_persistence import RipsPersistence
except ImportError:  # GUDHI 3.8 and 3.9
    RipsPersistence = None

from . import PersistenceInfo


@dataclass(frozen=True)
class RipsPlan:
    """Cached Vietoris--Rips critical-edge pairings for trust-region reuse.

    Attributes
    ----------
    reference : torch.Tensor
        Detached snapshot of the point cloud where pairings were computed.
    pairings : tuple of torch.Tensor
        Per-dimension index tensors on the target device.
    """

    reference: torch.Tensor
    pairings: tuple[torch.Tensor, ...]


class TimeDelayEmbeddingTorch(torch.nn.Module):
    """
    PyTorch time-delay embedding for time series.

    Parameters
    ----------
    dim : int
        Embedding dimension (number of delayed copies).
    delay : int
        Time delay between copies.
    """

    def __init__(self, dim: int = 3, delay: int = 1) -> None:
        super().__init__()
        if dim <= 0 or delay <= 0:
            raise ValueError("dim and delay must be positive")
        self.dim = dim
        self.delay = delay

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed one time series as a strided view.

        Parameters
        ----------
        x : torch.Tensor
            One-dimensional signal.

        Returns
        -------
        torch.Tensor
            Point-by-delay-coordinate matrix.
        """
        if x.ndim != 1:
            raise ValueError("time-delay embedding expects a one-dimensional signal")
        N = x.shape[0]
        d = self.dim
        tau = self.delay
        if N - (d - 1) * tau <= 0:
            raise ValueError(
                f"Time series length {N} is too short for embedding "
                f"with dim={d} and delay={tau}"
            )
        return x.unfold(0, (d - 1) * tau + 1, 1)[:, ::tau]


class GudhiVietorisRipsComplex:
    """
    Gudhi-backed Vietoris-Rips persistence wrapper.

    Returns a list of PersistenceInfo compatible with TopologicalNMF loss functions.

    Parameters
    ----------
    dim : int
        Maximum homology dimension.
    p : int
        Minkowski norm (must be 2).
    max_edge_length : float, optional
        Maximum edge length for the Rips complex.
    """

    def __init__(
        self,
        dim: int = 1,
        p: int = 2,
        max_edge_length: Optional[float] = None,
        *,
        min_dim: int = 0,
    ) -> None:
        if isinstance(dim, bool) or not isinstance(dim, Integral) or dim < 0:
            raise ValueError(f"dim must be non-negative, got {dim}")
        if isinstance(min_dim, bool) or not isinstance(min_dim, Integral) or not (0 <= min_dim <= dim):
            raise ValueError(f"min_dim must lie in [0, {dim}], got {min_dim}")
        if p != 2:
            raise ValueError("GudhiVietorisRipsComplex currently supports only p=2")
        if max_edge_length is not None and not max_edge_length > 0:
            raise ValueError("max_edge_length must be positive when provided")
        self.dim = int(dim)
        self.min_dim = int(min_dim)
        self.p = p
        self.max_edge_length = max_edge_length

    def _finite_pairings(
        self,
        points: np.ndarray,
        *,
        min_dim: Optional[int] = None,
    ) -> list[np.ndarray]:
        """Find original point indices for finite persistence intervals.

        Parameters
        ----------
        points : np.ndarray
            Coordinates used to order the edges of the filtration.
        min_dim : int, optional
            Lowest homology dimension to extract. Lower dimensions are padded
            with empty pairing arrays to preserve dimension indexing.

        Returns
        -------
        list of np.ndarray
            For H0, the creator vertex and the two ends of the death edge.
            In higher dimensions, the endpoints of the birth and death edges.
        """
        eff_min_dim = self.min_dim if min_dim is None else int(min_dim)
        if not (0 <= eff_min_dim <= self.dim):
            raise ValueError(f"min_dim must lie in [0, {self.dim}], got {eff_min_dim}")
        if np.all(points == points[0]):
            return [
                np.empty((0, 3 if dim == 0 else 4), dtype=np.int64)
                for dim in range(self.dim + 1)
            ]
        threshold = np.inf if self.max_edge_length is None else self.max_edge_length
        # A capped graph can be sparse. Keep its sparse simplex construction
        # rather than allocating a dense matrix of ranks for every possible edge.
        if RipsPersistence is None or np.isfinite(threshold) or self.dim == 0:
            tree = gudhi.RipsComplex(points=points, max_edge_length=threshold).create_simplex_tree(
                max_dimension=self.dim + 1
            )
            tree.compute_persistence()
            h0, higher, _, _ = tree.flag_persistence_generators()
            h0_entry = np.empty((0, 3), dtype=np.int64) if eff_min_dim > 0 else h0
            return [h0_entry] + [
                higher[i] if (i + 1 >= eff_min_dim and i < len(higher)) else np.empty((0, 4), dtype=np.int64)
                for i in range(self.dim)
            ]

        n_points = len(points)
        distances = pdist(points)
        order = np.argsort(distances, kind="stable")
        vertices = np.arange(n_points)
        row_offsets = vertices * (2 * n_points - 1 - vertices) // 2

        def endpoints(rank_ids: np.ndarray) -> np.ndarray:
            """Decode selected edges from their positions in SciPy's condensed matrix.

            Parameters
            ----------
            rank_ids : np.ndarray
                Zero-based edge ranks.

            Returns
            -------
            np.ndarray
                Corresponding endpoint pairs on the last axis.
            """
            positions = order[rank_ids]
            left = np.searchsorted(row_offsets, positions, side="right") - 1
            return np.stack((left, left + 1 + positions - row_offsets[left]), axis=-1)

        # Passing ranks makes the diagram coordinates exact identifiers of
        # the critical *original* edges. The stable ordering refines ties in
        # lexicographic edge order. Bars within a tie vanish in the true metric.
        ranks = np.empty(len(order), dtype=np.float64)
        ranks[order] = np.arange(1, len(order) + 1)
        homology_dims = list(range(eff_min_dim, self.dim + 1))
        engine = RipsPersistence(
            homology_dimensions=homology_dims,
            input_type="lower distance matrix",
            num_collapses=int(self.dim > 1 and eff_min_dim == 0),
            homology_coeff_field=11,
        )
        diagrams = engine.fit_transform([squareform(ranks)])[0]

        pairings: list[np.ndarray] = [
            np.empty((0, 3 if d == 0 else 4), dtype=np.int64)
            for d in range(eff_min_dim)
        ]
        if eff_min_dim == 0:
            # Finite H0 deaths identify a spanning forest. Replaying just these
            # merges gives GUDHI's creator vertex and omits zero-length H0 bars.
            deaths = diagrams[0][:, 1]
            merge_ids = deaths[np.isfinite(deaths)].astype(np.int64) - 1
            forest = gudhi.SimplexTree()
            forest.insert_batch(vertices[None, :], np.zeros(n_points))
            forest.insert_batch(endpoints(merge_ids).T, distances[order[merge_ids]])
            forest.compute_persistence()
            pairings.append(forest.flag_persistence_generators()[0])
            higher_diagrams = diagrams[1:]
        else:
            higher_diagrams = diagrams
        for bars in higher_diagrams:
            ids = bars[np.isfinite(bars).all(axis=1)].astype(np.int64) - 1
            lengths = distances[order[ids]]
            positive = lengths[:, 1] > lengths[:, 0]
            pairings.append(endpoints(ids[positive]).reshape(-1, 4))
        return pairings

    def compute_plan(
        self,
        point_cloud: torch.Tensor,
        *,
        min_dim: Optional[int] = None,
    ) -> tuple[List[PersistenceInfo], RipsPlan]:
        """Compute Rips persistence and return a reusable pairing plan.

        Parameters
        ----------
        point_cloud : torch.Tensor
            Point-by-coordinate matrix.
        min_dim : int, optional
            Lowest homology dimension to extract.

        Returns
        -------
        diagrams, plan : tuple
            Finite persistence information by dimension and the reusable
            :class:`RipsPlan`.
        """
        if point_cloud.ndim != 2 or point_cloud.numel() == 0:
            raise ValueError("point_cloud must be a non-empty point-by-coordinate matrix")
        if not point_cloud.is_floating_point():
            raise TypeError("point_cloud must be floating point")
        if not torch.isfinite(point_cloud).all():
            raise ValueError("point_cloud must contain only finite values")
        points_np = point_cloud.detach().to(device="cpu", dtype=torch.float64).numpy()
        pairings = tuple(
            torch.as_tensor(pairing, dtype=torch.long, device=point_cloud.device)
            for pairing in self._finite_pairings(points_np, min_dim=min_dim)
        )
        plan = RipsPlan(reference=point_cloud.detach().clone(), pairings=pairings)
        return self.evaluate_plan(point_cloud, plan), plan

    def evaluate_plan(
        self,
        point_cloud: torch.Tensor,
        plan: RipsPlan,
    ) -> List[PersistenceInfo]:
        """Gather Rips persistence diagrams from a cached :class:`RipsPlan`.

        Parameters
        ----------
        point_cloud : torch.Tensor
            Current point-by-coordinate matrix.
        plan : RipsPlan
            Cached plan produced by :meth:`compute_plan`.

        Returns
        -------
        list of PersistenceInfo
            Finite persistence information by dimension.
        """
        result: List[PersistenceInfo] = []
        for h_dim, indices in enumerate(plan.pairings):
            if indices.shape[1] == 4:
                birth_death = torch.norm(
                    point_cloud[indices[:, (0, 2)]] - point_cloud[indices[:, (1, 3)]],
                    dim=-1,
                )
            else:  # 3 columns: H0 finite bars born at filtration 0.
                deaths = torch.norm(
                    point_cloud[indices[:, 1]] - point_cloud[indices[:, 2]],
                    dim=-1,
                )
                births = torch.zeros_like(deaths)
                birth_death = torch.stack([births, deaths], dim=1)
            result.append(
                PersistenceInfo(
                    diagram=birth_death,
                    pairing=indices,
                    dimension=h_dim,
                    essential=torch.zeros(
                        birth_death.shape[0], dtype=torch.bool, device=point_cloud.device
                    ),
                )
            )
        return result

    def __call__(
        self,
        point_cloud: torch.Tensor,
        *,
        min_dim: Optional[int] = None,
    ) -> List[PersistenceInfo]:
        """Compute differentiable-value Rips persistence.

        Parameters
        ----------
        point_cloud : torch.Tensor
            Point-by-coordinate matrix.
        min_dim : int, optional
            Lowest homology dimension to extract. Lower dimensions are padded
            with empty diagrams so indexing by dimension stays unchanged.

        Returns
        -------
        list of PersistenceInfo
            Finite persistence information by dimension.
        """
        return self.compute_plan(point_cloud, min_dim=min_dim)[0]
