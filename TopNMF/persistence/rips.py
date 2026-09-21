"""Vietoris--Rips persistence and time-delay embedding."""

from typing import Any, List, Optional, Sequence

import gudhi
import numpy as np
import torch

from . import PersistenceInfo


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
        """Embed one time series with a strided tensor stack.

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
        return torch.stack(
            [x[i:N - (d - 1) * tau + i] for i in range(0, d * tau, tau)],
            dim=1,
        )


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

    def __init__(self, dim: int = 1, p: int = 2,
                 max_edge_length: Optional[float] = None) -> None:
        if dim < 0:
            raise ValueError(f"dim must be non-negative, got {dim}")
        if p != 2:
            raise ValueError("GudhiVietorisRipsComplex currently supports only p=2")
        if max_edge_length is not None and max_edge_length <= 0:
            raise ValueError("max_edge_length must be positive when provided")
        self.dim = dim
        self.p = p
        self.max_edge_length = max_edge_length

    def _extract_indices(
        self,
        gens: Sequence[Any],
        h_dim: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Pull generator indices for one homology dimension.

        ``flag_persistence_generators()`` returns
        ``(dim0_finite (n,3), [dim>=1 arrays (n,4)], dim0_essential, [essential higher])``.
        Essential generators are intentionally omitted because the built-in
        Rips objectives operate on finite bars.

        Parameters
        ----------
        gens : sequence
            GUDHI flag-persistence generator tuple.
        h_dim : int
            Homology dimension.
        device : torch.device
            Destination device.

        Returns
        -------
        torch.Tensor
            Integer generator-index matrix.
        """
        if h_dim == 0:
            arr = gens[0]
            cols = 3
        else:
            higher = gens[1] if len(gens) > 1 else []
            arr = higher[h_dim - 1] if h_dim - 1 < len(higher) else None
            cols = 4

        if arr is None or np.size(arr) == 0:
            return torch.empty((0, cols), dtype=torch.long, device=device)
        return torch.as_tensor(np.asarray(arr), dtype=torch.long, device=device)

    def __call__(self, point_cloud: torch.Tensor) -> List[PersistenceInfo]:
        """Compute differentiable-value Rips persistence.

        Parameters
        ----------
        point_cloud : torch.Tensor
            Point-by-coordinate matrix.

        Returns
        -------
        list of PersistenceInfo
            Finite persistence information by dimension.
        """
        if point_cloud.ndim != 2 or point_cloud.shape[0] == 0:
            raise ValueError("point_cloud must be a non-empty point-by-coordinate matrix")
        if not point_cloud.is_floating_point():
            raise TypeError("point_cloud must be floating point")
        if not torch.isfinite(point_cloud).all():
            raise ValueError("point_cloud must contain only finite values")
        points_np = point_cloud.detach().cpu().numpy()
        rips = (
            gudhi.RipsComplex(points=points_np)
            if self.max_edge_length is None
            else gudhi.RipsComplex(points=points_np, max_edge_length=float(self.max_edge_length))
        )
        simplex_tree = rips.create_simplex_tree(max_dimension=self.dim + 1)
        simplex_tree.compute_persistence()
        gens = simplex_tree.flag_persistence_generators()

        result: List[PersistenceInfo] = []
        for h_dim in range(self.dim + 1):
            indices = self._extract_indices(gens, h_dim, point_cloud.device)

            if indices.shape[0] == 0:
                result.append(PersistenceInfo(
                    diagram=torch.empty((0, 2), dtype=point_cloud.dtype,
                                        device=point_cloud.device),
                    pairing=torch.empty((0, indices.shape[1]), dtype=torch.long,
                                        device=point_cloud.device),
                    dimension=h_dim,
                    essential=torch.empty((0,), dtype=torch.bool, device=point_cloud.device),
                ))
                continue

            # Compute persistence values from generator indices.
            if indices.shape[1] == 4:
                birth_death = torch.norm(
                    point_cloud[indices[:, (0, 2)]] - point_cloud[indices[:, (1, 3)]],
                    dim=-1
                )
            else:  # 3 columns: H0 finite bars born at filtration 0.
                deaths = torch.norm(
                    point_cloud[indices[:, 1]] - point_cloud[indices[:, 2]],
                    dim=-1
                )
                births = torch.zeros_like(deaths)
                birth_death = torch.stack([births, deaths], dim=1)

            result.append(PersistenceInfo(
                diagram=birth_death,
                pairing=indices,
                dimension=h_dim,
                essential=torch.zeros(
                    birth_death.shape[0], dtype=torch.bool, device=point_cloud.device
                ),
            ))

        return result
