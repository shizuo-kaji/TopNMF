"""Differentiable-value cubical persistence with Cripser pairings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cripser
import numpy as np
import torch

from . import PersistenceInfo

_INF_CUTOFF = np.finfo(np.float64).max / 2.0


@dataclass(frozen=True)
class _CubicalDimPlan:
    """Cached index pairing for one homology dimension of a cubical grid."""

    dimension: int
    creator_index: torch.Tensor
    destroyer_index: torch.Tensor
    pairing: torch.Tensor
    essential: torch.Tensor


@dataclass(frozen=True)
class CubicalPlan:
    """Cached cubical persistence pairings for trust-region value reuse.

    Attributes
    ----------
    reference : torch.Tensor
        Detached snapshot of the field where the pairings were computed.
    shape : tuple of int
        Grid shape of the field.
    superlevel : bool
        Whether the filtration is superlevel.
    dims : tuple of _CubicalDimPlan
        Per-dimension creator/destroyer index buffers.
    """

    reference: torch.Tensor
    shape: tuple[int, ...]
    superlevel: bool
    dims: tuple[_CubicalDimPlan, ...]


class CubicalComplex(torch.nn.Module):
    """Compute persistence of one grid-valued tensor.

    Cripser determines the discrete persistence pairing on a detached NumPy
    copy. Birth and death values are then gathered from the original tensor,
    retaining gradients on the current smooth stratum.

    Parameters
    ----------
    superlevel : bool, default=False
        Compute an upper-star/superlevel filtration. Returned diagram
        coordinates remain on the original value scale.
    mode : {"T", "V"}, default="T"
        Cripser top-cell or vertex construction.
    max_dimension : int, optional
        Largest homology dimension. The grid dimension minus one is the
        default and upper bound.
    """

    def __init__(
        self,
        superlevel: bool = False,
        mode: str = "T",
        max_dimension: int | None = None,
    ) -> None:
        super().__init__()
        if mode not in {"T", "V"}:
            raise ValueError(f"mode must be 'T' or 'V', got {mode!r}")
        if max_dimension is not None and max_dimension < 0:
            raise ValueError("max_dimension must be non-negative")
        self.superlevel = bool(superlevel)
        self.mode = mode
        self.max_dimension = max_dimension

    def compute_plan(self, value: torch.Tensor) -> tuple[list[PersistenceInfo], CubicalPlan]:
        """Compute persistence and return a reusable pairing plan.

        Parameters
        ----------
        value : torch.Tensor
            One 1-D, 2-D, or 3-D scalar field.

        Returns
        -------
        diagrams, plan : tuple
            Persistence information ordered by homology dimension and the
            reusable :class:`CubicalPlan`.
        """
        if value.ndim not in {1, 2, 3}:
            raise ValueError("CubicalComplex expects one 1-D, 2-D, or 3-D scalar field")
        if value.numel() == 0:
            raise ValueError("cubical filtration requires a non-empty grid")
        if not value.is_floating_point():
            raise TypeError("CubicalComplex expects a floating-point tensor")
        if not torch.isfinite(value).all():
            raise ValueError("cubical filtration values must be finite")
        detached = np.asarray(value.detach().cpu(), dtype=np.float64)
        filtration_values = -detached if self.superlevel else detached
        max_dimension = value.ndim - 1
        if self.max_dimension is not None:
            max_dimension = min(max_dimension, self.max_dimension)
        if self.mode == "T":
            if hasattr(cripser, "computePH_T"):
                raw = cripser.computePH_T(
                    filtration_values,
                    maxdim=max_dimension,
                    location="yes",
                )
            else:  # pragma: no cover - compatibility with older Cripser
                raw = cripser.computePH(
                    filtration_values,
                    maxdim=max_dimension,
                    top_dim=True,
                    location="yes",
                )
        else:
            raw = cripser.computePH(
                filtration_values,
                maxdim=max_dimension,
                location="yes",
            )
        raw_np = np.asarray(raw)
        dim_plans = tuple(
            self._build_dim_plan(value, raw_np, dimension)
            for dimension in range(max_dimension + 1)
        )
        plan = CubicalPlan(
            reference=value.detach().clone(),
            shape=tuple(value.shape),
            superlevel=self.superlevel,
            dims=dim_plans,
        )
        return self.evaluate_plan(value, plan), plan

    def evaluate_plan(self, value: torch.Tensor, plan: CubicalPlan) -> list[PersistenceInfo]:
        """Gather persistence diagrams from a cached :class:`CubicalPlan`.

        Essential destroyer coordinates are recomputed from the current field
        extremum so moving extrema remain exact without calling Cripser.

        Parameters
        ----------
        value : torch.Tensor
            Current 1-D, 2-D, or 3-D scalar field matching ``plan.shape``.
        plan : CubicalPlan
            Cached plan produced by :meth:`compute_plan`.

        Returns
        -------
        list of PersistenceInfo
            Persistence information ordered by homology dimension.
        """
        flat = value.reshape(-1)
        endpoint: torch.Tensor | None = None
        results: list[PersistenceInfo] = []
        for dim_plan in plan.dims:
            if dim_plan.creator_index.numel() == 0:
                results.append(
                    PersistenceInfo(
                        diagram=value.new_empty((0, 2)),
                        pairing=dim_plan.pairing,
                        dimension=dim_plan.dimension,
                        essential=dim_plan.essential,
                    )
                )
                continue
            destroyer_index = dim_plan.destroyer_index
            if bool(dim_plan.essential.any()):
                if endpoint is None:
                    endpoint = value.argmin() if plan.superlevel else value.argmax()
                destroyer_index = torch.where(dim_plan.essential, endpoint, destroyer_index)
            diagram = torch.stack((flat[dim_plan.creator_index], flat[destroyer_index]), dim=1)
            results.append(
                PersistenceInfo(
                    diagram=diagram,
                    pairing=dim_plan.pairing,
                    dimension=dim_plan.dimension,
                    essential=dim_plan.essential,
                )
            )
        return results

    def forward(self, value: torch.Tensor) -> list[PersistenceInfo]:
        """Compute persistence for a single grid.

        Parameters
        ----------
        value : torch.Tensor
            One 1-D, 2-D, or 3-D scalar field. Batch axes are deliberately not
            inferred; use :meth:`batch` for a collection of fields.

        Returns
        -------
        list of PersistenceInfo
            Persistence information ordered by homology dimension.
        """
        return self.compute_plan(value)[0]

    def batch(self, values: torch.Tensor) -> list[list[PersistenceInfo]]:
        """Compute persistence independently for an explicit batch.

        Parameters
        ----------
        values : torch.Tensor
            Tensor with a leading batch axis and 1--3 grid axes.

        Returns
        -------
        list of list of PersistenceInfo
            One persistence result per batch item.
        """
        if values.ndim not in {2, 3, 4}:
            raise ValueError("batch input must have one leading axis and 1--3 grid axes")
        return [self.forward(item) for item in values]

    def _build_dim_plan(
        self,
        value: torch.Tensor,
        raw: np.ndarray,
        dimension: int,
    ) -> _CubicalDimPlan:
        spatial_dimension = value.ndim
        rows = raw
        if rows.size:
            rows = rows[rows[:, 0].astype(int) == dimension]
        if rows.size == 0:
            empty_idx = torch.empty((0,), dtype=torch.long, device=value.device)
            return _CubicalDimPlan(
                dimension=dimension,
                creator_index=empty_idx,
                destroyer_index=empty_idx,
                pairing=torch.empty(
                    (0, 2 * spatial_dimension),
                    dtype=torch.long,
                    device=value.device,
                ),
                essential=torch.empty((0,), dtype=torch.bool, device=value.device),
            )

        creators = rows[:, 3:3 + spatial_dimension].astype(np.int64, copy=True)
        destroyers = rows[:, 6:6 + spatial_dimension].astype(np.int64, copy=True)
        essential_np = rows[:, 2] >= _INF_CUTOFF
        if essential_np.any():
            # Truncate at the last value visited by the filtration.
            endpoint = value.argmin() if self.superlevel else value.argmax()
            proxy_flat = int(endpoint.item())
            proxy = np.asarray(np.unravel_index(proxy_flat, value.shape), dtype=np.int64)
            destroyers[essential_np] = proxy
        for axis, axis_size in enumerate(value.shape):
            creators[:, axis] = np.clip(creators[:, axis], 0, axis_size - 1)
            destroyers[:, axis] = np.clip(destroyers[:, axis], 0, axis_size - 1)
        creator_flat = np.ravel_multi_index(creators.T, value.shape)
        destroyer_flat = np.ravel_multi_index(destroyers.T, value.shape)
        return _CubicalDimPlan(
            dimension=dimension,
            creator_index=torch.as_tensor(creator_flat, dtype=torch.long, device=value.device),
            destroyer_index=torch.as_tensor(destroyer_flat, dtype=torch.long, device=value.device),
            pairing=torch.as_tensor(
                np.concatenate((creators, destroyers), axis=1),
                dtype=torch.long,
                device=value.device,
            ),
            essential=torch.as_tensor(essential_np, dtype=torch.bool, device=value.device),
        )


__all__: Sequence[str] = ("CubicalComplex", "CubicalPlan")
