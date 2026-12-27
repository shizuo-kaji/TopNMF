"""Differentiable reconstruction and persistence-diagram scores."""

from __future__ import annotations

from typing import Iterable, Mapping, Optional, Sequence

import torch

from .persistence import PersistenceInfo


def diagram_in_dimension(
    diagrams: Sequence[PersistenceInfo],
    dimension: int,
    *,
    finite_only: bool = True,
    include_essential: bool = False,
) -> Optional[torch.Tensor]:
    """Return one homology dimension from persistence output.

    Parameters
    ----------
    diagrams : sequence of PersistenceInfo
        Persistence information returned by a backend.
    dimension : int
        Homology dimension to select.
    finite_only : bool, default=True
        Remove pairs with a non-finite coordinate.
    include_essential : bool, default=False
        Keep essential pairs. Only backends that truncate essential deaths at
        a meaningful value give these a usable lifetime; see
        :class:`~TopNMF.persistence.GraphFiltrationPH`, whose one-dimensional
        classes are all essential and are truncated at the end of the
        filtration.

    Returns
    -------
    torch.Tensor or None
        Selected birth--death array, or ``None`` if the dimension is absent.
    """
    info = next((entry for entry in diagrams if entry.dimension == dimension), None)
    if info is None:
        return None
    diagram = info.diagram
    if diagram.shape[0] == 0:
        return diagram
    mask = torch.ones(diagram.shape[0], dtype=torch.bool, device=diagram.device)
    if finite_only:
        mask = mask & torch.isfinite(diagram).all(dim=1)
    if not include_essential and info.essential is not None:
        mask = mask & ~info.essential
    if bool(mask.all()):
        return diagram
    return diagram[mask]


def persistence_values(
    diagrams: Sequence[PersistenceInfo],
    dimensions: Iterable[int],
    *,
    absolute: bool = True,
    include_essential: bool = False,
) -> list[torch.Tensor]:
    """Collect persistence values for requested dimensions.

    Parameters
    ----------
    diagrams : sequence of PersistenceInfo
        Persistence information returned by a backend.
    dimensions : iterable of int
        Homology dimensions to include.
    absolute : bool, default=True
        Return absolute lifetimes. This makes the score independent of whether
        a superlevel filtration is represented in increasing or decreasing
        coordinates.
    include_essential : bool, default=False
        Include essential pairs, whose death coordinate is meaningful only for
        backends that truncate it.

    Returns
    -------
    list of torch.Tensor
        One lifetime tensor per non-empty dimension.
    """
    values: list[torch.Tensor] = []
    for dimension in dimensions:
        diagram = diagram_in_dimension(
            diagrams, int(dimension), finite_only=True, include_essential=include_essential
        )
        if diagram is None or diagram.shape[0] == 0:
            continue
        lifetime = diagram[:, 1] - diagram[:, 0]
        values.append(lifetime.abs() if absolute else lifetime)
    return values


def total_squared_persistence(
    diagrams: Sequence[PersistenceInfo],
    dimensions: Iterable[int] = (0,),
    *,
    include_essential: bool = False,
) -> torch.Tensor:
    """Return total squared persistence.

    Parameters
    ----------
    diagrams : sequence of PersistenceInfo
        Persistence information returned by a backend.
    dimensions : iterable of int, default=(0,)
        Homology dimensions to include.
    include_essential : bool, default=False
        Include essential pairs. Set this for a graph filtration, whose
        one-dimensional classes are all essential and are truncated at the end
        of the filtration.

    Returns
    -------
    torch.Tensor
        Sum of squared lifetimes.
    """
    values = persistence_values(diagrams, dimensions, include_essential=include_essential)
    if values:
        return torch.cat(values).square().sum()
    if diagrams:
        return diagrams[0].diagram.new_zeros(())
    return torch.tensor(0.0)


def weighted_total_squared_persistence(
    diagrams: Sequence[PersistenceInfo],
    dimensions: Iterable[int] = (0,),
    *,
    power: float = 2.0,
    include_essential: bool = False,
) -> torch.Tensor:
    """Return the manuscript's death-weighted total squared persistence.

    The score is ``sum (1 - d)^power (b - d)^2`` over finite pairs. It is
    intended for maximum-normalised superlevel filtrations whose diagram
    coordinates use the original ``[0, 1]`` value scale.

    Parameters
    ----------
    diagrams : sequence of PersistenceInfo
        Persistence information returned by a backend.
    dimensions : iterable of int, default=(0,)
        Homology dimensions to include.
    power : float, default=2
        Death-coordinate weight exponent.
    include_essential : bool, default=False
        Include essential pairs whose death coordinate has been truncated.

    Returns
    -------
    torch.Tensor
        Weighted sum of squared lifetimes.
    """
    terms: list[torch.Tensor] = []
    for dimension in dimensions:
        diagram = diagram_in_dimension(
            diagrams, int(dimension), finite_only=True, include_essential=include_essential
        )
        if diagram is None or diagram.shape[0] == 0:
            continue
        births, deaths = diagram[:, 0], diagram[:, 1]
        terms.append(
            ((1.0 - deaths).clamp_min(0.0).pow(power) * (births - deaths).square()).sum()
        )
    if terms:
        return torch.stack(terms).sum()
    if diagrams:
        return diagrams[0].diagram.new_zeros(())
    return torch.tensor(0.0)


def persistence_sparsity(
    diagrams: Sequence[PersistenceInfo],
    dimensions: Iterable[int] = (0,),
) -> torch.Tensor:
    """Return ``L1^2 / L2^2`` for all finite lifetimes.

    Parameters
    ----------
    diagrams : sequence of PersistenceInfo
        Persistence information returned by a backend.
    dimensions : iterable of int, default=(0,)
        Homology dimensions to include.

    Returns
    -------
    torch.Tensor
        Scale-invariant concentration score, or zero for an empty diagram.
    """
    values = persistence_values(diagrams, dimensions)
    if not values:
        if diagrams:
            return diagrams[0].diagram.new_zeros(())
        return torch.tensor(0.0)
    persistence = torch.cat(values)
    # The ratio is homogeneous of degree zero. Compute it in units of the
    # longest bar so that changing filtration units cannot erase the score.
    longest = persistence.detach().max()
    scaled = persistence / torch.where(longest > 0, longest, 1.0)
    squared_norm = scaled.square().sum()
    return scaled.sum().square() / torch.where(squared_norm > 0, squared_norm, 1.0)


def target_persistence(
    diagrams: Sequence[PersistenceInfo],
    targets: Mapping[int, torch.Tensor],
    *,
    power: float = 2.0,
) -> torch.Tensor:
    """Match sorted persistence lifetimes to target lifetimes.

    Unmatched lifetimes are paired with the diagonal (zero lifetime). This is
    a one-dimensional lifetime comparison, not a Wasserstein distance between
    full birth--death coordinates.

    Parameters
    ----------
    diagrams : sequence of PersistenceInfo
        Persistence information returned by a backend.
    targets : mapping of int to torch.Tensor
        Target birth--death arrays keyed by homology dimension.
    power : float, default=2
        Error exponent.

    Returns
    -------
    torch.Tensor
        Aggregate matching penalty.
    """
    if diagrams:
        reference = diagrams[0].diagram
    elif targets:
        first_target = next(iter(targets.values()))
        reference = torch.as_tensor(first_target)
    else:
        return torch.tensor(0.0)
    total = reference.new_zeros(())
    for dimension, target in targets.items():
        current = diagram_in_dimension(diagrams, int(dimension), finite_only=True)
        current_life = (
            reference.new_empty((0,))
            if current is None
            else (current[:, 1] - current[:, 0]).abs()
        )
        target_t = torch.as_tensor(target, dtype=reference.dtype, device=reference.device)
        target_life = (target_t[:, 1] - target_t[:, 0]).abs()
        current_life = torch.sort(current_life, descending=True).values
        target_life = torch.sort(target_life, descending=True).values
        width = max(current_life.numel(), target_life.numel())
        left = torch.nn.functional.pad(current_life, (0, width - current_life.numel()))
        right = torch.nn.functional.pad(target_life, (0, width - target_life.numel()))
        total = total + (left - right).abs().pow(power).sum()
    return total


def total_variation(value: torch.Tensor) -> torch.Tensor:
    """Return squared anisotropic total variation over every tensor axis.

    Parameters
    ----------
    value : torch.Tensor
        One-dimensional signal or multidimensional grid.

    Returns
    -------
    torch.Tensor
        Sum of squared adjacent differences.
    """
    if value.ndim == 0:
        raise ValueError("total_variation expects at least one dimension")
    terms = [torch.diff(value, dim=axis).square().sum() for axis in range(value.ndim)]
    return torch.stack(terms).sum()


__all__ = [
    "diagram_in_dimension",
    "persistence_sparsity",
    "persistence_values",
    "target_persistence",
    "total_squared_persistence",
    "total_variation",
    "weighted_total_squared_persistence",
]
