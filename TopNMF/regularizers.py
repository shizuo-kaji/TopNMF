"""Composable regularizers for non-negative matrix factorisation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch
from scipy import sparse

from .persistence import GudhiVietorisRipsComplex, PersistenceInfo, TimeDelayEmbeddingTorch
from .utils import center_point_cloud_torch, periodicity_from_diagram


Diagrams = Sequence[PersistenceInfo]
DiagramScore = Callable[[Diagrams], torch.Tensor]


class Filtration(Protocol):
    """Callable that maps one component row to persistence information."""

    def __call__(self, component: torch.Tensor) -> Diagrams:
        """Compute persistence information for one component."""


class Regularizer(ABC):
    """Base class for a weighted differentiable objective term."""

    requires_unit_max = False

    def __init__(self, weight: float, name: str, start_iteration: int = 0) -> None:
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("regularizer weight must be finite and non-negative")
        if not name:
            raise ValueError("regularizer name must not be empty")
        if start_iteration < 0:
            raise ValueError("start_iteration must be non-negative")
        self.weight = float(weight)
        self.name = name
        self.start_iteration = int(start_iteration)

    @abstractmethod
    def penalty(self, coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
        """Return the unweighted scalar penalty."""

    def validate(self, n_components: int, n_features: int) -> None:
        """Validate data-dependent settings.

        Parameters
        ----------
        n_components : int
            Factorisation rank.
        n_features : int
            Number of input features.

        Returns
        -------
        None
            The method returns normally when the regularizer is applicable.
        """


class CallableRegularizer(Regularizer):
    """Wrap a custom ``(W, H) -> scalar`` callable as a regularizer."""

    def __init__(
        self,
        function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        weight: float,
        name: str,
        start_iteration: int = 0,
    ) -> None:
        super().__init__(weight=weight, name=name, start_iteration=start_iteration)
        self.function = function

    def penalty(self, coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
        """Evaluate the wrapped callable.

        Parameters
        ----------
        coefficients, components : torch.Tensor
            Current NMF factors.

        Returns
        -------
        torch.Tensor
            Scalar penalty.
        """
        value = self.function(coefficients, components)
        if value.ndim != 0:
            raise ValueError(f"regularizer {self.name!r} returned a non-scalar tensor")
        return value


class L1Regularizer(Regularizer):
    """Mean absolute-value regularization on coefficients or components."""

    def __init__(
        self,
        *,
        weight: float,
        factor: str = "components",
        name: Optional[str] = None,
        start_iteration: int = 0,
    ) -> None:
        if factor not in {"coefficients", "components"}:
            raise ValueError("factor must be 'coefficients' or 'components'")
        super().__init__(
            weight=weight,
            name=name or f"l1_{factor}",
            start_iteration=start_iteration,
        )
        self.factor = factor

    def penalty(self, coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
        """Return the mean L1 penalty.

        Parameters
        ----------
        coefficients, components : torch.Tensor
            Current NMF factors.

        Returns
        -------
        torch.Tensor
            Mean absolute factor value.
        """
        factor = components if self.factor == "components" else coefficients
        return factor.abs().mean()


class HoyerRegularizer(Regularizer):
    """Squared deviation from a target Hoyer sparsity, averaged by row."""

    def __init__(
        self,
        target: float,
        *,
        weight: float,
        factor: str = "components",
        name: Optional[str] = None,
        start_iteration: int = 0,
        epsilon: float = 1e-12,
    ) -> None:
        if not 0.0 <= target <= 1.0:
            raise ValueError("target Hoyer sparsity must lie in [0, 1]")
        if factor not in {"coefficients", "components"}:
            raise ValueError("factor must be 'coefficients' or 'components'")
        super().__init__(
            weight=weight,
            name=name or f"hoyer_{factor}",
            start_iteration=start_iteration,
        )
        self.target = float(target)
        self.factor = factor
        self.epsilon = float(epsilon)

    def penalty(self, coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
        """Return mean squared target-sparsity error.

        Parameters
        ----------
        coefficients, components : torch.Tensor
            Current NMF factors.

        Returns
        -------
        torch.Tensor
            Scalar target-sparsity penalty.
        """
        factor = components if self.factor == "components" else coefficients
        width = factor.shape[1]
        if width <= 1:
            scores = torch.ones(factor.shape[0], dtype=factor.dtype, device=factor.device)
        else:
            l1 = factor.abs().sum(dim=1)
            l2 = factor.square().sum(dim=1).sqrt()
            dense_ratio = torch.full_like(l1, np.sqrt(width))
            ratio = torch.where(l2 > self.epsilon, l1 / l2.clamp_min(self.epsilon), dense_ratio)
            scores = (np.sqrt(width) - ratio) / (np.sqrt(width) - 1.0)
            scores = scores.clamp(0.0, 1.0)
        return (scores - self.target).square().mean()


class TotalVariationRegularizer(Regularizer):
    """Squared total variation of component rows."""

    def __init__(
        self,
        *,
        weight: float,
        shape: Optional[Tuple[int, ...]] = None,
        name: str = "total_variation",
        start_iteration: int = 0,
    ) -> None:
        super().__init__(weight=weight, name=name, start_iteration=start_iteration)
        self.shape = shape

    def validate(self, n_components: int, n_features: int) -> None:
        """Check that a requested component shape matches the data.

        Parameters
        ----------
        n_components : int
            Factorisation rank; accepted for the common validation contract.
        n_features : int
            Number of input features.

        Returns
        -------
        None
            The method returns normally when the shape is valid.
        """
        del n_components
        if self.shape is not None and int(np.prod(self.shape)) != n_features:
            raise ValueError(
                f"total-variation shape {self.shape} has {np.prod(self.shape)} values, "
                f"but the data have {n_features} features"
            )

    def penalty(self, coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
        """Return mean component total variation.

        Parameters
        ----------
        coefficients, components : torch.Tensor
            Current NMF factors.

        Returns
        -------
        torch.Tensor
            Scalar total-variation penalty.
        """
        del coefficients
        grid = components.reshape(components.shape[0], *self.shape) if self.shape else components
        # Axis 0 indexes components, so only the grid axes contribute.
        terms = [
            torch.diff(grid, dim=axis).square().sum()
            for axis in range(1, grid.ndim)
        ]
        if not terms:
            return components.new_zeros(())
        return torch.stack(terms).sum() / components.shape[0]


class GraphLaplacianRegularizer(Regularizer):
    """Graph-Laplacian smoothness on samples or features.

    For a symmetric non-negative adjacency matrix ``A``, the penalty is the
    weighted mean of ``(z_i - z_j)^2`` over its undirected edges. With
    ``factor="components"`` this is the feature-side objective
    ``tr(H L H.T)`` used by graph-regularized NMF; with
    ``factor="coefficients"`` it is the usual sample-manifold objective.

    Parameters
    ----------
    adjacency : array-like or scipy sparse matrix
        Symmetric, non-negative graph adjacency.
    weight : float
        Objective multiplier.
    factor : {"components", "coefficients"}, default="components"
        Factor whose graph axis is regularized.
    name : str, optional
        History key. A factor-specific name is used by default.
    start_iteration : int, default=0
        Iteration at which the term becomes active.
    """

    def __init__(
        self,
        adjacency: np.ndarray | sparse.spmatrix,
        *,
        weight: float,
        factor: str = "components",
        name: Optional[str] = None,
        start_iteration: int = 0,
    ) -> None:
        if factor not in {"components", "coefficients"}:
            raise ValueError("factor must be 'components' or 'coefficients'")
        matrix = sparse.coo_matrix(adjacency, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("adjacency must be square")
        if matrix.data.size and (not np.isfinite(matrix.data).all() or np.any(matrix.data < 0)):
            raise ValueError("adjacency weights must be finite and non-negative")
        difference = matrix - matrix.T
        if difference.nnz and np.max(np.abs(difference.data)) > 1e-10:
            raise ValueError("adjacency must be symmetric")
        upper = sparse.triu(matrix, k=1).tocoo()
        if upper.nnz == 0:
            raise ValueError("adjacency must contain at least one undirected edge")
        super().__init__(
            weight=weight,
            name=name or f"graph_laplacian_{factor}",
            start_iteration=start_iteration,
        )
        self.factor = factor
        self.n_vertices = int(matrix.shape[0])
        self._left = tuple(int(value) for value in upper.row)
        self._right = tuple(int(value) for value in upper.col)
        self._edge_weights = tuple(float(value) for value in upper.data)
        self._cache: dict[
            tuple[torch.device, torch.dtype],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

    def _edge_tensors(
        self, factor: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return cached edge indices and weights for one device and dtype."""
        key = (factor.device, factor.dtype)
        cached = self._cache.get(key)
        if cached is None:
            cached = (
                torch.as_tensor(self._left, dtype=torch.long, device=factor.device),
                torch.as_tensor(self._right, dtype=torch.long, device=factor.device),
                torch.as_tensor(self._edge_weights, dtype=factor.dtype, device=factor.device),
            )
            self._cache[key] = cached
        return cached

    def validate(self, n_components: int, n_features: int) -> None:
        """Check that the graph matches the regularized factor axis.

        Parameters
        ----------
        n_components : int
            Factorisation rank; accepted for the common validation contract.
        n_features : int
            Number of input features.

        Returns
        -------
        None
            The method returns normally when a feature graph is compatible.

        Notes
        -----
        A coefficient-side graph is checked against the sample count at
        penalty evaluation because the regularizer validation contract only
        receives rank and feature count.
        """
        del n_components
        if self.factor == "components" and self.n_vertices != n_features:
            raise ValueError(
                f"feature graph has {self.n_vertices} vertices, but the data have "
                f"{n_features} features"
            )

    def penalty(self, coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
        """Return normalized graph Dirichlet energy.

        Parameters
        ----------
        coefficients, components : torch.Tensor
            Current NMF factors.

        Returns
        -------
        torch.Tensor
            Weighted-edge mean squared difference.
        """
        factor = components.T if self.factor == "components" else coefficients
        if factor.shape[0] != self.n_vertices:
            raise ValueError(
                f"graph has {self.n_vertices} vertices, but the selected factor axis has "
                f"length {factor.shape[0]}"
            )
        left, right, weights = self._edge_tensors(factor)
        differences = factor[left] - factor[right]
        return (weights[:, None] * differences.square()).sum() / (
            weights.sum().clamp_min(torch.finfo(factor.dtype).eps) * factor.shape[1]
        )


@dataclass(frozen=True)
class DirectFiltration:
    """Apply a persistence backend directly to reshaped component rows.

    Parameters
    ----------
    backend : callable
        Persistence backend.
    shape : tuple of int, optional
        Structured shape of one component.
    keyword_inputs : mapping, optional
        Extra keyword arguments forwarded to the backend.
    """

    backend: Callable[..., Diagrams]
    shape: Optional[Tuple[int, ...]] = None
    keyword_inputs: Optional[Mapping[str, object]] = None

    def __call__(self, component: torch.Tensor) -> Diagrams:
        """Compute component persistence.

        Parameters
        ----------
        component : torch.Tensor
            Flat component row.

        Returns
        -------
        sequence of PersistenceInfo
            Persistence information by homology dimension.
        """
        value = component.reshape(self.shape) if self.shape else component
        return self.backend(value, **dict(self.keyword_inputs or {}))


@dataclass(frozen=True)
class GraphFiltration:
    """Bind an edge list to a graph persistence backend."""

    backend: Callable[[Sequence[Tuple[int, int]], torch.Tensor], Diagrams]
    edges: Sequence[Tuple[int, int]]

    def __call__(self, component: torch.Tensor) -> Diagrams:
        """Compute edge-filtration persistence.

        Parameters
        ----------
        component : torch.Tensor
            Edge-weight component row.

        Returns
        -------
        sequence of PersistenceInfo
            Persistence information by homology dimension.
        """
        return self.backend(self.edges, component)


class SlidingWindowFiltration:
    """Vietoris--Rips filtration of a normalized delay embedding."""

    def __init__(
        self,
        embedding_dimension: int,
        delay: int,
        *,
        backend: Optional[Callable[[torch.Tensor], Diagrams]] = None,
        normalization_floor: float = 1e-12,
    ) -> None:
        if embedding_dimension <= 1 or delay <= 0:
            raise ValueError("embedding_dimension must exceed one and delay must be positive")
        self.embedding_dimension = int(embedding_dimension)
        self.delay = int(delay)
        self.backend = backend or GudhiVietorisRipsComplex(dim=1, p=2)
        self.normalization_floor = float(normalization_floor)
        self._embedder = TimeDelayEmbeddingTorch(
            dim=self.embedding_dimension,
            delay=self.delay,
        )

    def __call__(self, component: torch.Tensor) -> Diagrams:
        """Compute sliding-window persistence.

        Parameters
        ----------
        component : torch.Tensor
            One time-series component.

        Returns
        -------
        sequence of PersistenceInfo
            Persistence information by homology dimension.
        """
        cloud = self._embedder(component)
        cloud = center_point_cloud_torch(cloud, eps=self.normalization_floor)
        return self.backend(cloud)


class PersistenceRegularizer(Regularizer):
    """Apply a scalar persistence score independently to component rows."""

    requires_unit_max = True

    def __init__(
        self,
        filtration: Filtration,
        score: DiagramScore,
        *,
        weight: float,
        components: Optional[Sequence[int]] = None,
        name: str = "persistence",
        start_iteration: int = 0,
        reduction: str = "sum",
    ) -> None:
        if reduction not in {"sum", "mean"}:
            raise ValueError("reduction must be 'sum' or 'mean'")
        super().__init__(weight=weight, name=name, start_iteration=start_iteration)
        self.filtration = filtration
        self.score = score
        self.components = None if components is None else tuple(int(i) for i in components)
        self.reduction = reduction

    def validate(self, n_components: int, n_features: int) -> None:
        """Validate selected component indices.

        Parameters
        ----------
        n_components : int
            Factorisation rank.
        n_features : int
            Number of features; accepted for the common validation contract.

        Returns
        -------
        None
            The method returns normally when every index is valid.
        """
        indices = range(n_components) if self.components is None else self.components
        if any(index < 0 or index >= n_components for index in indices):
            raise ValueError("persistence regularizer component index is out of range")
        shape = getattr(self.filtration, "shape", None)
        if shape is not None and int(np.prod(shape)) != n_features:
            raise ValueError(
                f"filtration shape {shape} has {np.prod(shape)} values, "
                f"but the data have {n_features} features"
            )
        edges = getattr(self.filtration, "edges", None)
        if edges is not None and len(edges) != n_features:
            raise ValueError("graph filtration edge count does not match the feature count")

    def penalty(self, coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
        """Return the aggregated persistence score.

        Parameters
        ----------
        coefficients, components : torch.Tensor
            Current NMF factors.

        Returns
        -------
        torch.Tensor
            Scalar persistence penalty.
        """
        del coefficients
        indices = range(components.shape[0]) if self.components is None else self.components
        values = [self.score(self.filtration(components[index])) for index in indices]
        if not values:
            return components.new_zeros(())
        stacked = torch.stack(values)
        return stacked.sum() if self.reduction == "sum" else stacked.mean()


class PeriodicityRegularizer(Regularizer):
    """Permutation-invariant periodicity target penalty from the manuscript."""

    def __init__(
        self,
        targets: Sequence[float],
        filtration: SlidingWindowFiltration,
        *,
        weight: float,
        name: str = "periodicity",
        start_iteration: int = 0,
        reduction: str = "sum",
    ) -> None:
        if not targets:
            raise ValueError("periodicity targets must not be empty")
        if any(not 0.0 <= float(value) <= 1.0 for value in targets):
            raise ValueError("periodicity targets must lie in [0, 1]")
        if reduction not in {"sum", "mean"}:
            raise ValueError("reduction must be 'sum' or 'mean'")
        super().__init__(weight=weight, name=name, start_iteration=start_iteration)
        self.targets = tuple(float(value) for value in targets)
        self.filtration = filtration
        self.reduction = reduction

    def validate(self, n_components: int, n_features: int) -> None:
        """Check target count and embedding feasibility.

        Parameters
        ----------
        n_components : int
            Factorisation rank.
        n_features : int
            Signal length.

        Returns
        -------
        None
            The method returns normally when settings are feasible.
        """
        if len(self.targets) != n_components:
            raise ValueError(
                f"periodicity requires one target per component: "
                f"{len(self.targets)} != {n_components}"
            )
        required = (self.filtration.embedding_dimension - 1) * self.filtration.delay + 1
        if n_features < required:
            raise ValueError(
                f"signal length {n_features} is too short for an embedding requiring {required} values"
            )

    def penalty(self, coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
        """Return sorted periodicity target error.

        Parameters
        ----------
        coefficients, components : torch.Tensor
            Current NMF factors.

        Returns
        -------
        torch.Tensor
            Scalar assignment loss.
        """
        del coefficients
        scores = []
        for row in components:
            diagrams = self.filtration(row)
            h1 = next((info for info in diagrams if info.dimension == 1), None)
            scores.append(row.new_zeros(()) if h1 is None else periodicity_from_diagram(h1))
        ordered_scores = torch.sort(torch.stack(scores)).values
        targets = torch.tensor(sorted(self.targets), dtype=components.dtype, device=components.device)
        errors = (ordered_scores - targets).square()
        return errors.sum() if self.reduction == "sum" else errors.mean()


class CliqueRegularizer(Regularizer):
    """Direct Kruskal implementation of the paper's clique-promoting score."""

    requires_unit_max = True

    def __init__(
        self,
        edges: Sequence[Tuple[int, int]],
        *,
        weight: float,
        alpha: float = 1.0,
        components: Optional[Sequence[int]] = None,
        name: str = "clique",
        start_iteration: int = 0,
        reduction: str = "sum",
    ) -> None:
        if not edges:
            raise ValueError("edges must not be empty")
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if reduction not in {"sum", "mean"}:
            raise ValueError("reduction must be 'sum' or 'mean'")
        super().__init__(weight=weight, name=name, start_iteration=start_iteration)
        self.edges = tuple((int(u), int(v)) for u, v in edges)
        self.alpha = float(alpha)
        self.components = None if components is None else tuple(int(i) for i in components)
        self.reduction = reduction

    def validate(self, n_components: int, n_features: int) -> None:
        """Validate edge count and selected component indices.

        Parameters
        ----------
        n_components : int
            Factorisation rank.
        n_features : int
            Number of edge features.

        Returns
        -------
        None
            The method returns normally when settings are valid.
        """
        if len(self.edges) != n_features:
            raise ValueError(f"edge count {len(self.edges)} does not match {n_features} features")
        indices = range(n_components) if self.components is None else self.components
        if any(index < 0 or index >= n_components for index in indices):
            raise ValueError("clique regularizer component index is out of range")

    def _maximum_spanning_tree_mask(self, weights: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(weights.detach(), descending=True).cpu().tolist()
        vertices = sorted({vertex for edge in self.edges for vertex in edge})
        parent = {vertex: vertex for vertex in vertices}

        def find(vertex: int) -> int:
            while parent[vertex] != vertex:
                parent[vertex] = parent[parent[vertex]]
                vertex = parent[vertex]
            return vertex

        selected: list[int] = []
        for edge_index in order:
            left, right = self.edges[edge_index]
            left_root, right_root = find(left), find(right)
            if left_root == right_root:
                continue
            parent[right_root] = left_root
            selected.append(edge_index)
        if len(selected) != max(0, len(vertices) - 1):
            raise ValueError("clique score requires a connected feature graph")
        mask = torch.zeros(len(self.edges), dtype=torch.bool, device=weights.device)
        mask[selected] = True
        return mask

    def penalty(self, coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
        """Return the clique-promoting objective from the MWST formula.

        Parameters
        ----------
        coefficients, components : torch.Tensor
            Current NMF factors.

        Returns
        -------
        torch.Tensor
            Non-positive scalar clique score.
        """
        del coefficients
        indices = range(components.shape[0]) if self.components is None else self.components
        values = []
        for index in indices:
            row = components[index]
            tree = self._maximum_spanning_tree_mask(row)
            values.append(-((1.0 - row[tree]).square().sum() + self.alpha * row[~tree].square().sum()))
        if not values:
            return components.new_zeros(())
        stacked = torch.stack(values)
        return stacked.sum() if self.reduction == "sum" else stacked.mean()


__all__ = [
    "CallableRegularizer",
    "CliqueRegularizer",
    "DirectFiltration",
    "Filtration",
    "GraphFiltration",
    "GraphLaplacianRegularizer",
    "HoyerRegularizer",
    "L1Regularizer",
    "PeriodicityRegularizer",
    "PersistenceRegularizer",
    "Regularizer",
    "SlidingWindowFiltration",
    "TotalVariationRegularizer",
]
