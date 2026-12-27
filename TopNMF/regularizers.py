"""Composable regularizers for non-negative matrix factorisation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from numbers import Integral
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch
from scipy import sparse
from scipy.sparse import csgraph

from .periodicity import (
    PeriodicityMethod,
    SlidingWindowFiltration,
    _component_periodicity_scores_impl,
    _period_bounds,
    component_periodicity_scores,
    temporal_repetition_score,
)
from .persistence import PersistenceInfo
from .utils import _row_hoyer_sparsity


Diagrams = Sequence[PersistenceInfo]
DiagramScore = Callable[[Diagrams], torch.Tensor]


class Filtration(Protocol):
    """Callable that maps one component row to persistence information."""

    def __call__(self, component: torch.Tensor) -> Diagrams:
        """Compute persistence information for one component."""


class Regularizer(ABC):
    """Base class for a weighted differentiable objective term.

    Attributes
    ----------
    factor : {"both", "components", "coefficients"}
        Factors on which the penalty depends. Set this to ``"components"``
        for a penalty independent of the coefficients so that fitting can
        minimize over the coefficients by NNLS.
    """

    factor: str = "both"
    requires_unit_max = False
    scale_degree: int = 0

    def __init__(
        self,
        weight: float,
        name: str,
        start_iteration: int = 0,
        *,
        ramp_iterations: int = 0,
    ) -> None:
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("regularizer weight must be finite and non-negative")
        if not name:
            raise ValueError("regularizer name must not be empty")
        if start_iteration < 0:
            raise ValueError("start_iteration must be non-negative")
        if (
            isinstance(ramp_iterations, bool)
            or not isinstance(ramp_iterations, Integral)
            or ramp_iterations < 0
        ):
            raise ValueError("ramp_iterations must be a non-negative integer")
        self.weight = float(weight)
        self.name = name
        self.start_iteration = int(start_iteration)
        self.ramp_iterations = int(ramp_iterations)

    def weight_multiplier(self, iteration: int) -> float:
        """Return the scheduled multiplier in ``[0, 1]`` at ``iteration``.

        Parameters
        ----------
        iteration : int
            Zero-based optimization iteration.

        Returns
        -------
        float
            Cosine-ramped multiplier from ``0`` to ``1`` over
            ``ramp_iterations`` updates after ``start_iteration``.
        """
        if self.weight == 0.0 or iteration < self.start_iteration:
            return 0.0
        elapsed = iteration - self.start_iteration
        if self.ramp_iterations <= 0 or elapsed >= self.ramp_iterations:
            return 1.0
        return 0.5 * (1.0 - math.cos(math.pi * (elapsed + 1) / (self.ramp_iterations + 1)))

    @property
    def full_activation_iteration(self) -> int:
        """Return the first iteration at which the term reaches full schedule.

        Returns
        -------
        int
            Iteration index after start and any ramp period.
        """
        return self.start_iteration + self.ramp_iterations

    @abstractmethod
    def penalty(self, coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
        """Return the unweighted scalar penalty."""

    def penalty_with_cache(
        self,
        coefficients: torch.Tensor,
        components: torch.Tensor,
        cache: dict[Any, Any],
        *,
        tolerance: float,
        max_steps: int,
        force_exact: bool = False,
    ) -> tuple[torch.Tensor, bool]:
        """Evaluate the penalty while optionally reusing cached discrete state.

        Parameters
        ----------
        coefficients, components : torch.Tensor
            Current NMF factors.
        cache : dict
            Mutable cache dictionary owned by the fitting loop.
        tolerance : float
            Infinity-norm displacement tolerance for cache reuse.
        max_steps : int
            Maximum consecutive evaluations before forcing an exact refresh.
        force_exact : bool, default=False
            Ignore cached state and evaluate exactly.

        Returns
        -------
        value, is_exact : tuple
            Scalar penalty tensor and whether it was evaluated exactly.
        """
        del cache, tolerance, max_steps, force_exact
        return self.penalty(coefficients, components), True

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
    """Wrap a custom ``(W, H) -> scalar`` callable as a regularizer.

    Parameters
    ----------
    function : callable
        Computes an unweighted scalar penalty from coefficients and components.
    weight : float
        Objective multiplier.
    name : str
        Key for the penalty in the objective history.
    factor : {"both", "components", "coefficients"}, default="both"
        Declared dependence of the callable. Use ``"components"`` when the
        result and its component gradient are independent of the coefficients.
    start_iteration : int, default=0
        First update for which the penalty is active.
    """

    def __init__(
        self,
        function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        weight: float,
        name: str,
        start_iteration: int = 0,
        ramp_iterations: int = 0,
        factor: str = "both",
        scale_degree: int = 0,
    ) -> None:
        if factor not in {"both", "components", "coefficients"}:
            raise ValueError("factor must be 'both', 'components' or 'coefficients'")
        super().__init__(
            weight=weight,
            name=name,
            start_iteration=start_iteration,
            ramp_iterations=ramp_iterations,
        )
        self.factor = factor
        self.scale_degree = int(scale_degree)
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
        ramp_iterations: int = 0,
    ) -> None:
        if factor not in {"coefficients", "components"}:
            raise ValueError("factor must be 'coefficients' or 'components'")
        super().__init__(
            weight=weight,
            name=name or f"l1_{factor}",
            start_iteration=start_iteration,
            ramp_iterations=ramp_iterations,
        )
        self.factor = factor
        self.scale_degree = 1 if factor == "coefficients" else 0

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
        ramp_iterations: int = 0,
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
            ramp_iterations=ramp_iterations,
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
        scores = _row_hoyer_sparsity(factor, self.epsilon)
        return (scores - self.target).square().mean()


class TotalVariationRegularizer(Regularizer):
    """Squared total variation of component rows."""

    factor = "components"

    def __init__(
        self,
        *,
        weight: float,
        shape: Optional[Tuple[int, ...]] = None,
        name: str = "total_variation",
        start_iteration: int = 0,
        ramp_iterations: int = 0,
    ) -> None:
        super().__init__(
            weight=weight,
            name=name,
            start_iteration=start_iteration,
            ramp_iterations=ramp_iterations,
        )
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
        ramp_iterations: int = 0,
    ) -> None:
        if factor not in {"components", "coefficients"}:
            raise ValueError("factor must be 'components' or 'coefficients'")
        matrix = sparse.coo_matrix(adjacency, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("adjacency must be square")
        if matrix.data.size and (not np.isfinite(matrix.data).all() or np.any(matrix.data < 0)):
            raise ValueError("adjacency weights must be finite and non-negative")
        difference = matrix - matrix.T
        if difference.nnz:
            excess = abs(difference) - 1e-10 * matrix.maximum(matrix.T)
            if np.any(excess.data > 0):
                raise ValueError("adjacency must be symmetric")
        upper = sparse.triu(matrix, k=1).tocoo()
        upper.sum_duplicates()
        upper.eliminate_zeros()
        if upper.nnz == 0:
            raise ValueError("adjacency must contain at least one undirected edge")
        super().__init__(
            weight=weight,
            name=name or f"graph_laplacian_{factor}",
            start_iteration=start_iteration,
            ramp_iterations=ramp_iterations,
        )
        self.factor = factor
        self.scale_degree = 2 if factor == "coefficients" else 0
        self.n_vertices = int(matrix.shape[0])
        self._left = tuple(int(value) for value in upper.row)
        self._right = tuple(int(value) for value in upper.col)
        relative_weights = upper.data / upper.data.max()
        self._edge_weights = tuple((relative_weights / relative_weights.sum()).tolist())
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
        return (weights[:, None] * differences.square()).sum() / factor.shape[1]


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

    def can_reuse_cache(
        self,
        component: torch.Tensor,
        slot_cache: Optional[dict[str, Any]],
        *,
        tolerance: float,
        max_steps: int,
    ) -> bool:
        """Check whether a cached direct-filtration plan remains valid.

        Parameters
        ----------
        component : torch.Tensor
            Current flat component row.
        slot_cache : dict or None
            Per-component cache dictionary.
        tolerance : float
            Infinity-norm displacement tolerance.
        max_steps : int
            Maximum consecutive evaluations before forcing an exact refresh.

        Returns
        -------
        bool
            ``True`` when the cached plan may be reused.
        """
        if (
            not slot_cache
            or self.keyword_inputs
            or tolerance <= 0.0
            or max_steps <= 1
            or "plan" not in slot_cache
            or slot_cache.get("steps", max_steps) >= max_steps
        ):
            return False
        if (
            getattr(self.backend, "compute_plan", None) is None
            or getattr(self.backend, "evaluate_plan", None) is None
        ):
            return False
        value = component.detach().reshape(self.shape) if self.shape else component.detach()
        return float((value - slot_cache["plan"].reference).abs().max().item()) <= tolerance

    def compute_with_cache(
        self,
        component: torch.Tensor,
        slot_cache: dict[str, Any],
        *,
        tolerance: float = 0.0,
        max_steps: int = 1,
        force_exact: bool = False,
        min_dim: Optional[int] = None,
    ) -> tuple[Diagrams, bool]:
        """Compute persistence while optionally reusing a backend plan.

        Parameters
        ----------
        component : torch.Tensor
            Flat component row.
        slot_cache : dict
            Mutable per-component cache dictionary.
        tolerance : float, default=0.0
            Infinity-norm displacement tolerance for cache reuse.
        max_steps : int, default=1
            Maximum consecutive evaluations before forcing an exact refresh.
        force_exact : bool, default=False
            Ignore cached plans and recompute exactly.
        min_dim : int, optional
            Optional lowest homology dimension forwarded to backends that
            support it.

        Returns
        -------
        diagrams, is_exact : tuple
            Persistence information and whether it was computed exactly.
        """
        value = component.reshape(self.shape) if self.shape else component
        kwargs = dict(self.keyword_inputs or {})
        compute_plan = getattr(self.backend, "compute_plan", None)
        evaluate_plan = getattr(self.backend, "evaluate_plan", None)
        if compute_plan is None or evaluate_plan is None or kwargs:
            return self.backend(value, **kwargs), True
        can_reuse = (
            not force_exact
            and tolerance > 0.0
            and max_steps > 1
            and "plan" in slot_cache
            and slot_cache.get("steps", max_steps) < max_steps
        )
        if can_reuse:
            plan = slot_cache["plan"]
            disp = float((value.detach() - plan.reference).abs().max().item())
            if disp <= tolerance:
                slot_cache["steps"] = int(slot_cache["steps"]) + 1
                return evaluate_plan(value, plan), False
        if min_dim is not None:
            try:
                diagrams, plan = compute_plan(value, min_dim=min_dim)
            except TypeError:
                diagrams, plan = compute_plan(value)
        else:
            diagrams, plan = compute_plan(value)
        slot_cache["plan"] = plan
        slot_cache["steps"] = 1
        return diagrams, True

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

    def __post_init__(self) -> None:
        object.__setattr__(self, "edges", tuple((int(u), int(v)) for u, v in self.edges))

    def can_reuse_cache(
        self,
        component: torch.Tensor,
        slot_cache: Optional[dict[str, Any]],
        *,
        tolerance: float,
        max_steps: int,
    ) -> bool:
        """Check whether a cached graph-filtration plan remains valid.

        Parameters
        ----------
        component : torch.Tensor
            Current edge-weight component row.
        slot_cache : dict or None
            Per-component cache dictionary.
        tolerance : float
            Infinity-norm displacement tolerance.
        max_steps : int
            Maximum consecutive evaluations before forcing an exact refresh.

        Returns
        -------
        bool
            ``True`` when the cached plan may be reused.
        """
        if (
            not slot_cache
            or tolerance <= 0.0
            or max_steps <= 1
            or "plan" not in slot_cache
            or slot_cache.get("steps", max_steps) >= max_steps
        ):
            return False
        if (
            getattr(self.backend, "compute_plan", None) is None
            or getattr(self.backend, "evaluate_plan", None) is None
        ):
            return False
        return float((component.detach() - slot_cache["plan"].reference).abs().max().item()) <= tolerance

    def compute_with_cache(
        self,
        component: torch.Tensor,
        slot_cache: dict[str, Any],
        *,
        tolerance: float = 0.0,
        max_steps: int = 1,
        force_exact: bool = False,
        min_dim: Optional[int] = None,
    ) -> tuple[Diagrams, bool]:
        """Compute graph persistence while optionally reusing a cached plan.

        Parameters
        ----------
        component : torch.Tensor
            Edge-weight component row.
        slot_cache : dict
            Mutable per-component cache dictionary.
        tolerance : float, default=0.0
            Infinity-norm displacement tolerance for cache reuse.
        max_steps : int, default=1
            Maximum consecutive evaluations before forcing an exact refresh.
        force_exact : bool, default=False
            Ignore cached plans and recompute exactly.
        min_dim : int, optional
            Unused compatibility parameter.

        Returns
        -------
        diagrams, is_exact : tuple
            Persistence information and whether it was computed exactly.
        """
        del min_dim
        compute_plan = getattr(self.backend, "compute_plan", None)
        evaluate_plan = getattr(self.backend, "evaluate_plan", None)
        if compute_plan is None or evaluate_plan is None:
            return self.backend(self.edges, component), True
        can_reuse = (
            not force_exact
            and tolerance > 0.0
            and max_steps > 1
            and "plan" in slot_cache
            and slot_cache.get("steps", max_steps) < max_steps
        )
        if can_reuse:
            plan = slot_cache["plan"]
            disp = float((component.detach() - plan.reference).abs().max().item())
            if disp <= tolerance:
                slot_cache["steps"] = int(slot_cache["steps"]) + 1
                return evaluate_plan(component, plan), False
        diagrams, plan = compute_plan(self.edges, component)
        slot_cache["plan"] = plan
        slot_cache["steps"] = 1
        return diagrams, True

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


class PersistenceRegularizer(Regularizer):
    """Apply a scalar persistence score independently to component rows."""

    factor = "components"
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
        ramp_iterations: int = 0,
        reduction: str = "sum",
    ) -> None:
        if reduction not in {"sum", "mean"}:
            raise ValueError("reduction must be 'sum' or 'mean'")
        super().__init__(
            weight=weight,
            name=name,
            start_iteration=start_iteration,
            ramp_iterations=ramp_iterations,
        )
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

    def penalty_with_cache(
        self,
        coefficients: torch.Tensor,
        components: torch.Tensor,
        cache: dict[Any, Any],
        *,
        tolerance: float,
        max_steps: int,
        force_exact: bool = False,
    ) -> tuple[torch.Tensor, bool]:
        """Return aggregated persistence score while optionally reusing plans.

        Parameters
        ----------
        coefficients, components : torch.Tensor
            Current NMF factors.
        cache : dict
            Mutable per-component cache dictionary.
        tolerance : float
            Infinity-norm displacement tolerance for cache reuse.
        max_steps : int
            Maximum consecutive evaluations before forcing an exact refresh.
        force_exact : bool, default=False
            Ignore cached plans and recompute exactly.

        Returns
        -------
        value, is_exact : tuple
            Scalar persistence penalty and whether all components were exact.
        """
        del coefficients
        indices = list(range(components.shape[0]) if self.components is None else self.components)
        compute_with_cache = getattr(self.filtration, "compute_with_cache", None)
        # Synchronize refreshes across components so all slots stay on the same
        # exact/cached schedule instead of drifting apart.
        refresh_all = force_exact or tolerance <= 0.0 or max_steps <= 1
        can_reuse = getattr(self.filtration, "can_reuse_cache", None)
        if not refresh_all and indices:
            if can_reuse is None:
                refresh_all = True
            else:
                for index in indices:
                    if not can_reuse(
                        components[index],
                        cache.get(index),
                        tolerance=tolerance,
                        max_steps=max_steps,
                    ):
                        refresh_all = True
                        break
        values = []
        all_exact = True
        for index in indices:
            if compute_with_cache is not None:
                slot = cache.setdefault(index, {})
                diagrams, is_exact = compute_with_cache(
                    components[index],
                    slot,
                    tolerance=tolerance,
                    max_steps=max_steps,
                    force_exact=refresh_all,
                )
                all_exact = all_exact and is_exact
            else:
                diagrams = self.filtration(components[index])
            values.append(self.score(diagrams))
        if not values:
            return components.new_zeros(()), True
        stacked = torch.stack(values)
        return (stacked.sum() if self.reduction == "sum" else stacked.mean()), all_exact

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
        value, _ = self.penalty_with_cache(
            coefficients,
            components,
            cache={},
            tolerance=0.0,
            max_steps=1,
            force_exact=True,
        )
        return value


class PeriodicityRegularizer(Regularizer):
    """Match component periodicities to a multiset of target scores.

    Parameters
    ----------
    targets : sequence of float
        One target in [0, 1] per component, in any order.
    filtration : SlidingWindowFiltration, optional
        Sliding-window geometry for the hybrid and persistence methods.
    weight : float
        Objective multiplier.
    method : {"hybrid", "persistence", "repetition"}, default="persistence"
        Evidence used for matching. The persistence method uses manuscript PerS.
    period_range : tuple of int, optional
        Inclusive bounds on repetition lags, in samples.
    name : str, optional
        Objective history key.
    start_iteration : int, default=0
        First update at which the term is active.
    ramp_iterations : int, default=0
        Optional cosine weight ramp duration after ``start_iteration``.
    repetition_warmup : int, default=0
        For ``method="persistence"``, number of updates after
        ``start_iteration`` that blend from hybrid repetition-plus-PerS
        toward pure PerS to escape empty-H1 dead zones.
    reduction : {"sum", "mean"}, default="sum"
        Aggregation over matched component scores.
    """

    factor = "components"

    def __init__(
        self,
        targets: Sequence[float],
        filtration: SlidingWindowFiltration | None = None,
        *,
        weight: float,
        method: PeriodicityMethod = "persistence",
        period_range: tuple[int, int] | None = None,
        name: str = "periodicity",
        start_iteration: int = 0,
        ramp_iterations: int = 0,
        repetition_warmup: int = 0,
        reduction: str = "sum",
    ) -> None:
        targets = tuple(float(value) for value in targets)
        if not targets:
            raise ValueError("periodicity targets must not be empty")
        if any(not 0.0 <= value <= 1.0 for value in targets):
            raise ValueError("periodicity targets must lie in [0, 1]")
        if reduction not in {"sum", "mean"}:
            raise ValueError("reduction must be 'sum' or 'mean'")
        if (
            isinstance(repetition_warmup, bool)
            or not isinstance(repetition_warmup, Integral)
            or repetition_warmup < 0
        ):
            raise ValueError("repetition_warmup must be a non-negative integer")
        super().__init__(
            weight=weight,
            name=name,
            start_iteration=start_iteration,
            ramp_iterations=ramp_iterations,
        )
        if method not in {"hybrid", "persistence", "repetition"}:
            raise ValueError(f"unknown periodicity method: {method!r}")
        if method != "repetition" and filtration is None:
            raise ValueError("a sliding-window filtration is required for persistence")
        if method == "persistence" and period_range is not None:
            raise ValueError("period_range applies to the hybrid and repetition methods")
        self.targets = tuple(sorted(targets))
        self.method = method
        self.period_range = period_range
        self.filtration = filtration
        self.repetition_warmup = int(repetition_warmup)
        self.reduction = reduction

    @property
    def full_activation_iteration(self) -> int:
        """Return the first iteration at which both ramp and warmup end.

        Returns
        -------
        int
            Iteration index after start, ramp, and repetition warm-up.
        """
        return self.start_iteration + max(self.ramp_iterations, self.repetition_warmup)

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
        if self.method != "persistence":
            _period_bounds(n_features, self.period_range)
        if self.method == "repetition":
            return
        assert self.filtration is not None
        required = (self.filtration.embedding_dimension - 1) * self.filtration.delay + 1
        if n_features < required:
            raise ValueError(
                f"signal length {n_features} is too short for an embedding requiring {required} values"
            )

    def penalty_with_context(
        self,
        coefficients: torch.Tensor,
        components: torch.Tensor,
        *,
        iteration: int,
        cache: Optional[dict[Any, Any]] = None,
        tolerance: float = 0.0,
        max_steps: int = 1,
        force_exact: bool = True,
    ) -> tuple[torch.Tensor, bool]:
        """Evaluate periodicity loss with optional warmup blending and caching.

        Parameters
        ----------
        coefficients, components : torch.Tensor
            Current NMF factors.
        iteration : int
            Zero-based optimization iteration.
        cache : dict, optional
            Mutable per-component cache dictionary.
        tolerance : float, default=0.0
            Infinity-norm displacement tolerance on the normalized point cloud.
        max_steps : int, default=1
            Maximum consecutive evaluations before forcing an exact refresh.
        force_exact : bool, default=True
            Ignore cached Rips plans and recompute exactly.

        Returns
        -------
        loss, is_exact : tuple
            Scalar assignment loss and whether all diagrams were exact.
        """
        del coefficients
        scores, _, is_exact = _component_periodicity_scores_impl(
            components,
            self.filtration,
            method=self.method,
            period_range=self.period_range,
            cache=cache,
            tolerance=tolerance,
            max_steps=max_steps,
            force_exact=force_exact,
        )
        if (
            self.method == "persistence"
            and self.repetition_warmup > 0
            and self.start_iteration <= iteration < self.start_iteration + self.repetition_warmup
        ):
            alpha = (iteration - self.start_iteration + 1) / (self.repetition_warmup + 1)
            repetition = temporal_repetition_score(components)
            hybrid_scores = repetition * (1.0 + scores.clamp(0.0, 1.0)) / 2.0
            scores = (1.0 - alpha) * hybrid_scores + alpha * scores
        ordered_scores = torch.sort(scores, stable=True).values
        targets = components.new_tensor(self.targets)
        errors = (ordered_scores - targets).square()
        return (errors.sum() if self.reduction == "sum" else errors.mean()), is_exact

    def penalty_with_cache(
        self,
        coefficients: torch.Tensor,
        components: torch.Tensor,
        cache: dict[Any, Any],
        *,
        tolerance: float,
        max_steps: int,
        force_exact: bool = False,
    ) -> tuple[torch.Tensor, bool]:
        """Return sorted periodicity error while optionally reusing Rips plans.

        Parameters
        ----------
        coefficients, components : torch.Tensor
            Current NMF factors.
        cache : dict
            Mutable per-component cache dictionary.
        tolerance : float
            Infinity-norm displacement tolerance on the normalized point cloud.
        max_steps : int
            Maximum consecutive evaluations before forcing an exact refresh.
        force_exact : bool, default=False
            Ignore cached plans and recompute exactly.

        Returns
        -------
        loss, is_exact : tuple
            Scalar assignment loss and whether all diagrams were exact.
        """
        return self.penalty_with_context(
            coefficients,
            components,
            iteration=self.full_activation_iteration,
            cache=cache,
            tolerance=tolerance,
            max_steps=max_steps,
            force_exact=force_exact,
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
        scores = component_periodicity_scores(
            components, self.filtration, method=self.method, period_range=self.period_range
        )
        ordered_scores = torch.sort(scores, stable=True).values
        targets = components.new_tensor(self.targets)
        errors = (ordered_scores - targets).square()
        return errors.sum() if self.reduction == "sum" else errors.mean()


class CliqueRegularizer(Regularizer):
    """Direct Kruskal implementation of the paper's clique-promoting score."""

    factor = "components"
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
        ramp_iterations: int = 0,
        reduction: str = "sum",
    ) -> None:
        if not edges:
            raise ValueError("edges must not be empty")
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if reduction not in {"sum", "mean"}:
            raise ValueError("reduction must be 'sum' or 'mean'")
        super().__init__(
            weight=weight,
            name=name,
            start_iteration=start_iteration,
            ramp_iterations=ramp_iterations,
        )
        self.edges = tuple((int(u), int(v)) for u, v in edges)
        self.alpha = float(alpha)
        self.components = None if components is None else tuple(int(i) for i in components)
        self.reduction = reduction
        vertices = sorted({vertex for edge in self.edges for vertex in edge})
        vertex_to_idx = {vertex: idx for idx, vertex in enumerate(vertices)}
        self._n_vertices = len(vertices)
        self._u_np = np.array([vertex_to_idx[u] for u, _ in self.edges], dtype=np.int32)
        self._v_np = np.array([vertex_to_idx[v] for _, v in self.edges], dtype=np.int32)
        canonical = [(u, v) if u <= v else (v, u) for u, v in self.edges]
        self._has_parallel_edges = len(set(canonical)) != len(canonical)
        if self._n_vertices <= 1:
            self._is_connected = True
        else:
            adj = sparse.csr_matrix(
                (np.ones(len(self.edges), dtype=np.int8), (self._u_np, self._v_np)),
                shape=(self._n_vertices, self._n_vertices),
            )
            n_comp, _ = csgraph.connected_components(adj, directed=False)
            self._is_connected = int(n_comp) == 1

    def validate(self, n_components: int, n_features: int) -> None:
        """Validate edge count, connectivity, and selected component indices.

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
        if not self._is_connected:
            raise ValueError("clique score requires a connected feature graph")

    def _maximum_spanning_tree_mask(self, weights: torch.Tensor) -> torch.Tensor:
        if not self._is_connected:
            raise ValueError("clique score requires a connected feature graph")
        w_np = weights.detach().to(device="cpu", dtype=torch.float64).numpy()
        order = np.argsort(-w_np, kind="stable")
        if not self._has_parallel_edges and len(self.edges) >= 32:
            ranks = np.empty(len(order), dtype=np.float64)
            ranks[order] = np.arange(1, len(order) + 1, dtype=np.float64)
            mat = sparse.csr_matrix(
                (ranks, (self._u_np, self._v_np)),
                shape=(self._n_vertices, self._n_vertices),
            )
            mst = csgraph.minimum_spanning_tree(mat)
            selected_np = order[mst.data.astype(np.int64) - 1]
            mask = torch.zeros(len(self.edges), dtype=torch.bool, device=weights.device)
            mask[torch.as_tensor(selected_np, dtype=torch.long, device=weights.device)] = True
            return mask

        parent = list(range(self._n_vertices))
        u_list = self._u_np.tolist()
        v_list = self._v_np.tolist()

        def find(vertex: int) -> int:
            while parent[vertex] != vertex:
                parent[vertex] = parent[parent[vertex]]
                vertex = parent[vertex]
            return vertex

        selected: list[int] = []
        target_edges = max(0, self._n_vertices - 1)
        for edge_index in order.tolist():
            left_root = find(u_list[edge_index])
            right_root = find(v_list[edge_index])
            if left_root == right_root:
                continue
            parent[right_root] = left_root
            selected.append(edge_index)
            if len(selected) == target_edges:
                break
        if len(selected) != target_edges:
            raise ValueError("clique score requires a connected feature graph")
        mask = torch.zeros(len(self.edges), dtype=torch.bool, device=weights.device)
        mask[torch.as_tensor(selected, dtype=torch.long, device=weights.device)] = True
        return mask

    def penalty_with_cache(
        self,
        coefficients: torch.Tensor,
        components: torch.Tensor,
        cache: dict[Any, Any],
        *,
        tolerance: float,
        max_steps: int,
        force_exact: bool = False,
    ) -> tuple[torch.Tensor, bool]:
        """Return clique-promoting objective while optionally reusing MWST masks.

        Parameters
        ----------
        coefficients, components : torch.Tensor
            Current NMF factors.
        cache : dict
            Mutable per-component cache dictionary.
        tolerance : float
            Infinity-norm displacement tolerance for cache reuse.
        max_steps : int
            Maximum consecutive evaluations before forcing an exact refresh.
        force_exact : bool, default=False
            Ignore cached masks and recompute exact maximum spanning trees.

        Returns
        -------
        value, is_exact : tuple
            Non-positive scalar clique score and whether all trees were exact.
        """
        del coefficients
        indices = list(range(components.shape[0]) if self.components is None else self.components)
        use_cache = tolerance > 0.0 and max_steps > 1
        refresh_all = force_exact or not use_cache
        if not refresh_all and indices:
            for index in indices:
                slot = cache.get(index)
                if not slot or "tree" not in slot or slot.get("steps", max_steps) >= max_steps:
                    refresh_all = True
                    break
                if float((components[index].detach() - slot["ref"]).abs().max().item()) > tolerance:
                    refresh_all = True
                    break
        values = []
        all_exact = True
        for index in indices:
            row = components[index]
            slot = cache.setdefault(index, {})
            if not refresh_all:
                tree = slot["tree"]
                slot["steps"] = int(slot["steps"]) + 1
                all_exact = False
            else:
                tree = self._maximum_spanning_tree_mask(row)
                if use_cache:
                    slot["tree"] = tree
                    slot["ref"] = row.detach().clone()
                    slot["steps"] = 1
            values.append(-((1.0 - row[tree]).square().sum() + self.alpha * row[~tree].square().sum()))
        if not values:
            return components.new_zeros(()), True
        stacked = torch.stack(values)
        return (stacked.sum() if self.reduction == "sum" else stacked.mean()), all_exact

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
        value, _ = self.penalty_with_cache(
            coefficients,
            components,
            cache={},
            tolerance=0.0,
            max_steps=1,
            force_exact=True,
        )
        return value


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
