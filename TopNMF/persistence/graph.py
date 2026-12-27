"""Persistent homology of edge-weighted graph filtrations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import gudhi
import numpy as np
import torch
from torch import nn

from . import PersistenceInfo

Edge = Tuple[int, int]
Simplex = Tuple[int, ...]


@dataclass(frozen=True)
class _GraphDimPlan:
    """Cached index tensors for one homology dimension of a graph filtration."""

    dimension: int
    creator_is_edge: torch.Tensor
    creator_index: torch.Tensor
    destroyer_kind: torch.Tensor  # 0=edge, 1=vertex, 2=truncation
    destroyer_index: torch.Tensor
    essential: torch.Tensor
    pairing: list[list[Optional[Simplex]]]


@dataclass(frozen=True)
class GraphPlan:
    """Cached graph-filtration pairings for trust-region reuse.

    Attributes
    ----------
    reference : torch.Tensor
        Detached edge-weight snapshot where pairings were computed.
    num_nodes : int
        Vertex count.
    dims : tuple of _GraphDimPlan
        Per-dimension index buffers.
    """

    reference: torch.Tensor
    num_nodes: int
    dims: tuple[_GraphDimPlan, ...]


__all__ = ["GraphFiltrationPH", "GraphPlan"]


class GraphFiltrationPH(nn.Module):
    """Persistence of a graph filtered by its edge weights.

    A graph carries no two-cells, so every one-dimensional class is essential.
    Such classes are reported with a death coordinate at ``truncation``, the
    end of the filtration domain, and are flagged in
    :attr:`~TopNMF.persistence.PersistenceInfo.essential`. This is the
    ``PH_1^tr`` convention of the manuscript: with ``superlevel=True`` and
    weights in ``[0, 1]`` the diagrams are

    ``PH_0 = {(1, w(e)) : e in a maximum spanning tree}`` and
    ``PH_1 = {(w(e), 0) : e outside that tree}``,

    so that the clique-promoting score of the manuscript is the sum of squared
    lifetimes over the two dimensions.

    Diagram coordinates are always returned on the original weight scale, as
    for :class:`~TopNMF.persistence.CubicalComplex`, and stay attached to the
    input tensor on the current smooth stratum.

    Parameters
    ----------
    max_dim : int, default=1
        Largest homology dimension.
    superlevel : bool, default=False
        Filter by decreasing weight, so that heavy edges appear first and all
        vertices are present from the start.
    truncation : float, optional
        Death coordinate assigned to essential classes, on the original weight
        scale. The default is ``0.0`` for a superlevel filtration and the
        largest edge weight for a sublevel one, in both cases the end of the
        filtration domain.
    num_nodes : int, optional
        Vertex count. Inferred from the edge list when omitted, which drops
        isolated vertices whose index exceeds every endpoint.
    """

    def __init__(
        self,
        max_dim: int = 1,
        superlevel: bool = False,
        *,
        truncation: Optional[float] = None,
        num_nodes: Optional[int] = None,
    ) -> None:
        super().__init__()
        if max_dim < 0:
            raise ValueError(f"max_dim must be non-negative, got {max_dim}")
        if num_nodes is not None and num_nodes <= 0:
            raise ValueError("num_nodes must be positive when provided")
        if truncation is not None and not math.isfinite(truncation):
            raise ValueError("truncation must be finite")
        self.max_dim = max_dim
        self.superlevel = superlevel
        self.truncation = None if truncation is None else float(truncation)
        self.num_nodes = None if num_nodes is None else int(num_nodes)
        self._edge_cache: Dict[
            tuple[int, int, Optional[int]],
            tuple[tuple[Edge, ...], List[Edge], Dict[Edge, int], np.ndarray, int],
        ] = {}

    @staticmethod
    def _canonical_edge(edge: Edge) -> Edge:
        u, v = edge
        return (u, v) if u <= v else (v, u)

    @staticmethod
    def _build_edge_lookup(all_edges: Sequence[Edge]) -> Dict[Edge, int]:
        edge_lookup: Dict[Edge, int] = {}
        for idx, edge in enumerate(all_edges):
            edge_lookup.setdefault(GraphFiltrationPH._canonical_edge(edge), idx)
        return edge_lookup

    def _validate_edges(
        self,
        all_edges: Sequence[Edge],
    ) -> tuple[List[Edge], Dict[Edge, int], np.ndarray, int]:
        """Validate edges and cache immutable tuple metadata."""
        if not all_edges:
            raise ValueError("all_edges must contain at least one edge.")
        if isinstance(all_edges, tuple):
            cache_key = (id(all_edges), len(all_edges), self.num_nodes)
            cached = self._edge_cache.get(cache_key)
            if cached is not None and cached[0] == all_edges:
                return cached[1], cached[2], cached[3], cached[4]
        normalized_edges = [(int(u), int(v)) for u, v in all_edges]
        canonical = [self._canonical_edge(edge) for edge in normalized_edges]
        if any(left < 0 for left, _ in canonical):
            raise ValueError("vertex indices must be non-negative")
        if any(left == right for left, right in canonical):
            raise ValueError("self-loops are not valid graph-filtration features")
        if len(canonical) != len(set(canonical)):
            raise ValueError("all_edges must not contain duplicate undirected edges")
        max_endpoint = max(max(edge) for edge in normalized_edges)
        num_nodes = self.num_nodes if self.num_nodes is not None else max_endpoint + 1
        if num_nodes <= max_endpoint:
            raise ValueError(
                f"num_nodes={num_nodes} does not cover endpoint index {max_endpoint}"
            )
        edge_lookup = self._build_edge_lookup(normalized_edges)
        edges_array = np.asarray(normalized_edges, dtype=np.int64).T
        if isinstance(all_edges, tuple):
            # Keep only a small bounded cache to avoid holding old tuples forever.
            if len(self._edge_cache) >= 8:
                self._edge_cache.clear()
            self._edge_cache[(id(all_edges), len(all_edges), self.num_nodes)] = (
                all_edges,
                normalized_edges,
                edge_lookup,
                edges_array,
                num_nodes,
            )
        return normalized_edges, edge_lookup, edges_array, num_nodes

    def _prepare_inputs_with_meta(
        self,
        all_edges: Sequence[Edge],
        edge_weight: Union[torch.Tensor, List[float]],
    ) -> Tuple[List[Edge], torch.Tensor, torch.Tensor, Dict[Edge, int], torch.Tensor, np.ndarray, int]:
        """Validate edges and build filtration values on the weight scale."""
        normalized_edges, edge_lookup, edges_array, num_nodes = self._validate_edges(all_edges)
        if isinstance(edge_weight, torch.Tensor):
            edge_weight_t = edge_weight.reshape(-1)
            if not edge_weight_t.is_floating_point():
                edge_weight_t = edge_weight_t.to(dtype=torch.get_default_dtype())
        else:
            edge_weight_t = torch.as_tensor(edge_weight, dtype=torch.get_default_dtype()).reshape(-1)
        if edge_weight_t.numel() != len(normalized_edges):
            raise ValueError(
                f"edge_weight length must match all_edges length: "
                f"{edge_weight_t.numel()} != {len(normalized_edges)}"
            )
        if not torch.isfinite(edge_weight_t).all() or torch.any(edge_weight_t < 0):
            raise ValueError("edge weights must be finite and non-negative")

        # Vertices are present from the start of either filtration. On
        # the unit cube the common superlevel birth is fixed at one.
        peak = edge_weight_t.max()
        if self.superlevel:
            vertex_values = torch.where(peak > 1.0, peak, 1.0).expand(num_nodes)
        else:
            vertex_values = edge_weight_t.new_zeros(num_nodes)
        if self.truncation is not None:
            truncation = torch.as_tensor(
                self.truncation, dtype=edge_weight_t.dtype, device=edge_weight_t.device
            )
            if self.superlevel and truncation > edge_weight_t.min():
                raise ValueError("superlevel truncation must be at or below the last edge weight")
            if not self.superlevel and truncation < peak:
                raise ValueError("sublevel truncation must be at or above the last edge weight")
        elif self.superlevel:
            truncation = torch.zeros((), dtype=edge_weight_t.dtype, device=edge_weight_t.device)
        else:
            truncation = peak
        return (
            normalized_edges,
            edge_weight_t,
            vertex_values,
            edge_lookup,
            truncation,
            edges_array,
            num_nodes,
        )

    def _prepare_inputs(
        self,
        all_edges: Sequence[Edge],
        edge_weight: Union[torch.Tensor, List[float]],
    ) -> Tuple[List[Edge], torch.Tensor, torch.Tensor, Dict[Edge, int], torch.Tensor]:
        """Validate edges and build filtration values on the weight scale.

        Parameters
        ----------
        all_edges : sequence of tuple of int
            Undirected edges in feature order.
        edge_weight : torch.Tensor or list of float
            Non-negative edge values.

        Returns
        -------
        tuple
            Normalized edges, edge weights, vertex weights, edge lookup table,
            and the truncation value, all on the original weight scale.
        """
        normalized_edges, edge_weight_t, vertex_values, edge_lookup, truncation, _, _ = (
            self._prepare_inputs_with_meta(all_edges, edge_weight)
        )
        return normalized_edges, edge_weight_t, vertex_values, edge_lookup, truncation

    def _build_simplex_tree(
        self,
        all_edges: Sequence[Edge],
        edge_values: torch.Tensor,
        vertex_values: torch.Tensor,
        *,
        edges_array: Optional[np.ndarray] = None,
    ) -> gudhi.SimplexTree:
        """Insert the graph into a simplex tree in filtration order.

        GUDHI filters by increasing value, so a superlevel filtration is
        represented by negated values. Diagram coordinates are read back from
        the original tensors, so the sign convention stays internal.
        """
        sign = -1.0 if self.superlevel else 1.0
        st = gudhi.SimplexTree()
        num_nodes = len(vertex_values)
        vertex_birth = sign * float(vertex_values[0].detach().cpu())
        st.insert_batch(
            np.arange(num_nodes, dtype=np.int64)[None, :],
            np.full(num_nodes, vertex_birth, dtype=np.float64),
        )
        if edges_array is None:
            edges_array = np.asarray(all_edges, dtype=np.int64).T
        weights_np = edge_values.detach().to(device="cpu", dtype=torch.float64).numpy()
        st.insert_batch(edges_array, sign * weights_np)
        st.make_filtration_non_decreasing()
        st.compute_persistence(persistence_dim_max=True)
        return st

    def _simplex_value(
        self,
        simplex: Simplex,
        edge_lookup: Dict[Edge, int],
        edge_values: torch.Tensor,
        vertex_values: torch.Tensor,
    ) -> torch.Tensor:
        """Return the weight at which ``simplex`` enters the filtration."""
        if len(simplex) == 1:
            return vertex_values[simplex[0]]
        if len(simplex) == 2:
            edge_idx = edge_lookup.get(self._canonical_edge((simplex[0], simplex[1])))
            if edge_idx is None:
                raise ValueError(f"simplex {simplex} was not found in all_edges.")
            return edge_values[edge_idx]
        raise ValueError("graph filtrations contain only vertices and edges")

    def _build_plans(
        self,
        st: gudhi.SimplexTree,
        edge_lookup: Dict[Edge, int],
        device: torch.device,
    ) -> tuple[_GraphDimPlan, ...]:
        """Extract vectorized index plans for all dimensions in one pass."""
        buckets_c_edge: list[list[bool]] = [[] for _ in range(self.max_dim + 1)]
        buckets_c_idx: list[list[int]] = [[] for _ in range(self.max_dim + 1)]
        buckets_d_kind: list[list[int]] = [[] for _ in range(self.max_dim + 1)]
        buckets_d_idx: list[list[int]] = [[] for _ in range(self.max_dim + 1)]
        buckets_ess: list[list[bool]] = [[] for _ in range(self.max_dim + 1)]
        buckets_pair: list[list[list[Optional[Simplex]]]] = [[] for _ in range(self.max_dim + 1)]

        for creator_raw, destroyer_raw in st.persistence_pairs():
            creator: Simplex = tuple(creator_raw)
            dim = len(creator) - 1
            if dim > self.max_dim:
                continue
            destroyer: Optional[Simplex] = tuple(destroyer_raw) or None
            if len(creator) == 1:
                buckets_c_edge[dim].append(False)
                buckets_c_idx[dim].append(creator[0])
            elif len(creator) == 2:
                edge_idx = edge_lookup.get(self._canonical_edge((creator[0], creator[1])))
                if edge_idx is None:
                    raise ValueError(f"simplex {creator} was not found in all_edges.")
                buckets_c_edge[dim].append(True)
                buckets_c_idx[dim].append(edge_idx)
            else:
                raise ValueError("graph filtrations contain only vertices and edges")

            if destroyer is None:
                buckets_d_kind[dim].append(2)
                buckets_d_idx[dim].append(0)
                buckets_ess[dim].append(True)
            elif len(destroyer) == 1:
                buckets_d_kind[dim].append(1)
                buckets_d_idx[dim].append(destroyer[0])
                buckets_ess[dim].append(False)
            elif len(destroyer) == 2:
                edge_idx = edge_lookup.get(self._canonical_edge((destroyer[0], destroyer[1])))
                if edge_idx is None:
                    raise ValueError(f"simplex {destroyer} was not found in all_edges.")
                buckets_d_kind[dim].append(0)
                buckets_d_idx[dim].append(edge_idx)
                buckets_ess[dim].append(False)
            else:
                raise ValueError("graph filtrations contain only vertices and edges")

            buckets_pair[dim].append([creator, destroyer])

        return tuple(
            _GraphDimPlan(
                dimension=dim,
                creator_is_edge=torch.tensor(buckets_c_edge[dim], dtype=torch.bool, device=device),
                creator_index=torch.tensor(buckets_c_idx[dim], dtype=torch.long, device=device),
                destroyer_kind=torch.tensor(buckets_d_kind[dim], dtype=torch.long, device=device),
                destroyer_index=torch.tensor(buckets_d_idx[dim], dtype=torch.long, device=device),
                essential=torch.tensor(buckets_ess[dim], dtype=torch.bool, device=device),
                pairing=buckets_pair[dim],
            )
            for dim in range(self.max_dim + 1)
        )

    def _values_and_truncation(
        self,
        edge_values: torch.Tensor,
        num_nodes: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        peak = edge_values.max()
        if self.superlevel:
            vertex_values = torch.where(peak > 1.0, peak, 1.0).expand(num_nodes)
        else:
            vertex_values = edge_values.new_zeros(num_nodes)
        if self.truncation is not None:
            truncation = torch.as_tensor(
                self.truncation, dtype=edge_values.dtype, device=edge_values.device
            )
        elif self.superlevel:
            truncation = torch.zeros((), dtype=edge_values.dtype, device=edge_values.device)
        else:
            truncation = peak
        return vertex_values, truncation

    def compute_plan(
        self,
        all_edges: Sequence[Edge],
        edge_weight: Union[torch.Tensor, List[float]],
    ) -> tuple[List[PersistenceInfo], GraphPlan]:
        """Compute graph persistence and return a reusable pairing plan.

        Parameters
        ----------
        all_edges : sequence of tuple of int
            Undirected edges in feature order.
        edge_weight : torch.Tensor or list of float
            Non-negative weight for each edge.

        Returns
        -------
        diagrams, plan : tuple
            Persistence information by dimension and the reusable
            :class:`GraphPlan`.
        """
        (
            normalized_edges,
            edge_values,
            vertex_values,
            edge_lookup,
            _,
            edges_array,
            num_nodes,
        ) = self._prepare_inputs_with_meta(all_edges=all_edges, edge_weight=edge_weight)
        st = self._build_simplex_tree(
            all_edges=normalized_edges,
            edge_values=edge_values,
            vertex_values=vertex_values,
            edges_array=edges_array,
        )
        dims = self._build_plans(st, edge_lookup, edge_values.device)
        plan = GraphPlan(reference=edge_values.detach().clone(), num_nodes=num_nodes, dims=dims)
        return self.evaluate_plan(edge_values, plan), plan

    def evaluate_plan(
        self,
        edge_weight: Union[torch.Tensor, List[float]],
        plan: GraphPlan,
    ) -> List[PersistenceInfo]:
        """Gather graph persistence diagrams from a cached :class:`GraphPlan`.

        Parameters
        ----------
        edge_weight : torch.Tensor or list of float
            Current non-negative edge weights.
        plan : GraphPlan
            Cached plan produced by :meth:`compute_plan`.

        Returns
        -------
        list of PersistenceInfo
            Persistence information by homology dimension.
        """
        if isinstance(edge_weight, torch.Tensor):
            edge_values = edge_weight.reshape(-1)
            if not edge_values.is_floating_point():
                edge_values = edge_values.to(dtype=torch.get_default_dtype())
        else:
            edge_values = torch.as_tensor(edge_weight, dtype=torch.get_default_dtype()).reshape(-1)
        vertex_values, truncation = self._values_and_truncation(edge_values, plan.num_nodes)
        results: List[PersistenceInfo] = []
        for dim_plan in plan.dims:
            n_pairs = dim_plan.creator_index.numel()
            if n_pairs == 0:
                results.append(
                    PersistenceInfo(
                        diagram=torch.zeros((0, 2), dtype=vertex_values.dtype, device=vertex_values.device),
                        pairing=dim_plan.pairing,
                        dimension=dim_plan.dimension,
                        essential=dim_plan.essential,
                    )
                )
                continue
            safe_idx = dim_plan.creator_index
            c_edge_idx = torch.where(dim_plan.creator_is_edge, safe_idx, torch.zeros_like(safe_idx))
            c_vert_idx = torch.where(dim_plan.creator_is_edge, torch.zeros_like(safe_idx), safe_idx)
            births = torch.where(
                dim_plan.creator_is_edge,
                edge_values[c_edge_idx],
                vertex_values[c_vert_idx],
            )
            d_kind = dim_plan.destroyer_kind
            d_idx = dim_plan.destroyer_index
            d_edge_idx = torch.where(d_kind == 0, d_idx, torch.zeros_like(d_idx))
            d_vert_idx = torch.where(d_kind == 1, d_idx, torch.zeros_like(d_idx))
            deaths = torch.where(
                d_kind == 2,
                truncation.expand(n_pairs),
                torch.where(d_kind == 1, vertex_values[d_vert_idx], edge_values[d_edge_idx]),
            )
            results.append(
                PersistenceInfo(
                    diagram=torch.stack((births, deaths), dim=1),
                    pairing=dim_plan.pairing,
                    dimension=dim_plan.dimension,
                    essential=dim_plan.essential,
                )
            )
        return results

    def forward(
        self,
        all_edges: Sequence[Tuple[int, int]],
        edge_weight: Union[torch.Tensor, List[float]],
    ) -> List[PersistenceInfo]:
        """Compute persistence of an edge-weight filtration.

        Parameters
        ----------
        all_edges : sequence of tuple of int
            Undirected edges in feature order.
        edge_weight : torch.Tensor or list of float
            Non-negative weight for each edge.

        Returns
        -------
        list of PersistenceInfo
            Persistence information by homology dimension, with birth and
            death coordinates on the original weight scale. Essential classes
            die at the truncation value and are marked in ``essential``.
        """
        return self.compute_plan(all_edges=all_edges, edge_weight=edge_weight)[0]
