"""Persistent homology of edge-weighted graph filtrations."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import gudhi
import torch
from torch import nn

from . import PersistenceInfo

Edge = Tuple[int, int]
Simplex = Tuple[int, ...]

__all__ = ["GraphFiltrationPH"]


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
        self.max_dim = max_dim
        self.superlevel = superlevel
        self.truncation = None if truncation is None else float(truncation)
        self.num_nodes = None if num_nodes is None else int(num_nodes)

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
        if not all_edges:
            raise ValueError("all_edges must contain at least one edge.")

        normalized_edges = [(int(u), int(v)) for u, v in all_edges]
        canonical = [self._canonical_edge(edge) for edge in normalized_edges]
        if any(left == right for left, right in canonical):
            raise ValueError("self-loops are not valid graph-filtration features")
        if len(canonical) != len(set(canonical)):
            raise ValueError("all_edges must not contain duplicate undirected edges")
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

        max_endpoint = max(max(edge) for edge in normalized_edges)
        num_nodes = self.num_nodes if self.num_nodes is not None else max_endpoint + 1
        if num_nodes <= max_endpoint:
            raise ValueError(
                f"num_nodes={num_nodes} does not cover endpoint index {max_endpoint}"
            )

        # Vertices open a superlevel filtration and close a sublevel one.
        vertex_fill = 1.0 if self.superlevel else 0.0
        if self.superlevel:
            vertex_fill = float(torch.clamp_min(edge_weight_t.detach().max(), 1.0))
        vertex_values = torch.full(
            (num_nodes,), vertex_fill,
            dtype=edge_weight_t.dtype, device=edge_weight_t.device,
        )
        if self.truncation is not None:
            truncation = torch.as_tensor(
                self.truncation, dtype=edge_weight_t.dtype, device=edge_weight_t.device
            )
        elif self.superlevel:
            truncation = torch.zeros((), dtype=edge_weight_t.dtype, device=edge_weight_t.device)
        else:
            truncation = edge_weight_t.detach().max()
        edge_lookup = self._build_edge_lookup(normalized_edges)
        return normalized_edges, edge_weight_t, vertex_values, edge_lookup, truncation

    def _build_simplex_tree(
        self,
        all_edges: Sequence[Edge],
        edge_values: torch.Tensor,
        vertex_values: torch.Tensor,
    ) -> gudhi.SimplexTree:
        """Insert the graph into a simplex tree in filtration order.

        GUDHI filters by increasing value, so a superlevel filtration is
        represented by negated values. Diagram coordinates are read back from
        the original tensors, so the sign convention stays internal.
        """
        sign = -1.0 if self.superlevel else 1.0
        st = gudhi.SimplexTree()
        for node_idx, node_value in enumerate(vertex_values):
            st.insert([node_idx], filtration=sign * float(node_value.detach().cpu().item()))
        for edge_idx, (u, v) in enumerate(all_edges):
            st.insert([u, v], filtration=sign * float(edge_values[edge_idx].detach().cpu().item()))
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

    def _build_persistence_info_for_dim(
        self,
        dim: int,
        st: gudhi.SimplexTree,
        edge_lookup: Dict[Edge, int],
        edge_values: torch.Tensor,
        vertex_values: torch.Tensor,
        truncation: torch.Tensor,
    ) -> PersistenceInfo:
        diagram_entries: List[torch.Tensor] = []
        pairing_entries: List[List[Optional[Simplex]]] = []

        for creator_raw, destroyer_raw in st.persistence_pairs():
            creator: Simplex = tuple(creator_raw)
            if len(creator) - 1 != dim:
                continue
            destroyer: Optional[Simplex] = tuple(destroyer_raw) or None

            birth = self._simplex_value(creator, edge_lookup, edge_values, vertex_values)
            if destroyer is None:
                death = truncation
            else:
                death = self._simplex_value(
                    destroyer, edge_lookup, edge_values, vertex_values
                )

            diagram_entries.append(torch.stack([birth, death]))
            pairing_entries.append([creator, destroyer])

        if diagram_entries:
            diagram = torch.stack(diagram_entries, dim=0)
        else:
            diagram = torch.zeros((0, 2), dtype=vertex_values.dtype,
                                  device=vertex_values.device)

        return PersistenceInfo(
            diagram=diagram,
            pairing=pairing_entries,
            dimension=dim,
            essential=torch.tensor(
                [pair[1] is None for pair in pairing_entries],
                dtype=torch.bool,
                device=vertex_values.device,
            ),
        )

    def forward(
        self,
        all_edges: List[Tuple[int, int]],
        edge_weight: Union[torch.Tensor, List[float]],
    ) -> List[PersistenceInfo]:
        """Compute persistence of an edge-weight filtration.

        Parameters
        ----------
        all_edges : list of tuple of int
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
        normalized_edges, edge_values, vertex_values, edge_lookup, truncation = (
            self._prepare_inputs(all_edges=all_edges, edge_weight=edge_weight))

        st = self._build_simplex_tree(
            all_edges=normalized_edges, edge_values=edge_values,
            vertex_values=vertex_values)

        return [
            self._build_persistence_info_for_dim(
                dim=dim, st=st, edge_lookup=edge_lookup,
                edge_values=edge_values, vertex_values=vertex_values,
                truncation=truncation)
            for dim in range(self.max_dim + 1)
        ]
