"""Tests for graph-based persistent homology."""

from __future__ import annotations

import itertools
import os

import pytest

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

from TopNMF.losses import total_squared_persistence
from TopNMF.persistence.graph import GraphFiltrationPH
from TopNMF.regularizers import CliqueRegularizer, GraphFiltration, PersistenceRegularizer


def _complete_graph_edges(n_vertices: int) -> list[tuple[int, int]]:
    return list(itertools.combinations(range(n_vertices), 2))


def _mwst_reference(edges, weights, alpha: float) -> tuple[float, float]:
    """Return the manuscript's two sums from the maximum-spanning-tree formula."""
    tree = CliqueRegularizer(edges, weight=1.0, alpha=alpha)._maximum_spanning_tree_mask(weights)
    return (
        float((1.0 - weights[tree]).square().sum()),
        float(weights[~tree].square().sum()),
    )


def _filtration_sums(edges, weights) -> tuple[float, float]:
    """Return the same two sums read off the persistence diagrams."""
    diagrams = GraphFiltrationPH(max_dim=1, superlevel=True)(edges, weights)
    return (
        float(total_squared_persistence(diagrams, (0,))),
        float(total_squared_persistence(diagrams, (1,), include_essential=True)),
    )


def test_graph_filtration_rejects_negative_max_dim():
    with pytest.raises(ValueError, match="max_dim must be non-negative"):
        GraphFiltrationPH(max_dim=-1)


def test_canonical_edge_and_lookup_treat_graph_as_undirected():
    assert GraphFiltrationPH._canonical_edge((5, 2)) == (2, 5)

    edge_lookup = GraphFiltrationPH._build_edge_lookup([(2, 0), (0, 2), (1, 3)])
    assert edge_lookup[(0, 2)] == 0
    assert edge_lookup[(1, 3)] == 2


def test_prepare_inputs_rejects_malformed_edges_and_weights(torch):
    model = GraphFiltrationPH()

    with pytest.raises(ValueError, match="at least one edge"):
        model._prepare_inputs(all_edges=[], edge_weight=torch.tensor([], dtype=torch.float32))

    with pytest.raises(ValueError, match="length must match all_edges"):
        model._prepare_inputs(
            all_edges=[(0, 1), (1, 2)],
            edge_weight=torch.tensor([0.3], dtype=torch.float32),
        )

    with pytest.raises(ValueError, match="duplicate"):
        model._prepare_inputs(
            all_edges=[(0, 1), (1, 0)],
            edge_weight=torch.tensor([0.3, 0.4]),
        )

    with pytest.raises(ValueError, match="self-loops"):
        model._prepare_inputs(all_edges=[(0, 0)], edge_weight=torch.tensor([0.3]))

    with pytest.raises(ValueError, match="vertex indices"):
        model._prepare_inputs(all_edges=[(-1, 0)], edge_weight=torch.tensor([0.3]))

    with pytest.raises(ValueError, match="non-negative"):
        model._prepare_inputs(
            all_edges=[(0, 1)],
            edge_weight=torch.tensor([-0.3]),
        )


def test_prepare_inputs_keeps_the_original_weight_scale(torch):
    all_edges = [(0, 1), (2, 1)]
    weights = torch.tensor([0.2, 0.5], dtype=torch.float32)

    for superlevel in (False, True):
        model = GraphFiltrationPH(superlevel=superlevel)
        edges, edge_values, vertex_values, lookup, truncation = model._prepare_inputs(
            all_edges=all_edges,
            edge_weight=weights,
        )
        assert edges == all_edges
        assert lookup[(1, 2)] == 1
        assert vertex_values.shape == (3,)
        torch.testing.assert_close(edge_values, weights)

    # Superlevel: vertices open the filtration and essential classes are cut at
    # zero; sublevel: vertices open it at zero and the cut is the last weight.
    _, _, vertex_values, _, truncation = GraphFiltrationPH(superlevel=True)._prepare_inputs(
        all_edges=all_edges, edge_weight=weights
    )
    assert float(vertex_values[0]) == pytest.approx(1.0)
    assert float(truncation) == pytest.approx(0.0)

    _, _, vertex_values, _, truncation = GraphFiltrationPH(superlevel=False)._prepare_inputs(
        all_edges=all_edges, edge_weight=weights
    )
    assert float(vertex_values[0]) == pytest.approx(0.0)
    assert float(truncation) == pytest.approx(0.5)


def test_num_nodes_covers_isolated_vertices(torch):
    edges = [(0, 1)]
    weights = torch.tensor([0.5])
    diagrams = GraphFiltrationPH(max_dim=0, superlevel=True, num_nodes=4)(edges, weights)
    # Four vertices born at one; three die, one is essential.
    assert diagrams[0].diagram.shape == (4, 2)
    assert int(diagrams[0].essential.sum()) == 3

    with pytest.raises(ValueError, match="does not cover endpoint"):
        GraphFiltrationPH(num_nodes=1)(edges, weights)


@pytest.mark.parametrize("superlevel", [False, True])
def test_data_dependent_endpoints_match_finite_difference_gradients(superlevel: bool) -> None:
    weights = torch.tensor([1.5, 2.0], dtype=torch.float64, requires_grad=True)
    graph = GraphFiltrationPH(max_dim=0, superlevel=superlevel)

    def score(values: torch.Tensor) -> torch.Tensor:
        diagrams = graph([(0, 1), (1, 2)], values)
        return total_squared_persistence(diagrams, include_essential=True)

    assert torch.autograd.gradcheck(score, (weights,))


@pytest.mark.parametrize("superlevel", [False, True])
def test_truncation_must_cover_the_edge_filtration(superlevel: bool) -> None:
    with pytest.raises(ValueError, match="finite"):
        GraphFiltrationPH(truncation=float("inf"))
    graph = GraphFiltrationPH(superlevel=superlevel, truncation=0.5)
    with pytest.raises(ValueError, match="last edge weight"):
        graph([(0, 1), (1, 2)], torch.tensor([0.25, 0.75]))


def test_superlevel_diagram_matches_the_manuscript_convention(torch):
    """PH0 pairs are ``(1, w(e))`` on the tree; PH1 pairs are ``(w(e), 0)`` off it."""
    edges = _complete_graph_edges(4)
    # Unit triangle on {0, 1, 2}; vertex 3 attached only by zero-weight edges.
    weights = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    h0, h1 = GraphFiltrationPH(max_dim=1, superlevel=True)(edges, weights)

    finite_h0 = h0.diagram[~h0.essential]
    torch.testing.assert_close(finite_h0[:, 0], torch.ones(finite_h0.shape[0]))
    assert float((1.0 - finite_h0[:, 1]).square().sum()) == pytest.approx(1.0)

    assert bool(h1.essential.all()), "a graph carries no two-cells, so H1 never dies"
    torch.testing.assert_close(h1.diagram[:, 1], torch.zeros(h1.diagram.shape[0]))


def test_clique_score_from_filtration_matches_the_spanning_tree_formula(torch):
    """Proposition 5.2 of the manuscript, checked numerically."""
    torch.manual_seed(0)
    cases = [
        (4, torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0])),  # unit triangle in K4
        (4, torch.ones(6)),  # unit K4
        (4, torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])),  # a single unit edge
    ]
    for n_vertices in (5, 6, 7):
        for _ in range(3):
            random_weights = torch.rand(len(_complete_graph_edges(n_vertices)))
            cases.append((n_vertices, random_weights / random_weights.max()))

    for n_vertices, weights in cases:
        edges = _complete_graph_edges(n_vertices)
        expected = _mwst_reference(edges, weights, alpha=1.0)
        observed = _filtration_sums(edges, weights)
        assert observed[0] == pytest.approx(expected[0], abs=1e-5)
        assert observed[1] == pytest.approx(expected[1], abs=1e-5)


def test_k4_example_from_the_manuscript(torch):
    """The unit triangle scores ``-1 - alpha`` and the unit K4 scores ``-3 alpha``."""
    edges = _complete_graph_edges(4)
    triangle = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    complete = torch.ones(6)
    for alpha in (0.25, 1.0, 3.0):
        h0, h1 = _filtration_sums(edges, triangle)
        assert -(h0 + alpha * h1) == pytest.approx(-1.0 - alpha, abs=1e-5)
        h0, h1 = _filtration_sums(edges, complete)
        assert -(h0 + alpha * h1) == pytest.approx(-3.0 * alpha, abs=1e-5)


def test_diagram_values_carry_gradients_to_the_edge_weights(torch):
    edges = _complete_graph_edges(4)
    weights = torch.rand(6, requires_grad=True)
    diagrams = GraphFiltrationPH(max_dim=1, superlevel=True)(edges, weights)
    score = total_squared_persistence(diagrams, (0,)) + total_squared_persistence(
        diagrams, (1,), include_essential=True
    )
    score.backward()
    assert weights.grad is not None
    assert torch.isfinite(weights.grad).all()
    assert float(weights.grad.abs().sum()) > 0.0


def test_sublevel_path_graph_returns_expected_h0_and_empty_h1(torch):
    model = GraphFiltrationPH(max_dim=1, superlevel=False)
    h0, h1 = model(
        all_edges=[(0, 1), (1, 2)],
        edge_weight=torch.tensor([0.2, 0.8], dtype=torch.float32),
    )

    assert [h0.dimension, h1.dimension] == [0, 1]
    assert h0.diagram.shape == (3, 2)
    assert h1.diagram.shape == (0, 2)
    assert int(h0.essential.sum()) == 1
    torch.testing.assert_close(h0.diagram[:, 0], torch.zeros(3))
    torch.testing.assert_close(
        torch.sort(h0.diagram[:, 1]).values,
        torch.tensor([0.2, 0.8, 0.8], dtype=torch.float32),
        atol=1e-6,
        rtol=0.0,
    )


def test_filtration_and_spanning_tree_regularizers_agree_on_value_and_gradient(torch):
    """The two routes to CP_alpha must be interchangeable inside a fit."""
    edges = _complete_graph_edges(6)
    alpha = 1.0

    def clique_score(diagrams):
        return -(
            total_squared_persistence(diagrams, (0,))
            + alpha * total_squared_persistence(diagrams, (1,), include_essential=True)
        )

    from_filtration = PersistenceRegularizer(
        GraphFiltration(GraphFiltrationPH(max_dim=1, superlevel=True), edges),
        clique_score,
        weight=1.0,
        reduction="mean",
        name="clique_from_filtration",
    )
    from_tree = CliqueRegularizer(edges, weight=1.0, alpha=alpha, reduction="mean")

    torch.manual_seed(3)
    coefficients = torch.zeros(1, 3)
    for _ in range(5):
        components = torch.rand(3, len(edges))
        components = components / components.max(dim=1, keepdim=True).values
        left = components.clone().requires_grad_(True)
        right = components.clone().requires_grad_(True)

        left_value = from_filtration.penalty(coefficients, left)
        right_value = from_tree.penalty(coefficients, right)
        left_value.backward()
        right_value.backward()

        assert left_value.item() == pytest.approx(right_value.item(), abs=1e-5)
        torch.testing.assert_close(left.grad, right.grad, atol=1e-5, rtol=0.0)
