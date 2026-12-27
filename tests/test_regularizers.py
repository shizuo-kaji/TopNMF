"""Tests for independent objective terms."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from TopNMF.losses import total_squared_persistence
from TopNMF.persistence import PersistenceInfo
from TopNMF.regularizers import (
    CliqueRegularizer,
    GraphLaplacianRegularizer,
    HoyerRegularizer,
    PeriodicityRegularizer,
    PersistenceRegularizer,
    TotalVariationRegularizer,
)
from TopNMF.utils import center_point_cloud, center_point_cloud_torch, sparsity_score


@pytest.mark.parametrize("weight_scale", [1e-20, 1.0, 1e200])
def test_graph_laplacian_regularizer_feature_energy(weight_scale: float) -> None:
    adjacency = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 2.0],
            [0.0, 2.0, 0.0],
        ]
    )
    regularizer = GraphLaplacianRegularizer(adjacency * weight_scale, weight=1.0)
    coefficients = torch.ones((2, 1))
    components = torch.tensor([[0.0, 1.0, 3.0]])

    value = regularizer.penalty(coefficients, components)

    assert value.item() == pytest.approx((1.0 * 1.0 + 2.0 * 4.0) / 3.0)


def test_graph_laplacian_regularizer_rejects_asymmetric_graph() -> None:
    with pytest.raises(ValueError, match="symmetric"):
        GraphLaplacianRegularizer(np.array([[0.0, 1.0], [0.0, 0.0]]), weight=1.0)


def _info(diagram: torch.Tensor, dimension: int, essential: torch.Tensor | None = None) -> PersistenceInfo:
    return PersistenceInfo(
        diagram=diagram,
        pairing=torch.empty((diagram.shape[0], 2), dtype=torch.long),
        dimension=dimension,
        essential=essential,
    )


def test_persistence_regularizer_excludes_essential_pairs() -> None:
    class Filtration:
        def __call__(self, component: torch.Tensor) -> list[PersistenceInfo]:
            diagram = torch.stack(
                [
                    torch.stack((component[0], component[1])),
                    torch.stack((component[0], component[2])),
                ]
            )
            return [_info(diagram, 0, torch.tensor([False, True]))]

    components = torch.tensor([[0.0, 0.5, 1.0]], requires_grad=True)
    coefficients = torch.ones((2, 1), requires_grad=True)
    regularizer = PersistenceRegularizer(
        Filtration(),
        lambda diagrams: total_squared_persistence(diagrams, (0,)),
        weight=1.0,
    )
    value = regularizer.penalty(coefficients, components)
    value.backward()

    assert float(value.detach()) == pytest.approx(0.25)
    torch.testing.assert_close(components.grad, torch.tensor([[-1.0, 1.0, 0.0]]))


def test_periodicity_assignment_is_permutation_invariant() -> None:
    class FakeSlidingWindow:
        embedding_dimension = 2
        delay = 1

        def __call__(self, component: torch.Tensor) -> list[PersistenceInfo]:
            persistence = component[0] * np.sqrt(3.0)
            diagram = torch.stack((torch.zeros_like(persistence), persistence)).reshape(1, 2)
            return [_info(torch.empty((0, 2)), 0), _info(diagram, 1)]

    penalty = PeriodicityRegularizer(
        [1.0, 0.0],
        FakeSlidingWindow(),
        method="persistence",
        weight=2.0,
        reduction="sum",
    )
    components = torch.tensor([[0.8, 0.0], [0.2, 0.0]], requires_grad=True)
    value = penalty.penalty(torch.ones((1, 2)), components)

    assert float(value.detach()) == pytest.approx(0.08)


def test_clique_regularizer_matches_kruskal_formula_and_has_gradient() -> None:
    edges = [(0, 1), (1, 2), (0, 2)]
    regularizer = CliqueRegularizer(edges, weight=1.0, alpha=2.0)
    components = torch.tensor([[1.0, 0.5, 0.2]], requires_grad=True)
    value = regularizer.penalty(torch.ones((1, 1)), components)
    value.backward()

    assert float(value.detach()) == pytest.approx(-(0.5**2 + 2.0 * 0.2**2))
    torch.testing.assert_close(components.grad, torch.tensor([[0.0, 1.0, -0.8]]))


def test_total_variation_shape_avoids_flattened_boundaries() -> None:
    regularizer = TotalVariationRegularizer(weight=1.0, shape=(2, 2))
    components = torch.tensor([[1.0, 1.0, 5.0, 5.0]])
    value = regularizer.penalty(torch.ones((1, 1)), components)
    assert float(value) == pytest.approx(32.0)


def test_hoyer_regularizer_has_zero_penalty_at_sparse_target() -> None:
    regularizer = HoyerRegularizer(1.0, weight=1.0)
    components = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    value = regularizer.penalty(torch.ones((1, 1)), components)
    assert float(value) == pytest.approx(0.0, abs=1e-7)


def test_hoyer_regularizer_treats_dead_component_as_not_sparse() -> None:
    regularizer = HoyerRegularizer(0.5, weight=1.0)
    rows = torch.tensor([[0.0, 0.0, 0.0], [0.25, 0.5, 0.75]], requires_grad=True)
    value = regularizer.penalty(torch.ones((1, 2)), rows)
    score = sparsity_score(rows[0])
    assert float(score.detach()) == 0.0
    expected = (0.25 + (sparsity_score(rows[1]) - 0.5).square()) / 2
    torch.testing.assert_close(value, expected)
    (value + score).backward()
    torch.testing.assert_close(rows.grad[0], torch.zeros(3))
    assert torch.isfinite(rows.grad[1]).all()
    assert rows.grad[1].abs().sum() > 0


def test_constant_and_subthreshold_delay_windows_have_zero_value_and_gradient() -> None:
    windows = torch.full((3, 30), 0.1, dtype=torch.float32)
    windows[1, 0] += 1e-6
    windows[2, 0] = 0.9
    windows.requires_grad_()
    normalized = center_point_cloud_torch(windows, eps=1e-5)
    reference = center_point_cloud(windows.detach().numpy(), eps=1e-5)
    np.testing.assert_allclose(normalized.detach().numpy(), reference, atol=1e-6)
    torch.testing.assert_close(normalized[:2], torch.zeros_like(normalized[:2]))
    torch.testing.assert_close(normalized[2].norm(), torch.tensor(1.0))
    normalized[:, 1].sum().backward()
    torch.testing.assert_close(windows.grad[:2], torch.zeros_like(windows[:2]))
    assert torch.isfinite(windows.grad).all()
