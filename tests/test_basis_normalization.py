"""Tests for the maximum-normalisation constraint on the basis rows."""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest
import torch

from TopNMF.config import OptimizationConfig
from TopNMF.model import TopologicalNMF
from TopNMF.optim import project_rows_max_norm, scale_rows_max_norm
from TopNMF.optim import rescale_components_preserving_product


def _brute_force_projection(v: torch.Tensor) -> float:
    """Squared distance from *v* to S, by projecting onto every face of the cube."""
    best = float("inf")
    for k in range(v.numel()):
        x = v.clamp(min=0.0, max=1.0).clone()
        x[k] = 1.0
        best = min(best, float(torch.sum((x - v) ** 2)))
    return best


@pytest.mark.parametrize(
    "row",
    [
        [0.3, 0.5, 0.2],          # interior, max below one
        [0.3, 1.0, 0.7, 0.0],     # already in S
        [2.0, 5.0, 0.5],          # max above one
        [-1.0, -0.2, -3.0],       # entirely negative
        [0.0, 0.0, 0.0],          # zero row
        [0.4, 0.4, 0.4],          # tied maximum
    ],
)
def test_projection_attains_the_optimal_distance(row) -> None:
    v = torch.tensor(row, dtype=torch.double)
    projected = project_rows_max_norm(v.reshape(1, -1)).reshape(-1)
    achieved = float(torch.sum((projected - v) ** 2))
    assert achieved == pytest.approx(_brute_force_projection(v))


def test_projection_lands_in_S() -> None:
    generator = torch.Generator().manual_seed(0)
    V = (torch.rand((7, 32), generator=generator) - 0.3) * 4.0
    projected = project_rows_max_norm(V)
    assert float(projected.min()) >= 0.0
    assert torch.allclose(projected.max(dim=1).values, torch.ones(7))


def test_projection_is_idempotent_and_fixes_S() -> None:
    generator = torch.Generator().manual_seed(1)
    V = torch.rand((4, 16), generator=generator) * 3.0
    projected = project_rows_max_norm(V)
    assert torch.allclose(project_rows_max_norm(projected), projected)


def test_projection_differs_from_rescaling_above_one() -> None:
    """The two normalisations agree only up to the clipping of large entries."""
    V = torch.tensor([[0.5, 4.0, 2.0]])
    assert torch.allclose(project_rows_max_norm(V), torch.tensor([[0.5, 1.0, 1.0]]))
    assert torch.allclose(scale_rows_max_norm(V), torch.tensor([[0.125, 1.0, 0.5]]),
                          atol=1e-6)


def test_product_preserving_rescale_handles_zero_component() -> None:
    W = torch.tensor([[2.0, 3.0], [1.0, 4.0]]).numpy()
    H = torch.tensor([[0.0, 0.0], [2.0, 1.0]]).numpy()
    W_new, H_new = rescale_components_preserving_product(W, H)
    assert (H_new.max(axis=1) == 1.0).all()
    assert (W_new @ H_new == W @ H).all()


def test_product_preserving_rescale_keeps_small_nonzero_components() -> None:
    weights = np.array([[1e15], [2e15]])
    basis = np.array([[1e-15, 2e-15]])
    new_weights, new_basis = rescale_components_preserving_product(weights, basis)
    np.testing.assert_allclose(new_basis, [[0.5, 1.0]])
    np.testing.assert_allclose(new_weights @ new_basis, weights @ basis)


def test_scaling_tiny_and_zero_rows_is_feasible_and_backpropagates_finitely() -> None:
    rows = torch.tensor([[1e-15, 2e-15], [0, 0]], dtype=torch.float64, requires_grad=True)
    scaled = scale_rows_max_norm(rows)
    torch.testing.assert_close(scaled, rows.new_tensor([[0.5, 1.0], [1.0, 0.0]]))
    scaled.sum().backward()
    assert torch.isfinite(rows.grad).all()


def test_fit_maximum_normalises_the_basis_by_default(np) -> None:
    matrix = np.array(
        [
            [1.0, 0.8, 0.2, 0.1],
            [0.9, 0.7, 0.3, 0.2],
            [0.2, 0.1, 0.8, 1.0],
        ],
        dtype=float,
    )
    model = TopologicalNMF(
        n_components=2,
        random_state=0,
        optimization=OptimizationConfig(max_iter=20, init="random", patience=0),
    )
    model.fit(matrix)

    V = model.get_components()
    assert V.min() >= 0.0
    assert np.allclose(V.max(axis=1), 1.0)


def test_basis_normalization_none_leaves_row_scale_free(np) -> None:
    matrix = np.array([[1.0, 0.8, 0.2], [0.2, 0.1, 0.9]], dtype=float)
    model = TopologicalNMF(
        n_components=2,
        random_state=0,
        optimization=OptimizationConfig(
            max_iter=20, init="random", patience=0, basis_constraint="nonnegative"
        ),
    )
    model.fit(matrix)

    assert not np.allclose(model.get_components().max(axis=1), 1.0)


def test_unknown_basis_constraint_raises() -> None:
    with pytest.raises(ValueError, match="basis constraint"):
        OptimizationConfig(basis_constraint="maximum").validate()


def test_basis_constraints_reach_their_declared_feasible_sets(torch) -> None:
    """Each constraint keeps rows in the set its name promises."""
    rng = np.random.default_rng(0)
    matrix = np.abs(rng.normal(size=(8, 6)))
    settings = OptimizationConfig(max_iter=25, patience=0, init="nndsvdar")

    expectations = {
        "unit_max": lambda h: np.allclose(h.max(axis=1), 1.0),
        "scale": lambda h: np.allclose(h.max(axis=1), 1.0),
        "clip": lambda h: (h.max() <= 1.0 + 1e-6) and (h.min() >= 0.0),
        "nonnegative": lambda h: h.min() >= 0.0,
    }
    for constraint, holds in expectations.items():
        model = TopologicalNMF(
            3,
            optimization=replace(settings, basis_constraint=constraint),
            random_state=0,
        ).fit(matrix)
        assert holds(model.components_), constraint
        assert model.components_.min() >= 0.0


def test_clip_constraint_is_rejected_for_scale_dependent_scores(torch) -> None:
    """A score that shrinking could drive to zero must keep max(v) = 1."""
    from TopNMF import CliqueRegularizer

    edges = [(0, 1), (0, 2), (1, 2)]
    settings = OptimizationConfig(max_iter=5)
    for constraint in ("clip", "nonnegative"):
        with pytest.raises(ValueError, match="scale-dependent"):
            TopologicalNMF(
                2,
                regularizers=[CliqueRegularizer(edges, weight=1.0)],
                optimization=replace(settings, basis_constraint=constraint),
            )
    for constraint in ("unit_max", "scale"):
        TopologicalNMF(
            2,
            regularizers=[CliqueRegularizer(edges, weight=1.0)],
            optimization=replace(settings, basis_constraint=constraint),
        )
