"""Tests for optim, utils, and losses modules (previously nmf_utils)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from TopNMF.optim import initialize_nmf, solve_coefficients_mu
from TopNMF.utils import (
    center_point_cloud,
    center_point_cloud_torch,
    sparsity_score,
    periodicity_from_diagram,
    SQRT3,
)
from TopNMF.losses import persistence_sparsity, total_variation, weighted_total_squared_persistence
from TopNMF.persistence import PersistenceInfo


def test_sparsity_score_orders_dense_and_sparse_vectors(torch):
    dense = torch.ones(4, dtype=torch.float64)
    sparse_vec = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)

    assert sparsity_score(dense) == pytest.approx(0.0, abs=1e-7)
    assert sparsity_score(sparse_vec) == pytest.approx(1.0, abs=1e-7)


def test_sparsity_score_zero_vector_is_finite(torch):
    zero = torch.zeros(4, dtype=torch.float64)
    score = sparsity_score(zero)
    assert math.isfinite(score)


def test_periodicity_from_diagram_matches_sqrt3_normalisation(torch):
    diagram = torch.tensor([[0.0, SQRT3], [0.1, 0.2]], dtype=torch.float64)
    assert float(periodicity_from_diagram(diagram)) == pytest.approx(1.0, abs=1e-6)
    assert float(periodicity_from_diagram(diagram.flip(1))) == pytest.approx(1.0, abs=1e-6)
    empty = torch.empty((0, 2), dtype=torch.float64)
    assert float(periodicity_from_diagram(empty)) == pytest.approx(0.0)


@pytest.mark.parametrize("scale", [0.0, 1e-180, 1.0, 1e180])
def test_persistence_sparsity_is_independent_of_filtration_units(scale: float) -> None:
    import torch

    diagram = torch.tensor([[0, scale], [0, 2 * scale]], dtype=torch.double, requires_grad=True)
    info = PersistenceInfo(diagram=diagram, pairing=torch.empty((2, 2), dtype=torch.long), dimension=0)
    score = persistence_sparsity([info])
    assert score.item() == pytest.approx(0.0 if scale == 0 else 9 / 5)
    score.backward()
    assert torch.isfinite(diagram.grad).all()


def test_center_point_cloud_handles_constant_rows(np) -> None:
    point_cloud = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, 2.0, 3.0],
        ],
        dtype=float,
    )

    centered = center_point_cloud(point_cloud)

    assert np.isfinite(centered).all()
    np.testing.assert_allclose(centered[0], np.zeros(3))


def test_center_point_cloud_torch_handles_constant_rows(torch) -> None:
    point_cloud = torch.tensor(
        [
            [1.0, 1.0, 1.0],
            [1.0, 2.0, 3.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    centered = center_point_cloud_torch(point_cloud)
    loss = centered.pow(2).sum()
    loss.backward()

    assert torch.isfinite(centered).all()
    assert torch.isfinite(point_cloud.grad).all()
    torch.testing.assert_close(centered[0], torch.zeros(3, dtype=torch.float64))


def test_total_variation_matches_manual_computation(torch):
    values = torch.tensor([1.0, 4.0, 2.0], dtype=torch.float64)
    total_var = total_variation(values)
    assert float(total_var) == pytest.approx(13.0)


def test_total_variation_2d_matches_manual_computation(torch):
    values = torch.tensor(
        [
            [1.0, 2.0, 4.0],
            [0.0, 3.0, 5.0],
        ],
        dtype=torch.float64,
    )
    total_var = total_variation(values)
    # Squared differences over both axes: 3 + 18.
    expected = 21.0
    assert float(total_var) == pytest.approx(expected, rel=1e-6)


def test_weighted_total_squared_persistence_loss_matches_formula(torch):
    diagram = torch.tensor(
        [
            [0.2, 0.5],
            [0.1, 0.9],
        ],
        dtype=torch.float64,
    )

    persistence = PersistenceInfo(
        diagram=diagram,
        pairing=torch.empty((2, 2), dtype=torch.long),
        dimension=0,
    )
    loss = weighted_total_squared_persistence(
        [persistence],
        dimensions=[0],
        power=2.0,
    )

    expected = (1.0 - 0.5) ** 2 * (0.5 - 0.2) ** 2
    expected += (1.0 - 0.9) ** 2 * (0.9 - 0.1) ** 2
    assert float(loss) == pytest.approx(expected)


def test_weighted_total_squared_persistence_loss_ignores_infinite_pairs(torch):
    diagram = torch.tensor(
        [
            [0.2, 0.5],
            [0.0, float("inf")],
        ],
        dtype=torch.float64,
    )
    persistence = PersistenceInfo(
        diagram=diagram,
        pairing=torch.empty((2, 2), dtype=torch.long),
        dimension=0,
    )

    loss = weighted_total_squared_persistence(
        [persistence],
        dimensions=[0],
        power=2.0,
    )

    expected = (1.0 - 0.5) ** 2 * (0.5 - 0.2) ** 2
    assert float(loss) == pytest.approx(expected)


def test_solve_coefficients_mu_returns_finite_nonnegative_tensor(torch):
    torch.manual_seed(0)
    x_matrix = torch.rand(6, 5, dtype=torch.float64)
    v_matrix = torch.rand(3, 5, dtype=torch.float64)
    updated = solve_coefficients_mu(
        x_matrix,
        v_matrix,
        n_iterations=20,
    )
    assert updated.shape == (6, 3)
    assert torch.isfinite(updated).all()
    assert float(updated.min()) >= -1e-8


@pytest.mark.parametrize("method", ["nndsvd", "nndsvda", "nndsvdar", "random"])
def test_initialize_nmf_shapes_and_nonnegativity(np, method):
    matrix = np.array([[1.0, 2.0, 0.5], [0.2, 0.4, 1.0], [1.1, 0.3, 0.2]])
    coefficients, components = initialize_nmf(
        matrix,
        2,
        method=method,
        random_state=0,
    )
    assert coefficients.shape == (3, 2)
    assert components.shape == (2, 3)
    assert np.all(coefficients >= 0)
    assert np.all(components >= 0)


@pytest.mark.parametrize("method", ["nndsvd", "nndsvda", "nndsvdar"])
def test_rank_deficient_initialization_uses_positive_residual(method: str) -> None:
    # A rank-three matrix whose support pattern requires four nonnegative atoms.
    data = np.array([
        [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1],
    ]) * np.array([0.8, 0.95, 1.05, 1.2])
    weights, basis = initialize_nmf(data, 4, method=method, random_state=0)
    residual = data - weights[:, :3] @ basis[:3]
    assert np.linalg.norm(data - weights @ basis) < np.linalg.norm(residual)
    # Conditional on the added direction, each coefficient solves scalar NNLS.
    expected = np.maximum(residual @ basis[3], 0) / (basis[3] @ basis[3])
    np.testing.assert_allclose(weights[:, 3], expected)


@pytest.mark.parametrize("scale", [1e-30, 1.0, 1e30])
def test_exact_rank_one_initialization_has_no_null_space_artifacts(scale: float) -> None:
    data = scale * np.outer([1.0, 2.0, 3.0], [3.0, 1.0, 4.0])
    weights, basis = initialize_nmf(data, 3)
    np.testing.assert_allclose(weights @ basis, data, atol=0)
    assert np.all(weights[:, 1:] == 0)
    assert np.all(basis[1:] == 0)


@pytest.mark.parametrize("method", ["nndsvd", "nndsvda", "nndsvdar", "random"])
def test_initialization_scales_both_factors_with_the_data_units(method: str) -> None:
    for data in (
        np.array([[1, 0, 0], [0, 0.5, 0.2], [0, 0.1, 0.3]]),
        np.array([[0.1, 0.8, 0.9], [0.4, 1.7, 0.2], [1.3, 0.2, 1.1]]),
    ):
        weights, basis = initialize_nmf(data, 2, method=method, random_state=1)
        for scale in (1e-305, 1e12, 1e308):
            new_weights, new_basis = initialize_nmf(
                data * scale, 2, method=method, random_state=1
            )
            np.testing.assert_allclose(new_weights / np.sqrt(scale), weights, atol=1e-14)
            np.testing.assert_allclose(new_basis / np.sqrt(scale), basis, atol=1e-14)
