"""Regression tests for fixed-basis inference and its evaluation path."""

import numpy as np
import pytest
import torch

from TopNMF import OptimizationConfig, TopologicalNMF
from TopNMF.evaluation import evaluate_basis, solve_coefficients_nnls
from TopNMF.optim import solve_coefficients_mu


def test_transform_finds_sparse_optimum_for_overlapping_atoms() -> None:
    basis = np.array([[1.0, 0.0], [1.0, 1.0]])
    model = TopologicalNMF(
        2, optimization=OptimizationConfig(max_iter=1, dtype=torch.float64)
    ).fit(basis, initial_factors=(np.eye(2), basis))
    weights = model.transform(basis)

    np.testing.assert_allclose(weights, np.eye(2), atol=1e-14)
    np.testing.assert_allclose(weights @ model.components_, basis, atol=1e-14)


def test_fixed_basis_solvers_handle_scaled_and_zero_rows() -> None:
    basis = np.array([[1e-80, 0.0], [0.0, 1e40], [0.0, 0.0]])
    samples = np.array([[0.5e-100, 1e-100], [1e100, 0.25e100], [0.0, 0.0]])
    expected = np.zeros((3, 3))
    expected[:, :2] = samples / [1e-80, 1e40]
    nnls_weights = solve_coefficients_nnls(samples, basis)
    mu_weights = solve_coefficients_mu(
        torch.from_numpy(samples), torch.from_numpy(basis), n_iterations=1
    ).numpy()

    np.testing.assert_allclose(nnls_weights, expected, atol=0.0, rtol=1e-14)
    np.testing.assert_allclose(mu_weights, expected, atol=0.0, rtol=1e-14)


def test_evaluation_retains_a_small_nonzero_basis_row() -> None:
    basis = np.diag([1e-30, 1.0])
    metrics = evaluate_basis(np.eye(2), basis)
    assert metrics["rmse"] < 1e-14


@pytest.mark.parametrize(
    ("sample", "atom", "expected"),
    [
        ([1.7e308, 1.7e308], [2.0, 0.8], (1.7e308 / 2.0) * (1.4 / 1.16)),
        ([np.nextafter(0.0, 1.0), 0.0], [1e-320, 1e-320], (np.nextafter(0.0, 1.0) / 1e-320) / 2.0),
    ],
)
def test_restoring_coefficient_units_preserves_representable_results(
    sample: list[float], atom: list[float], expected: float
) -> None:
    data, basis = np.array([sample]), np.array([atom])
    actual = solve_coefficients_nnls(data, basis)
    mu = solve_coefficients_mu(torch.from_numpy(data), torch.from_numpy(basis), n_iterations=1)
    np.testing.assert_allclose(actual, [[expected]], rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(mu.numpy(), [[expected]], rtol=1e-14, atol=0.0)
