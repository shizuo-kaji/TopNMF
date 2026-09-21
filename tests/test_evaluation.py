"""Tests for common notebook and benchmark metrics."""

from __future__ import annotations

import numpy as np
import pytest

from TopNMF.evaluation import (
    atom_recovery_score,
    basis_stability_score,
    clique_quality_score,
    component_within_label_mass,
    evaluate_basis,
    normalize_rows,
    periodicity_gap,
    periodicity_target_loss,
    per_sample_relative_reconstruction_error,
    positive_entry_rmse,
    reconstruction_rmse,
    sampled_average_precision,
    solve_coefficients_nnls,
)


def test_normalize_rows_keeps_zero_rows_finite() -> None:
    values = np.array([[0.0, 0.0], [1.0, 2.0]])
    normalized = normalize_rows(values)
    np.testing.assert_allclose(normalized, [[0.0, 0.0], [0.5, 1.0]])


def test_nnls_and_rmse_recover_exact_factorization() -> None:
    components = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]])
    expected = np.array([[1.0, 2.0], [0.3, 0.1]])
    matrix = expected @ components
    coefficients = solve_coefficients_nnls(matrix, components)

    np.testing.assert_allclose(coefficients, expected, atol=1e-10)
    assert reconstruction_rmse(matrix, coefficients, components) == pytest.approx(0.0, abs=1e-10)


def test_atom_recovery_uses_optimal_assignment() -> None:
    reference = np.eye(3)
    estimated = reference[[2, 0, 1]] * np.array([[3.0], [2.0], [4.0]])
    assert atom_recovery_score(estimated, reference) == pytest.approx(1.0)


def test_evaluate_basis_refits_coefficients_after_normalization() -> None:
    components = np.array([[2.0, 0.0], [0.0, 4.0]])
    matrix = np.array([[1.0, 2.0], [3.0, 1.0]])
    metrics = evaluate_basis(matrix, components)
    assert metrics["rmse"] == pytest.approx(0.0, abs=1e-10)
    assert metrics["relative_error"] == pytest.approx(0.0, abs=1e-10)


def test_periodicity_summary_uses_sorted_groups() -> None:
    scores = np.array([0.8, 0.1, 0.9, 0.2])
    assert periodicity_gap(scores, 2) == pytest.approx(0.7)
    assert periodicity_target_loss(scores, 2) == pytest.approx(0.025)


def test_sparse_matrix_metrics_use_positive_and_fixed_negative_entries() -> None:
    matrix = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    components = np.eye(3)
    coefficients = matrix.copy()

    assert positive_entry_rmse(matrix, coefficients, components) == 0.0
    assert sampled_average_precision(
        matrix,
        coefficients,
        components,
        negative_ratio=1,
        random_state=7,
    ) == 1.0
    np.testing.assert_allclose(
        per_sample_relative_reconstruction_error(matrix, coefficients, components),
        0.0,
    )


def test_basis_stability_matches_permuted_scaled_components() -> None:
    reference = np.eye(3)
    permuted = reference[[2, 0, 1]] * np.array([[2.0], [3.0], [4.0]])
    assert basis_stability_score(np.stack((reference, permuted))) == pytest.approx(1.0)


def test_component_within_label_mass_excludes_unlabelled_edges() -> None:
    edges = [(0, 1), (0, 2), (1, 2)]
    components = np.array([[2.0, 5.0, 3.0], [0.0, 0.0, 0.0]])
    scores = component_within_label_mass(components, edges, ["A", "A", None])
    np.testing.assert_allclose(scores, [1.0, 0.0])


def test_clique_quality_prefers_a_complete_triangle() -> None:
    edges = [(0, 1), (0, 2), (1, 2)]
    complete = np.array([[1.0, 1.0, 1.0]])
    tree = np.array([[1.0, 1.0, 0.0]])

    assert clique_quality_score(complete, edges) > clique_quality_score(tree, edges)
