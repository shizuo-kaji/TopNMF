"""Tests for the composable TopologicalNMF estimator."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from TopNMF import CallableRegularizer, CliqueRegularizer, OptimizationConfig, TopologicalNMF


@pytest.fixture
def matrix() -> np.ndarray:
    return np.array(
        [
            [1.0, 0.8, 0.2, 0.1],
            [0.9, 0.7, 0.3, 0.2],
            [0.2, 0.1, 0.8, 1.0],
            [0.1, 0.2, 0.9, 0.8],
        ],
        dtype=float,
    )


def _settings(max_iter: int = 40) -> OptimizationConfig:
    return OptimizationConfig(max_iter=max_iter, patience=0, learning_rate=0.02)


def test_fit_has_sklearn_oriented_outputs(matrix: np.ndarray) -> None:
    model = TopologicalNMF(2, optimization=_settings(), random_state=0)
    coefficients = model.fit_transform(matrix)

    assert coefficients.shape == (matrix.shape[0], 2)
    assert model.components_.shape == (2, matrix.shape[1])
    assert np.all(coefficients >= 0)
    assert np.all(model.components_ >= 0)
    assert np.allclose(model.components_.max(axis=1), 1.0)
    assert model.reconstruction_err_ is not None
    assert model.n_iter_ == 40
    assert set(model.history_) == {"objective", "reconstruction"}


def test_fit_is_deterministic_without_touching_global_rng(matrix: np.ndarray) -> None:
    np.random.seed(123)
    expected_next = np.random.random()
    np.random.seed(123)

    left = TopologicalNMF(2, optimization=_settings(), random_state=7).fit(matrix)
    observed_next = np.random.random()
    right = TopologicalNMF(2, optimization=_settings(), random_state=7).fit(matrix)

    assert observed_next == pytest.approx(expected_next)
    np.testing.assert_array_equal(left.components_, right.components_)
    np.testing.assert_array_equal(left.coefficients_, right.coefficients_)


def test_custom_regularizer_is_only_computed_when_active(matrix: np.ndarray) -> None:
    calls: list[int] = []

    def penalty(coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        return components.mean() + 0.0 * coefficients.mean()

    regularizer = CallableRegularizer(
        penalty,
        weight=0.5,
        name="custom",
        start_iteration=3,
    )
    model = TopologicalNMF(
        2,
        regularizers=[regularizer],
        optimization=_settings(max_iter=8),
        random_state=0,
    ).fit(matrix)

    # Iterations 3..7 plus the closing evaluation of the final iterate.
    assert len(calls) == 6
    assert len(model.history_["custom"]) == 9
    assert model.history_["custom"][:3] == [0.0, 0.0, 0.0]
    assert all(value > 0 for value in model.history_["custom"][3:])


def test_transform_uses_new_data_and_is_deterministic(matrix: np.ndarray) -> None:
    model = TopologicalNMF(2, optimization=_settings(), random_state=0).fit(matrix)
    transformed = model.transform(matrix[:2], n_iterations=50)

    assert transformed.shape == (2, 2)
    assert np.isfinite(transformed).all()
    assert np.all(transformed >= 0)
    np.testing.assert_array_equal(transformed, model.transform(matrix[:2], n_iterations=50))
    with pytest.raises(ValueError, match="features"):
        model.transform(np.zeros((2, 99)))


@pytest.mark.parametrize(
    "bad",
    [
        np.array([1.0, 2.0]),
        np.array([[1.0, -1.0]]),
        np.array([[1.0, np.nan]]),
        np.empty((0, 2)),
    ],
)
def test_fit_rejects_invalid_data(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        TopologicalNMF(1, optimization=_settings(max_iter=1)).fit(bad)


def test_initial_factor_scaling_preserves_reconstruction(matrix: np.ndarray) -> None:
    coefficients = np.array([[1.0, 2.0]] * len(matrix))
    components = np.array([[2.0, 4.0, 1.0, 0.0], [3.0, 1.0, 0.0, 2.0]])
    config = OptimizationConfig(max_iter=1, patience=0, learning_rate=1e-12)
    model = TopologicalNMF(2, optimization=config)
    scaled_w, scaled_h = model._initialize(matrix, (coefficients, components))

    np.testing.assert_allclose(scaled_w @ scaled_h, coefficients @ components)
    np.testing.assert_allclose(scaled_h.max(axis=1), np.ones(2))


def test_nonnegative_constraint_does_not_force_unit_max(matrix: np.ndarray) -> None:
    config = OptimizationConfig(
        max_iter=2,
        patience=0,
        learning_rate=0.01,
        basis_constraint="nonnegative",
        init="random",
    )
    model = TopologicalNMF(2, optimization=config, random_state=0).fit(matrix)
    assert np.all(model.components_ >= 0)
    assert not np.allclose(model.components_.max(axis=1), 1.0)


def test_zero_data_remains_finite_and_feasible() -> None:
    matrix = np.zeros((4, 5))
    model = TopologicalNMF(2, optimization=_settings(max_iter=3), random_state=0).fit(matrix)
    assert np.isfinite(model.components_).all()
    assert np.isfinite(model.coefficients_).all()
    assert np.allclose(model.components_.max(axis=1), 1.0)
    assert model.reconstruction_err_ == pytest.approx(0.0)


def test_duplicate_regularizer_names_are_rejected() -> None:
    first = CallableRegularizer(lambda w, h: h.sum(), weight=1.0, name="same")
    second = CallableRegularizer(lambda w, h: w.sum(), weight=1.0, name="same")
    with pytest.raises(ValueError, match="unique"):
        TopologicalNMF(2, regularizers=[first, second])


def test_scale_dependent_regularizer_requires_unit_max() -> None:
    clique = CliqueRegularizer([(0, 1)], weight=1.0)
    config = OptimizationConfig(basis_constraint="nonnegative")
    with pytest.raises(ValueError, match="unit_max"):
        TopologicalNMF(1, regularizers=[clique], optimization=config)


def test_early_stopping_initializes_best_from_first_objective(matrix: np.ndarray) -> None:
    config = OptimizationConfig(
        max_iter=12,
        patience=3,
        min_iter=1,
        tolerance=0.0,
        learning_rate=0.01,
    )
    model = TopologicalNMF(2, optimization=config, random_state=0).fit(matrix)
    assert model.n_iter_ > config.patience
    assert np.isfinite(model.history_["objective"]).all()


def test_early_stopping_resets_when_delayed_regularizer_activates(matrix: np.ndarray) -> None:
    delayed = CallableRegularizer(
        lambda coefficients, components: components.mean() + 0.0 * coefficients.mean(),
        weight=1.0,
        name="delayed",
        start_iteration=3,
    )
    config = OptimizationConfig(
        max_iter=10,
        patience=2,
        min_iter=4,
        tolerance=1e9,
        learning_rate=1e-3,
    )
    model = TopologicalNMF(
        2,
        regularizers=[delayed],
        optimization=config,
        random_state=0,
    ).fit(matrix)
    assert model.n_iter_ == 6


def test_keep_best_returns_the_lowest_scored_iterate(matrix: np.ndarray) -> None:
    """A rising objective must not be handed back as the fitted factorisation."""
    settings = _settings(max_iter=12)

    plain = TopologicalNMF(2, optimization=settings, random_state=0).fit(matrix)
    best = TopologicalNMF(
        2,
        optimization=replace(settings, keep_best=True),
        random_state=0,
    ).fit(matrix)

    history = best.history_["objective"]
    # The closing entry scores the final iterate, so history and factors agree.
    assert len(history) == best.n_iter_ + 1
    assert min(history) <= min(plain.history_["objective"]) + 1e-12

    recorded = float(
        np.mean(np.square(matrix - best.coefficients_ @ best.components_))
    )
    assert recorded <= min(history) + 1e-6
