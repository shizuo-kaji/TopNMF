"""Tests for the composable TopologicalNMF estimator."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from TopNMF import CallableRegularizer, CliqueRegularizer, L1Regularizer, OptimizationConfig, TopologicalNMF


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
    transformed = model.transform(matrix[:2], max_iter=50)

    assert transformed.shape == (2, 2)
    assert np.isfinite(transformed).all()
    assert np.all(transformed >= 0)
    np.testing.assert_array_equal(transformed, model.transform(matrix[:2], max_iter=50))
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
    # Two updates after the objective changes at iteration 3.
    assert model.n_iter_ == 5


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
    # Histories remain chronological even when an earlier iterate is selected.
    assert len(history) == best.n_iter_ + 1
    assert min(history) <= min(plain.history_["objective"]) + 1e-12

    recorded = float(
        np.mean(np.square(matrix - best.coefficients_ @ best.components_))
    )
    assert recorded == pytest.approx(history[best.selected_iteration_], abs=1e-6)
    assert history[best.selected_iteration_] == min(history)


def test_stopping_waits_for_scheduled_regularization() -> None:
    data = np.ones((1, 1))
    delayed = CallableRegularizer(
        lambda w, h: 10.0 + (w - 2.0).square().sum(),
        name="delayed", weight=1.0, start_iteration=4,
    )
    model = TopologicalNMF(
        1, regularizers=[delayed],
        optimization=OptimizationConfig(max_iter=8, min_iter=0, patience=2, keep_best=True),
    ).fit(data, initial_factors=(data, data))

    assert model.history_["objective"][:4] == [0.0] * 4
    assert model.selected_iteration_ > 4
    assert model.coefficients_[0, 0] > 1.0
    assert model.history_["objective"][model.selected_iteration_] == min(
        model.history_["objective"][4:]
    )


def test_final_score_only_includes_terms_scheduled_for_an_update() -> None:
    def unscheduled(w: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        raise AssertionError("this term has no scheduled update")

    term = CallableRegularizer(unscheduled, weight=1, name="late", start_iteration=2)
    model = TopologicalNMF(1, regularizers=[term], optimization=_settings(max_iter=2))
    model.fit(np.ones((2, 2)))
    assert model.history_["late"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("scale", [1.0, 1e-4])
def test_early_stopping_counts_cumulative_relative_improvement(scale: float) -> None:
    data = np.array([[scale]])
    config = OptimizationConfig(
        max_iter=9, min_iter=0, patience=3, tolerance=0.02,
        optimizer_cls=torch.optim.SGD, learning_rate=0.003, dtype=torch.float64,
    )
    model = TopologicalNMF(1, optimization=config).fit(
        data, initial_factors=(np.zeros((1, 1)), np.ones((1, 1)))
    )
    # Each update improves by 1.2%, crossing the 2% threshold every two updates.
    assert model.n_iter_ == 9


def test_keep_best_restores_factors_after_overshoot() -> None:
    data = np.ones((1, 1))
    config = OptimizationConfig(
        max_iter=1, optimizer_cls=torch.optim.SGD, learning_rate=2.0, keep_best=True,
    )
    model = TopologicalNMF(1, optimization=config).fit(
        data, initial_factors=(np.zeros((1, 1)), data)
    )
    assert model.history_["objective"] == [1.0, 9.0]
    assert model.n_iter_ == 1
    assert model.selected_iteration_ == 0
    assert model.reconstruction_err_ == 1.0


def test_clip_initialization_preserves_feasible_rows() -> None:
    weights = np.array([[2.0, 3.0, 4.0]])
    basis = np.array([[0.0, 0.0], [0.5, 0.2], [2.0, 4.0]])
    model = TopologicalNMF(3, optimization=OptimizationConfig(basis_constraint="clip"))
    w, h = model._initialize(weights @ basis, (weights, basis))
    np.testing.assert_array_equal(w @ h, weights @ basis)
    np.testing.assert_array_equal(h, [[0, 0], [0.5, 0.2], [0.5, 1]])
    np.testing.assert_array_equal(w, [[2, 3, 16]])


@pytest.mark.parametrize("name", ["reconstruction", "objective"])
def test_regularizer_cannot_overwrite_reported_metrics(name: str) -> None:
    term = CallableRegularizer(lambda w, h: h.sum(), weight=1, name=name)
    with pytest.raises(ValueError, match="reserved"):
        TopologicalNMF(1, regularizers=[term])


def test_nonfinite_closing_objective_is_rejected() -> None:
    term = CallableRegularizer(lambda w, h: w.sqrt().sum(), weight=1, name="root")
    data = np.ones((1, 1))
    with pytest.raises(FloatingPointError, match="iteration 1"):
        TopologicalNMF(1, regularizers=[term], optimization=_settings(max_iter=1)).fit(
            data, initial_factors=(np.zeros((1, 1)), data)
        )


def test_scaled_gradient_is_invariant_to_rescaling_the_entire_objective(matrix: np.ndarray) -> None:
    config = OptimizationConfig(solver="scaled_gradient", max_iter=15, patience=0, dtype=torch.float64)
    fits = []
    for reduction, scale in (("mean_squared", 1), ("squared_frobenius", matrix.size)):
        terms = [
            L1Regularizer(factor="coefficients", weight=0.02 * scale),
            L1Regularizer(factor="components", weight=0.03 * scale, start_iteration=3),
        ]
        model = TopologicalNMF(
            2, regularizers=terms, optimization=replace(config, reconstruction=reduction), random_state=3,
        ).fit(matrix)
        fits.append(model)
    mean, summed = fits
    np.testing.assert_allclose(mean.components_, summed.components_, atol=1e-13)
    np.testing.assert_allclose(mean.coefficients_, summed.coefficients_, atol=1e-13)
    np.testing.assert_allclose(np.array(mean.history_["objective"]) * matrix.size, summed.history_["objective"])
    assert mean.history_["l1_components"][:3] == [0.0] * 3


def test_bfloat16_scaled_gradient_exposes_numpy_factors_during_and_after_fit() -> None:
    data = np.ones((2, 2))
    config = OptimizationConfig(solver="scaled_gradient", dtype=torch.bfloat16, max_iter=2)

    def snapshot(iteration: int, estimator: TopologicalNMF, metrics: dict[str, float]) -> None:
        assert estimator.current_components_.dtype == np.float32

    fitted = TopologicalNMF(1, optimization=config).fit(data, callback=snapshot)
    np.testing.assert_array_equal(fitted.inverse_transform(), data)
