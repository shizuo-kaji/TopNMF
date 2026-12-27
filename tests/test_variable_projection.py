"""Public behavior of NMF with the coefficients eliminated by NNLS."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.optimize import nnls

from TopNMF import CallableRegularizer, L1Regularizer, OptimizationConfig, TopologicalNMF
from TopNMF.regularizers import Regularizer


@pytest.mark.parametrize("loss", ["mean_squared", "squared_frobenius"])
def test_profiled_losses_use_the_optimal_coefficients_at_every_iterate(loss: str) -> None:
    data = np.array([[1.0, 0.2, 0.1], [0.1, 1.0, 0.4], [0.0, 0.0, 0.0]])
    basis = np.array([[1.0, 0.2, 0.3], [0.4, 1.0, 0.1]])
    term = CallableRegularizer(
        lambda w, h: h.square().mean(), name="energy", weight=0.1, factor="components"
    )
    config = OptimizationConfig(
        solver="variable_projection", reconstruction=loss, max_iter=5, patience=0,
        dtype=torch.float64,
    )
    model = TopologicalNMF(2, regularizers=[term], optimization=config)
    observed = []

    def check_iterate(components: np.ndarray, metrics: dict[str, float]) -> np.ndarray:
        """Return independently refitted coefficients after checking the three recorded terms."""
        optimal = np.stack([nnls(components.T, row)[0] for row in data])
        residuals = np.square(data - optimal @ components)
        reconstruction = residuals.mean() if loss == "mean_squared" else residuals.sum()
        energy = np.square(components).mean()
        assert metrics == pytest.approx(
            {
                "reconstruction": reconstruction,
                "energy": energy,
                "objective": reconstruction + term.weight * energy,
            },
            abs=1e-13,
        )
        return optimal

    def callback(index: int, estimator: TopologicalNMF, metrics: dict[str, float]) -> None:
        check_iterate(estimator.current_components_, metrics)
        observed.append(index)

    coefficients = model.fit_transform(
        data, initial_factors=(np.full((len(data), 2), 8.0), basis), callback=callback
    )
    assert observed == list(range(config.max_iter))
    assert model.selected_iteration_ == config.max_iter
    final_metrics = {name: values[-1] for name, values in model.history_.items()}
    optimal = check_iterate(model.components_, final_metrics)
    np.testing.assert_allclose(coefficients, optimal, atol=1e-13)


def test_one_basis_step_matches_finite_differences_of_reduced_objective() -> None:
    data = np.array([[0.9, 0.1, 0.3], [0.2, 0.7, 0.9], [1.0, 0.7, 0.5]])
    basis = np.array([[1.0, 0.3, 0.25], [0.2, 0.9, 0.4]])
    term = L1Regularizer(weight=0.03)

    def reduced_objective(components: np.ndarray) -> float:
        distances = np.array([nnls(components.T, row)[1] for row in data])
        return float(np.sum(distances**2) / data.size + term.weight * components.mean())

    delta = 1e-5
    gradient = np.empty_like(basis)
    for index in np.ndindex(basis.shape):
        offset = np.zeros_like(basis)
        offset[index] = delta
        change = reduced_objective(basis + offset) - reduced_objective(basis - offset)
        gradient[index] = change / (2 * delta)
    config = OptimizationConfig(
        solver="variable_projection", max_iter=1, optimizer_cls=torch.optim.SGD,
        learning_rate=0.1, basis_constraint="nonnegative", dtype=torch.float64,
    )
    model = TopologicalNMF(2, optimization=config, regularizers=[term]).fit(
        data, initial_factors=(np.ones((len(data), 2)), basis)
    )
    np.testing.assert_allclose(
        model.components_, basis - config.learning_rate * gradient, atol=2e-10, rtol=0
    )


def test_warmup_selection_and_stopping_start_on_the_reduced_objective() -> None:
    data = np.array([[1.0, 0.5]])
    config = OptimizationConfig(
        solver="variable_projection", max_iter=7, joint_warmup=3,
        keep_best=True, min_iter=0, patience=1,
    )
    model = TopologicalNMF(1, optimization=config).fit(data, initial_factors=(np.ones((1, 1)), data))
    assert model.selected_iteration_ == config.joint_warmup
    assert model.n_iter_ == config.joint_warmup + config.patience
    np.testing.assert_allclose(model.coefficients_ @ model.components_, data)


def test_warmup_uses_joint_updates_before_refitting_coefficients() -> None:
    config = OptimizationConfig(
        solver="variable_projection", max_iter=5, joint_warmup=3, patience=0, dtype=torch.float64,
    )
    data = np.array([[1.0, 0.2], [0.4, 0.8]])
    initial = (np.zeros((2, 1)), np.array([[1.0, 0.5]]))
    staged = TopologicalNMF(1, optimization=config).fit(data, initial_factors=initial)
    joint = TopologicalNMF(1, optimization=replace(config, solver="joint", joint_warmup=0)).fit(
        data, initial_factors=initial
    )
    switch = config.joint_warmup
    assert staged.history_["objective"][:switch] == joint.history_["objective"][:switch]
    assert staged.history_["objective"][switch] < joint.history_["objective"][switch]
    np.testing.assert_allclose(staged.coefficients_, staged.transform(data))


def test_undeclared_and_coefficient_penalties_are_rejected_only_when_scheduled() -> None:
    class CustomPenalty(Regularizer):
        def penalty(self, coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
            return coefficients.square().mean()

    config = OptimizationConfig(solver="variable_projection", max_iter=4, joint_warmup=2)
    for term in (
        CustomPenalty(weight=1, name="custom"),
        CallableRegularizer(lambda w, h: w.mean(), weight=1, name="unknown"),
        L1Regularizer(weight=1, factor="coefficients", start_iteration=3),
    ):
        with pytest.raises(ValueError, match=term.name):
            TopologicalNMF(1, regularizers=[term], optimization=config)

    def disabled(coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
        raise AssertionError("a disabled penalty was evaluated")

    inactive = [
        CallableRegularizer(disabled, factor="coefficients", weight=0, name="zero"),
        CallableRegularizer(disabled, weight=1, name="late", start_iteration=config.max_iter),
    ]
    fitted = TopologicalNMF(1, regularizers=inactive, optimization=config).fit(np.ones((2, 2)))
    for term in inactive:
        assert fitted.history_[term.name] == [0.0] * (config.max_iter + 1)

    with pytest.raises(ValueError, match="factor"):
        CallableRegularizer(disabled, factor="basis", weight=1, name="invalid")


@pytest.mark.parametrize("warmup", [-1, 0.5, True, 4])
def test_warmup_must_leave_an_update_for_variable_projection(warmup: int | float) -> None:
    with pytest.raises(ValueError, match="joint_warmup"):
        TopologicalNMF(1, optimization=OptimizationConfig(
            solver="variable_projection", joint_warmup=warmup, max_iter=4
        ))
