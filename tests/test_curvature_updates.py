"""Curvature-scaled reconstruction and penalty gradient updates."""

import pytest
import torch

from TopNMF.config import BasisConstraint
from TopNMF.optim import ScaledGradient, constrain_basis_


@pytest.mark.parametrize("constraint", ["unit_max", "clip", "nonnegative"])
def test_plain_block_steps_descend(constraint: BasisConstraint) -> None:
    x = torch.tensor([[0.5, 0.4, 0.1], [0.7, 0.2, 1.0]], dtype=torch.float64)
    w = torch.tensor([[0.6, 0.2], [0.7, 0.1]], dtype=x.dtype, requires_grad=True)
    h = torch.tensor([[1.0, 0.3, 0.2], [0.2, 0.7, 1.0]], dtype=x.dtype, requires_grad=True)
    solver = ScaledGradient(0.005, 10, "mean_squared", constraint)
    previous = (x - w @ h).square().mean().item()
    for i in range(1, 11):
        solver.step(x, w, h, None, i)
        current = (x - w @ h).square().mean().item()
        assert current <= previous + 1e-14
        previous = current
    assert torch.all(w >= 0) and torch.all(h >= 0)


def test_coupled_penalty_uses_derivatives_at_common_iterate() -> None:
    x = torch.tensor([[1.5]], dtype=torch.float64)
    w = torch.tensor([[1.0]], dtype=x.dtype, requires_grad=True)
    h = torch.tensor([[2.0]], dtype=x.dtype, requires_grad=True)
    penalty = 0.25 * (w.sum() + h.sum() - 1).square()
    solver = ScaledGradient(0.1, 10, "squared_frobenius", "nonnegative")
    solver.step(x, w, h, penalty, 1)
    # Both penalty derivatives are one. The reconstruction gradients at the
    # common iterate are two and one, with block curvatures eight and two.
    torch.testing.assert_close(w, x.new_tensor([[1 - 0.5 * 3 / 18]]))
    torch.testing.assert_close(h, x.new_tensor([[2 - 0.5 * 2 / 12]]))


@pytest.mark.parametrize("initial", [0.5, 0.001])
def test_coupled_zero_gradient_preserves_reconstruction_descent(initial: float) -> None:
    x = torch.ones(1, 1, dtype=torch.float64)
    w = torch.full_like(x, initial, requires_grad=True)
    h = torch.full_like(x, initial, requires_grad=True)
    solver = ScaledGradient(0.005, 40, "mean_squared", "nonnegative")
    previous = (w @ h - x).square().sum().item()
    for i in range(1, 41):
        solver.step(x, w, h, 0 * (w.sum() + h.sum()), i)
        current = (w @ h - x).square().sum().item()
        assert current <= previous + 1e-15
        previous = current
    torch.testing.assert_close(w @ h, x)


def test_consistent_objective_rescaling_preserves_the_updates() -> None:
    x = torch.tensor([[1.5, 0.3], [0.4, 1.1]], dtype=torch.float64)
    w = torch.tensor([[0.9], [0.2]], dtype=x.dtype, requires_grad=True)
    h = torch.tensor([[0.3, 1.0]], dtype=x.dtype, requires_grad=True)
    w_sum = w.detach().clone().requires_grad_(True)
    h_sum = h.detach().clone().requires_grad_(True)
    solver_mean = ScaledGradient(0.05, 3, "mean_squared", "unit_max")
    solver_sum = ScaledGradient(0.05, 3, "squared_frobenius", "unit_max")
    for i in range(1, 4):
        solver_mean.step(x, w, h, h.square().sum(), i)
        solver_sum.step(x, w_sum, h_sum, h_sum.square().sum() * x.numel(), i)
        torch.testing.assert_close(w, w_sum)
        torch.testing.assert_close(h, h_sum)


def test_coefficient_prior_updates_basis_using_new_weights() -> None:
    x = torch.tensor([[1.5]], dtype=torch.float64)
    w = torch.tensor([[1.0]], dtype=x.dtype, requires_grad=True)
    h = torch.tensor([[2.0]], dtype=x.dtype, requires_grad=True)
    solver = ScaledGradient(0.1, 10, "mean_squared", "nonnegative")
    solver.step(x, w, h, w.sum(), 1)
    torch.testing.assert_close(w, x.new_tensor([[1 - 3 / 18]]))
    # Rank one makes the subsequent reconstruction-only basis step exact.
    torch.testing.assert_close(w @ h, x)


def test_separable_priors_use_alternating_reconstruction_gradients() -> None:
    x = torch.tensor([[1.5]], dtype=torch.float64)
    w = torch.tensor([[1.0]], dtype=x.dtype, requires_grad=True)
    h = torch.tensor([[2.0]], dtype=x.dtype, requires_grad=True)
    solver = ScaledGradient(0.1, 10, "mean_squared", "nonnegative")
    solver.step(x, w, h, w.sum() + h.sum(), 1, coupled=False)
    updated_w = 1 - 3 / 18
    updated_h = 2 - (2 * updated_w * (2 * updated_w - 1.5) + 1) / (2 * updated_w**2 + 10)
    torch.testing.assert_close(w, x.new_tensor([[updated_w]]))
    torch.testing.assert_close(h, x.new_tensor([[updated_h]]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_zero_curvature_and_delayed_penalty(dtype: torch.dtype) -> None:
    x = torch.zeros(2, 2, dtype=dtype)
    w = torch.zeros(2, 1, dtype=dtype, requires_grad=True)
    h = torch.zeros(1, 2, dtype=dtype, requires_grad=True)
    solver = ScaledGradient(0.5, 3, "squared_frobenius", "clip")
    solver.step(x, w, h, None, 1)
    torch.testing.assert_close(w, torch.zeros_like(w))
    torch.testing.assert_close(h, torch.zeros_like(h))
    solver.step(x, w, h, 0.5 * (h - 1).square().sum(), 2)
    # The displacement has decayed to 0.25 at 1/3 of the update budget.
    torch.testing.assert_close(h, torch.full_like(h, 0.25))
    torch.testing.assert_close(w, torch.zeros_like(w))


def test_unit_max_projection_minimizes_diagonal_metric() -> None:
    rows = torch.tensor([[0.9, 0.7, 0.1], [-1.0, -0.2, -0.8], [1.1, 0.6, 1.2]])
    metric = torch.tensor([[9.0, 0.5, 2.0], [0.12, 2.0, 0.1], [2.0, 0.1, 4.0]])
    projected = rows.clone()
    constrain_basis_(projected, "unit_max", metric=metric)
    for row, weights, feasible in zip(rows, metric, projected):
        cost = ((row - feasible).square() * weights).sum()
        for face in range(rows.shape[1]):
            candidate = row.clamp(0, 1)
            candidate[face] = 1
            assert cost <= ((row - candidate).square() * weights).sum() + 1e-7
    assert projected[0, 1] == 1
