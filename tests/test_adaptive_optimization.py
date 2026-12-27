"""Tests for adaptive scheduling, scale invariance, constraints, and masked fitting."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from TopNMF import (
    CallableRegularizer,
    CliqueRegularizer,
    GraphLaplacianRegularizer,
    L1Regularizer,
    OptimizationConfig,
    PeriodicityRegularizer,
    SlidingWindowFiltration,
    TopologicalNMF,
    constrain_factors_,
    generate_edge_weighted_graph,
)
from TopNMF.optim import ScaledGradient


def test_config_presets_and_validation() -> None:
    adapt = OptimizationConfig.adaptive()
    adapt.validate()
    assert adapt.keep_best is True
    assert adapt.lr_schedule == "plateau"
    assert adapt.pairing_cache_tolerance > 0.0

    rob = OptimizationConfig.robust(max_iter=200)
    rob.validate()
    assert rob.max_iter == 200
    assert rob.weight_scale == "data"
    assert rob.pairing_cache_tolerance == 0.0

    with pytest.raises(ValueError, match="lr_decay_factor"):
        OptimizationConfig(lr_decay_factor=1.0).validate()
    with pytest.raises(ValueError, match="backtracking"):
        OptimizationConfig(solver="joint", backtracking=True).validate()
    with pytest.raises(ValueError, match="joint_warmup='auto'"):
        OptimizationConfig(solver="joint", joint_warmup="auto").validate()
    with pytest.raises(ValueError, match="max_iter >= 2"):
        OptimizationConfig(solver="variable_projection", joint_warmup="auto", max_iter=1).validate()


@pytest.mark.parametrize("scale", [1e-3, 1e3])
@pytest.mark.parametrize("solver", ["joint", "scaled_gradient"])
def test_weight_scale_data_is_covariant_across_data_units(scale: float, solver: str) -> None:
    rng = np.random.default_rng(11)
    true_h = np.array(
        [
            [1.0, 0.8, 0.1, 0.0, 0.0, 0.2],
            [0.0, 0.1, 0.9, 1.0, 0.7, 0.1],
            [0.1, 0.0, 0.2, 0.1, 0.9, 1.0],
        ],
        dtype=float,
    )
    true_w = rng.uniform(0.2, 1.5, size=(12, 3))
    data = true_w @ true_h
    adj = np.eye(6, k=1) + np.eye(6, k=-1)
    regs = [
        L1Regularizer(weight=0.01, factor="components", name="l1_h"),
        L1Regularizer(weight=0.01, factor="coefficients", name="l1_w"),
        GraphLaplacianRegularizer(adj, weight=0.02, factor="components", name="lap_h"),
    ]
    cfg = OptimizationConfig(
        solver=solver,
        weight_scale="data",
        max_iter=40,
        patience=0,
        learning_rate=0.02,
        dtype=torch.float64,
    )
    ref = TopologicalNMF(3, regularizers=regs, optimization=cfg, random_state=0).fit(data)
    scaled = TopologicalNMF(3, regularizers=regs, optimization=cfg, random_state=0).fit(data * scale)

    np.testing.assert_allclose(scaled.components_, ref.components_, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(scaled.coefficients_ / scale, ref.coefficients_, rtol=1e-5, atol=1e-5)


def test_weight_scale_data_for_clique_and_periodicity() -> None:
    x_g, edges = generate_edge_weighted_graph()
    x_g = x_g / x_g.max()
    reg_c = CliqueRegularizer(edges, weight=0.05, reduction="mean")
    cfg = OptimizationConfig(solver="scaled_gradient", weight_scale="data", max_iter=30, patience=0, dtype=torch.float64)
    m1 = TopologicalNMF(3, regularizers=[reg_c], optimization=cfg, random_state=0).fit(x_g)
    m2 = TopologicalNMF(3, regularizers=[reg_c], optimization=cfg, random_state=0).fit(x_g * 500.0)
    np.testing.assert_allclose(m2.components_, m1.components_, atol=1e-6)
    np.testing.assert_allclose(m2.coefficients_ / 500.0, m1.coefficients_, atol=1e-6)

    t = np.linspace(0, 2 * np.pi, 60)
    atoms = np.stack([np.cos(2 * t) + 1.0, t / t.max() + 0.1])
    x_p = np.array([[1.0, 0.2], [0.3, 1.0], [0.8, 0.6], [0.2, 0.9]]) @ atoms
    reg_p = PeriodicityRegularizer([0.0, 1.0], SlidingWindowFiltration(4, 5), weight=0.01, reduction="mean")
    p1 = TopologicalNMF(2, regularizers=[reg_p], optimization=cfg, random_state=0).fit(x_p)
    p2 = TopologicalNMF(2, regularizers=[reg_p], optimization=cfg, random_state=0).fit(x_p * 0.01)
    np.testing.assert_allclose(p2.components_, p1.components_, atol=1e-5)
    np.testing.assert_allclose(p2.coefficients_ / 0.01, p1.coefficients_, atol=1e-5)


def test_scale_compensated_preserves_product_and_rescales_adam_moments() -> None:
    w = torch.tensor([[1.0, 2.0], [0.5, 1.5]], dtype=torch.float64, requires_grad=True)
    h = torch.tensor([[2.0, 4.0, 1.0], [0.25, 0.5, 0.125]], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w, h], lr=0.01)
    (w @ h).sum().backward()
    opt.step()
    w_before = w.detach().clone()
    h_before = h.detach().clone()
    prod_before = w_before @ h_before
    # Make sure entries are positive before testing exact product preservation.
    with torch.no_grad():
        w.copy_(w_before.clamp_min(0.1))
        h.copy_(h_before.clamp_min(0.1))
        prod_before = w @ h
    scales = h.detach().max(dim=1).values
    w_m_before = opt.state[w]["exp_avg"].clone()
    h_m_before = opt.state[h]["exp_avg"].clone()

    constrain_factors_(w, h, "scale_compensated", optimizer=opt)

    torch.testing.assert_close(h.max(dim=1).values, torch.ones(2, dtype=torch.float64))
    torch.testing.assert_close(w @ h, prod_before)
    torch.testing.assert_close(opt.state[w]["exp_avg"], w_m_before / scales[None, :])
    torch.testing.assert_close(opt.state[h]["exp_avg"], h_m_before * scales[:, None])


def test_plateau_and_cosine_lr_schedules_decay_and_restore_best() -> None:
    rng = np.random.default_rng(7)
    true_w = rng.uniform(0.1, 1.0, size=(20, 3))
    true_h = np.eye(3, 12, k=0) + 0.3 * rng.uniform(0.0, 1.0, size=(3, 12))
    # Add noise so the objective has a non-zero floor where large fixed steps oscillate.
    data = np.maximum(0.0, true_w @ true_h + 0.1 * rng.standard_normal((20, 12)))

    cfg_plateau = OptimizationConfig(
        max_iter=250,
        learning_rate=0.15,
        lr_schedule="plateau",
        lr_decay_factor=0.3,
        lr_patience=15,
        min_learning_rate=1e-4,
        patience=30,
        keep_best=True,
        dtype=torch.float64,
    )
    m_plat = TopologicalNMF(3, optimization=cfg_plateau, random_state=0).fit(data)
    assert min(m_plat.lr_history_) < cfg_plateau.learning_rate
    assert m_plat.selected_iteration_ is not None
    assert m_plat.history_["objective"][m_plat.selected_iteration_] == min(m_plat.history_["objective"])

    cfg_const = OptimizationConfig(
        max_iter=250,
        learning_rate=0.15,
        lr_schedule="constant",
        patience=0,
        keep_best=False,
        dtype=torch.float64,
    )
    m_const = TopologicalNMF(3, optimization=cfg_const, random_state=0).fit(data)
    assert m_plat.history_["objective"][m_plat.selected_iteration_] <= m_const.history_["objective"][-1] + 1e-6

    cfg_cos = OptimizationConfig(
        max_iter=60,
        learning_rate=0.05,
        lr_schedule="cosine",
        min_learning_rate=1e-4,
        patience=0,
        dtype=torch.float64,
    )
    m_cos = TopologicalNMF(3, optimization=cfg_cos, random_state=0).fit(data)
    assert m_cos.lr_history_[-1] < m_cos.lr_history_[0]
    assert m_cos.lr_history_[-1] >= cfg_cos.min_learning_rate - 1e-12


def test_scaled_gradient_spike_bound_and_backtracking() -> None:
    x = torch.zeros(1, 2, dtype=torch.float64)
    w = torch.zeros(1, 1, dtype=torch.float64, requires_grad=True)
    h = torch.tensor([[0.5, 0.5]], dtype=torch.float64, requires_grad=True)
    solver = ScaledGradient(0.05, 10, "mean_squared", "nonnegative")
    # Prime RMS with a tiny gradient first.
    solver.step(x, w, h, 1e-6 * h.sum(), 1)
    h_prev = h.detach().clone()
    # Now inject a huge sudden gradient spike (F7).
    solver.step(x, w, h, 1e3 * h.sum(), 2)
    step_mag = (h - h_prev).abs().max().item()
    # Without effective_rms = max(rms, |g|), this would jump ~6.3 * displacement.
    assert step_mag <= 0.05 + 1e-12

    # Test Zhang--Hager backtracking path on a clique-regularized problem.
    x_g, edges = generate_edge_weighted_graph()
    cfg_bt = OptimizationConfig(
        solver="scaled_gradient",
        backtracking=True,
        max_iter=60,
        learning_rate=0.05,
        patience=0,
        dtype=torch.float64,
    )
    m_bt = TopologicalNMF(3, regularizers=[CliqueRegularizer(edges, weight=0.005, reduction="mean")], optimization=cfg_bt, random_state=0).fit(x_g)
    assert np.isfinite(m_bt.history_["objective"]).all()
    assert m_bt.history_["objective"][-1] < m_bt.history_["objective"][0]


def test_early_stopping_reference_scale_for_negative_clique_objective() -> None:
    x_g, edges = generate_edge_weighted_graph()
    x_g = x_g / x_g.max()
    reg = CliqueRegularizer(edges, weight=0.01, reduction="mean")
    cfg = OptimizationConfig(
        solver="scaled_gradient",
        max_iter=150,
        min_iter=10,
        patience=20,
        tolerance=1e-6,
        keep_best=True,
    )
    model = TopologicalNMF(3, regularizers=[reg], optimization=cfg, random_state=0).fit(x_g)
    assert model.history_["objective"][model.selected_iteration_] < 0.0
    assert model.n_iter_ >= 10


def test_ramp_iterations_and_periodicity_repetition_warmup() -> None:
    data = np.array([[1.0, 0.2, 0.8], [0.2, 1.0, 0.4], [0.7, 0.6, 1.0]])
    reg = L1Regularizer(weight=0.5, start_iteration=5, ramp_iterations=10, name="l1_ramp")
    assert reg.weight_multiplier(4) == 0.0
    assert 0.0 < reg.weight_multiplier(5) < reg.weight_multiplier(14) < 1.0
    assert reg.weight_multiplier(15) == 1.0
    cfg = OptimizationConfig(max_iter=25, patience=2, min_iter=0, keep_best=True)
    m = TopologicalNMF(2, regularizers=[reg], optimization=cfg, random_state=0).fit(data)
    # Selection and stopping wait until after full_activation_iteration (15).
    assert m.selected_iteration_ >= 15
    assert m.n_iter_ >= 17

    # Dead-zone periodicity signal with initially empty H1 receives nonzero warmup
    # gradients and transitions smoothly to pure PerS once warmup ends.
    rng = np.random.default_rng(17)
    t = np.arange(96)
    basis = 0.5 + 0.45 * np.cos(2 * np.pi * t / 12)
    basis /= basis.max()
    noisy = np.clip(basis + 0.22 * rng.normal(size=len(t)), 0, 1)
    w = rng.uniform(0.5, 1.5, (24, 1))
    matrix = np.maximum(0, w * noisy + 0.035 * rng.normal(size=(24, len(t))))
    filt_empty = SlidingWindowFiltration(2, 1)
    assert not filt_empty(torch.from_numpy(noisy))[1].diagram.numel()
    reg_empty = PeriodicityRegularizer([1.0], filt_empty, weight=0.08, method="persistence", repetition_warmup=40)
    # Without warmup the pure persistence gradient is identically zero.
    h_t = torch.tensor(noisy[None, :], dtype=torch.float64, requires_grad=True)
    loss_pure = reg_empty.penalty(torch.ones((1, 1)), h_t)
    loss_pure.backward()
    assert float(h_t.grad.abs().sum()) == 0.0
    # With warmup context, gradients are non-zero.
    h_w = torch.tensor(noisy[None, :], dtype=torch.float64, requires_grad=True)
    loss_warm, _ = reg_empty.penalty_with_context(torch.ones((1, 1)), h_w, iteration=0)
    loss_warm.backward()
    assert float(h_w.grad.abs().sum()) > 0.0

    # With a loop-capable embedding, warmup transitions to improved pure PerS.
    filt_loop = SlidingWindowFiltration(4, 3)
    reg_per = PeriodicityRegularizer([1.0], filt_loop, weight=0.05, method="persistence", repetition_warmup=40)
    m_per = TopologicalNMF(
        1,
        regularizers=[reg_per],
        optimization=OptimizationConfig(max_iter=120, patience=0, learning_rate=0.008),
    ).fit(matrix, initial_factors=(w, noisy[None, :]))
    assert np.isfinite(m_per.history_["periodicity"]).all()
    assert m_per.history_["periodicity"][-1] < m_per.history_["periodicity"][0]


def test_dead_component_revival_and_auto_vp_warmup() -> None:
    data = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    w_init = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    h_init = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    cfg_rev = OptimizationConfig(
        max_iter=40,
        patience=0,
        learning_rate=0.05,
        revive_dead_components=True,
        max_revivals=2,
        keep_best=True,
    )
    m_rev = TopologicalNMF(2, optimization=cfg_rev, random_state=0).fit(
        data, initial_factors=(w_init, h_init)
    )
    assert m_rev.coefficients_[:, 1].max() > 0.1

    cfg_auto_vp = OptimizationConfig(
        solver="variable_projection",
        joint_warmup="auto",
        max_iter=80,
        patience=0,
        learning_rate=0.02,
    )
    m_vp = TopologicalNMF(2, optimization=cfg_auto_vp, random_state=0).fit(
        data, initial_factors=(w_init, h_init)
    )
    assert m_vp.reconstruction_err_ < 0.5
    assert np.isfinite(m_vp.coefficients_).all()


@pytest.mark.parametrize("solver", ["joint", "scaled_gradient", "variable_projection"])
def test_masked_fit_has_zero_data_leakage(solver: str) -> None:
    rng = np.random.default_rng(3)
    w_true = rng.uniform(0.2, 1.0, size=(12, 2))
    h_true = rng.uniform(0.1, 1.0, size=(2, 8))
    data_a = w_true @ h_true
    mask = rng.random(data_a.shape) > 0.25
    mask[0, :] = True
    mask[:, 0] = True
    data_b = data_a.copy()
    data_b[~mask] = 999999.0

    cfg = OptimizationConfig(
        solver=solver,
        max_iter=25,
        patience=0,
        learning_rate=0.02,
        dtype=torch.float64,
        weight_scale="data",
    )
    ma = TopologicalNMF(2, optimization=cfg, random_state=0).fit(data_a, mask=mask)
    mb = TopologicalNMF(2, optimization=cfg, random_state=0).fit(data_b, mask=mask)
    np.testing.assert_array_equal(ma.components_, mb.components_)
    np.testing.assert_array_equal(ma.coefficients_, mb.coefficients_)
    assert ma.reconstruction_err_ == mb.reconstruction_err_


def test_rejected_dead_component_revival_does_not_crash_backward() -> None:
    # Joint Adam case (F1): heavy L1 drives W to 0; revival trial is rejected.
    data = np.ones((6, 8), dtype=float)
    w_dead = np.zeros((6, 1), dtype=float)
    h_init = np.ones((1, 8), dtype=float)
    m_joint = TopologicalNMF(
        1,
        regularizers=[L1Regularizer(weight=100.0, factor="coefficients")],
        optimization=OptimizationConfig.adaptive(max_iter=35, patience=0, learning_rate=0.05),
        random_state=0,
    ).fit(data, initial_factors=(w_dead, h_init))
    assert np.isfinite(m_joint.history_["objective"]).all()

    # Variable projection case (F7): rejected revival must restore original W.
    data_vp = np.array(
        [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    w_vp = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=float)
    h_vp = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]], dtype=float)
    m_vp = TopologicalNMF(
        2,
        regularizers=[L1Regularizer(weight=100.0, factor="components")],
        optimization=OptimizationConfig(
            solver="variable_projection",
            max_iter=30,
            patience=0,
            revive_dead_components=True,
            keep_best=True,
        ),
        random_state=0,
    ).fit(data_vp, initial_factors=(w_vp, h_vp))
    assert np.isfinite(m_vp.history_["objective"]).all()
    np.testing.assert_allclose(m_vp.coefficients_, m_vp.transform(data_vp), atol=1e-6)


def test_backtracking_rejection_with_leaf_saving_penalty_float32() -> None:
    rng = np.random.default_rng(21)
    data = rng.uniform(0.1, 1.0, size=(12, 8)).astype(np.float32)
    regs = [
        L1Regularizer(weight=0.05, factor="components", name="l1"),
        CallableRegularizer(lambda w, h: h.square().mean(), weight=0.05, name="sq", factor="components"),
    ]
    cfg = OptimizationConfig(
        solver="scaled_gradient",
        backtracking=True,
        max_iter=40,
        learning_rate=0.2,
        patience=0,
        dtype=torch.float32,
        keep_best=True,
    )
    model = TopologicalNMF(3, regularizers=regs, optimization=cfg, random_state=0).fit(data)
    assert np.isfinite(model.history_["objective"]).all()
    assert model.exact_evaluations_[model.selected_iteration_] is True


def test_optimizer_options_lr_override_and_short_auto_vp_warmup() -> None:
    data = np.array([[1.0, 0.2, 0.5], [0.3, 0.9, 0.4], [0.6, 0.4, 1.0]], dtype=float)
    m_lr = TopologicalNMF(
        2,
        optimization=OptimizationConfig(
            max_iter=5,
            learning_rate=0.005,
            optimizer_options={"lr": 0.05},
            patience=0,
        ),
        random_state=0,
    ).fit(data)
    assert m_lr.lr_history_[0] == pytest.approx(0.05)

    m_vp = TopologicalNMF(
        2,
        optimization=OptimizationConfig(
            solver="variable_projection",
            joint_warmup="auto",
            max_iter=10,
            patience=0,
        ),
        random_state=0,
    ).fit(data)
    np.testing.assert_allclose(m_vp.coefficients_, m_vp.transform(data), atol=1e-6)

