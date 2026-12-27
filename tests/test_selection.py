"""Tests for automatic hyperparameter selection, paths, multi-start, and rank selection."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import sawtooth
import torch

from TopNMF import (
    CallableRegularizer,
    CliqueRegularizer,
    L1Regularizer,
    OptimizationConfig,
    PeriodicityRegularizer,
    SlidingWindowFiltration,
    TopologicalNMF,
    atom_recovery_score,
    fit_multistart,
    generate_edge_weighted_graph,
    regularization_path,
    select_n_components,
    select_regularization_weight,
    suggest_sliding_window,
)
from TopNMF.selection import PathCandidate, _lower_envelope_breakpoints


def _periodic_problem(noisy: bool = False, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, 2 * np.pi, 100)
    atoms = np.stack([np.cos(2 * t) + 1.0, sawtooth(2 * t, width=0.5) + 1.0, t])
    weights = np.array([[1.0, 0.0, 1.0], [1.0, 0.4, 0.3], [0.9, 1.2, 0.3], [0.0, 1.0, 1.0]])
    data = weights @ atoms
    data /= data.max(axis=1, keepdims=True)
    if noisy:
        rng = np.random.default_rng(1000 + seed)
        data = np.maximum(0.0, data + 0.05 * rng.standard_normal(data.shape))
    return data, atoms


def test_suggest_sliding_window_recovers_fundamental_period() -> None:
    t = np.arange(144, dtype=float)
    period = 24
    rng = np.random.default_rng(0)
    wave = np.sin(2.0 * np.pi * t / period) + 0.3 * np.cos(4.0 * np.pi * t / period)
    x = np.stack([wave + 0.05 * rng.standard_normal(len(t)) for _ in range(5)])
    suggestion = suggest_sliding_window(x)
    assert abs(suggestion.dominant_period - period) <= 1
    assert suggestion.confidence > 0.7
    assert suggestion.delay == max(1, round(suggestion.dominant_period / suggestion.embedding_dimension))
    assert suggestion.period_range[0] <= period <= suggestion.period_range[1]
    filt = SlidingWindowFiltration.from_data(x)
    assert filt.embedding_dimension == suggestion.embedding_dimension
    assert filt.delay == suggestion.delay


def test_regularization_path_lower_envelope_beats_cold_start_f1() -> None:
    data, atoms = _periodic_problem(noisy=False)
    filt = SlidingWindowFiltration(5, 10)
    reg = PeriodicityRegularizer([0.0, 1.0, 1.0], filt, weight=1e-3, reduction="mean")
    cfg = OptimizationConfig(max_iter=200, init="nndsvdar", patience=0, keep_best=True)
    weights = (1e-5, 1e-3, 1e-2, 1e-1)
    path = regularization_path(data, 3, [reg], weights=weights, optimization=cfg, random_state=0)
    assert len(path.envelope_indices) == len(weights)

    cold = TopologicalNMF(
        3,
        regularizers=[PeriodicityRegularizer([0.0, 1.0, 1.0], filt, weight=0.1, reduction="mean")],
        optimization=cfg,
        random_state=0,
    ).fit(data)
    cold_obj = cold.history_["objective"][cold.selected_iteration_]
    env_obj = path.envelope_objectives[-1]
    assert env_obj <= cold_obj + 1e-9
    env_cand = path.candidates[path.envelope_indices[-1]]
    assert atom_recovery_score(env_cand.components, atoms) > 0.985


def test_clique_path_and_selection_prevent_collapse_f2() -> None:
    x_g, edges = generate_edge_weighted_graph()
    x_g = x_g / x_g.max()
    # Ground-truth clique indicator rows on the generated edge list.
    cliques = ((1, 2, 3, 4, 5), (5, 6, 7), (6, 7, 8, 9))
    true_atoms = np.array(
        [[float(u in c and v in c) for u, v in edges] for c in cliques],
        dtype=float,
    )
    reg = CliqueRegularizer(edges, weight=0.01, reduction="mean")
    cfg = OptimizationConfig(solver="scaled_gradient", max_iter=120, patience=25, keep_best=True)
    sel = select_regularization_weight(
        x_g,
        3,
        [reg],
        weights=(1e-3, 5e-3, 1e-2, 5e-2, 1e-1),
        criterion="noise_budget",
        optimization=cfg,
        n_starts=1,
        random_state=0,
    )
    assert sel.has_negative_penalty is True
    assert sel.selected_weight is not None
    assert sel.selected_model is not None
    assert sel.selected_model.reconstruction_err_ < 1e-3
    assert atom_recovery_score(sel.selected_model.components_, true_atoms) > 0.99
    assert sel.selected_index is not None
    assert sel.candidates[sel.envelope_indices[sel.selected_index]].is_admissible


@pytest.mark.parametrize("criterion", ["noise_budget", "pareto"])
def test_fit_auto_on_periodic_signals(criterion: str) -> None:
    data, atoms = _periodic_problem(noisy=True, seed=1)
    filt = SlidingWindowFiltration(5, 10)
    reg = PeriodicityRegularizer([0.0, 1.0, 1.0], filt, weight=1e-3, reduction="mean")
    model = TopologicalNMF(
        3,
        regularizers=[reg],
        optimization=OptimizationConfig.adaptive(max_iter=120, lr_patience=25, patience=25),
        random_state=0,
    ).fit_auto(data, weights=(1e-4, 1e-3, 1e-2), criterion=criterion, n_starts=1)
    assert model.selection_result_ is not None
    assert model.components_ is not None
    assert atom_recovery_score(model.components_, atoms) > 0.85


def test_fit_auto_masked_cv_criterion() -> None:
    rng = np.random.default_rng(5)
    t = np.linspace(0, 2 * np.pi, 48)
    atoms = np.stack([np.cos(2 * t) + 1.0, np.sin(2 * t) + 1.0, t / t.max() + 0.1])
    w = rng.uniform(0.2, 1.0, size=(12, 3))
    data = np.maximum(0.0, w @ atoms + 0.03 * rng.standard_normal((12, 48)))
    reg = PeriodicityRegularizer([0.0, 1.0, 1.0], SlidingWindowFiltration(4, 6), weight=1e-3, reduction="mean")
    sel = select_regularization_weight(
        data,
        3,
        [reg],
        weights=(1e-4, 1e-3, 1e-2),
        criterion="masked_cv",
        cv_folds=2,
        n_starts=1,
        optimization=OptimizationConfig.adaptive(max_iter=60, lr_patience=20, patience=20),
        random_state=0,
    )
    assert sel.criterion == "masked_cv"
    assert sel.cv_scores is not None
    assert sel.cv_scores["mean_mse"].shape == (3,)
    assert sel.selected_weight in (1e-4, 1e-3, 1e-2)


def test_fit_multistart_successive_halving_recovers_good_basin() -> None:
    rng = np.random.default_rng(9)
    atoms = np.array(
        [
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    # Include pure-atom anchor rows so the nonnegative basis is uniquely identifiable.
    pure = np.eye(3)
    mixed = rng.uniform(0.0, 1.2, size=(15, 3))
    data = np.vstack([pure, mixed]) @ atoms
    res = fit_multistart(
        data,
        3,
        optimization=OptimizationConfig(max_iter=200, learning_rate=0.05, patience=20, keep_best=True),
        n_starts=4,
        random_state=0,
    )
    assert res.model.reconstruction_err_ < 1e-2
    assert atom_recovery_score(res.model.components_, atoms) > 0.99
    assert len(res.candidates) >= 1


def test_select_n_components_finds_nonnegative_rank() -> None:
    # A rank-3 linear matrix whose nonnegative rank is 4.
    data = np.array(
        [
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.5, 0.0],
            [0.0, 1.0, 1.0, 0.0, 0.0, 0.5],
            [0.0, 0.0, 1.0, 1.0, 0.5, 0.0],
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.5],
        ],
        dtype=float,
    )
    rng = np.random.default_rng(0)
    data_big = np.vstack([data, data * 0.9 + 0.02 * rng.uniform(0, 1, data.shape)])
    res = select_n_components(data_big, ranks=(2, 3, 4), n_folds=2, n_repeats=3, random_state=0)
    assert res.selected_rank in (3, 4)
    assert len(res.candidates) == 3
    assert all(np.isfinite(c.cv_rmse_mean) and np.isfinite(c.stability) for c in res.candidates)


def test_noise_budget_and_masked_cv_reject_extreme_overregularization() -> None:
    rng = np.random.default_rng(13)
    w_true = rng.uniform(0.2, 1.0, size=(12, 2))
    h_true = rng.uniform(0.2, 1.0, size=(2, 10))
    data = w_true @ h_true + 0.02 * rng.standard_normal((12, 10))
    data = np.maximum(0.0, data)
    reg = L1Regularizer(weight=1.0, factor="coefficients")
    cfg = OptimizationConfig(max_iter=100, learning_rate=0.05, patience=20, keep_best=True)

    sel_nb = select_regularization_weight(
        data,
        2,
        [reg],
        weights=(1e-4, 1e-2, 1e3),
        criterion="noise_budget",
        optimization=cfg,
        n_starts=1,
        random_state=0,
    )
    assert not sel_nb.candidates[sel_nb.envelope_indices[-1]].is_admissible
    assert sel_nb.selected_weight is not None and sel_nb.selected_weight < 1e3
    assert sel_nb.selected_model is not None
    assert sel_nb.selected_model.reconstruction_err_ ** 2 <= sel_nb.reconstruction_budget + 1e-9

    sel_cv = select_regularization_weight(
        data,
        2,
        [reg],
        weights=(1e-4, 1e-2, 1e3),
        criterion="masked_cv",
        cv_folds=2,
        optimization=cfg,
        n_starts=1,
        random_state=0,
    )
    assert sel_cv.selected_weight is not None and sel_cv.selected_weight < 1e3
    assert sel_cv.selected_model is not None
    assert sel_cv.selected_model.reconstruction_err_ ** 2 <= sel_cv.reconstruction_budget + 1e-9


def test_selection_compat_vp_delayed_float32_and_breakpoints() -> None:
    # F11: exact lower-envelope breakpoints catch hidden middle line.
    dummy = np.zeros((1, 1))
    cands = [
        PathCandidate(dummy, dummy, 0.0, (10.0,), 0.0, 0.0, True),
        PathCandidate(dummy, dummy, 4.0, (4.0,), 1.0, 8.0, True),
        PathCandidate(dummy, dummy, 10.0, (0.0,), 10.0, 10.0, True),
    ]
    bps = _lower_envelope_breakpoints(cands, np.array([1.0]), 10.0)
    np.testing.assert_allclose(bps, (2.0 / 3.0, 1.5), atol=1e-12)

    # F3: fit_multistart with n_components > min(X.shape).
    tall_or_wide = np.array([[1.0, 0.2, 0.8, 0.3], [0.2, 1.0, 0.4, 0.9]], dtype=float)
    ms_over = fit_multistart(
        tall_or_wide,
        3,
        optimization=OptimizationConfig(max_iter=20, init="nndsvda", patience=0),
        n_starts=2,
        random_state=0,
    )
    assert ms_over.model.components_ is not None

    # F3 + F4 + F12 + F13 + F14: fit_auto with VP warmup, delayed term, zero-weight term, float32 captured tensor.
    rng = np.random.default_rng(4)
    data = np.maximum(0.0, rng.uniform(0.1, 1.0, size=(10, 2)) @ rng.uniform(0.1, 1.0, size=(2, 8))).astype(np.float32)
    mask_w = torch.ones((2, 8), dtype=torch.float32)
    reg_f32 = CallableRegularizer(
        lambda w, h: (h * mask_w).mean(),
        weight=1e-2,
        name="f32_delayed",
        factor="components",
        start_iteration=300,
    )
    reg_zero = L1Regularizer(weight=0.0, factor="components", name="disabled")
    model = TopologicalNMF(
        2,
        regularizers=[reg_f32, reg_zero],
        optimization=OptimizationConfig(
            solver="variable_projection",
            joint_warmup=20,
            max_iter=60,
            patience=0,
            dtype=torch.float32,
        ),
        random_state=0,
    )
    model.fit_auto(data, weights=(1e-3, 1e-2, 1e-1), criterion="pareto", n_starts=1)
    assert model.selection_result_ is not None
    # F13: subsequent fit() clears selection_result_.
    model.fit(data)
    assert model.selection_result_ is None

