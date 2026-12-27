"""Tests for trust-region pairing caching, compiled MST, Rips min_dim, and fast NNLS."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import nnls
import torch

from TopNMF import (
    CliqueRegularizer,
    CubicalComplex,
    DirectFiltration,
    GraphFiltration,
    GraphFiltrationPH,
    GudhiVietorisRipsComplex,
    OptimizationConfig,
    PeriodicityRegularizer,
    PersistenceRegularizer,
    SlidingWindowFiltration,
    TopologicalNMF,
    solve_coefficients_nnls,
    total_squared_persistence,
)


def _reference_kruskal_mask(edges: list[tuple[int, int]], weights: torch.Tensor) -> torch.Tensor:
    order = np.argsort(-weights.detach().cpu().numpy(), kind="stable").tolist()
    vertices = sorted({v for e in edges for v in e})
    parent = {v: v for v in vertices}

    def find(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    selected: list[int] = []
    for idx in order:
        lu, rv = find(edges[idx][0]), find(edges[idx][1])
        if lu == rv:
            continue
        parent[rv] = lu
        selected.append(idx)
    mask = torch.zeros(len(edges), dtype=torch.bool, device=weights.device)
    mask[selected] = True
    return mask


def test_clique_compiled_mst_matches_reference_on_random_and_tied_weights() -> None:
    edges = [(i, j) for i in range(12) for j in range(i + 1, 12)]  # 66 edges >= 32
    reg = CliqueRegularizer(edges, weight=0.01)
    rng = torch.Generator().manual_seed(42)
    for _ in range(5):
        w = torch.rand(len(edges), generator=rng, dtype=torch.float64)
        torch.testing.assert_close(reg._maximum_spanning_tree_mask(w), _reference_kruskal_mask(edges, w))

    # Heavily tied weights including zeros.
    w_tied = torch.tensor([0.0, 0.5, 1.0] * (len(edges) // 3), dtype=torch.float64)
    torch.testing.assert_close(reg._maximum_spanning_tree_mask(w_tied), _reference_kruskal_mask(edges, w_tied))


def test_clique_disconnected_graph_raises_in_validate_and_penalty() -> None:
    edges = [(0, 1), (2, 3)]
    reg = CliqueRegularizer(edges, weight=1.0)
    with pytest.raises(ValueError, match="connected"):
        reg.validate(1, 2)
    with pytest.raises(ValueError, match="connected"):
        reg.penalty(torch.ones((1, 1)), torch.tensor([[0.5, 0.5]]))


def test_rips_min_dim_skips_h0_while_preserving_h1_values_and_gradients() -> None:
    gen = torch.Generator().manual_seed(7)
    pts = torch.randn((18, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    full = GudhiVietorisRipsComplex(dim=1)(pts)
    h1_only = GudhiVietorisRipsComplex(dim=1, min_dim=1)(pts)
    assert len(h1_only) == 2
    assert h1_only[0].dimension == 0 and h1_only[0].diagram.shape == (0, 2)
    assert h1_only[1].dimension == 1
    torch.testing.assert_close(h1_only[1].diagram, full[1].diagram)
    g_full, = torch.autograd.grad(full[1].diagram.sum(), pts, retain_graph=True)
    g_h1, = torch.autograd.grad(h1_only[1].diagram.sum(), pts)
    torch.testing.assert_close(g_h1, g_full)


def test_cubical_rips_and_graph_plans_match_exact_forward() -> None:
    # Cubical plan (including essential endpoint recomputation when argmin moves).
    img = torch.tensor([[0.2, 0.9, 0.4], [0.7, 0.5, 0.8], [0.6, 0.3, 1.0]], dtype=torch.float64, requires_grad=True)
    cc = CubicalComplex(superlevel=True, mode="V", max_dimension=1)
    d_exact, plan = cc.compute_plan(img)
    img_shifted = img.clone().detach()
    img_shifted[0, 0] = 0.25
    img_shifted[2, 1] = 0.05  # New global argmin.
    d_plan = cc.evaluate_plan(img_shifted, plan)
    ess_mask = d_plan[0].essential
    assert ess_mask.any()
    assert float(d_plan[0].diagram[ess_mask, 1].min()) == pytest.approx(0.05)
    assert len(d_exact) == len(d_plan) == 2

    # Rips plan.
    pts = torch.rand((15, 3), dtype=torch.float64, requires_grad=True)
    rc = GudhiVietorisRipsComplex(dim=1)
    r_exact, r_plan = rc.compute_plan(pts)
    r_eval = rc.evaluate_plan(pts, r_plan)
    for a, b in zip(r_exact, r_eval):
        torch.testing.assert_close(a.diagram, b.diagram)

    # Graph plan.
    edges = ((0, 1), (1, 2), (0, 2), (2, 3))
    gw = torch.tensor([0.8, 0.4, 0.6, 0.9], dtype=torch.float64, requires_grad=True)
    gp = GraphFiltrationPH(max_dim=1, superlevel=True)
    g_exact, g_plan = gp.compute_plan(edges, gw)
    g_eval = gp.evaluate_plan(gw, g_plan)
    for a, b in zip(g_exact, g_eval):
        torch.testing.assert_close(a.diagram, b.diagram)


def test_pairing_cache_hits_and_exactness_guards() -> None:
    rng = np.random.default_rng(1)
    # 1. Cubical persistence caching
    x_img = rng.random((8, 64))
    reg_cub = PersistenceRegularizer(
        DirectFiltration(CubicalComplex(superlevel=True, mode="V", max_dimension=0), shape=(8, 8)),
        lambda d: total_squared_persistence(d, (0,)),
        weight=0.05,
        reduction="mean",
        name="cub",
    )
    cfg = OptimizationConfig(
        max_iter=20,
        patience=0,
        learning_rate=1e-3,
        keep_best=True,
        pairing_cache_tolerance=0.05,
        pairing_cache_max_steps=4,
    )
    m_cub = TopologicalNMF(2, regularizers=[reg_cub], optimization=cfg, random_state=0).fit(x_img)
    assert set(m_cub.history_) == {"objective", "reconstruction", "cub"}
    assert sum(m_cub.exact_evaluations_) < len(m_cub.exact_evaluations_)
    assert m_cub.exact_evaluations_[0] is True
    assert m_cub.exact_evaluations_[m_cub.selected_iteration_] is True

    # 2. Periodicity Rips caching
    t = np.linspace(0, 2 * np.pi, 48)
    x_per = np.array([[1.0, 0.2], [0.3, 1.0], [0.8, 0.7]]) @ np.stack([np.cos(2 * t) + 1.0, t / t.max()])
    reg_per = PeriodicityRegularizer([0.0, 1.0], SlidingWindowFiltration(4, 5), weight=0.01, reduction="mean", name="per")
    m_per = TopologicalNMF(2, regularizers=[reg_per], optimization=cfg, random_state=0).fit(x_per)
    assert set(m_per.history_) == {"objective", "reconstruction", "per"}
    assert sum(m_per.exact_evaluations_) < len(m_per.exact_evaluations_)
    assert m_per.exact_evaluations_[m_per.selected_iteration_] is True

    # 3. Clique caching
    edges = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    x_g = rng.random((8, len(edges)))
    reg_clq = CliqueRegularizer(edges, weight=0.01, reduction="mean", name="clq")
    m_clq = TopologicalNMF(2, regularizers=[reg_clq], optimization=cfg, random_state=0).fit(x_g)
    assert sum(m_clq.exact_evaluations_) < len(m_clq.exact_evaluations_)
    assert m_clq.exact_evaluations_[m_clq.selected_iteration_] is True

    # 4. GraphFiltration caching
    reg_gf = PersistenceRegularizer(
        GraphFiltration(GraphFiltrationPH(max_dim=1, superlevel=True), edges),
        lambda d: total_squared_persistence(d, (0,)),
        weight=0.01,
        reduction="mean",
        name="gf",
    )
    m_gf = TopologicalNMF(2, regularizers=[reg_gf], optimization=cfg, random_state=0).fit(x_g)
    assert sum(m_gf.exact_evaluations_) < len(m_gf.exact_evaluations_)
    assert m_gf.exact_evaluations_[m_gf.selected_iteration_] is True

    # 5. PersistenceRegularizer with SlidingWindowFiltration (verifies can_reuse_cache shape dispatch).
    reg_sw_pers = PersistenceRegularizer(
        SlidingWindowFiltration(4, 5),
        lambda d: total_squared_persistence(d, (1,)),
        weight=0.01,
        reduction="mean",
        name="sw_pers",
    )
    m_sw = TopologicalNMF(2, regularizers=[reg_sw_pers], optimization=cfg, random_state=0).fit(x_per)
    assert set(m_sw.history_) == {"objective", "reconstruction", "sw_pers"}
    assert sum(m_sw.exact_evaluations_) < len(m_sw.exact_evaluations_)
    assert m_sw.exact_evaluations_[0] is True
    assert m_sw.exact_evaluations_[m_sw.selected_iteration_] is True


@pytest.mark.parametrize("scale", [1e-10, 1.0, 1e10])
def test_fast_nnls_matches_scipy_reference(scale: float) -> None:
    rng = np.random.default_rng(123)
    # Full-rank basis: unique exact NNLS optimum must match SciPy.
    basis = rng.uniform(0.0, 1.0, size=(6, 20))
    basis[0] = 1.0
    data = scale * (rng.uniform(0.0, 1.0, size=(40, 6)) @ basis + 0.05 * rng.uniform(0.0, 1.0, size=(40, 20)))
    data[5] = 0.0  # Zero sample row.

    fast = solve_coefficients_nnls(data, basis)
    warm = solve_coefficients_nnls(data, basis, initial_coefficients=fast * 0.9)
    ref = np.stack([nnls(basis.T, row)[0] for row in data])
    np.testing.assert_allclose(fast, ref, rtol=1e-9, atol=1e-9 * scale)
    np.testing.assert_allclose(warm, ref, rtol=1e-9, atol=1e-9 * scale)

    # Rank-deficient basis: non-unique optimum, verify identical residual & KKT optimality.
    basis_rd = basis.copy()
    basis_rd[4] = 0.8 * basis_rd[1] + 0.2 * basis_rd[2]
    data_rd = scale * (rng.uniform(0.0, 1.0, size=(40, 6)) @ basis_rd + 0.05 * rng.uniform(0.0, 1.0, size=(40, 20)))
    data_rd[5] = 0.0
    fast_rd = solve_coefficients_nnls(data_rd, basis_rd)
    warm_rd = solve_coefficients_nnls(data_rd, basis_rd, initial_coefficients=fast_rd * 0.9)
    ref_rd = np.stack([nnls(basis_rd.T, row)[0] for row in data_rd])
    ref_norm = np.linalg.norm(data_rd - ref_rd @ basis_rd)
    assert np.linalg.norm(data_rd - fast_rd @ basis_rd) == pytest.approx(ref_norm, rel=1e-9)
    assert np.linalg.norm(data_rd - warm_rd @ basis_rd) == pytest.approx(ref_norm, rel=1e-9)
    gram = basis_rd @ basis_rd.T
    rhs = data_rd @ basis_rd.T
    grad = warm_rd @ gram - rhs
    kkt_scale = max(1.0, float(np.max(np.abs(rhs))))
    assert np.max(np.abs(grad[warm_rd > 0])) <= 1e-10 * kkt_scale
    assert np.min(grad[warm_rd == 0]) >= -1e-10 * kkt_scale
