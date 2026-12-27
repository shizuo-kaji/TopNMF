"""Invariant, parity, and hygiene checks for the GitHub Pages app and docs."""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "pages"
DOCS = ROOT / "docs"
SITE_DATA = PAGES / "site_data.json"
SOLVER_JS = PAGES / "solver.js"


def _decode_u8_b64(text: str, vmax: float) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype=np.uint8).astype(np.float64) * (vmax / 255.0)


def _decode_mask_b64(text: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype=np.uint8)


def _kruskal_cp(edges: list[list[int]], weights: list[float], alpha: float) -> float:
    n_vertices = max(max(u, v) for u, v in edges)
    order = sorted(range(len(weights)), key=lambda i: (-weights[i], i))
    parent = list(range(n_vertices))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    mask = [False] * len(weights)
    chosen = 0
    for idx in order:
        u, v = edges[idx][0] - 1, edges[idx][1] - 1
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        parent[rv] = ru
        mask[idx] = True
        chosen += 1
        if chosen == n_vertices - 1:
            break
    return sum((1.0 - weights[i]) ** 2 if mask[i] else alpha * weights[i] ** 2 for i in range(len(weights)))


def _betti(img_u8: np.ndarray, threshold: int, mode: str = "T") -> tuple[int, int]:
    binary = img_u8 >= threshold
    if not np.any(binary):
        return (0, 0)
    fg = ndimage.generate_binary_structure(2, 1 if mode == "V" else 2)
    bg = ndimage.generate_binary_structure(2, 2 if mode == "V" else 1)
    _, b0 = ndimage.label(binary, structure=fg)
    padded = np.pad(~binary, 1, constant_values=True)
    _, bg_count = ndimage.label(padded, structure=bg)
    return (int(b0), int(bg_count - 1))


def test_site_data_hangul_invariants() -> None:
    payload = json.loads(SITE_DATA.read_text(encoding="utf-8"))

    clean = payload["hangul_clean"]
    r_c, c_c = clean["shape"]
    assert (r_c, c_c) == (32, 32)
    assert clean["mode"] == "V"
    assert clean["n_samples"] == 6
    assert clean["n_components"] == 5
    assert len(clean["sample_labels"]) == 6
    assert len(clean["atom_labels"]) == 5
    assert clean["targets"] == [[1, 0]] * 5
    X_clean = _decode_u8_b64(clean["X_b64"], clean["X_max"]).reshape(6, r_c * c_c)
    atoms_clean = _decode_u8_b64(clean["atoms_b64"], 1.0).reshape(5, r_c * c_c)
    w_gt = np.zeros((6, 5), dtype=np.float64)
    for i in range(6):
        w_gt[i, i % 3] = 1.0
        w_gt[i, 3 if i < 3 else 4] = 1.0
    assert np.max(np.abs(X_clean - w_gt @ atoms_clean)) == 0.0
    clean_methods = {m["key"]: m for m in clean["methods"]}
    assert {"nmf", "topnmf"} <= set(clean_methods)
    assert clean_methods["nmf"]["recovery"] < 0.85
    assert all(b >= 2 for b in clean_methods["nmf"]["betti0"])
    assert clean_methods["topnmf"]["recovery"] > 0.99
    assert clean_methods["topnmf"]["betti0"] == [1, 1, 1, 1, 1]

    occ = payload["hangul_occluded"]
    r_o, c_o = occ["shape"]
    assert (r_o, c_o) == (32, 32)
    assert occ["mode"] == "T"
    assert occ["n_samples"] == 24
    assert occ["n_components"] == 5
    assert occ["targets"] == [[1, 1], [1, 1], [1, 0], [1, 0], [1, 0]]
    assert occ["h1_targets"] == [1.0, 1.0, 0.0, 0.0, 0.0]
    X_occ = _decode_u8_b64(occ["X_b64"], occ["X_max"]).reshape(24, r_o * c_o)
    X_occ_clean = _decode_u8_b64(occ["X_clean_b64"], occ["X_max"]).reshape(24, r_o * c_o)
    atoms_occ = _decode_u8_b64(occ["atoms_b64"], 1.0).reshape(5, r_o * c_o)
    perm_mask = _decode_mask_b64(occ["permanent_mask_b64"]).reshape(r_o, c_o)
    frame_drop = _decode_mask_b64(occ["frame_drop_b64"]).reshape(24, r_o * c_o)
    assert X_occ.shape == (24, 1024)
    assert X_occ_clean.shape == (24, 1024)
    assert frame_drop.shape == (24, 1024)
    assert np.all(perm_mask[16, :] == 0)
    assert int(perm_mask.sum()) == 32 * 31
    ref_betti = [_betti((atoms_occ[k].reshape(r_o, c_o) * 255).astype(np.uint8), 115, mode="T") for k in range(5)]
    assert ref_betti == [(1, 1), (1, 1), (1, 0), (1, 0), (1, 0)]


def test_site_data_cliques_invariants() -> None:
    data = json.loads(SITE_DATA.read_text(encoding="utf-8"))["cliques"]
    edges = data["edges"]
    alpha = float(data["alpha"])
    assert len(data["vertices"]) == 9
    assert len(edges) == 36
    assert len(data["observed"]) == 3
    assert len(data["ground_truth"]) == 3
    assert len(data["labels"]) == 3
    fits = {f["weight"]: f for f in data["fits"]}
    assert 0.01 in fits

    for fit in data["fits"]:
        recomputed = [_kruskal_cp(edges, row, alpha) for row in fit["components"]]
        assert abs(float(np.mean(recomputed)) - fit["clique_score"]) < 1e-3

    assert fits[0.01]["recovery"] > 0.999
    assert fits[0.01]["rmse"] < 1e-2


def test_site_data_rings_betti_and_h1_consistency() -> None:
    data = json.loads(SITE_DATA.read_text(encoding="utf-8"))["rings"]
    shape = tuple(data["shape"])
    targets = [tuple(t) for t in data["targets"]]
    assert shape == (20, 20)
    assert data["n_samples"] == 36
    assert data["n_components"] == 4
    assert data["mode"] == "T"
    assert len(_decode_u8_b64(data["X_b64"], data["X_max"])) == 36 * 400
    assert len(_decode_u8_b64(data["atoms_b64"], 1.0)) == 4 * 400
    assert len(_decode_mask_b64(data["permanent_mask_b64"])) == 400
    assert len(_decode_mask_b64(data["frame_drop_b64"])) == 36 * 400
    assert len(data["sample_frame"]) == 400
    assert len(data["sample_mask"]) == 400

    methods = {m["key"]: m for m in data["methods"]}
    assert {"nmf", "topnmf"} <= set(methods)

    for method in data["methods"]:
        for idx, (img_flat, pairs) in enumerate(zip(method["images"], method["h1"])):
            img = np.array(img_flat, dtype=np.uint8).reshape(shape)
            for t in (102, 128):
                b0, b1 = _betti(img, t, mode="T")
                alive_h1 = sum(1 for b, d in pairs if d < t <= b)
                assert b1 == alive_h1, f"{method['key']} atom {idx} at t={t}: beta1={b1} != h1={alive_h1}"
                if method["key"] == "topnmf":
                    assert (b0, b1) == targets[idx], f"{method['key']} atom {idx} at t={t}: {(b0, b1)} != {targets[idx]}"


def test_site_data_signals_invariants() -> None:
    data = json.loads(SITE_DATA.read_text(encoding="utf-8"))["signals"]
    assert data["n_samples"] == 6
    assert data["n_features"] == 64
    assert data["n_components"] == 3
    assert data["embedding_dimension"] == 5
    assert data["delay"] == 6
    assert data["atom_labels"] == ["Cosine", "Triangle", "Ramp"]
    assert data["targets"] == [1.0, 1.0, 0.0]
    X = np.asarray(data["X"], dtype=np.float64)
    atoms = np.asarray(data["atoms"], dtype=np.float64)
    assert X.shape == (6, 64)
    assert atoms.shape == (3, 64)
    assert np.allclose(atoms.max(axis=1), 1.0, atol=1e-3)
    assert np.all(X >= 0.0) and np.all(atoms >= 0.0)


def test_solver_js_parity_and_convergence() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")

    import torch
    from TopNMF import (
        CliqueRegularizer,
        CubicalComplex,
        GudhiVietorisRipsComplex,
        SlidingWindowFiltration,
        diagram_in_dimension,
        periodicity_from_diagram,
    )

    payload = json.loads(SITE_DATA.read_text(encoding="utf-8"))
    rng = np.random.default_rng(123)
    grid = rng.uniform(0.0, 1.0, size=(12, 12)).astype(np.float64)
    py_ph: dict[str, dict[str, list[list[float]]]] = {}
    for mode in ("V", "T"):
        cub = CubicalComplex(superlevel=True, mode=mode)
        with torch.no_grad():
            diags = cub(torch.tensor(grid, dtype=torch.float32))
        d0 = diagram_in_dimension(diags, 0, finite_only=True)
        d1 = diagram_in_dimension(diags, 1, finite_only=True)
        p0 = sorted([[float(b), float(d)] for b, d in d0.tolist()], key=lambda p: (-(p[0] - p[1]), -p[0], p[1])) if d0 is not None else []
        p1 = sorted([[float(b), float(d)] for b, d in d1.tolist()], key=lambda p: (-(p[0] - p[1]), -p[0], p[1])) if d1 is not None else []
        py_ph[mode] = {"h0": p0, "h1": p1}

    cl = payload["cliques"]
    edges = [(int(u), int(v)) for u, v in cl["edges"]]
    clique_row = np.asarray(cl["observed"][0], dtype=np.float64)
    creg = CliqueRegularizer(edges, alpha=float(cl["alpha"]), weight=1.0, reduction="mean")
    with torch.no_grad():
        py_cp = -float(creg.penalty(torch.zeros((1, 1)), torch.tensor(clique_row[None, :], dtype=torch.float32)).item())

    sg = payload["signals"]
    sig_row = np.asarray(sg["atoms"][0], dtype=np.float64)
    filt = SlidingWindowFiltration(
        embedding_dimension=int(sg["embedding_dimension"]),
        delay=int(sg["delay"]),
        backend=GudhiVietorisRipsComplex(dim=1, min_dim=1),
    )
    with torch.no_grad():
        sig_diags = filt(torch.tensor(sig_row, dtype=torch.float32))
        py_pers = float(periodicity_from_diagram(diagram_in_dimension(sig_diags, 1, finite_only=True)).item())

    script = r"""
const fs = require("fs");
const S = require(process.argv[1]);
const data = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const inp = JSON.parse(fs.readFileSync(0, "utf8"));

const ph = {};
for (const mode of ["V", "T"]) {
  const r = S.planarSuperlevelPH(Float64Array.from(inp.grid), 0, 12, 12, mode);
  ph[mode] = {
    h0: r.h0.map(p => [p.b, p.d]),
    h1: r.h1.map(p => [p.b, p.d]),
  };
}

const edges0 = data.cliques.edges.map(([u, v]) => [u - 1, v - 1]);
const Hcl = Float64Array.from(inp.cliqueRow);
const gcl = new Float64Array(Hcl.length);
const cp = S.accumulateCliqueGrad(Hcl, gcl, 1, edges0, data.cliques.vertices.length, data.cliques.alpha, 1.0);

const sg = data.signals;
const cloud = S.delayPointCloud(Float64Array.from(inp.sigRow), 0, sg.n_features, sg.embedding_dimension, sg.delay);
const best = S.computeRipsH1TopPairing(cloud.pts, cloud.nPts, cloud.dim);
const pers = best ? (best.d - best.b) / Math.sqrt(3) : 0;

const hc = data.hangul_clean;
const sess = new S.DualSession({
  task: "hangul_h0",
  n: hc.n_samples,
  d: hc.shape[0] * hc.shape[1],
  k: hc.n_components,
  R: hc.shape[0],
  C: hc.shape[1],
  mode: hc.mode,
  X: S.decodeU8B64(hc.X_b64, hc.X_max),
  XClean: S.decodeU8B64(hc.X_b64, hc.X_max),
  mask: null,
  ref: S.decodeU8B64(hc.atoms_b64, 1.0),
  weight: 0.08,
  lr: 0.012,
  init: "nndsvda",
  seed: 0,
  constraint: "unit_max",
  threshold: 0.35,
});
const snap = sess.step(600);

const ho = data.hangul_occluded;
const hoFull = S.decodeU8B64(ho.X_b64, ho.X_max);
const hoClean = S.decodeU8B64(ho.X_clean_b64, ho.X_max);
const hoPm = S.decodeMaskB64(ho.permanent_mask_b64);
const hoFd = S.decodeMaskB64(ho.frame_drop_b64);
const hoMask = new Uint8Array(ho.n_samples * 1024);
const hoUse = new Float64Array(hoFull.length);
for (let i = 0; i < ho.n_samples; i++) {
  for (let j = 0; j < 1024; j++) {
    const m = hoPm[j] & hoFd[i * 1024 + j];
    hoMask[i * 1024 + j] = m;
    hoUse[i * 1024 + j] = m ? hoFull[i * 1024 + j] : 0;
  }
}
const sessOcc = new S.DualSession({
  task: "h1_target", n: ho.n_samples, d: 1024, k: 5, R: 32, C: 32, mode: "T",
  X: hoUse, XClean: hoClean, mask: hoMask, ref: S.decodeU8B64(ho.atoms_b64, 1.0),
  h1Targets: ho.h1_targets, weight: 0.10, tvWeight: 0.001, baseTvWeight: 0.001,
  baseMatchesTv: true, weightScale: "data", lr: 0.014, startIter: 60, rampIter: 80,
  init: "nndsvdar", seed: 0, constraint: "unit_max", threshold: 0.40,
});
const snapOcc = sessOcc.step(650);

process.stdout.write(JSON.stringify({
  ph,
  cpScore: cp.score,
  pers,
  hangulTopRec: snap.top.recovery,
  hangulBaseRec: snap.base.recovery,
  hangulTopBetti: snap.top.bettis,
  occTopRec: snapOcc.top.recovery,
  occTopBetti: snapOcc.top.bettis,
  occBaseBetti: snapOcc.base.bettis,
}));
"""
    proc = subprocess.run(
        [node, "-e", script, str(SOLVER_JS), str(SITE_DATA)],
        input=json.dumps({"grid": grid.ravel().tolist(), "cliqueRow": clique_row.tolist(), "sigRow": sig_row.tolist()}),
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    out = json.loads(proc.stdout)

    for mode in ("V", "T"):
        for dim in ("h0", "h1"):
            js_pairs = np.asarray(out["ph"][mode][dim], dtype=np.float64)
            py_pairs = np.asarray(py_ph[mode][dim], dtype=np.float64)
            assert js_pairs.shape == py_pairs.shape, f"PH shape mismatch ({mode} {dim}): {js_pairs.shape} != {py_pairs.shape}"
            if js_pairs.size:
                assert np.allclose(js_pairs, py_pairs, atol=1e-5)

    assert abs(float(out["cpScore"]) - py_cp) < 1e-5
    assert abs(float(out["pers"]) - py_pers) < 1e-5
    assert float(out["hangulTopRec"]) > 0.99
    assert float(out["hangulBaseRec"]) < 0.85
    assert out["hangulTopBetti"] == [[1, 0]] * 5
    occ_targets = [[1, 1], [1, 1], [1, 0], [1, 0], [1, 0]]
    assert float(out["occTopRec"]) > 0.97
    assert out["occTopBetti"] == occ_targets
    assert sum(1 for b, t in zip(out["occBaseBetti"], occ_targets) if b == t) <= 2


def test_solver_js_gradients_and_masked_edge_cases() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")

    script = r"""
const fs = require("fs");
const S = require(process.argv[1]);
const data = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const eps = 1e-6;

// 1. TV central difference (2x4x4 grid, random weights)
const k = 2, R = 4, C = 4, d = R * C;
const Htv = Float64Array.from({ length: k * d }, (_, i) => 0.1 + 0.8 * Math.abs(Math.sin(i * 1.37)));
const gTv = new Float64Array(k * d);
S.accumulateTVGrad(Htv, gTv, k, R, C, 1.0);
let tvMaxErr = 0;
for (let idx = 0; idx < Htv.length; idx++) {
  const Hp = Float64Array.from(Htv); Hp[idx] += eps;
  const Hm = Float64Array.from(Htv); Hm[idx] -= eps;
  const g0 = new Float64Array(k * d);
  const vp = S.accumulateTVGrad(Hp, g0, k, R, C, 1.0);
  const vm = S.accumulateTVGrad(Hm, g0, k, R, C, 1.0);
  tvMaxErr = Math.max(tvMaxErr, Math.abs(gTv[idx] - (vp - vm) / (2 * eps)));
}

// 2. Clique central difference on alpha=1.25 (strictly distinct weights, away from MST ties)
const edges0 = data.cliques.edges.map(([u, v]) => [u - 1, v - 1]);
const Hcl = Float64Array.from(data.cliques.observed[0], (v, i) => 0.1 + 0.7 * v + 0.0021 * (i + 1));
const gCl = new Float64Array(Hcl.length);
S.accumulateCliqueGrad(Hcl, gCl, 1, edges0, data.cliques.vertices.length, 1.25, 1.0);
let clMaxErr = 0;
for (let idx = 0; idx < Hcl.length; idx++) {
  const Hp = Float64Array.from(Hcl); Hp[idx] += eps;
  const Hm = Float64Array.from(Hcl); Hm[idx] -= eps;
  const g0 = new Float64Array(Hcl.length);
  const vp = S.accumulateCliqueGrad(Hp, g0, 1, edges0, data.cliques.vertices.length, 1.25, 1.0).penalty;
  const vm = S.accumulateCliqueGrad(Hm, g0, 1, edges0, data.cliques.vertices.length, 1.25, 1.0).penalty;
  clMaxErr = Math.max(clMaxErr, Math.abs(gCl[idx] - (vp - vm) / (2 * eps)));
}

// 3. Periodicity Rips H1 central difference on 6 interior samples of Cosine atom
const sg = data.signals;
const Hsg = Float64Array.from(sg.atoms.flat(), (v, i) => 0.05 + 0.85 * v + 0.001 * Math.sin(i * 0.7));
const gSg = new Float64Array(Hsg.length);
S.accumulatePeriodicityGrad(Hsg, gSg, 3, sg.n_features, sg.embedding_dimension, sg.delay, sg.targets, 1.0, [null, null, null], false);
let sgMaxErr = 0;
for (const idx of [5, 12, 23, 31, 44, 52]) {
  const Hp = Float64Array.from(Hsg); Hp[idx] += eps;
  const Hm = Float64Array.from(Hsg); Hm[idx] -= eps;
  const g0 = new Float64Array(Hsg.length);
  const vp = S.accumulatePeriodicityGrad(Hp, g0, 3, sg.n_features, sg.embedding_dimension, sg.delay, sg.targets, 1.0, [null, null, null], false).penalty;
  const vm = S.accumulatePeriodicityGrad(Hm, g0, 3, sg.n_features, sg.embedding_dimension, sg.delay, sg.targets, 1.0, [null, null, null], false).penalty;
  sgMaxErr = Math.max(sgMaxErr, Math.abs(gSg[idx] - (vp - vm) / (2 * eps)));
}

// 4. Masked data-scaled session: unobsRmse is NaN when all pixels observed, finite when masked
const rg = data.rings;
const Xrg = S.decodeU8B64(rg.X_b64, rg.X_max);
const refRg = S.decodeU8B64(rg.atoms_b64, 1.0);
const allObs = new Uint8Array(rg.n_samples * 400).fill(1);
const sClear = new S.DualSession({
  task: "h1_target", n: rg.n_samples, d: 400, k: 4, R: 20, C: 20, mode: "T",
  X: Xrg, XClean: Xrg, mask: allObs, ref: refRg, h1Targets: rg.h1_targets,
  weight: 0.12, tvWeight: 0.003, baseTvWeight: 0.003, baseMatchesTv: true,
  weightScale: "data", lr: 0.015, startIter: 50, rampIter: 60, init: "nndsvdar", seed: 0,
  constraint: "unit_max", threshold: 0.4,
});
const snapClear = sClear.snapshot();

const perm = S.decodeMaskB64(rg.permanent_mask_b64);
const fd = S.decodeMaskB64(rg.frame_drop_b64);
const mMasked = new Uint8Array(rg.n_samples * 400);
for (let i = 0; i < rg.n_samples; i++) for (let j = 0; j < 400; j++) mMasked[i * 400 + j] = perm[j] & fd[i * 400 + j];
const sMasked = new S.DualSession({
  task: "h1_target", n: rg.n_samples, d: 400, k: 4, R: 20, C: 20, mode: "T",
  X: Xrg, XClean: Xrg, mask: mMasked, ref: refRg, h1Targets: rg.h1_targets,
  weight: 0.12, tvWeight: 0.003, baseTvWeight: 0.003, baseMatchesTv: true,
  weightScale: "data", lr: 0.015, startIter: 0, rampIter: 0, init: "nndsvdar", seed: 0,
  constraint: "unit_max", threshold: 0.4,
});
const snapMasked = sMasked.step(2);

process.stdout.write(JSON.stringify({
  tvMaxErr,
  clMaxErr,
  sgMaxErr,
  clearUnobsIsNaN: Number.isNaN(snapClear.top.unobsRmse),
  maskedUnobsFinite: Number.isFinite(snapMasked.top.unobsRmse),
  hasSeparatePenalties: typeof snapMasked.top.tvPenalty === "number" && typeof snapMasked.top.topoPenalty === "number",
}));
"""
    proc = subprocess.run(
        [node, "-e", script, str(SOLVER_JS), str(SITE_DATA)],
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["tvMaxErr"] < 1e-6, f"TV gradient error: {out['tvMaxErr']}"
    assert out["clMaxErr"] < 1e-6, f"Clique gradient error: {out['clMaxErr']}"
    assert out["sgMaxErr"] < 1e-4, f"Periodicity gradient error: {out['sgMaxErr']}"
    assert out["clearUnobsIsNaN"] is True
    assert out["maskedUnobsFinite"] is True
    assert out["hasSeparatePenalties"] is True


def test_site_js_smoke_no_menu_crash() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")

    script = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[1], "utf8");
let modalOpened = false;
const listeners = {};
const resultsEl = { replaceChildren() {}, append() {}, textContent: "", scrollTop: 0 };
const searchBtn = { addEventListener(ev, fn) { listeners["btn:" + ev] = fn; } };
const queryEl = { value: "", addEventListener() {}, select() {} };
const searchPanel = {
  open: false,
  showModal() { modalOpened = true; this.open = true; },
  close() { this.open = false; },
  querySelector(s) { return s === ".results" ? resultsEl : null; },
  addEventListener() {},
};
const sandbox = {
  console,
  matchMedia: () => ({ matches: false, addEventListener() {} }),
  document: {
    documentElement: { classList: { add() {} } },
    head: { append() {} },
    activeElement: null,
    querySelector(s) {
      if (s === ".search-panel") return searchPanel;
      if (s === "#query") return queryEl;
      if (s === ".search-button") return searchBtn;
      return null;
    },
    querySelectorAll() { return []; },
    addEventListener(ev, fn) { listeners["doc:" + ev] = fn; },
    createElement() { return { src: "", onload: null, onerror: null }; },
  },
  window: { manualIndex: null },
};
vm.runInNewContext(src, sandbox, { filename: "site.js" });
if (!listeners["btn:click"]) throw new Error("search button listener not registered");
listeners["btn:click"]();
if (!modalOpened) throw new Error("showModal was not called");
process.stdout.write("OK");
"""
    proc = subprocess.run(
        [node, "-e", script, str(PAGES / "site.js")],
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    assert proc.stdout == "OK"


def test_docs_svgs_match_generator() -> None:
    sys.path.insert(0, str(PAGES))
    try:
        import figure
    finally:
        sys.path.pop(0)
    for name, expected in figure.diagrams().items():
        actual = (DOCS / "images" / name).read_text(encoding="utf-8")
        assert actual == expected, f"docs/images/{name} is out of date"


@pytest.mark.parametrize(
    "pattern",
    [
        r"\bVersion\s+2\b",
        r"\bversion-2\b",
        r"Previous PerS",
        r"archived run",
        r"/opt/homebrew/",
        r"\bStudio\b",
        r"\bExplorer\b",
        r"\bArena\b",
        r"\bToolkit\b",
    ],
)
def test_no_banned_terms_in_public_docs_and_pages(pattern: str) -> None:
    targets = [ROOT / "README.md", *sorted(DOCS.glob("*.md"))]
    targets.extend(
        p for p in sorted(PAGES.iterdir())
        if p.is_file() and p.suffix in {".html", ".md", ".css", ".js", ".py"} and p.name != "site_data.json"
    )
    regex = re.compile(pattern)
    hits = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        if regex.search(text):
            hits.append(str(path.relative_to(ROOT)))
    assert not hits, f"Banned pattern {pattern!r} found in: {hits}"


def test_documented_python_snippets_execute() -> None:
    md_it = pytest.importorskip("markdown_it")
    import torch
    from TopNMF import (
        CubicalComplex,
        DirectFiltration,
        L1Regularizer,
        OptimizationConfig,
        PersistenceRegularizer,
        TopologicalNMF,
        total_squared_persistence,
    )

    md = md_it.MarkdownIt("commonmark")
    rng = np.random.default_rng(0)
    t = np.linspace(0, 2 * np.pi, 64)
    x_1d = (
        np.vstack(
            [
                0.5 * (1 + np.cos(3 * t)),
                0.5 * (1 + np.sin(4 * t)),
                np.linspace(0, 1, 64),
                0.5 * (1 + np.cos(3 * t)) + 0.3 * np.linspace(0, 1, 64),
                0.5 * (1 + np.cos(2 * t)),
                0.5 * (1 + np.sin(3 * t)),
                np.linspace(1, 0, 64),
                0.4 * (1 + np.cos(4 * t)) + 0.2 * np.linspace(0, 1, 64),
            ]
        ).astype(np.float32)
        + 0.01
    )
    x_grid32 = rng.uniform(0.05, 1.0, size=(8, 32 * 32)).astype(np.float32)
    x_grid64 = rng.uniform(0.05, 1.0, size=(8, 64 * 64)).astype(np.float32)
    images = rng.uniform(0.05, 1.0, size=(6, 32, 32)).astype(np.float32)
    x_obs = rng.uniform(0.05, 1.0, size=(8, 32 * 32)).astype(np.float32)
    obs_mask = (rng.random(x_obs.shape) > 0.2).astype(np.float32)
    x_obs *= obs_mask
    edge_list = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (2, 4)]
    edge_weight_samples = rng.uniform(0.05, 1.0, size=(6, len(edge_list))).astype(np.float32)
    weights = torch.tensor([0.9, 0.85, 0.8, 0.1, 0.2, 0.15], dtype=torch.float32)

    for md_file in [ROOT / "README.md", *sorted(DOCS.glob("*.md"))]:
        tokens = md.parse(md_file.read_text(encoding="utf-8"))
        blocks = [tok.content for tok in tokens if tok.type == "fence" and tok.info == "python"]
        for bi, code in enumerate(blocks):
            fast = (
                code.replace("max_iter=1000", "max_iter=5")
                .replace("patience=0", "max_iter=5, patience=0")
                .replace("start_iteration=100", "start_iteration=1")
                .replace("start_iteration=80", "start_iteration=1")
                .replace("ramp_iterations=100", "ramp_iterations=2")
                .replace("n_starts=6", "n_starts=2")
                .replace("seeds=[0, 1, 2, 3, 4]", "seeds=[0]")
                .replace("ranks=[2, 3, 4, 5, 6]", "ranks=[2, 3]")
            )
            if "recorder.save(" in fast:
                kept = []
                for line in fast.splitlines():
                    if line.strip().startswith("recorder.save("):
                        break
                    kept.append(line)
                fast = "\n".join(kept)

            if md_file.name in ("periodicity.md", "selection.md"):
                x_val = x_1d
            elif md_file.name == "experiments.md":
                x_val = x_grid64
            else:
                x_val = x_grid32

            ns = {
                "X": x_val.copy(),
                "X_train": x_grid32[:6].copy(),
                "X_test": x_grid32[6:].copy(),
                "X_obs": x_obs.copy(),
                "obs_mask": obs_mask.copy(),
                "images": images.copy(),
                "edge_list": list(edge_list),
                "edge_weight_samples": edge_weight_samples.copy(),
                "weights": weights.clone(),
                "make_regularizer": lambda: L1Regularizer(weight=1e-3, factor="components"),
                "model": TopologicalNMF(
                    5 if md_file.name == "experiments.md" else 4,
                    regularizers=[
                        PersistenceRegularizer(
                            DirectFiltration(
                                CubicalComplex(superlevel=True, mode="V"),
                                shape=(64, 64) if md_file.name == "experiments.md" else (32, 32),
                            ),
                            lambda d: total_squared_persistence(d, (0,)),
                            weight=1e-2,
                        )
                    ],
                    optimization=OptimizationConfig(max_iter=5),
                    random_state=0,
                ),
            }
            exec(compile(fast, f"{md_file.name}#block{bi}", "exec"), ns)
