"""Generate compact datasets for the real-time TopNMF web app and README SVGs.

Run from the repository root with TopNMF installed:

    python -X utf8 pages/data.py

Writes ``pages/site_data.json`` containing:
- ``hangul_clean``: six 32x32 binary Hangul syllables (가, 다, 라, 갸, 댜, 랴)
  and their exact 5-jamo reference basis (ㄱ, ㄷ, ㄹ, ㅏ, ㅑ).
- ``hangul_occluded``: six 32x32 looped Hangul syllables (아, 마, 가, 야, 먀, 갸)
  with 18 noisy exposures, a permanent horizontal dead row (row 16), and the
  5-jamo reference basis (ㅇ, ㅁ with beta=(1,1); ㄱ, ㅏ, ㅑ with beta=(1,0)).
- ``rings``: 20x20 ring/disc dataset (4 reference atoms, 36 noisy frames,
  default 52-pixel cross mask, plus precomputed summary snapshots for
  ``pages/figure.py``).
- ``cliques``: 9-vertex overlapping clique mixtures, ground-truth cliques, and
  precomputed weight-sweep snapshots for ``pages/figure.py``.
- ``signals``: 64-sample noisy 3-component periodic/non-periodic mixtures
  (Cosine, Triangle, Ramp) and normalized reference atoms.
"""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from TopNMF import (
    CallableRegularizer,
    CliqueRegularizer,
    CubicalComplex,
    DirectFiltration,
    OptimizationConfig,
    PersistenceRegularizer,
    TopologicalNMF,
    TotalVariationRegularizer,
    atom_recovery_score,
    clique_quality_score,
    diagram_in_dimension,
    generate_edge_weighted_graph,
    normalize_rows,
    reconstruction_rmse,
    solve_coefficients_nnls,
    total_squared_persistence,
)

ROOT = Path(__file__).resolve().parents[1]
FONT_PATH = ROOT / "notebook" / "NanumGothicCoding-Regular.ttf"
OUTPUT_DIR = ROOT / "notebook" / "output"
TARGET_JSON = Path(__file__).resolve().parent / "site_data.json"


def _u8_b64(arr: np.ndarray, vmax: float = 1.0) -> str:
    """Quantize a non-negative array onto [0, 255] uint8 and base64-encode."""
    scale = vmax if vmax > 0 else 1.0
    q = np.rint(np.clip(arr / scale, 0.0, 1.0) * 255.0).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def _bits_b64(mask: np.ndarray) -> str:
    """Pack a 0/1 mask array row-major as uint8 base64."""
    q = (np.asarray(mask) > 0).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def _match_rows(reference: np.ndarray, learned: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Align learned basis rows to reference rows by maximum cosine similarity."""
    ref_n = normalize_rows(np.asarray(reference, dtype=float))
    hat_n = normalize_rows(np.asarray(learned, dtype=float))
    ref_u = np.linalg.norm(ref_n, axis=1, keepdims=True)
    hat_u = np.linalg.norm(hat_n, axis=1, keepdims=True)
    cos = (ref_n @ hat_n.T) / (ref_u * hat_u.T + 1e-12)
    _, col_ind = linear_sum_assignment(-cos)
    return [int(i) for i in col_ind], hat_n[col_ind]


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _render_syllables(
    labels: tuple[str, ...],
    size: int = 32,
    font_size: int = 24,
    split_col: int = 21,
) -> tuple[np.ndarray, np.ndarray]:
    """Render 6 Hangul syllables into binary images and extract 5 exact jamo."""
    if not FONT_PATH.is_file():
        raise FileNotFoundError(f"Required local font not found: {FONT_PATH}")
    font = ImageFont.truetype(str(FONT_PATH), font_size)
    imgs = []
    for lab in labels:
        canvas = Image.new("L", (size, size), color=0)
        draw = ImageDraw.Draw(canvas)
        box = draw.textbbox((0, 0), lab, font=font)
        w, h = box[2] - box[0], box[3] - box[1]
        draw.text(((size - w) / 2, (size - h) / 2), lab, fill=255, font=font)
        imgs.append((np.asarray(canvas, dtype=np.float32) / 255.0 > 0.5).astype(np.float32))
    arr = np.stack(imgs)
    left = arr.copy()
    left[:, :, split_col:] = 0.0
    right = arr.copy()
    right[:, :, :split_col] = 0.0
    atoms = np.stack([left[0], left[1], left[2], right[0], right[3]])
    w_gt = np.zeros((6, 5), dtype=np.float32)
    for i in range(6):
        w_gt[i, i % 3] = 1.0
        w_gt[i, 3 if i < 3 else 4] = 1.0
    err = float(np.abs(arr.reshape(6, -1) - w_gt @ atoms.reshape(5, -1)).max())
    assert err == 0.0, f"Exact jamo decomposition failed for {labels}: max diff = {err}"
    return arr, atoms


def _betti_u8(img_u8: np.ndarray, threshold: int, mode: str = "T") -> tuple[int, int]:
    binary = img_u8 >= threshold
    if not np.any(binary):
        return (0, 0)
    fg = ndimage.generate_binary_structure(2, 1 if mode == "V" else 2)
    bg = ndimage.generate_binary_structure(2, 2 if mode == "V" else 1)
    _, b0 = ndimage.label(binary, structure=fg)
    padded = np.pad(~binary, 1, constant_values=True)
    _, bg_count = ndimage.label(padded, structure=bg)
    return (int(b0), int(bg_count - 1))


def build_hangul_clean() -> dict[str, object]:
    """Six 32x32 binary Hangul syllables (가, 다, 라, 갸, 댜, 랴) -> 5 jamo."""
    labels = ("가", "다", "라", "갸", "댜", "랴")
    arr, atoms = _render_syllables(labels, size=32, font_size=24, split_col=21)
    X_flat = arr.reshape(6, -1)
    atoms_flat = atoms.reshape(5, -1)
    filt = DirectFiltration(
        CubicalComplex(superlevel=True, mode="V", max_dimension=0),
        shape=(32, 32),
    )
    reg = PersistenceRegularizer(
        filt,
        lambda d: total_squared_persistence(d, (0,)),
        weight=0.08,
        reduction="mean",
    )
    cfg = OptimizationConfig(max_iter=800, learning_rate=0.012, init="nndsvda", patience=0)
    methods_out = []
    for key, label, regs in [
        ("nmf", "Plain NMF", []),
        ("topnmf", "TopNMF (H₀)", [reg]),
    ]:
        model = TopologicalNMF(5, regularizers=regs, optimization=cfg, random_state=0).fit(X_flat)
        _, matched = _match_rows(atoms_flat, model.components_)
        w_nnls = solve_coefficients_nnls(X_flat, matched)
        rmse = float(reconstruction_rmse(X_flat, w_nnls, matched))
        rec = float(atom_recovery_score(atoms_flat, matched))
        imgs = [_quantize_u8(r) for r in matched]
        b0_list = [int(_betti_u8(im.reshape(32, 32), 90, mode="V")[0]) for im in imgs]
        methods_out.append(
            {
                "key": key,
                "label": label,
                "recovery": round(rec, 4),
                "rmse": round(rmse, 4),
                "betti0": b0_list,
                "images": [im.tolist() for im in imgs],
            }
        )
    return {
        "shape": [32, 32],
        "n_samples": 6,
        "n_components": 5,
        "sample_labels": list(labels),
        "atom_labels": ["ㄱ (g)", "ㄷ (d)", "ㄹ (l)", "ㅏ (a)", "ㅑ (ya)"],
        "targets": [[1, 0], [1, 0], [1, 0], [1, 0], [1, 0]],
        "mode": "V",
        "X_max": 1.0,
        "X_b64": _u8_b64(X_flat, 1.0),
        "atoms_b64": _u8_b64(atoms_flat, 1.0),
        "methods": methods_out,
    }


def build_hangul_occluded() -> dict[str, object]:
    """Looped Hangul syllables (아, 마, 가, 야, 먀, 갸) with unobserved row 16."""
    labels = ("아", "마", "가", "야", "먀", "갸")
    arr, atoms = _render_syllables(labels, size=32, font_size=24, split_col=19)
    shape = (32, 32)
    rng = np.random.default_rng(17)
    n_frames = 18
    W_true = np.zeros((n_frames, 5), dtype=np.float32)
    for i in range(n_frames):
        c_idx = i % 3
        v_idx = 3 if (i // 3) % 2 == 0 else 4
        if i < 6:
            W_true[i, c_idx] = 1.0
            W_true[i, v_idx] = 1.0
        else:
            W_true[i, c_idx] = float(rng.uniform(0.55, 1.0))
            W_true[i, v_idx] = float(rng.uniform(0.55, 1.0))
    X_clean = W_true @ atoms.reshape(5, -1)
    X_noisy = np.clip(X_clean + rng.normal(0.0, 0.02, size=X_clean.shape), 0.0, 1.0)
    x_max = float(X_noisy.max())

    perm_mask = np.ones(shape, dtype=np.uint8)
    perm_mask[16, :] = 0
    frame_drop = (rng.random((n_frames, 32 * 32)) > 0.10).astype(np.uint8)

    ref_betti = [_betti_u8((atoms[k] * 255).astype(np.uint8), 115, mode="T") for k in range(5)]
    assert ref_betti == [(1, 1), (1, 1), (1, 0), (1, 0), (1, 0)], f"Unexpected Hangul Betti: {ref_betti}"

    return {
        "shape": [32, 32],
        "n_samples": n_frames,
        "n_components": 5,
        "sample_labels": [f"{labels[i % 6]} #{i + 1}" for i in range(n_frames)],
        "atom_labels": ["ㅇ (ng)", "ㅁ (m)", "ㄱ (g)", "ㅏ (a)", "ㅑ (ya)"],
        "targets": [[1, 1], [1, 1], [1, 0], [1, 0], [1, 0]],
        "h1_targets": [1.0, 1.0, 0.0, 0.0, 0.0],
        "mode": "T",
        "X_max": round(x_max, 5),
        "X_b64": _u8_b64(X_noisy, x_max),
        "atoms_b64": _u8_b64(atoms.reshape(5, -1), 1.0),
        "permanent_mask_b64": _bits_b64(perm_mask.ravel()),
        "frame_drop_b64": _bits_b64(frame_drop),
    }


def _make_h1_target_penalty(filtration: DirectFiltration, h1_targets: tuple[float, ...]):
    ordered_targets = tuple(sorted((float(v) for v in h1_targets), reverse=True))

    def penalty(_coefficients: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
        target_t = components.new_tensor(ordered_targets)
        h0_loss = components.new_zeros(())
        extra_h1_loss = components.new_zeros(())
        top_h1: list[torch.Tensor] = []
        for row in components:
            diagrams = filtration(row)
            h0_loss = h0_loss + total_squared_persistence(diagrams, (0,))
            d1 = diagram_in_dimension(diagrams, 1, finite_only=True)
            if d1 is None or d1.shape[0] == 0:
                top_h1.append(components.new_zeros(()))
            else:
                lifetimes = torch.sort((d1[:, 1] - d1[:, 0]).abs(), descending=True).values
                top_h1.append(lifetimes[0])
                if lifetimes.numel() > 1:
                    extra_h1_loss = extra_h1_loss + lifetimes[1:].square().sum()
        sorted_top = torch.sort(torch.stack(top_h1), descending=True).values
        target_loss = (sorted_top - target_t).square().sum()
        return (h0_loss + extra_h1_loss + target_loss) / components.shape[0]

    return penalty


def _quantize_u8(row: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(row, 0.0, 1.0) * 255.0).astype(np.uint8)


def _h1_pairs_u8(img_u8: np.ndarray, cubical: CubicalComplex) -> list[list[int]]:
    with torch.no_grad():
        diags = cubical(torch.tensor(img_u8, dtype=torch.float32))
        d1 = diagram_in_dimension(diags, 1, finite_only=True)
        if d1 is None or d1.shape[0] == 0:
            return []
        pairs = []
        for b, d in d1.tolist():
            bi, di = int(round(b)), int(round(d))
            if bi > di:
                pairs.append([bi, di])
        pairs.sort(key=lambda p: (-(p[0] - p[1]), -p[0], p[1]))
        return pairs


def build_rings() -> dict[str, object]:
    """20x20 rings & discs with editable detector mask + README SVG fields."""
    shape = (20, 20)
    h_grid, w_grid = shape
    yy, xx = np.mgrid[0:h_grid, 0:w_grid].astype(float)

    def make_ring(cy: float, cx: float, radius: float, sigma: float) -> np.ndarray:
        dist = np.hypot(yy - cy, xx - cx)
        values = np.exp(-0.5 * ((dist - radius) / sigma) ** 2)
        return (values / values.max()).ravel()

    def make_disc(cy: float, cx: float, radius: float, sigma: float) -> np.ndarray:
        dist = np.hypot(yy - cy, xx - cx)
        values = 1.0 / (1.0 + np.exp((dist - radius) / sigma))
        return (values / values.max()).ravel()

    rng = np.random.default_rng(42)
    true_rings = np.stack(
        [
            make_ring(7.2, 7.2, 4.6, 1.15),
            make_ring(12.6, 12.6, 4.6, 1.15),
            make_disc(6.5, 13.8, 3.1, 0.8),
            make_disc(13.8, 6.5, 3.1, 0.8),
        ],
        axis=0,
    )
    true_rings = normalize_rows(np.where(true_rings >= 0.02, true_rings, 0.0))

    # 90-frame dataset for exact README pipeline.svg parity with notebook Experiment 1
    n_frames_svg = 90
    gate = rng.binomial(1, 0.6, size=(n_frames_svg, 4))
    empty = gate.sum(axis=1) == 0
    if np.any(empty):
        gate[empty, rng.integers(0, 4, size=int(empty.sum()))] = 1
    W_true = rng.gamma(shape=1.5, scale=0.6, size=(n_frames_svg, 4)) * gate + 0.05
    X_clean = W_true @ true_rings
    X_noisy = np.clip(X_clean + rng.normal(0.0, 0.03, size=X_clean.shape), 0.0, None)

    pixel_observed = np.ones(shape, dtype=float)
    pixel_observed[9:11, 1:19] = 0.0
    pixel_observed[1:19, 9:10] = 0.0
    frame_drop_full = (rng.random((n_frames_svg, h_grid * w_grid)) > 0.15).astype(float)
    obs_mask_full = frame_drop_full * pixel_observed.ravel()[None, :]
    X_obs_full = X_noisy * obs_mask_full

    cubical = CubicalComplex(superlevel=True, mode="T")
    filtration = DirectFiltration(cubical, shape=shape)
    h1_penalty = _make_h1_target_penalty(filtration, (1.0, 1.0, 0.0, 0.0))
    cfg = OptimizationConfig.adaptive(
        max_iter=900,
        learning_rate=1.5e-2,
        init="nndsvdar",
        basis_constraint="unit_max",
        weight_scale="data",
        lr_schedule="cosine",
        patience=0,
    )

    methods_out = []
    for key, label, regs in [
        ("nmf", "Masked NMF", []),
        (
            "topnmf",
            "TV + persistence",
            [
                TotalVariationRegularizer(weight=0.003, shape=shape),
                CallableRegularizer(
                    h1_penalty,
                    weight=0.12,
                    name="h1_target",
                    factor="components",
                    scale_degree=0,
                    start_iteration=80,
                    ramp_iterations=100,
                ),
            ],
        ),
    ]:
        model = TopologicalNMF(4, regularizers=regs, optimization=cfg, random_state=0).fit(
            X_obs_full, mask=obs_mask_full
        )
        _, matched = _match_rows(true_rings, model.get_components())
        imgs = [_quantize_u8(r).tolist() for r in matched]
        h1 = [_h1_pairs_u8(_quantize_u8(r).reshape(shape), cubical) for r in matched]
        methods_out.append({"key": key, "label": label, "images": imgs, "h1": h1})

    # Export first 36 noisy frames for live browser optimization with editable mask
    n_live = 36
    X_live = X_noisy[:n_live]
    x_live_max = float(X_live.max())
    sample_frame = X_obs_full[0]
    sample_max = float(max(sample_frame.max(), 1e-12))
    sample_u8 = np.rint(np.clip(sample_frame / sample_max, 0.0, 1.0) * 255.0).astype(np.uint8)

    return {
        "shape": [h_grid, w_grid],
        "n_samples": n_live,
        "n_components": 4,
        "atom_labels": ["Ring 1", "Ring 2", "Disc 1", "Disc 2"],
        "targets": [[1, 1], [1, 1], [1, 0], [1, 0]],
        "h1_targets": [1.0, 1.0, 0.0, 0.0],
        "mode": "T",
        "X_max": round(x_live_max, 5),
        "X_b64": _u8_b64(X_live, x_live_max),
        "atoms_b64": _u8_b64(true_rings, 1.0),
        "permanent_mask": pixel_observed.astype(np.uint8).ravel().tolist(),
        "permanent_mask_b64": _bits_b64(pixel_observed.ravel()),
        "frame_drop_b64": _bits_b64(frame_drop_full[:n_live]),
        # Fields consumed by pages/figure.py for docs/images/pipeline*.svg
        "sample_frame": sample_u8.tolist(),
        "sample_mask": (obs_mask_full[0] > 0).astype(np.uint8).tolist(),
        "methods": methods_out,
    }


def build_cliques() -> dict[str, object]:
    """9-vertex overlapping clique mixtures + snapshot for README cliques.svg."""
    X_raw, edges = generate_edge_weighted_graph()
    X = X_raw / X_raw.max(axis=1, keepdims=True)
    edge_list = [(int(u), int(v)) for u, v in edges]
    vertices = sorted({v for e in edge_list for v in e})
    cliques = [{1, 2, 3, 4, 5}, {5, 6, 7}, {6, 7, 8, 9}]
    labels = ["{1, 2, 3, 4, 5}", "{5, 6, 7}", "{6, 7, 8, 9}"]

    gt = np.zeros((3, len(edge_list)), dtype=float)
    for ci, cset in enumerate(cliques):
        for ei, (u, v) in enumerate(edge_list):
            if u in cset and v in cset:
                gt[ci, ei] = 1.0

    # Fit w=0.01 once for README docs/images/cliques*.svg
    model = TopologicalNMF(
        n_components=3,
        regularizers=[CliqueRegularizer(edge_list, alpha=1.0, weight=0.01, reduction="mean")],
        optimization=OptimizationConfig(init="nndsvdar", max_iter=1000, patience=0),
        random_state=0,
    ).fit(X)
    _, H_matched = _match_rows(gt, model.components_)
    W_nnls = solve_coefficients_nnls(X, H_matched)
    rmse = float(reconstruction_rmse(X, W_nnls, H_matched))
    rec = float(atom_recovery_score(gt, H_matched))
    cq = float(clique_quality_score(H_matched, edge_list, alpha=1.0))

    return {
        "vertices": vertices,
        "edges": [[u, v] for u, v in edge_list],
        "alpha": 1.0,
        "labels": labels,
        "observed": [[round(float(v), 4) for v in row] for row in X],
        "ground_truth": [[int(v) for v in row] for row in gt],
        "fits": [
            {
                "weight": 0.01,
                "rmse": float(f"{rmse:.6g}"),
                "recovery": round(rec, 6),
                "clique_score": round(cq, 4),
                "components": [[round(float(v), 4) for v in row] for row in H_matched],
            }
        ],
    }


def build_signals() -> dict[str, object]:
    """Noisy 64-sample 3-atom mixtures for real-time sliding-window PerS."""
    n_samples = 64
    t = np.linspace(0.0, 1.0, n_samples, endpoint=False)
    cosine = 0.5 * (1.0 + np.cos(2.0 * np.pi * 2.5 * t))
    triangle = 1.0 - 2.0 * np.abs((2.5 * t) % 1.0 - 0.5)
    ramp = t.copy()
    atoms = normalize_rows(np.stack([cosine, triangle, ramp], axis=0))

    W_true = np.array(
        [
            [0.95, 0.25, 0.15],
            [0.20, 0.95, 0.30],
            [0.15, 0.20, 0.95],
            [0.80, 0.70, 0.15],
            [0.65, 0.15, 0.85],
            [0.20, 0.80, 0.75],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(7)
    X_clean = W_true @ atoms
    X_noisy = np.clip(X_clean + rng.normal(0.0, 0.06, size=X_clean.shape), 0.0, None)
    X_noisy /= X_noisy.max(axis=1, keepdims=True)

    return {
        "n_samples": 6,
        "n_features": n_samples,
        "n_components": 3,
        "embedding_dimension": 5,
        "delay": 6,
        "atom_labels": ["Cosine", "Triangle", "Ramp"],
        "targets": [1.0, 1.0, 0.0],
        "X": [[round(float(v), 4) for v in row] for row in X_noisy],
        "atoms": [[round(float(v), 4) for v in row] for row in atoms],
    }


def main() -> None:
    payload = {
        "hangul_clean": build_hangul_clean(),
        "hangul_occluded": build_hangul_occluded(),
        "rings": build_rings(),
        "cliques": build_cliques(),
        "signals": build_signals(),
    }
    text = json.dumps(payload, separators=(",", ":"))
    TARGET_JSON.write_text(text + "\n", encoding="utf-8")
    size_kb = TARGET_JSON.stat().st_size / 1024.0
    print(f"Wrote {TARGET_JSON} ({size_kb:.1f} KiB)")
    for key in ("hangul_clean", "hangul_occluded", "rings", "cliques", "signals"):
        sz = len(json.dumps(payload[key], separators=(",", ":"))) / 1024.0
        print(f"  {key}: {sz:.1f} KiB")


if __name__ == "__main__":
    main()
