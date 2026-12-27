"""Generate responsive README SVGs in docs/images/ using only the stdlib.

Reads ``pages/site_data.json`` so every figure reflects verified TopNMF fits.
Run from the repository root:

    python -X utf8 pages/figure.py
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "site_data.json"
IMAGES = HERE.parent / "docs" / "images"


def _load_data() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def _grid_svg(values: list[int], shape: tuple[int, int], size: float, *, threshold: int | None = None, mask: list[int] | None = None) -> str:
    """Render a small grayscale or superlevel-thresholded grid as SVG rects."""
    rows, cols = shape
    cell = size / cols
    parts = [f'<rect class="grid-bg" width="{size:.2f}" height="{size * rows / cols:.2f}"/>']
    if threshold is not None:
        cells = []
        for r in range(rows):
            for c in range(cols):
                if values[r * cols + c] >= threshold:
                    cells.append(f"M{c * cell:.2f} {r * cell:.2f}h{cell:.2f}v{cell:.2f}h-{cell:.2f}Z")
        if cells:
            parts.append(f'<path class="active" d="{"".join(cells)}"/>')
    else:
        buckets: dict[int, list[str]] = {}
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                if mask is not None and mask[idx] == 0:
                    continue
                v = values[idx]
                shade = min(7, max(0, round(v * 7 / 255)))
                if shade == 0:
                    continue
                buckets.setdefault(shade, []).append(
                    f"M{c * cell:.2f} {r * cell:.2f}h{cell:.2f}v{cell:.2f}h-{cell:.2f}Z"
                )
        for shade in sorted(buckets):
            parts.append(f'<path class="c{shade}" d="{"".join(buckets[shade])}"/>')
    if mask is not None:
        missing = []
        for r in range(rows):
            for c in range(cols):
                if mask[r * cols + c] == 0:
                    missing.append(f"M{c * cell:.2f} {r * cell:.2f}h{cell:.2f}v{cell:.2f}h-{cell:.2f}Z")
        if missing:
            parts.append(f'<path class="missing" d="{"".join(missing)}"/>')
    return "".join(parts)


PIPELINE_STYLE = """
  text { text-anchor: middle; font: 500 18px -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: #102545 }
  .head { font-size: 22px; font-weight: 650; letter-spacing: -.4px }
  .sub { fill: #3f5571; font-size: 16px }
  .small { fill: #3f5571; font-size: 14px }
  .axis-label { font-size: 15px; fill: #314d71 }
  .hot { fill: #c13b0d; font-size: 17px; font-weight: 600 }
  .cool { fill: #1b52d3; font-size: 17px; font-weight: 600 }
  .paper { fill: #f5f8fc }
  .panel { fill: #e9f0fa }
  .grid-bg { fill: #e3ebf5; stroke: #b8c9de; stroke-width: 1 }
  .c1 { fill: #cfe2f8 } .c2 { fill: #9ec5f4 } .c3 { fill: #6da5ec }
  .c4 { fill: #3e84e3 } .c5 { fill: #2162cf } .c6 { fill: #1644a3 } .c7 { fill: #0e2c70 }
  .active { fill: #1b52d3 }
  .missing { fill: #f7c7b7; opacity: .88 }
  .diag, .thin, .axis, .arrow, .return, .recon { fill: none; stroke-linecap: round; stroke-linejoin: round }
  .diag { stroke: #8aa0bc; stroke-width: 1.8 }
  .thin { stroke: #9ab0cb; stroke-width: 1.3 }
  .axis { stroke: #102545; stroke-width: 2.2 }
  .grid-line { stroke: #d4e0ed; stroke-width: 1.2; fill: none }
  .arrow { stroke: #2259bc; stroke-width: 3.8 }
  .return { stroke: #da4410; stroke-width: 3.8 }
  .recon { stroke: #1b52d3; stroke-width: 3.2; stroke-dasharray: 7 5 }
  .pt-top { fill: #da4410; stroke: #102545; stroke-width: 1.8 }
  .pt-nmf { fill: #f5f8fc; stroke: #4e6078; stroke-width: 2.2 }
  .box { fill: #dce7f7; stroke: #5a7ba8; stroke-width: 1.5 }
  .eq { font: 600 22px Georgia, serif; fill: #102545 }
  @media (prefers-color-scheme: dark) {
    .paper { fill: #102038 }
    .panel { fill: #1a3251 }
    text { fill: #f1f6ff }
    .sub, .small, .axis-label { fill: #bfd3ec }
    .hot { fill: #ff9c6e }
    .cool { fill: #7cb8ff }
    .grid-bg { fill: #263f60; stroke: #5f7fa6 }
    .c1 { fill: #203d6e } .c2 { fill: #254f99 } .c3 { fill: #2f69cc }
    .c4 { fill: #3f84f0 } .c5 { fill: #62a6ff } .c6 { fill: #90cdff } .c7 { fill: #c6ecff }
    .active { fill: #599fff }
    .missing { fill: #7f3d2f; opacity: .9 }
    .axis { stroke: #d8e7ff }
    .diag { stroke: #7694b8 }
    .grid-line { stroke: #294466 }
    .arrow { stroke: #7ab3ff }
    .return { stroke: #ff8045 }
    .recon { stroke: #7ab3ff }
    .pt-top { fill: #ff8045; stroke: #fff }
    .pt-nmf { fill: #102038; stroke: #c5d7ee }
    .box { fill: #223f66; stroke: #7ca0cc }
    .eq { fill: #f1f6ff }
  }
"""


def pipeline_svg(data: dict, mobile: bool = False) -> str:
    """Build the wide or mobile TopNMF pipeline SVG from verified ring data."""
    rings = data["rings"]
    shape = tuple(rings["shape"])
    sample_frame = rings["sample_frame"]
    sample_mask = rings["sample_mask"]
    perm_mask = rings["permanent_mask"]
    topnmf = next(m for m in rings["methods"] if m["key"] == "topnmf")
    nmf = next(m for m in rings["methods"] if m["key"] == "nmf")
    ring_imgs = topnmf["images"]
    r0 = ring_imgs[0]
    b_top, d_top = topnmf["h1"][0][0]
    b_nmf, d_nmf = nmf["h1"][0][0] if nmf["h1"][0] else (0, 0)

    def pd_group() -> str:
        # Superlevel diagram: birth > death, plotted with horizontal birth, vertical death
        s = 156.0 / 255.0
        tx = b_top * s
        ty = -d_top * s
        nx = b_nmf * s
        ny = -d_nmf * s
        return f"""
    <path class="grid-line" d="M0 -39h156M0 -78h156M0 -117h156M0 -156h156M39 0v-156M78 0v-156M117 0v-156M156 0v-156"/>
    <path class="diag" d="M0 0L156 -156"/>
    <path class="axis" d="M0 -156V0H156"/>
    <circle class="pt-nmf" cx="{nx:.1f}" cy="{ny:.1f}" r="6.5"/>
    <circle class="pt-top" cx="{tx:.1f}" cy="{ty:.1f}" r="7.5"/>
    <text class="small" x="{tx - 4:.1f}" y="{ty - 14:.1f}">TopNMF</text>
    <text class="small" x="{max(28, nx - 10):.1f}" y="{min(-12, ny - 12):.1f}">NMF</text>
    <text class="axis-label" x="78" y="22">Birth</text>
    <text class="axis-label" transform="translate(-18 -78) rotate(-90)">Death</text>"""

    def filtration_stack() -> str:
        return f"""
    <g transform="translate(0 0)">{_grid_svg(r0, shape, 62, threshold=180)}</g>
    <text class="small" x="31" y="79">t = 0.71</text>
    <g transform="translate(80 0)">{_grid_svg(r0, shape, 62, threshold=128)}</g>
    <text class="small" x="111" y="79">t = 0.50</text>
    <g transform="translate(160 0)">{_grid_svg(r0, shape, 62, threshold=64)}</g>
    <text class="small" x="191" y="79">t = 0.25</text>"""

    def basis_2x2(size: float = 52.0, gap: float = 6.0) -> str:
        items = []
        for idx in range(4):
            rx = (idx % 2) * (size + gap)
            ry = (idx // 2) * (size + gap)
            items.append(f'<g transform="translate({rx:.1f} {ry:.1f})">{_grid_svg(ring_imgs[idx], shape, size)}</g>')
        return "".join(items)

    def factors_group() -> str:
        return f"""
    <rect class="box" x="0" y="0" width="44" height="110" rx="5"/>
    <text class="eq" x="22" y="63">W</text>
    <text class="eq" x="62" y="63">×</text>
    <g transform="translate(80 0)">{basis_2x2(52, 6)}</g>
    <text class="small" x="135" y="130">H (basis rows)</text>"""

    if not mobile:
        width, height = 1300, 440
        body = f"""
  <rect class="panel" x="20" y="20" width="184" height="310" rx="16"/>
  <text class="head" x="112" y="54">Observed X</text>
  <g transform="translate(46 84)">{_grid_svg(sample_frame, shape, 132, mask=sample_mask)}</g>
  <text class="small" x="112" y="242">20 × 20 frames</text>
  <text class="small" x="112" y="264">52 unobserved px</text>
  <text class="small" x="112" y="286">in every frame</text>

  <path class="arrow" d="M214 168h32m-9 -9 9 9-9 9"/>

  <rect class="panel" x="256" y="20" width="248" height="310" rx="16"/>
  <text class="head" x="380" y="54">Factorization</text>
  <g transform="translate(284 102)">{factors_group()}</g>
  <text class="sub" x="380" y="274">W ≥ 0, H ≥ 0</text>
  <text class="small" x="380" y="298">max(H[j]) = 1</text>

  <path class="arrow" d="M514 168h32m-9 -9 9 9-9 9"/>

  <rect class="panel" x="556" y="20" width="276" height="310" rx="16"/>
  <text class="head" x="694" y="54">Filtration on H</text>
  <g transform="translate(583 118)">{filtration_stack()}</g>
  <text class="small" x="694" y="248">1D: sliding-window Rips</text>
  <text class="small" x="694" y="270">2D: cubical complex</text>
  <text class="small" x="694" y="292">Graph: spanning tree</text>

  <path class="arrow" d="M842 168h32m-9 -9 9 9-9 9"/>

  <rect class="panel" x="884" y="20" width="228" height="310" rx="16"/>
  <text class="head" x="998" y="54">Diagram (H₁)</text>
  <g transform="translate(926 248)">{pd_group()}</g>

  <path class="arrow" d="M1122 168h28m-9 -9 9 9-9 9"/>

  <rect class="panel" x="1160" y="20" width="120" height="310" rx="16"/>
  <text class="head" x="1220" y="54">Loss</text>
  <rect class="box" x="1176" y="96" width="88" height="58" rx="8"/>
  <text class="small" x="1220" y="122">MSE on</text>
  <text class="small" x="1220" y="141">obs. X</text>
  <rect class="box" x="1176" y="192" width="88" height="58" rx="8"/>
  <text class="small" x="1220" y="218">Topo.</text>
  <text class="small" x="1220" y="237">penalty</text>

  <path class="recon" d="M1220 330v26q0 14-14 14H318q-14 0-14-14v-18m-9 10 9-10 9 10"/>
  <text class="cool" x="760" y="362">Reconstruction gradient → W and H</text>

  <path class="return" d="M1220 250v148q0 14-14 14H432q-14 0-14-14v-60m-9 10 9-10 9 10"/>
  <text class="hot" x="820" y="403">Topological gradient → H only</text>"""
    else:
        width, height = 560, 860
        body = f"""
  <rect class="panel" x="20" y="20" width="460" height="170" rx="16"/>
  <text class="head" x="250" y="52">Observed X &amp; Factorization</text>
  <g transform="translate(52 72)">{_grid_svg(sample_frame, shape, 96, mask=perm_mask)}</g>
  <text class="eq" x="176" y="126">≈</text>
  <g transform="translate(204 66)">{factors_group()}</g>

  <path class="arrow" d="M250 198v28m-9-9 9 9 9-9"/>

  <rect class="panel" x="20" y="234" width="460" height="178" rx="16"/>
  <text class="head" x="250" y="268">Filtration on basis row H[j]</text>
  <g transform="translate(139 286)">{filtration_stack()}</g>
  <text class="small" x="250" y="394">1D delay embedding · 2D cubical · graph spanning tree</text>

  <path class="arrow" d="M250 420v28m-9-9 9 9 9-9"/>

  <rect class="panel" x="20" y="456" width="460" height="232" rx="16"/>
  <text class="head" x="250" y="488">H₁ persistence diagram</text>
  <g transform="translate(172 652)">{pd_group()}</g>

  <path class="arrow" d="M250 696v28m-9-9 9 9 9-9"/>

  <rect class="panel" x="20" y="732" width="460" height="96" rx="16"/>
  <text class="cool" x="150" y="772">MSE on observed X</text>
  <text class="small" x="150" y="798">updates W and H</text>
  <text class="hot" x="360" y="772">Topological penalty</text>
  <text class="small" x="360" y="798">updates H only</text>

  <path class="return" d="M480 780h36q14 0 14-14V120q0-14-14-14h-28m10-9-10 9 10 9"/>
  <text class="hot" transform="translate(546 452) rotate(-90)">Gradient to H</text>"""

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">
  <!-- Generated by pages/figure.py from pages/site_data.json. -->
  <title id="title">TopNMF optimization pipeline</title>
  <desc id="desc">Observed incomplete data X is factorized as W times H. Each basis row H[j] passes through a filtration (sliding-window Rips for 1D signals, cubical complex for 2D grids, spanning tree for graphs) to produce a persistence diagram. Reconstruction loss updates W and H, while the topological penalty sends gradients back to H.</desc>
  <style>{PIPELINE_STYLE}  </style>
  <rect class="paper" width="{width}" height="{height}" rx="20"/>{body}
</svg>
"""


def _circle_graph(edges: list[list[int]], weights: list[float], cx: float, cy: float, radius: float, *, color_class: str) -> str:
    n = 9
    pts = []
    for k in range(n):
        ang = -math.pi / 2 + 2 * math.pi * k / n
        pts.append((cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
    lines = []
    for (u, v), w in zip(edges, weights):
        if w <= 0.01:
            continue
        x1, y1 = pts[u - 1]
        x2, y2 = pts[v - 1]
        sw = 0.8 + 3.4 * min(1.0, w)
        op = 0.18 + 0.82 * min(1.0, w)
        lines.append(
            f'<line class="{color_class}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke-width="{sw:.2f}" stroke-opacity="{op:.2f}"/>'
        )
    nodes = []
    for k, (x, y) in enumerate(pts, start=1):
        nodes.append(
            f'<circle class="node" cx="{x:.1f}" cy="{y:.1f}" r="9.5"/>'
            f'<text class="node-label" x="{x:.1f}" y="{y + 3.8:.1f}">{k}</text>'
        )
    return "".join(lines) + "".join(nodes)


CLIQUE_STYLE = """
  text { font: 500 16px -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: #102545; text-anchor: middle }
  .head { font-size: 19px; font-weight: 650 }
  .sub { font-size: 14px; fill: #405570 }
  .paper { fill: #f5f8fc }
  .ruling { stroke: #c5d3e1; stroke-width: 1.4 }
  .edge-obs { stroke: #5a6d85; stroke-linecap: round }
  .edge-fit { stroke: #1b52d3; stroke-linecap: round }
  .node { fill: #fcfcf9; stroke: #102545; stroke-width: 1.4 }
  .node-label { font: 600 11px ui-monospace, Menlo, Consolas, monospace; fill: #102545 }
  @media (prefers-color-scheme: dark) {
    .paper { fill: #102038 }
    text { fill: #f1f6ff }
    .sub { fill: #bdd1ea }
    .ruling { stroke: #354c6b }
    .edge-obs { stroke: #a8bbd4 }
    .edge-fit { stroke: #63a8ff }
    .node { fill: #172e4f; stroke: #d8e7ff }
    .node-label { fill: #f1f6ff }
  }
"""


def cliques_svg(data: dict, mobile: bool = False) -> str:
    """Render the 3 observed graph mixtures and 3 learned clique components."""
    c = data["cliques"]
    edges = c["edges"]
    obs = c["observed"]
    fit01 = next(f for f in c["fits"] if f["weight"] == 0.01)
    labels = c["labels"]

    if not mobile:
        width, height = 960, 310
        obs_graphs = "".join(
            _circle_graph(edges, obs[i], 130 + i * 145, 165, 56, color_class="edge-obs")
            + f'<text class="sub" x="{130 + i * 145}" y="258">Sample {i + 1}</text>'
            for i in range(3)
        )
        fit_graphs = "".join(
            _circle_graph(edges, fit01["components"][i], 575 + i * 145, 165, 56, color_class="edge-fit")
            + f'<text class="sub" x="{575 + i * 145}" y="258">{labels[i]}</text>'
            for i in range(3)
        )
        body = f"""
  <text class="head" x="275" y="54">Observed mixtures (X)</text>
  {obs_graphs}
  <line class="ruling" x1="495" y1="36" x2="495" y2="274"/>
  <text class="head" x="720" y="54">Learned cliques (H, w = 0.01)</text>
  {fit_graphs}"""
    else:
        width, height = 480, 560
        obs_graphs = "".join(
            _circle_graph(edges, obs[i], 96 + i * 144, 152, 50, color_class="edge-obs")
            + f'<text class="sub" x="{96 + i * 144}" y="232">Sample {i + 1}</text>'
            for i in range(3)
        )
        fit_graphs = "".join(
            _circle_graph(edges, fit01["components"][i], 96 + i * 144, 412, 50, color_class="edge-fit")
            + f'<text class="sub" x="{96 + i * 144}" y="492">{labels[i]}</text>'
            for i in range(3)
        )
        body = f"""
  <text class="head" x="240" y="52">Observed mixtures (X)</text>
  {obs_graphs}
  <line class="ruling" x1="36" y1="274" x2="444" y2="274"/>
  <text class="head" x="240" y="320">Learned cliques (H, w = 0.01)</text>
  {fit_graphs}"""

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">
  <!-- Generated by pages/figure.py from pages/site_data.json. -->
  <title id="title">Overlapping clique recovery on a 9-vertex graph</title>
  <desc id="desc">Three observed edge-weighted mixtures on 9 vertices are factorized with CliqueRegularizer at weight 0.01 into the three exact cliques 1-5, 5-7, and 6-9.</desc>
  <style>{CLIQUE_STYLE}  </style>
  <rect class="paper" width="{width}" height="{height}" rx="16"/>{body}
</svg>
"""


HANGUL_STYLE = """
  text { font: 500 15px -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: #102545; text-anchor: middle }
  .head { font-size: 18px; font-weight: 650 }
  .rowhead { font-size: 15.5px; font-weight: 600 }
  .sub { font-size: 13px; fill: #405570 }
  .hot { font-size: 12.5px; fill: #c13b0d; font-weight: 600 }
  .cool { font-size: 12.5px; fill: #1b52d3; font-weight: 600 }
  .paper { fill: #f5f8fc }
  .ruling { stroke: #c5d3e1; stroke-width: 1.4 }
  .grid-bg { fill: #e3ebf5; stroke: #b8c9de; stroke-width: 1 }
  .c1 { fill: #cfe2f8 } .c2 { fill: #9ec5f4 } .c3 { fill: #6da5ec }
  .c4 { fill: #3e84e3 } .c5 { fill: #2162cf } .c6 { fill: #1644a3 } .c7 { fill: #0e2c70 }
  .active { fill: #1b52d3 }
  .missing { fill: #f7c7b7; opacity: .88 }
  @media (prefers-color-scheme: dark) {
    .paper { fill: #102038 }
    text { fill: #f1f6ff }
    .sub { fill: #bdd1ea }
    .hot { fill: #ff9c6e }
    .cool { fill: #7cb8ff }
    .ruling { stroke: #354c6b }
    .grid-bg { fill: #263f60; stroke: #5f7fa6 }
    .c1 { fill: #203d6e } .c2 { fill: #254f99 } .c3 { fill: #2f69cc }
    .c4 { fill: #3f84f0 } .c5 { fill: #62a6ff } .c6 { fill: #90cdff } .c7 { fill: #c6ecff }
    .active { fill: #599fff }
    .missing { fill: #7f3d2f; opacity: .9 }
  }
"""


def hangul_svg(data: dict, mobile: bool = False) -> str:
    """Render 6 Hangul syllables and Plain NMF vs TopNMF basis rows as pure SVG paths."""
    hc = data["hangul_clean"]
    shape = tuple(hc["shape"])
    rows, cols = shape
    n_pix = rows * cols
    raw = base64.b64decode(hc["X_b64"])
    syllables = [list(raw[i * n_pix : (i + 1) * n_pix]) for i in range(hc["n_samples"])]
    syl_labels = ["ga", "da", "la", "gya", "dya", "lya"]
    jamo_labels = ["g", "d", "l", "a", "ya"]
    nmf = next(m for m in hc["methods"] if m["key"] == "nmf")
    top = next(m for m in hc["methods"] if m["key"] == "topnmf")

    def basis_row(method: dict, x0: float, y0: float, size: float, pitch: float) -> str:
        items = []
        for idx in range(5):
            x = x0 + idx * pitch
            b0 = method["betti0"][idx]
            cls = "cool" if b0 == 1 else "hot"
            items.append(
                f'<g transform="translate({x:.1f} {y0:.1f})">{_grid_svg(method["images"][idx], shape, size)}</g>'
                f'<text class="{cls}" x="{x + size / 2:.1f}" y="{y0 + size + 17:.1f}">{jamo_labels[idx]} (β₀={b0})</text>'
            )
        return "".join(items)

    if not mobile:
        width, height = 960, 336
        in_tiles = []
        for idx in range(6):
            x = 42 + (idx % 3) * 86
            y = 84 + (idx // 3) * 112
            in_tiles.append(
                f'<g transform="translate({x:.1f} {y:.1f})">{_grid_svg(syllables[idx], shape, 68)}</g>'
                f'<text class="sub" x="{x + 34:.1f}" y="{y + 85:.1f}">{syl_labels[idx]}</text>'
            )
        nmf_head = f'Plain NMF (w = 0, recovery {nmf["recovery"]:.2f})'
        top_head = f'TopNMF (H₀ penalty, w = 0.08, recovery {top["recovery"]:.2f})'
        body = f"""
  <text class="head" x="162" y="48">Observed syllables (X)</text>
  {"".join(in_tiles)}
  <line class="ruling" x1="326" y1="28" x2="326" y2="308"/>
  <text class="rowhead" x="642" y="48">{nmf_head}</text>
  {basis_row(nmf, 384, 62, 68, 112)}
  <text class="rowhead" x="642" y="198">{top_head}</text>
  {basis_row(top, 384, 212, 68, 112)}"""
    else:
        width, height = 480, 616
        in_tiles = []
        for idx in range(6):
            x = 104 + (idx % 3) * 102
            y = 70 + (idx // 3) * 96
            in_tiles.append(
                f'<g transform="translate({x:.1f} {y:.1f})">{_grid_svg(syllables[idx], shape, 68)}</g>'
                f'<text class="sub" x="{x + 34:.1f}" y="{y + 84:.1f}">{syl_labels[idx]}</text>'
            )
        nmf_head = f'Plain NMF (w = 0, recovery {nmf["recovery"]:.2f})'
        top_head = f'TopNMF (H₀ penalty, w = 0.08, recovery {top["recovery"]:.2f})'
        body = f"""
  <text class="head" x="240" y="42">Observed syllables (X)</text>
  {"".join(in_tiles)}
  <line class="ruling" x1="32" y1="282" x2="448" y2="282"/>
  <text class="rowhead" x="240" y="320">{nmf_head}</text>
  {basis_row(nmf, 29, 336, 70, 88)}
  <text class="rowhead" x="240" y="476">{top_head}</text>
  {basis_row(top, 29, 492, 70, 88)}"""

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">
  <!-- Generated by pages/figure.py from pages/site_data.json. -->
  <title id="title">Hangul syllable decomposition with and without H0 regularization</title>
  <desc id="desc">Six 32x32 Hangul syllables (ga, da, la, gya, dya, lya) factorized into five components. Plain NMF splits strokes into disconnected fragments with beta_0 between 2 and 3, while TopNMF with superlevel H0 squared persistence recovers all five connected jamo with beta_0 = 1.</desc>
  <style>{HANGUL_STYLE}  </style>
  <rect class="paper" width="{width}" height="{height}" rx="16"/>{body}
</svg>
"""


def diagrams() -> dict[str, str]:
    data = _load_data()
    return {
        "pipeline.svg": pipeline_svg(data, mobile=False),
        "pipeline-mobile.svg": pipeline_svg(data, mobile=True),
        "cliques.svg": cliques_svg(data, mobile=False),
        "cliques-mobile.svg": cliques_svg(data, mobile=True),
        "hangul.svg": hangul_svg(data, mobile=False),
        "hangul-mobile.svg": hangul_svg(data, mobile=True),
    }


def main() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    for name, svg in diagrams().items():
        (IMAGES / name).write_text(svg, encoding="utf-8")
        print(f"Wrote {IMAGES / name} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
