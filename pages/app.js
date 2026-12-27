/* TopNMF interactive demo — real-time paired optimization in the browser.
 *
 * Follows the layout and visual grammar of topapprox: a neutral header,
 * horizontal tabs, a sticky left control sidebar, and linked white panels.
 * Each tab runs TopNMF and its baseline side by side from identical initial
 * factors inside a Web Worker (with a main-thread fallback for file://).
 */
"use strict";

(() => {
  const dataEl = document.getElementById("site-data");
  if (!dataEl) return;
  const SITE = JSON.parse(dataEl.textContent);
  const S = window.TopNMFSolver;

  /* ============================================================== DOM helpers */

  const $ = (sel, root = document) => root.querySelector(sel);

  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k === "html") node.innerHTML = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : String(v));
    }
    for (const ch of children.flat()) {
      if (ch !== null && ch !== undefined) node.append(ch);
    }
    return node;
  }

  const fmt = (x, d = 3) => {
    if (!Number.isFinite(x)) return "—";
    if (x === 0) return "0";
    const a = Math.abs(x);
    if (a >= 1e4 || a < 1e-3) return x.toExponential(1);
    return x.toFixed(d);
  };

  /* =========================================================== status header */

  const statusEl = $("#status");
  const statusText = $("#status-text");
  function setStatus(state, text) {
    if (!statusEl) return;
    statusEl.hidden = false;
    statusEl.dataset.state = state;
    statusText.textContent = text;
  }

  /* =========================================================== canvas plots */

  function fitCanvas(canvas, width, height) {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(120, Math.floor(width));
    canvas.style.height = `${height}px`;
    canvas.width = Math.max(1, Math.round(w * dpr));
    canvas.height = Math.max(1, Math.round(height * dpr));
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, height);
    return { ctx, w, h: height };
  }

  function niceTicks(lo, hi, count) {
    const span = hi - lo;
    if (!(span > 0) || !Number.isFinite(span)) return [lo];
    const raw = span / Math.max(1, count);
    const mag = 10 ** Math.floor(Math.log10(raw));
    const err = raw / mag;
    const step = mag * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1);
    const out = [];
    for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) {
      out.push(Math.abs(t) < step * 1e-9 ? 0 : Number(t.toPrecision(10)));
    }
    return out;
  }

  function drawLinePanel(canvas, seriesList, { height = 148, yRange = null, xLabel = "iteration" } = {}) {
    const cw = canvas.clientWidth || 320;
    const { ctx, w, h } = fitCanvas(canvas, cw, height);
    let maxLen = 1;
    let yLo = Infinity, yHi = -Infinity;
    for (const s of seriesList) {
      if (s.y.length > maxLen) maxLen = s.y.length;
      for (const v of s.y) {
        if (!Number.isFinite(v)) continue;
        if (v < yLo) yLo = v;
        if (v > yHi) yHi = v;
      }
    }
    if (!Number.isFinite(yLo) || !Number.isFinite(yHi)) { yLo = 0; yHi = 1; }
    if (yRange) {
      [yLo, yHi] = yRange;
    } else if (!(yHi > yLo)) {
      yLo = Math.max(0, yLo - 0.1);
      yHi = yLo + 0.2;
    } else {
      const pad = 0.08 * (yHi - yLo);
      yLo = Math.max(0, yLo - pad);
      yHi = yHi + pad;
    }
    const left = 44, top = 8, right = 10, bottom = 26;
    const pw = w - left - right, ph = h - top - bottom;
    const xMax = Math.max(10, ...seriesList.map(s => (s.x ? s.x[s.x.length - 1] || 0 : s.y.length - 1)));
    const px = v => left + (v / xMax) * pw;
    const py = v => top + (1 - (v - yLo) / (yHi - yLo)) * ph;

    ctx.font = "11px system-ui, -apple-system, sans-serif";
    ctx.fillStyle = "#6b7480";
    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const t of niceTicks(yLo, yHi, 3)) {
      const y = Math.round(py(t)) + 0.5;
      ctx.strokeStyle = "#eef0f3";
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + pw, y); ctx.stroke();
      ctx.fillText(fmt(t, t >= 10 ? 1 : 2), left - 5, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const t of niceTicks(0, xMax, 4)) {
      const x = Math.round(px(t)) + 0.5;
      ctx.fillText(String(Math.round(t)), x, top + ph + 4);
    }
    ctx.strokeStyle = "#c9ced5";
    ctx.strokeRect(left + 0.5, top + 0.5, pw - 1, ph - 1);
    if (xLabel) {
      ctx.fillStyle = "#8a939e";
      ctx.textAlign = "right";
      ctx.fillText(xLabel, left + pw, top + ph + 15);
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, pw, ph);
    ctx.clip();
    for (const s of seriesList) {
      if (!s.y.length) continue;
      ctx.beginPath();
      ctx.setLineDash(s.dash || []);
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 1.8;
      let penDown = false;
      for (let i = 0; i < s.y.length; i++) {
        const yv = s.y[i];
        if (!Number.isFinite(yv)) { penDown = false; continue; }
        const xv = s.x ? s.x[i] : i;
        const x = px(xv);
        const y = py(yv);
        if (!penDown) { ctx.moveTo(x, y); penDown = true; }
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.restore();
  }

  function drawSuperlevelDiagram(canvas, ph, { basePh = null, threshold = null, showH1 = true, height = 220 } = {}) {
    const cw = canvas.clientWidth || 260;
    const size = Math.min(cw - 44, height - 34);
    const { ctx, h } = fitCanvas(canvas, cw, height);
    const left = Math.round((cw - size) / 2) + 12;
    const top = 8;
    const px = b => left + b * size;
    const py = d => top + (1 - d) * size;

    ctx.fillStyle = "#fafbfc";
    ctx.fillRect(left, top, size, size);

    if (threshold !== null) {
      // Superlevel living region: birth >= threshold && death < threshold
      ctx.fillStyle = "rgba(47, 111, 179, 0.10)";
      ctx.fillRect(px(threshold), top + (1 - threshold) * size, (1 - threshold) * size, threshold * size);
      ctx.strokeStyle = "#2f6fb3";
      ctx.lineWidth = 1.1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(px(threshold), py(0));
      ctx.lineTo(px(threshold), py(threshold));
      ctx.lineTo(px(1), py(threshold));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.strokeStyle = "#9aa3ad";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(px(0), py(0));
    ctx.lineTo(px(1), py(1));
    ctx.stroke();

    ctx.strokeStyle = "#c9ced5";
    ctx.strokeRect(left + 0.5, top + 0.5, size - 1, size - 1);

    ctx.font = "11px system-ui, sans-serif";
    ctx.fillStyle = "#6b7480";
    ctx.textAlign = "center";
    ctx.fillText("0", px(0), top + size + 13);
    ctx.fillText("1", px(1), top + size + 13);
    ctx.fillText("birth (superlevel)", px(0.5), Math.min(h - 2, top + size + 24));
    ctx.textAlign = "right";
    ctx.fillText("0", left - 5, py(0) + 3);
    ctx.fillText("1", left - 5, py(1) + 7);
    ctx.save();
    ctx.translate(left - 24, py(0.5));
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText("death", 0, 0);
    ctx.restore();

    if (basePh) {
      ctx.strokeStyle = "#8a939e";
      ctx.fillStyle = "rgba(255, 255, 255, 0.78)";
      ctx.lineWidth = 1.4;
      for (const p of basePh.h0 || []) {
        const r = p.b - p.d > 0.15 ? 4.2 : 2.8;
        ctx.beginPath();
        ctx.arc(px(p.b), py(p.d), r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      if (showH1) {
        for (const p of basePh.h1 || []) {
          const r = p.b - p.d > 0.15 ? 4.2 : 2.7;
          ctx.fillRect(px(p.b) - r, py(p.d) - r, 2 * r, 2 * r);
          ctx.strokeRect(px(p.b) - r, py(p.d) - r, 2 * r, 2 * r);
        }
      }
    }

    if (!ph) return;
    // H0 circles (blue)
    ctx.fillStyle = "#2f6fb3";
    for (const p of ph.h0 || []) {
      const r = p.b - p.d > 0.15 ? 4.0 : 2.6;
      ctx.beginPath();
      ctx.arc(px(p.b), py(p.d), r, 0, Math.PI * 2);
      ctx.fill();
    }
    // H1 squares (orange)
    if (showH1) {
      ctx.fillStyle = "#d0661f";
      for (const p of ph.h1 || []) {
        const r = p.b - p.d > 0.15 ? 4.2 : 2.7;
        ctx.fillRect(px(p.b) - r, py(p.d) - r, 2 * r, 2 * r);
      }
    }
  }

  function drawGridCanvas(canvas, flat, offset, R, C, { mode = "intensity", threshold = 0.4, mask = null, guideRow = null } = {}) {
    if (canvas.width !== C || canvas.height !== R) {
      canvas.width = C;
      canvas.height = R;
    }
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(C, R);
    const out = img.data;
    for (let i = 0; i < R * C; i++) {
      const v = Math.max(0, Math.min(1, flat[offset + i]));
      const o = i * 4;
      if (mode === "binary") {
        if (v >= threshold) {
          out[o] = 47; out[o + 1] = 111; out[o + 2] = 179; out[o + 3] = 255;
        } else {
          out[o] = 236; out[o + 1] = 239; out[o + 2] = 244; out[o + 3] = 255;
        }
      } else {
        const g = Math.round((1 - v) * 255);
        out[o] = g; out[o + 1] = g; out[o + 2] = g; out[o + 3] = 255;
      }
      if (mask && mask[i] === 0) {
        // Subtle orange tint matching topapprox maxima accent
        out[o] = Math.round(out[o] * 0.72 + 208 * 0.28);
        out[o + 1] = Math.round(out[o + 1] * 0.72 + 102 * 0.28);
        out[o + 2] = Math.round(out[o + 2] * 0.72 + 31 * 0.28);
      }
    }
    if (guideRow !== null && guideRow >= 0 && guideRow < R) {
      for (let c = 0; c < Math.min(3, C); c++) {
        for (const col of [c, C - 1 - c]) {
          const o = (guideRow * C + col) * 4;
          out[o] = 208; out[o + 1] = 92; out[o + 2] = 24; out[o + 3] = 255;
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  const CC_DIRS_4 = [[-1, 0], [1, 0], [0, -1], [0, 1]];
  const CC_DIRS_8 = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];

  function drawComponentCanvas(canvas, flat, offset, R, C, { mode = "components", threshold = 0.35, connectivity = "V", guideRow = null } = {}) {
    if (mode !== "components") {
      drawGridCanvas(canvas, flat, offset, R, C, { mode, threshold, mask: null, guideRow });
      return;
    }
    if (canvas.width !== C || canvas.height !== R) {
      canvas.width = C;
      canvas.height = R;
    }
    const N = R * C;
    const fgDirs = connectivity === "V" ? CC_DIRS_4 : CC_DIRS_8;
    const bgDirs = connectivity === "V" ? CC_DIRS_8 : CC_DIRS_4;
    const fg = new Uint8Array(N);
    for (let i = 0; i < N; i++) {
      if (flat[offset + i] >= threshold) fg[i] = 1;
    }
    // Label foreground components and rank by total intensity mass
    const compId = new Int32Array(N);
    compId.fill(-1);
    const compMass = [];
    const queue = new Int32Array(N);
    for (let i = 0; i < N; i++) {
      if (!fg[i] || compId[i] !== -1) continue;
      const cid = compMass.length;
      let mass = 0;
      let head = 0, tail = 0;
      queue[tail++] = i;
      compId[i] = cid;
      while (head < tail) {
        const cur = queue[head++];
        mass += Math.max(0, Math.min(1, flat[offset + cur]));
        const r = (cur / C) | 0;
        const c = cur - r * C;
        for (let k = 0; k < fgDirs.length; k++) {
          const nr = r + fgDirs[k][0];
          const nc = c + fgDirs[k][1];
          if (nr < 0 || nr >= R || nc < 0 || nc >= C) continue;
          const ni = nr * C + nc;
          if (!fg[ni] || compId[ni] !== -1) continue;
          compId[ni] = cid;
          queue[tail++] = ni;
        }
      }
      compMass.push(mass);
    }
    let primaryCid = -1;
    let bestMass = -1;
    for (let cid = 0; cid < compMass.length; cid++) {
      if (compMass[cid] > bestMass) {
        bestMass = compMass[cid];
        primaryCid = cid;
      }
    }

    // Flood exterior background from border pixels to highlight enclosed loops
    const exterior = new Uint8Array(N);
    let head = 0, tail = 0;
    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) {
        if (r !== 0 && r !== R - 1 && c !== 0 && c !== C - 1) continue;
        const i = r * C + c;
        if (!fg[i] && !exterior[i]) {
          exterior[i] = 1;
          queue[tail++] = i;
        }
      }
    }
    while (head < tail) {
      const cur = queue[head++];
      const r = (cur / C) | 0;
      const c = cur - r * C;
      for (let k = 0; k < bgDirs.length; k++) {
        const nr = r + bgDirs[k][0];
        const nc = c + bgDirs[k][1];
        if (nr < 0 || nr >= R || nc < 0 || nc >= C) continue;
        const ni = nr * C + nc;
        if (fg[ni] || exterior[ni]) continue;
        exterior[ni] = 1;
        queue[tail++] = ni;
      }
    }

    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(C, R);
    const out = img.data;
    const invFg = 1 / Math.max(1e-6, 1 - threshold);
    const invBg = 1 / Math.max(1e-6, threshold);
    for (let i = 0; i < N; i++) {
      const v = Math.max(0, Math.min(1, flat[offset + i]));
      const o = i * 4;
      if (fg[i]) {
        const s = Math.pow(Math.max(0, Math.min(1, (v - threshold) * invFg)), 0.72);
        if (compId[i] === primaryCid) {
          // Primary connected stroke: light slate-blue -> deep navy
          out[o] = Math.round(196 + (20 - 196) * s);
          out[o + 1] = Math.round(214 + (56 - 214) * s);
          out[o + 2] = Math.round(238 + (104 - 238) * s);
        } else {
          // Disconnected fragment: soft peach -> vivid terracotta
          out[o] = Math.round(244 + (208 - 244) * s);
          out[o + 1] = Math.round(198 + (92 - 198) * s);
          out[o + 2] = Math.round(168 + (24 - 168) * s);
        }
      } else if (!exterior[i]) {
        // Enclosed loop interior: sky tint
        const s = Math.max(0, Math.min(1, v * invBg));
        out[o] = Math.round(216 + (190 - 216) * s);
        out[o + 1] = Math.round(236 + (216 - 236) * s);
        out[o + 2] = Math.round(252 + (240 - 252) * s);
      } else {
        // Exterior background: faint neutral gray so fading ghost strokes stay subtle
        const g = Math.round(255 - Math.max(0, Math.min(1, v * invBg)) * 44);
        out[o] = g; out[o + 1] = g; out[o + 2] = g;
      }
      out[o + 3] = 255;
    }
    if (guideRow !== null && guideRow >= 0 && guideRow < R) {
      for (let c = 0; c < Math.min(3, C); c++) {
        for (const col of [c, C - 1 - c]) {
          const o = (guideRow * C + col) * 4;
          out[o] = 208; out[o + 1] = 92; out[o + 2] = 24; out[o + 3] = 255;
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  function drawCloud2D(canvas, coords, { height = 210 } = {}) {
    const cw = canvas.clientWidth || 260;
    const { ctx, w, h } = fitCanvas(canvas, cw, height);
    let maxR = 0.1;
    for (let i = 0; i < coords.length; i++) {
      const a = Math.abs(coords[i]);
      if (a > maxR) maxR = a;
    }
    const cx = w / 2;
    const cy = h / 2;
    const rad = (Math.min(w, h) * 0.41) / maxR;
    ctx.strokeStyle = "#e3e7ed";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(14, cy); ctx.lineTo(w - 14, cy);
    ctx.moveTo(cx, 14); ctx.lineTo(cx, h - 14);
    ctx.stroke();

    const nPts = coords.length / 2;
    ctx.strokeStyle = "rgba(47, 111, 179, 0.55)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i < nPts; i++) {
      const x = cx + coords[i * 2] * rad;
      const y = cy - coords[i * 2 + 1] * rad;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    for (let i = 0; i < nPts; i++) {
      const x = cx + coords[i * 2] * rad;
      const y = cy - coords[i * 2 + 1] * rad;
      ctx.fillStyle = i === 0 ? "#d0661f" : "#2f6fb3";
      ctx.beginPath();
      ctx.arc(x, y, i === 0 ? 4.2 : 2.3, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function renderGraphSvg(svg, edges, nVertices, weights, mstMask, showMst) {
    const cx = 90, cy = 90, radius = 64;
    const pts = [];
    for (let k = 0; k < nVertices; k++) {
      const ang = -Math.PI / 2 + (2 * Math.PI * k) / nVertices;
      pts.push([cx + radius * Math.cos(ang), cy + radius * Math.sin(ang)]);
    }
    let out = "";
    for (let i = 0; i < edges.length; i++) {
      const w = weights[i];
      if (w <= 0.015) continue;
      const [u, v] = edges[i];
      const [x1, y1] = pts[u];
      const [x2, y2] = pts[v];
      const color = showMst ? (mstMask && mstMask[i] ? "#2f6fb3" : "#d0661f") : "#2f6fb3";
      const sw = (0.8 + 3.4 * Math.min(1, w)).toFixed(2);
      const op = (0.20 + 0.80 * Math.min(1, w)).toFixed(2);
      out += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${color}" stroke-width="${sw}" stroke-opacity="${op}" stroke-linecap="round"/>`;
    }
    for (let k = 0; k < nVertices; k++) {
      const [x, y] = pts[k];
      out += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="9" fill="#ffffff" stroke="#1d232b" stroke-width="1.2"/>`;
      out += `<text x="${x.toFixed(1)}" y="${(y + 3.5).toFixed(1)}" text-anchor="middle" fill="#1d232b" font-size="10" font-weight="600" font-family="ui-monospace,Menlo,monospace">${k + 1}</text>`;
    }
    svg.innerHTML = out;
  }

  /* ========================================================= sidebar builder */

  function buildControls(root, state, items, onChange) {
    root.replaceChildren();
    const syncs = [];
    for (const item of items) {
      if (item.type === "heading") {
        root.append(el("div", { class: "control heading" }, el("span", { text: item.label })));
        continue;
      }
      if (item.type === "note") {
        const box = el("div", { class: "control note" });
        const sync = () => {
          if (item.html) box.innerHTML = item.html(state);
          else box.textContent = item.text(state);
        };
        sync();
        syncs.push(sync);
        root.append(box);
        continue;
      }
      const row = el("div", { class: "control" });
      if (item.type === "buttons") {
        const wrap = el("div", { class: "buttons" });
        const btns = item.buttons.map(b => {
          const btn = el("button", {
            type: "button",
            class: "btn" + (b.primary ? " primary" : ""),
            text: typeof b.label === "function" ? b.label(state) : b.label,
            onclick: () => { b.action(); refresh(); },
          });
          if (typeof b.label === "function") {
            syncs.push(() => { btn.textContent = b.label(state); });
          }
          return btn;
        });
        wrap.append(...btns);
        row.append(wrap);
        root.append(row);
        continue;
      }
      if (item.type === "checkbox") {
        const cb = el("input", { type: "checkbox" });
        cb.checked = Boolean(state[item.key]);
        cb.addEventListener("change", () => { state[item.key] = cb.checked; onChange(item.key); refresh(); });
        row.append(el("label", { class: "check-row" }, cb, el("span", { text: item.label })));
        syncs.push(() => { cb.checked = Boolean(state[item.key]); });
        root.append(row);
        continue;
      }
      const valSpan = el("span", { class: "value" });
      const plainLabel = item.label ? item.label.replace(/<[^>]+>/g, "") : "";
      if (item.label) {
        row.append(el("div", { class: "label" }, el("span", { html: item.label }), valSpan));
      }
      if (item.type === "select") {
        const sel = el("select", { "aria-label": plainLabel || item.key }, item.options.map(([v, t]) => el("option", { value: v, text: t })));
        sel.value = String(state[item.key]);
        sel.addEventListener("change", () => {
          state[item.key] = item.numeric ? Number(sel.value) : sel.value;
          onChange(item.key);
          refresh();
        });
        syncs.push(() => {
          sel.value = String(state[item.key]);
          sel.disabled = typeof item.disabled === "function" ? Boolean(item.disabled(state)) : false;
        });
        row.append(sel);
      } else if (item.type === "segment") {
        const btns = item.options.map(([v, t]) => el("button", {
          type: "button",
          text: t,
          onclick: () => { state[item.key] = v; onChange(item.key); refresh(); },
        }));
        syncs.push(() => btns.forEach((b, i) => b.setAttribute("aria-pressed", String(item.options[i][0] === state[item.key]))));
        row.append(el("div", { class: "segment" }, btns));
      } else if (item.type === "slider") {
        const input = el("input", { type: "range", min: item.min, max: item.max, step: item.step, "aria-label": plainLabel || item.key });
        input.value = String(state[item.key]);
        input.addEventListener("input", () => {
          state[item.key] = Number(input.value);
          valSpan.textContent = item.fmt ? item.fmt(state[item.key]) : String(state[item.key]);
          onChange(item.key);
        });
        syncs.push(() => {
          input.value = String(state[item.key]);
          input.disabled = typeof item.disabled === "function" ? Boolean(item.disabled(state)) : false;
          valSpan.textContent = item.fmt ? item.fmt(state[item.key]) : String(state[item.key]);
        });
        row.append(input);
      }
      root.append(row);
    }
    function refresh() {
      for (const fn of syncs) fn();
    }
    refresh();
    return refresh;
  }

  /* ========================================================= worker manager */

  function createRunner(onSnap, onError) {
    let worker = null;
    let localSession = null;
    let useWorker = true;
    let busy = false;
    let nextId = 1;
    let sessionId = 0;
    let lastConfig = null;
    let pendingStep = 0;

    function fallbackLocal(config) {
      worker = null;
      useWorker = false;
      busy = false;
      pendingStep = 0;
      if (config) {
        localSession = new S.DualSession(config);
        onSnap(localSession.snapshot());
      }
    }

    try {
      worker = new Worker("worker.js");
      worker.onmessage = e => {
        const msg = e.data || {};
        if (msg.sessionId !== undefined && msg.sessionId !== sessionId) return;
        if (msg.type === "ack") return;
        busy = false;
        if (msg.type === "snapshot") {
          onSnap(msg.snap);
          if (pendingStep > 0) {
            const count = pendingStep;
            pendingStep = 0;
            api.step(count);
          }
        } else if (msg.type === "error") {
          pendingStep = 0;
          onError(msg.message);
        }
      };
      worker.onerror = () => {
        if (useWorker) fallbackLocal(lastConfig);
      };
    } catch {
      worker = null;
      useWorker = false;
    }

    const api = {
      isBusy: () => busy,
      init(config) {
        lastConfig = config;
        sessionId++;
        busy = false;
        pendingStep = 0;
        if (useWorker && worker) {
          busy = true;
          worker.postMessage({ cmd: "init", id: nextId++, sessionId, config });
        } else {
          localSession = new S.DualSession(config);
          onSnap(localSession.snapshot());
        }
      },
      setParams(params) {
        if (useWorker && worker) {
          worker.postMessage({ cmd: "setParams", id: nextId++, sessionId, params });
        } else if (localSession) {
          localSession.setParams(params);
        }
      },
      step(count) {
        if (busy) {
          pendingStep = count;
          return;
        }
        if (useWorker && worker) {
          busy = true;
          worker.postMessage({ cmd: "step", id: nextId++, sessionId, count });
        } else if (localSession) {
          onSnap(localSession.step(count));
        }
      },
    };
    return api;
  }

  /* ========================================================= tab controller */

  const controllers = {};
  let activeTab = "characters";
  const tabButtons = document.querySelectorAll(".tabs [role=tab]");
  const tabPanels = document.querySelectorAll("main > .tab");

  function switchTab(name) {
    if (!name || name === activeTab && controllers[name]?.started) return;
    if (controllers[activeTab]?.pause) controllers[activeTab].pause();
    activeTab = name;
    tabButtons.forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
    tabPanels.forEach(p => p.hidden = p.id !== `tab-${name}`);
    if (controllers[name]) controllers[name].activate();
    if (name === "about") setStatus("ready", "Documentation and method notes");
  }

  const tabList = Array.from(tabButtons);
  tabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      switchTab(btn.dataset.tab);
      history.replaceState(null, "", `#${btn.dataset.tab}`);
    });
    btn.addEventListener("keydown", e => {
      let nextIdx = -1;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabList.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabList.length) % tabList.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabList.length - 1;
      if (nextIdx >= 0) {
        e.preventDefault();
        tabList[nextIdx].focus();
        tabList[nextIdx].click();
      }
    });
  });

  function updateCritMarks(wrap, pair, R, C, show) {
    wrap.querySelectorAll(".crit-mark").forEach(m => m.remove());
    if (!show || !pair) return;
    const place = (idx, cls) => {
      const r = (idx / C) | 0;
      const c = idx - r * C;
      const m = el("span", { class: `crit-mark ${cls}`, "aria-hidden": "true" });
      m.style.left = `${((c + 0.5) / C) * 100}%`;
      m.style.top = `${((r + 0.5) / R) * 100}%`;
      wrap.append(m);
    };
    place(pair.bi, "birth");
    place(pair.di, "death");
  }

  /* ================================================= Tab 1: Characters */

  function initCharacters() {
    const controlsRoot = $("#characters-controls");
    const viewsRoot = $("#characters-views");
    const PRESET_ROMAN = {
      hangul_clean: ["ga", "da", "la", "gya", "dya", "lya"],
      hangul_occluded: ["a", "ma", "ga", "ya", "mya", "gya"],
    };
    const state = {
      preset: "hangul_clean",
      weight: 0.08,
      tvWeight: 0.0,
      lr: 0.012,
      init: "nndsvda",
      seed: 0,
      speed: 8,
      maxIter: 650,
      viewMode: "components",
      threshold: 0.35,
      showCrit: true,
      selectedAtom: 4,
      selectedSample: 3,
      running: true,
    };

    let lastSnap = null;
    let rafId = null;
    let started = false;
    let curData = SITE[state.preset];
    let curMask = null;
    let curPermMask = null;
    let XFull = null;
    let XCleanEval = null;
    let XDisplay = null;
    let refAtoms = null;

    // Helper for plain-English topology status
    function topoBadge(b0, b1, tb0, tb1, isOccluded) {
      const ok = b0 === tb0 && b1 === tb1;
      const pWord = b0 === 1 ? "piece" : "pieces";
      if (!isOccluded) {
        return { text: `${b0} ${pWord}${ok ? " ✓" : " ✗"}`, ok };
      }
      const lWord = b1 === 1 ? "loop" : "loops";
      return { text: `${b0} ${b0 === 1 ? "pc" : "pcs"} · ${b1} ${lWord}${ok ? " ✓" : " ✗"}`, ok };
    }

    function targetText(tb0, tb1, isOccluded) {
      if (!isOccluded) return "target: 1 piece";
      return `1 pc · ${tb1} ${tb1 === 1 ? "loop" : "loops"}`;
    }

    function sampleRmse(predArr, targetArr, maskArr, sampleIdx, d) {
      const off = sampleIdx * d;
      let s = 0, c = 0;
      for (let j = 0; j < d; j++) {
        if (!maskArr || maskArr[off + j]) {
          const e = predArr[off + j] - targetArr[off + j];
          s += e * e;
          c++;
        }
      }
      return c > 0 ? Math.sqrt(s / c) : NaN;
    }

    // Panel 1: Observed inputs + live additive decomposition
    const inputGrid = el("div", { class: "tile-grid cols-3" });
    const eqTitle = el("span", { class: "sub" });
    const eqSummary = el("p", { class: "eq-summary" });
    const topEqWrap = el("div", { class: "eq-terms" });
    const baseEqWrap = el("div", { class: "eq-terms" });
    const topEqRecon = el("canvas");
    const baseEqRecon = el("canvas");
    const topEqRmse = el("div", { class: "tile-meta", text: "—" });
    const baseEqRmse = el("div", { class: "tile-meta", text: "—" });

    // Panel 2: Aligned comparison matrix (compact ref strip + TopNMF + Baseline)
    const refStripGrid = el("div", { class: "tile-grid cols-5 ref-strip-grid" });
    const topGrid = el("div", { class: "tile-grid cols-5" });
    const baseGrid = el("div", { class: "tile-grid cols-5" });
    const topTitleLabel = el("span", { class: "basis-row-name", text: "TopNMF (with PH penalty)" });
    const topSub = el("span", { class: "sub" });
    const baseTitleLabel = el("span", { class: "basis-row-name" });
    const baseSub = el("span", { class: "sub" });
    const loopLegend = el("span", { class: "loop-legend" }, el("i", { style: "background:#cbe4fa;border:1px solid #8cb8de" }), "Enclosed loop interior (H₁ target)");
    const tickLegend = el("span", { class: "loop-legend" }, el("i", { style: "background:#d05c18;width:12px;height:4px;border-radius:1px" }), "Row-16 edge ticks (unobserved in X)");

    // Panel 3: PD overlay + curves + readout
    const pdCanvas = el("canvas", { role: "img", "aria-label": "Persistence diagram comparing TopNMF and Baseline for the selected component" });
    const pdTitle = el("span", { class: "sub" });
    const recCanvas = el("canvas", { role: "img", "aria-label": "Atom recovery over snapshots" });
    const rmseCanvas = el("canvas", { role: "img", "aria-label": "Observed training RMSE over snapshots" });
    const factsList = el("ul", { class: "facts" });
    const codeBox = el("pre", { class: "code" });

    viewsRoot.append(
      el("div", { class: "panel" },
        el("h3", {}, el("span", { text: "1. Observed syllables (X) and additive decomposition" }), eqTitle),
        el("div", { class: "decomp-top" },
          el("div", { class: "decomp-inputs" },
            inputGrid,
            el("div", { class: "caption", text: "Click any syllable (2 × 3) to see how W·H builds it." })
          ),
          el("div", { class: "decomp-eq" },
            el("div", { class: "eq-row" },
              el("div", { class: "eq-row-label" }, el("b", { text: "TopNMF" })),
              el("div", { class: "eq-recon" },
                el("div", { class: "tile-canvas-wrap" }, topEqRecon),
                el("div", { class: "tile-label", text: "W·H" }),
                topEqRmse
              ),
              el("span", { class: "eq-op", text: "≈" }),
              topEqWrap
            ),
            el("div", { class: "eq-row" },
              el("div", { class: "eq-row-label" }, el("b", { text: "Baseline" })),
              el("div", { class: "eq-recon" },
                el("div", { class: "tile-canvas-wrap" }, baseEqRecon),
                el("div", { class: "tile-label", text: "W·H" }),
                baseEqRmse
              ),
              el("span", { class: "eq-op", text: "≈" }),
              baseEqWrap
            ),
            eqSummary
          )
        )
      ),
      el("div", { class: "panel" },
        el("h3", {}, el("span", { text: "2. Learned basis components (H) — aligned to the same 5 columns" }), el("span", { class: "sub", text: "click any component to inspect its diagram" })),
        el("div", { class: "ref-strip" },
          el("div", { class: "ref-strip-head", text: "True jamo (unseen during fitting — used only to align columns & measure recovery)" }),
          refStripGrid
        ),
        el("div", { class: "basis-block" },
          el("div", { class: "basis-row-head" }, topTitleLabel, topSub),
          topGrid
        ),
        el("div", { class: "basis-block" },
          el("div", { class: "basis-row-head" }, baseTitleLabel, baseSub),
          baseGrid
        ),
        el("div", { class: "legend" },
          el("span", {}, el("i", { style: "background:#143868" }), "Primary connected stroke"),
          el("span", {}, el("i", { style: "background:#d05c18" }), "Disconnected fragment (penalized by H₀)"),
          loopLegend,
          tickLegend,
          el("span", {}, el("i", { style: "background:#2f6fb3" }), "○ creator (birth)"),
          el("span", {}, el("i", { class: "sq", style: "background:#d0661f" }), "□ destroyer (death)")
        )
      ),
      el("div", { class: "row" },
        el("div", { class: "stack" },
          el("div", { class: "row equal" },
            el("div", { class: "panel" },
              el("h3", {}, el("span", { text: "Atom recovery (cosine match)" }), el("span", { class: "sub", text: "solid: TopNMF · dashed: Baseline" })),
              recCanvas
            ),
            el("div", { class: "panel" },
              el("h3", {}, el("span", { text: "Training RMSE (observed)" }), el("span", { class: "sub", text: "lower is better" })),
              rmseCanvas
            )
          ),
          el("div", { class: "readout" },
            el("div", { class: "panel" }, el("h3", { text: "Current iterate" }), factsList),
            el("div", { class: "panel" }, el("h3", { text: "Corresponding Python configuration" }), codeBox)
          )
        ),
        el("div", { class: "panel" },
          el("h3", {}, el("span", { text: "3. Persistence diagram" }), pdTitle),
          pdCanvas,
          el("div", { class: "legend" },
            el("span", {}, el("i", { style: "background:#2f6fb3" }), "TopNMF H₀"),
            el("span", {}, el("i", { class: "sq", style: "background:#d0661f" }), "TopNMF H₁"),
            el("span", {}, el("i", { style: "background:#fff;border:1.5px solid #8a939e" }), "Baseline (hollow)")
          )
        )
      )
    );

    const makeBasisTiles = (gridEl, count, onClick) => {
      gridEl.replaceChildren();
      return Array.from({ length: count }, (_, idx) => {
        const cvs = el("canvas");
        const wrap = el("div", { class: "tile-canvas-wrap" }, cvs);
        const label = el("div", { class: "tile-label", text: `Comp. ${idx + 1}` });
        const meta = el("div", { class: "tile-meta", text: "—" });
        const card = el("button", { type: "button", class: "tile", onclick: () => onClick(idx) },
          wrap, label, meta
        );
        gridEl.append(card);
        return { card, wrap, cvs, label, meta };
      });
    };

    const makeEqCards = (wrapEl, count) => {
      wrapEl.replaceChildren();
      const cards = [];
      for (let idx = 0; idx < count; idx++) {
        if (idx > 0) wrapEl.append(el("span", { class: "eq-op plus", text: "+" }));
        const cvs = el("canvas");
        const wBadge = el("div", { class: "eq-weight", text: "0.00×" });
        const card = el("button", {
          type: "button",
          class: "eq-card",
          onclick: () => { state.selectedAtom = idx; render(lastSnap); },
        },
          wBadge,
          el("div", { class: "tile-canvas-wrap" }, cvs),
          el("div", { class: "eq-idx", text: `H${idx + 1}` })
        );
        wrapEl.append(card);
        cards.push({ card, cvs, wBadge });
      }
      return cards;
    };

    let refTiles = [], topTiles = [], baseTiles = [], inTiles = [];
    let topEqCards = [], baseEqCards = [];

    function rebuildTiles() {
      const k = curData.n_components;
      const isOcc = state.preset === "hangul_occluded";
      refStripGrid.replaceChildren();
      refTiles = Array.from({ length: k }, (_, idx) => {
        const cvs = el("canvas");
        const [tb0, tb1] = curData.targets[idx];
        const card = el("button", {
          type: "button",
          class: "ref-tile",
          onclick: () => { state.selectedAtom = idx; render(lastSnap); },
        },
          el("div", { class: "ref-canvas-wrap" }, cvs),
          el("div", { class: "ref-label", text: curData.atom_labels[idx] }),
          el("div", { class: "ref-target", text: targetText(tb0, tb1, isOcc) })
        );
        refStripGrid.append(card);
        return { card, cvs };
      });
      topTiles = makeBasisTiles(topGrid, k, idx => { state.selectedAtom = idx; render(lastSnap); });
      baseTiles = makeBasisTiles(baseGrid, k, idx => { state.selectedAtom = idx; render(lastSnap); });
      topEqCards = makeEqCards(topEqWrap, k);
      baseEqCards = makeEqCards(baseEqWrap, k);

      const romans = PRESET_ROMAN[state.preset] || [];
      inputGrid.replaceChildren();
      inTiles = Array.from({ length: 6 }, (_, idx) => {
        const cvs = el("canvas");
        const rawLab = curData.sample_labels[idx].replace(/ #1$/, "");
        const labText = romans[idx] ? `${rawLab} ${romans[idx]}` : curData.sample_labels[idx];
        const card = el("button", {
          type: "button",
          class: "tile input-tile",
          onclick: () => { state.selectedSample = idx; render(lastSnap); },
        },
          el("div", { class: "tile-canvas-wrap" }, cvs),
          el("div", { class: "tile-label", text: labText })
        );
        inputGrid.append(card);
        return { card, cvs, labText };
      });

      baseTitleLabel.textContent = isOcc ? "TV-NMF (matched TV, λ = 0)" : "Plain NMF (λ = 0, same initialization)";
      loopLegend.hidden = !isOcc;
      tickLegend.hidden = !isOcc;
    }

    function updateCode() {
      if (state.preset === "hangul_clean") {
        codeBox.textContent =
`filt = DirectFiltration(CubicalComplex(superlevel=True, mode="V", max_dimension=0), shape=(32, 32))
reg = PersistenceRegularizer(filt, lambda d: total_squared_persistence(d, (0,)),
                             weight=${state.weight.toFixed(3)}, reduction="mean")
model = TopologicalNMF(5, regularizers=[reg],
    optimization=OptimizationConfig(max_iter=${state.maxIter}, learning_rate=${state.lr}, init="${state.init}", patience=0),
    random_state=${state.seed}).fit(X)  # browser uses Mulberry32 RNG`;
      } else {
        codeBox.textContent =
`# make_h1_target_penalty is defined in docs/persistence.md
filt = DirectFiltration(CubicalComplex(superlevel=True, mode="T"), shape=(32, 32))
model = TopologicalNMF(5, regularizers=[
    TotalVariationRegularizer(weight=${state.tvWeight.toFixed(4)}, shape=(32, 32)),
    CallableRegularizer(make_h1_target_penalty(filt, (1, 1, 0, 0, 0)),
        weight=${state.weight.toFixed(3)}, factor="components", scale_degree=0,
        start_iteration=60, ramp_iterations=80),
], optimization=OptimizationConfig(max_iter=${state.maxIter}, learning_rate=${state.lr},
    init="${state.init}", weight_scale="data", patience=0), random_state=${state.seed}).fit(X_obs, mask=obs_mask)
# browser uses shared Adam lr on W and H and Mulberry32 RNG`;
      }
    }

    function render(snap) {
      if (!snap) return;
      lastSnap = snap;
      const [R, C] = curData.shape;
      const d = R * C;
      const k = curData.n_components;
      const mode = curData.mode;
      const isOcc = state.preset === "hangul_occluded";
      const guideRow = isOcc ? 16 : null;

      // Reference strip
      for (let i = 0; i < k; i++) {
        drawComponentCanvas(refTiles[i].cvs, refAtoms, i * d, R, C, { mode: "components", threshold: 0.45, connectivity: mode, guideRow });
        refTiles[i].card.classList.toggle("selected", i === state.selectedAtom);
      }

      // Aligned basis matrix
      let matchTop = 0, matchBase = 0;
      const topBettis = [], baseBettis = [];
      for (let i = 0; i < k; i++) {
        const [tb0, tb1] = curData.targets[i];
        const bTop = S.bettiT(snap.top.H, i * d, R, C, mode, state.threshold);
        topBettis.push(bTop);
        const bt = topoBadge(bTop[0], bTop[1], tb0, tb1, isOcc);
        if (bt.ok) matchTop++;
        drawComponentCanvas(topTiles[i].cvs, snap.top.H, i * d, R, C, { mode: state.viewMode, threshold: state.threshold, connectivity: mode, guideRow });
        topTiles[i].label.textContent = `Comp. ${i + 1}`;
        topTiles[i].meta.textContent = bt.text;
        topTiles[i].meta.className = `tile-meta ${bt.ok ? "ok" : "bad"}`;
        topTiles[i].card.classList.toggle("selected", i === state.selectedAtom);
        const phTop = snap.top.diagrams[i];
        const leadTop = isOcc && phTop && phTop.h1.length > 0 && tb1 === 1 ? phTop.h1[0] : phTop?.h0[0];
        updateCritMarks(topTiles[i].wrap, leadTop, R, C, state.showCrit);

        const bBase = S.bettiT(snap.base.H, i * d, R, C, mode, state.threshold);
        baseBettis.push(bBase);
        const bb = topoBadge(bBase[0], bBase[1], tb0, tb1, isOcc);
        if (bb.ok) matchBase++;
        drawComponentCanvas(baseTiles[i].cvs, snap.base.H, i * d, R, C, { mode: state.viewMode, threshold: state.threshold, connectivity: mode, guideRow });
        baseTiles[i].label.textContent = `Comp. ${i + 1}`;
        baseTiles[i].meta.textContent = bb.text;
        baseTiles[i].meta.className = `tile-meta ${bb.ok ? "ok" : "bad"}`;
        baseTiles[i].card.classList.toggle("selected", i === state.selectedAtom);
        const phBase = snap.base.diagrams[i];
        const leadBase = isOcc && phBase && phBase.h1.length > 0 && tb1 === 1 ? phBase.h1[0] : phBase?.h0[0];
        updateCritMarks(baseTiles[i].wrap, leadBase, R, C, state.showCrit);
      }

      const warmupNote = isOcc && snap.iter < 60 ? " · TV warm-up until iter 60" : "";
      topSub.textContent = `iter ${snap.iter} · recovery ${fmt(snap.top.recovery, 3)} · ${matchTop}/${k} topology match${warmupNote}`;
      baseSub.textContent = `iter ${snap.iter} · recovery ${fmt(snap.base.recovery, 3)} · ${matchBase}/${k} topology match`;

      // Input 2x3 table
      for (let i = 0; i < inTiles.length; i++) {
        drawGridCanvas(inTiles[i].cvs, XDisplay || XFull, i * d, R, C, { mode: "intensity", mask: curPermMask });
        inTiles[i].card.classList.toggle("selected", i === state.selectedSample);
      }

      // Live additive decomposition of selected syllable
      const si = state.selectedSample;
      const selLab = inTiles[si]?.labText || curData.sample_labels[si];
      eqTitle.textContent = `Syllable ${selLab} — X[${si + 1}] ≈ Σ W[${si + 1}, j] · H[j]`;
      const topSerr = sampleRmse(snap.top.pred, XDisplay || XFull, curMask, si, d);
      const baseSerr = sampleRmse(snap.base.pred, XDisplay || XFull, curMask, si, d);
      drawGridCanvas(topEqRecon, snap.top.pred, si * d, R, C, { mode: "intensity", mask: curPermMask });
      drawGridCanvas(baseEqRecon, snap.base.pred, si * d, R, C, { mode: "intensity", mask: curPermMask });
      topEqRmse.textContent = `err ${fmt(topSerr, 3)}`;
      baseEqRmse.textContent = `err ${fmt(baseSerr, 3)}`;

      let topActive = 0, topFrag = 0, baseActive = 0, baseFrag = 0;
      for (let j = 0; j < k; j++) {
        const wT = snap.top.W[si * k + j];
        const actT = wT >= 0.08;
        if (actT) {
          topActive++;
          if (topBettis[j][0] > 1 || topBettis[j][1] !== curData.targets[j][1]) topFrag++;
        }
        topEqCards[j].wBadge.textContent = `${wT.toFixed(2)}×`;
        topEqCards[j].card.classList.toggle("inactive", !actT);
        topEqCards[j].card.classList.toggle("selected", j === state.selectedAtom);
        drawComponentCanvas(topEqCards[j].cvs, snap.top.H, j * d, R, C, { mode: state.viewMode, threshold: state.threshold, connectivity: mode, guideRow });

        const wB = snap.base.W[si * k + j];
        const actB = wB >= 0.08;
        if (actB) {
          baseActive++;
          if (baseBettis[j][0] > 1 || baseBettis[j][1] !== curData.targets[j][1]) baseFrag++;
        }
        baseEqCards[j].wBadge.textContent = `${wB.toFixed(2)}×`;
        baseEqCards[j].card.classList.toggle("inactive", !actB);
        baseEqCards[j].card.classList.toggle("selected", j === state.selectedAtom);
        drawComponentCanvas(baseEqCards[j].cvs, snap.base.H, j * d, R, C, { mode: state.viewMode, threshold: state.threshold, connectivity: mode, guideRow });
      }
      const topDesc = topFrag === 0 ? `${topActive} matching part${topActive === 1 ? "" : "s"}` : `${topActive} part${topActive === 1 ? "" : "s"} (${topFrag} mismatched)`;
      const baseDesc = baseFrag === 0 ? `${baseActive} matching part${baseActive === 1 ? "" : "s"}` : `${baseActive} part${baseActive === 1 ? "" : "s"} (${baseFrag} mismatched)`;
      eqSummary.textContent = `Active weights (≥ 0.08) for ${selLab}: TopNMF uses ${topDesc} (RMSE ${fmt(topSerr, 3)}); Baseline uses ${baseDesc} (RMSE ${fmt(baseSerr, 3)}).`;

      // Persistence diagram overlay (TopNMF solid vs Baseline hollow)
      pdTitle.textContent = `Comp. ${state.selectedAtom + 1} · ref ${curData.atom_labels[state.selectedAtom]}`;
      drawSuperlevelDiagram(pdCanvas, snap.top.diagrams[state.selectedAtom], {
        basePh: snap.base.diagrams[state.selectedAtom],
        threshold: state.threshold,
      });

      drawLinePanel(recCanvas, [
        { x: null, y: snap.top.histRec, color: "#2f6fb3", width: 2 },
        { x: null, y: snap.base.histRec, color: "#8a939e", dash: [4, 3], width: 1.6 },
      ], { yRange: [0.35, 1.02], xLabel: "snapshot" });
      drawLinePanel(rmseCanvas, [
        { x: null, y: snap.top.histRmse, color: "#2f6fb3", width: 2 },
        { x: null, y: snap.base.histRmse, color: "#8a939e", dash: [4, 3], width: 1.6 },
      ], { xLabel: "snapshot" });

      factsList.innerHTML = [
        ["Iteration", `${snap.iter} / ${state.maxIter}`],
        ["TopNMF recovery", fmt(snap.top.recovery, 4)],
        ["Baseline recovery", fmt(snap.base.recovery, 4)],
        ["Topology match", `${matchTop}/${k} vs ${matchBase}/${k}`],
        ["Topo penalty (raw)", fmt(snap.top.topoPenalty ?? snap.top.penalty, 4)],
        isOcc ? ["Held-out RMSE (clean)", `${fmt(snap.top.unobsRmse, 4)} vs ${fmt(snap.base.unobsRmse, 4)}`] : ["Observed RMSE", `${fmt(snap.top.rmse, 4)} vs ${fmt(snap.base.rmse, 4)}`],
      ].map(([l, v]) => `<li><span>${l}</span><b>${v}</b></li>`).join("");

      updateCode();
      if (activeTab === "characters") {
        const st = snap.iter >= state.maxIter ? "ready" : state.running ? "busy" : "paused";
        setStatus(st, `iter ${snap.iter}/${state.maxIter} · topology ${matchTop}/${k} vs ${matchBase}/${k} · rec ${fmt(snap.top.recovery, 3)}`);
      }
    }

    const runner = createRunner(snap => {
      render(snap);
      if (state.running && activeTab === "characters" && snap.iter < state.maxIter) {
        rafId = requestAnimationFrame(() => runner.step(Math.min(state.speed, state.maxIter - snap.iter)));
      } else if (snap.iter >= state.maxIter) {
        state.running = false;
        refreshControls();
      }
    }, err => setStatus("error", err));

    function reset() {
      cancelAnimationFrame(rafId);
      curData = SITE[state.preset];
      const [R, C] = curData.shape;
      const d = R * C;
      XFull = S.decodeU8B64(curData.X_b64, curData.X_max);
      XCleanEval = curData.X_clean_b64 ? S.decodeU8B64(curData.X_clean_b64, curData.X_max) : XFull;
      refAtoms = S.decodeU8B64(curData.atoms_b64, 1.0);
      curMask = null;
      curPermMask = null;

      let Xuse = XFull;
      let task = "hangul_h0";
      let startIter = 0, rampIter = 0, weightScale = "absolute", baseTvWeight = 0;
      if (state.preset === "hangul_occluded") {
        curPermMask = S.decodeMaskB64(curData.permanent_mask_b64);
        const fd = S.decodeMaskB64(curData.frame_drop_b64);
        curMask = new Uint8Array(curData.n_samples * d);
        Xuse = new Float64Array(XFull.length);
        for (let i = 0; i < curData.n_samples; i++) {
          for (let j = 0; j < d; j++) {
            const m = curPermMask[j] & fd[i * d + j];
            curMask[i * d + j] = m;
            Xuse[i * d + j] = m ? XFull[i * d + j] : 0;
          }
        }
        task = "h1_target";
        startIter = 60;
        rampIter = 80;
        weightScale = "data";
        baseTvWeight = state.tvWeight;
      }

      XDisplay = Xuse;
      if (state.preset === "hangul_clean") {
        state.selectedSample = 3; // 갸 (gya)
        state.selectedAtom = 4;   // ㅑ (ya)
      } else {
        state.selectedSample = 0; // 아 #1 (a)
        state.selectedAtom = 0;   // ㅇ (ng)
      }
      rebuildTiles();
      state.running = true;
      refreshControls();
      runner.init({
        task,
        n: curData.n_samples,
        d,
        k: curData.n_components,
        R,
        C,
        mode: curData.mode,
        X: Xuse,
        XClean: XCleanEval,
        mask: curMask,
        ref: refAtoms,
        h1Targets: curData.h1_targets || null,
        weight: state.weight,
        tvWeight: state.preset === "hangul_occluded" ? state.tvWeight : 0,
        baseTvWeight,
        baseMatchesTv: state.preset === "hangul_occluded",
        weightScale,
        lr: state.lr,
        startIter,
        rampIter,
        init: state.init,
        seed: state.seed,
        constraint: "unit_max",
        threshold: state.threshold,
      });
    }

    function pause() {
      state.running = false;
      cancelAnimationFrame(rafId);
      refreshControls();
    }

    const refreshControls = buildControls(controlsRoot, state, [
      { type: "heading", label: "Dataset" },
      { type: "select", key: "preset", label: "Syllables", options: [
        ["hangul_clean", "가 다 라 갸 댜 랴 (clean, H₀)"],
        ["hangul_occluded", "아 마 가 야 먀 갸 (row 16 masked)"],
      ]},
      { type: "buttons", buttons: [
        { primary: true, label: st => (st.running ? "Pause" : "Run"), action: () => {
          if (state.running) pause();
          else if (lastSnap && lastSnap.iter < state.maxIter) {
            state.running = true;
            runner.step(Math.min(state.speed, state.maxIter - lastSnap.iter));
          } else {
            reset();
          }
        }},
        { label: "Step +1", action: () => { pause(); runner.step(1); } },
        { label: "Reset", action: reset },
      ]},
      { type: "slider", key: "speed", label: "Steps / frame", min: 1, max: 20, step: 1, fmt: v => String(v) },
      { type: "heading", label: "Regularization" },
      { type: "slider", key: "weight", label: "PH weight λ", min: 0, max: 0.20, step: 0.005, fmt: v => v.toFixed(3) },
      { type: "slider", key: "tvWeight", label: "TV weight (occluded)", min: 0, max: 0.004, step: 0.0001, fmt: v => v.toFixed(4), disabled: st => st.preset !== "hangul_occluded" },
      { type: "slider", key: "lr", label: "Learning rate", min: 0.002, max: 0.025, step: 0.001, fmt: v => v.toFixed(3) },
      { type: "heading", label: "Initialization" },
      { type: "segment", key: "init", options: [["nndsvda", "NNDSVDa"], ["nndsvdar", "NNDSVDar"], ["random", "Random"]] },
      { type: "select", key: "seed", label: "Random seed", numeric: true, options: [["0", "0"], ["1", "1"], ["2", "2"]] },
      { type: "heading", label: "Display" },
      { type: "segment", key: "viewMode", options: [["components", "Components"], ["intensity", "Grayscale"], ["binary", "Binary"]] },
      { type: "slider", key: "threshold", label: "Threshold t", min: 0.1, max: 0.8, step: 0.01, fmt: v => v.toFixed(2) },
      { type: "checkbox", key: "showCrit", label: "Show creator ○ / destroyer □" },
      { type: "note", text: st => st.preset === "hangul_clean"
        ? "Clean 32×32 syllables split at col 21 into 5 exact jamo. Baseline is plain NMF (λ = 0)."
        : "24 noisy exposures with row 16 permanently missing (12% per-frame dropout). Baseline is TV-NMF with matched TV weight." },
    ], key => {
      if (key === "preset") {
        if (state.preset === "hangul_clean") {
          state.weight = 0.08; state.tvWeight = 0; state.lr = 0.012; state.init = "nndsvda"; state.maxIter = 650; state.threshold = 0.35;
        } else {
          state.weight = 0.10; state.tvWeight = 0.0010; state.lr = 0.014; state.init = "nndsvdar"; state.maxIter = 650; state.threshold = 0.40;
        }
        reset();
      } else if (key === "init" || key === "seed") {
        reset();
      } else if (key === "weight" || key === "tvWeight" || key === "lr") {
        runner.setParams({
          weight: state.weight,
          tvWeight: state.preset === "hangul_occluded" ? state.tvWeight : 0,
          lr: state.lr,
        });
        updateCode();
      } else if (key === "threshold") {
        runner.setParams({ threshold: state.threshold });
        render(lastSnap);
      } else {
        render(lastSnap);
      }
    });

    controllers.characters = {
      get started() { return started; },
      pause,
      redraw() { if (lastSnap) render(lastSnap); },
      activate() {
        if (!started) {
          started = true;
          reset();
        } else {
          render(lastSnap);
        }
      },
    };
  }

  /* ============================================= Tab 2: Incomplete shapes */

  function initInpainting() {
    const controlsRoot = $("#inpainting-controls");
    const viewsRoot = $("#inpainting-views");
    const rg = SITE.rings;
    const [R, C] = rg.shape;
    const d = R * C;
    const XClean = S.decodeU8B64(rg.X_b64, rg.X_max);
    const refAtoms = S.decodeU8B64(rg.atoms_b64, 1.0);
    const frameDrop = S.decodeMaskB64(rg.frame_drop_b64);
    const defaultPerm = S.decodeMaskB64(rg.permanent_mask_b64);
    let permMask = new Uint8Array(defaultPerm);

    const state = {
      weight: 0.12,
      tvWeight: 0.003,
      lr: 0.015,
      seed: 0,
      speed: 8,
      maxIter: 700,
      viewMode: "intensity",
      threshold: 0.40,
      selectedAtom: 0,
      brush: "mask",
      running: false,
    };
    let lastSnap = null, rafId = null, started = false;

    const maskCanvas = el("canvas", { class: "mask-canvas", width: C, height: R, role: "img", "aria-label": "Interactive detector mask; drag to mask or reveal pixels" });
    const maskInfo = el("span", { class: "sub" });
    const topGrid = el("div", { class: "tile-grid cols-4" });
    const baseGrid = el("div", { class: "tile-grid cols-4" });
    const topSub = el("span", { class: "sub" });
    const baseSub = el("span", { class: "sub" });
    const pdCanvas = el("canvas", { role: "img", "aria-label": "H1 persistence diagram of the selected shape" });
    const pdTitle = el("span", { class: "sub" });
    const unobsCanvas = el("canvas", { role: "img", "aria-label": "Held-out pixel RMSE against noisy frames over snapshots" });
    const recCanvas = el("canvas", { role: "img", "aria-label": "Atom recovery over snapshots" });
    const factsList = el("ul", { class: "facts" });
    const codeBox = el("pre", { class: "code" });

    viewsRoot.append(
      el("div", { class: "row" },
        el("div", { class: "stack" },
          el("div", { class: "panel" },
            el("h3", {}, el("span", { text: "TopNMF (TV + H₀/H₁ target)" }), topSub),
            topGrid
          ),
          el("div", { class: "panel" },
            el("h3", {}, el("span", { text: "TV-NMF (matched TV weight)" }), baseSub),
            baseGrid
          )
        ),
        el("div", { class: "stack" },
          el("div", { class: "panel" },
            el("h3", {}, el("span", { text: "Detector mask (drag to edit)" }), maskInfo),
            el("div", { class: "mask-editor-wrap" }, maskCanvas),
            el("div", { class: "buttons", style: "margin-top:8px;justify-content:center" },
              el("button", { type: "button", class: "btn", text: "Cross strip", onclick: () => { permMask = new Uint8Array(defaultPerm); drawMaskEditor(); reset(); } }),
              el("button", { type: "button", class: "btn", text: "Vertical band", onclick: () => {
                permMask.fill(1);
                for (let r = 1; r < R - 1; r++) for (let c = 8; c < 11; c++) permMask[r * C + c] = 0;
                drawMaskEditor(); reset();
              }}),
              el("button", { type: "button", class: "btn", text: "Clear", onclick: () => { permMask.fill(1); drawMaskEditor(); reset(); } })
            )
          ),
          el("div", { class: "panel" },
            el("h3", {}, el("span", { text: "H₁ diagram (T-construction)" }), pdTitle),
            pdCanvas
          )
        )
      ),
      el("div", { class: "row equal" },
        el("div", { class: "panel" },
          el("h3", {}, el("span", { text: "Held-out RMSE (vs noisy)" }), el("span", { class: "sub", text: "solid: TopNMF · dashed: TV-NMF" })),
          unobsCanvas
        ),
        el("div", { class: "panel" },
          el("h3", {}, el("span", { text: "Atom recovery" }), el("span", { class: "sub", text: "targets: (1,1), (1,1), (1,0), (1,0)" })),
          recCanvas
        )
      ),
      el("div", { class: "readout" },
        el("div", { class: "panel" }, el("h3", { text: "Current iterate" }), factsList),
        el("div", { class: "panel" }, el("h3", { text: "Corresponding Python configuration" }), codeBox)
      )
    );

    const makeTiles = (gridEl) => rg.atom_labels.map((lab, idx) => {
      const cvs = el("canvas");
      const wrap = el("div", { class: "tile-canvas-wrap" }, cvs);
      const meta = el("div", { class: "tile-meta", text: "—" });
      const card = el("button", { type: "button", class: "tile", onclick: () => { state.selectedAtom = idx; render(lastSnap); } },
        wrap, el("div", { class: "tile-label", text: lab }), meta
      );
      gridEl.append(card);
      return { card, wrap, cvs, meta };
    });
    const topTiles = makeTiles(topGrid);
    const baseTiles = makeTiles(baseGrid);

    function drawMaskEditor() {
      let unobs = 0;
      const ctx = maskCanvas.getContext("2d");
      const img = ctx.createImageData(C, R);
      for (let i = 0; i < d; i++) {
        const obs = permMask[i] === 1;
        if (!obs) unobs++;
        // Show faint sum of reference atoms underneath mask
        let bg = 0;
        for (let k = 0; k < 4; k++) bg = Math.max(bg, refAtoms[k * d + i]);
        const g = Math.round((1 - 0.55 * bg) * 255);
        const o = i * 4;
        if (obs) { img.data[o] = g; img.data[o + 1] = g; img.data[o + 2] = g; img.data[o + 3] = 255; }
        else { img.data[o] = 208; img.data[o + 1] = 102; img.data[o + 2] = 31; img.data[o + 3] = 255; }
      }
      ctx.putImageData(img, 0, 0);
      maskInfo.textContent = `${unobs}/${d} unobs. px`;
    }

    let painting = false;
    function paintAt(ev) {
      const rect = maskCanvas.getBoundingClientRect();
      const c = Math.floor(((ev.clientX - rect.left) / rect.width) * C);
      const r = Math.floor(((ev.clientY - rect.top) / rect.height) * R);
      if (r < 0 || r >= R || c < 0 || c >= C) return;
      permMask[r * C + c] = state.brush === "mask" ? 0 : 1;
      drawMaskEditor();
    }
    function finishPaint() { if (painting) { painting = false; reset(); } }
    maskCanvas.addEventListener("pointerdown", e => { painting = true; maskCanvas.setPointerCapture(e.pointerId); paintAt(e); });
    maskCanvas.addEventListener("pointermove", e => { if (painting) paintAt(e); });
    maskCanvas.addEventListener("pointerup", finishPaint);
    maskCanvas.addEventListener("pointercancel", finishPaint);

    function render(snap) {
      if (!snap) return;
      lastSnap = snap;
      topSub.textContent = `iter ${snap.iter} · unobs ${fmt(snap.top.unobsRmse, 3)} · rec ${fmt(snap.top.recovery, 3)}`;
      baseSub.textContent = `iter ${snap.iter} · unobs ${fmt(snap.base.unobsRmse, 3)} · rec ${fmt(snap.base.recovery, 3)}`;
      for (let i = 0; i < 4; i++) {
        const [tb0, tb1] = rg.targets[i];
        const bt = S.bettiT(snap.top.H, i * d, R, C, "T", state.threshold);
        const bb = S.bettiT(snap.base.H, i * d, R, C, "T", state.threshold);
        drawGridCanvas(topTiles[i].cvs, snap.top.H, i * d, R, C, { mode: state.viewMode, threshold: state.threshold, mask: permMask });
        topTiles[i].meta.textContent = `β=(${bt[0]},${bt[1]})`;
        topTiles[i].meta.className = `tile-meta ${bt[0] === tb0 && bt[1] === tb1 ? "ok" : "bad"}`;
        topTiles[i].card.classList.toggle("selected", i === state.selectedAtom);
        updateCritMarks(topTiles[i].wrap, snap.top.diagrams[i].h1[0], R, C, tb1 === 1);

        drawGridCanvas(baseTiles[i].cvs, snap.base.H, i * d, R, C, { mode: state.viewMode, threshold: state.threshold, mask: permMask });
        baseTiles[i].meta.textContent = `β=(${bb[0]},${bb[1]})`;
        baseTiles[i].meta.className = `tile-meta ${bb[0] === tb0 && bb[1] === tb1 ? "ok" : "bad"}`;
        baseTiles[i].card.classList.toggle("selected", i === state.selectedAtom);
        updateCritMarks(baseTiles[i].wrap, snap.base.diagrams[i].h1[0], R, C, tb1 === 1);
      }
      pdTitle.textContent = rg.atom_labels[state.selectedAtom];
      drawSuperlevelDiagram(pdCanvas, snap.top.diagrams[state.selectedAtom], { threshold: state.threshold });
      drawLinePanel(unobsCanvas, [
        { y: snap.top.histExtra, color: "#2f6fb3", width: 2 },
        { y: snap.base.histExtra, color: "#8a939e", dash: [4, 3], width: 1.6 },
      ], { xLabel: "snapshot" });
      drawLinePanel(recCanvas, [
        { y: snap.top.histRec, color: "#2f6fb3", width: 2 },
        { y: snap.base.histRec, color: "#8a939e", dash: [4, 3], width: 1.6 },
      ], { yRange: [0.5, 1.02], xLabel: "snapshot" });
      factsList.innerHTML = [
        ["Iteration", `${snap.iter} / ${state.maxIter}`],
        ["Held-out RMSE (TopNMF)", fmt(snap.top.unobsRmse, 4)],
        ["Held-out RMSE (TV-NMF)", fmt(snap.base.unobsRmse, 4)],
        ["TopNMF recovery", fmt(snap.top.recovery, 4)],
        ["TV-NMF recovery", fmt(snap.base.recovery, 4)],
      ].map(([l, v]) => `<li><span>${l}</span><b>${v}</b></li>`).join("");
      codeBox.textContent =
`# make_h1_target_penalty is defined in docs/persistence.md
filt = DirectFiltration(CubicalComplex(superlevel=True, mode="T"), shape=(20, 20))
model = TopologicalNMF(4, regularizers=[
    TotalVariationRegularizer(weight=${state.tvWeight.toFixed(4)}, shape=(20, 20)),
    CallableRegularizer(make_h1_target_penalty(filt, (1, 1, 0, 0)),
        weight=${state.weight.toFixed(3)}, factor="components", scale_degree=0,
        start_iteration=50, ramp_iterations=60),
], optimization=OptimizationConfig(max_iter=${state.maxIter}, learning_rate=${state.lr},
    init="nndsvdar", weight_scale="data", patience=0), random_state=${state.seed}).fit(X_obs, mask=obs_mask)
# browser uses shared Adam lr on W and H and Mulberry32 RNG`;
      if (activeTab === "inpainting") {
        setStatus(snap.iter >= state.maxIter ? "ready" : state.running ? "busy" : "paused",
          `iter ${snap.iter}/${state.maxIter} · unobs RMSE ${fmt(snap.top.unobsRmse, 3)} vs ${fmt(snap.base.unobsRmse, 3)}`);
      }
    }

    const runner = createRunner(snap => {
      render(snap);
      if (state.running && activeTab === "inpainting" && snap.iter < state.maxIter) {
        rafId = requestAnimationFrame(() => runner.step(Math.min(state.speed, state.maxIter - snap.iter)));
      } else if (snap.iter >= state.maxIter) {
        state.running = false;
        refreshControls();
      }
    }, err => setStatus("error", err));

    function reset() {
      cancelAnimationFrame(rafId);
      const mask = new Uint8Array(rg.n_samples * d);
      const Xobs = new Float64Array(XClean.length);
      for (let i = 0; i < rg.n_samples; i++) {
        for (let j = 0; j < d; j++) {
          const m = permMask[j] & frameDrop[i * d + j];
          mask[i * d + j] = m;
          Xobs[i * d + j] = m ? XClean[i * d + j] : 0;
        }
      }
      state.running = true;
      refreshControls();
      runner.init({
        task: "h1_target", n: rg.n_samples, d, k: 4, R, C, mode: "T",
        X: Xobs, XClean, mask, ref: refAtoms, h1Targets: rg.h1_targets,
        weight: state.weight, tvWeight: state.tvWeight, baseTvWeight: state.tvWeight, baseMatchesTv: true,
        weightScale: "data", lr: state.lr, startIter: 50, rampIter: 60,
        init: "nndsvdar", seed: state.seed, constraint: "unit_max", threshold: state.threshold,
      });
    }

    function pause() {
      state.running = false;
      cancelAnimationFrame(rafId);
      refreshControls();
    }

    const refreshControls = buildControls(controlsRoot, state, [
      { type: "heading", label: "Optimization" },
      { type: "buttons", buttons: [
        { primary: true, label: st => (st.running ? "Pause" : "Run"), action: () => {
          if (state.running) pause();
          else if (lastSnap && lastSnap.iter < state.maxIter) { state.running = true; runner.step(Math.min(state.speed, state.maxIter - lastSnap.iter)); }
          else reset();
        }},
        { label: "Step +1", action: () => { pause(); runner.step(1); } },
        { label: "Reset", action: reset },
      ]},
      { type: "slider", key: "speed", label: "Steps / frame", min: 1, max: 20, step: 1, fmt: v => String(v) },
      { type: "heading", label: "Mask brush" },
      { type: "segment", key: "brush", options: [["mask", "Mask px"], ["unmask", "Reveal px"]] },
      { type: "heading", label: "Regularization" },
      { type: "slider", key: "weight", label: "H₀/H₁ weight λ", min: 0, max: 0.30, step: 0.01, fmt: v => v.toFixed(2) },
      { type: "slider", key: "tvWeight", label: "TV weight", min: 0, max: 0.015, step: 0.0005, fmt: v => v.toFixed(4) },
      { type: "select", key: "seed", label: "Random seed", numeric: true, options: [["0", "0"], ["1", "1"], ["2", "2"]] },
      { type: "heading", label: "Display" },
      { type: "segment", key: "viewMode", options: [["intensity", "Intensity"], ["binary", "Superlevel"]] },
      { type: "slider", key: "threshold", label: "Threshold t", min: 0.1, max: 0.8, step: 0.01, fmt: v => v.toFixed(2) },
    ], key => {
      if (key === "seed") reset();
      else if (key === "weight" || key === "tvWeight") runner.setParams({ weight: state.weight, tvWeight: state.tvWeight });
      else if (key === "threshold") { runner.setParams({ threshold: state.threshold }); render(lastSnap); }
      else render(lastSnap);
    });

    drawMaskEditor();
    controllers.inpainting = {
      get started() { return started; },
      pause,
      redraw() { if (lastSnap) render(lastSnap); },
      activate() {
        if (!started) { started = true; reset(); }
        else { render(lastSnap); }
      },
    };
  }

  /* =============================================== Tab 3: Graph cliques */

  function initGraphs() {
    const controlsRoot = $("#graphs-controls");
    const viewsRoot = $("#graphs-views");
    const cl = SITE.cliques;
    const edges0 = cl.edges.map(([u, v]) => [u - 1, v - 1]);
    const nVertices = cl.vertices.length;
    const state = {
      weight: 0.01,
      alpha: 1.0,
      lr: 0.008,
      seed: 0,
      speed: 10,
      maxIter: 800,
      showMst: true,
      running: false,
    };
    let lastSnap = null, rafId = null, started = false;

    const topSvgs = [0, 1, 2].map(() => el("div", { class: "tile" }));
    const baseSvgs = [0, 1, 2].map(() => el("div", { class: "tile" }));
    const topSub = el("span", { class: "sub" });
    const baseSub = el("span", { class: "sub" });
    const recCanvas = el("canvas");
    const cpCanvas = el("canvas");
    const codeBox = el("pre", { class: "code" });
    const factsList = el("ul", { class: "facts" });

    const svgNS = "http://www.w3.org/2000/svg";
    function buildGraphCards(arr, labels) {
      return arr.map((card, i) => {
        const svg = document.createElementNS(svgNS, "svg");
        svg.setAttribute("viewBox", "0 0 180 180");
        svg.setAttribute("class", "graph-svg");
        const meta = el("div", { class: "tile-meta", text: "—" });
        card.append(svg, el("div", { class: "tile-label", text: labels[i] }), meta);
        return { svg, meta };
      });
    }
    const topCards = buildGraphCards(topSvgs, cl.labels);
    const baseCards = buildGraphCards(baseSvgs, cl.labels);

    const obsRow = el("div", { class: "row graphs-top" });
    cl.observed.forEach((row, i) => {
      const svg = document.createElementNS(svgNS, "svg");
      svg.setAttribute("viewBox", "0 0 180 180");
      svg.setAttribute("class", "graph-svg");
      renderGraphSvg(svg, edges0, nVertices, row, null, false);
      obsRow.append(el("div", { class: "tile" }, svg, el("div", { class: "tile-label", text: `Sample ${i + 1}` })));
    });

    viewsRoot.append(
      el("div", { class: "row equal" },
        el("div", { class: "panel" },
          el("h3", {}, el("span", { text: "TopNMF components (CliqueRegularizer)" }), topSub),
          el("div", { class: "tile-grid cols-3" }, ...topSvgs),
          el("div", { class: "legend" },
            el("span", {}, el("i", { style: "background:#2f6fb3" }), "MST tree edge"),
            el("span", {}, el("i", { style: "background:#d0661f" }), "non-tree cycle edge")
          )
        ),
        el("div", { class: "panel" },
          el("h3", {}, el("span", { text: "Plain NMF components (λ = 0)" }), baseSub),
          el("div", { class: "tile-grid cols-3" }, ...baseSvgs)
        )
      ),
      el("div", { class: "panel" },
        el("h3", {}, el("span", { text: "Observed mixtures (X)" }), el("span", { class: "sub", text: "9 vertices · 36 edges" })),
        obsRow
      ),
      el("div", { class: "row equal" },
        el("div", { class: "panel" },
          el("h3", {}, el("span", { text: "Atom recovery" }), el("span", { class: "sub", text: "solid: TopNMF · dashed: Plain NMF" })),
          recCanvas
        ),
        el("div", { class: "panel" },
          el("h3", {}, el("span", { text: "Mean clique score CP_α" }), el("span", { class: "sub", text: "reference = 8.33 at α = 1" })),
          cpCanvas
        )
      ),
      el("div", { class: "readout" },
        el("div", { class: "panel" }, el("h3", { text: "Current iterate" }), factsList),
        el("div", { class: "panel" }, el("h3", { text: "Corresponding Python configuration" }), codeBox)
      )
    );

    function render(snap) {
      if (!snap) return;
      lastSnap = snap;
      topSub.textContent = `iter ${snap.iter} · rec ${fmt(snap.top.recovery, 4)} · RMSE ${fmt(snap.top.rmse, 4)}`;
      baseSub.textContent = `iter ${snap.iter} · rec ${fmt(snap.base.recovery, 4)} · RMSE ${fmt(snap.base.rmse, 4)}`;
      for (let i = 0; i < 3; i++) {
        renderGraphSvg(topCards[i].svg, edges0, nVertices, snap.top.H.slice(i * 36, (i + 1) * 36), snap.top.extra.masks[i], state.showMst);
        topCards[i].meta.textContent = `CP=${snap.top.extra.rowScores[i].toFixed(2)}`;
        renderGraphSvg(baseCards[i].svg, edges0, nVertices, snap.base.H.slice(i * 36, (i + 1) * 36), snap.base.extra.masks[i], state.showMst);
        baseCards[i].meta.textContent = `CP=${snap.base.extra.rowScores[i].toFixed(2)}`;
      }
      drawLinePanel(recCanvas, [
        { y: snap.top.histRec, color: "#2f6fb3", width: 2 },
        { y: snap.base.histRec, color: "#8a939e", dash: [4, 3], width: 1.6 },
      ], { yRange: [0.65, 1.02], xLabel: "snapshot" });
      drawLinePanel(cpCanvas, [
        { y: snap.top.histExtra, color: "#2f6fb3", width: 2 },
        { y: snap.base.histExtra, color: "#8a939e", dash: [4, 3], width: 1.6 },
      ], { xLabel: "snapshot" });
      factsList.innerHTML = [
        ["Iteration", `${snap.iter} / ${state.maxIter}`],
        ["TopNMF recovery", fmt(snap.top.recovery, 5)],
        ["Plain NMF recovery", fmt(snap.base.recovery, 5)],
        ["TopNMF RMSE", fmt(snap.top.rmse, 5)],
        ["Mean CP_α", `${fmt(snap.top.extra.cliqueScore, 3)} vs ${fmt(snap.base.extra.cliqueScore, 3)}`],
      ].map(([l, v]) => `<li><span>${l}</span><b>${v}</b></li>`).join("");
      codeBox.textContent =
`model = TopologicalNMF(3, regularizers=[
    CliqueRegularizer(edges, alpha=${state.alpha.toFixed(2)}, weight=${state.weight.toFixed(3)}, reduction="mean")
], optimization=OptimizationConfig(max_iter=${state.maxIter}, learning_rate=${state.lr},
    init="nndsvdar", patience=0), random_state=${state.seed}).fit(X)`;
      if (activeTab === "graphs") {
        setStatus(snap.iter >= state.maxIter ? "ready" : state.running ? "busy" : "paused",
          `iter ${snap.iter}/${state.maxIter} · recovery ${fmt(snap.top.recovery, 4)} · CP ${fmt(snap.top.extra.cliqueScore, 2)}`);
      }
    }

    const runner = createRunner(snap => {
      render(snap);
      if (state.running && activeTab === "graphs" && snap.iter < state.maxIter) {
        rafId = requestAnimationFrame(() => runner.step(Math.min(state.speed, state.maxIter - snap.iter)));
      } else if (snap.iter >= state.maxIter) {
        state.running = false;
        refreshControls();
      }
    }, err => setStatus("error", err));

    function reset() {
      cancelAnimationFrame(rafId);
      state.running = true;
      refreshControls();
      runner.init({
        task: "clique", n: 3, d: 36, k: 3, edges: edges0, nVertices,
        X: Float64Array.from(cl.observed.flat()), ref: Float64Array.from(cl.ground_truth.flat()),
        weight: state.weight, alpha: state.alpha, lr: state.lr,
        init: "nndsvdar", seed: state.seed, constraint: "unit_max",
      });
    }

    function pause() {
      state.running = false;
      cancelAnimationFrame(rafId);
      refreshControls();
    }

    const refreshControls = buildControls(controlsRoot, state, [
      { type: "heading", label: "Optimization" },
      { type: "buttons", buttons: [
        { primary: true, label: st => (st.running ? "Pause" : "Run"), action: () => {
          if (state.running) pause();
          else if (lastSnap && lastSnap.iter < state.maxIter) { state.running = true; runner.step(Math.min(state.speed, state.maxIter - lastSnap.iter)); }
          else reset();
        }},
        { label: "Step +1", action: () => { pause(); runner.step(1); } },
        { label: "Reset", action: reset },
      ]},
      { type: "slider", key: "speed", label: "Steps / frame", min: 1, max: 30, step: 1, fmt: v => String(v) },
      { type: "heading", label: "Penalty" },
      { type: "slider", key: "weight", label: "Clique weight λ", min: 0, max: 0.12, step: 0.002, fmt: v => v.toFixed(3) },
      { type: "slider", key: "alpha", label: "Cycle weight α", min: 0.25, max: 2.0, step: 0.05, fmt: v => v.toFixed(2) },
      { type: "select", key: "seed", label: "Random seed", numeric: true, options: [["0", "0"], ["1", "1"], ["2", "2"]] },
      { type: "checkbox", key: "showMst", label: "Color spanning tree vs cycle" },
      { type: "note", html: () => "Try raising <code>λ</code> above <code>0.08</code>: because all-ones maximizes <em>CP</em><sub>1</sub>, the reward overshoots and merges cliques." },
    ], key => {
      if (key === "seed") reset();
      else if (key === "weight" || key === "alpha") runner.setParams({ weight: state.weight, alpha: state.alpha });
      else render(lastSnap);
    });

    controllers.graphs = {
      get started() { return started; },
      pause,
      redraw() { if (lastSnap) render(lastSnap); },
      activate() {
        if (!started) { started = true; reset(); }
        else { render(lastSnap); }
      },
    };
  }

  /* ============================================= Tab 4: Periodic signals */

  function initSignals() {
    const controlsRoot = $("#signals-controls");
    const viewsRoot = $("#signals-views");
    const sg = SITE.signals;
    const L = sg.n_features;
    const state = {
      weight: 0.0005,
      lr: 0.008,
      seed: 0,
      speed: 2,
      maxIter: 300,
      selectedAtom: 0,
      running: false,
    };
    let lastSnap = null, rafId = null, started = false;

    const waveCanvas = el("canvas", { role: "img", "aria-label": "Selected component waveform compared against baseline and reference" });
    const cloudTop = el("canvas", { role: "img", "aria-label": "TopNMF delay point cloud projected to 2D PCA" });
    const cloudBase = el("canvas", { role: "img", "aria-label": "Plain NMF delay point cloud projected to 2D PCA" });
    const gapCanvas = el("canvas", { role: "img", "aria-label": "Periodicity gap over snapshots" });
    const recCanvas = el("canvas", { role: "img", "aria-label": "Atom recovery over snapshots" });
    const factsList = el("ul", { class: "facts" });
    const codeBox = el("pre", { class: "code" });
    const waveSub = el("span", { class: "sub" });

    viewsRoot.append(
      el("div", { class: "panel" },
        el("h3", {}, el("span", { text: "Selected component waveform" }), waveSub),
        waveCanvas,
        el("div", { class: "legend" },
          el("span", {}, el("i", { style: "background:#2f6fb3" }), "TopNMF"),
          el("span", {}, el("i", { class: "dash" }), "Plain NMF"),
          el("span", {}, el("i", { class: "dash", style: "border-color:#d0661f" }), "Reference atom")
        )
      ),
      el("div", { class: "row equal" },
        el("div", { class: "panel" },
          el("h3", {}, el("span", { text: "TopNMF delay cloud (2D PCA of ℝ⁵)" }), el("span", { class: "sub", text: "PerS computed in 5D" })),
          cloudTop
        ),
        el("div", { class: "panel" },
          el("h3", {}, el("span", { text: "Plain NMF delay cloud (2D PCA of ℝ⁵)" }), el("span", { class: "sub", text: "λ = 0" })),
          cloudBase
        )
      ),
      el("div", { class: "row equal" },
        el("div", { class: "panel" },
          el("h3", {}, el("span", { text: "Periodicity gap" }), el("span", { class: "sub", text: "top 2 mean − remaining" })),
          gapCanvas
        ),
        el("div", { class: "panel" },
          el("h3", {}, el("span", { text: "Atom recovery" }), el("span", { class: "sub", text: "solid: TopNMF · dashed: Plain NMF" })),
          recCanvas
        )
      ),
      el("div", { class: "readout" },
        el("div", { class: "panel" }, el("h3", { text: "Current iterate" }), factsList),
        el("div", { class: "panel" }, el("h3", { text: "Corresponding Python configuration" }), codeBox)
      )
    );

    function render(snap) {
      if (!snap) return;
      lastSnap = snap;
      const i = state.selectedAtom;
      waveSub.textContent = `${sg.atom_labels[i]} (target ${sg.targets[i]}) · PerS ${fmt(snap.top.extra.scores[i], 3)} vs ${fmt(snap.base.extra.scores[i], 3)}`;
      drawLinePanel(waveCanvas, [
        { y: sg.atoms[i], color: "#d0661f", dash: [4, 3], width: 1.5 },
        { y: snap.base.H.slice(i * L, (i + 1) * L), color: "#8a939e", dash: [3, 3], width: 1.5 },
        { y: snap.top.H.slice(i * L, (i + 1) * L), color: "#2f6fb3", width: 2.1 },
      ], { height: 175, yRange: [-0.04, 1.06], xLabel: "sample" });
      drawCloud2D(cloudTop, snap.top.extra.clouds[i], { height: 210 });
      drawCloud2D(cloudBase, snap.base.extra.clouds[i], { height: 210 });
      drawLinePanel(gapCanvas, [
        { y: snap.top.histExtra, color: "#2f6fb3", width: 2 },
        { y: snap.base.histExtra, color: "#8a939e", dash: [4, 3], width: 1.6 },
      ], { yRange: [0, 1.0], xLabel: "snapshot" });
      drawLinePanel(recCanvas, [
        { y: snap.top.histRec, color: "#2f6fb3", width: 2 },
        { y: snap.base.histRec, color: "#8a939e", dash: [4, 3], width: 1.6 },
      ], { yRange: [0.6, 1.02], xLabel: "snapshot" });
      factsList.innerHTML = [
        ["Iteration", `${snap.iter} / ${state.maxIter}`],
        ["TopNMF PerS gap", fmt(snap.top.extra.gap, 3)],
        ["Plain NMF PerS gap", fmt(snap.base.extra.gap, 3)],
        ["TopNMF recovery", fmt(snap.top.recovery, 4)],
        ["Plain NMF recovery", fmt(snap.base.recovery, 4)],
      ].map(([l, v]) => `<li><span>${l}</span><b>${v}</b></li>`).join("");
      codeBox.textContent =
`filt = SlidingWindowFiltration(embedding_dimension=5, delay=6)
reg = PeriodicityRegularizer([1, 1, 0], filt, weight=${state.weight.toFixed(4)}, reduction="mean")
model = TopologicalNMF(3, regularizers=[reg],
    optimization=OptimizationConfig(max_iter=${state.maxIter}, learning_rate=${state.lr}, init="nndsvdar", patience=0),
    random_state=${state.seed}).fit(X)  # browser uses Mulberry32 RNG`;
      if (activeTab === "signals") {
        setStatus(snap.iter >= state.maxIter ? "ready" : state.running ? "busy" : "paused",
          `iter ${snap.iter}/${state.maxIter} · PerS gap ${fmt(snap.top.extra.gap, 3)} vs ${fmt(snap.base.extra.gap, 3)}`);
      }
    }

    const runner = createRunner(snap => {
      render(snap);
      if (state.running && activeTab === "signals" && snap.iter < state.maxIter) {
        rafId = requestAnimationFrame(() => runner.step(Math.min(state.speed, state.maxIter - snap.iter)));
      } else if (snap.iter >= state.maxIter) {
        state.running = false;
        refreshControls();
      }
    }, err => setStatus("error", err));

    function reset() {
      cancelAnimationFrame(rafId);
      state.running = true;
      refreshControls();
      runner.init({
        task: "periodicity", n: sg.n_samples, d: L, k: 3,
        embedDim: sg.embedding_dimension, delay: sg.delay, targets: sg.targets,
        X: Float64Array.from(sg.X.flat()), ref: Float64Array.from(sg.atoms.flat()),
        weight: state.weight, lr: state.lr, init: "nndsvdar", seed: state.seed, constraint: "unit_max",
      });
    }

    function pause() {
      state.running = false;
      cancelAnimationFrame(rafId);
      refreshControls();
    }

    const refreshControls = buildControls(controlsRoot, state, [
      { type: "heading", label: "Optimization" },
      { type: "buttons", buttons: [
        { primary: true, label: st => (st.running ? "Pause" : "Run"), action: () => {
          if (state.running) pause();
          else if (lastSnap && lastSnap.iter < state.maxIter) { state.running = true; runner.step(Math.min(state.speed, state.maxIter - lastSnap.iter)); }
          else reset();
        }},
        { label: "Step +1", action: () => { pause(); runner.step(1); } },
        { label: "Reset", action: reset },
      ]},
      { type: "slider", key: "speed", label: "Steps / frame", min: 1, max: 6, step: 1, fmt: v => String(v) },
      { type: "heading", label: "Component" },
      { type: "segment", key: "selectedAtom", options: [[0, "Cosine"], [1, "Triangle"], [2, "Ramp"]] },
      { type: "heading", label: "Regularization" },
      { type: "slider", key: "weight", label: "PerS weight λ", min: 0, max: 0.003, step: 0.0001, fmt: v => v.toFixed(4) },
      { type: "select", key: "seed", label: "Random seed", numeric: true, options: [["0", "0"], ["1", "1"], ["2", "2"]] },
      { type: "note", text: () => "Uses F₂ flag-complex H₁ reduction in the browser (pairings reused for up to 6 steps within 5e-3 displacement). A 2D PCA view shows the loop structure." },
    ], key => {
      if (key === "seed") reset();
      else if (key === "weight") runner.setParams({ weight: state.weight });
      else render(lastSnap);
    });

    controllers.signals = {
      get started() { return started; },
      pause,
      redraw() { if (lastSnap) render(lastSnap); },
      activate() {
        if (!started) { started = true; reset(); }
        else { render(lastSnap); }
      },
    };
  }

  /* ============================================================== boot */

  initCharacters();
  initInpainting();
  initGraphs();
  initSignals();

  window.addEventListener("resize", () => {
    if (controllers[activeTab]?.started) {
      controllers[activeTab].redraw?.();
    }
  });

  const initialHash = location.hash.slice(1);
  const validTabs = new Set(["characters", "inpainting", "graphs", "signals", "about"]);
  const startTab = validTabs.has(initialHash) ? initialHash : "characters";
  activeTab = startTab;
  tabButtons.forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === startTab)));
  tabPanels.forEach(p => p.hidden = p.id !== `tab-${startTab}`);
  if (controllers[startTab]) controllers[startTab].activate();
})();
