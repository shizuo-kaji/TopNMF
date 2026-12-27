/* TopNMF real-time browser solver engine (UMD: browser, Web Worker, Node).
 *
 * Implements exact Float64Array NMF with Adam updates, unit_max/scale/clip
 * projections, masked fitting, data-unit weight scaling, planar 2D superlevel
 * persistent homology (V and T constructions), total variation, Kruskal
 * maximum-spanning-tree clique regularization (CP_alpha), and sliding-window
 * Vietoris-Rips H1 persistence (PerS) with analytical backpropagation.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  root.TopNMFSolver = api;
})(typeof globalThis !== "undefined" ? globalThis : self, function () {
  "use strict";

  const SQRT3 = Math.sqrt(3);

  /* ============================================================== PRNG & utils */

  function mulberry32(seed) {
    let a = (seed >>> 0) || 1;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function decodeU8B64(b64, scale = 1.0) {
    let bytes;
    if (typeof atob === "function") {
      const bin = atob(b64);
      bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    } else {
      bytes = Uint8Array.from(Buffer.from(b64, "base64"));
    }
    const out = new Float64Array(bytes.length);
    const s = scale / 255.0;
    for (let i = 0; i < bytes.length; i++) out[i] = bytes[i] * s;
    return out;
  }

  function decodeMaskB64(b64) {
    let bytes;
    if (typeof atob === "function") {
      const bin = atob(b64);
      bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    } else {
      bytes = Uint8Array.from(Buffer.from(b64, "base64"));
    }
    const out = new Uint8Array(bytes.length);
    for (let i = 0; i < bytes.length; i++) out[i] = bytes[i] > 0 ? 1 : 0;
    return out;
  }

  function imputeMaskedMatrix(X, mask, n, d) {
    const rowMeans = new Float64Array(n);
    const colMeans = new Float64Array(d);
    const colCounts = new Float64Array(d);
    let totalSum = 0;
    let totalCount = 0;
    for (let i = 0; i < n; i++) {
      let rSum = 0;
      let rCnt = 0;
      const off = i * d;
      for (let j = 0; j < d; j++) {
        if (mask[off + j]) {
          const v = X[off + j];
          rSum += v;
          rCnt++;
          colMeans[j] += v;
          colCounts[j]++;
          totalSum += v;
          totalCount++;
        }
      }
      rowMeans[i] = rCnt > 0 ? rSum / rCnt : 0;
    }
    for (let j = 0; j < d; j++) {
      colMeans[j] = colCounts[j] > 0 ? colMeans[j] / colCounts[j] : 0;
    }
    const gMean = totalCount > 0 ? totalSum / totalCount : 0;
    const out = new Float64Array(n * d);
    for (let i = 0; i < n; i++) {
      const rm = rowMeans[i];
      const off = i * d;
      for (let j = 0; j < d; j++) {
        if (mask[off + j]) {
          out[off + j] = X[off + j];
        } else {
          const cm = colMeans[j];
          out[off + j] = rm > 0 && cm > 0 ? 0.5 * (rm + cm) : rm > 0 ? rm : cm > 0 ? cm : gMean;
        }
      }
    }
    return out;
  }

  /* ================================================= Jacobi eigensolver & NNDSVD */

  function jacobiSymmetric(A, n, maxSweeps = 40) {
    const M = new Float64Array(A);
    const V = new Float64Array(n * n);
    for (let i = 0; i < n; i++) V[i * n + i] = 1;
    for (let sweep = 0; sweep < maxSweeps; sweep++) {
      let maxOff = 0;
      for (let p = 0; p < n; p++) {
        for (let q = p + 1; q < n; q++) {
          const apq = M[p * n + q];
          if (Math.abs(apq) > maxOff) maxOff = Math.abs(apq);
          if (Math.abs(apq) < 1e-13) continue;
          const app = M[p * n + p];
          const aqq = M[q * n + q];
          const tau = (aqq - app) / (2 * apq);
          const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
          const c = 1 / Math.sqrt(1 + t * t);
          const s = t * c;
          M[p * n + p] = app - t * apq;
          M[q * n + q] = aqq + t * apq;
          M[p * n + q] = 0;
          M[q * n + p] = 0;
          for (let r = 0; r < n; r++) {
            if (r === p || r === q) continue;
            const arp = M[r * n + p];
            const arq = M[r * n + q];
            M[r * n + p] = M[p * n + r] = c * arp - s * arq;
            M[r * n + q] = M[q * n + r] = s * arp + c * arq;
          }
          for (let r = 0; r < n; r++) {
            const vrp = V[r * n + p];
            const vrq = V[r * n + q];
            V[r * n + p] = c * vrp - s * vrq;
            V[r * n + q] = s * vrp + c * vrq;
          }
        }
      }
      if (maxOff < 1e-11) break;
    }
    const eig = [];
    for (let i = 0; i < n; i++) {
      const vec = new Float64Array(n);
      for (let r = 0; r < n; r++) vec[r] = V[r * n + i];
      eig.push({ val: M[i * n + i], vec });
    }
    eig.sort((a, b) => b.val - a.val);
    return eig;
  }

  function rescaleComponentsPreservingProduct(W, H, n, k, d, constraint) {
    for (let c = 0; c < k; c++) {
      let mx = 0;
      const off = c * d;
      for (let j = 0; j < d; j++) {
        if (H[off + j] < 0) H[off + j] = 0;
        if (H[off + j] > mx) mx = H[off + j];
      }
      if (mx <= 1e-12) continue;
      if (constraint === "clip" && mx <= 1.0) continue;
      if (constraint === "nonnegative") continue;
      const inv = 1 / mx;
      for (let j = 0; j < d; j++) H[off + j] *= inv;
      for (let i = 0; i < n; i++) W[i * k + c] *= mx;
    }
  }

  function initializeNMF(Xraw, mask, n, d, k, method, seed, constraint) {
    const X = mask ? imputeMaskedMatrix(Xraw, mask, n, d) : Xraw;
    const W = new Float64Array(n * k);
    const H = new Float64Array(k * d);
    const rng = mulberry32(seed + 1337);

    let xMax = 0;
    let xMean = 0;
    for (let i = 0; i < n * d; i++) {
      if (X[i] > xMax) xMax = X[i];
      xMean += X[i];
    }
    xMean /= n * d || 1;
    if (xMax <= 1e-12) return { W, H };

    if (method === "random") {
      const scale = Math.sqrt(Math.max(xMean, 1e-6) / k);
      for (let i = 0; i < n * k; i++) W[i] = Math.abs(rng() * 0.9 + 0.1) * scale;
      for (let i = 0; i < k * d; i++) H[i] = Math.abs(rng() * 0.9 + 0.1) * scale;
      rescaleComponentsPreservingProduct(W, H, n, k, d, constraint);
      return { W, H };
    }

    // Scaled copy for NNDSVDa/NNDSVDar in unit-max data units
    const Xs = new Float64Array(n * d);
    for (let i = 0; i < n * d; i++) Xs[i] = X[i] / xMax;

    // Gram matrix G = Xs * Xs^T (n x n)
    const G = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) {
        let s = 0;
        const oi = i * d;
        const oj = j * d;
        for (let f = 0; f < d; f++) s += Xs[oi + f] * Xs[oj + f];
        G[i * n + j] = G[j * n + i] = s;
      }
    }
    const eig = jacobiSymmetric(G, n);
    const avg = xMean / xMax;

    const uList = [];
    const vList = [];
    const sList = [];
    for (let r = 0; r < eig.length && r < k; r++) {
      if (eig[r].val <= 1e-10) break;
      const sigma = Math.sqrt(eig[r].val);
      const u = eig[r].vec;
      const v = new Float64Array(d);
      for (let i = 0; i < n; i++) {
        const ui = u[i] / sigma;
        const off = i * d;
        for (let f = 0; f < d; f++) v[f] += ui * Xs[off + f];
      }
      uList.push(u);
      vList.push(v);
      sList.push(sigma);
    }

    if (sList.length > 0) {
      // Component 0: absolute leading singular pair
      const s0 = Math.sqrt(sList[0]);
      for (let i = 0; i < n; i++) W[i * k] = Math.abs(uList[0][i]) * s0;
      for (let f = 0; f < d; f++) H[f] = Math.abs(vList[0][f]) * s0;
    }

    let filled = 1;
    for (let c = 1; c < sList.length; c++) {
      const u = uList[c];
      const v = vList[c];
      let np = 0, nn = 0, mp = 0, mn = 0;
      for (let i = 0; i < n; i++) {
        if (u[i] > 0) np += u[i] * u[i];
        else nn += u[i] * u[i];
      }
      for (let f = 0; f < d; f++) {
        if (v[f] > 0) mp += v[f] * v[f];
        else mn += v[f] * v[f];
      }
      np = Math.sqrt(np); nn = Math.sqrt(nn);
      mp = Math.sqrt(mp); mn = Math.sqrt(mn);
      const termP = np * mp;
      const termN = nn * mn;
      let sc, usePos;
      if (termP >= termN) {
        sc = Math.sqrt(sList[c] * termP);
        usePos = true;
      } else {
        sc = Math.sqrt(sList[c] * termN);
        usePos = false;
      }
      if (usePos && termP > 1e-12) {
        for (let i = 0; i < n; i++) W[i * k + c] = sc * (u[i] > 0 ? u[i] : 0) / np;
        for (let f = 0; f < d; f++) H[c * d + f] = sc * (v[f] > 0 ? v[f] : 0) / mp;
      } else if (!usePos && termN > 1e-12) {
        for (let i = 0; i < n; i++) W[i * k + c] = sc * (u[i] < 0 ? -u[i] : 0) / nn;
        for (let f = 0; f < d; f++) H[c * d + f] = sc * (v[f] < 0 ? -v[f] : 0) / mn;
      }
      filled++;
    }

    // Residual-based seeding when rank < k
    while (filled < k) {
      let bestRow = 0;
      let bestNorm = -1;
      for (let i = 0; i < n; i++) {
        let norm2 = 0;
        const off = i * d;
        for (let f = 0; f < d; f++) {
          let pred = 0;
          for (let c = 0; c < filled; c++) pred += W[i * k + c] * H[c * d + f];
          const res = Xs[off + f] - pred;
          if (res > 0) norm2 += res * res;
        }
        if (norm2 > bestNorm) {
          bestNorm = norm2;
          bestRow = i;
        }
      }
      const hOff = filled * d;
      let hNorm2 = 0;
      for (let f = 0; f < d; f++) {
        let pred = 0;
        for (let c = 0; c < filled; c++) pred += W[bestRow * k + c] * H[c * d + f];
        const res = Xs[bestRow * d + f] - pred;
        const val = res > 0 ? res : 0;
        H[hOff + f] = val;
        hNorm2 += val * val;
      }
      const hNorm = Math.sqrt(hNorm2);
      if (hNorm > 1e-12) {
        for (let f = 0; f < d; f++) H[hOff + f] /= hNorm;
        for (let i = 0; i < n; i++) {
          let dot = 0;
          for (let f = 0; f < d; f++) {
            let pred = 0;
            for (let c = 0; c < filled; c++) pred += W[i * k + c] * H[c * d + f];
            const res = Xs[i * d + f] - pred;
            if (res > 0) dot += res * H[hOff + f];
          }
          W[i * k + filled] = Math.max(0, dot);
        }
      } else {
        for (let i = 0; i < n; i++) W[i * k + filled] = avg;
        for (let f = 0; f < d; f++) H[hOff + f] = avg;
      }
      filled++;
    }

    // Restore original data scale into W (H will be normalized right after)
    for (let i = 0; i < n * k; i++) W[i] *= xMax;

    // Average or small random fill on zero entries
    for (let i = 0; i < n * k; i++) {
      if (W[i] === 0) {
        W[i] = method === "nndsvdar" ? (avg * xMax * rng()) / 100 : avg * xMax;
      }
    }
    for (let i = 0; i < k * d; i++) {
      if (H[i] === 0) {
        H[i] = method === "nndsvdar" ? (avg * rng()) / 100 : avg;
      }
    }

    rescaleComponentsPreservingProduct(W, H, n, k, d, constraint);
    return { W, H };
  }

  /* ============================================================== Adam & projection */

  class AdamBuffer {
    constructor(len) {
      this.m = new Float64Array(len);
      this.v = new Float64Array(len);
      this.t = 0;
    }
    step(params, grad, lr, b1 = 0.9, b2 = 0.999, eps = 1e-8) {
      this.t += 1;
      const bc1 = 1 - Math.pow(b1, this.t);
      const bc2 = 1 - Math.pow(b2, this.t);
      const n = params.length;
      for (let i = 0; i < n; i++) {
        const g = grad[i];
        const m = b1 * this.m[i] + (1 - b1) * g;
        const v = b2 * this.v[i] + (1 - b2) * g * g;
        this.m[i] = m;
        this.v[i] = v;
        params[i] -= lr * (m / bc1) / (Math.sqrt(v / bc2) + eps);
      }
    }
  }

  function projectBasis(H, k, d, mode) {
    for (let c = 0; c < k; c++) {
      const off = c * d;
      if (mode === "nonnegative") {
        for (let j = 0; j < d; j++) if (H[off + j] < 0) H[off + j] = 0;
      } else if (mode === "clip") {
        for (let j = 0; j < d; j++) {
          const v = H[off + j];
          H[off + j] = v < 0 ? 0 : v > 1 ? 1 : v;
        }
      } else if (mode === "scale") {
        let mx = 0;
        for (let j = 0; j < d; j++) {
          const v = H[off + j] < 0 ? 0 : H[off + j];
          H[off + j] = v;
          if (v > mx) mx = v;
        }
        if (mx > 1e-12) {
          const inv = 1 / mx;
          for (let j = 0; j < d; j++) H[off + j] *= inv;
        }
      } else {
        // Exact Euclidean projection onto {v >= 0 : max(v) = 1} ("unit_max")
        let bestIdx = 0;
        let bestVal = -Infinity;
        for (let j = 0; j < d; j++) {
          const raw = H[off + j];
          if (raw > bestVal) {
            bestVal = raw;
            bestIdx = j;
          }
          H[off + j] = raw < 0 ? 0 : raw > 1 ? 1 : raw;
        }
        H[off + bestIdx] = 1.0;
      }
    }
  }

  /* ===================================== 2D planar superlevel PH (exact V & T) */

  const DIRS_4 = [[-1, 0], [1, 0], [0, -1], [0, 1]];
  const DIRS_8 = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];

  function planarSuperlevelPH(flat, offset, R, C, mode) {
    const N = R * C;
    const fgDirs = mode === "V" ? DIRS_4 : DIRS_8;
    const bgDirs = mode === "V" ? DIRS_8 : DIRS_4;

    const vals = new Float64Array(N);
    const orderDesc = new Int32Array(N);
    for (let i = 0; i < N; i++) {
      vals[i] = flat[offset + i];
      orderDesc[i] = i;
    }
    orderDesc.sort((a, b) => (vals[b] - vals[a]) || (a - b));

    // H0: superlevel descending union-find
    const posDesc = new Int32Array(N);
    const parent0 = new Int32Array(N);
    const creator0 = new Int32Array(N);
    const active0 = new Uint8Array(N);
    for (let r = 0; r < N; r++) {
      const idx = orderDesc[r];
      posDesc[idx] = r;
      parent0[idx] = idx;
      creator0[idx] = idx;
    }
    function find0(x) {
      while (parent0[x] !== x) {
        parent0[x] = parent0[parent0[x]];
        x = parent0[x];
      }
      return x;
    }
    const h0 = [];
    const rootsBuf = [];
    for (let step = 0; step < N; step++) {
      const idx = orderDesc[step];
      active0[idx] = 1;
      const r = (idx / C) | 0;
      const c = idx - r * C;
      rootsBuf.length = 0;
      for (let d = 0; d < fgDirs.length; d++) {
        const nr = r + fgDirs[d][0];
        const nc = c + fgDirs[d][1];
        if (nr < 0 || nr >= R || nc < 0 || nc >= C) continue;
        const ni = nr * C + nc;
        if (!active0[ni]) continue;
        const rt = find0(ni);
        if (rootsBuf.indexOf(rt) === -1) rootsBuf.push(rt);
      }
      if (rootsBuf.length === 0) continue;
      let oldest = rootsBuf[0];
      let oldestRank = posDesc[creator0[oldest]];
      for (let i = 1; i < rootsBuf.length; i++) {
        const rk = posDesc[creator0[rootsBuf[i]]];
        if (rk < oldestRank) {
          oldestRank = rk;
          oldest = rootsBuf[i];
        }
      }
      parent0[idx] = oldest;
      for (let i = 0; i < rootsBuf.length; i++) {
        const rt = rootsBuf[i];
        if (rt === oldest) continue;
        const bi = creator0[rt];
        const di = idx;
        if (vals[bi] !== vals[di]) {
          h0.push({ b: vals[bi], d: vals[di], bi, di });
        }
        parent0[rt] = oldest;
      }
    }

    // H1: Alexander dual = ascending H0 of complement with exterior node N
    const orderAsc = new Int32Array(N);
    for (let i = 0; i < N; i++) orderAsc[i] = orderDesc[N - 1 - i];
    // Fix exact ascending tie-breaking (val asc, idx asc)
    orderAsc.sort((a, b) => (vals[a] - vals[b]) || (a - b));
    const posAsc = new Int32Array(N + 1);
    const parent1 = new Int32Array(N + 1);
    const creator1 = new Int32Array(N + 1);
    const active1 = new Uint8Array(N + 1);
    posAsc[N] = -1;
    parent1[N] = N;
    creator1[N] = N;
    active1[N] = 1;
    for (let r = 0; r < N; r++) {
      const idx = orderAsc[r];
      posAsc[idx] = r;
      parent1[idx] = idx;
      creator1[idx] = idx;
    }
    function find1(x) {
      while (parent1[x] !== x) {
        parent1[x] = parent1[parent1[x]];
        x = parent1[x];
      }
      return x;
    }
    const h1 = [];
    for (let step = 0; step < N; step++) {
      const idx = orderAsc[step];
      active1[idx] = 1;
      const r = (idx / C) | 0;
      const c = idx - r * C;
      rootsBuf.length = 0;
      if (r === 0 || r === R - 1 || c === 0 || c === C - 1) {
        rootsBuf.push(find1(N));
      }
      for (let d = 0; d < bgDirs.length; d++) {
        const nr = r + bgDirs[d][0];
        const nc = c + bgDirs[d][1];
        if (nr < 0 || nr >= R || nc < 0 || nc >= C) continue;
        const ni = nr * C + nc;
        if (!active1[ni]) continue;
        const rt = find1(ni);
        if (rootsBuf.indexOf(rt) === -1) rootsBuf.push(rt);
      }
      if (rootsBuf.length === 0) continue;
      let oldest = rootsBuf[0];
      let oldestRank = posAsc[creator1[oldest]];
      for (let i = 1; i < rootsBuf.length; i++) {
        const rk = posAsc[creator1[rootsBuf[i]]];
        if (rk < oldestRank) {
          oldestRank = rk;
          oldest = rootsBuf[i];
        }
      }
      parent1[idx] = oldest;
      for (let i = 0; i < rootsBuf.length; i++) {
        const rt = rootsBuf[i];
        if (rt === oldest) continue;
        const di = creator1[rt]; // interior minimum (death in superlevel)
        const bi = idx;          // ridge saddle closing hole (birth in superlevel)
        if (di !== N && vals[bi] !== vals[di]) {
          h1.push({ b: vals[bi], d: vals[di], bi, di });
        }
        parent1[rt] = oldest;
      }
    }

    h0.sort((a, b) => (b.b - b.d) - (a.b - a.d));
    h1.sort((a, b) => (b.b - b.d) - (a.b - a.d));
    return { h0, h1 };
  }

  function bettiT(flat, offset, R, C, mode, threshold) {
    const N = R * C;
    const fgDirs = mode === "V" ? DIRS_4 : DIRS_8;
    const bgDirs = mode === "V" ? DIRS_8 : DIRS_4;
    const bin = new Uint8Array(N);
    let anyFg = false;
    for (let i = 0; i < N; i++) {
      if (flat[offset + i] >= threshold) {
        bin[i] = 1;
        anyFg = true;
      }
    }
    if (!anyFg) return [0, 0];

    const visF = new Uint8Array(N);
    const q = new Int32Array((R + 2) * (C + 2));
    let b0 = 0;
    for (let i = 0; i < N; i++) {
      if (!bin[i] || visF[i]) continue;
      b0++;
      visF[i] = 1;
      let head = 0, tail = 0;
      q[tail++] = i;
      while (head < tail) {
        const cur = q[head++];
        const r = (cur / C) | 0;
        const c = cur - r * C;
        for (let d = 0; d < fgDirs.length; d++) {
          const nr = r + fgDirs[d][0];
          const nc = c + fgDirs[d][1];
          if (nr < 0 || nr >= R || nc < 0 || nc >= C) continue;
          const ni = nr * C + nc;
          if (bin[ni] && !visF[ni]) {
            visF[ni] = 1;
            q[tail++] = ni;
          }
        }
      }
    }

    const PR = R + 2, PC = C + 2;
    const visB = new Uint8Array(PR * PC);
    let bgComp = 0;
    for (let r = 0; r < PR; r++) {
      for (let c = 0; c < PC; c++) {
        const isBg = r === 0 || r === PR - 1 || c === 0 || c === PC - 1 || !bin[(r - 1) * C + (c - 1)];
        const start = r * PC + c;
        if (!isBg || visB[start]) continue;
        bgComp++;
        visB[start] = 1;
        let head = 0, tail = 0;
        q[tail++] = start;
        while (head < tail) {
          const cur = q[head++];
          const cr = (cur / PC) | 0;
          const cc = cur - cr * PC;
          for (let d = 0; d < bgDirs.length; d++) {
            const nr = cr + bgDirs[d][0];
            const nc = cc + bgDirs[d][1];
            if (nr < 0 || nr >= PR || nc < 0 || nc >= PC) continue;
            const ni = nr * PC + nc;
            const nBg = nr === 0 || nr === PR - 1 || nc === 0 || nc === PC - 1 || !bin[(nr - 1) * C + (nc - 1)];
            if (nBg && !visB[ni]) {
              visB[ni] = 1;
              q[tail++] = ni;
            }
          }
        }
      }
    }
    return [b0, bgComp - 1];
  }

  /* =================================================== Total Variation gradient */

  function accumulateTVGrad(H, gH, k, R, C, coeff) {
    if (coeff <= 0) return 0;
    const d = R * C;
    let total = 0;
    for (let row = 0; row < k; row++) {
      const off = row * d;
      for (let r = 0; r < R; r++) {
        const ro = off + r * C;
        for (let c = 0; c < C; c++) {
          const idx = ro + c;
          const v = H[idx];
          if (c + 1 < C) {
            const diff = H[idx + 1] - v;
            total += diff * diff;
            const g = 2 * coeff * diff / k;
            gH[idx] -= g;
            gH[idx + 1] += g;
          }
          if (r + 1 < R) {
            const diff = H[idx + C] - v;
            total += diff * diff;
            const g = 2 * coeff * diff / k;
            gH[idx] -= g;
            gH[idx + C] += g;
          }
        }
      }
    }
    return total / k;
  }

  /* =============================================== Clique CP_alpha (Kruskal MST) */

  function kruskalMaxMask(weights, offset, edges, nVertices) {
    const E = edges.length;
    const order = new Int32Array(E);
    for (let i = 0; i < E; i++) order[i] = i;
    order.sort((a, b) => (weights[offset + b] - weights[offset + a]) || (a - b));
    const parent = new Int32Array(nVertices);
    for (let i = 0; i < nVertices; i++) parent[i] = i;
    function find(x) {
      while (parent[x] !== x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    }
    const mask = new Uint8Array(E);
    let chosen = 0;
    for (let i = 0; i < E; i++) {
      const ei = order[i];
      const ru = find(edges[ei][0]);
      const rv = find(edges[ei][1]);
      if (ru === rv) continue;
      parent[rv] = ru;
      mask[ei] = 1;
      chosen++;
      if (chosen === nVertices - 1) break;
    }
    return mask;
  }

  function accumulateCliqueGrad(H, gH, k, edges, nVertices, alpha, coeff) {
    const E = edges.length;
    let sumCP = 0;
    const rowScores = new Float64Array(k);
    const masks = [];
    for (let row = 0; row < k; row++) {
      const off = row * E;
      const mask = kruskalMaxMask(H, off, edges, nVertices);
      masks.push(mask);
      let cp = 0;
      for (let e = 0; e < E; e++) {
        const w = H[off + e];
        if (mask[e]) {
          cp += (1 - w) * (1 - w);
          gH[off + e] += (2 * coeff * (1 - w)) / k;
        } else {
          cp += alpha * w * w;
          gH[off + e] -= (2 * coeff * alpha * w) / k;
        }
      }
      rowScores[row] = cp;
      sumCP += cp;
    }
    return { penalty: -sumCP / k, score: sumCP / k, rowScores, masks };
  }

  /* =============================== Sliding-window Vietoris-Rips H1 (PerS) */

  function delayPointCloud(row, offset, L, dim, delay) {
    const nPts = L - (dim - 1) * delay;
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < L; i++) {
      const v = row[offset + i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const mid = 0.5 * (lo + hi);
    let amp = 0;
    for (let i = 0; i < L; i++) {
      const a = Math.abs(row[offset + i] - mid);
      if (a > amp) amp = a;
    }
    const invAmp = amp > 0 ? 1 / amp : 1;

    const scaled = new Float64Array(L);
    for (let i = 0; i < L; i++) scaled[i] = (row[offset + i] - mid) * invAmp;

    const raw = new Float64Array(nPts * dim);
    const centered = new Float64Array(nPts * dim);
    const norms = new Float64Array(nPts);
    const pts = new Float64Array(nPts * dim);

    for (let p = 0; p < nPts; p++) {
      let mean = 0;
      const base = p * dim;
      for (let c = 0; c < dim; c++) {
        const v = scaled[p + c * delay];
        raw[base + c] = v;
        mean += v;
      }
      mean /= dim;
      let n2 = 0;
      for (let c = 0; c < dim; c++) {
        const cv = raw[base + c] - mean;
        centered[base + c] = cv;
        n2 += cv * cv;
      }
      const nrm = Math.sqrt(n2);
      norms[p] = nrm;
      if (nrm > 1e-12) {
        const invN = 1 / nrm;
        for (let c = 0; c < dim; c++) pts[base + c] = centered[base + c] * invN;
      }
    }
    return { pts, centered, norms, invAmp, nPts, dim };
  }

  function computeRipsH1TopPairing(pts, nPts, dim) {
    // Build all edges sorted by (distance, i, j)
    const maxE = (nPts * (nPts - 1)) / 2;
    const edist = new Float64Array(maxE);
    const eu = new Uint8Array(maxE);
    const ev = new Uint8Array(maxE);
    const order = new Int32Array(maxE);
    let idx = 0;
    for (let i = 0; i < nPts; i++) {
      const oi = i * dim;
      for (let j = i + 1; j < nPts; j++) {
        const oj = j * dim;
        let s = 0;
        for (let c = 0; c < dim; c++) {
          const d = pts[oi + c] - pts[oj + c];
          s += d * d;
        }
        edist[idx] = Math.sqrt(s);
        eu[idx] = i;
        ev[idx] = j;
        order[idx] = idx;
        idx++;
      }
    }
    order.sort((a, b) => (edist[a] - edist[b]) || (eu[a] - eu[b]) || (ev[a] - ev[b]));

    // Edge lookup matrix (rank of edge (i,j) in sorted order)
    const rankMat = new Int32Array(nPts * nPts);
    const parent = new Int32Array(nPts);
    for (let i = 0; i < nPts; i++) parent[i] = i;
    function find(x) {
      while (parent[x] !== x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    }

    const isCreator = new Uint8Array(maxE);
    const creatorId = new Int32Array(maxE);
    creatorId.fill(-1);
    let nCreators = 0;
    const su = new Uint8Array(maxE);
    const sv = new Uint8Array(maxE);
    const sl = new Float64Array(maxE);

    for (let k = 0; k < maxE; k++) {
      const oi = order[k];
      const u = eu[oi], v = ev[oi];
      su[k] = u; sv[k] = v; sl[k] = edist[oi];
      rankMat[u * nPts + v] = rankMat[v * nPts + u] = k;
      const ru = find(u), rv = find(v);
      if (ru !== rv) {
        parent[rv] = ru;
      } else {
        isCreator[k] = 1;
        creatorId[k] = nCreators++;
      }
    }

    // Standard F2 cohomology-dual / homology reduction using sparse sorted creator arrays
    // (XOR sorted integer arrays is very fast when columns are small on normalized loops)
    const pivots = new Array(maxE).fill(null);
    let bestLife = 0;
    let bestPair = null;
    const adjWords = Math.ceil(nPts / 32);
    const adj = new Uint32Array(nPts * adjWords);

    function xorSorted(a, b) {
      const out = [];
      let i = 0, j = 0;
      while (i < a.length && j < b.length) {
        if (a[i] < b[j]) out.push(a[i++]);
        else if (a[i] > b[j]) out.push(b[j++]);
        else { i++; j++; }
      }
      while (i < a.length) out.push(a[i++]);
      while (j < b.length) out.push(b[j++]);
      return out;
    }

    for (let hi = 0; hi < maxE; hi++) {
      const a = su[hi], b = sv[hi];
      const aOff = a * adjWords;
      const bOff = b * adjWords;
      const dHi = sl[hi];

      // Find all previously added common neighbors c of a and b
      for (let w = 0; w < adjWords; w++) {
        let bits = adj[aOff + w] & adj[bOff + w];
        while (bits !== 0) {
          const lsb = bits & -bits;
          const bitIdx = 31 - Math.clz32(lsb);
          const c = (w << 5) + bitIdx;
          bits ^= lsb;
          const eac = rankMat[a * nPts + c];
          const ebc = rankMat[b * nPts + c];
          let col = [];
          if (isCreator[eac]) col.push(eac);
          if (isCreator[ebc]) col.push(ebc);
          if (isCreator[hi]) col.push(hi);
          if (col.length === 0) continue;
          col.sort((x, y) => x - y);
          while (col.length > 0) {
            const low = col[col.length - 1];
            const piv = pivots[low];
            if (piv !== null) {
              col = xorSorted(col, piv);
            } else {
              pivots[low] = col;
              const life = dHi - sl[low];
              if (life > bestLife) {
                bestLife = life;
                bestPair = {
                  b: sl[low],
                  d: dHi,
                  bu: su[low],
                  bv: sv[low],
                  du: a,
                  dv: b,
                };
              }
              break;
            }
          }
        }
      }
      // Mark edge (a, b) active
      adj[aOff + (b >>> 5)] |= 1 << (b & 31);
      adj[bOff + (a >>> 5)] |= 1 << (a & 31);
    }

    return bestPair;
  }

  function backpropEdgeDist(gPts, pts, u, v, dim, scale) {
    const ou = u * dim;
    const ov = v * dim;
    let s = 0;
    for (let c = 0; c < dim; c++) {
      const d = pts[ou + c] - pts[ov + c];
      s += d * d;
    }
    const len = Math.sqrt(s);
    if (len < 1e-12) return;
    const inv = scale / len;
    for (let c = 0; c < dim; c++) {
      const g = (pts[ou + c] - pts[ov + c]) * inv;
      gPts[ou + c] += g;
      gPts[ov + c] -= g;
    }
  }

  function backpropPointCloud(gPts, gRow, rowOff, pc, delay) {
    const { pts, centered, norms, invAmp, nPts, dim } = pc;
    for (let p = 0; p < nPts; p++) {
      const nrm = norms[p];
      if (nrm <= 1e-12) continue;
      const base = p * dim;
      let dot = 0;
      for (let c = 0; c < dim; c++) dot += gPts[base + c] * pts[base + c];
      let sumGC = 0;
      const invN = 1 / nrm;
      const gC = new Float64Array(dim);
      for (let c = 0; c < dim; c++) {
        const val = (gPts[base + c] - dot * pts[base + c]) * invN;
        gC[c] = val;
        sumGC += val;
      }
      const meanGC = sumGC / dim;
      for (let c = 0; c < dim; c++) {
        gRow[rowOff + p + c * delay] += (gC[c] - meanGC) * invAmp;
      }
    }
    // Note: invAmp is treated as detached constant (matching TopNMF _amplitude_units)
    void centered;
  }

  function accumulatePeriodicityGrad(H, gH, k, L, dim, delay, targets, coeff, caches, updateCache = true) {
    const scores = new Float64Array(k);
    const pcs = new Array(k);
    const pairs = new Array(k);
    for (let r = 0; r < k; r++) {
      const pc = delayPointCloud(H, r * L, L, dim, delay);
      pcs[r] = pc;
      let slot = caches[r];
      let reuse = false;
      if (slot && slot.ref && slot.steps < 6) {
        let maxDisp = 0;
        for (let i = 0; i < pc.pts.length; i++) {
          const d = Math.abs(pc.pts[i] - slot.ref[i]);
          if (d > maxDisp) maxDisp = d;
        }
        if (maxDisp <= 5e-3) reuse = true;
      }
      let pair;
      if (reuse) {
        pair = slot.pair;
        if (updateCache) slot.steps++;
      } else {
        pair = computeRipsH1TopPairing(pc.pts, pc.nPts, dim);
        if (updateCache) caches[r] = { ref: new Float64Array(pc.pts), pair, steps: 1 };
      }
      pairs[r] = pair;
      if (pair) {
        const { pts } = pc;
        let sb = 0, sd = 0;
        for (let c = 0; c < dim; c++) {
          const db = pts[pair.bu * dim + c] - pts[pair.bv * dim + c];
          const dd = pts[pair.du * dim + c] - pts[pair.dv * dim + c];
          sb += db * db;
          sd += dd * dd;
        }
        const lb = Math.sqrt(sb);
        const ld = Math.sqrt(sd);
        scores[r] = Math.max(0, ld - lb) / SQRT3;
      } else {
        scores[r] = 0;
      }
    }

    // Match sorted scores to sorted targets
    const sIdx = Array.from({ length: k }, (_, i) => i).sort((a, b) => scores[a] - scores[b]);
    const tSorted = [...targets].sort((a, b) => a - b);
    let loss = 0;
    for (let pos = 0; pos < k; pos++) {
      const r = sIdx[pos];
      const err = scores[r] - tSorted[pos];
      loss += err * err;
      const pair = pairs[r];
      if (!pair) continue;
      const gScore = (2 * coeff * err) / k;
      const gPts = new Float64Array(pcs[r].nPts * dim);
      backpropEdgeDist(gPts, pcs[r].pts, pair.du, pair.dv, dim, gScore / SQRT3);
      backpropEdgeDist(gPts, pcs[r].pts, pair.bu, pair.bv, dim, -gScore / SQRT3);
      backpropPointCloud(gPts, gH, r * L, pcs[r], delay);
    }
    return { penalty: loss / k, scores, pairs, pcs };
  }

  /* ============================================= Cosine matching & 2D PCA */

  function rowCosineMatrix(A, B, k, d) {
    const out = new Float64Array(k * k);
    for (let i = 0; i < k; i++) {
      let ni = 0;
      const oi = i * d;
      for (let f = 0; f < d; f++) ni += A[oi + f] * A[oi + f];
      ni = Math.sqrt(ni);
      for (let j = 0; j < k; j++) {
        let nj = 0, dot = 0;
        const oj = j * d;
        for (let f = 0; f < d; f++) {
          const av = A[oi + f];
          const bv = B[oj + f];
          dot += av * bv;
          nj += bv * bv;
        }
        nj = Math.sqrt(nj);
        out[i * k + j] = ni > 1e-12 && nj > 1e-12 ? dot / (ni * nj) : 0;
      }
    }
    return out;
  }

  // Exact maximum-weight assignment for small k (<= 6 via permutation search; fast!)
  function matchPermutation(ref, H, k, d) {
    const cos = rowCosineMatrix(ref, H, k, d);
    const used = new Uint8Array(k);
    const cur = new Int32Array(k);
    let bestPerm = Array.from({ length: k }, (_, i) => i);
    let bestSum = -Infinity;
    function dfs(row, sum) {
      if (row === k) {
        if (sum > bestSum) {
          bestSum = sum;
          bestPerm = Array.from(cur);
        }
        return;
      }
      for (let col = 0; col < k; col++) {
        if (used[col]) continue;
        used[col] = 1;
        cur[row] = col;
        dfs(row + 1, sum + cos[row * k + col]);
        used[col] = 0;
      }
    }
    dfs(0, 0);
    return { perm: bestPerm, recovery: bestSum / k, cos };
  }

  function pca2D(pts, nPts, dim) {
    const mean = new Float64Array(dim);
    for (let p = 0; p < nPts; p++) {
      for (let c = 0; c < dim; c++) mean[c] += pts[p * dim + c];
    }
    for (let c = 0; c < dim; c++) mean[c] /= nPts || 1;
    const cov = new Float64Array(dim * dim);
    for (let p = 0; p < nPts; p++) {
      for (let a = 0; a < dim; a++) {
        const da = pts[p * dim + a] - mean[a];
        for (let b = a; b < dim; b++) {
          cov[a * dim + b] += da * (pts[p * dim + b] - mean[b]);
        }
      }
    }
    for (let a = 0; a < dim; a++) {
      for (let b = 0; b < a; b++) cov[a * dim + b] = cov[b * dim + a];
    }
    const eig = jacobiSymmetric(cov, dim, 24);
    const e0 = eig[0].vec;
    const e1 = eig[1].vec;
    // Deterministic sign
    let m0 = 0, m1 = 0;
    for (let c = 0; c < dim; c++) {
      if (Math.abs(e0[c]) > Math.abs(e0[m0])) m0 = c;
      if (Math.abs(e1[c]) > Math.abs(e1[m1])) m1 = c;
    }
    const s0 = e0[m0] < 0 ? -1 : 1;
    const s1 = e1[m1] < 0 ? -1 : 1;
    const out = new Float64Array(nPts * 2);
    for (let p = 0; p < nPts; p++) {
      let x = 0, y = 0;
      for (let c = 0; c < dim; c++) {
        const v = pts[p * dim + c] - mean[c];
        x += v * e0[c] * s0;
        y += v * e1[c] * s1;
      }
      out[p * 2] = x;
      out[p * 2 + 1] = y;
    }
    return out;
  }

  /* ========================================================= Single model runner */

  class SingleModel {
    constructor(opts, W0, H0) {
      this.opts = opts;
      this.n = opts.n;
      this.d = opts.d;
      this.k = opts.k;
      this.W = new Float64Array(W0);
      this.H = new Float64Array(H0);
      this.adamW = new AdamBuffer(this.W.length);
      this.adamH = new AdamBuffer(this.H.length);
      this.gW = new Float64Array(this.W.length);
      this.gH = new Float64Array(this.H.length);
      this.pred = new Float64Array(this.n * this.d);
      this.iter = 0;
      this.ripsCaches = new Array(this.k).fill(null);

      // Compute observed mean square for weight_scale="data"
      let sqSum = 0;
      let count = 0;
      const X = opts.X;
      const mask = opts.mask;
      for (let i = 0; i < this.n * this.d; i++) {
        if (!mask || mask[i]) {
          sqSum += X[i] * X[i];
          count++;
        }
      }
      this.obsCount = Math.max(1, count);
      this.dataScale = sqSum / this.obsCount;
      this.histRmse = [];
      this.histPen = [];
      this.histRec = [];
      this.histExtra = [];
      this.lastInfo = null;
    }

    _rampFactor(start, ramp) {
      if (this.iter < start) return 0;
      if (ramp <= 0) return 1;
      const elapsed = this.iter - start;
      if (elapsed >= ramp) return 1;
      const p = (elapsed + 1) / (ramp + 1);
      return 0.5 * (1 - Math.cos(Math.PI * p));
    }

    evaluateAndStep(params, doStep) {
      const { X, mask, ref, mode, task, R, C, edges, nVertices, embedDim, delay, h1Targets, targets, constraint } = this.opts;
      const { n, d, k, W, H, gW, gH, pred } = this;
      gW.fill(0);
      gH.fill(0);

      // Forward + MSE reconstruction gradient
      let sqErr = 0;
      const invN = 1 / this.obsCount;
      for (let i = 0; i < n; i++) {
        const wOff = i * k;
        const xOff = i * d;
        for (let j = 0; j < d; j++) {
          let p = 0;
          for (let c = 0; c < k; c++) p += W[wOff + c] * H[c * d + j];
          pred[xOff + j] = p;
          if (!mask || mask[xOff + j]) {
            const err = p - X[xOff + j];
            sqErr += err * err;
            const g = 2 * invN * err;
            for (let c = 0; c < k; c++) {
              gW[wOff + c] += g * H[c * d + j];
              gH[c * d + j] += g * W[wOff + c];
            }
          }
        }
      }
      const rmse = Math.sqrt(sqErr * invN);
      const scaleMult = this.opts.weightScale === "data" ? this.dataScale : 1.0;

      let penalty = 0;
      let tvPenalty = 0;
      let topoPenalty = 0;
      let extraMetric = 0;
      let diagrams = null;
      let extraData = null;

      if (params.tvWeight > 0 && R && C) {
        tvPenalty = accumulateTVGrad(H, gH, k, R, C, params.tvWeight * scaleMult);
        penalty += params.tvWeight * tvPenalty;
      }

      const topoRamp = this._rampFactor(params.startIter || 0, params.rampIter || 0);
      const effWeight = params.weight * scaleMult * topoRamp;

      if (task === "hangul_h0" && (!doStep || effWeight > 0)) {
        diagrams = new Array(k);
        let h0Loss = 0;
        for (let row = 0; row < k; row++) {
          const ph = planarSuperlevelPH(H, row * d, R, C, mode);
          diagrams[row] = ph;
          let rowL = 0;
          for (let p = 0; p < ph.h0.length; p++) {
            const { b, d: dv, bi, di } = ph.h0[p];
            const lf = b - dv;
            rowL += lf * lf;
            if (effWeight > 0) {
              const g = (2 * effWeight * lf) / k;
              gH[row * d + bi] += g;
              gH[row * d + di] -= g;
            }
          }
          h0Loss += rowL / k;
        }
        topoPenalty = h0Loss;
        penalty += h0Loss;
      } else if (task === "h1_target" && (!doStep || effWeight > 0)) {
        diagrams = new Array(k);
        const topLife = new Float64Array(k);
        const topPair = new Array(k).fill(null);
        let h0Loss = 0;
        let extraH1 = 0;
        for (let row = 0; row < k; row++) {
          const ph = planarSuperlevelPH(H, row * d, R, C, mode);
          diagrams[row] = ph;
          for (let p = 0; p < ph.h0.length; p++) {
            const { b, d: dv, bi, di } = ph.h0[p];
            const lf = b - dv;
            h0Loss += lf * lf;
            if (effWeight > 0) {
              const g = (2 * effWeight * lf) / k;
              gH[row * d + bi] += g;
              gH[row * d + di] -= g;
            }
          }
          if (ph.h1.length > 0) {
            const lead = ph.h1[0];
            topLife[row] = lead.b - lead.d;
            topPair[row] = lead;
            for (let p = 1; p < ph.h1.length; p++) {
              const { b, d: dv, bi, di } = ph.h1[p];
              const lf = b - dv;
              extraH1 += lf * lf;
              if (effWeight > 0) {
                const g = (2 * effWeight * lf) / k;
                gH[row * d + bi] += g;
                gH[row * d + di] -= g;
              }
            }
          }
        }
        const sRows = Array.from({ length: k }, (_, i) => i).sort((a, b) => topLife[b] - topLife[a]);
        const tDesc = [...h1Targets].sort((a, b) => b - a);
        let targetLoss = 0;
        for (let pos = 0; pos < k; pos++) {
          const row = sRows[pos];
          const err = topLife[row] - tDesc[pos];
          targetLoss += err * err;
          if (effWeight > 0 && topPair[row]) {
            const g = (2 * effWeight * err) / k;
            gH[row * d + topPair[row].bi] += g;
            gH[row * d + topPair[row].di] -= g;
          }
        }
        topoPenalty = (h0Loss + extraH1 + targetLoss) / k;
        penalty += topoPenalty;
      } else if (task === "clique") {
        const res = accumulateCliqueGrad(H, gH, k, edges, nVertices, params.alpha || 1.0, effWeight);
        topoPenalty = res.penalty;
        penalty += res.penalty;
        extraMetric = res.score;
        extraData = { rowScores: res.rowScores, masks: res.masks };
      } else if (task === "periodicity" && (!doStep || effWeight > 0)) {
        const res = accumulatePeriodicityGrad(H, gH, k, d, embedDim, delay, targets, effWeight, this.ripsCaches, doStep);
        topoPenalty = res.penalty;
        penalty += res.penalty;
        // Periodicity gap: mean of top n_periodic minus mean of rest
        const nPer = targets.filter(v => v >= 0.5).length;
        const sorted = Array.from(res.scores).sort((a, b) => a - b);
        const low = sorted.slice(0, k - nPer);
        const high = sorted.slice(k - nPer);
        const mLow = low.reduce((a, b) => a + b, 0) / (low.length || 1);
        const mHigh = high.reduce((a, b) => a + b, 0) / (high.length || 1);
        extraMetric = mHigh - mLow;
        extraData = { scores: res.scores, pairs: res.pairs, pcs: res.pcs };
      }

      if (doStep) {
        const lr = params.lr;
        this.adamW.step(W, gW, lr);
        this.adamH.step(H, gH, lr);
        for (let i = 0; i < W.length; i++) if (W[i] < 0) W[i] = 0;
        projectBasis(H, k, d, constraint);
        this.iter++;
      }

      return { rmse, penalty, tvPenalty, topoPenalty, extraMetric, diagrams, extraData };
    }

    snapshot(params, threshold) {
      const { ref, mask, R, C, mode, targets, task } = this.opts;
      const { n, d, k, W, H, pred } = this;
      const evalInfo = this.evaluateAndStep(params, false);
      const match = ref ? matchPermutation(ref, H, k, d) : { perm: Array.from({ length: k }, (_, i) => i), recovery: 0 };

      let unobsRmse = null;
      if (mask && ref) {
        // Compute unobserved pixel RMSE across matched reference basis atoms
        const permMask = new Uint8Array(d);
        for (let j = 0; j < d; j++) {
          let obs = 0;
          for (let i = 0; i < n; i++) if (mask[i * d + j]) { obs = 1; break; }
          permMask[j] = obs;
        }
        let s = 0, cnt = 0;
        for (let i = 0; i < n; i++) {
          for (let j = 0; j < d; j++) {
            if (!permMask[j]) {
              const e = pred[i * d + j] - this.opts.XClean[i * d + j];
              s += e * e;
              cnt++;
            }
          }
        }
        unobsRmse = cnt > 0 ? Math.sqrt(s / cnt) : NaN;
      }

      this.histRmse.push(evalInfo.rmse);
      this.histPen.push(evalInfo.penalty);
      this.histRec.push(match.recovery);
      this.histExtra.push(unobsRmse !== null ? unobsRmse : evalInfo.extraMetric);

      const Hmatched = new Float64Array(k * d);
      const Wmatched = new Float64Array(n * k);
      const bettis = R && C ? [] : null;
      const diagsOut = evalInfo.diagrams ? [] : null;

      for (let r = 0; r < k; r++) {
        const src = match.perm[r];
        Hmatched.set(H.subarray(src * d, (src + 1) * d), r * d);
        for (let i = 0; i < n; i++) Wmatched[i * k + r] = W[i * k + src];
        if (bettis) bettis.push(bettiT(H, src * d, R, C, mode, threshold));
        if (diagsOut) {
          const ph = evalInfo.diagrams[src];
          diagsOut.push({
            h0: ph.h0.slice(0, 40),
            h1: ph.h1.slice(0, 20),
          });
        }
      }

      let extraOut = null;
      if (task === "clique" && evalInfo.extraData) {
        extraOut = {
          cliqueScore: evalInfo.extraMetric,
          rowScores: match.perm.map(idx => evalInfo.extraData.rowScores[idx]),
          masks: match.perm.map(idx => Array.from(evalInfo.extraData.masks[idx])),
        };
      } else if (task === "periodicity" && evalInfo.extraData) {
        extraOut = {
          gap: evalInfo.extraMetric,
          scores: match.perm.map(idx => evalInfo.extraData.scores[idx]),
          clouds: match.perm.map(idx => {
            const pc = evalInfo.extraData.pcs[idx];
            return Array.from(pca2D(pc.pts, pc.nPts, pc.dim));
          }),
          targets,
        };
      }

      return {
        iter: this.iter,
        rmse: evalInfo.rmse,
        penalty: evalInfo.penalty,
        tvPenalty: evalInfo.tvPenalty,
        topoPenalty: evalInfo.topoPenalty,
        recovery: match.recovery,
        unobsRmse,
        H: Array.from(Hmatched),
        W: Array.from(Wmatched),
        pred: Array.from(pred),
        bettis,
        diagrams: diagsOut,
        extra: extraOut,
        histRmse: this.histRmse.slice(),
        histPen: this.histPen.slice(),
        histRec: this.histRec.slice(),
        histExtra: this.histExtra.slice(),
      };
    }
  }

  /* ============================================================== DualSession */

  class DualSession {
    constructor(config) {
      this.config = config;
      const X = config.X instanceof Float64Array ? config.X : Float64Array.from(config.X);
      const mask = config.mask ? (config.mask instanceof Uint8Array ? config.mask : Uint8Array.from(config.mask)) : null;
      const ref = config.ref ? (config.ref instanceof Float64Array ? config.ref : Float64Array.from(config.ref)) : null;
      const XClean = config.XClean ? (config.XClean instanceof Float64Array ? config.XClean : Float64Array.from(config.XClean)) : X;

      const { W, H } = initializeNMF(
        X,
        mask,
        config.n,
        config.d,
        config.k,
        config.init || "nndsvda",
        config.seed || 0,
        config.constraint || "unit_max"
      );
      const shared = {
        ...config,
        X,
        XClean,
        mask,
        ref,
      };
      this.top = new SingleModel(shared, W, H);
      this.base = new SingleModel(shared, W, H);
      this.topParams = {
        weight: config.weight,
        tvWeight: config.tvWeight || 0,
        alpha: config.alpha || 1.0,
        lr: config.lr,
        startIter: config.startIter || 0,
        rampIter: config.rampIter || 0,
      };
      this.baseParams = {
        weight: 0,
        tvWeight: config.baseTvWeight || 0,
        alpha: config.alpha || 1.0,
        lr: config.lr,
        startIter: 0,
        rampIter: 0,
      };
      this.threshold = config.threshold || 0.4;
    }

    setParams(p) {
      if (p.weight !== undefined) this.topParams.weight = p.weight;
      if (p.tvWeight !== undefined) {
        this.topParams.tvWeight = p.tvWeight;
        if (this.config.baseMatchesTv) this.baseParams.tvWeight = p.tvWeight;
      }
      if (p.alpha !== undefined) {
        this.topParams.alpha = p.alpha;
        this.baseParams.alpha = p.alpha;
      }
      if (p.lr !== undefined) {
        this.topParams.lr = p.lr;
        this.baseParams.lr = p.lr;
      }
      if (p.threshold !== undefined) this.threshold = p.threshold;
    }

    step(nSteps) {
      for (let s = 0; s < nSteps; s++) {
        this.top.evaluateAndStep(this.topParams, true);
        this.base.evaluateAndStep(this.baseParams, true);
      }
      return this.snapshot();
    }

    snapshot() {
      return {
        iter: this.top.iter,
        top: this.top.snapshot(this.topParams, this.threshold),
        base: this.base.snapshot(this.baseParams, this.threshold),
      };
    }
  }

  return {
    decodeU8B64,
    decodeMaskB64,
    initializeNMF,
    planarSuperlevelPH,
    bettiT,
    kruskalMaxMask,
    accumulateTVGrad,
    accumulateCliqueGrad,
    accumulatePeriodicityGrad,
    delayPointCloud,
    computeRipsH1TopPairing,
    projectBasis,
    pca2D,
    matchPermutation,
    DualSession,
  };
});
