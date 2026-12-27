/* Web Worker wrapper for real-time TopNMF optimization. */
"use strict";

importScripts("solver.js");

let session = null;
let sessionId = 0;

onmessage = function (event) {
  const msg = event.data || {};
  try {
    if (msg.cmd === "init") {
      sessionId = msg.sessionId || 0;
      session = new self.TopNMFSolver.DualSession(msg.config);
      postMessage({ type: "snapshot", id: msg.id, sessionId, snap: session.snapshot() });
    } else if (msg.cmd === "setParams") {
      if (session && msg.sessionId === sessionId) session.setParams(msg.params);
      postMessage({ type: "ack", id: msg.id, sessionId });
    } else if (msg.cmd === "step") {
      if (!session || msg.sessionId !== sessionId) return;
      const snap = session.step(msg.count || 1);
      postMessage({ type: "snapshot", id: msg.id, sessionId, snap });
    }
  } catch (err) {
    postMessage({ type: "error", id: msg.id, sessionId, message: String(err && err.message ? err.message : err) });
  }
};
