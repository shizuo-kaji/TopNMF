"""Compare periodicity scores on four repeating and four aperiodic signal families."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import signal
from sklearn.metrics import roc_auc_score

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from TopNMF import periodicity_scores


GROUPS = (
    "sine", "triangle", "square", "pulse train",
    "partial cycle", "single pulse", "trend", "AR noise",
)


def generate_signals(seed: int = 816) -> tuple[np.ndarray, np.ndarray]:
    """Generate 24 noisy examples per family, with 96 samples per example.

    Parameters
    ----------
    seed : int
        Seed for the waveform parameters and additive Gaussian noise.

    Returns
    -------
    signals, groups : tuple of np.ndarray
        Signal matrix and corresponding integer indices into ``GROUPS``.
        Group indices zero through three denote repeating signals.
    """
    rng = np.random.default_rng(seed)
    time = np.arange(96)
    examples_per_family = 24
    rows = []
    for _ in range(examples_per_family):
        period = rng.uniform(10, 26)
        phase = rng.random()
        cycles = time / period + phase
        noise = rng.uniform(0.03, 0.2)
        waveforms = (
            np.sin(2 * np.pi * cycles),
            signal.sawtooth(2 * np.pi * cycles, width=rng.uniform(0.2, 0.8)),
            signal.square(2 * np.pi * cycles, duty=rng.uniform(0.15, 0.6)),
            np.exp(-0.5 * (((cycles + 0.5) % 1 - 0.5) / rng.uniform(0.06, 0.15)) ** 2),
            np.sin((time / 96 * rng.uniform(0.55, 1) + phase) * 2 * np.pi),
            np.exp(-0.5 * ((time - rng.uniform(20, 76)) / rng.uniform(2, 15)) ** 2),
            np.power(time / 96, rng.uniform(0.4, 3)),
            signal.lfilter([1], [1, -rng.uniform(0, 0.92)], rng.normal(size=time.size)),
        )
        for wave in waveforms:
            rows.append((wave - wave.mean()) / wave.std() + noise * rng.normal(size=time.size))
    return np.stack(rows), np.tile(np.arange(len(GROUPS)), examples_per_family)


def main() -> None:
    """Print family mean scores and pooled discrimination AUROC.

    Parameters
    ----------
    None

    Returns
    -------
    None
        The table is written to standard output.
    """
    rows, groups = generate_signals()
    scores = {
        method: periodicity_scores(rows, embedding_dimension=4, delay=4, method=method)
        for method in ("persistence", "hybrid", "repetition")
    }
    print(f"{'Signal family':<16}", *(f"{method:>12}" for method in scores))
    for index, group in enumerate(GROUPS):
        means = [values[groups == index].mean() for values in scores.values()]
        print(f"{group:<16}", *(f"{value:12.6f}" for value in means))
    aucs = [roc_auc_score(groups < 4, values) for values in scores.values()]
    print(f"{'Pooled AUROC':<16}", *(f"{value:12.6f}" for value in aucs))


if __name__ == "__main__":
    main()
