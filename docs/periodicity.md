# Periodicity in signals

[Manual](README.md) · Previous: [Persistence on grids](persistence.md) · Next: [Graphs and cliques](graphs.md)

## Sliding-window periodicity

`PeriodicityRegularizer` matches the sorted periodicity scores of the basis
rows to a supplied multiset of targets (one scalar per component). Because each
delay window is centered and L2-normalized before embedding, the score is
scale-invariant and may be used with `basis_constraint="clip"` as well as
`"unit_max"`.

Three scoring methods are shared by `PeriodicityRegularizer`,
`periodicity_scores` (NumPy), and `component_periodicity_scores` (PyTorch):

| Method | Interpretation |
| --- | --- |
| `"persistence"` (default) | PerS as defined in the paper: longest finite `H₁` lifetime in the normalized delay-embedding Vietoris-Rips diagram, divided by √3 ([Perea and Harer](https://arxiv.org/abs/1307.6188)) |
| `"repetition"` | Temporal autocorrelation repetition score using FFT-computed linear differences with YIN cumulative normalization ([de Cheveigne and Kawahara](https://doi.org/10.1121/1.1458024)) |
| `"hybrid"` | `R * (1 + clip(P, 0, 1)) / 2`, combining repetition `R` with loop persistence `P` |

The repetition score captures repeating pulses or square waves even when a
delay embedding produces an empty `H₁` diagram. The optional
`period_range=(lo, hi)` bounds candidate lags in **samples** (inclusive, within
`[2, n_samples // 2]`). Multiples of the fundamental period can also qualify.

## Usage

```python
from TopNMF import (
    PeriodicityRegularizer,
    SlidingWindowFiltration,
    TopologicalNMF,
    periodicity_scores,
)

filtration = SlidingWindowFiltration(
    embedding_dimension=5,  # M + 1 in the paper
    delay=4,
)
periodicity = PeriodicityRegularizer(
    targets=[1.0, 1.0, 0.0, 0.0],
    filtration=filtration,
    method="hybrid",
    period_range=(16, 24),
    weight=1e-2,
    start_iteration=100,
)

model = TopologicalNMF(4, regularizers=[periodicity], random_state=0)
model.fit(X)
scores = periodicity_scores(
    model.components_,
    embedding_dimension=5,
    delay=4,
    method="hybrid",
    period_range=(16, 24),
)
```

For `method="repetition"`, only `targets`, `weight`, and optional lag bounds
are needed. A constant signal scores zero. When a component has no measurable
return at any candidate lag, a positive `"hybrid"` target can have a zero
gradient.

To infer embedding dimension, delay, and lag bounds directly from data, use
`SlidingWindowFiltration.from_data(X)` or `suggest_sliding_window(X)` (see
[Automatic selection](selection.md)).

## Escaping empty H1 diagrams

With `method="persistence"`, a component whose delay embedding initially has no
`H₁` intervals receives zero gradient. Setting `repetition_warmup` in
`PeriodicityRegularizer` blends smoothly from `"hybrid"` to `"persistence"`
over the opening active iterations so that the component first develops a
repeating cycle.

## Vietoris-Rips backend

For dense delay point clouds, `GudhiVietorisRipsComplex` uses GUDHI's implicit
persistence reduction when available. It sorts edges by length (with
deterministic tie-breaking), computes the pairing, and gathers the original
edge lengths in PyTorch for backpropagation. Explicit distance cutoffs use
sparse graph construction. Because `PeriodicityRegularizer` requires only `H₁`,
it sets `min_dim=1` to skip constructing the `H₀` spanning forest.

## Noisy mixtures and baseline controls

On clean synthetic mixtures, plain NMF with exact updates can already match
periodic atoms closely. On noisy mixtures, `PeriodicityRegularizer` widens the
periodicity gap between periodic and non-periodic rows and reduces seed-to-seed
variance in atom recovery. Run `python notebook/compare_periodicity.py` to
compare `"persistence"`, `"repetition"`, and `"hybrid"` across noisy periodic
waveforms, isolated events, trends, and autocorrelated noise.
