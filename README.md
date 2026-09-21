# TopNMF

TopNMF is a research library for non-negative matrix factorisation with
composable structural priors, including persistent-homology penalties for
signals, images, and edge-weighted graphs.

It accompanies *Non-negative Matrix Factorisation with Topological
Regularisation* ([arXiv:2606.17531](https://arxiv.org/abs/2606.17531)). Version
2 is a deliberate API redesign: it does not preserve the version-1 fitting
interface.

## Design

For a non-negative data matrix `X`, the estimator minimises

```text
reconstruction(X, W @ H) + sum(term.weight * term.penalty(W, H))
```

subject to `W >= 0`, `H >= 0`, and, by default, `max(H[j]) = 1` for every
component. Each structural assumption is an independent `Regularizer`; the
optimizer has no special cases for signals, images, graphs, sparsity, or total
variation.

The package is split by responsibility:

```text
TopNMF/
├── config.py          numerical configuration
├── model.py           projected factorisation loop and estimator API
├── regularizers.py    composable objective terms and filtrations
├── losses.py          persistence-diagram and reconstruction scores
├── persistence/       cubical, Vietoris--Rips, and graph backends
├── optim.py           initialization, projections, and coefficient solver
├── evaluation.py      common notebook/benchmark metrics
├── benchmark.py       cross-implementation comparison adapters
├── reporting.py       shared publication figures and tables
├── signal_generation.py
└── visualization.py
```

## Installation

TopNMF requires Python 3.10 or newer.

```bash
pip install -e .
pip install -e ".[dev]"          # tests
pip install -e ".[notebook]"     # notebook data/analysis dependencies
pip install -e ".[comparison]"   # optional Nimfa baselines
```

## Plain and regularized NMF

Plain NMF is the empty-regularizer case:

```python
from TopNMF import OptimizationConfig, TopologicalNMF

model = TopologicalNMF(
    n_components=4,
    optimization=OptimizationConfig(max_iter=1000, learning_rate=5e-3),
    random_state=0,
)
W = model.fit_transform(X)
H = model.components_
X_hat = model.inverse_transform()
```

Regularizers compose explicitly:

```python
from TopNMF import HoyerRegularizer, L1Regularizer, TotalVariationRegularizer

model = TopologicalNMF(
    n_components=4,
    regularizers=[
        L1Regularizer(weight=1e-3, factor="coefficients"),
        HoyerRegularizer(0.8, weight=1e-2, factor="components"),
        TotalVariationRegularizer(weight=2e-3, shape=(32, 32)),
    ],
    random_state=0,
)
model.fit(X)
```

Every term has a unique name, a weight, and an optional `start_iteration`.
Unweighted values and the weighted total are stored once per optimizer step in
`model.history_`.

## Topological regularizers

### Periodic time-series components

The periodicity term implements the permutation-invariant sorted assignment in
the paper. There must be one target per component.

```python
from TopNMF import PeriodicityRegularizer, SlidingWindowFiltration

sliding_window = SlidingWindowFiltration(
    embedding_dimension=5,  # M + 1 in the paper
    delay=4,
)
periodicity = PeriodicityRegularizer(
    targets=[1.0, 1.0, 0.0, 0.0],
    filtration=sliding_window,
    weight=1e-2,
    start_iteration=100,
)

model = TopologicalNMF(4, regularizers=[periodicity], random_state=0)
model.fit(X)
```

### Grid-valued signals and images

`DirectFiltration` binds component shape to a persistence backend.
`PersistenceRegularizer` then applies any scalar diagram score.

```python
from functools import partial
from TopNMF import (
    CubicalComplex,
    DirectFiltration,
    PersistenceRegularizer,
    TopologicalNMF,
    weighted_total_squared_persistence,
)

filtration = DirectFiltration(
    CubicalComplex(superlevel=True, mode="V"),
    shape=(32, 32),
)
wtp0 = PersistenceRegularizer(
    filtration,
    partial(weighted_total_squared_persistence, dimensions=(0,), power=2),
    weight=1e-2,
    name="WTP2-H0",
)

model = TopologicalNMF(4, regularizers=[wtp0], random_state=0)
model.fit(images.reshape(len(images), -1))
```

The built-in persistence scores are:

- `total_squared_persistence`
- `weighted_total_squared_persistence`
- `persistence_sparsity`
- `target_persistence`

They exclude essential pairs explicitly. `target_persistence` compares sorted
lifetimes and pairs unmatched features with the diagonal; it is not a full
diagram Wasserstein distance.

### Clique-promoting graph components

The graph score uses the maximum-spanning-tree identity proved in the paper.
This avoids constructing a simplex tree and evaluates in `O(|E| log |E|)`.

```python
from TopNMF import CliqueRegularizer, TopologicalNMF

clique_prior = CliqueRegularizer(
    edges=edge_list,
    alpha=0.5,
    weight=1e-2,
)
model = TopologicalNMF(3, regularizers=[clique_prior], random_state=0)
model.fit(edge_weight_samples)
```

`PersistenceRegularizer` plus `GraphFiltration` remains available when the
diagram itself is needed. A graph carries no two-cells, so **every**
one-dimensional class is essential; `GraphFiltrationPH` truncates their deaths
at the end of the filtration (zero, for a superlevel filtration) and the score
helpers need `include_essential=True` to see them:

```python
from TopNMF import GraphFiltrationPH, total_squared_persistence

diagrams = GraphFiltrationPH(max_dim=1, superlevel=True)(edge_list, weights)
h0 = total_squared_persistence(diagrams, (0,))                          # tree edges
h1 = total_squared_persistence(diagrams, (1,), include_essential=True)  # non-tree edges
assert h0 + alpha * h1 == -CP_alpha(weights)   # Proposition 5.2 of the paper
```

Without the flag every one-dimensional graph score silently evaluates to zero.
Diagram coordinates from all backends are on the original value scale, so a
superlevel diagram has `birth > death`.

## Comparison framework

`BenchmarkSuite` gives all implementations the same sample-by-feature input,
standardises factors as `X ~= W @ H`, repeats common seeds, records runtime,
and evaluates every learned basis with the same metrics. By default it
maximum-normalises each basis and refits `W` with per-sample NNLS. Consequently,
RMSE measures basis quality rather than differences in factor scale or a
package-specific coefficient solver.

Built-in adapters cover:

- scikit-learn NMF, including L1/L2/elastic-net penalties on either factor;
- `FixedBasisAdapter`, which scores a known basis -- typically the generating
  atoms of a synthetic study -- through the identical normalise/NNLS/metric
  path, giving a reference line. It matters whenever the observations are not
  an exact non-negative combination of the atoms: the bar images are clipped
  and the unimodal signals are noisy, so the generating atoms themselves score
  RMSE 0.099 and 0.0075 respectively, and any method scoring *below* those is
  reconstructing something the generative model does not contain;
- Nimfa LSNMF, SNMF, nonsmooth NMF, and binary matrix factorisation;
- Nimfa SNMNMF with a line-graph prior for edge features;
- Leiden via the official `leidenalg` package, converted from hard node
  communities to a binary edge-clique basis while retaining native partition
  quality separately;
- TopNMF and arbitrary callables.

```python
from TopNMF import (
    BenchmarkSuite,
    NimfaAdapter,
    SklearnNMFAdapter,
    TopNMFAdapter,
)

methods = [
    SklearnNMFAdapter(n_components=4, name="NMF"),
    SklearnNMFAdapter(
        n_components=4,
        alpha_components=0.05,
        l1_ratio=1.0,
        name="sparse NMF",
    ),
    NimfaAdapter("lsnmf", n_components=4),
    TopNMFAdapter(
        lambda seed: TopologicalNMF(
            4,
            regularizers=[make_topological_regularizer()],
            random_state=seed,
        )
    ),
]

suite = BenchmarkSuite(methods, seeds=[0, 1, 2, 3, 4])
records = suite.run(X_train, evaluation_matrix=X_test)
summary = suite.summarize(records)
table = suite.to_dataframe(records)  # optional pandas output
```

Use `parameter_grid(factory, candidates)` to materialise regularisation sweeps.
Method names should include their hyperparameters so the resulting table is
self-describing. Optional backends that are not installed produce explicit
`status="skipped"` records; numerical failures from installed methods are not
silently swallowed.

The comparison layer also replaces notebook-local copies of row
normalisation, NNLS coefficient fitting, pooled RMSE, relative reconstruction
error, Hoyer sparsity, atom matching, line-graph construction, sparse
scikit-learn NMF, and Nimfa network NMF.

## Estimator API

- `fit(X, initial_factors=None, callback=None)` fits the model.
- `fit_transform(X, ...)` returns training coefficients.
- `transform(X)` infers coefficients for new samples with batched
  multiplicative updates and a fixed basis.
- `inverse_transform(W=None)` reconstructs samples.
- `components_`, `coefficients_`, `n_iter_`, `reconstruction_err_`, and
  `history_` hold fitted state. `history_` has one entry per iteration plus a
  closing entry for the final iterate, which the loop reaches after its last
  scored step; the last entry and `components_` therefore describe the same
  point.
- `OptimizationConfig(keep_best=True)` returns the feasible iterate with the
  smallest evaluated objective instead of the last one. The scores are
  nonsmooth, so a constant-step optimizer can end on an upswing. It is off by
  default because the notebooks' reported runs are already converged.

Initialization is implemented locally rather than through scikit-learn's
private `_initialize_nmf`. Entering the feasible set rescales `W` inversely, so
initialization preserves `W @ H`.

`OptimizationConfig(basis_constraint=...)` chooses how a component row returns
to its feasible set after each step:

| value | operation | set |
|---|---|---|
| `"unit_max"` (default) | clip to `[0, 1]`, pin the argmax to 1 | `max(v) = 1`, exact Euclidean projection |
| `"scale"` | clip to `v >= 0`, divide by the row max | `max(v) = 1`, multiplicative — preserves the row's shape |
| `"clip"` | clamp to `[0, 1]` | `max(v) <= 1`, exact projection onto a **convex** set |
| `"nonnegative"` | clamp to `v >= 0` | non-negativity only |

`"clip"` is the same clamp that already enforces non-negativity, so the two
compose into one operation, and unlike `{v >= 0 : max(v) = 1}` the box
`[0, 1]^d` is convex, which is the setting projected first-order methods are
usually stated in. The trade is that the scale is no longer pinned, so a
scale-*dependent* score could be driven towards zero by shrinking a row;
`Regularizer.requires_unit_max` marks those and the model accepts only
`"unit_max"` or `"scale"` for them. The periodicity target is scale-invariant —
each sliding window is centred and normalised — so it is free to use `"clip"`,
and does so in the ECG study.

## Differences from the manuscript

The paper is the mathematical reference for the topological scores, but the
software intentionally differs in the following ways:

1. The paper writes the reconstruction term as squared Frobenius norm. The
   implementation defaults to mean squared error because its scale is stable
   across sample and feature counts. Set
   `OptimizationConfig(reconstruction="squared_frobenius")` for the paper's
   scaling; retune regularisation weights when switching.
2. The convergence discussion in the paper assumes a projected Clarke
   subgradient method with diminishing step sizes and bounded iterates. The
   implementation defaults to finite-step Adam with a fixed learning rate.
   That theorem therefore does not constitute a convergence guarantee for the
   default software optimizer.
3. The paper's core objective contains reconstruction plus topological
   regularisation. The package additionally supports coefficient/component
   L1, target Hoyer sparsity, total variation, and arbitrary callable terms.
4. The clique objective is evaluated directly from a Kruskal maximum spanning
   tree rather than indirectly through a persistence-diagram backend. The two
   formulas agree away from tie-dependent subgradient choices.
5. Essential persistence pairs carry a truncated finite death coordinate plus
   an `essential` mask, and the score helpers exclude them by default. Pass
   `include_essential=True` for the paper's `PH_1^tr` convention on graphs,
   where all one-dimensional classes are essential.
6. The implementation reports pooled entrywise RMSE,
   `sqrt(mean((X - W @ H)**2))`, consistently across models. It never labels
   the mean of per-sample RMSE values as RMSE.

## Version-2 migration and notebook protocol

The old `fit(..., lambda_top=..., PH_dims=..., target_periodicity=...)`
interface, mutable tensor attributes `W`/`V`, implicit persistence backend,
and `normalize_V_max` alias were removed. Construct explicit regularizer and
configuration objects instead. Several old loss names and their multi-purpose
calling convention were also removed in favour of one-purpose diagram scores.

The experiment notebooks now execute against the version-2 API and share the same
experimental contract:

- stochastic experiments are fitted for seeds 0, 1, and 2; the Hangul study
  uses one deterministic NNDSVDa run instead of repeating identical seed labels;
- component rows are maximum-normalised and coefficients are refitted by
  per-sample NNLS before evaluation;
- reconstruction error is pooled entrywise RMSE;
- seed-level and mean/standard-deviation tables are saved as CSV and LaTeX;
- basis and metric figures are saved as vector PDF and 300 dpi PNG;
- graph dataset, ground-truth, per-method basis, and per-metric panels are
  separate figure files so the manuscript can arrange them independently;
- setting `SHOW_MONITOR = True` in a notebook setup cell enables an in-place
  loss and basis monitor for its representative Top-NMF run;
- the core comparisons are scikit-learn NMF, its L1-regularised sparse variant,
  TV-NMF for ordered signals/images, and graph-Laplacian NMF for graph data.

The manuscript's real-world graph experiment remains
[`notebook/Edge-weighted_Graph.ipynb`](notebook/Edge-weighted_Graph.ipynb),
using the 2011 and 2012 SocioPatterns high-school contact networks. Class labels
are withheld from the factorisation objective and used only for post-hoc
within-class edge-mass evaluation.

The synthetic studies use longer Top-NMF runs than the first version-2 draft:
5,000 steps for periodic signals and bars, and 3,000 for unimodal signals. The
shorter budgets stopped while the topological objective was still changing and
reduced atom recovery substantially. With the revised budgets, the seeded mean
atom-recovery scores are 0.994 (periodic signal), 0.997 (unimodal signal), and
0.987 (bars).

The current notebooks intentionally differ from the manuscript snapshot in a
few operational details. The Hangul experiment is restored to 64 x 64 and to
the manuscript's deterministic NNDSVDa initialization. Seeded random filling
(`nndsvdar`) produced a poor local minimum in this rank-five/six-image problem:
under otherwise matched 5,000-step runs, RMSE changed from 0.0034 with NNDSVDa
to 0.0674 with NNDSVDar. Repeating deterministic NNDSVDa under different seed
labels would not measure uncertainty, so Hangul is reported as one run.
The 2-D notebook limits native numerical libraries to one thread. In the
reference conda environment, PyTorch and OpenBLAS load separate copies of
``libomp``; allowing both runtimes to create large thread pools can crash the
Jupyter kernel during SciPy's NNDSVD initialization. Single-thread execution
avoids that runtime conflict and is faster for these small matrices.
Each SocioPatterns class retains its five most active students instead of eight
to bound the complete edge-feature matrix. The MIT-BIH experiment uses plain
sliding windows labelled by whether they contain a PVC, rather than
beat-centred windows labelled by the central beat; beat centring makes a single
QRS pulse itself highly periodic in the sliding-window embedding and produces
unstable component assignments.
Optional, less widely used notebook baselines were removed in favour of the
task-appropriate comparison set above. The generic Nimfa adapters remain in
the package for additional referee-driven comparison runs.

The alternative-data investigation and its preflight checks are recorded in
[`notebook/GRAPH_REAL_WORLD_PLAN.md`](notebook/GRAPH_REAL_WORLD_PLAN.md).
The manuscript comparison uses NMF, sparse NMF, graph-Laplacian NMF, and
Top-NMF under the shared benchmark protocol.

The regenerated files in `notebook/output/` and their metric tables are the
source of the numerical values and figure assets in `paper/`.

## Development

Run the test suite with the environment used by the notebooks:

```bash
/opt/homebrew/Caskroom/miniconda/base/bin/python -m pytest
```

The current tests cover the estimator contract, projection, persistence
backends, essential-pair handling, regularizer gradients, shared metrics, and
multi-implementation benchmark records.

## Citation

```bibtex
@article{topnmf2026,
  title={Non-negative Matrix Factorisation with Topological Regularisation},
  author={de Jong van Lier, Matias and Kaji, Shizuo and Kim, Keunsu},
  journal={arXiv preprint arXiv:2606.17531},
  year={2026}
}
```

## Licence

MIT
