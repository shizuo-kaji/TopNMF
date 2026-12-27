# TopNMF manual

TopNMF is a Python library for non-negative matrix factorization with composable
structural penalties, including persistent-homology regularizers for time
series, images, and edge-weighted graphs. It accompanies *Non-negative Matrix
Factorisation with Topological Regularisation*
([arXiv:2606.17531](https://arxiv.org/abs/2606.17531)).

## Installation

TopNMF requires Python 3.10 or later.

```bash
python -m pip install git+https://github.com/shizuo-kaji/TopNMF.git
```

From a local clone, install in editable mode:

```bash
python -m pip install -e .
```

Optional dependency groups cover testing, notebooks, video export, and external
baselines:

| Extra | Packages installed | Purpose |
| --- | --- | --- |
| `dev` | `pytest`, `pytest-cov` | Run the test suite |
| `notebook` | `pandas`, `scikit-image`, `wfdb` | Run the example notebooks |
| `video` | `imageio-ffmpeg` | Export MP4 optimization videos |
| `comparison` | `nimfa` | Optional Nimfa NMF baselines |
| `graph-comparison` | `python-igraph`, `leidenalg` | Optional Leiden graph baseline |

Install one or more extras with:

```bash
python -m pip install -e ".[dev,notebook]"
```

## Reading order

1. Start with the [estimator model and objective](model.md).
2. Read the guide for your data modality:
   [persistence on grids](persistence.md), [periodicity in signals](periodicity.md),
   or [graph cliques](graphs.md).
3. Configure solvers and convergence settings in [optimization](optimization.md).
4. Use [automatic selection](selection.md) when the rank or weight is unknown.
5. Compare methods on a common protocol with [evaluation and benchmarks](evaluation.md).

## Chapters

| Chapter | Contents |
| --- | --- |
| [Model and objective](model.md) | Factorization objective, estimator API, masks, basis constraints, standard penalties |
| [Persistence on grids](persistence.md) | `CubicalComplex`, `DirectFiltration`, diagram scores, connected-support and hole-target examples |
| [Periodicity in signals](periodicity.md) | `SlidingWindowFiltration`, `PeriodicityRegularizer`, PerS, repetition, and hybrid scores |
| [Graphs and cliques](graphs.md) | `CliqueRegularizer`, maximum-spanning-tree identity, `GraphFiltrationPH`, essential classes |
| [Optimization](optimization.md) | Solvers, presets, data-unit weight scaling, schedules, pairing reuse, initialization |
| [Automatic selection](selection.md) | `fit_auto`, regularization paths, masked cross-validation, rank and window inference |
| [Evaluation and benchmarks](evaluation.md) | Pooled RMSE, NNLS refit, `BenchmarkSuite`, adapters, reference basis |
| [Notebooks and videos](experiments.md) | Example notebooks, solver comparison summary, `FitMonitor`, `FitVideoRecorder` |

## Common tasks

- **Enforce connected image components:** see [connected support](persistence.md#connected-support-example).
- **Constrain hole counts on incomplete images:** see [H1 target penalty](persistence.md#h1-target-example).
- **Separate periodic and non-periodic waveforms:** see [Periodicity in signals](periodicity.md).
- **Extract overlapping cliques from edge weights:** see [Graphs and cliques](graphs.md).
- **Fit a matrix with missing entries:** see [masked fitting](model.md#masked-fitting).
- **Choose rank or penalty weight automatically:** see [Automatic selection](selection.md).
- **Export basis-evolution videos:** see [optimization videos](experiments.md#optimization-videos).

[Project overview, quickstart, citation, and license](../README.md)
