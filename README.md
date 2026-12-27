# TopNMF

TopNMF is a Python library for non-negative matrix factorization with penalties
on the persistent homology of the learned components. It supports time series,
images, and edge-weighted graphs, and accompanies
*Non-negative Matrix Factorisation with Topological Regularisation*
([arXiv:2606.17531](https://arxiv.org/abs/2606.17531)).

**[Interactive demo](https://shizuo-kaji.github.io/TopNMF/)** ·
[Read the manual](https://shizuo-kaji.github.io/TopNMF/manual.html) ·
[Notebooks](docs/experiments.md) ·
[Paper](https://arxiv.org/abs/2606.17531)

<picture>
  <source media="(max-width: 740px)" srcset="docs/images/pipeline-mobile.svg">
  <img src="docs/images/pipeline.svg" alt="Observed data X is factorized as W times H. Each basis row H[j] passes through a filtration (sliding-window Rips for 1D signals, cubical complex for 2D grids, spanning tree for graphs) to produce a persistence diagram. Reconstruction loss updates W and H, while the topological penalty updates H only.">
</picture>

Each basis row passes through a [filtration](docs/persistence.md) matching its
domain: a sliding-window embedding for 1D signals, a cubical complex for 2D
grids, or a spanning tree for edge-weighted graphs. Gradients from the
reconstruction loss update `W` and `H`; gradients from the topological penalty
update `H`.

## Quickstart

Install with Python 3.10 or later:

```bash
python -m pip install git+https://github.com/shizuo-kaji/TopNMF.git
```

Or from a local clone:

```bash
python -m pip install -e .
```

Recover three overlapping cliques from three edge-weighted mixtures on a
9-vertex graph:

```python
from TopNMF import (
    CliqueRegularizer,
    OptimizationConfig,
    TopologicalNMF,
    generate_edge_weighted_graph,
)

X, edges = generate_edge_weighted_graph()  # 3 mixtures of 3 cliques
X /= X.max(axis=1, keepdims=True)

model = TopologicalNMF(
    n_components=3,
    regularizers=[CliqueRegularizer(edges, weight=0.01, reduction="mean")],
    optimization=OptimizationConfig(init="nndsvdar", patience=0),
    random_state=0,
)
W = model.fit_transform(X)
for row in model.components_:
    print(sorted({v for edge, w in zip(edges, row) if w > 0.01 for v in edge}))
# [1, 2, 3, 4, 5]
# [6, 7, 8, 9]
# [5, 6, 7]
```

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/cliques-mobile.svg">
  <img src="docs/images/cliques.svg" alt="Three observed edge-weighted mixtures on 9 vertices are factorized with CliqueRegularizer at weight 0.01 into the three exact cliques {1,2,3,4,5}, {5,6,7}, and {6,7,8,9}.">
</picture>

Multiple non-negative factorizations fit these mixtures with near-zero error.
Unregularized NMF leaves shared edges mixed across components;
`CliqueRegularizer` favors components whose edge weights concentrate on a
single clique via the maximum-spanning-tree identity for `CP_α`. Try the
[weight slider](https://shizuo-kaji.github.io/TopNMF/#graphs) to see how
too large a weight overshoots and merges cliques.

On 2D grids, penalizing finite superlevel `H₀` squared persistence suppresses
disconnected stroke fragments. Six `32 × 32` Hangul syllables (`가`, `다`, `라`,
`갸`, `댜`, `랴`) share five consonant and vowel components (jamo). Plain NMF
splits strokes across components (`β₀ ≥ 2`), whereas `PersistenceRegularizer`
with a V-construction cubical filtration recovers all five connected jamo
(`β₀ = 1`). Watch the basis evolve iteration by iteration in the
[character decomposition demo](https://shizuo-kaji.github.io/TopNMF/#characters).

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/hangul-mobile.svg">
  <img src="docs/images/hangul.svg" alt="Six 32x32 Hangul syllables (ga, da, la, gya, dya, lya) factorized into five basis components. Plain NMF produces disconnected stroke fragments with beta_0 between 2 and 3 (recovery 0.78), while TopNMF with superlevel H_0 regularization recovers all five connected jamo with beta_0 = 1 (recovery 1.00).">
</picture>

## Objective and modalities

For a non-negative matrix `X`, `TopologicalNMF` minimizes

```text
reconstruction(X, W @ H) + sum(term.weight * term.penalty(W, H))
```

subject to `W >= 0`, `H >= 0`, and by default `max(H[j]) = 1` for each basis
row `H[j]`. Every structural prior is an independent `Regularizer`; passing no
regularizers yields plain projected-gradient NMF.

| Domain | Regularizer / filtration | Guide |
| --- | --- | --- |
| 1D periodic signals | `PeriodicityRegularizer`, `SlidingWindowFiltration` | [Periodicity in signals](docs/periodicity.md) |
| 2D images and grids | `PersistenceRegularizer`, `DirectFiltration`, `CubicalComplex` | [Persistence on grids](docs/persistence.md) |
| Edge-weighted graphs | `CliqueRegularizer`, `GraphFiltration`, `GraphFiltrationPH` | [Graphs and cliques](docs/graphs.md) |
| Incomplete data & sparsity | `fit(X, mask=...)`, `L1Regularizer`, `HoyerRegularizer`, `TotalVariationRegularizer` | [Model and objective](docs/model.md) |

## Documentation

| Task | Guide |
| --- | --- |
| Install and browse all chapters | [Manual overview](docs/README.md) |
| Estimator API, masks, basis constraints, standard penalties | [Model and objective](docs/model.md) |
| Cubical filtrations, scores, connected-support and hole-target examples | [Persistence on grids](docs/persistence.md) |
| Sliding-window periodicity (PerS, repetition, hybrid) | [Periodicity in signals](docs/periodicity.md) |
| Clique-promoting penalty and graph essential classes | [Graphs and cliques](docs/graphs.md) |
| Solvers, presets, weight scaling, pairing reuse | [Optimization](docs/optimization.md) |
| `fit_auto`, weight paths, masked CV, rank and window selection | [Automatic selection](docs/selection.md) |
| Pooled RMSE, NNLS refit, `BenchmarkSuite`, adapters | [Evaluation and benchmarks](docs/evaluation.md) |
| Example notebooks, solver comparison, MP4 videos | [Notebooks and videos](docs/experiments.md) |

## Citation

If you use TopNMF in research, please cite the preprint
([arXiv:2606.17531](https://arxiv.org/abs/2606.17531)). Metadata is available
in [CITATION.cff](CITATION.cff).

```bibtex
@article{topnmf2026,
  title={Non-negative Matrix Factorisation with Topological Regularisation},
  author={de Jong van Lier, Matias and Kaji, Shizuo and Kim, Keunsu},
  journal={arXiv preprint arXiv:2606.17531},
  year={2026}
}
```

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgments

We thank Google Gemini and Anthropic's Claude for their help with algorithm
design, implementation, code review, testing, documentation, and the
interactive demo.
