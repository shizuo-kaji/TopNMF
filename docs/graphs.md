# Graphs and cliques

[Manual](README.md) · Previous: [Periodicity in signals](periodicity.md) · Next: [Optimization](optimization.md)

## Clique-promoting penalty

For graph-valued samples whose features are non-negative edge weights on a
fixed undirected graph, `CliqueRegularizer` favors components supported on
dense cliques by minimizing the negative of the paper's `CP_α` score:

```text
CP_alpha(w) = sum_{e in T} (1 - w_e)^2 + alpha * sum_{e not in T} w_e^2
```

Here `T` is a maximum spanning tree of the edge-weighted component row `w` on
`[0, 1]`. Rather than building a simplex tree, `CliqueRegularizer` evaluates
the identity directly in `O(|E| log |E|)` time using Kruskal's algorithm. For
simple graphs with at least 32 edges, it dispatches to SciPy's compiled
`minimum_spanning_tree` on stable descending edge ranks.

```python
from TopNMF import CliqueRegularizer, OptimizationConfig, TopologicalNMF

clique_prior = CliqueRegularizer(
    edges=edge_list,
    alpha=0.5,
    weight=1e-2,
    reduction="mean",
)
model = TopologicalNMF(
    3,
    regularizers=[clique_prior],
    optimization=OptimizationConfig(init="nndsvdar", patience=0),
    random_state=0,
)
model.fit(edge_weight_samples)
```

Note the sign convention: `CP_α` itself is a **reward** (larger is favored), so
the regularizer minimizes `-CP_α`. For `α = 1`, an all-ones row maximizes
`CP₁` globally on `K₉` (scoring `28`), so setting the penalty weight too high
drives reconstruction error up and merges distinct cliques. Always evaluate
weight sweeps alongside RMSE. On the synthetic 3-clique mixture
(`generate_edge_weighted_graph()`), recovery is exact across weights
`0.005–0.05` and degrades at `0.1` (`RMSE ≈ 0.269`, `CP₁ ≈ 13.56` vs reference
`8.33`, three-seed mean).

## Graph filtration and essential classes

Use `PersistenceRegularizer` together with `GraphFiltration` and
`GraphFiltrationPH` when you need the persistence diagram itself. Because a
graph has no two-cells, **every** one-dimensional homology class is essential.
`GraphFiltrationPH` truncates their death coordinates at the end of the
filtration (`0` for a superlevel filtration).

Pass `include_essential=True` whenever reading `H₁` from a graph diagram:

```python
import torch
from TopNMF import CliqueRegularizer, GraphFiltrationPH, total_squared_persistence

diagrams = GraphFiltrationPH(max_dim=1, superlevel=True)(edge_list, weights)
h0 = total_squared_persistence(diagrams, (0,))                          # tree edges
h1 = total_squared_persistence(diagrams, (1,), include_essential=True)  # non-tree edges

# Compare with CliqueRegularizer's penalty (which returns -CP_alpha)
alpha = 0.5
penalty = CliqueRegularizer(edge_list, weight=1.0, alpha=alpha).penalty(
    torch.empty(0), weights.unsqueeze(0)
)
assert torch.isclose(-(h0 + alpha * h1), penalty, atol=1e-5)
```

Here `edge_list` is a sequence of vertex pairs `(u, v)` and `weights` is a 1D
tensor of edge weights in `[0, 1]`. Note that `clique_quality_score` returns the
positive reward `h0 + alpha * h1`. Omitting `include_essential=True` silently
evaluates every `H₁` graph score to zero.

## Graph-Laplacian baseline

`GraphLaplacianRegularizer` provides the standard Dirichlet-energy smoothness
penalty on node or line-graph adjacencies for side-by-side comparison. The
benchmark suite also includes `NimfaNetworkAdapter` (line-graph NMF) and
`LeidenAdapter` (converting hard node communities to binary edge-clique bases);
see [Evaluation and benchmarks](evaluation.md).
