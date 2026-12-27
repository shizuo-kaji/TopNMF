# Model and objective

[Manual](README.md) · Next: [Persistence on grids](persistence.md)

## Objective

Given a non-negative sample-by-feature matrix `X` of shape `(n_samples, n_features)`,
`TopologicalNMF` minimizes

```text
reconstruction(X, W @ H) + sum(term.weight * term.penalty(W, H))
```

subject to `W >= 0`, `H >= 0`, and by default `max(H[j]) = 1` for every
component row `H[j]`. Each structural prior is an independent `Regularizer`
object with a unique `name`, a scalar `weight`, and an optional zero-based
`start_iteration`.

When `regularizers` is empty, the estimator fits plain projected-gradient NMF.
A term whose `weight` is zero or whose `start_iteration` has not been reached
contributes an exact zero and its penalty is not evaluated.

```python
from TopNMF import (
    HoyerRegularizer,
    L1Regularizer,
    OptimizationConfig,
    TopologicalNMF,
    TotalVariationRegularizer,
)

model = TopologicalNMF(
    n_components=4,
    regularizers=[
        L1Regularizer(weight=1e-3, factor="coefficients"),
        HoyerRegularizer(0.8, weight=1e-2, factor="components"),
        TotalVariationRegularizer(weight=2e-3, shape=(32, 32)),
    ],
    optimization=OptimizationConfig(max_iter=1000, learning_rate=5e-3),
    random_state=0,
)
W = model.fit_transform(X)
H = model.components_
X_hat = model.inverse_transform()
```

## Estimator API

| Method | Behavior |
| --- | --- |
| `fit(X, initial_factors=None, callback=None, mask=None)` | Fit `W` and `H` to `X` and return `self` |
| `fit_transform(X, ...)` | Fit and return `coefficients_` (`W`) |
| `fit_auto(X, ...)` | Select a regularization weight (or run multi-start if no regularizers are active) and store metadata in `selection_result_` |
| `transform(X, max_iter=None)` | Solve per-sample NNLS on the CPU for new samples against the fitted basis |
| `inverse_transform(W=None)` | Return `W @ components_` (uses `coefficients_` if `W` is omitted) |

Fitted attributes:

| Attribute | Meaning |
| --- | --- |
| `coefficients_` | Non-negative sample coefficients `W` of shape `(n_samples, n_components)` |
| `components_` | Non-negative basis matrix `H` of shape `(n_components, n_features)` |
| `reconstruction_err_` | Pooled entrywise RMSE on fitted (or observed, if masked) entries |
| `history_` | Dict recording `objective`, `reconstruction`, and one series per regularizer name, starting at initialization |
| `n_iter_` | Number of completed optimization updates |
| `selected_iteration_` | History index corresponding to the returned factors (`objective = history_["objective"][selected_iteration_]`) |
| `selection_result_` | Result object populated by `fit_auto` |

## Basis-row constraints

Because `(W D)(D⁻¹ H) = W H` for any positive diagonal `D`, a scale-dependent
penalty on `H` can be driven toward zero by shrinking `H` and inflating `W`
unless the row scale is fixed. `OptimizationConfig(basis_constraint=...)`
controls how each basis row returns to its feasible set after each update:

| Value | Operation | Feasible set |
| --- | --- | --- |
| `"unit_max"` (default) | Clip to `[0, 1]` and pin a largest coordinate to `1` (minimum projection cost in the step metric) | `max(v) = 1` |
| `"scale"` | Clip to `v >= 0` and divide by the row maximum | `max(v) = 1` (multiplicative, preserves peak shape) |
| `"scale_compensated"` | Divide each clipped row by its maximum and multiply the matching column of `W` by the same factor (also rescales Adam moments) | `max(v) = 1` while preserving `W @ H` |
| `"clip"` | Clamp to `[0, 1]` | `max(v) <= 1` (convex box) |
| `"nonnegative"` | Clamp to `v >= 0` | `v >= 0` only |

Regularizers whose penalty changes under positive row scaling set
`requires_unit_max = True`. The estimator rejects combining such terms with
`"clip"` or `"nonnegative"`. Scale-invariant terms such as
`PeriodicityRegularizer` may be used with `"clip"`.

During initialization, rows enter the feasible set by rescaling `H` and
compensating `W` (`rescale_components_preserving_product`) rather than
clipping, so an initializer with row maxima above one keeps its shape. Under
`"clip"`, only rows exceeding `1` are rescaled.

## Masked fitting

Pass a binary or boolean matrix `mask` of the same shape as `X` to fit only on
observed entries:

```python
model.fit(X_obs, mask=obs_mask)
```

Entries with `mask == 0` are excluded from initialization (missing entries are
filled with the average of the observed row and column means, falling back to
whichever is available or the global mean, for initialization only), data
scaling (`weight_scale="data"`), reconstruction gradients, and
`reconstruction_err_`. On pixels where `mask[:, p] == 0` for every sample,
the reconstruction loss has zero gradient, so the reconstructed value is
determined by initialization and the regularizers.

## Standard and custom regularizers

| Class | Role |
| --- | --- |
| `L1Regularizer(weight, factor=...)` | Entrywise L1 penalty on `"coefficients"` or `"components"` |
| `HoyerRegularizer(target, weight, factor=...)` | Squared error toward a target Hoyer sparsity in `[0, 1]` |
| `TotalVariationRegularizer(weight, shape=...)` | Sum of squared adjacent differences on 1D or 2D components |
| `GraphLaplacianRegularizer(adjacency, weight=..., factor=...)` | Dirichlet energy over a symmetric feature or sample adjacency matrix (use `edge_line_graph_adjacency(edges)` for edge-valued features) |
| `CallableRegularizer(fn, weight, name=..., factor=..., scale_degree=...)` | Arbitrary differentiable PyTorch penalty accepting `(W, H)` |

Declare `factor="components"` on a basis-only `CallableRegularizer` if you plan
to use it with `solver="variable_projection"`.

## Conventions relative to the paper

The paper [arXiv:2606.17531](https://arxiv.org/abs/2606.17531) is the
mathematical reference for the topological scores. The library uses the
following conventions:

| Aspect | Paper | TopNMF |
| --- | --- | --- |
| Reconstruction term | Squared Frobenius norm | `mean_squared` by default for size stability; set `reconstruction="squared_frobenius"` to match the paper |
| Default optimizer | Projected Clarke subgradient with diminishing step sizes | Finite-step Adam (`solver="joint"`); see [Optimization](optimization.md) for alternatives |
| Clique score `CP_α` | Persistence-diagram expression | Exact Kruskal maximum-spanning-tree evaluation (agrees with `GraphFiltrationPH` up to tie-breaking) |
| Essential classes | Truncated at filtration end for `H₁` on graphs | Masked by `PersistenceInfo.essential` and excluded by default; pass `include_essential=True` on graphs |
| Reported RMSE | Entrywise error | Pooled entrywise RMSE: `sqrt(mean((X - W @ H)²))` |
