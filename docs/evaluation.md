# Evaluation and benchmarks

[Manual](README.md) · Previous: [Automatic selection](selection.md) · Next: [Notebooks and videos](experiments.md)

## Pooled RMSE definition

Every evaluation routine in TopNMF defines reconstruction error as the pooled
entrywise RMSE:

```text
RMSE = sqrt(mean over all entries of (X - W @ H)^2)
     = sqrt((1 / n) * sum_i ||x_i - x_hat_i||_2^2 / d)
```

Residuals are pooled across all entries **before** taking the square root.
Averaging per-sample RMSE values yields a strictly smaller functional by
Jensen's inequality and is not labeled as RMSE.

## Evaluation helpers

| Function | Role |
| --- | --- |
| `solve_coefficients_nnls(X, H)` | Per-sample NNLS coefficient refit with a KKT-certified vectorized fast path and SciPy fallback |
| `normalize_rows(H)` | Maximum-normalize basis rows to unit peak |
| `reconstruction_rmse(X, W, H)` | Pooled entrywise RMSE |
| `relative_reconstruction_error(X, W, H)` | Frobenius error relative to `X` |
| `atom_recovery_score(reference, learned)` | Optimal one-to-one cosine match (Hungarian assignment) between learned and reference rows |
| `clique_quality_score(H, edges, alpha=1.0)` | Mean `CP_α` reward across basis rows |
| `hoyer_sparsity(H)` | Mean Hoyer sparsity of basis rows |
| `periodicity_scores(H, ...)` | Per-row periodicity score (`"persistence"`, `"repetition"`, or `"hybrid"`) |
| `periodicity_gap(scores, n_periodic)` | Mean of the `n_periodic` largest scores minus the mean of the remaining scores |
| `evaluate_basis(X, H, ...)` | Shared evaluation dictionary after row normalization and NNLS refit |

## BenchmarkSuite

`BenchmarkSuite` passes the same sample-by-feature matrix to each method,
standardizes factor orientation as `X ≈ W @ H`, repeats common seeds, records
wall-clock runtime, and scores every learned basis through the identical
normalization and NNLS refit path.

Built-in adapters:

- `SklearnNMFAdapter`: scikit-learn NMF with optional L1/L2/elastic-net terms
- `FixedBasisAdapter`: scores a known generating basis through the exact same
  metric path to provide a reference line (essential when observations are
  noisy or clipped, where even the true atoms have non-zero RMSE)
- `NimfaAdapter`: LSNMF, SNMF, nonsmooth NMF, and binary MF (requires `[comparison]`)
- `NimfaNetworkAdapter`: SNMNMF with a line-graph prior for edge features
- `LeidenAdapter`: node communities from `leidenalg` converted to binary
  edge-clique bases while retaining native partition quality (requires `[graph-comparison]`)
- `TopNMFAdapter` and `CallableAdapter`

```python
from TopNMF import (
    BenchmarkSuite,
    NimfaAdapter,
    SklearnNMFAdapter,
    TopNMFAdapter,
    TopologicalNMF,
    parameter_grid,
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
            regularizers=[make_regularizer()],
            random_state=seed,
        )
    ),
]

suite = BenchmarkSuite(methods, seeds=[0, 1, 2, 3, 4])
records = suite.run(X_train, evaluation_matrix=X_test)
summary = suite.summarize(records)
table = suite.to_dataframe(records)
```

Use `parameter_grid(factory, candidates)` to generate self-describing
regularization sweeps. Missing optional backends emit explicit
`status="skipped"` records; numerical errors from installed backends are
raised rather than swallowed.

In `BenchmarkSuite.run_detailed`, successful `TopNMFAdapter` runs expose the
selected training objective and raw penalties in
`result.factorization.metadata["fit_metrics"]`, and the fitted training RMSE
in `metadata["training_rmse"]`.
