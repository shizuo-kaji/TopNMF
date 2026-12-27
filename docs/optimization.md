# Optimization

[Manual](README.md) · Previous: [Graphs and cliques](graphs.md) · Next: [Automatic selection](selection.md)

## Solvers

`OptimizationConfig(solver=...)` selects the update rule used to minimize the
weighted objective. Penalty weights and basis-row constraints apply identically
under every solver.

| Solver | Coefficient update | Basis update |
| --- | --- | --- |
| `"joint"` (default) | One PyTorch optimizer step on `W` and `H` together (default: Adam) | Same step, followed by basis projection or rescaling |
| `"scaled_gradient"` | Projected step scaled by reconstruction curvature and exponentially averaged penalty gradients | Corresponding curvature-scaled step on `H`; runs entirely on the fitting device |
| `"variable_projection"` | Exact per-sample NNLS solve on the CPU for every basis iterate | Projected PyTorch optimizer step on the reduced objective; active regularizers must depend only on `H` |

For `"scaled_gradient"`, the reconstruction curvature for the basis block under
mean squared error is `L_H = 2 * lambda_max(Wᵀ W) / (n * d)`. On Metal, the
maximum absolute row sum of the Gram matrix supplies an upper bound. The step
divides the sum of the reconstruction and penalty gradients coordinate by
coordinate by `L_H + RMS(g_R) / delta_t`, where `RMS` uses exponential decay
`0.975` and `delta_t` tapers from `learning_rate` to roughly one tenth over the
budget. Under `"unit_max"`, projection minimizes distance in the same diagonal
metric.

For `"variable_projection"`, each history entry in the reduced phase records
the new basis and its optimal NNLS coefficients. If an initial NNLS solve sets
a coefficient column to zero, that component receives no reconstruction
gradient. Set `joint_warmup` to an integer number of joint steps (or `"auto"`)
to warm up both factors before switching to NNLS updates. Early stopping and
`keep_best` begin once the switch and all scheduled regularizer activations
have occurred.

References:
[Lin, projected gradient methods for NMF](https://www.csie.ntu.edu.tw/~cjlin/papers/pgradnmf.pdf)
and
[van Leeuwen and Aravkin, variable projection](https://arxiv.org/abs/1601.05011).

## Presets

Two class-method presets bundle common stabilization settings:

- `OptimizationConfig.adaptive()` enables plateau learning-rate decay with
  best-iterate restoration, `keep_best=True`, dead-component revival, and
  trust-region pairing reuse (`pairing_cache_tolerance=5e-3`,
  `pairing_cache_max_steps=5`).
- `OptimizationConfig.robust()` enables data-unit weight scaling
  (`weight_scale="data"`), plateau decay, dead-component revival, and exact
  topological evaluations on every iteration.

## Weight scaling, schedules, and ramping

- `weight_scale="data"` multiplies each regularizer weight by the observed
  data scale (`mean(X_obs²)` for degree-0 penalties under `mean_squared`
  reconstruction), keeping weights dimensionless when `X` is rescaled.
- `lr_schedule="plateau"` or `"cosine"` tapers learning rates (or displacement
  scales) during the final active phase. `"plateau"` restores the best iterate
  and multiplies the rate by `lr_decay_factor` (default `0.3`) after
  `lr_patience` stalled updates down to `min_learning_rate`.
- `Regularizer(..., start_iteration=..., ramp_iterations=...)` delays and
  cosine-ramps a penalty from zero to its full weight.
- `backtracking=True` enables Zhang-Hager non-monotone step backtracking for
  `solver="scaled_gradient"`.

## Pairing reuse

`CubicalComplex`, `GudhiVietorisRipsComplex`, and `GraphFiltrationPH` support
reusable pairing plans (`compute_plan` / `evaluate_plan`). Setting
`pairing_cache_tolerance > 0` and `pairing_cache_max_steps > 1` reuses the
cached pairing or spanning tree while the row's infinity-norm displacement
stays within tolerance. Exactness guards force a fresh evaluation before
`keep_best` comparisons, plateau decisions, and early stopping, so those
decisions never act on stale surrogates.

## Initialization, revival, and stopping

- **NNDSVD initialization** (`"nndsvd"`, `"nndsvda"`, `"nndsvdar"`): uses the
  numerical rank of `X`. When more components are requested, it picks the
  sample with the largest positive residual norm, takes its positive residual
  as a new basis direction, and fits non-negative coefficients before seeding
  the next component. Average filling runs in units where the largest
  observation equals one.
- **Dead-component revival** (`revive_dead_components=True`): periodically
  attempts to re-seed inactive components from the largest positive residual
  row, accepting the move only when it strictly lowers the exact objective (up
  to `max_revivals` per component).
- **Keeping the best iterate** (`keep_best=True`): returns the lowest-objective
  feasible iterate evaluated during the final active phase, recorded at
  `model.selected_iteration_`.
- **Early stopping** (`patience > 0`, `tolerance`, `min_iter`): begins counting
  after warm-up and the last regularizer activation. Small decreases accumulate
  toward the relative tolerance threshold. Set `patience=0` to run the full
  update budget.
