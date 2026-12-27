# Persistence on grids

[Manual](README.md) · Previous: [Model and objective](model.md) · Next: [Periodicity in signals](periodicity.md)

## Filtrations and diagram conventions

`DirectFiltration` reshapes a single component row to a 1D or 2D grid and
passes it to a persistence backend such as `CubicalComplex`:

```python
from TopNMF import CubicalComplex, DirectFiltration

filtration = DirectFiltration(
    CubicalComplex(superlevel=True, mode="V"),
    shape=(32, 32),
)
```

- `superlevel=True` tracks bright features entering as the threshold decreases;
  `superlevel=False` (the default) tracks dark features entering as the
  threshold increases.
- `mode="V"` uses the vertex construction (4-neighbor foreground, 8-neighbor
  background in 2D). `mode="T"` uses the top-dimensional cell construction
  (8-neighbor foreground, 4-neighbor background in 2D). Match binary Betti
  evaluations to the chosen construction.

Every backend returns `(birth, death)` coordinates on the **original value
scale**, so a superlevel diagram has `birth > death`. Essential classes carry a
truncated finite death coordinate together with a boolean mask in
`PersistenceInfo.essential`. All diagram score helpers exclude essential pairs
by default.

## Built-in diagram scores

| Function | Description |
| --- | --- |
| `total_squared_persistence(diagrams, dimensions, include_essential=False)` | Sum of `(death - birth)²` over finite pairs in the requested dimensions |
| `weighted_total_squared_persistence(diagrams, dimensions, power=2, ...)` | Squared lifetimes weighted by `(1 - death)**power` (for superlevel grids in `[0, 1]`) |
| `persistence_sparsity(diagrams, dimensions, ...)` | Sparsity summary of finite lifetimes |
| `target_persistence(diagrams, targets, power=2.0)` | Sorted squared error against `{dimension: birth-death array}` targets, pairing unmatched features with the diagonal (not a full Wasserstein distance) |

All scores compute `abs(death - birth)`, so they work identically for sublevel
and superlevel filtrations.

## Connected-support example

To penalize disconnected fragments in `H₀` of 2D superlevel images:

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

## H1 target example

When the desired multiset of leading `H₁` hole lifetimes is known (for example,
two rings and two discs in a 4-component image factorization with
`h1_targets=(1.0, 1.0, 0.0, 0.0)`), wrap a permutation-invariant penalty in
`CallableRegularizer`:

```python
import torch
from TopNMF import (
    CallableRegularizer,
    CubicalComplex,
    DirectFiltration,
    TopologicalNMF,
    TotalVariationRegularizer,
    diagram_in_dimension,
    total_squared_persistence,
)

def make_h1_target_penalty(filtration, h1_targets):
    ordered = tuple(sorted((float(v) for v in h1_targets), reverse=True))

    def penalty(_W: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        target = H.new_tensor(ordered)
        h0_loss = H.new_zeros(())
        extra_h1 = H.new_zeros(())
        top_h1 = []
        for row in H:
            diagrams = filtration(row)
            h0_loss = h0_loss + total_squared_persistence(diagrams, (0,))
            d1 = diagram_in_dimension(diagrams, 1, finite_only=True)
            if d1 is None or d1.shape[0] == 0:
                top_h1.append(H.new_zeros(()))
            else:
                life = torch.sort((d1[:, 1] - d1[:, 0]).abs(), descending=True).values
                top_h1.append(life[0])
                if life.numel() > 1:
                    extra_h1 = extra_h1 + life[1:].square().sum()
        sorted_top = torch.sort(torch.stack(top_h1), descending=True).values
        target_loss = (sorted_top - target).square().sum()
        return (h0_loss + extra_h1 + target_loss) / H.shape[0]

    return penalty

shape = (20, 20)
filt = DirectFiltration(CubicalComplex(superlevel=True, mode="T"), shape=shape)
model = TopologicalNMF(
    4,
    regularizers=[
        TotalVariationRegularizer(weight=0.003, shape=shape),
        CallableRegularizer(
            make_h1_target_penalty(filt, (1.0, 1.0, 0.0, 0.0)),
            weight=0.12,
            name="h1_target",
            factor="components",
            scale_degree=0,
            start_iteration=80,
            ramp_iterations=100,
        ),
    ],
    random_state=0,
)
```

For components assigned target `1`, the `H₁` term pushes the creator value
(lowest point on the enclosing ridge) up and the destroyer value (interior
minimum) down. For components assigned target `0`, it suppresses spurious holes.
See `notebook/Topological_inpainting.ipynb` for the full incomplete-observation
protocol and TV baselines.
