"""Configuration objects for :class:`TopNMF.model.TopologicalNMF`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Optional, Type

import torch


ReconstructionLoss = Literal["mean_squared", "squared_frobenius"]
BasisConstraint = Literal["unit_max", "scale", "clip", "nonnegative"]
Initialisation = Literal["random", "nndsvd", "nndsvda", "nndsvdar"]


@dataclass(frozen=True)
class OptimizationConfig:
    """Numerical settings for projected first-order optimisation.

    Parameters
    ----------
    max_iter : int, default=1000
        Maximum number of projected gradient iterations.
    learning_rate : float, default=0.005
        Optimizer learning rate.
    init : {"random", "nndsvd", "nndsvda", "nndsvdar"}
        Factor initialisation method.
    reconstruction : {"mean_squared", "squared_frobenius"}
        Scaling of the squared reconstruction loss. ``mean_squared`` is the
        dimension-stable default; ``squared_frobenius`` matches the manuscript.
    basis_constraint : {"unit_max", "scale", "clip", "nonnegative"}
        How each component row is returned to its feasible set after a step.

        - ``"unit_max"`` (default): Euclidean projection onto
          ``{v >= 0 : max(v) = 1}``, that is, clip to ``[0, 1]`` and pin the
          largest coordinate to one.
        - ``"scale"``: divide the clipped row by its maximum. It reaches the
          same set multiplicatively rather than by projection, so it preserves
          the row's shape instead of flattening its peak.
        - ``"clip"``: clamp to ``[0, 1]``, relaxing the constraint to
          ``max(v) <= 1``. This is the exact projection onto a *convex* set and
          is the same operation that already enforces non-negativity, so the
          two compose into a single clamp. Use it with a scale-invariant score
          such as the periodicity target; a scale-*dependent* score could
          otherwise be driven to zero by shrinking the row.
        - ``"nonnegative"``: clamp to ``v >= 0`` only.

        Scale-dependent regularizers (``Regularizer.requires_unit_max``) accept
        only ``"unit_max"`` and ``"scale"``.
    tolerance : float, default=1e-6
        Minimum relative improvement counted by early stopping.
    patience : int, default=100
        Number of non-improving iterations before stopping. Set to zero to
        disable early stopping.
    min_iter : int, default=20
        Minimum iterations before early stopping is considered.
    keep_best : bool, default=False
        Return the feasible iterate with the smallest evaluated objective
        rather than the last one. The scores are nonsmooth, so a constant-step
        optimizer can end on an upswing; this costs one factor-sized copy.
    optimizer_cls : type[torch.optim.Optimizer]
        PyTorch optimizer class.
    optimizer_options : mapping
        Additional optimizer keyword arguments.
    gradient_clip : float, optional
        Maximum gradient norm, or ``None`` to disable clipping.
    dtype : torch.dtype
        Tensor dtype used during fitting.
    verbose : bool, default=False
        Display a progress bar.
    """

    max_iter: int = 1000
    learning_rate: float = 5e-3
    init: Initialisation = "nndsvda"
    reconstruction: ReconstructionLoss = "mean_squared"
    basis_constraint: BasisConstraint = "unit_max"
    tolerance: float = 1e-6
    patience: int = 100
    min_iter: int = 20
    keep_best: bool = False
    optimizer_cls: Type[torch.optim.Optimizer] = torch.optim.Adam
    optimizer_options: Mapping[str, Any] = field(default_factory=dict)
    gradient_clip: Optional[float] = None
    dtype: torch.dtype = torch.float32
    verbose: bool = False

    def validate(self) -> None:
        """Validate the configuration.

        Returns
        -------
        None
            The method returns normally when all fields are valid.
        """
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.tolerance < 0:
            raise ValueError("tolerance must be non-negative")
        if self.patience < 0 or self.min_iter < 0:
            raise ValueError("patience and min_iter must be non-negative")
        if self.reconstruction not in {"mean_squared", "squared_frobenius"}:
            raise ValueError(f"unknown reconstruction loss: {self.reconstruction!r}")
        if self.basis_constraint not in {"unit_max", "scale", "clip", "nonnegative"}:
            raise ValueError(f"unknown basis constraint: {self.basis_constraint!r}")
        if self.init not in {"random", "nndsvd", "nndsvda", "nndsvdar"}:
            raise ValueError(f"unknown initialisation: {self.init!r}")
        if self.gradient_clip is not None and self.gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive when provided")
