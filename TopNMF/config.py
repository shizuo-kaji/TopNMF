"""Configuration objects for :class:`TopNMF.model.TopologicalNMF`."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral
from typing import Any, Literal, Mapping, Optional, Type

import torch


ReconstructionLoss = Literal["mean_squared", "squared_frobenius"]
BasisConstraint = Literal["unit_max", "scale", "scale_compensated", "clip", "nonnegative"]
Initialisation = Literal["random", "nndsvd", "nndsvda", "nndsvdar"]
Solver = Literal["joint", "variable_projection", "scaled_gradient"]
WeightScale = Literal["absolute", "data"]
LRSchedule = Literal["constant", "plateau", "cosine"]
WarmupSpec = int | Literal["auto"]


@dataclass(frozen=True)
class OptimizationConfig:
    """Numerical settings for projected first-order optimisation.

    Parameters
    ----------
    max_iter : int, default=1000
        Maximum number of projected gradient iterations.
    learning_rate : float, default=0.005
        Optimizer learning rate.
    solver : {"joint", "variable_projection", "scaled_gradient"}, default="joint"
        Joint projected optimization updates both factors. Variable projection
        solves the non-negative least-squares problem for the coefficients on
        the CPU at each basis iterate. Active penalties must depend only on
        the basis in this mode. Scaled gradient uses the reconstruction
        curvature for each factor and the recent sizes of the weighted
        penalty gradients to choose coordinate-wise steps. In this mode
        learning_rate controls the scale of regularization steps.
    joint_warmup : int or "auto", default=0
        Number of joint updates before variable projection. The basis
        optimizer starts with fresh state at the switch. With zero warm-up,
        the first factorization already uses optimal coefficients for its basis.
        With ``"auto"``, switching happens once a trial NNLS solve keeps every
        component active (or at half of ``max_iter``).
    init : {"random", "nndsvd", "nndsvda", "nndsvdar"}
        Factor initialisation method.
    reconstruction : {"mean_squared", "squared_frobenius"}
        Scaling of the squared reconstruction loss. ``mean_squared`` is the
        dimension-stable default; ``squared_frobenius`` matches the manuscript.
    basis_constraint : {"unit_max", "scale", "scale_compensated", "clip", "nonnegative"}
        How each component row is returned to its feasible set after a step.

        - ``"unit_max"`` (default): project onto ``{v >= 0 : max(v) = 1}``.
          In Euclidean distance this clips to ``[0, 1]`` and pins a largest
          coordinate to one. Scaled gradient uses its diagonal step metric
          to select the face with the smallest projection cost.
        - ``"scale"``: divide the clipped row by its maximum. It reaches the
          same set multiplicatively rather than by projection, so it preserves
          the row's shape instead of flattening its peak.
        - ``"scale_compensated"``: divide each clipped row by its maximum and
          multiply the matching coefficient column by the same scale so the
          product ``W @ H`` is preserved (and Adam moments are rescaled).
        - ``"clip"``: clamp to ``[0, 1]``, relaxing the constraint to
          ``max(v) <= 1``. This is the exact projection onto a *convex* set and
          is the same operation that already enforces non-negativity, so the
          two compose into a single clamp. Use it with a scale-invariant score
          such as the periodicity target; a scale-*dependent* score could
          otherwise be driven to zero by shrinking the row.
        - ``"nonnegative"``: clamp to ``v >= 0`` only.

        Scale-dependent regularizers (``Regularizer.requires_unit_max``) accept
        only ``"unit_max"``, ``"scale"``, and ``"scale_compensated"``.
    tolerance : float, default=1e-6
        Relative decrease from the last significant improvement needed to
        reset patience. Several smaller decreases can add up to this amount.
    patience : int, default=100
        Number of updates without a significant improvement before stopping.
        Counting starts after the warm-up and the last regularizer activation. Set
        to zero to disable early stopping.
    min_iter : int, default=20
        Minimum iterations before early stopping is considered.
    keep_best : bool, default=False
        Return the feasible iterate with the smallest evaluated objective in
        the final active phase. Its history index is ``selected_iteration_``.
    optimizer_cls : type[torch.optim.Optimizer]
        PyTorch optimizer class for joint updates and variable projection.
    optimizer_options : mapping
        Additional optimizer keyword arguments.
    gradient_clip : float, optional
        Maximum gradient norm for the PyTorch optimizer, or ``None``.
    dtype : torch.dtype
        Tensor dtype used during fitting.
    verbose : bool, default=False
        Display a progress bar.
    weight_scale : {"absolute", "data"}, default="absolute"
        How regularizer weights are interpreted. ``"absolute"`` uses the literal
        weights; ``"data"`` scales them by the observed data scale so weights
        are dimensionless across rescalings of ``X``.
    lr_schedule : {"constant", "plateau", "cosine"}, default="constant"
        Learning-rate (or displacement-scale) schedule during the final active
        phase. ``"plateau"`` restores the best iterate and decays the step size
        when progress stalls.
    lr_decay_factor : float, default=0.3
        Multiplicative decay applied on each plateau event.
    lr_patience : int, default=50
        Updates without sufficient improvement before decaying the step size
        when ``lr_schedule="plateau"``.
    min_learning_rate : float, default=1e-5
        Lower bound for decayed learning rates / displacement scales.
    revive_dead_components : bool, default=False
        Periodically attempt to re-seed inactive components from the largest
        positive residual row when doing so strictly lowers the exact objective.
    max_revivals : int, default=2
        Maximum number of accepted revivals per component.
    backtracking : bool, default=False
        Enable Zhang--Hager non-monotone step backtracking for
        ``solver="scaled_gradient"``.
    pairing_cache_tolerance : float, default=0.0
        Maximum infinity-norm displacement within which cached topological
        pairings or spanning trees may be reused. Zero disables caching.
    pairing_cache_max_steps : int, default=1
        Maximum consecutive iterations before forcing an exact pairing refresh.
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
    solver: Solver = "joint"
    joint_warmup: WarmupSpec = 0
    weight_scale: WeightScale = "absolute"
    lr_schedule: LRSchedule = "constant"
    lr_decay_factor: float = 0.3
    lr_patience: int = 50
    min_learning_rate: float = 1e-5
    revive_dead_components: bool = False
    max_revivals: int = 2
    backtracking: bool = False
    pairing_cache_tolerance: float = 0.0
    pairing_cache_max_steps: int = 1

    @classmethod
    def adaptive(cls, **overrides: Any) -> "OptimizationConfig":
        """Return an adaptive configuration with plateau decay and pairing reuse.

        Parameters
        ----------
        **overrides
            Field overrides applied on top of the adaptive defaults.

        Returns
        -------
        OptimizationConfig
            Validated adaptive configuration.
        """
        defaults: dict[str, Any] = {
            "keep_best": True,
            "lr_schedule": "plateau",
            "lr_decay_factor": 0.3,
            "lr_patience": 50,
            "min_learning_rate": 5e-5,
            "revive_dead_components": True,
            "pairing_cache_tolerance": 5e-3,
            "pairing_cache_max_steps": 5,
        }
        defaults.update(overrides)
        config = cls(**defaults)
        config.validate()
        return config

    @classmethod
    def robust(cls, **overrides: Any) -> "OptimizationConfig":
        """Return a unit-invariant robust configuration with exact evaluations.

        Parameters
        ----------
        **overrides
            Field overrides applied on top of the robust defaults.

        Returns
        -------
        OptimizationConfig
            Validated robust configuration.
        """
        defaults: dict[str, Any] = {
            "keep_best": True,
            "weight_scale": "data",
            "lr_schedule": "plateau",
            "lr_decay_factor": 0.3,
            "lr_patience": 50,
            "min_learning_rate": 5e-5,
            "revive_dead_components": True,
            "pairing_cache_tolerance": 0.0,
            "pairing_cache_max_steps": 1,
        }
        defaults.update(overrides)
        config = cls(**defaults)
        config.validate()
        return config

    def validate(self) -> None:
        """Validate the configuration.

        Returns
        -------
        None
            The method returns normally when all fields are valid.
        """
        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, Integral) or self.max_iter <= 0:
            raise ValueError("max_iter must be a positive integer")
        if self.solver not in {"joint", "variable_projection", "scaled_gradient"}:
            raise ValueError(f"unknown solver: {self.solver!r}")
        if self.solver == "scaled_gradient" and (
            self.optimizer_cls is not torch.optim.Adam
            or self.optimizer_options
            or self.gradient_clip is not None
        ):
            raise ValueError(
                "scaled_gradient defines its own update. optimizer_cls, "
                "optimizer_options and gradient_clip must have their default values"
            )
        if self.joint_warmup == "auto":
            if self.solver != "variable_projection":
                raise ValueError("joint_warmup='auto' requires solver='variable_projection'")
            if self.max_iter < 2:
                raise ValueError("joint_warmup='auto' requires max_iter >= 2")
        else:
            if isinstance(self.joint_warmup, bool) or not isinstance(self.joint_warmup, Integral):
                raise ValueError("joint_warmup must be an integer or 'auto'")
            if not 0 <= self.joint_warmup < self.max_iter:
                raise ValueError("joint_warmup must be non-negative and smaller than max_iter")
            if self.joint_warmup and self.solver != "variable_projection":
                raise ValueError("joint_warmup requires solver='variable_projection'")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be finite and non-negative")
        if self.patience < 0 or self.min_iter < 0:
            raise ValueError("patience and min_iter must be non-negative")
        if self.reconstruction not in {"mean_squared", "squared_frobenius"}:
            raise ValueError(f"unknown reconstruction loss: {self.reconstruction!r}")
        if self.basis_constraint not in {
            "unit_max",
            "scale",
            "scale_compensated",
            "clip",
            "nonnegative",
        }:
            raise ValueError(f"unknown basis constraint: {self.basis_constraint!r}")
        if self.init not in {"random", "nndsvd", "nndsvda", "nndsvdar"}:
            raise ValueError(f"unknown initialisation: {self.init!r}")
        if self.gradient_clip is not None and (
            not isfinite(self.gradient_clip) or self.gradient_clip <= 0
        ):
            raise ValueError("gradient_clip must be finite and positive when provided")
        if self.weight_scale not in {"absolute", "data"}:
            raise ValueError(f"unknown weight_scale: {self.weight_scale!r}")
        if self.lr_schedule not in {"constant", "plateau", "cosine"}:
            raise ValueError(f"unknown lr_schedule: {self.lr_schedule!r}")
        if not isfinite(self.lr_decay_factor) or not (0.0 < self.lr_decay_factor < 1.0):
            raise ValueError("lr_decay_factor must be finite and lie strictly in (0, 1)")
        if (
            isinstance(self.lr_patience, bool)
            or not isinstance(self.lr_patience, Integral)
            or self.lr_patience <= 0
        ):
            raise ValueError("lr_patience must be a positive integer")
        if not isfinite(self.min_learning_rate) or self.min_learning_rate <= 0:
            raise ValueError("min_learning_rate must be finite and positive")
        if (
            isinstance(self.max_revivals, bool)
            or not isinstance(self.max_revivals, Integral)
            or self.max_revivals < 0
        ):
            raise ValueError("max_revivals must be a non-negative integer")
        if not isinstance(self.backtracking, bool):
            raise ValueError("backtracking must be a bool")
        if self.backtracking and self.solver != "scaled_gradient":
            raise ValueError("backtracking requires solver='scaled_gradient'")
        if not isfinite(self.pairing_cache_tolerance) or self.pairing_cache_tolerance < 0.0:
            raise ValueError("pairing_cache_tolerance must be finite and non-negative")
        if (
            isinstance(self.pairing_cache_max_steps, bool)
            or not isinstance(self.pairing_cache_max_steps, Integral)
            or self.pairing_cache_max_steps <= 0
        ):
            raise ValueError("pairing_cache_max_steps must be a positive integer")
