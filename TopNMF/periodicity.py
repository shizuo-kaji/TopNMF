"""Temporal repetition and sliding-window persistence for sampled signals."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from numbers import Integral
from typing import Any, Literal

import numpy as np
import torch

from .persistence import GudhiVietorisRipsComplex, PersistenceInfo, TimeDelayEmbeddingTorch


PeriodicityMethod = Literal["hybrid", "persistence", "repetition"]
SQRT3 = math.sqrt(3.0)


def _amplitude_units(signal: torch.Tensor) -> torch.Tensor:
    """Center each row at its midrange and rescale its maximum deviation.

    Parameters
    ----------
    signal : torch.Tensor
        Floating samples on the last axis.

    Returns
    -------
    torch.Tensor
        Bounded samples with chronological differences preserved up to scale.
    """
    low, high = torch.aminmax(signal.detach(), dim=-1, keepdim=True)
    shifted = signal - (low * 0.5 + high * 0.5)
    amplitude = shifted.detach().abs().amax(dim=-1, keepdim=True)
    return shifted / torch.where(amplitude > 0, amplitude, 1.0)


def center_point_cloud_torch(X: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Centre coordinate rows and L2-normalize them differentiably.

    Parameters
    ----------
    X : torch.Tensor
        Point-by-coordinate matrix.
    eps : float, default=1e-12
        Zero-norm threshold.

    Returns
    -------
    torch.Tensor
        Centered and normalized point cloud.
    """
    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError("X must be a point-by-coordinate matrix with at least one coordinate")
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and non-negative")
    if not X.is_floating_point() and not X.is_complex():
        X = X.to(torch.get_default_dtype())
    shifted = X - X[:, :1]
    centered = shifted - shifted.mean(dim=1, keepdim=True)
    norms = torch.linalg.vector_norm(centered, dim=1, keepdim=True)
    active = norms > eps
    denominator = torch.where(active, norms, 1.0)
    return torch.where(active, centered / denominator, 0.0)


def periodicity_from_diagram(diagram: torch.Tensor | PersistenceInfo) -> torch.Tensor:
    """Return the longest finite lifetime divided by ``sqrt(3)``.

    Parameters
    ----------
    diagram : torch.Tensor or PersistenceInfo
        Birth-death pairs of shape (n, 2), or an object exposing a ``diagram``
        attribute (e.g. :class:`~TopNMF.persistence.PersistenceInfo`).

    Returns
    -------
    torch.Tensor
        Scalar periodicity score (0 if the diagram is empty).
    """
    pd = diagram if isinstance(diagram, torch.Tensor) else diagram.diagram
    essential = getattr(diagram, "essential", None)
    if essential is not None:
        pd = pd[~essential]
    if pd.shape[0] > 0:
        pd = pd[torch.isfinite(pd).all(dim=1)]
    if pd.shape[0] == 0:
        return pd.sum()
    persistence = (pd[:, 1] - pd[:, 0]).abs()
    return persistence.max() / SQRT3


class SlidingWindowFiltration:
    """Vietoris--Rips filtration of a centered, normalized delay embedding.

    Parameters
    ----------
    embedding_dimension, delay : int
        Number of coordinates in each window and their spacing in samples.
    backend : callable, optional
        Persistence backend. The default computes Rips persistence through H1.
    normalization_floor : float, default=1e-12
        Windows with centered norm at or below this threshold in units of
        the signal's amplitude map to the origin.
    """

    def __init__(
        self,
        embedding_dimension: int,
        delay: int,
        *,
        backend: Callable[[torch.Tensor], Sequence[PersistenceInfo]] | None = None,
        normalization_floor: float = 1e-12,
    ) -> None:
        if any(
            isinstance(v, bool) or not isinstance(v, Integral)
            for v in (embedding_dimension, delay)
        ):
            raise ValueError("embedding_dimension and delay must be integers")
        if embedding_dimension <= 1 or delay <= 0:
            raise ValueError("embedding_dimension must exceed one and delay must be positive")
        if not math.isfinite(normalization_floor) or normalization_floor < 0:
            raise ValueError("normalization_floor must be finite and non-negative")
        self.embedding_dimension = int(embedding_dimension)
        self.delay = int(delay)
        self.backend = backend if backend is not None else GudhiVietorisRipsComplex(dim=1)
        self.normalization_floor = normalization_floor
        self.embedder = TimeDelayEmbeddingTorch(dim=self.embedding_dimension, delay=self.delay)

    def point_cloud(self, component: torch.Tensor) -> torch.Tensor:
        """Construct the point cloud used by the persistence backend.

        Parameters
        ----------
        component : torch.Tensor
            One finite, real-valued time series.

        Returns
        -------
        torch.Tensor
            Normalized windows in chronological order.
        """
        if component.ndim != 1 or component.numel() == 0 or not component.is_floating_point():
            raise ValueError("component must be a nonempty, one-dimensional floating tensor")
        # Subtract a midrange offset first to retain small variations on a
        # large baseline and keep the centered signal within the dtype range.
        scaled = _amplitude_units(component)
        return center_point_cloud_torch(self.embedder(scaled), eps=self.normalization_floor)

    @classmethod
    def from_data(
        cls,
        X: np.ndarray,
        *,
        embedding_dimension: int | None = None,
        period_range: tuple[int, int] | None = None,
    ) -> "SlidingWindowFiltration":
        """Construct a sliding-window filtration inferred from ``X``.

        Parameters
        ----------
        X : np.ndarray
            One- or two-dimensional real sampled signal data.
        embedding_dimension : int, optional
            Explicit embedding dimension. Automatically chosen when omitted.
        period_range : tuple of int, optional
            Optional inclusive candidate lag bounds in samples.

        Returns
        -------
        SlidingWindowFiltration
            Configured sliding-window filtration.
        """
        from .selection import suggest_sliding_window

        suggestion = suggest_sliding_window(
            X,
            embedding_dimension=embedding_dimension,
            period_range=period_range,
        )
        return suggestion.filtration

    def can_reuse_cache(
        self,
        component: torch.Tensor,
        slot_cache: dict[str, Any] | None,
        *,
        tolerance: float,
        max_steps: int,
    ) -> bool:
        """Check whether a cached Rips plan remains valid within tolerance.

        Parameters
        ----------
        component : torch.Tensor
            Current one-dimensional time series.
        slot_cache : dict or None
            Per-component cache dictionary.
        tolerance : float
            Infinity-norm displacement tolerance on the normalized point cloud.
        max_steps : int
            Maximum consecutive evaluations before forcing an exact refresh.

        Returns
        -------
        bool
            ``True`` when the cached plan may be reused.
        """
        if (
            not slot_cache
            or tolerance <= 0.0
            or max_steps <= 1
            or "plan" not in slot_cache
            or slot_cache.get("steps", max_steps) >= max_steps
        ):
            return False
        if (
            getattr(self.backend, "compute_plan", None) is None
            or getattr(self.backend, "evaluate_plan", None) is None
        ):
            return False
        pc = self.point_cloud(component.detach())
        return float((pc - slot_cache["plan"].reference).abs().max().item()) <= tolerance

    def compute_with_cache(
        self,
        component: torch.Tensor,
        slot_cache: dict[str, Any],
        *,
        tolerance: float = 0.0,
        max_steps: int = 1,
        force_exact: bool = False,
        min_dim: int | None = None,
    ) -> tuple[Sequence[PersistenceInfo], bool]:
        """Compute persistence while optionally reusing a cached Rips plan.

        Displacement is measured on the centered, L2-normalized point cloud
        so low-variance windows do not reuse stale pairings.

        Parameters
        ----------
        component : torch.Tensor
            One time series.
        slot_cache : dict
            Mutable per-component cache dictionary.
        tolerance : float, default=0.0
            Infinity-norm displacement tolerance on the normalized point cloud.
        max_steps : int, default=1
            Maximum consecutive evaluations before forcing an exact refresh.
        force_exact : bool, default=False
            Ignore any cached plan and recompute exactly.
        min_dim : int, optional
            Lowest homology dimension requested from the backend.

        Returns
        -------
        diagrams, is_exact : tuple
            Persistence diagrams and whether they were computed exactly.
        """
        pc = self.point_cloud(component)
        compute_plan = getattr(self.backend, "compute_plan", None)
        evaluate_plan = getattr(self.backend, "evaluate_plan", None)
        if compute_plan is None or evaluate_plan is None:
            return self.backend(pc), True
        can_reuse = (
            not force_exact
            and tolerance > 0.0
            and max_steps > 1
            and "plan" in slot_cache
            and slot_cache.get("steps", max_steps) < max_steps
        )
        if can_reuse:
            plan = slot_cache["plan"]
            disp = float((pc.detach() - plan.reference).abs().max().item())
            if disp <= tolerance:
                slot_cache["steps"] = int(slot_cache["steps"]) + 1
                return evaluate_plan(pc, plan), False
        try:
            diagrams, plan = compute_plan(pc, min_dim=min_dim)
        except TypeError:
            diagrams, plan = compute_plan(pc)
        slot_cache["plan"] = plan
        slot_cache["steps"] = 1
        return diagrams, True

    def __call__(self, component: torch.Tensor) -> Sequence[PersistenceInfo]:
        """Compute persistence for one component.

        Parameters
        ----------
        component : torch.Tensor
            One time series.

        Returns
        -------
        sequence of PersistenceInfo
            Sliding-window persistence diagrams by homology dimension.
        """
        return self.backend(self.point_cloud(component))


def _period_bounds(length: int, period_range: tuple[int, int] | None) -> tuple[int, int]:
    """Determine the observable lags for temporal repetition.

    Parameters
    ----------
    length : int
        Number of samples.
    period_range : tuple of int, optional
        Inclusive candidate lags.

    Returns
    -------
    tuple of int
        First and last lag. The default interval is empty for short signals.
    """
    first, last = 2, length // 2
    if period_range is not None:
        if (
            not isinstance(period_range, (list, tuple))
            or len(period_range) != 2
            or any(isinstance(p, bool) or not isinstance(p, Integral) for p in period_range)
        ):
            raise ValueError("period_range must contain two integer lags")
        first, last = int(period_range[0]), int(period_range[1])
        if not 2 <= first <= last <= length // 2:
            raise ValueError("period_range must satisfy 2 <= min <= max <= signal length // 2")
    return first, last


def _lag_agreement_profile(
    signal: torch.Tensor,
    period_range: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, int, int]:
    """Compute the YIN-normalized lag agreement profile over candidate lags.

    Parameters
    ----------
    signal : torch.Tensor
        Real floating-point samples in chronological order on the last axis.
    period_range : tuple of int, optional
        Inclusive minimum and maximum candidate lag in samples.

    Returns
    -------
    profile, first, last : tuple
        Scores in ``[0, 1]`` for lags ``first..last`` (empty last axis when
        ``first > last`` or ``signal`` is empty), together with the lag bounds.
    """
    if signal.ndim == 0 or signal.shape[-1] == 0:
        raise ValueError("signal must have a nonempty time axis")
    if not signal.is_floating_point():
        raise TypeError("signal must be real and floating point")
    if not torch.isfinite(signal).all():
        raise ValueError("signal must contain only finite samples")
    length = signal.shape[-1]
    first, last = _period_bounds(length, period_range)
    if first > last or signal.numel() == 0:
        return signal[..., :0], first, last

    # FFTs need at least float32. Choose bounded signal units before taking
    # differences, so both extremes of the input dtype can be handled.
    samples = signal if signal.dtype == torch.float64 else signal.float()
    samples = _amplitude_units(samples)
    centered = samples - samples.mean(dim=-1, keepdim=True)

    # Padding by at least 'last' prevents periodic wrap-around for all the
    # lags that we read. The cumulative energies refer to these same pairs.
    fft_size = 1 << (length + last - 1).bit_length()
    spectrum = torch.fft.rfft(centered, n=fft_size)
    correlations = torch.fft.irfft(spectrum.real.square() + spectrum.imag.square(), n=fft_size)
    lags = torch.arange(1, last + 1, device=signal.device)
    energy = centered.square().cumsum(dim=-1)
    left = energy[..., length - lags - 1]
    right = energy[..., -1:] - energy[..., :last]
    paired_energy = left + right
    denominator = torch.where(paired_energy > 0, paired_energy, 1.0)
    agreement = 2 * correlations[..., 1:last + 1] / denominator
    difference = 1.0 - agreement.clamp(-1.0, 1.0)
    baseline = (difference.cumsum(dim=-1) / lags).clamp_max(1.0)
    relative = difference / torch.where(baseline > 0, baseline, 1.0)
    scores = torch.where(baseline > 0, (1.0 - relative).clamp_min(0.0), 0.0)
    return scores[..., first - 1:].to(signal.dtype), first, last


def temporal_repetition_score(
    signal: torch.Tensor,
    period_range: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Measure agreement when a signal repeats after an integer lag.

    Parameters
    ----------
    signal : torch.Tensor
        Real floating-point samples in chronological order on the last axis.
        Leading axes represent independent signals.
    period_range : tuple of int, optional
        Inclusive minimum and maximum candidate lag in samples. Both must
        lie between two and half the signal length, rounded down. The
        default searches this whole interval. A multiple of the fundamental
        period also qualifies when it falls inside the interval.

    Returns
    -------
    torch.Tensor
        Scores in [0, 1], one per input signal. A constant signal or one too
        short to contain two cycles scores zero. Exact repetitions of a
        nonconstant waveform score one when their lag is in range.

    Notes
    -----
    For globally centered samples, let D(k) be the sum of squared differences
    between the two overlapping segments at lag k divided by their combined
    energy. The score is the maximum of
    ``max(0, 1 - D(k) / min(1, mean(D(1), ..., D(k))))`` over candidate lags.
    The cumulative mean follows the normalization used in YIN (de Cheveigné
    and Kawahara, 2002, doi:10.1121/1.1458024). It suppresses short lags at
    which a smooth signal still resembles its immediate neighbors. Capping
    the denominator at one requires positive agreement over the overlap.
    All lags use linear autocorrelation with no wrap-around.
    """
    profile, first, last = _lag_agreement_profile(signal, period_range)
    if first > last or signal.numel() == 0:
        return signal[..., 0] * 0
    return profile.amax(dim=-1)


def _component_periodicity_scores_impl(
    components: torch.Tensor,
    filtration: Callable[[torch.Tensor], Sequence[PersistenceInfo]] | None = None,
    *,
    method: PeriodicityMethod = "persistence",
    period_range: tuple[int, int] | None = None,
    cache: dict[Any, Any] | None = None,
    tolerance: float = 0.0,
    max_steps: int = 1,
    force_exact: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    """Evaluate persistence and optional repetition scores with caching."""
    if components.ndim != 2 or components.shape[1] == 0 or not components.is_floating_point():
        raise ValueError("components must be a floating component-by-time matrix")
    if method not in {"hybrid", "persistence", "repetition"}:
        raise ValueError(f"unknown periodicity method: {method!r}")
    if method == "persistence" and period_range is not None:
        raise ValueError("period_range applies to the hybrid and repetition methods")
    repetition = None
    if method != "persistence":
        repetition = temporal_repetition_score(components, period_range)
        if method == "repetition":
            return repetition, repetition, True
    if filtration is None:
        raise ValueError("a sliding-window filtration is required for persistence")
    compute_with_cache = getattr(filtration, "compute_with_cache", None)
    use_min_dim1 = (
        isinstance(filtration, SlidingWindowFiltration)
        and isinstance(filtration.backend, GudhiVietorisRipsComplex)
        and filtration.backend.dim >= 1
    )
    use_cache = compute_with_cache is not None and cache is not None and tolerance > 0.0 and max_steps > 1
    refresh_all = force_exact or not use_cache
    can_reuse = getattr(filtration, "can_reuse_cache", None)
    if not refresh_all:
        if can_reuse is None:
            refresh_all = True
        else:
            for idx, row in enumerate(components):
                slot = cache.get(idx) if cache is not None else None
                if not can_reuse(row, slot, tolerance=tolerance, max_steps=max_steps):
                    refresh_all = True
                    break
    persistence = []
    all_exact = True
    for idx, row in enumerate(components):
        if compute_with_cache is not None and cache is not None:
            slot = cache.setdefault(idx, {})
            diagrams, is_exact = compute_with_cache(
                row,
                slot,
                tolerance=tolerance,
                max_steps=max_steps,
                force_exact=refresh_all,
                min_dim=1 if use_min_dim1 else None,
            )
            all_exact = all_exact and is_exact
        elif use_min_dim1:
            assert isinstance(filtration, SlidingWindowFiltration)
            assert isinstance(filtration.backend, GudhiVietorisRipsComplex)
            diagrams = filtration.backend(filtration.point_cloud(row), min_dim=1)
        else:
            diagrams = filtration(row)
        h1 = next((info for info in diagrams if info.dimension == 1), None)
        value = row.new_zeros(()) if h1 is None else periodicity_from_diagram(h1)
        persistence.append(value)
    # The empty sum also gives a zero derivative when a backend returns
    # a detached empty diagram for every row.
    scores = components[:, :0].sum(dim=1)
    if persistence:
        scores = scores + torch.stack(persistence)
    if method == "persistence":
        return scores, None, all_exact
    assert repetition is not None
    return repetition * (1.0 + scores.clamp(0.0, 1.0)) / 2.0, repetition, all_exact


def component_periodicity_scores(
    components: torch.Tensor,
    filtration: Callable[[torch.Tensor], Sequence[PersistenceInfo]] | None = None,
    *,
    method: PeriodicityMethod = "persistence",
    period_range: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Score each basis row using the same evidence as the training objective.

    Parameters
    ----------
    components : torch.Tensor
        Component-by-time matrix.
    filtration : callable, optional
        Map one component to persistence diagrams. Required for the hybrid
        and persistence methods.
    method : {"hybrid", "persistence", "repetition"}
        The hybrid score is R * (1 + P) / 2, where R is temporal repetition
        and P is finite H1 PerS clipped to [0, 1]. The individual methods
        return raw PerS or temporal repetition.
    period_range : tuple of int, optional
        Inclusive candidate lags in samples for temporal repetition.

    Returns
    -------
    torch.Tensor
        One differentiable score per component.
    """
    scores, _, _ = _component_periodicity_scores_impl(
        components,
        filtration,
        method=method,
        period_range=period_range,
        cache=None,
        force_exact=True,
    )
    return scores


def periodicity_scores(
    components: np.ndarray,
    *,
    embedding_dimension: int = 30,
    delay: int = 1,
    method: PeriodicityMethod = "persistence",
    period_range: tuple[int, int] | None = None,
) -> np.ndarray:
    """Evaluate component periodicities with the training score.

    Parameters
    ----------
    components : np.ndarray
        Real component-by-time matrix in chronological order.
    embedding_dimension, delay : int
        Delay embedding dimension and spacing in samples.
    method : {"hybrid", "persistence", "repetition"}
        Evidence used to compute the score.
    period_range : tuple of int, optional
        Inclusive candidate lags in samples for temporal repetition.

    Returns
    -------
    np.ndarray
        One score per input row.
    """
    values = np.ascontiguousarray(components)
    if values.ndim != 2 or np.iscomplexobj(values):
        raise ValueError("components must be a real component-by-time matrix")
    dtype = torch.float32 if values.dtype == np.float32 else torch.float64
    rows = torch.as_tensor(values, dtype=dtype)
    filtration = None
    if method != "repetition":
        filtration = SlidingWindowFiltration(embedding_dimension, delay)
    with torch.no_grad():
        return component_periodicity_scores(
            rows, filtration, method=method, period_range=period_range
        ).numpy()


def compute_persistence_diagram(
    signal: np.ndarray, embedding_dim: int = 30, tau: int = 1, max_dim: int = 1
) -> dict:
    """Compute persistence diagrams for a 1-D signal via time-delay embedding.

    Uses :class:`~TopNMF.persistence.GudhiVietorisRipsComplex` as the single
    persistence backend (shared with training and visualisation).

    Parameters
    ----------
    signal : np.ndarray
        1-D time-series signal.
    embedding_dim : int
        Number of delayed copies in the time-delay embedding.
    tau : int
        Time delay.
    max_dim : int
        Maximum homology dimension.

    Returns
    -------
    dict
        Keys: 'dgms' (list of (n, 2) NumPy birth-death arrays per dimension),
        'info' (the backend :class:`~TopNMF.persistence.PersistenceInfo` list,
        which also carries the essential mask), 'embedded', 'centered'.
    """
    signal = np.ascontiguousarray(signal)
    if signal.ndim != 1 or np.iscomplexobj(signal):
        raise ValueError("signal must be a real one-dimensional array")
    dtype = torch.float32 if signal.dtype == np.float32 else torch.float64
    tensor = torch.as_tensor(signal, dtype=dtype)
    filtration = SlidingWindowFiltration(
        embedding_dim, tau, backend=GudhiVietorisRipsComplex(dim=max_dim)
    )
    embedded = filtration.embedder(tensor)
    centered = filtration.point_cloud(tensor)
    pers_info = filtration.backend(centered)
    dgms = [info.diagram.detach().cpu().numpy() for info in pers_info]
    return {
        'dgms': dgms,
        'info': pers_info,
        'embedded': embedded.numpy(),
        'centered': centered.numpy(),
    }


def compute_periodicity_score(
    signal: np.ndarray,
    embedding_dim: int = 30,
    tau: int = 1,
    *,
    method: PeriodicityMethod = "persistence",
    period_range: tuple[int, int] | None = None,
) -> float:
    """Compute the periodicity of one sampled signal.

    Parameters
    ----------
    signal : np.ndarray
        One real, uniformly sampled time series.
    embedding_dim, tau : int
        Delay embedding dimension and spacing for the geometric score.
    method : {"hybrid", "persistence", "repetition"}
        Evidence to use. The persistence method returns manuscript PerS.
    period_range : tuple of int, optional
        Inclusive bounds on temporal repetition lags, in samples.

    Returns
    -------
    float
        The score used by the matching training objective.
    """
    signal = np.asarray(signal)
    if signal.ndim != 1:
        raise ValueError("signal must be one-dimensional")
    scores = periodicity_scores(
        signal[None, :], embedding_dimension=embedding_dim, delay=tau,
        method=method, period_range=period_range,
    )
    return float(scores[0])
