"""Sliding-lag repetition scores on known signals and generic inputs."""

import math

import numpy as np
import pytest
import torch

from TopNMF import (
    OptimizationConfig, PeriodicityRegularizer, SlidingWindowFiltration, TopologicalNMF,
    component_periodicity_scores, compute_periodicity_score, compute_persistence_diagram,
    periodicity_from_diagram, periodicity_scores,
)
from TopNMF.periodicity import temporal_repetition_score


def test_repeating_waveforms_and_isolated_events() -> None:
    t = torch.arange(100, dtype=torch.float64)
    cosine = (4 * math.pi * t / 99).cos()
    triangle = (t.remainder(20) - 10).abs()
    pulses = (t.remainder(20) == 2).to(t.dtype)
    isolated = torch.exp(-((t - 49) / 5).square())
    one_cycle = (2 * math.pi * t / 100).sin()
    rows = torch.stack((cosine, triangle, pulses, isolated, one_cycle, t, t * 0 + 0.1))
    scores = temporal_repetition_score(rows)
    assert scores[0] > 0.99
    torch.testing.assert_close(scores[1:3], torch.ones_like(scores[1:3]))
    torch.testing.assert_close(scores[3:], torch.zeros_like(scores[3:]), atol=1e-12, rtol=0)


def test_period_range_and_noise_agreement() -> None:
    t = torch.arange(144, dtype=torch.float64)
    wave = (2 * math.pi * t / 12).cos()
    noise = torch.randn((20, len(t)), generator=torch.Generator().manual_seed(7), dtype=t.dtype)
    assert temporal_repetition_score(wave, (12, 12)).item() == pytest.approx(1)
    assert temporal_repetition_score(wave, (5, 7)).item() == 0
    assert torch.all(temporal_repetition_score(noise) < 0.5)


def test_lag_score_and_gradient_match_direct_differences() -> None:
    # The reference sums the differences on each overlapping pair explicitly.
    x = torch.randn((2, 3, 33), generator=torch.Generator().manual_seed(19), dtype=torch.float64)
    x.requires_grad_()
    centered = x - x.mean(-1, keepdim=True)
    differences = []
    for lag in range(1, 13):
        a, b = centered[..., :-lag], centered[..., lag:]
        differences.append((a - b).square().sum(-1) / (a.square() + b.square()).sum(-1))
    difference = torch.stack(differences, dim=-1)
    mean_difference = difference.cumsum(-1) / torch.arange(1, 13)
    expected = (1 - difference / mean_difference.clamp_max(1)).clamp_min(0)[..., 3:].amax(-1)
    result = temporal_repetition_score(x, (4, 12))
    torch.testing.assert_close(result, expected)
    actual_grad, = torch.autograd.grad(result.sum(), x)
    expected_grad, = torch.autograd.grad(expected.sum(), x)
    torch.testing.assert_close(actual_grad, expected_grad)
    assert torch.count_nonzero(actual_grad) > 0.9 * x.numel()


def test_affine_invariance_and_finite_gradients() -> None:
    rng = torch.Generator().manual_seed(72)
    x = torch.randn(42, generator=rng, dtype=torch.float64, requires_grad=True)
    score = temporal_repetition_score(x)
    for scale, offset in ((1e-180, 0.0), (-1e180, 0.0), (2.5, 2e4)):
        torch.testing.assert_close(temporal_repetition_score(x * scale + offset), score)
    assert torch.autograd.gradcheck(temporal_repetition_score, (x,))
    constant = torch.full((33,), 0.1, requires_grad=True)
    temporal_repetition_score(constant).backward()
    torch.testing.assert_close(constant.grad, torch.zeros_like(constant))


@pytest.mark.parametrize("bounds", [(1, 3), (4, 3), (3, 6), (2.5, 4), (True, 4)])
def test_unobservable_or_invalid_lags_are_rejected(bounds: tuple[float, int]) -> None:
    with pytest.raises(ValueError, match="period_range"):
        temporal_repetition_score(torch.arange(10).float(), bounds)


def test_short_signal_and_empty_batch() -> None:
    short = torch.arange(3.0, requires_grad=True)
    score = temporal_repetition_score(short)
    assert score.item() == 0
    score.backward()
    torch.testing.assert_close(short.grad, torch.zeros_like(short))
    assert temporal_repetition_score(torch.empty(0, 20)).shape == (0,)


def test_combined_score_distinguishes_one_cycle_from_repetition() -> None:
    t = np.arange(96) * (2 * np.pi / 96)
    signals = np.array([np.sin(t), np.sin(2 * t)])
    geometric = periodicity_scores(signals, embedding_dimension=4, delay=4)
    repetition = periodicity_scores(signals, method="repetition")
    hybrid = periodicity_scores(signals, embedding_dimension=4, delay=4, method="hybrid")
    assert np.all(geometric > 0.65)
    np.testing.assert_allclose(hybrid, repetition * (1 + geometric) / 2, atol=1e-12)
    assert hybrid[0] < 1e-12 and hybrid[1] > 0.8
    diagram = compute_persistence_diagram(signals[1], embedding_dim=4, tau=4)
    assert periodicity_from_diagram(diagram["info"][1]).item() == pytest.approx(geometric[1])


@pytest.mark.parametrize("method", ["persistence", "hybrid", "repetition"])
def test_scalar_batch_and_training_objectives_agree(method: str) -> None:
    rows = np.random.default_rng(28).normal(size=(3, 49)).astype(np.float32)
    period_range = None if method == "persistence" else (5, 15)
    scores = periodicity_scores(
        rows, embedding_dimension=4, delay=3, method=method, period_range=period_range
    )
    individual = [
        compute_periodicity_score(row, 4, 3, method=method, period_range=period_range)
        for row in rows
    ]
    np.testing.assert_allclose(individual, scores, rtol=2e-6, atol=1e-7)
    targets = np.array([0.8, 0.1, 0.6])
    regularizer = PeriodicityRegularizer(
        targets, SlidingWindowFiltration(4, 3), method=method, period_range=period_range,
        weight=1, reduction="mean",
    )
    tensor = torch.from_numpy(rows).requires_grad_()
    loss = regularizer.penalty(torch.empty(0), tensor.flip(0))
    assert loss.item() == pytest.approx(np.mean((np.sort(scores) - np.sort(targets)) ** 2))
    loss.backward()
    assert torch.isfinite(tensor.grad).all()


def test_repetition_survives_large_representable_dc_offset() -> None:
    generator = torch.Generator().manual_seed(9)
    levels = torch.randint(-7, 8, (6, 60), generator=generator).double()
    offset_rows = levels + 1.1 * 2.0 ** 51
    torch.testing.assert_close(
        temporal_repetition_score(offset_rows),
        temporal_repetition_score(offset_rows - offset_rows[:, :1]),
        rtol=1e-12, atol=1e-12,
    )


def test_hybrid_fit_can_recover_repetition_with_an_empty_h1_diagram() -> None:
    rng = np.random.default_rng(17)
    t = np.arange(96)
    basis = 0.5 + 0.45 * np.cos(2 * np.pi * t / 12)
    basis /= basis.max()
    noisy = np.clip(basis + 0.22 * rng.normal(size=len(t)), 0, 1)
    w = rng.uniform(0.5, 1.5, (24, 1))
    matrix = np.maximum(0, w * noisy + 0.035 * rng.normal(size=(24, len(t))))
    filtration = SlidingWindowFiltration(2, 1)
    assert not filtration(torch.from_numpy(noisy))[1].diagram.numel()
    initial_score = compute_periodicity_score(noisy, method="repetition", period_range=(10, 14))
    model = TopologicalNMF(
        1, regularizers=[PeriodicityRegularizer(
            [1], filtration, method="hybrid", period_range=(10, 14), weight=0.08
        )],
        optimization=OptimizationConfig(max_iter=160, patience=0, learning_rate=0.008),
    ).fit(matrix, initial_factors=(w, noisy[None, :]))
    fitted = model.components_[0]
    assert compute_periodicity_score(fitted, method="repetition", period_range=(10, 14)) > initial_score + 0.1
    assert basis @ fitted / np.linalg.norm(fitted) > basis @ noisy / np.linalg.norm(noisy)
    assert model.history_["periodicity"][-1] < model.history_["periodicity"][0]


def test_period_range_is_validated_before_delayed_fit() -> None:
    term = PeriodicityRegularizer([1], weight=1, method="repetition", period_range=(3, 15),
                                  start_iteration=100)
    with pytest.raises(ValueError, match="period_range"):
        TopologicalNMF(1, regularizers=[term]).fit(np.ones((3, 20)))
    with pytest.raises(ValueError, match="period_range"):
        component_periodicity_scores(torch.ones(1, 20), SlidingWindowFiltration(3, 2),
                                     method="persistence", period_range=(3, 5))
