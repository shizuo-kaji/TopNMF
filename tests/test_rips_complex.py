"""Tests for the Vietoris-Rips persistence backend."""

from __future__ import annotations

import pytest
import torch

from TopNMF.persistence import TimeDelayEmbeddingTorch
from TopNMF.persistence import rips


def test_rips_returns_correct_dimensions_up_to_two(torch):
    from TopNMF.persistence import GudhiVietorisRipsComplex

    torch.manual_seed(0)
    point_cloud = torch.rand(20, 3, dtype=torch.float)

    complex_fn = GudhiVietorisRipsComplex(dim=2, p=2)
    pers_info = complex_fn(point_cloud)

    assert [info.dimension for info in pers_info] == [0, 1, 2]
    for info in pers_info:
        assert info.diagram.ndim == 2
        assert info.diagram.shape[1] == 2
        assert torch.isfinite(info.diagram).all()


def test_rips_h0_births_are_zero(torch):
    from TopNMF.persistence import GudhiVietorisRipsComplex

    torch.manual_seed(1)
    point_cloud = torch.rand(12, 2, dtype=torch.float)
    pers_info = GudhiVietorisRipsComplex(dim=1, p=2)(point_cloud)

    h0 = pers_info[0].diagram
    assert h0.shape[0] == point_cloud.shape[0] - 1  # finite H0 bars
    torch.testing.assert_close(h0[:, 0], torch.zeros(h0.shape[0]))


def test_rips_rejects_non_euclidean_p(torch):
    from TopNMF.persistence import GudhiVietorisRipsComplex

    with pytest.raises(ValueError, match="p=2"):
        GudhiVietorisRipsComplex(dim=1, p=1)


def test_rips_critical_edges_match_explicit_values_and_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare every endpoint and its gradient on a perturbed octahedron."""
    generator = torch.Generator().manual_seed(37)
    vertices = torch.cat((torch.eye(3), -torch.eye(3))).double()
    # Several critical lengths differ by less than float32 precision.
    vertices += 1e-9 * torch.randn(vertices.shape, generator=generator, dtype=torch.double)
    vertices.requires_grad_()
    backend = rips.GudhiVietorisRipsComplex(dim=2)
    actual = backend(vertices)
    monkeypatch.setattr(rips, "RipsPersistence", None)
    reference = backend(vertices)
    assert len(actual[2].diagram) == 1
    for fast, explicit in zip(actual, reference):
        # H0 births all coincide; the death edge identifies the bar.
        left = fast.diagram[fast.diagram[:, 1].argsort(stable=True)]
        right = explicit.diagram[explicit.diagram[:, 1].argsort(stable=True)]
        torch.testing.assert_close(left, right, atol=1e-14, rtol=0)
        for endpoint, expected in zip(left.flatten(), right.flatten()):
            gradient, = torch.autograd.grad(endpoint, vertices, retain_graph=True)
            expected_gradient, = torch.autograd.grad(expected, vertices, retain_graph=True)
            torch.testing.assert_close(gradient, expected_gradient, atol=1e-14, rtol=0)
    h0, ref_h0 = actual[0], reference[0]
    torch.testing.assert_close(
        h0.pairing[h0.diagram[:, 1].argsort(), 0],
        ref_h0.pairing[ref_h0.diagram[:, 1].argsort(), 0],
    )


@pytest.mark.parametrize("cutoff, expected_loops", [(None, 1), (1.0, 0), (1.5, 1)])
def test_square_with_duplicates_returns_only_true_finite_bars(
    cutoff: float | None, expected_loops: int,
) -> None:
    vertices = torch.tensor(
        [[0, 0], [0, 0], [1, 0], [1, 1], [0, 1], [0, 1]],
        dtype=torch.double, requires_grad=True,
    )
    h0, h1 = rips.GudhiVietorisRipsComplex(max_edge_length=cutoff)(vertices)
    torch.testing.assert_close(h0.diagram, vertices.new_tensor([[0, 1]] * 3))
    assert h1.diagram.shape == (expected_loops, 2)
    if expected_loops:
        torch.testing.assert_close(h1.diagram, vertices.new_tensor([[1.0, 2.0**0.5]]))
        edges = vertices[h1.pairing.reshape(2, 2)]
        torch.testing.assert_close((edges[:, 0] - edges[:, 1]).norm(dim=1), h1.diagram[0])
    gradient, = torch.autograd.grad(h1.diagram.sum(), vertices)
    assert torch.isfinite(gradient).all()


def test_delay_embedding_preserves_strides_and_gradient_accumulation() -> None:
    data = torch.arange(26, dtype=torch.double, requires_grad=True)
    signal = data[::2]
    embedded = TimeDelayEmbeddingTorch(dim=4, delay=2)(signal)
    expected = torch.stack([signal[offset:offset + 7] for offset in (0, 2, 4, 6)], dim=1)
    torch.testing.assert_close(embedded, expected)
    weights = torch.arange(expected.numel(), dtype=data.dtype).reshape_as(expected)
    actual_grad, = torch.autograd.grad((embedded * weights).sum(), data)
    expected_grad, = torch.autograd.grad((expected * weights).sum(), data)
    torch.testing.assert_close(actual_grad, expected_grad)
