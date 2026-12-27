"""Tests for the cubical complex persistence module."""

from __future__ import annotations

import pytest
import torch

from TopNMF.losses import total_squared_persistence
from TopNMF.persistence import CubicalComplex


def _load_module():
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    pytest.importorskip("cripser")
    from TopNMF.persistence import cubical as mod
    from TopNMF.persistence import PersistenceInfo
    return mod, PersistenceInfo


def test_cubical_complex_vertices_mode_shapes():
    mod, PersistenceInfo = _load_module()
    torch = pytest.importorskip("torch")

    x = torch.tensor(
        [
            [0.2, 0.8, 0.1],
            [0.9, 0.0, 0.6],
            [0.3, 0.7, 0.4],
        ],
        dtype=torch.float64,
    )

    cc = mod.CubicalComplex(mode="V")
    persistence = cc(x)

    assert isinstance(persistence, list)
    assert len(persistence) == 2

    for expected_dim, info in enumerate(persistence):
        assert isinstance(info, PersistenceInfo)
        assert info.dimension == expected_dim
        assert info.diagram.ndim == 2
        assert info.diagram.shape[1] == 2
        assert info.pairing.ndim == 2
        assert info.pairing.shape[1] == 4
        assert torch.isfinite(info.diagram).all()


def test_cubical_complex_t_mode_shapes():
    mod, _ = _load_module()
    torch = pytest.importorskip("torch")

    x = torch.tensor(
        [
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    )

    cc = mod.CubicalComplex(mode="T")
    persistence = cc(x)

    assert isinstance(persistence, list)
    assert len(persistence) == 2
    for info in persistence:
        assert info.diagram.ndim == 2
        assert info.diagram.shape[1] == 2
        assert info.pairing.ndim == 2
        assert info.pairing.shape[1] == 4


def test_cubical_complex_batched_forward_structure():
    mod, _ = _load_module()
    torch = pytest.importorskip("torch")

    x = torch.rand(2, 5, 5, dtype=torch.float64)
    cc = mod.CubicalComplex(mode="V")
    persistence = cc.batch(x)

    assert len(persistence) == 2
    assert len(persistence[0]) == 2
    assert all(info.dimension == index for index, info in enumerate(persistence[0]))


def test_cubical_complex_superlevel_diagram_values_use_original_tensor():
    mod, _ = _load_module()
    torch = pytest.importorskip("torch")

    x = torch.tensor(
        [
            [0.1, 0.4, 0.9],
            [0.2, 0.3, 0.8],
            [0.5, 0.6, 0.7],
        ],
        dtype=torch.float64,
    )

    cc = mod.CubicalComplex(mode="V", superlevel=True)
    persistence = cc(x)
    x_min = float(x.min())
    x_max = float(x.max())

    for info in persistence:
        if info.diagram.numel() == 0:
            continue
        assert float(info.diagram.min()) >= x_min - 1e-12
        assert float(info.diagram.max()) <= x_max + 1e-12


@pytest.mark.parametrize("mode", ["T", "V"])
@pytest.mark.parametrize("superlevel", [False, True])
def test_essential_bar_reaches_filtration_endpoint(mode: str, superlevel: bool) -> None:
    values = torch.tensor([0.25, 1.0, 0.5], dtype=torch.float64, requires_grad=True)
    h0, = CubicalComplex(mode=mode, superlevel=superlevel)(values)
    expected = [1.0, 0.25] if superlevel else [0.25, 1.0]
    torch.testing.assert_close(h0.diagram[h0.essential], values.new_tensor([expected]))
    full = total_squared_persistence([h0], include_essential=True)
    finite = total_squared_persistence([h0])
    (full - finite).backward()
    torch.testing.assert_close(values.grad, values.new_tensor([-1.5, 1.5, 0.0]))
