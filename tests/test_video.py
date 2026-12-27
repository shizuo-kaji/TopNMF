"""Snapshot correctness and actual MP4 encoding for image optimization videos."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from TopNMF import OptimizationConfig, PersistenceInfo, TopologicalNMF
from TopNMF.visualization import FitVideoRecorder


def test_recorder_samples_initial_and_final_states_without_changing_fit() -> None:
    matrix = np.array([[1.0, 0.0, 0.2, 0.1], [0.0, 1.0, 0.1, 0.4], [1.0, 1.0, 0.0, 0.5]])
    settings = OptimizationConfig(max_iter=5, patience=0, keep_best=True)
    recorder = FitVideoRecorder(component_shape=(2, 2), interval=2)
    model = TopologicalNMF(2, optimization=settings, random_state=0).fit(matrix, callback=recorder)
    recorder.capture_final(model)
    reference = TopologicalNMF(2, optimization=settings, random_state=0).fit(matrix)

    assert recorder.iterations == (0, 2, 4, 5)
    np.testing.assert_array_equal(recorder.snapshots[-1], model.components_)
    np.testing.assert_array_equal(model.components_, reference.components_)
    np.testing.assert_array_equal(model.coefficients_, reference.coefficients_)
    assert model.history_ == reference.history_
    assert not np.array_equal(recorder.snapshots[0], recorder.snapshots[-1])
    recorder.capture_final(model)
    assert recorder.iterations == (0, 2, 4, 5)


def test_snapshots_are_independent_and_reusing_a_recorder_resets_it() -> None:
    values = np.zeros((1, 4), dtype=np.float32)
    model = SimpleNamespace(current_components_=values)
    recorder = FitVideoRecorder(component_shape=(2, 2), interval=2)
    recorder(0, model, {})  # type: ignore[arg-type]
    values[:] = 1
    recorder(1, model, {})  # type: ignore[arg-type]
    recorder(2, model, {})  # type: ignore[arg-type]
    snapshots = recorder.snapshots
    snapshots[0][:] = 0.5

    assert recorder.iterations == (0, 2)
    assert np.all(recorder.snapshots[0] == 0)
    assert np.all(recorder.snapshots[1] == 1)
    recorder(0, model, {})  # type: ignore[arg-type]
    assert recorder.iterations == (0,)
    assert np.all(recorder.snapshots[0] == 1)


def test_final_snapshot_accepts_absolute_iteration_for_successive_stages() -> None:
    recorder = FitVideoRecorder(component_shape=(2, 2), interval=1)
    model = SimpleNamespace(current_components_=np.zeros((1, 4)))
    recorder(0, model, {})  # type: ignore[arg-type]
    recorder(5, model, {})  # type: ignore[arg-type]
    model.n_iter_ = 3
    model.components_ = np.ones((1, 4))

    recorder.capture_final(model, iteration=8)  # type: ignore[arg-type]

    assert recorder.iterations == (0, 5, 8)
    assert model.n_iter_ == 3
    np.testing.assert_array_equal(recorder.snapshots[-1], model.components_)
    with pytest.raises(ValueError, match="nondecreasing"):
        recorder.capture_final(model, iteration=7)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        recorder.capture_final(model, iteration=-1)  # type: ignore[arg-type]


def test_frames_use_fixed_intensity_scale_and_have_no_decorations() -> None:
    recorder = FitVideoRecorder(component_shape=(2, 2), columns=1)
    recorder(0, SimpleNamespace(current_components_=np.array([[0, 0.5, 0.25, 1]])), {})  # type: ignore[arg-type]
    frame = recorder.render_frame(frame_size=(24, 24))

    assert frame.shape == (24, 24, 3)
    assert frame.dtype == np.uint8
    assert set(np.unique(frame)) == {0, 128, 191, 255}
    np.testing.assert_array_equal(frame[:, :, 0], frame[:, :, 1])
    assert frame[5, 5, 0] == 255
    assert frame[5, 17, 0] == 128
    assert frame[17, 5, 0] == 191
    assert frame[17, 17, 0] == 0
    assert np.all(frame[0] == 255)


def test_reference_images_remain_above_the_components() -> None:
    recorder = FitVideoRecorder(component_shape=(2, 2), columns=1)
    recorder(0, SimpleNamespace(current_components_=np.ones((1, 4))), {})  # type: ignore[arg-type]
    frame = recorder.render_frame(frame_size=(64, 64), reference_images=np.zeros((1, 2, 2)))

    assert np.all(frame[:32] == 255)
    assert np.all(frame[48, 32] == 0)
    assert set(np.unique(frame)) == {0, 255}


@pytest.mark.parametrize("kwargs", [{"interval": 0}, {"interval": 1.5}, {"columns": 0}, {"component_shape": (0, 2)}, {"component_shape": (2, 2, 1)}])
def test_recorder_rejects_invalid_configuration(kwargs: dict[str, object]) -> None:
    settings = {"component_shape": (2, 2), **kwargs}
    with pytest.raises(ValueError):
        FitVideoRecorder(**settings)  # type: ignore[arg-type]


def test_recorder_rejects_missing_and_invalid_snapshots(tmp_path: Path) -> None:
    recorder = FitVideoRecorder(component_shape=(2, 2))
    with pytest.raises(ValueError, match="at least one"):
        recorder.save(tmp_path / "empty.mp4")
    with pytest.raises(ValueError, match="fit the model"):
        recorder.capture_final(TopologicalNMF(1))
    with pytest.raises(ValueError, match="matching component_shape"):
        recorder(0, SimpleNamespace(current_components_=np.ones((2, 3))), {})  # type: ignore[arg-type]


@pytest.mark.parametrize("kwargs", [{"fps": 0}, {"fps": np.nan}, {"initial_hold": -1}, {"final_hold": np.inf}, {"frame_size": (101, 64)}, {"reference_images": np.empty((0, 2, 2))}])
def test_video_rejects_invalid_encoding_settings(tmp_path: Path, kwargs: dict[str, object]) -> None:
    recorder = FitVideoRecorder(component_shape=(2, 2))
    recorder(0, SimpleNamespace(current_components_=np.ones((1, 4))), {})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        recorder.save(tmp_path / "invalid.mp4", **kwargs)  # type: ignore[arg-type]
    assert not (tmp_path / "invalid.mp4").exists()


def test_encoded_video_preserves_size_timing_and_endpoints(tmp_path: Path) -> None:
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    recorder = FitVideoRecorder(component_shape=(2, 2), interval=1, columns=1)
    model = SimpleNamespace(current_components_=np.zeros((1, 4)))
    recorder(0, model, {})  # type: ignore[arg-type]
    model.components_ = np.ones((1, 4))
    model.n_iter_ = 1
    recorder.capture_final(model)  # type: ignore[arg-type]

    path = recorder.save(tmp_path / "video.mp4", fps=5, frame_size=(96, 64), initial_hold=0.2, final_hold=0.4)

    assert path.is_absolute()
    frame_count, duration = ffmpeg.count_frames_and_secs(str(path))
    assert frame_count == 5
    assert duration == pytest.approx(1.0)
    reader = ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    metadata = next(reader)
    frames = [np.frombuffer(frame, dtype=np.uint8).reshape(64, 96, 3) for frame in reader]
    assert metadata["size"] == (96, 64)
    assert metadata["fps"] == 5
    assert np.all(frames[0][32, 48] > 250)
    assert np.all(frames[-1][32, 48] < 5)


def test_failed_encoding_preserves_existing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    monkeypatch.setattr(ffmpeg, "get_ffmpeg_exe", lambda: sys.executable)
    popen = subprocess.Popen
    monkeypatch.setattr(
        "TopNMF.video.subprocess.Popen",
        lambda command, **kwargs: popen([sys.executable, "-c", "raise SystemExit(2)"], **kwargs),
    )
    recorder = FitVideoRecorder(component_shape=(2, 2))
    recorder(0, SimpleNamespace(current_components_=np.ones((1, 4))), {})  # type: ignore[arg-type]
    destination = tmp_path / "existing.mp4"
    destination.write_bytes(b"original video")

    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        recorder.save(destination, frame_size=(32, 32), initial_hold=0, final_hold=0)

    assert destination.read_bytes() == b"original video"
    assert list(tmp_path.iterdir()) == [destination]


def _example_filtration(component: torch.Tensor) -> list[PersistenceInfo]:
    """Return finite and essential pairs for panel rendering checks.

    Parameters
    ----------
    component : torch.Tensor
        Component row whose first value sets the finite birth.

    Returns
    -------
    list of PersistenceInfo
        An H0 diagram with one finite and one essential pair.
    """
    return [PersistenceInfo(
        diagram=component.new_tensor([[float(component[0]), 0.2], [1.0, 0.0]]),
        pairing=None,
        dimension=0,
        essential=torch.tensor([False, True], device=component.device),
    )]


@pytest.mark.parametrize("show_basis,show_pd", [(True, False), (False, True), (True, True)])
def test_basis_and_pd_panels_are_independently_optional(show_basis: bool, show_pd: bool) -> None:
    recorder = FitVideoRecorder(component_shape=(2, 2), filtration=_example_filtration)
    recorder(0, SimpleNamespace(current_components_=np.full((1, 4), 0.8)), {})  # type: ignore[arg-type]

    frame = recorder.render_frame(frame_size=(600, 600), show_basis=show_basis, show_pd=show_pd)

    assert frame.shape == (600, 600, 3)
    blue = frame[:, :, 2].astype(int) - frame[:, :, 0].astype(int) > 40
    assert blue.any() == show_pd
    if show_basis and show_pd:
        assert not blue[:300].any()
        assert blue[300:].any()
        np.testing.assert_array_equal(frame[150, 300], [51, 51, 51])


def test_pd_uses_exact_snapshot_coordinates_and_excludes_essential_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    from matplotlib.axes import Axes

    seen_rows: list[np.ndarray] = []
    plotted_points: list[np.ndarray] = []
    scatter = Axes.scatter

    def filtration(component: torch.Tensor) -> list[PersistenceInfo]:
        """Capture the evaluated row and return the example persistence pairs.

        Parameters
        ----------
        component : torch.Tensor
            Snapshot row being evaluated.

        Returns
        -------
        list of PersistenceInfo
            Test persistence diagram.
        """
        seen_rows.append(component.numpy().copy())
        result = _example_filtration(component)
        component.zero_()
        return result

    def capture_scatter(axis: Axes, x: np.ndarray, y: np.ndarray, **kwargs: object) -> object:
        """Observe plotted birth/death coordinates while preserving rendering.

        Parameters
        ----------
        axis : matplotlib.axes.Axes
            Diagram axis.
        x, y : np.ndarray
            Birth and death coordinates.
        **kwargs : object
            Scatter appearance settings.

        Returns
        -------
        object
            Matplotlib scatter artist.
        """
        plotted_points.append(np.column_stack((x, y)))
        return scatter(axis, x, y, **kwargs)

    monkeypatch.setattr(Axes, "scatter", capture_scatter)
    values = np.array([[0.8, 0.1, 0.2, 0.3], [0.7, 0.4, 0.5, 0.6]], dtype=np.float32)
    model = SimpleNamespace(current_components_=values)
    recorder = FitVideoRecorder(component_shape=(2, 2), interval=1, filtration=filtration)
    recorder(0, model, {})  # type: ignore[arg-type]
    original = values.copy()
    values[:] = 1
    assert not seen_rows  # Fitting never computes additional persistence diagrams.

    recorder.render_frame(0, frame_size=(600, 400), show_basis=False, show_pd=True)

    np.testing.assert_array_equal(seen_rows, original)
    np.testing.assert_array_equal(recorder.snapshots[0], original)
    assert np.all(model.current_components_ == 1)
    assert len(plotted_points) == 2
    np.testing.assert_allclose(plotted_points[0], [[0.8, 0.2]])
    np.testing.assert_allclose(plotted_points[1], [[0.7, 0.2]])
    assert all(points[0, 0] > points[0, 1] for points in plotted_points)


def test_pd_options_require_a_panel_and_a_filtration(tmp_path: Path) -> None:
    recorder = FitVideoRecorder(component_shape=(2, 2))
    recorder(0, SimpleNamespace(current_components_=np.ones((1, 4))), {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one"):
        recorder.render_frame(show_basis=False, show_pd=False)
    with pytest.raises(ValueError, match="requires a filtration"):
        recorder.render_frame(show_pd=True)
    with pytest.raises(ValueError, match="at least one"):
        recorder.save(tmp_path / "empty_panels.mp4", show_basis=False, show_pd=False)
    assert not (tmp_path / "empty_panels.mp4").exists()


def test_pd_only_video_is_encoded_without_basis_images(tmp_path: Path) -> None:
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    recorder = FitVideoRecorder(component_shape=(2, 2), filtration=_example_filtration)
    recorder(0, SimpleNamespace(current_components_=np.full((1, 4), 0.8)), {})  # type: ignore[arg-type]

    path = recorder.save(
        tmp_path / "pd.mp4", frame_size=(320, 240), fps=5,
        initial_hold=0, final_hold=0, show_basis=False, show_pd=True,
    )

    reader = ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    metadata = next(reader)
    frame = np.frombuffer(next(reader), dtype=np.uint8).reshape(240, 320, 3)
    reader.close()
    assert metadata["size"] == (320, 240)
    assert np.any(frame[:, :, 2].astype(int) - frame[:, :, 0].astype(int) > 40)
