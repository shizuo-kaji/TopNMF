"""Continuous recording and unchanged objectives across video refinement phases."""

from pathlib import Path

import numpy as np
import pytest

from TopNMF import (
    CubicalComplex,
    DirectFiltration,
    OptimizationConfig,
    PersistenceRegularizer,
    TopologicalNMF,
    total_squared_persistence,
)
from TopNMF.visualization import FitVideoRecorder


def test_export_keeps_both_phases_and_the_final_factors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare staged export to two explicit fits without rendering a movie.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated output directory.
    monkeypatch : pytest.MonkeyPatch
        Temporary test configuration.

    Returns
    -------
    None
        Checks recording continuity, histories, panel options and fitted values.
    """
    pytest.importorskip("imageio_ffmpeg")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "notebook"))
    import export_hangul_video as export
    import hangul_example as example
    import json

    images = np.array([
        [[1.0, 0.0], [0.1, 0.0]],
        [[0.0, 1.0], [0.0, 0.2]],
        [[1.0, 1.0], [0.1, 0.2]],
    ], dtype=np.float32)
    models: list[TopologicalNMF] = []
    captured: dict[str, object] = {}

    def make_model(
        max_iter: int, *, learning_rate: float = 5e-3,
    ) -> TopologicalNMF:
        """Build a tiny model with the same callback and regularizer contract.

        Parameters
        ----------
        max_iter : int
            Updates in this phase.
        learning_rate : float
            Phase step size.

        Returns
        -------
        TopologicalNMF
            Fresh deterministic estimator.
        """
        model = TopologicalNMF(
            2,
            optimization=OptimizationConfig(
                max_iter=max_iter, learning_rate=learning_rate, patience=0,
            ),
            regularizers=[PersistenceRegularizer(
                DirectFiltration(CubicalComplex(superlevel=True, max_dimension=0), shape=(2, 2)),
                lambda diagrams: total_squared_persistence(diagrams, (0,)),
                weight=0.1, reduction="mean", name="connected_support",
            )],
            random_state=0,
        )
        models.append(model)
        return model

    def save(
        recorder: FitVideoRecorder, path: Path, **options: object,
    ) -> Path:
        """Capture export state while the encoder is covered by video tests.

        Parameters
        ----------
        recorder : FitVideoRecorder
            Completed recording.
        path : pathlib.Path
            Requested output path.
        options : object
            Rendering options.

        Returns
        -------
        pathlib.Path
            Stub artifact location.
        """
        captured.update(iterations=recorder.iterations, snapshots=recorder.snapshots, options=options)
        path.write_bytes(b"encoding tested separately")
        return path

    monkeypatch.setattr(example, "HANGUL_SHAPE", (2, 2))
    monkeypatch.setattr(example, "load_hangul_images", lambda _: images)
    monkeypatch.setattr(example, "make_hangul_model", make_model)
    monkeypatch.setattr(FitVideoRecorder, "save", save)
    path = export.export_hangul_video(
        tmp_path / "test.mp4", max_iter=2, polish_iter=3, interval=2,
        show_basis=False, show_pd=True,
    )

    assert captured["iterations"] == (0, 2, 4, 5)
    snapshots = captured["snapshots"]
    np.testing.assert_array_equal(snapshots[1], models[0].components_)
    np.testing.assert_array_equal(snapshots[-1], models[1].components_)
    assert captured["options"]["show_basis"] is False
    assert captured["options"]["show_pd"] is True
    assert "reference_images" not in captured["options"]
    history = np.genfromtxt(path.with_suffix(".history.csv"), delimiter=",", names=True)
    for key in models[0].history_:
        np.testing.assert_array_equal(history[key][:3], models[0].history_[key])
        np.testing.assert_array_equal(history[key][2:], models[1].history_[key])
    metadata = json.loads(path.with_suffix(".json").read_text())
    assert metadata["model"]["n_iter"] == 5
    assert [phase["learning_rate"] for phase in metadata["model"]["phases"]] == [0.005, 0.0005]
    assert metadata["panels"] == {"basis": False, "pd": True, "original_images": False}
