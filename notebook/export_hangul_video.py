"""Export a caption-free Hangul optimization movie without fitting baselines."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from TopNMF.model import TopologicalNMF


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FONT = PROJECT_ROOT / "notebook" / "NanumGothicCoding-Regular.ttf"
DEFAULT_OUTPUT = PROJECT_ROOT / "notebook" / "output" / "Hangul_optimization.mp4"


def export_hangul_video(
    output: str | Path = DEFAULT_OUTPUT,
    *,
    font_path: str | Path = DEFAULT_FONT,
    max_iter: int = 5000,
    interval: int = 10,
    fps: int = 24,
    frame_size: tuple[int, int] = (1920, 1080),
    initial_hold: float = 1.0,
    final_hold: float = 3.0,
    show_basis: bool = True,
    show_pd: bool = True,
    polish_iter: int = 3000,
    polish_learning_rate: float = 5e-4,
) -> Path:
    """Fit the shared Hangul example and save its video and numerical history.

    Parameters
    ----------
    output : str or pathlib.Path
        Destination MP4. Sibling ``.history.csv`` and ``.json`` files record
        the complete objective history and reproduction settings.
    font_path : str or pathlib.Path
        Local Nanum Gothic Coding font used by the notebook.
    max_iter : int, default=5000
        Number of optimization updates. The notebook uses 5000.
    interval : int, default=10
        Number of updates between recorded snapshots.
    fps : int, default=24
        Video frames per second.
    frame_size : tuple of int, default=(1920, 1080)
        Output width and height in pixels.
    initial_hold, final_hold : float, default=1.0, 3.0
        Additional seconds holding the first and final frames.
    show_basis, show_pd : bool, default=True
        Independently show component images and their finite H0 persistence
        diagrams. At least one panel must be enabled. Input images are omitted.
    polish_iter : int, default=3000
        Additional updates with a fresh Adam optimizer, starting at the fitted
        factors and keeping the same objective. Zero reproduces the benchmark.
    polish_learning_rate : float, default=0.0005
        Step size for the optional refinement phase.

    Returns
    -------
    pathlib.Path
        Absolute path to the finished MP4.
    """
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from threadpoolctl import threadpool_limits

    from hangul_example import HANGUL_LABELS, HANGUL_SHAPE, load_hangul_images, make_hangul_model
    from TopNMF.visualization import FitVideoRecorder

    destination = Path(output).expanduser().resolve()
    if not show_basis and not show_pd:
        raise ValueError("enable at least one of show_basis and show_pd")
    if isinstance(polish_iter, bool) or not isinstance(polish_iter, int) or polish_iter < 0:
        raise ValueError("polish_iter must be a non-negative integer")
    if not isfinite(polish_learning_rate) or polish_learning_rate <= 0:
        raise ValueError("polish_learning_rate must be finite and positive")
    if destination.suffix.lower() != ".mp4":
        raise ValueError("video destination must have an .mp4 suffix")
    if not isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if not all(isfinite(value) and value >= 0 for value in (initial_hold, final_hold)):
        raise ValueError("hold durations must be finite and non-negative")
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as error:
        raise ImportError("video export requires: pip install 'topnmf[video]'") from error
    # Resolve the encoder before spending time on the full optimization.
    get_ffmpeg_exe()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        images = load_hangul_images(font_path)
        matrix = images.reshape(len(images), -1)
        model = make_hangul_model(max_iter=max_iter)
        recorder = FitVideoRecorder(
            interval=interval,
            component_shape=HANGUL_SHAPE,
            columns=5,
            filtration=model.regularizers[0].filtration,
        )
        model.fit(matrix, callback=recorder)
        history = model.get_losses()
        total_iterations = model.n_iter_
        phases = [{
            "start_iteration": 0,
            "updates": model.n_iter_,
            "learning_rate": model.optimization.learning_rate,
            "initialization": model.optimization.init,
        }]
        if polish_iter:
            offset = total_iterations

            def record_polish(
                iteration: int,
                fitted: TopologicalNMF,
                metrics: Mapping[str, float],
            ) -> None:
                """Record refinement on the continuous optimizer-step axis.

                Parameters
                ----------
                iteration : int
                    Refinement-local step index.
                fitted : TopologicalNMF
                    Estimator being refined.
                metrics : mapping of str to float
                    Objective terms for this state.

                Returns
                -------
                None
                    Adds a sampled state without resetting the recording.
                """
                recorder(offset + iteration, fitted, metrics)

            refined = make_hangul_model(
                max_iter=polish_iter, learning_rate=polish_learning_rate,
            )
            refined.fit(
                matrix,
                initial_factors=(model.coefficients_, model.components_),
                callback=record_polish,
            )
            history = {
                key: values[:-1] + refined.history_[key]
                for key, values in history.items()
            }
            phases.append({
                "start_iteration": offset,
                "updates": refined.n_iter_,
                "learning_rate": polish_learning_rate,
                "initialization": "previous fitted factors; fresh Adam state",
            })
            total_iterations += refined.n_iter_
            model = refined
        recorder.capture_final(model, iteration=total_iterations)
        recorder.save(
            destination,
            fps=fps,
            frame_size=frame_size,
            initial_hold=initial_hold,
            final_hold=final_hold,
            show_basis=show_basis,
            show_pd=show_pd,
        )

    history_path = destination.with_suffix(".history.csv")
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["iteration", *history])
        for iteration in range(len(history["objective"])):
            writer.writerow([iteration, *(history[key][iteration] for key in history)])
    sampled_iterations = recorder.iterations
    metadata = {
        "video": destination.name,
        "history": history_path.name,
        "font": str(Path(font_path).expanduser().resolve()),
        "labels": HANGUL_LABELS,
        "image_shape": HANGUL_SHAPE,
        "panels": {"basis": show_basis, "pd": show_pd, "original_images": False},
        "model": {
            "n_components": model.n_components,
            "random_state": model.random_state,
            "init": model.optimization.init,
            "max_iter": max_iter + polish_iter,
            "n_iter": total_iterations,
            "phases": phases,
            "optimizer": model.optimization.optimizer_cls.__name__,
            "reconstruction": model.optimization.reconstruction,
            "dtype": str(model.optimization.dtype),
            "patience": model.optimization.patience,
            "basis_constraint": model.optimization.basis_constraint,
            "regularizer": model.regularizers[0].name,
            "weight": model.regularizers[0].weight,
            "reduction": model.regularizers[0].reduction,
        },
        "sampling": {
            "interval": interval,
            "iterations": sampled_iterations,
            "fps": fps,
            "frame_size": frame_size,
            "initial_hold_seconds": initial_hold,
            "final_hold_seconds": final_hold,
            "duration_seconds": (
                len(sampled_iterations) + round(initial_hold * fps) + round(final_hold * fps)
            ) / fps,
            "time_scale": "one snapshot per fixed number of optimizer updates",
        },
        "initial_objective": history["objective"][0],
        "final_objective": history["objective"][-1],
        "initial_reconstruction": history["reconstruction"][0],
        "final_reconstruction": history["reconstruction"][-1],
        "initial_connected_support": history["connected_support"][0],
        "final_connected_support": history["connected_support"][-1],
        "final_pooled_training_rmse": model.reconstruction_err_,
        "rmse_definition": "sqrt(mean((X - W @ H)**2)); fitted training coefficients",
    }
    destination.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return destination


def main() -> None:
    """Parse command-line options and export the Hangul movie.

    Parameters
    ----------
    None
        Options are read from the command line.

    Returns
    -------
    None
        Writes the video and prints its absolute path.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT)
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--basis", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pd", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--polish-iter", type=int, default=3000)
    parser.add_argument("--polish-learning-rate", type=float, default=5e-4)
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    path = export_hangul_video(
        args.output,
        font_path=args.font,
        max_iter=args.max_iter,
        interval=args.interval,
        fps=args.fps,
        show_basis=args.basis,
        show_pd=args.pd,
        polish_iter=args.polish_iter,
        polish_learning_rate=args.polish_learning_rate,
    )
    print(path)


if __name__ == "__main__":
    main()
