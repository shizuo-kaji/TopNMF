"""Compact fit snapshots and caption-free image-basis videos."""

from __future__ import annotations

from collections.abc import Mapping
from math import ceil
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from .model import TopologicalNMF
from .regularizers import Filtration


def _positive_integer(value: int, name: str) -> int:
    """Validate an integer setting.

    Parameters
    ----------
    value : int
        Proposed setting.
    name : str
        Setting name used in errors.

    Returns
    -------
    int
        Positive integer.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class FitVideoRecorder:
    """Record image components for basis and persistence videos without captions.

    Only component matrices are retained during fitting. RGB frames are rendered
    one at a time when saving. Intensities are clipped to the fixed interval
    ``[0, 1]`` and shown as black ink on white; component order never changes.

    Parameters
    ----------
    component_shape : tuple of int
        Image height and width for each flattened component row.
    interval : int, default=10
        Record every this many optimizer steps, including initialization at 0.
    columns : int, default=5
        Maximum number of component images per row.
    filtration : callable, optional
        The same row-to-diagrams filtration used by the model's regularizer.
        Required when rendering persistence diagrams. It is evaluated on each
        recorded row only during rendering, never inside the fit callback.

    Returns
    -------
    FitVideoRecorder
        A fit callback. Call ``capture_final(model)`` after fitting because the
        optimizer callback runs before a step, not after its final step.

    Notes
    -----
    Passing the recorder to a new fit resets its snapshots at iteration zero.
    Saving requires the optional ``topnmf[video]`` dependency. Recording and
    rendering still work without it.
    """

    def __init__(
        self,
        *,
        component_shape: tuple[int, int],
        interval: int = 10,
        columns: int = 5,
        filtration: Filtration | None = None,
    ) -> None:
        if len(component_shape) != 2:
            raise ValueError("component_shape must contain image height and width")
        self.component_shape = tuple(
            _positive_integer(value, "component_shape dimension")
            for value in component_shape
        )
        self.interval = _positive_integer(interval, "interval")
        self.columns = _positive_integer(columns, "columns")
        if filtration is not None and not callable(filtration):
            raise ValueError("filtration must be callable")
        self.filtration = filtration
        self._iterations: list[int] = []
        self._snapshots: list[np.ndarray] = []

    @property
    def iterations(self) -> tuple[int, ...]:
        """Return captured optimizer-step indices.

        Returns
        -------
        tuple of int
            Zero denotes initialization; the final entry follows the last step.
        """
        return tuple(self._iterations)

    @property
    def snapshots(self) -> tuple[np.ndarray, ...]:
        """Return independent copies of the recorded component matrices.

        Returns
        -------
        tuple of np.ndarray
            Component-by-feature matrices in capture order.
        """
        return tuple(snapshot.copy() for snapshot in self._snapshots)

    def _capture(self, iteration: int, components: np.ndarray) -> None:
        """Validate and store a component snapshot.

        Parameters
        ----------
        iteration : int
            Number of completed optimizer steps.
        components : np.ndarray
            Component-by-feature matrix.

        Returns
        -------
        None
            The recorder owns a copy of the snapshot.
        """
        values = np.asarray(components)
        if (
            values.ndim != 2
            or values.shape[0] == 0
            or values.shape[1] != int(np.prod(self.component_shape))
            or not np.isfinite(values).all()
        ):
            raise ValueError("components must be a nonempty finite matrix matching component_shape")
        if self._snapshots and values.shape != self._snapshots[0].shape:
            raise ValueError("component count must remain constant throughout a recording")
        if self._iterations and iteration < self._iterations[-1]:
            raise ValueError("capture iterations must be nondecreasing")
        snapshot = values.astype(np.float32, copy=True)
        if self._iterations and iteration == self._iterations[-1]:
            self._snapshots[-1] = snapshot
        else:
            self._iterations.append(iteration)
            self._snapshots.append(snapshot)

    def __call__(
        self,
        iteration: int,
        model: TopologicalNMF,
        metrics: Mapping[str, float],
    ) -> None:
        """Capture initialization and sampled pre-step optimizer states.

        Parameters
        ----------
        iteration : int
            Zero-based iteration supplied by ``TopologicalNMF.fit``.
        model : TopologicalNMF
            Estimator being fitted.
        metrics : mapping of str to float
            Current objective values, accepted for the callback contract.

        Returns
        -------
        None
            Sampled states are retained without displaying notebook output.
        """
        del metrics
        if iteration == 0:
            self._iterations.clear()
            self._snapshots.clear()
        if iteration % self.interval == 0:
            self._capture(iteration, model.current_components_)

    def capture_final(self, model: TopologicalNMF, *, iteration: int | None = None) -> None:
        """Append the returned factors, including any ``keep_best`` restoration.

        Parameters
        ----------
        model : TopologicalNMF
            Fitted estimator. Call immediately after ``fit`` returns.
        iteration : int, optional
            Absolute step index when joining successive optimization stages.
            Defaults to ``model.n_iter_``. Must not precede recorded snapshots.

        Returns
        -------
        None
            The final snapshot agrees with ``model.components_``. Calling this
            repeatedly for the same final iteration replaces that snapshot.
        """
        if model.components_ is None:
            raise ValueError("fit the model before capturing its final state")
        if iteration is not None and (
            isinstance(iteration, bool)
            or not isinstance(iteration, (int, np.integer))
            or iteration < 0
        ):
            raise ValueError("iteration must be a non-negative integer")
        self._capture(model.n_iter_ if iteration is None else int(iteration), model.components_)

    @staticmethod
    def _frame_dimensions(frame_size: tuple[int, int]) -> tuple[int, int]:
        """Validate a video frame's width and height.

        Parameters
        ----------
        frame_size : tuple of int
            Width and height in pixels.

        Returns
        -------
        tuple of int
            Positive even dimensions supported by H.264 with YUV420P.
        """
        if len(frame_size) != 2:
            raise ValueError("frame_size must contain width and height")
        width, height = (
            _positive_integer(value, "frame_size dimension") for value in frame_size
        )
        if width % 2 or height % 2:
            raise ValueError("frame_size dimensions must be even for yuv420p")
        return width, height

    @staticmethod
    def _draw_gallery(
        canvas: np.ndarray,
        images: np.ndarray,
        columns: int,
        bounds: tuple[int, int, int, int],
    ) -> None:
        """Place nearest-neighbor grayscale images on a fixed white canvas.

        Parameters
        ----------
        canvas : np.ndarray
            RGB uint8 output buffer.
        images : np.ndarray
            Image stack with intensities on the fixed ``[0, 1]`` scale.
        columns : int
            Maximum images in each row.
        bounds : tuple of int
            Left, top, right and bottom limits of the gallery.

        Returns
        -------
        None
            The gallery is painted into ``canvas`` without labels or borders.
        """
        left, top, right, bottom = bounds
        n_columns = min(columns, len(images))
        n_rows = ceil(len(images) / n_columns)
        cell_width = (right - left) / n_columns
        cell_height = (bottom - top) / n_rows
        image_height, image_width = images.shape[1:]
        scale = min(0.90 * cell_width / image_width, 0.90 * cell_height / image_height)
        width = max(1, int(image_width * scale))
        height = max(1, int(image_height * scale))
        if width > cell_width or height > cell_height:
            raise ValueError("frame_size is too small for this gallery")
        row_indices = np.minimum(np.arange(height) * image_height // height, image_height - 1)
        column_indices = np.minimum(np.arange(width) * image_width // width, image_width - 1)
        for index, values in enumerate(images):
            row, column = divmod(index, n_columns)
            row_count = min(n_columns, len(images) - row * n_columns)
            row_offset = (n_columns - row_count) * cell_width / 2
            x = round(left + row_offset + (column + 0.5) * cell_width - width / 2)
            y = round(top + (row + 0.5) * cell_height - height / 2)
            gray = np.rint(255 * (1 - np.clip(values, 0, 1))).astype(np.uint8)
            resized = gray[row_indices[:, None], column_indices[None, :]]
            canvas[y : y + height, x : x + width] = resized[:, :, None]

    def _draw_pd_gallery(
        self,
        canvas: np.ndarray,
        components: np.ndarray,
        bounds: tuple[int, int, int, int],
    ) -> None:
        """Draw finite persistence diagrams of the exact recorded components.

        Parameters
        ----------
        canvas : np.ndarray
            RGB uint8 output buffer.
        components : np.ndarray
            Recorded component-by-feature matrix, in its original row order.
        bounds : tuple of int
            Left, top, right and bottom limits of the diagram gallery.

        Returns
        -------
        None
            Diagrams are painted into the canvas on fixed birth/death axes
            spanning zero to one. Essential and nonfinite pairs are excluded.
        """
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        if self.filtration is None:
            raise ValueError("show_pd=True requires a filtration")
        left, top, right, bottom = bounds
        width, height = right - left, bottom - top
        n_columns = min(self.columns, len(components))
        n_rows = ceil(len(components) / n_columns)
        cell_width, cell_height = width / n_columns, height / n_rows
        side = min(0.72 * cell_width, 0.72 * cell_height)
        if side < 32:
            raise ValueError("frame_size is too small for readable persistence diagrams")
        # Keep the outer horizontal margin in the Agg canvas so the first
        # diagram's y-axis label is not clipped at the gallery boundary.
        figure_width = canvas.shape[1]
        figure = Figure(figsize=(figure_width / 100, height / 100), dpi=100, facecolor="white")
        renderer = FigureCanvasAgg(figure)
        colors = ("#2765ad", "#d98728", "#408759", "#9467bd")
        font_size = max(6.0, min(14.0, side / 20))
        try:
            for index, component in enumerate(components):
                row, column = divmod(index, n_columns)
                row_count = min(n_columns, len(components) - row * n_columns)
                row_offset = (n_columns - row_count) * cell_width / 2
                center_x = row_offset + (column + 0.5) * cell_width
                center_y = height - (row + 0.5) * cell_height
                axis = figure.add_axes([
                    (left + center_x - side / 2) / figure_width,
                    (center_y - side / 2) / height,
                    side / figure_width,
                    side / height,
                ])
                axis.set_facecolor("white")
                axis.plot([0, 1], [0, 1], color="0.65", linestyle="--", linewidth=1)
                # A private tensor prevents even a mutating custom filtration
                # from modifying the saved basis or the estimator's factors.
                with torch.no_grad():
                    diagrams = self.filtration(torch.from_numpy(component.copy()))
                for info in diagrams:
                    points = info.diagram.detach().cpu().numpy()
                    finite = np.isfinite(points).all(axis=1)
                    if info.essential is not None:
                        finite &= ~info.essential.detach().cpu().numpy().astype(bool)
                    points = points[finite]
                    if len(points):
                        axis.scatter(
                            points[:, 0], points[:, 1],
                            s=max(12.0, side * 0.12),
                            color=colors[info.dimension % len(colors)],
                            linewidths=0,
                            alpha=0.85,
                            clip_on=False,
                        )
                axis.set_xlim(0, 1)
                axis.set_ylim(0, 1)
                axis.set_aspect("equal", adjustable="box")
                axis.set_xticks([0, 0.5, 1], labels=["0", "0.5", "1"])
                axis.set_yticks([0, 0.5, 1], labels=["0", "0.5", "1"])
                axis.set_xlabel("birth", fontsize=font_size, color="0.25")
                axis.set_ylabel("death", fontsize=font_size, color="0.25")
                axis.tick_params(labelsize=font_size, labelcolor="0.25", width=0.7, length=3, color="0.4")
                for spine in axis.spines.values():
                    spine.set_color("0.6")
                    spine.set_linewidth(0.7)
            renderer.draw()
            canvas[top:bottom] = np.asarray(renderer.buffer_rgba())[:, :, :3]
        finally:
            figure.clear()

    def render_frame(
        self,
        index: int = -1,
        *,
        frame_size: tuple[int, int] = (1920, 1080),
        reference_images: np.ndarray | None = None,
        show_basis: bool = True,
        show_pd: bool = False,
    ) -> np.ndarray:
        """Render selected basis and persistence-diagram panels for one state.

        Parameters
        ----------
        index : int, default=-1
            Snapshot index; the final snapshot is used by default.
        frame_size : tuple of int, default=(1920, 1080)
            Output width and height in pixels, both even.
        reference_images : np.ndarray, optional
            Nonempty finite image stack with shape ``(n_images, height, width)``.
            Shown above the selected panels on the same fixed color scale.
        show_basis, show_pd : bool, default=True, False
            Independently show image bases and their persistence diagrams.
            At least one must be enabled. With both enabled, bases appear above
            their diagrams in corresponding columns. Diagrams retain original
            birth/death coordinates, use fixed zero-to-one axes, and omit
            essential classes. Superlevel pairs therefore lie below the diagonal.

        Returns
        -------
        np.ndarray
            RGB uint8 frame without titles or captions. Basis images have no
            decorations; persistence diagrams include birth/death axes and ticks.
        """
        if not show_basis and not show_pd:
            raise ValueError("at least one of show_basis and show_pd must be True")
        if show_pd and self.filtration is None:
            raise ValueError("show_pd=True requires a filtration")
        if not self._snapshots:
            raise ValueError("record at least one component snapshot before rendering")
        width, height = self._frame_dimensions(frame_size)
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)
        margin = max(0, round(min(width, height) * 0.04))
        components = self._snapshots[index]
        images = components.reshape(-1, *self.component_shape)
        panel_count = int(reference_images is not None) + int(show_basis) + int(show_pd)
        panel_index = 0
        if reference_images is not None:
            references = np.asarray(reference_images)
            if references.ndim != 3 or 0 in references.shape or not np.isfinite(references).all():
                raise ValueError("reference_images must be a nonempty finite image stack")
            self._draw_gallery(canvas, references, len(references), (margin, margin, width - margin, round(height / panel_count) - margin))
            panel_index += 1
        if show_basis:
            self._draw_gallery(canvas, images, self.columns, (
                margin, round(panel_index * height / panel_count) + margin,
                width - margin, round((panel_index + 1) * height / panel_count) - margin,
            ))
            panel_index += 1
        if show_pd:
            self._draw_pd_gallery(canvas, components, (
                margin, round(panel_index * height / panel_count) + margin,
                width - margin, height - margin,
            ))
        return canvas

    def save(
        self,
        path: str | Path,
        *,
        fps: float = 24,
        frame_size: tuple[int, int] = (1920, 1080),
        initial_hold: float = 1.0,
        final_hold: float = 3.0,
        reference_images: np.ndarray | None = None,
        show_basis: bool = True,
        show_pd: bool = False,
    ) -> Path:
        """Stream recorded image states to a silent H.264 MP4.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination with an ``.mp4`` suffix. Replaced only after successful
            encoding; missing parent directories are created.
        fps : float, default=24
            Frames per second. Each sampled optimizer state receives one frame.
        frame_size : tuple of int, default=(1920, 1080)
            Exact output width and height in pixels, both even.
        initial_hold, final_hold : float, default=1.0, 3.0
            Additional seconds to hold the first and last snapshots. Holds are
            rounded to whole frames and may be zero.
        reference_images : np.ndarray, optional
            Static input-image row, as accepted by ``render_frame``.
        show_basis, show_pd : bool, default=True, False
            Select basis and persistence-diagram panels independently, as in
            ``render_frame``. At least one must be enabled.

        Returns
        -------
        pathlib.Path
            Absolute destination of the completed video. It contains
            ``len(iterations) + round(initial_hold * fps)
            + round(final_hold * fps)`` frames.
        """
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be finite and positive")
        if not all(np.isfinite(value) and value >= 0 for value in (initial_hold, final_hold)):
            raise ValueError("hold durations must be finite and non-negative")
        destination = Path(path).expanduser().resolve()
        if destination.suffix.lower() != ".mp4":
            raise ValueError("video destination must have an .mp4 suffix")
        # Validate the layout and input images before creating any output file.
        first_frame = self.render_frame(
            0, frame_size=frame_size, reference_images=reference_images,
            show_basis=show_basis, show_pd=show_pd,
        )
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
        except ImportError as error:
            raise ImportError("video export requires: pip install 'topnmf[video]'") from error
        executable = get_ffmpeg_exe()
        width, height = frame_size
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".mp4", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        command = [
            executable, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{width}x{height}",
            "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(temporary_path),
        ]
        try:
            with tempfile.TemporaryFile() as error_log:
                process = subprocess.Popen(
                    command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=error_log
                )
                try:
                    assert process.stdin is not None
                    for index in range(len(self._snapshots)):
                        frame = first_frame if index == 0 else self.render_frame(
                            index, frame_size=frame_size, reference_images=reference_images,
                            show_basis=show_basis, show_pd=show_pd,
                        )
                        repeats = 1
                        if index == 0:
                            repeats += round(initial_hold * fps)
                        if index == len(self._snapshots) - 1:
                            repeats += round(final_hold * fps)
                        frame_bytes = frame.tobytes()
                        for _ in range(repeats):
                            process.stdin.write(frame_bytes)
                    process.stdin.close()
                except BrokenPipeError:
                    # Recover ffmpeg's actionable error below, including errors
                    # reported only as the input stream is being closed.
                    pass
                except BaseException:
                    process.kill()
                    process.wait()
                    try:
                        process.stdin.close()
                    except BrokenPipeError:
                        pass
                    raise
                return_code = process.wait()
                if process.stdin is not None:
                    try:
                        process.stdin.close()
                    except BrokenPipeError:
                        pass
                if return_code != 0:
                    error_log.seek(0)
                    detail = error_log.read().decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"ffmpeg failed with exit status {return_code}: {detail}")
            if temporary_path.stat().st_size == 0:
                raise RuntimeError("ffmpeg produced an empty video")
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)
        return destination


__all__ = ["FitVideoRecorder"]
