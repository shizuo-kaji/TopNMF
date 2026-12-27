"""Small plotting helpers and a callback-based notebook monitor."""

from __future__ import annotations

from math import ceil
from typing import Mapping, Optional, Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import networkx as nx
import numpy as np

from .model import TopologicalNMF
from .persistence import PersistenceInfo
from .video import FitVideoRecorder


def plot_components(
    components: np.ndarray,
    *,
    shape: Optional[tuple[int, ...]] = None,
    columns: int = 4,
    figure: Optional[Figure] = None,
    cmap: str = "gray",
) -> tuple[Figure, np.ndarray]:
    """Plot signal or image component rows in a compact gallery.

    Parameters
    ----------
    components : np.ndarray
        Component-by-feature matrix.
    shape : tuple of int, optional
        Structured shape for each row. Omit for line plots.
    columns : int, default=4
        Maximum subplot columns.
    figure : matplotlib.figure.Figure, optional
        Existing figure to clear and reuse.
    cmap : str, default="gray"
        Image colour map.

    Returns
    -------
    figure, axes : tuple
        Matplotlib figure and two-dimensional axes array.
    """
    values = np.asarray(components, dtype=float)
    if values.ndim != 2:
        raise ValueError("components must be a two-dimensional matrix")
    if shape is not None and int(np.prod(shape)) != values.shape[1]:
        raise ValueError("shape does not match the component feature count")
    if columns <= 0:
        raise ValueError("columns must be positive")
    n_columns = min(columns, len(values))
    n_rows = ceil(len(values) / n_columns)
    fig = figure or plt.figure(figsize=(3.0 * n_columns, 2.5 * n_rows))
    fig.clear()
    axes = np.asarray(
        fig.subplots(n_rows, n_columns, squeeze=False),
        dtype=object,
    )
    for index, axis in enumerate(axes.ravel()):
        if index >= len(values):
            axis.set_visible(False)
            continue
        if shape is None:
            axis.plot(values[index])
        else:
            axis.imshow(values[index].reshape(shape), cmap=cmap)
            axis.set_xticks([])
            axis.set_yticks([])
        axis.set_title(f"component {index}")
    fig.tight_layout()
    return fig, axes


def plot_persistence_diagrams(
    diagrams: Sequence[PersistenceInfo],
    *,
    axis: Optional[Axes] = None,
) -> tuple[Figure, Axes]:
    """Plot persistence diagrams with essential proxies distinguished.

    Parameters
    ----------
    diagrams : sequence of PersistenceInfo
        Persistence output for one component.
    axis : matplotlib.axes.Axes, optional
        Existing axis.

    Returns
    -------
    figure, axis : tuple
        Matplotlib objects containing the plot.
    """
    if axis is None:
        figure, axis = plt.subplots(figsize=(4, 4))
    else:
        figure = axis.figure
    finite_points: list[np.ndarray] = []
    for info in diagrams:
        points = info.diagram.detach().cpu().numpy()
        essential = (
            np.zeros(len(points), dtype=bool)
            if info.essential is None
            else info.essential.detach().cpu().numpy()
        )
        finite = np.isfinite(points).all(axis=1) & ~essential
        if finite.any():
            axis.scatter(points[finite, 0], points[finite, 1], label=f"H{info.dimension}")
            finite_points.append(points[finite])
        if essential.any():
            axis.scatter(
                points[essential, 0],
                points[essential, 1],
                marker="^",
                facecolors="none",
                label=f"H{info.dimension} essential",
            )
    if finite_points:
        joined = np.concatenate(finite_points)
        lower, upper = float(joined.min()), float(joined.max())
        margin = max((upper - lower) * 0.05, 1e-6)
        axis.plot([lower - margin, upper + margin], [lower - margin, upper + margin], "k--", lw=1)
    axis.set_xlabel("birth")
    axis.set_ylabel("death")
    if axis.collections:
        axis.legend()
    return figure, axis


def plot_history(
    history: Mapping[str, Sequence[float]],
    *,
    axis: Optional[Axes] = None,
    logarithmic: bool = True,
) -> tuple[Figure, Axes]:
    """Plot optimization history.

    Parameters
    ----------
    history : mapping of str to sequence of float
        Per-iteration model history.
    axis : matplotlib.axes.Axes, optional
        Existing axis.
    logarithmic : bool, default=True
        Use a logarithmic y-axis when all plotted values are positive.

    Returns
    -------
    figure, axis : tuple
        Matplotlib objects containing the plot.
    """
    if axis is None:
        figure, axis = plt.subplots(figsize=(6, 4))
    else:
        figure = axis.figure
    for name, values in history.items():
        if values:
            axis.plot(values, label=name)
    all_values = [value for values in history.values() for value in values]
    if logarithmic and all_values and min(all_values) > 0:
        axis.set_yscale("log")
    axis.set_xlabel("iteration")
    axis.set_ylabel("unweighted value")
    if axis.lines:
        axis.legend()
    return figure, axis


def plot_graph_components(
    components: np.ndarray,
    edges: Sequence[tuple[int, int]],
    *,
    positions: Optional[Mapping[int, tuple[float, float]]] = None,
    columns: int = 4,
) -> tuple[Figure, np.ndarray]:
    """Plot edge-weight components on a shared graph layout.

    Parameters
    ----------
    components : np.ndarray
        Component-by-edge matrix.
    edges : sequence of tuple of int
        Edge order matching the feature axis.
    positions : mapping, optional
        Fixed node coordinates. A spring layout is computed when omitted.
    columns : int, default=4
        Maximum subplot columns.

    Returns
    -------
    figure, axes : tuple
        Matplotlib figure and axes array.
    """
    values = np.asarray(components, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(edges):
        raise ValueError("components must be a component-by-edge matrix")
    graph = nx.Graph()
    graph.add_edges_from(edges)
    layout = dict(positions) if positions is not None else nx.spring_layout(graph, seed=0)
    n_columns = min(columns, len(values))
    n_rows = ceil(len(values) / n_columns)
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        squeeze=False,
        figsize=(3.5 * n_columns, 3.0 * n_rows),
    )
    for index, axis in enumerate(axes.ravel()):
        if index >= len(values):
            axis.set_visible(False)
            continue
        nx.draw_networkx_nodes(graph, layout, ax=axis, node_size=100)
        nx.draw_networkx_edges(
            graph,
            layout,
            ax=axis,
            width=1.0 + 4.0 * values[index],
            edge_color=values[index],
            edge_cmap=plt.cm.viridis,
            edge_vmin=0.0,
            edge_vmax=max(1.0, float(values.max())),
        )
        axis.set_title(f"component {index}")
        axis.set_axis_off()
    figure.tight_layout()
    return figure, axes


def plot_time_series_reconstruction(
    original: np.ndarray,
    reconstructed: np.ndarray,
    components: np.ndarray,
    *,
    time: Optional[np.ndarray] = None,
) -> tuple[Figure, np.ndarray]:
    """Compare one signal reconstruction and its component rows.

    Parameters
    ----------
    original, reconstructed : np.ndarray
        One-dimensional signals.
    components : np.ndarray
        Component-by-time matrix.
    time : np.ndarray, optional
        Horizontal coordinates.

    Returns
    -------
    figure, axes : tuple
        Matplotlib figure and axes.
    """
    observed = np.asarray(original, dtype=float).reshape(-1)
    fitted = np.asarray(reconstructed, dtype=float).reshape(-1)
    basis = np.asarray(components, dtype=float)
    if observed.shape != fitted.shape or basis.ndim != 2 or basis.shape[1] != len(observed):
        raise ValueError("signals and component feature counts must agree")
    horizontal = np.arange(len(observed)) if time is None else np.asarray(time)
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(horizontal, observed, label="observed")
    axes[0].plot(horizontal, fitted, label="reconstructed", alpha=0.8)
    axes[0].legend()
    for index, row in enumerate(basis):
        axes[1].plot(horizontal, row, label=f"component {index}")
    axes[1].legend(ncol=min(4, len(basis)))
    axes[1].set_xlabel("time")
    figure.tight_layout()
    return figure, axes


class FitMonitor:
    """Jupyter callback showing objective history and current components.

    Parameters
    ----------
    interval : int, default=25
        Display every ``interval`` iterations.
    enabled : bool, default=True
        Disable all notebook display work when false. This makes it safe to
        leave a monitor callback wired into reproducible notebook code.
    component_shape : tuple of int, optional
        Image/grid shape for each component. Omit for line plots.
    columns : int, default=4
        Gallery columns.
    """

    def __init__(
        self,
        *,
        interval: int = 25,
        enabled: bool = True,
        component_shape: Optional[tuple[int, ...]] = None,
        columns: int = 4,
    ) -> None:
        if interval <= 0:
            raise ValueError("interval must be positive")
        self.interval = interval
        self.enabled = bool(enabled)
        self.component_shape = component_shape
        self.columns = columns
        self.figure: Optional[Figure] = None

    def __call__(
        self,
        iteration: int,
        model: TopologicalNMF,
        metrics: Mapping[str, float],
    ) -> None:
        """Update notebook output from the estimator callback.

        Parameters
        ----------
        iteration : int
            Zero-based optimizer iteration.
        model : TopologicalNMF
            Model being fitted.
        metrics : mapping of str to float
            Current objective values; accepted for the callback contract.

        Returns
        -------
        None
            The active notebook display is updated in place.
        """
        del metrics
        if not self.enabled or iteration % self.interval != 0:
            return
        try:
            from IPython.display import clear_output, display
        except ImportError:  # pragma: no cover - notebook-only behavior
            return
        clear_output(wait=True)
        history_figure, _ = plot_history(model.history_)
        component_figure, _ = plot_components(
            model.current_components_,
            shape=self.component_shape,
            columns=self.columns,
            figure=self.figure,
        )
        self.figure = component_figure
        display(history_figure)
        display(component_figure)
        plt.close(history_figure)


# Concise compatibility names for plotting concepts, not the version-1 API.
plot_gallery = plot_components
plot_loss = plot_history


__all__ = [
    "FitMonitor",
    "FitVideoRecorder",
    "plot_components",
    "plot_graph_components",
    "plot_history",
    "plot_persistence_diagrams",
    "plot_time_series_reconstruction",
]
