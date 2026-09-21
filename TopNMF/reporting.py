"""Publication-oriented tables and figures shared by the notebooks."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Mapping, Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import networkx as nx
import numpy as np

from .benchmark import BenchmarkResult, Factorization


METHOD_COLORS: Mapping[str, str] = {
    "NMF": "#6B7280",
    "Sparse NMF": "#D99000",
    "TV-NMF": "#A0589A",
    "Graph-Laplacian NMF": "#447A66",
    "Top-NMF": "#2468A2",
    "Leiden": "#B5543C",
    "Ground truth": "#111827",
}


def configure_publication_style() -> None:
    """Apply a restrained, PDF-friendly Matplotlib style.

    Returns
    -------
    None
        Matplotlib's process-local ``rcParams`` are updated.
    """
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(
    figure: Figure,
    stem: str | Path,
    *,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 300,
) -> list[Path]:
    """Save one figure in vector and preview formats.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to export.
    stem : str or pathlib.Path
        Output path without an extension.
    formats : sequence of str, default=("pdf", "png")
        File formats to write.
    dpi : int, default=300
        Raster resolution.

    Returns
    -------
    list of pathlib.Path
        Paths written in the requested order.
    """
    output_stem = Path(stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for file_format in formats:
        suffix = file_format.lower().lstrip(".")
        path = output_stem.with_suffix(f".{suffix}")
        figure.savefig(path, format=suffix, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
        paths.append(path)
    return paths


def save_table(table: object, stem: str | Path, *, index: bool = False) -> list[Path]:
    """Save a pandas table as CSV and booktabs LaTeX.

    Parameters
    ----------
    table : object
        pandas DataFrame-like object exposing ``to_csv`` and ``to_latex``.
    stem : str or pathlib.Path
        Output path without an extension.
    index : bool, default=False
        Include the DataFrame index.

    Returns
    -------
    list of pathlib.Path
        CSV and TeX paths.
    """
    output_stem = Path(stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_stem.with_suffix(".csv")
    tex_path = output_stem.with_suffix(".tex")
    table.to_csv(csv_path, index=index)
    table.to_latex(tex_path, index=index, escape=True, float_format="%.4f")
    return [csv_path, tex_path]


def benchmark_frame(results: Sequence[BenchmarkResult]) -> object:
    """Convert detailed benchmark results to a tidy pandas table.

    Parameters
    ----------
    results : sequence of BenchmarkResult
        Detailed outcomes from ``BenchmarkSuite.run_detailed``.

    Returns
    -------
    pandas.DataFrame
        One row per method and seed, including explicit status fields.
    """
    import pandas as pd

    return pd.DataFrame([result.record.as_dict() for result in results])


def summarize_metrics(table: object, metrics: Sequence[str]) -> object:
    """Summarize seeded metrics as mean and sample standard deviation.

    Parameters
    ----------
    table : object
        pandas DataFrame returned by :func:`benchmark_frame`.
    metrics : sequence of str
        Numeric metric columns to aggregate.

    Returns
    -------
    pandas.DataFrame
        Flat columns named ``<metric> mean`` and ``<metric> std`` plus run
        count, in first-seen method order.
    """
    import pandas as pd

    if not metrics:
        raise ValueError("metrics must not be empty")
    successful = table.loc[table["status"] == "ok"].copy()
    order = list(dict.fromkeys(successful["method"].tolist()))
    grouped = successful.groupby("method", sort=False)[list(metrics)].agg(["mean", "std"])
    grouped.columns = [f"{metric} {statistic}" for metric, statistic in grouped.columns]
    grouped = grouped.reindex(order).reset_index()
    grouped["n"] = successful.groupby("method", sort=False).size().reindex(order).to_numpy()
    return pd.DataFrame(grouped)


def representative_factorization(
    results: Sequence[BenchmarkResult],
    method: str,
    seed: int,
) -> Factorization:
    """Return one fitted factorisation selected by method and seed.

    Parameters
    ----------
    results : sequence of BenchmarkResult
        Detailed benchmark outcomes.
    method : str
        Exact display name.
    seed : int
        Requested repetition seed.

    Returns
    -------
    Factorization
        Evaluated, row-normalized factorisation.
    """
    for result in results:
        if result.record.method == method and result.record.seed == seed:
            if result.factorization is None:
                raise ValueError(f"{method!r} seed {seed} was skipped")
            return result.factorization
    raise KeyError(f"no benchmark result for {method!r} seed {seed}")


def plot_metric_comparison(
    table: object,
    metrics: Sequence[str],
    *,
    method_column: str = "method",
    seed_column: str = "seed",
    labels: Optional[Mapping[str, str]] = None,
    colors: Mapping[str, str] = METHOD_COLORS,
    orientation: Literal["vertical", "horizontal"] = "vertical",
) -> tuple[Figure, np.ndarray]:
    """Plot mean, sample spread, and seeded observations for scalar metrics.

    Parameters
    ----------
    table : object
        pandas DataFrame with one row per method and seed.
    metrics : sequence of str
        Numeric columns to show as small-multiple bar charts.
    method_column : str, default="method"
        Method-name column.
    seed_column : str, default="seed"
        Seed column used only to establish repeated observations.
    labels : mapping, optional
        Axis label overrides keyed by metric name.
    colors : mapping, default=METHOD_COLORS
        Stable method-color mapping.
    orientation : {"vertical", "horizontal"}, default="vertical"
        Bar direction. Horizontal bars are compact when method names are long.

    Returns
    -------
    figure, axes : tuple
        Figure and one-dimensional axes array.
    """
    del seed_column
    if not metrics:
        raise ValueError("metrics must not be empty")
    if orientation not in {"vertical", "horizontal"}:
        raise ValueError("orientation must be 'vertical' or 'horizontal'")
    methods = list(dict.fromkeys(table[method_column].tolist()))
    figure, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(3.1 * len(metrics), 2.7),
        squeeze=False,
        constrained_layout=True,
    )
    axes_1d = axes.ravel()
    rng = np.random.default_rng(0)
    for axis, metric in zip(axes_1d, metrics):
        groups = [np.asarray(table.loc[table[method_column] == method, metric], dtype=float) for method in methods]
        means = np.asarray([values.mean() for values in groups])
        errors = np.asarray([values.std(ddof=1) if len(values) > 1 else 0.0 for values in groups])
        positions = np.arange(len(methods))
        bar_colors = [colors.get(method, "#7A7A7A") for method in methods]
        if orientation == "horizontal":
            axis.barh(
                positions,
                means,
                xerr=errors,
                color=bar_colors,
                edgecolor="#333333",
                linewidth=0.5,
                capsize=2.5,
            )
            for position, values in zip(positions, groups):
                jitter = rng.uniform(-0.08, 0.08, size=len(values))
                axis.scatter(
                    values,
                    position + jitter,
                    s=10,
                    facecolors="white",
                    edgecolors="#222222",
                    linewidths=0.5,
                    zorder=3,
                )
            axis.set_yticks(positions)
            axis.set_yticklabels(methods)
            axis.invert_yaxis()
            axis.set_xlabel((labels or {}).get(metric, metric))
            axis.set_xlim(left=0.0)
            axis.grid(axis="x", color="#D9D9D9", linewidth=0.6)
        else:
            axis.bar(
                positions,
                means,
                yerr=errors,
                color=bar_colors,
                edgecolor="#333333",
                linewidth=0.5,
                capsize=2.5,
            )
            for position, values in zip(positions, groups):
                jitter = rng.uniform(-0.08, 0.08, size=len(values))
                axis.scatter(
                    position + jitter,
                    values,
                    s=10,
                    facecolors="white",
                    edgecolors="#222222",
                    linewidths=0.5,
                    zorder=3,
                )
            axis.set_xticks(positions)
            axis.set_xticklabels(methods, rotation=35, ha="right")
            axis.set_ylabel((labels or {}).get(metric, metric))
            axis.set_ylim(bottom=0.0)
            axis.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    return figure, axes_1d


def plot_basis_comparison(
    components: Mapping[str, np.ndarray],
    *,
    shape: Optional[tuple[int, ...]] = None,
    x: Optional[np.ndarray] = None,
    x_label: str = "feature",
    order: Optional[Mapping[str, Sequence[int]]] = None,
    annotations: Optional[Mapping[str, Sequence[str]]] = None,
    cmap: str = "gray_r",
) -> tuple[Figure, np.ndarray]:
    """Plot comparable basis rows using one method per figure row.

    Parameters
    ----------
    components : mapping of str to np.ndarray
        Method names mapped to component-by-feature matrices. All ranks and
        feature counts must match.
    shape : tuple of int, optional
        Image shape. Omit for one-dimensional line plots.
    x : np.ndarray, optional
        Horizontal coordinates for line plots.
    x_label : str, default="feature"
        Horizontal-axis label for line plots.
    order : mapping, optional
        Per-method component ordering.
    annotations : mapping, optional
        Per-method short component annotations, indexed before reordering.
    cmap : str, default="gray_r"
        Image colour map.

    Returns
    -------
    figure, axes : tuple
        Figure and two-dimensional axes array.
    """
    if not components:
        raise ValueError("components must not be empty")
    arrays = {name: np.asarray(value, dtype=float) for name, value in components.items()}
    shapes = {value.shape for value in arrays.values()}
    if len(shapes) != 1 or next(iter(shapes)).__len__() != 2:
        raise ValueError("all component arrays must have the same two-dimensional shape")
    n_components, n_features = next(iter(shapes))
    if shape is not None and int(np.prod(shape)) != n_features:
        raise ValueError("shape does not match the component feature count")
    figure, axes = plt.subplots(
        len(arrays),
        n_components,
        figsize=(2.2 * n_components, (1.75 if shape else 1.65) * len(arrays)),
        squeeze=False,
        sharex=shape is None,
        sharey=shape is None,
        constrained_layout=True,
    )
    horizontal = np.arange(n_features) if x is None else np.asarray(x)
    for row_index, (method, values) in enumerate(arrays.items()):
        indices = list(range(n_components)) if order is None else list(order.get(method, range(n_components)))
        if sorted(indices) != list(range(n_components)):
            raise ValueError(f"order for {method!r} is not a permutation")
        for column_index, component_index in enumerate(indices):
            axis = axes[row_index, column_index]
            row = values[component_index]
            if shape is None:
                axis.plot(horizontal, row, color=METHOD_COLORS.get(method, "#333333"), linewidth=1.35)
                if row_index == len(arrays) - 1:
                    axis.set_xlabel(x_label)
            else:
                axis.imshow(row.reshape(shape), cmap=cmap, vmin=0.0, vmax=max(1.0, float(values.max())))
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_visible(False)
            title = f"C{column_index + 1}"
            if annotations is not None and method in annotations:
                title += f"\n{annotations[method][component_index]}"
            axis.set_title(title)
            if column_index == 0:
                axis.set_ylabel(method)
    return figure, axes


def plot_graph_basis_comparison(
    components: Mapping[str, np.ndarray],
    edges: Sequence[tuple[int, int]],
    *,
    positions: Optional[Mapping[int, tuple[float, float]]] = None,
    node_colors: Optional[Sequence[str]] = None,
    node_labels: bool = False,
    edge_quantile: float = 0.0,
    order: Optional[Mapping[str, Sequence[int]]] = None,
) -> tuple[Figure, np.ndarray]:
    """Plot edge-valued bases with a common graph layout and weight scale.

    Parameters
    ----------
    components : mapping of str to np.ndarray
        Method names mapped to component-by-edge matrices.
    edges : sequence of tuple of int
        Undirected edge order matching the feature axis.
    positions : mapping, optional
        Shared node coordinates. A deterministic spring layout is the default.
    node_colors : sequence of str, optional
        Per-node colors, for example withheld class labels.
    node_labels : bool, default=False
        Draw node identifiers. Useful for small synthetic graphs, but normally
        disabled for dense real-world graphs.
    edge_quantile : float, default=0
        Per-component positive-weight quantile below which edges are hidden.
    order : mapping, optional
        Per-method component ordering.

    Returns
    -------
    figure, axes : tuple
        Figure and two-dimensional axes array.
    """
    if not 0.0 <= edge_quantile < 1.0:
        raise ValueError("edge_quantile must lie in [0, 1)")
    arrays = {name: np.asarray(value, dtype=float) for name, value in components.items()}
    if not arrays:
        raise ValueError("components must not be empty")
    shapes = {value.shape for value in arrays.values()}
    if len(shapes) != 1:
        raise ValueError("all component arrays must have the same shape")
    n_components, n_edges = next(iter(shapes))
    if n_edges != len(edges):
        raise ValueError("edge count does not match the component feature count")
    graph = nx.Graph()
    graph.add_edges_from(edges)
    layout = dict(positions) if positions is not None else nx.spring_layout(graph, seed=0)
    colors = list(node_colors) if node_colors is not None else ["#D9DEE5"] * graph.number_of_nodes()
    if len(colors) != graph.number_of_nodes():
        raise ValueError("node_colors must provide one color per graph node")
    figure, axes = plt.subplots(
        len(arrays),
        n_components,
        figsize=(2.6 * n_components, 2.35 * len(arrays)),
        squeeze=False,
        constrained_layout=True,
    )
    for row_index, (method, values) in enumerate(arrays.items()):
        indices = list(range(n_components)) if order is None else list(order.get(method, range(n_components)))
        if sorted(indices) != list(range(n_components)):
            raise ValueError(f"order for {method!r} is not a permutation")
        for column_index, component_index in enumerate(indices):
            axis = axes[row_index, column_index]
            weights = values[component_index]
            positive = weights[weights > 0]
            threshold = np.quantile(positive, edge_quantile) if positive.size else np.inf
            selected = [index for index, weight in enumerate(weights) if weight >= threshold and weight > 0]
            nx.draw_networkx_nodes(
                graph,
                layout,
                node_color=colors,
                edgecolors="#30343B",
                linewidths=0.45,
                node_size=60,
                ax=axis,
            )
            if node_labels:
                nx.draw_networkx_labels(
                    graph,
                    layout,
                    ax=axis,
                    font_size=6,
                    font_color="#20242A",
                )
            if selected:
                selected_edges = [edges[index] for index in selected]
                selected_weights = weights[selected]
                nx.draw_networkx_edges(
                    graph,
                    layout,
                    edgelist=selected_edges,
                    edge_color=selected_weights,
                    edge_cmap=plt.cm.cividis,
                    edge_vmin=0.0,
                    edge_vmax=1.0,
                    width=0.4 + 2.4 * selected_weights,
                    alpha=0.9,
                    ax=axis,
                )
            axis.set_title(f"C{column_index + 1}")
            axis.set_axis_off()
            if column_index == 0:
                axis.text(
                    -0.05,
                    0.5,
                    method,
                    rotation=90,
                    va="center",
                    ha="right",
                    transform=axis.transAxes,
                )
    return figure, axes


__all__ = [
    "METHOD_COLORS",
    "benchmark_frame",
    "configure_publication_style",
    "plot_basis_comparison",
    "plot_graph_basis_comparison",
    "plot_metric_comparison",
    "representative_factorization",
    "save_figure",
    "save_table",
    "summarize_metrics",
]
