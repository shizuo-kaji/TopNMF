"""Tests for notebook reporting helpers."""

from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from TopNMF.reporting import (
    benchmark_frame,
    plot_basis_comparison,
    plot_graph_basis_comparison,
    plot_metric_comparison,
    save_figure,
    save_table,
    summarize_metrics,
)
from TopNMF import BenchmarkSuite, SklearnNMFAdapter
from TopNMF.visualization import FitMonitor


def test_save_figure_and_table(tmp_path: Path) -> None:
    figure, axis = plt.subplots()
    axis.plot([0, 1], [0, 1])
    figure_paths = save_figure(figure, tmp_path / "figure")
    table_paths = save_table(pd.DataFrame({"value": [1.0]}), tmp_path / "metrics")
    plt.close(figure)

    assert all(path.exists() for path in [*figure_paths, *table_paths])


def test_comparison_plots_have_expected_shape() -> None:
    table = pd.DataFrame(
        {
            "method": ["NMF", "NMF", "Top-NMF", "Top-NMF"],
            "seed": [0, 1, 0, 1],
            "rmse": [0.2, 0.3, 0.1, 0.15],
        }
    )
    metric_figure, metric_axes = plot_metric_comparison(table, ["rmse"])
    horizontal_figure, horizontal_axes = plot_metric_comparison(
        table,
        ["rmse"],
        orientation="horizontal",
    )
    basis_figure, basis_axes = plot_basis_comparison(
        {"NMF": np.ones((2, 4)), "Top-NMF": np.eye(2, 4)}
    )
    plt.close(metric_figure)
    plt.close(horizontal_figure)
    plt.close(basis_figure)

    assert metric_axes.shape == (1,)
    assert horizontal_axes[0].get_xlabel() == "rmse"
    assert basis_axes.shape == (2, 2)


def test_graph_basis_comparison_uses_shared_shape() -> None:
    figure, axes = plot_graph_basis_comparison(
        {"NMF": np.ones((2, 3)), "Top-NMF": np.eye(2, 3)},
        [(0, 1), (1, 2), (0, 2)],
        node_labels=True,
    )
    plt.close(figure)

    assert axes.shape == (2, 2)
    assert len(axes[0, 0].texts) >= 3


def test_benchmark_tables_keep_seed_level_and_summary_rows() -> None:
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    results = BenchmarkSuite(
        [SklearnNMFAdapter(n_components=2, max_iter=100, name="NMF")],
        seeds=[0, 1],
    ).run_detailed(matrix)

    raw = benchmark_frame(results)
    summary = summarize_metrics(raw, ["rmse"])

    assert raw.shape[0] == 2
    assert summary.loc[0, "n"] == 2
    assert {"rmse mean", "rmse std"}.issubset(summary.columns)


def test_disabled_fit_monitor_is_a_no_op() -> None:
    monitor = FitMonitor(enabled=False, interval=1)

    monitor(0, object(), {})  # type: ignore[arg-type]

    assert monitor.figure is None


def test_enabled_fit_monitor_updates_notebook_output(monkeypatch: object) -> None:
    import importlib.util
    import sys
    from types import ModuleType

    plt.switch_backend("Agg")
    displayed: list[object] = []
    if importlib.util.find_spec("IPython") is None:
        ipython_mod = ModuleType("IPython")
        ipython_mod.version_info = (8, 25, 0)  # type: ignore[attr-defined]
        display_mod = ModuleType("IPython.display")
        display_mod.clear_output = lambda **_: None  # type: ignore[attr-defined]
        display_mod.display = displayed.append  # type: ignore[attr-defined]
        ipython_mod.display = display_mod  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "IPython", ipython_mod)  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "IPython.display", display_mod)  # type: ignore[attr-defined]
    else:
        monkeypatch.setattr("IPython.display.clear_output", lambda **_: None)  # type: ignore[attr-defined]
        monkeypatch.setattr("IPython.display.display", displayed.append)  # type: ignore[attr-defined]
    model = SimpleNamespace(
        history_={"objective": [1.0]},
        current_components_=np.eye(2),
    )
    monitor = FitMonitor(enabled=True, interval=1, columns=2)

    monitor(0, model, {})  # type: ignore[arg-type]

    assert monitor.figure is not None
    assert len(displayed) == 2
    plt.close(monitor.figure)
