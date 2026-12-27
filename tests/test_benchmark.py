"""Tests for the cross-implementation comparison harness."""

from __future__ import annotations

import numpy as np
import pytest

from TopNMF import (
    BenchmarkSuite,
    CallableAdapter,
    FixedBasisAdapter,
    L1Regularizer,
    LeidenAdapter,
    OptimizationConfig,
    SklearnNMFAdapter,
    TopNMFAdapter,
    TopologicalNMF,
    edge_line_graph_adjacency,
    parameter_grid,
)


def test_benchmark_runs_common_metrics_for_multiple_implementations() -> None:
    matrix = np.array(
        [[1.0, 0.8, 0.1], [0.8, 0.7, 0.2], [0.1, 0.2, 1.0], [0.2, 0.1, 0.8]]
    )
    methods = [
        SklearnNMFAdapter(n_components=2, max_iter=200, name="standard"),
        TopNMFAdapter(
            lambda seed: TopologicalNMF(
                2,
                optimization=OptimizationConfig(max_iter=20, patience=0),
                random_state=seed,
            ),
            name="topological",
        ),
    ]
    records = BenchmarkSuite(methods, seeds=[3, 7]).run(matrix)

    assert len(records) == 4
    assert {record.method for record in records} == {"standard", "topological"}
    assert all(record.status == "ok" for record in records)
    assert all(set(record.metrics) >= {"rmse", "relative_error", "component_sparsity"} for record in records)
    summary = BenchmarkSuite.summarize(records)
    assert len(summary) == 2
    assert all(row["n_success"] == 2 for row in summary)


def test_benchmark_run_detailed_retains_evaluated_factors() -> None:
    matrix = np.array([[1.0, 0.5, 0.0], [0.0, 0.5, 1.0], [1.0, 1.0, 0.0]])
    suite = BenchmarkSuite(
        [SklearnNMFAdapter(n_components=2, max_iter=100, name="NMF")],
        seeds=[3],
    )

    results = suite.run_detailed(matrix)

    assert results[0].record.status == "ok"
    assert results[0].factorization is not None
    assert results[0].factorization.components.shape == (2, 3)
    assert np.allclose(results[0].factorization.components.max(axis=1), 1.0)


def test_topnmf_adapter_forwards_seeded_callback() -> None:
    matrix = np.array([[1.0, 0.5], [0.5, 1.0]])
    observed: list[tuple[int, int]] = []

    def callback_factory(seed: int):
        def callback(iteration: int, model: TopologicalNMF, metrics: dict[str, float]) -> None:
            del model, metrics
            observed.append((seed, iteration))

        return callback

    adapter = TopNMFAdapter(
        lambda seed: TopologicalNMF(
            2,
            optimization=OptimizationConfig(max_iter=3, patience=0),
            random_state=seed,
        ),
        callback_factory=callback_factory,
    )

    adapter.fit(matrix, random_state=7)

    assert observed == [(7, 0), (7, 1), (7, 2)]


def test_nnls_benchmark_retains_selected_training_objective() -> None:
    train = np.array([[1.0, 0.2], [0.3, 0.8]])

    def model(seed: int) -> TopologicalNMF:
        return TopologicalNMF(
            1, random_state=seed, regularizers=[L1Regularizer(weight=0.2, name="l1")],
            optimization=OptimizationConfig(init="random", max_iter=5, learning_rate=2, keep_best=True),
        )

    fitted = model(7).fit(train)
    result, = BenchmarkSuite([TopNMFAdapter(model)], seeds=[7]).run_detailed(
        train, evaluation_matrix=np.zeros((1, 2)),
    )
    metadata = result.factorization.metadata
    assert result.record.metrics["rmse"] == 0.0
    assert metadata["training_rmse"] == pytest.approx(fitted.reconstruction_err_)
    assert metadata["selected_iteration"] == fitted.selected_iteration_
    assert metadata["fit_metrics"] == {
        key: values[fitted.selected_iteration_] for key, values in fitted.history_.items()
    }


def test_callable_adapter_supports_notebook_specific_baselines() -> None:
    matrix = np.eye(2)

    def exact(data: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        del seed
        return data.copy(), np.eye(data.shape[1])

    records = BenchmarkSuite([CallableAdapter("exact", exact)]).run(matrix)
    assert records[0].metrics["rmse"] == 0.0
    assert records[0].as_dict()["method"] == "exact"


def test_held_out_evaluation_refits_coefficients() -> None:
    train = np.eye(2)
    held_out = np.array([[2.0, 3.0]])
    method = CallableAdapter("exact basis", lambda data, seed: (data, np.eye(2)))
    record = BenchmarkSuite([method], refit_coefficients=False).run(
        train,
        evaluation_matrix=held_out,
    )[0]
    assert record.metrics["rmse"] == 0.0


def test_parameter_grid_is_deterministic() -> None:
    adapters = parameter_grid(
        lambda values: SklearnNMFAdapter(
            n_components=2,
            alpha_components=values["alpha"],
            l1_ratio=values["l1_ratio"],
            name=f"{values['alpha']}-{values['l1_ratio']}",
        ),
        {"alpha": [0.0, 0.1], "l1_ratio": [0.0, 1.0]},
    )
    assert [adapter.name for adapter in adapters] == ["0.0-0.0", "0.0-1.0", "0.1-0.0", "0.1-1.0"]


def test_edge_line_graph_adjacency_connects_shared_endpoints_once() -> None:
    adjacency = edge_line_graph_adjacency([(0, 1), (1, 2), (0, 2), (2, 3)]).toarray()

    expected = np.array(
        [
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0, 0.0],
        ]
    )
    assert np.array_equal(adjacency, expected)


def test_leiden_adapter_returns_edge_clique_basis_when_installed() -> None:
    pytest = __import__("pytest")
    pytest.importorskip("igraph")
    pytest.importorskip("leidenalg")
    edges = [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)]
    matrix = np.array([[2, 2, 2, 0, 0, 0], [0, 0, 0, 3, 3, 3]], dtype=float)

    result = LeidenAdapter(edges, n_nodes=5, resolution=1.0).fit(matrix, 3)

    assert result.components.shape[1] == len(edges)
    assert result.metadata["n_communities"] >= 1
    assert np.all((result.components == 0) | (result.components == 1))


def test_fixed_basis_adapter_reports_a_reference_basis() -> None:
    """A known basis is scored through the same NNLS-refit pipeline as a fit."""
    rng = np.random.default_rng(0)
    basis = np.abs(rng.normal(size=(2, 5)))
    coefficients = np.abs(rng.normal(size=(6, 2)))
    matrix = coefficients @ basis

    adapter = FixedBasisAdapter(basis, name="Ground truth")
    factorization = adapter.fit(matrix, random_state=7)

    assert adapter.name == "Ground truth"
    np.testing.assert_allclose(factorization.components, basis)
    # The basis spans the data exactly, so the refit must reconstruct it.
    np.testing.assert_allclose(
        factorization.coefficients @ factorization.components, matrix, atol=1e-8
    )
    assert factorization.n_iter == 0

    with pytest.raises(ValueError, match="one column per feature"):
        FixedBasisAdapter(basis).fit(matrix[:, :4], random_state=0)


def test_fixed_basis_adapter_runs_inside_a_suite() -> None:
    rng = np.random.default_rng(1)
    basis = np.abs(rng.normal(size=(2, 4)))
    matrix = np.abs(rng.normal(size=(5, 2))) @ basis
    suite = BenchmarkSuite(
        [FixedBasisAdapter(basis), SklearnNMFAdapter(2, name="NMF")],
        seeds=(0,),
    )
    records = {result.record.method: result.record for result in suite.run_detailed(matrix)}
    assert set(records) == {"Ground truth", "NMF"}
    assert all(record.status == "ok" for record in records.values())
    assert records["Ground truth"].metrics["rmse"] == pytest.approx(0.0, abs=1e-8)
