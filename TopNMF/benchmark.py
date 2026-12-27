"""Fair, repeatable comparison harness for regularized NMF implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, product
from time import perf_counter
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

import numpy as np
from scipy import sparse
from sklearn.decomposition import NMF

from .evaluation import evaluate_basis, normalize_rows, solve_coefficients_nnls
from .model import ProgressCallback, TopologicalNMF


class OptionalDependencyUnavailable(ImportError):
    """Raised when an optional benchmark backend is not installed."""


@dataclass(frozen=True)
class Factorization:
    """Common result orientation used by every comparison adapter."""

    coefficients: np.ndarray
    components: np.ndarray
    n_iter: Optional[int] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


class NMFAdapter(Protocol):
    """Protocol implemented by benchmark method adapters."""

    name: str

    def fit(self, matrix: np.ndarray, random_state: int) -> Factorization:
        """Fit one seeded factorisation."""


@dataclass(frozen=True)
class TopNMFAdapter:
    """Adapter for a factory returning a fresh :class:`TopologicalNMF`."""

    factory: Callable[[int], TopologicalNMF]
    name: str = "TopNMF"
    callback_factory: Optional[Callable[[int], Optional[ProgressCallback]]] = None

    def fit(self, matrix: np.ndarray, random_state: int) -> Factorization:
        """Fit a fresh TopNMF estimator.

        Parameters
        ----------
        matrix : np.ndarray
            Non-negative data matrix.
        random_state : int
            Repetition seed passed to the factory.

        Returns
        -------
        Factorization
            Common-orientation factors. Metadata retains ``training_rmse``,
            ``selected_iteration`` and the corresponding ``fit_metrics``
            (objective, reconstruction and unweighted penalties) before any
            benchmark rescaling or coefficient refit.
        """
        model = self.factory(random_state)
        callback = (
            None
            if self.callback_factory is None
            else self.callback_factory(random_state)
        )
        coefficients = model.fit_transform(matrix, callback=callback)
        selected = model.selected_iteration_
        assert selected is not None
        return Factorization(
            coefficients=coefficients,
            components=model.get_components(),
            n_iter=model.n_iter_,
            metadata={
                "selected_iteration": selected,
                "training_rmse": model.reconstruction_err_,
                "fit_metrics": {key: values[selected] for key, values in model.history_.items()},
            },
        )


@dataclass(frozen=True)
class SklearnNMFAdapter:
    """Adapter for scikit-learn NMF, including elastic-net regularization.

    Setting ``alpha_components > 0, l1_ratio=1`` gives the sparse-NMF
    baseline repeatedly implemented in the notebooks. Nonzero
    ``alpha_coefficients`` regularizes the loading matrix as well.
    """

    n_components: int
    alpha_components: float = 0.0
    alpha_coefficients: float = 0.0
    l1_ratio: float = 0.0
    solver: str = "cd"
    beta_loss: str = "frobenius"
    init: str = "nndsvda"
    max_iter: int = 2000
    tolerance: float = 1e-5
    name: str = "scikit-learn NMF"

    def fit(self, matrix: np.ndarray, random_state: int) -> Factorization:
        """Fit scikit-learn NMF.

        Parameters
        ----------
        matrix : np.ndarray
            Non-negative data matrix.
        random_state : int
            Estimator seed.

        Returns
        -------
        Factorization
            Common-orientation factors.
        """
        model = NMF(
            n_components=self.n_components,
            init=self.init,
            solver=self.solver,
            beta_loss=self.beta_loss,
            alpha_W=self.alpha_coefficients,
            alpha_H=self.alpha_components,
            l1_ratio=self.l1_ratio,
            max_iter=self.max_iter,
            tol=self.tolerance,
            random_state=random_state,
        )
        coefficients = model.fit_transform(np.asarray(matrix, dtype=float))
        return Factorization(
            coefficients=np.asarray(coefficients),
            components=np.asarray(model.components_),
            n_iter=int(model.n_iter_),
        )


@dataclass(frozen=True)
class NimfaAdapter:
    """Generic adapter for major single-matrix methods in Nimfa.

    Supported method names are ``lsnmf``, ``snmf``, ``nsnmf`` and ``bmf``.
    Method-specific keyword arguments are forwarded unchanged.
    """

    method: str
    n_components: int
    max_iter: int = 200
    options: Mapping[str, Any] = field(default_factory=dict)
    name: Optional[str] = None

    @property
    def display_name(self) -> str:
        """Return a stable display name.

        Returns
        -------
        str
            Explicit name or a Nimfa-derived default.
        """
        return self.name or f"Nimfa {self.method.upper()}"

    def fit(self, matrix: np.ndarray, random_state: int) -> Factorization:
        """Fit the requested Nimfa method.

        Parameters
        ----------
        matrix : np.ndarray
            Non-negative data matrix.
        random_state : int
            Local seed restored after the Nimfa call.

        Returns
        -------
        Factorization
            Common-orientation factors.
        """
        try:
            import nimfa
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise OptionalDependencyUnavailable("install the 'comparison' extra for Nimfa") from exc
        methods = {
            "lsnmf": nimfa.Lsnmf,
            "snmf": nimfa.Snmf,
            "nsnmf": nimfa.Nsnmf,
            "bmf": nimfa.Bmf,
        }
        key = self.method.lower()
        if key not in methods:
            raise ValueError(f"unsupported Nimfa method {self.method!r}; choose from {sorted(methods)}")
        state = np.random.get_state()
        try:
            np.random.seed(random_state)
            model = methods[key](
                V=np.asarray(matrix, dtype=float),
                rank=self.n_components,
                max_iter=self.max_iter,
                **dict(self.options),
            )
            fitted = model()
        finally:
            np.random.set_state(state)
        return Factorization(
            coefficients=np.asarray(fitted.basis(), dtype=float),
            components=np.asarray(fitted.coef(), dtype=float),
            n_iter=int(getattr(fitted.fit, "n_iter", self.max_iter)),
        )


def edge_line_graph_adjacency(edges: Sequence[tuple[int, int]]) -> sparse.csr_matrix:
    """Build the feature graph used by network-regularized edge NMF.

    Parameters
    ----------
    edges : sequence of tuple of int
        Original graph edges. Two features are adjacent when their edges share
        a vertex.

    Returns
    -------
    scipy.sparse.csr_matrix
        Symmetric binary line-graph adjacency.
    """
    incident: dict[int, list[int]] = {}
    for edge_index, (left_vertex, right_vertex) in enumerate(edges):
        incident.setdefault(left_vertex, []).append(edge_index)
        incident.setdefault(right_vertex, []).append(edge_index)
    adjacent_pairs = {
        pair
        for edge_indices in incident.values()
        for pair in combinations(sorted(set(edge_indices)), 2)
    }
    rows: list[int] = []
    columns: list[int] = []
    for left, right in sorted(adjacent_pairs):
        rows.extend((left, right))
        columns.extend((right, left))
    values = np.ones(len(rows), dtype=float)
    return sparse.csr_matrix((values, (rows, columns)), shape=(len(edges), len(edges)))


@dataclass(frozen=True)
class NimfaNetworkAdapter:
    """Nimfa SNMNMF adapter for graph-edge features."""

    edges: Sequence[tuple[int, int]]
    n_components: int
    gamma: float = 0.02
    sparsity_weight: float = 0.02
    max_iter: int = 200
    name: str = "Nimfa SNMNMF"

    def fit(self, matrix: np.ndarray, random_state: int) -> Factorization:
        """Fit network-regularized NMF using a line-graph prior.

        Parameters
        ----------
        matrix : np.ndarray
            Sample-by-edge matrix.
        random_state : int
            Local seed restored after the Nimfa call.

        Returns
        -------
        Factorization
            Common-orientation factors from the first view.
        """
        try:
            import nimfa
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise OptionalDependencyUnavailable("install the 'comparison' extra for Nimfa") from exc
        data = np.asarray(matrix, dtype=float)
        adjacency = edge_line_graph_adjacency(self.edges)
        identity = sparse.eye(data.shape[1], format="csr")
        state = np.random.get_state()
        try:
            np.random.seed(random_state)
            fitted = nimfa.Snmnmf(
                V=data,
                V1=data,
                rank=self.n_components,
                max_iter=self.max_iter,
                seed="random_c",
                A=adjacency,
                B=identity,
                gamma=self.gamma,
                gamma_1=self.gamma,
                lamb=self.sparsity_weight,
                lamb_1=self.sparsity_weight,
            )()
        finally:
            np.random.set_state(state)
        try:
            components = np.asarray(fitted.coef(idx="coef1"), dtype=float)
        except (AttributeError, TypeError):
            components = np.asarray(fitted.coef(), dtype=float)
        if components.shape[0] != self.n_components and components.shape[1] == self.n_components:
            components = components.T
        coefficients = np.asarray(fitted.basis(), dtype=float)
        return Factorization(coefficients=coefficients, components=components, n_iter=self.max_iter)


@dataclass(frozen=True)
class LeidenAdapter:
    """Leiden hard-community baseline converted to an edge-clique basis.

    The method fits one partition to the aggregate training graph. Each
    non-singleton community becomes a binary clique basis row, after which
    sample coefficients are estimated with the same NNLS solver used for NMF
    bases. Native partition quality is retained separately in ``metadata``.
    """

    edges: Sequence[tuple[int, int]]
    n_nodes: int
    resolution: float = 1.0
    name: str = "Leiden"

    def fit(self, matrix: np.ndarray, random_state: int) -> Factorization:
        """Fit Leiden on the aggregate weighted graph.

        Parameters
        ----------
        matrix : np.ndarray
            Training time-bin by edge matrix.
        random_state : int
            Leiden seed.

        Returns
        -------
        Factorization
            NNLS coefficients and converted binary edge-clique components.
        """
        try:
            import igraph as ig
            import leidenalg
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise OptionalDependencyUnavailable(
                "install the 'graph-comparison' extra for Leiden"
            ) from exc
        data = np.asarray(matrix, dtype=float)
        if data.ndim != 2 or data.shape[1] != len(self.edges):
            raise ValueError("matrix must have one column per declared edge")
        aggregate = data.sum(axis=0)
        retained = np.flatnonzero(aggregate > 0)
        graph = ig.Graph(
            n=self.n_nodes,
            edges=[self.edges[index] for index in retained],
            directed=False,
        )
        graph.es["weight"] = aggregate[retained].tolist()
        partition = leidenalg.find_partition(
            graph,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=self.resolution,
            seed=random_state,
        )
        communities = [tuple(community) for community in partition if len(community) >= 2]
        if not communities:
            raise ValueError("Leiden produced no non-singleton communities")
        components = np.zeros((len(communities), len(self.edges)), dtype=float)
        memberships = [set(community) for community in communities]
        for component_index, members in enumerate(memberships):
            components[component_index] = [
                float(left in members and right in members)
                for left, right in self.edges
            ]
        coefficients = solve_coefficients_nnls(data, components)
        return Factorization(
            coefficients=coefficients,
            components=components,
            metadata={
                "resolution": self.resolution,
                "n_communities": len(communities),
                "partition_quality": float(partition.quality()),
            },
        )


@dataclass(frozen=True)
class FixedBasisAdapter:
    """Report a known basis through the ordinary evaluation pipeline.

    Nothing is fitted. The point is to put a reference basis -- typically the
    generating atoms of a synthetic study -- through exactly the same
    maximum-normalisation, NNLS coefficient refit, and metric code as the
    learned bases, so that its reconstruction error is directly comparable.
    That reference matters whenever the data are not an exact non-negative
    combination of the atoms, for instance after clipping or with additive
    noise: a method scoring *below* it is fitting what the generative model
    does not contain.

    Parameters
    ----------
    basis : np.ndarray
        Component-by-feature reference basis.
    name : str, default="Ground truth"
        Label used in tables and figures.
    """

    basis: np.ndarray
    name: str = "Ground truth"

    def fit(self, matrix: np.ndarray, random_state: int) -> Factorization:
        """Return the reference basis with NNLS coefficients.

        Parameters
        ----------
        matrix : np.ndarray
            Data matrix.
        random_state : int
            Ignored; the reference does not depend on a seed.

        Returns
        -------
        Factorization
            The reference basis and its non-negative least-squares fit.
        """
        del random_state
        components = np.asarray(self.basis, dtype=float)
        data = np.asarray(matrix, dtype=float)
        if components.ndim != 2 or components.shape[1] != data.shape[1]:
            raise ValueError("reference basis must have one column per feature")
        return Factorization(
            coefficients=solve_coefficients_nnls(data, components),
            components=components,
            n_iter=0,
        )


@dataclass(frozen=True)
class CallableAdapter:
    """Adapt an arbitrary seeded factorisation callable."""

    name: str
    function: Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]]

    def fit(self, matrix: np.ndarray, random_state: int) -> Factorization:
        """Call the user function and standardize its result.

        Parameters
        ----------
        matrix : np.ndarray
            Data matrix.
        random_state : int
            Repetition seed.

        Returns
        -------
        Factorization
            Common-orientation factors.
        """
        coefficients, components = self.function(matrix, random_state)
        return Factorization(np.asarray(coefficients), np.asarray(components))


@dataclass(frozen=True)
class BenchmarkRecord:
    """One method/seed benchmark outcome."""

    method: str
    seed: int
    status: str
    elapsed_seconds: float
    metrics: Mapping[str, float] = field(default_factory=dict)
    n_iter: Optional[int] = None
    message: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        """Flatten the record for DataFrame or CSV construction.

        Returns
        -------
        dict
            Scalar record fields and metrics.
        """
        return {
            "method": self.method,
            "seed": self.seed,
            "status": self.status,
            "elapsed_seconds": self.elapsed_seconds,
            "n_iter": self.n_iter,
            "message": self.message,
            **dict(self.metrics),
        }


@dataclass(frozen=True)
class BenchmarkResult:
    """One benchmark record together with its evaluated factorisation.

    Parameters
    ----------
    record : BenchmarkRecord
        Status, timing, and scalar metrics.
    factorization : Factorization, optional
        Row-normalized basis and evaluation coefficients. It is absent when an
        optional implementation is skipped.
    """

    record: BenchmarkRecord
    factorization: Optional[Factorization]


class BenchmarkSuite:
    """Run methods with common seeds, factor orientation, and metrics."""

    def __init__(
        self,
        methods: Sequence[NMFAdapter],
        *,
        seeds: Sequence[int] = (0,),
        refit_coefficients: bool = True,
        metrics: Optional[Mapping[str, Callable[[np.ndarray, Factorization], float]]] = None,
    ) -> None:
        if not methods:
            raise ValueError("at least one benchmark method is required")
        if not seeds:
            raise ValueError("at least one random seed is required")
        self.methods = tuple(methods)
        self.seeds = tuple(int(seed) for seed in seeds)
        method_names = [self._method_name(method) for method in self.methods]
        if len(method_names) != len(set(method_names)):
            raise ValueError("benchmark method names must be unique")
        if len(self.seeds) != len(set(self.seeds)):
            raise ValueError("benchmark seeds must be unique")
        self.refit_coefficients = refit_coefficients
        self.metrics = dict(metrics or {})
        reserved = {"rmse", "relative_error", "component_sparsity", "coefficient_sparsity"}
        if reserved.intersection(self.metrics):
            raise ValueError("custom metric names must not replace built-in metrics")

    @staticmethod
    def _method_name(method: NMFAdapter) -> str:
        name = getattr(method, "display_name", None)
        return str(name if name is not None else method.name)

    def run(
        self,
        matrix: np.ndarray,
        *,
        evaluation_matrix: Optional[np.ndarray] = None,
    ) -> list[BenchmarkRecord]:
        """Fit all method/seed pairs and collect comparable results.

        Parameters
        ----------
        matrix : np.ndarray
            Non-negative sample-by-feature data matrix.
        evaluation_matrix : np.ndarray, optional
            Held-out matrix scored with NNLS coefficients under each learned
            basis. When omitted, training data are scored.

        Returns
        -------
        list of BenchmarkRecord
            Successful and explicitly skipped outcomes. Numerical errors from
            installed implementations propagate instead of being hidden.
        """
        return [result.record for result in self.run_detailed(matrix, evaluation_matrix=evaluation_matrix)]

    def run_detailed(
        self,
        matrix: np.ndarray,
        *,
        evaluation_matrix: Optional[np.ndarray] = None,
    ) -> list[BenchmarkResult]:
        """Fit methods and retain evaluated factors for diagnostics and plots.

        Parameters
        ----------
        matrix : np.ndarray
            Non-negative sample-by-feature training matrix.
        evaluation_matrix : np.ndarray, optional
            Held-out matrix evaluated using NNLS coefficients.

        Returns
        -------
        list of BenchmarkResult
            Records paired with comparable, row-normalized factorizations.
        """
        data = np.asarray(matrix, dtype=float)
        if data.ndim != 2 or np.any(data < 0) or not np.isfinite(data).all():
            raise ValueError("matrix must be a finite non-negative 2-D array")
        evaluation = data if evaluation_matrix is None else np.asarray(evaluation_matrix, dtype=float)
        if (
            evaluation.ndim != 2
            or evaluation.shape[1] != data.shape[1]
            or np.any(evaluation < 0)
            or not np.isfinite(evaluation).all()
        ):
            raise ValueError("evaluation_matrix must be finite, non-negative, and feature-compatible")
        results: list[BenchmarkResult] = []
        for method in self.methods:
            for seed in self.seeds:
                started = perf_counter()
                try:
                    factorization = method.fit(data, seed)
                except OptionalDependencyUnavailable as exc:
                    results.append(
                        BenchmarkResult(BenchmarkRecord(
                            method=self._method_name(method),
                            seed=seed,
                            status="skipped",
                            elapsed_seconds=perf_counter() - started,
                            message=str(exc),
                        ), None)
                    )
                    continue
                elapsed = perf_counter() - started
                if self.refit_coefficients or evaluation_matrix is not None:
                    evaluated_basis = normalize_rows(factorization.components, norm="max")
                    evaluated_coefficients = solve_coefficients_nnls(evaluation, evaluated_basis)
                    evaluated = Factorization(
                        coefficients=evaluated_coefficients,
                        components=evaluated_basis,
                        n_iter=factorization.n_iter,
                        metadata=factorization.metadata,
                    )
                else:
                    evaluated = factorization
                common = evaluate_basis(
                    evaluation,
                    evaluated.components,
                    refit_coefficients=False,
                    coefficients=evaluated.coefficients,
                )
                custom = {
                    name: float(function(evaluation, evaluated))
                    for name, function in self.metrics.items()
                }
                results.append(
                    BenchmarkResult(BenchmarkRecord(
                        method=self._method_name(method),
                        seed=seed,
                        status="ok",
                        elapsed_seconds=elapsed,
                        metrics={**common, **custom},
                        n_iter=factorization.n_iter,
                    ), evaluated)
                )
        return results

    @staticmethod
    def summarize(records: Sequence[BenchmarkRecord]) -> list[dict[str, Any]]:
        """Aggregate successful repetitions by method.

        Parameters
        ----------
        records : sequence of BenchmarkRecord
            Outcomes returned by :meth:`run`.

        Returns
        -------
        list of dict
            Per-method counts and mean/sample-standard-deviation pairs for
            runtime and every metric.
        """
        method_names = list(dict.fromkeys(record.method for record in records))
        summaries: list[dict[str, Any]] = []
        for method_name in method_names:
            successful = [
                record for record in records
                if record.method == method_name and record.status == "ok"
            ]
            skipped = sum(
                record.method == method_name and record.status != "ok" for record in records
            )
            row: dict[str, Any] = {
                "method": method_name,
                "n_success": len(successful),
                "n_skipped": skipped,
            }
            if successful:
                fields = ["elapsed_seconds", *successful[0].metrics.keys()]
                for field_name in fields:
                    values = np.asarray(
                        [
                            record.elapsed_seconds
                            if field_name == "elapsed_seconds"
                            else record.metrics[field_name]
                            for record in successful
                        ],
                        dtype=float,
                    )
                    row[f"{field_name}_mean"] = float(values.mean())
                    row[f"{field_name}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            summaries.append(row)
        return summaries

    @staticmethod
    def to_dataframe(records: Sequence[BenchmarkRecord]) -> object:
        """Convert records to a pandas DataFrame when pandas is installed.

        Parameters
        ----------
        records : sequence of BenchmarkRecord
            Benchmark output.

        Returns
        -------
        pandas.DataFrame
            Flat table suitable for notebook display and CSV export.
        """
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise OptionalDependencyUnavailable("install the 'notebook' extra for pandas") from exc
        return pd.DataFrame([record.as_dict() for record in records])


def parameter_grid(
    factory: Callable[[Mapping[str, Any]], NMFAdapter],
    parameters: Mapping[str, Sequence[Any]],
) -> list[NMFAdapter]:
    """Construct adapters for every Cartesian product of parameters.

    Parameters
    ----------
    factory : callable
        Function receiving one parameter dictionary and returning an adapter.
    parameters : mapping of str to sequence
        Candidate values for each hyperparameter.

    Returns
    -------
    list of NMFAdapter
        Adapters in deterministic product order.
    """
    names = tuple(parameters)
    if any(len(parameters[name]) == 0 for name in names):
        raise ValueError("parameter-grid candidate lists must not be empty")
    return [
        factory(dict(zip(names, values)))
        for values in product(*(parameters[name] for name in names))
    ]


__all__ = [
    "BenchmarkRecord",
    "BenchmarkResult",
    "BenchmarkSuite",
    "CallableAdapter",
    "Factorization",
    "FixedBasisAdapter",
    "LeidenAdapter",
    "NimfaAdapter",
    "NimfaNetworkAdapter",
    "NMFAdapter",
    "OptionalDependencyUnavailable",
    "SklearnNMFAdapter",
    "TopNMFAdapter",
    "edge_line_graph_adjacency",
    "parameter_grid",
]
