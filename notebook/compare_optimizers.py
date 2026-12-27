"""Compare NMF solvers at equal outer-update budgets and shared initial factors."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import sawtooth
from threadpoolctl import threadpool_limits
import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from TopNMF import (
    OptimizationConfig, PeriodicityRegularizer, SlidingWindowFiltration,
    TopologicalNMF, TotalVariationRegularizer, atom_recovery_score, initialize_nmf,
    rescale_components_preserving_product, solve_coefficients_nnls,
)


def make_problem(case: str, seed: int, steps: int) -> tuple[np.ndarray, np.ndarray, TopologicalNMF]:
    """Prepare observations, known atoms and the objective to optimize.

    Parameters
    ----------
    case : str
        Experiment name, one of ``tv``, ``periodic``, ``periodic_noisy`` or ``hangul``.
    seed : int
        Factor initialization seed. The noisy periodic case also uses this
        seed to select the noise realization from the sensitivity notebook.
    steps : int
        Maximum outer updates per fit.

    Returns
    -------
    observations, atoms, model : tuple
        Non-negative data, generating components and an unfitted estimator.
    """
    if case == "hangul":
        from hangul_example import load_hangul_images, make_hangul_model, segment_hangul_atoms

        images = load_hangul_images(Path(__file__).with_name("NanumGothicCoding-Regular.ttf"))
        atoms = segment_hangul_atoms(images)
        return (
            images.reshape(len(images), -1), atoms.reshape(len(atoms), -1),
            make_hangul_model(random_state=seed, max_iter=steps),
        )
    if case in ("periodic", "periodic_noisy"):
        time = np.linspace(0, 2 * np.pi, 100)
        atoms = np.stack([np.cos(2 * time) + 1, sawtooth(2 * time, width=0.5) + 1, time])
        weights = np.array([[1, 0, 1], [1, 0.4, 0.3], [0.9, 1.2, 0.3], [0, 1, 1]])
        data = weights @ atoms
        data /= data.max(axis=1, keepdims=True)
        if case == "periodic_noisy":
            noise = np.random.default_rng(1000 + seed).standard_normal(data.shape)
            data = np.maximum(data + 0.05 * noise, 0)
        term = PeriodicityRegularizer(
            [0, 1, 1], SlidingWindowFiltration(5, 10), weight=1e-3,
            reduction="mean", method="persistence",
        )
    elif case == "tv":
        time = np.linspace(0, 1, 64)
        centers = np.array([0.20, 0.52, 0.80])
        atoms = np.exp(-0.5 * ((time - centers[:, None]) / 0.085) ** 2)
        weights = np.random.default_rng(42).uniform(0, 1, (32, len(atoms)))
        data = weights @ atoms
        term = TotalVariationRegularizer(weight=1e-3)
    else:
        raise ValueError(f"unknown case {case!r}")
    config = OptimizationConfig(max_iter=steps, init="nndsvdar", patience=0, keep_best=False)
    return data, atoms, TopologicalNMF(len(atoms), regularizers=[term], optimization=config, random_state=seed)


def compare(
    case: str, seed: int, steps: int, coefficient_init: str,
    solvers: list[str], joint_warmup: int, writer: csv.DictWriter,
) -> None:
    """Fit the same objective from common, feasible initial factors.

    Parameters
    ----------
    case, seed, steps : str, int, int
        Experiment, initialization seed and outer-update budget.
    coefficient_init : {"native", "nnls"}
        Use the initializer's coefficients or solve them for the fixed initial basis.
    solvers : list of str
        Optimizers to compare.
    joint_warmup : int
        Number of initial joint updates for the variable-projection solver.
    writer : csv.DictWriter
        Destination for one result row per fit.

    Returns
    -------
    None
        Emits pooled training RMSE, unweighted penalty, full objective, matched
        cosine atom recovery, strict increases in the objective history and wall
        time. Timing includes any configured joint updates and excludes initial
        factor generation and a separate one-update warm-up fit.
    """
    data, atoms, template = make_problem(case, seed, steps)
    w, h = initialize_nmf(data, len(atoms), method=template.optimization.init, random_state=seed)
    w, h = rescale_components_preserving_product(w, h)
    if coefficient_init == "nnls":
        w = solve_coefficients_nnls(data, h)
    initial_factors = (w, h)
    input_rmse = float(np.sqrt(np.mean(np.square(data - w @ h))))
    term, = template.regularizers
    for solver in solvers:
        joint_steps = joint_warmup if solver == "variable_projection" else 0
        config = replace(template.optimization, solver=solver, joint_warmup=joint_steps, keep_best=False)
        for warmup in (True, False):
            model = TopologicalNMF(
                len(atoms), regularizers=[term], random_state=seed,
                optimization=replace(config, max_iter=1, joint_warmup=0) if warmup else config,
            )
            start = perf_counter()
            model.fit(data, initial_factors=initial_factors)
            elapsed = perf_counter() - start
        history = model.history_
        selected = model.selected_iteration_
        writer.writerow(dict(
            case=case, seed=seed, coefficient_init=coefficient_init, solver=solver, joint_warmup=joint_steps,
            penalty_name=term.name, weight=term.weight,
            budget=steps, updates=model.n_iter_, input_rmse=input_rmse, first_objective=history["objective"][0],
            objective=history["objective"][selected], training_rmse=model.reconstruction_err_,
            raw_penalty=history[term.name][selected], recovery=atom_recovery_score(model.components_, atoms),
            objective_rises=np.count_nonzero(np.diff(history["objective"]) > 0), seconds=f"{elapsed:.4f}",
        ))
        sys.stdout.flush()


def main() -> None:
    """Print a single-threaded CPU comparison as CSV.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Writes the requested comparison to standard output.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", nargs="+", choices=("tv", "periodic", "periodic_noisy", "hangul"),
        default=["tv", "periodic"],
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0],
        help="Initialization seeds. Deterministic Hangul NNDSVDa uses the first seed.",
    )
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--coefficient-init", choices=("native", "nnls"), default="native")
    parser.add_argument(
        "--solvers", nargs="+", choices=("joint", "variable_projection", "scaled_gradient"),
        default=["joint", "variable_projection", "scaled_gradient"],
    )
    parser.add_argument("--joint-warmup", type=int, default=0, help="Joint steps before variable projection.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not 0 <= args.joint_warmup < args.steps:
        parser.error("--joint-warmup must be nonnegative and smaller than --steps")
    if args.joint_warmup and "variable_projection" not in args.solvers:
        parser.error("--joint-warmup requires --solvers to include variable_projection")
    writer = csv.DictWriter(sys.stdout, fieldnames=(
        "case", "seed", "coefficient_init", "solver", "joint_warmup", "penalty_name", "weight",
        "budget", "updates", "input_rmse", "first_objective",
        "objective", "training_rmse", "raw_penalty", "recovery", "objective_rises", "seconds",
    ))
    writer.writeheader()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for case in args.cases:
            for seed in (args.seeds[:1] if case == "hangul" else args.seeds):
                compare(case, seed, args.steps, args.coefficient_init, args.solvers, args.joint_warmup, writer)


if __name__ == "__main__":
    main()
