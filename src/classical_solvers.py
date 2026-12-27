import itertools
import math
import time

import numpy as np
from dwave.samplers import SimulatedAnnealingSampler, TabuSampler
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from src.qubo import calculate_objective, convert_to_bqm

MAX_BRUTE_FORCE_PLANS = 5_000_000


def create_result(method, selection, objective, runtime, feasible_fraction=1.0):
    if selection is not None:
        selection = np.asarray(selection, dtype=int)

    return {
        "method": method,
        "selection": selection,
        "selected_beams": [] if selection is None else np.flatnonzero(selection).tolist(),
        "objective": float(objective),
        "runtime": float(runtime),
        "feasible_fraction": float(feasible_fraction)
    }


def count_feasible_plans(qubo):
    return math.comb(qubo["num_beams"], qubo["beams_to_select"])


def solve_brute_force(qubo, chunk_size=50000):
    if count_feasible_plans(qubo) > MAX_BRUTE_FORCE_PLANS:
        raise ValueError("Too many plans for brute force. Use the MILP or a heuristic instead.")

    start_time = time.perf_counter()

    num_beams = qubo["num_beams"]
    combinations = itertools.combinations(range(num_beams), qubo["beams_to_select"])
    best_objective = np.inf
    best_combination = None

    while True:
        block = np.array(list(itertools.islice(combinations, chunk_size)), dtype=int)

        if block.size == 0:
            break

        quadratic_term = qubo["quadratic"][block[:, :, None], block[:, None, :]].sum(axis=(1, 2))
        objectives = quadratic_term + qubo["linear"][block].sum(axis=1) + qubo["constant"]
        best_index = int(np.argmin(objectives))

        if objectives[best_index] < best_objective:
            best_objective = objectives[best_index]
            best_combination = block[best_index]

    selection = np.zeros(num_beams, dtype=int)
    selection[best_combination] = 1

    return create_result("Brute force", selection, best_objective, time.perf_counter() - start_time)


def solve_milp(qubo, time_limit=60.0):
    if not np.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("Time limit must be positive and finite.")

    start_time = time.perf_counter()

    num_beams = qubo["num_beams"]
    rows, columns = np.triu_indices(num_beams, k=1)
    num_pairs = rows.size
    pair_columns = num_beams + np.arange(num_pairs)
    pair_rows = 3 * np.arange(num_pairs)

    costs = np.concatenate([
        np.diag(qubo["quadratic"]) + qubo["linear"],
        2.0 * qubo["quadratic"][rows, columns]
    ])

    constraint_rows = np.concatenate([
        np.zeros(num_beams, dtype=int),
        pair_rows + 1, pair_rows + 1,
        pair_rows + 2, pair_rows + 2,
        pair_rows + 3, pair_rows + 3, pair_rows + 3
    ])

    constraint_columns = np.concatenate([
        np.arange(num_beams),
        pair_columns, rows,
        pair_columns, columns,
        rows, columns, pair_columns
    ])

    constraint_values = np.concatenate([
        np.ones(num_beams),
        np.ones(num_pairs), -np.ones(num_pairs),
        np.ones(num_pairs), -np.ones(num_pairs),
        np.ones(num_pairs), np.ones(num_pairs), -np.ones(num_pairs)
    ])

    constraint_matrix = coo_array(
        (constraint_values, (constraint_rows, constraint_columns)),
        shape=(1 + 3 * num_pairs, num_beams + num_pairs)
    ).tocsr()

    lower_bounds = np.concatenate([[qubo["beams_to_select"]], np.full(3 * num_pairs, -np.inf)])
    upper_bounds = np.concatenate([[qubo["beams_to_select"]], np.tile([0.0, 0.0, 1.0], num_pairs)])

    solution = milp(
        costs,
        constraints=LinearConstraint(constraint_matrix, lower_bounds, upper_bounds),
        integrality=np.concatenate([np.ones(num_beams), np.zeros(num_pairs)]),
        bounds=Bounds(0.0, 1.0),
        options={"time_limit": time_limit}
    )

    runtime = time.perf_counter() - start_time

    if solution.x is None:
        return create_result("MILP (McCormick)", None, np.nan, runtime, 0.0)

    selection = np.round(solution.x[:num_beams]).astype(int)

    return create_result("MILP (McCormick)", selection, calculate_objective(qubo, selection), runtime)


def solve_greedy(qubo):
    start_time = time.perf_counter()

    selection = np.zeros(qubo["num_beams"], dtype=int)

    for _ in range(qubo["beams_to_select"]):
        candidates = np.flatnonzero(selection == 0)
        trials = np.repeat(selection[None, :], candidates.size, axis=0)
        trials[np.arange(candidates.size), candidates] = 1
        selection[candidates[np.argmin(calculate_objective(qubo, trials))]] = 1

    current_objective = calculate_objective(qubo, selection)
    improved = True

    while improved:
        improved = False

        for removed in np.flatnonzero(selection == 1):
            for added in np.flatnonzero(selection == 0):
                selection[removed], selection[added] = 0, 1
                objective = calculate_objective(qubo, selection)

                if objective < current_objective - 1e-12:
                    current_objective = objective
                    improved = True
                    break

                selection[removed], selection[added] = 1, 0

            if improved:
                break

    return create_result("Greedy + local search", selection, current_objective, time.perf_counter() - start_time)


def select_best_feasible_sample(qubo, sampleset, method, runtime):
    variables = sampleset.variables
    samples = sampleset.record.sample[:, [variables.index(index) for index in range(qubo["num_beams"])]]
    occurrences = sampleset.record.num_occurrences
    feasible = samples.sum(axis=1) == qubo["beams_to_select"]
    feasible_fraction = occurrences[feasible].sum() / occurrences.sum()

    if not feasible.any():
        return create_result(method, None, np.nan, runtime, 0.0)

    feasible_samples = samples[feasible]
    objectives = calculate_objective(qubo, feasible_samples)
    best_index = int(np.argmin(objectives))

    return create_result(method, feasible_samples[best_index], objectives[best_index], runtime, feasible_fraction)


def solve_simulated_annealing(qubo, num_reads=100, num_sweeps=1000, seed=1):
    if num_reads < 1 or num_sweeps < 1:
        raise ValueError("Number of reads and sweeps must be at least 1.")

    bqm = convert_to_bqm(qubo)
    start_time = time.perf_counter()

    sampleset = SimulatedAnnealingSampler().sample(
        bqm,
        num_reads=num_reads,
        num_sweeps=num_sweeps,
        seed=seed
    )

    return select_best_feasible_sample(qubo, sampleset, "Simulated annealing", time.perf_counter() - start_time)


def solve_tabu_search(qubo, num_reads=20, timeout_ms=20, seed=1):
    if num_reads < 1 or timeout_ms < 1:
        raise ValueError("Number of reads and timeout must be at least 1.")

    bqm = convert_to_bqm(qubo)
    start_time = time.perf_counter()

    sampleset = TabuSampler().sample(
        bqm,
        num_reads=num_reads,
        timeout=timeout_ms,
        seed=seed
    )

    return select_best_feasible_sample(qubo, sampleset, "Tabu search", time.perf_counter() - start_time)


def run_classical_solvers(qubo, seed=1):
    results = []

    if count_feasible_plans(qubo) <= MAX_BRUTE_FORCE_PLANS:
        results.append(solve_brute_force(qubo))

    results.append(solve_milp(qubo))
    results.append(solve_greedy(qubo))
    results.append(solve_simulated_annealing(qubo, seed=seed))
    results.append(solve_tabu_search(qubo, seed=seed))

    return results