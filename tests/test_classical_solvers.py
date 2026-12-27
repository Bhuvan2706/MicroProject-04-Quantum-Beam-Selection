import itertools

import numpy as np
import pytest
from src.phantom import create_phantom, calculate_beam_angles, calculate_dose_matrix
from src.qubo import build_qubo, calculate_objective
from src.classical_solvers import (
    solve_brute_force,
    solve_greedy,
    solve_milp,
    solve_simulated_annealing,
    solve_tabu_search,
    run_classical_solvers
)


@pytest.fixture(scope="module")
def qubo():
    phantom = create_phantom()
    dose_matrix = calculate_dose_matrix(phantom, calculate_beam_angles(10))
    return build_qubo(phantom, dose_matrix, 3)


@pytest.fixture(scope="module")
def optimum(qubo):
    return solve_brute_force(qubo)["objective"]


def test_brute_force_matches_exhaustive_loop(qubo, optimum):
    best = min(
        calculate_objective(qubo, np.isin(np.arange(10), combination).astype(int))
        for combination in itertools.combinations(range(10), 3)
    )

    assert optimum == pytest.approx(best, rel=1e-12)


def test_milp_matches_brute_force(qubo, optimum):
    assert solve_milp(qubo)["objective"] == pytest.approx(optimum, rel=1e-9)


@pytest.mark.parametrize("solver", [solve_greedy, solve_simulated_annealing, solve_tabu_search])
def test_heuristics_return_feasible_plans(qubo, optimum, solver):
    result = solver(qubo)

    assert len(result["selected_beams"]) == 3
    assert result["objective"] >= optimum - 1e-12


def test_result_contains_expected_keys(qubo):
    assert set(solve_greedy(qubo)) == {
        "method",
        "selection",
        "selected_beams",
        "objective",
        "runtime",
        "feasible_fraction"
    }


def test_run_classical_solvers_returns_all_methods(qubo):
    methods = [result["method"] for result in run_classical_solvers(qubo)]

    assert methods == [
        "Brute force",
        "MILP (McCormick)",
        "Greedy + local search",
        "Simulated annealing",
        "Tabu search"
    ]


def test_brute_force_rejects_too_many_plans():
    phantom = create_phantom()
    dose_matrix = calculate_dose_matrix(phantom, calculate_beam_angles(40))

    with pytest.raises(ValueError):
        solve_brute_force(build_qubo(phantom, dose_matrix, 10))


@pytest.mark.parametrize("kwargs", [{"num_reads": 0}, {"num_sweeps": 0}])
def test_invalid_annealing_parameters(qubo, kwargs):
    with pytest.raises(ValueError):
        solve_simulated_annealing(qubo, **kwargs)


@pytest.mark.parametrize("time_limit", [0, -5, np.nan])
def test_invalid_milp_time_limit(qubo, time_limit):
    with pytest.raises(ValueError):
        solve_milp(qubo, time_limit=time_limit)