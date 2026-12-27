import numpy as np
import pytest
from qiskit.transpiler import CouplingMap
from src.phantom import create_phantom, calculate_beam_angles, calculate_dose_matrix
from src.qubo import build_qubo, calculate_energy, generate_all_selections, get_qubo_coefficients
from src.qaoa_solver import (
    convert_qubo_to_ising,
    build_cost_hamiltonian,
    convert_bitstring_to_selection,
    solve_qaoa,
    calculate_transpiled_cost,
    create_heavy_hex_coupling_map
)


@pytest.fixture(scope="module")
def qubo():
    phantom = create_phantom()
    dose_matrix = calculate_dose_matrix(phantom, calculate_beam_angles(6))
    return build_qubo(phantom, dose_matrix, 2)


@pytest.fixture(scope="module")
def qaoa_result(qubo):
    return solve_qaoa(qubo, reps=1, restarts=1, max_iterations=100)


def test_ising_conversion_is_exact(qubo):
    fields, couplings, offset = convert_qubo_to_ising(*get_qubo_coefficients(qubo))
    selections = generate_all_selections(6)
    spins = 1 - 2 * selections

    energies = spins @ fields + np.einsum("si,ij,sj->s", spins, couplings, spins) + offset

    np.testing.assert_allclose(energies, calculate_energy(qubo, selections), rtol=1e-10)


def test_hamiltonian_diagonal_matches_energy(qubo):
    fields, couplings, offset = convert_qubo_to_ising(*get_qubo_coefficients(qubo))
    diagonal = np.real(np.diag(build_cost_hamiltonian(fields, couplings).to_matrix()))

    np.testing.assert_allclose(diagonal + offset, calculate_energy(qubo, generate_all_selections(6)), rtol=1e-9)


@pytest.mark.parametrize(
    "bitstring, expected",
    [
        ("000001", [1, 0, 0, 0, 0, 0]),
        ("100000", [0, 0, 0, 0, 0, 1]),
        ("010010", [0, 1, 0, 0, 1, 0])
    ]
)
def test_bitstring_conversion_reverses_qiskit_order(bitstring, expected):
    np.testing.assert_array_equal(convert_bitstring_to_selection(bitstring), expected)


def test_qaoa_probabilities_are_valid(qaoa_result):
    assert 0.0 <= qaoa_result["optimal_probability"] <= qaoa_result["feasible_probability"] <= 1.0
    assert 0.0 <= qaoa_result["approximation_ratio"] <= 1.0


def test_qaoa_beats_random_guessing_on_feasibility(qaoa_result):
    assert qaoa_result["feasible_probability"] > qaoa_result["random_feasible_probability"]


def test_qaoa_sampled_plan_is_feasible(qaoa_result):
    assert qaoa_result["best_sampled_selection"].sum() == 2


def test_heavy_hex_routing_adds_two_qubit_gates(qaoa_result):
    all_to_all = calculate_transpiled_cost(qaoa_result["circuit"])
    heavy_hex = calculate_transpiled_cost(qaoa_result["circuit"], create_heavy_hex_coupling_map())

    assert heavy_hex["two_qubit_gates"] >= all_to_all["two_qubit_gates"] > 0


def test_coupling_map_too_small_is_rejected(qaoa_result):
    with pytest.raises(ValueError):
        calculate_transpiled_cost(qaoa_result["circuit"], CouplingMap.from_line(3))


def test_qaoa_rejects_too_many_qubits():
    phantom = create_phantom()
    dose_matrix = calculate_dose_matrix(phantom, calculate_beam_angles(17))

    with pytest.raises(ValueError):
        solve_qaoa(build_qubo(phantom, dose_matrix, 3))


@pytest.mark.parametrize("reps", [0, -1, 1.5])
def test_invalid_qaoa_depth(qubo, reps):
    with pytest.raises(ValueError):
        solve_qaoa(qubo, reps=reps)