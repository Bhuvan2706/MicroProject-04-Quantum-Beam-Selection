import time

import numpy as np
from qiskit.circuit.library import qaoa_ansatz
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler import CouplingMap, generate_preset_pass_manager
from scipy.optimize import minimize

from src.qubo import calculate_energy, calculate_objective, generate_all_selections, get_qubo_coefficients

MAX_QAOA_QUBITS = 16


def convert_qubo_to_ising(linear, quadratic, offset):
    quadratic = np.triu(quadratic, k=1)

    fields = -linear / 2.0 - (quadratic + quadratic.T).sum(axis=1) / 4.0
    couplings = quadratic / 4.0
    ising_offset = offset + linear.sum() / 2.0 + quadratic.sum() / 4.0

    return fields, couplings, float(ising_offset)


def build_cost_hamiltonian(fields, couplings):
    num_qubits = len(fields)
    terms = [("Z", [index], float(fields[index])) for index in range(num_qubits) if fields[index] != 0]
    rows, columns = np.nonzero(np.triu(couplings, k=1))
    terms += [("ZZ", [int(i), int(j)], float(couplings[i, j])) for i, j in zip(rows, columns)]

    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits).simplify()


def convert_bitstring_to_selection(bitstring):
    return np.array([int(bit) for bit in reversed(bitstring)])


def solve_qaoa(qubo, reps=1, shots=4096, max_iterations=300, restarts=3, seed=7):
    if qubo["num_beams"] > MAX_QAOA_QUBITS:
        raise ValueError(f"QAOA simulation is limited to {MAX_QAOA_QUBITS} candidate beams.")

    if not isinstance(reps, (int, np.integer)) or reps < 1:
        raise ValueError("QAOA depth must be a whole number of at least 1.")

    if shots < 1 or max_iterations < 1 or restarts < 1:
        raise ValueError("Shots, iterations and restarts must be at least 1.")

    start_time = time.perf_counter()

    fields, couplings, _ = convert_qubo_to_ising(*get_qubo_coefficients(qubo))
    scale = max(np.abs(fields).max(), np.abs(couplings).max())
    hamiltonian = build_cost_hamiltonian(fields / scale, couplings / scale)
    circuit = qaoa_ansatz(hamiltonian, reps=reps)

    is_beta = np.array([parameter.name.startswith("β") for parameter in circuit.parameters])
    estimator = StatevectorEstimator()
    evaluations = 0

    def calculate_expectation(parameters):
        nonlocal evaluations
        evaluations += 1

        return float(estimator.run([(circuit, hamiltonian, parameters)]).result()[0].data.evs)

    random_generator = np.random.default_rng(seed)
    layer_position = (np.arange(reps) + 0.5) / reps
    best_run = None

    for restart in range(restarts):
        initial_parameters = np.empty(2 * reps)
        initial_parameters[is_beta] = 0.6 * (1.0 - layer_position)
        initial_parameters[~is_beta] = 0.6 * layer_position

        if restart > 0:
            initial_parameters += random_generator.normal(scale=0.25, size=2 * reps)

        run = minimize(
            calculate_expectation,
            initial_parameters,
            method="COBYLA",
            options={"maxiter": max_iterations}
        )

        if best_run is None or run.fun < best_run.fun:
            best_run = run

    bound_circuit = circuit.assign_parameters(best_run.x)
    probabilities = Statevector(bound_circuit).probabilities()

    selections = generate_all_selections(qubo["num_beams"])
    energies = calculate_energy(qubo, selections)
    objectives = calculate_objective(qubo, selections)
    feasible = selections.sum(axis=1) == qubo["beams_to_select"]
    best_feasible_objective = objectives[feasible].min()
    optimal = feasible & (objectives <= best_feasible_objective + 1e-9 * abs(best_feasible_objective))

    expectation = float(probabilities @ energies)
    approximation_ratio = (energies.max() - expectation) / (energies.max() - energies.min())

    measured_circuit = bound_circuit.copy()
    measured_circuit.measure_all()
    counts = StatevectorSampler(seed=seed).run([measured_circuit], shots=shots).result()[0].data.meas.get_counts()

    best_sampled_selection = None
    best_sampled_objective = np.nan

    for bitstring in counts:
        selection = convert_bitstring_to_selection(bitstring)

        if selection.sum() != qubo["beams_to_select"]:
            continue

        objective = float(calculate_objective(qubo, selection))

        if best_sampled_selection is None or objective < best_sampled_objective:
            best_sampled_selection = selection
            best_sampled_objective = objective

    return {
        "reps": reps,
        "parameters": best_run.x,
        "expectation": expectation,
        "approximation_ratio": float(approximation_ratio),
        "optimal_probability": float(probabilities[optimal].sum()),
        "feasible_probability": float(probabilities[feasible].sum()),
        "random_optimal_probability": float(optimal.sum() / feasible.sum()),
        "random_feasible_probability": float(feasible.mean()),
        "best_sampled_selection": best_sampled_selection,
        "best_sampled_objective": best_sampled_objective,
        "best_feasible_objective": float(best_feasible_objective),
        "evaluations": evaluations,
        "runtime": time.perf_counter() - start_time,
        "circuit": circuit
    }


def create_heavy_hex_coupling_map(distance=3):
    return CouplingMap.from_heavy_hex(distance)


def calculate_transpiled_cost(circuit, coupling_map=None, optimization_level=3, seed=11):
    if coupling_map is not None and coupling_map.size() < circuit.num_qubits:
        raise ValueError("The coupling map has fewer qubits than the circuit.")

    pass_manager = generate_preset_pass_manager(
        optimization_level=optimization_level,
        basis_gates=["cz", "rz", "sx", "x"],
        coupling_map=coupling_map,
        seed_transpiler=seed
    )

    compiled_circuit = pass_manager.run(circuit)

    return {
        "depth": compiled_circuit.depth(),
        "two_qubit_gates": int(compiled_circuit.count_ops().get("cz", 0)),
        "two_qubit_depth": compiled_circuit.depth(lambda instruction: instruction.operation.num_qubits == 2)
    }