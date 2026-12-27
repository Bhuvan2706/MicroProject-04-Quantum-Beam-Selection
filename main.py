import numpy as np

from src.phantom import create_phantom, calculate_beam_angles, calculate_dose_matrix
from src.qubo import build_qubo
from src.classical_solvers import run_classical_solvers
from src.qaoa_solver import (
    MAX_QAOA_QUBITS,
    solve_qaoa,
    calculate_transpiled_cost,
    create_heavy_hex_coupling_map
)
from src.visualization import plot_treatment_plan, plot_qaoa_results


def get_integer_input(prompt, minimum, maximum):
    while True:
        try:
            value = int(input(prompt))

            if minimum <= value <= maximum:
                return value

            print(f"Please enter a whole number between {minimum} and {maximum}.")

        except ValueError:
            print("Invalid input. Please enter a valid whole number.")


def get_float_input(prompt, minimum=0.0):
    while True:
        try:
            value = float(input(prompt))

            if np.isfinite(value) and value >= minimum:
                return value

            print(f"Please enter a finite number of at least {minimum}.")

        except ValueError:
            print("Invalid input. Please enter a valid number.")


def get_yes_no_input(prompt):
    while True:
        answer = input(prompt).strip().lower()

        if answer in ("y", "yes"):
            return True

        if answer in ("n", "no"):
            return False

        print("Please enter y or n.")


def format_beam_angles(beam_angles, selection):
    if selection is None:
        return "No feasible plan found"

    return ", ".join(f"{angle:g}°" for angle in beam_angles[np.flatnonzero(selection)])


def build_problem(num_beams, beams_to_select, oar_weight=2.0):
    phantom = create_phantom()
    beam_angles = calculate_beam_angles(num_beams)
    dose_matrix = calculate_dose_matrix(phantom, beam_angles)
    qubo = build_qubo(phantom, dose_matrix, beams_to_select, oar_weight=oar_weight)

    return phantom, beam_angles, dose_matrix, qubo


def print_classical_results(results, beam_angles):
    found = [result for result in results if result["selection"] is not None]
    best_objective = min(result["objective"] for result in found)

    print("\n" + "=" * 55)
    print("              CLASSICAL SOLVER RESULTS")
    print("=" * 55)

    for result in results:
        print(f"\n{result['method']}")
        print(f"Selected Beams: {format_beam_angles(beam_angles, result['selection'])}")

        if result["selection"] is not None:
            gap = max((result["objective"] - best_objective) / best_objective * 100, 0.0)
            print(f"Objective: {result['objective']:.5f}")
            print(f"Gap to Best: {gap:.2f}%")

        print(f"Feasible Samples: {result['feasible_fraction']:.0%}")
        print(f"Runtime: {result['runtime']:.3f} s")

    return min(found, key=lambda result: result["objective"])


def print_qaoa_results(qaoa_results, transpiled_costs, beam_angles):
    first = qaoa_results[0]

    print("\n" + "=" * 55)
    print("                   QAOA RESULTS")
    print("=" * 55)

    print(f"\nRandom guess, P(feasible plan): {first['random_feasible_probability']:.4f}")
    print(f"Random feasible guess, P(optimal plan): {first['random_optimal_probability']:.4f}")
    print(f"Best feasible objective: {first['best_feasible_objective']:.5f}")

    for result, cost in zip(qaoa_results, transpiled_costs):
        print(f"\nQAOA depth p = {result['reps']}")
        print(f"Approximation Ratio: {result['approximation_ratio']:.3f}")
        print(f"P(optimal plan): {result['optimal_probability']:.4f}")
        print(f"P(feasible plan): {result['feasible_probability']:.4f}")
        print(f"Best Sampled Plan: {format_beam_angles(beam_angles, result['best_sampled_selection'])}")

        if result["best_sampled_selection"] is not None:
            best_objective = result["best_feasible_objective"]
            gap = max((result["best_sampled_objective"] - best_objective) / best_objective * 100, 0.0)
            print(f"Best Sampled Gap: {gap:.2f}%")

        print(f"CZ Gates (all-to-all): {cost['all_to_all']['two_qubit_gates']}")
        print(f"CZ Gates (heavy-hex): {cost['heavy_hex']['two_qubit_gates']}")
        print(f"Circuit Depth (heavy-hex): {cost['heavy_hex']['depth']}")
        print(f"Circuit Evaluations: {result['evaluations']}")
        print(f"Runtime: {result['runtime']:.1f} s")


def run_classical_study():
    print("\n--- Plan Configuration ---")

    num_beams = get_integer_input("Enter number of candidate beams (4-36): ", 4, 36)
    beams_to_select = get_integer_input(
        f"Enter number of beams to select (1-{num_beams - 1}): ",
        1,
        num_beams - 1
    )
    oar_weight = get_float_input("Enter organ-at-risk weight (e.g. 2.0): ")

    phantom, beam_angles, dose_matrix, qubo = build_problem(num_beams, beams_to_select, oar_weight)

    print(f"\nPenalty weight: {qubo['penalty']:.4f}")
    print("Running classical solvers...")

    results = run_classical_solvers(qubo)
    best_result = print_classical_results(results, beam_angles)

    plot_treatment_plan(
        phantom,
        dose_matrix,
        beam_angles,
        best_result["selection"],
        beams_to_select,
        save=True
    )


def run_qaoa_study():
    print("\n--- QAOA Configuration ---")

    num_beams = get_integer_input(
        f"Enter number of candidate beams / qubits (4-{MAX_QAOA_QUBITS}): ",
        4,
        MAX_QAOA_QUBITS
    )
    beams_to_select = get_integer_input(
        f"Enter number of beams to select (1-{num_beams - 1}): ",
        1,
        num_beams - 1
    )
    max_depth = get_integer_input("Enter maximum QAOA depth p (1-5): ", 1, 5)

    _, beam_angles, _, qubo = build_problem(num_beams, beams_to_select)
    heavy_hex = create_heavy_hex_coupling_map()

    qaoa_results = []
    transpiled_costs = []

    for reps in range(1, max_depth + 1):
        print(f"\nRunning QAOA with p = {reps}...")

        result = solve_qaoa(qubo, reps=reps)
        qaoa_results.append(result)

        transpiled_costs.append({
            "all_to_all": calculate_transpiled_cost(result["circuit"]),
            "heavy_hex": calculate_transpiled_cost(result["circuit"], heavy_hex)
        })

    print_qaoa_results(qaoa_results, transpiled_costs, beam_angles)
    plot_qaoa_results(qaoa_results, transpiled_costs, save=True)


def main():
    print("=" * 55)
    print("        QUANTUM BEAM SELECTION OPTIMISER")
    print("=" * 55)

    run_classical_study()

    if get_yes_no_input("\nRun the QAOA study? (y/n): "):
        run_qaoa_study()


if __name__ == "__main__":
    main()