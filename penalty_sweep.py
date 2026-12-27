from src.phantom import calculate_beam_angles, calculate_dose_matrix, create_phantom
from src.qaoa_solver import solve_qaoa
from src.qubo import build_qubo, calculate_energy, generate_all_selections

NUM_BEAMS, BEAMS_TO_SELECT, DEPTH = 10, 3, 3
SAFE_SCALE = 1.05
FACTORS = (1, 0.1, 0.01)


def main():
    phantom = create_phantom()
    dose_matrix = calculate_dose_matrix(phantom, calculate_beam_angles(NUM_BEAMS))
    selections = generate_all_selections(NUM_BEAMS)
    valid = selections.sum(axis=1) == BEAMS_TO_SELECT

    for factor in FACTORS:
        qubo = build_qubo(phantom, dose_matrix, BEAMS_TO_SELECT, penalty_scale=SAFE_SCALE * factor)
        energies = calculate_energy(qubo, selections)
        span = energies.max() - energies.min()
        result = solve_qaoa(qubo, reps=DEPTH)
        p_valid, p_best = result["feasible_probability"], result["optimal_probability"]

        print(f"\nPenalty weight {qubo['penalty']:.4f} (safe value x {factor})")
        print(f"  Energy of valid plans:                 {energies[valid].min():.2f} to {energies[valid].max():.2f}")
        print(f"  Highest energy of an invalid plan:     {energies[~valid].max():.1f}")
        print(f"  Lowest-energy plan is valid:           {bool(valid[energies.argmin()])}")
        print(f"  Valid plans sampled:                   {p_valid:.1%}")
        print(f"  Best plan, among valid samples:        {p_best / p_valid:.2%}"
              f"  (random valid guess: {result['random_optimal_probability']:.2%})")
        print(f"  Approximation ratio, QAOA:             {result['approximation_ratio']:.3f}")
        print(f"  Approximation ratio, random guess:     {(energies.max() - energies.mean()) / span:.3f}")
        print(f"  Approximation ratio, random valid:     {(energies.max() - energies[valid].mean()) / span:.3f}")


if __name__ == "__main__":
    main()