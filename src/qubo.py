import dimod
import numpy as np


def generate_all_selections(num_beams):
    if not isinstance(num_beams, (int, np.integer)) or not (1 <= num_beams <= 20):
        raise ValueError("Number of beams must be a whole number between 1 and 20.")

    states = np.arange(2 ** num_beams)

    return (states[:, None] >> np.arange(num_beams)) & 1


def validate_selection(qubo, selection):
    selection = np.asarray(selection, dtype=float)

    if selection.ndim == 0 or selection.shape[-1] != qubo["num_beams"]:
        raise ValueError("Selection length must equal the number of candidate beams.")

    if not np.all((selection == 0) | (selection == 1)):
        raise ValueError("Selection entries must be 0 or 1.")

    return selection


def calculate_safe_penalty(quadratic_matrix, linear_vector):
    diagonal = np.diag(quadratic_matrix)
    off_diagonal = 2.0 * (np.abs(quadratic_matrix).sum(axis=1) - np.abs(diagonal))

    return float(np.max(np.abs(diagonal + linear_vector) + off_diagonal))


def build_qubo(
    phantom,
    dose_matrix,
    beams_to_select,
    prescription=1.0,
    target_weight=1.0,
    oar_weight=2.0,
    normal_weight=0.3,
    penalty_scale=1.05
):
    body = phantom["body"]
    num_beams = dose_matrix.shape[1]

    if dose_matrix.shape[0] != body.sum():
        raise ValueError("Dose matrix rows must match the number of body voxels.")

    if not isinstance(beams_to_select, (int, np.integer)) or not (1 <= beams_to_select < num_beams):
        raise ValueError("Beams to select must be a whole number from 1 to the number of beams minus 1.")

    parameters = np.array([prescription, target_weight, oar_weight, normal_weight, penalty_scale], dtype=float)

    if not np.all(np.isfinite(parameters)) or np.any(parameters < 0):
        raise ValueError("Prescription, weights and penalty scale must be finite and non-negative.")

    if prescription == 0 or penalty_scale == 0:
        raise ValueError("Prescription and penalty scale must be greater than 0.")

    in_target = phantom["target"][body]
    in_oar = phantom["oar"][body]
    in_normal = phantom["normal"][body]

    voxel_weights = np.zeros(in_target.size)
    voxel_weights[in_target] = target_weight / in_target.sum()
    voxel_weights[in_oar] = oar_weight / in_oar.sum()
    voxel_weights[in_normal] = normal_weight / in_normal.sum()

    prescribed_dose = np.where(in_target, prescription, 0.0)

    beam_dose = (prescription / beams_to_select) * dose_matrix
    weighted_dose = beam_dose.T * voxel_weights

    quadratic_matrix = weighted_dose @ beam_dose
    quadratic_matrix = 0.5 * (quadratic_matrix + quadratic_matrix.T)
    linear_vector = -2.0 * (weighted_dose @ prescribed_dose)
    constant = float(prescribed_dose @ (voxel_weights * prescribed_dose))

    return {
        "quadratic": quadratic_matrix,
        "linear": linear_vector,
        "constant": constant,
        "beams_to_select": int(beams_to_select),
        "num_beams": int(num_beams),
        "penalty": penalty_scale * calculate_safe_penalty(quadratic_matrix, linear_vector)
    }


def calculate_objective(qubo, selection):
    selection = validate_selection(qubo, selection)
    quadratic_term = np.einsum("...i,ij,...j->...", selection, qubo["quadratic"], selection)

    return quadratic_term + selection @ qubo["linear"] + qubo["constant"]


def calculate_constraint_violation(qubo, selection):
    selection = validate_selection(qubo, selection)

    return selection.sum(axis=-1) - qubo["beams_to_select"]


def calculate_energy(qubo, selection):
    violation = calculate_constraint_violation(qubo, selection)

    return calculate_objective(qubo, selection) + qubo["penalty"] * violation ** 2


def is_feasible(qubo, selection):
    return calculate_constraint_violation(qubo, selection) == 0


def get_qubo_coefficients(qubo):
    beams_to_select = qubo["beams_to_select"]
    penalty = qubo["penalty"]

    linear = np.diag(qubo["quadratic"]) + qubo["linear"] + penalty * (1 - 2 * beams_to_select)
    quadratic = np.triu(2.0 * qubo["quadratic"] + 2.0 * penalty, k=1)
    offset = qubo["constant"] + penalty * beams_to_select ** 2

    return linear, quadratic, float(offset)


def convert_to_bqm(qubo):
    linear, quadratic, offset = get_qubo_coefficients(qubo)
    rows, columns = np.triu_indices(qubo["num_beams"], k=1)

    return dimod.BinaryQuadraticModel(
        {index: float(value) for index, value in enumerate(linear)},
        {(int(i), int(j)): float(quadratic[i, j]) for i, j in zip(rows, columns)},
        offset,
        dimod.BINARY
    )