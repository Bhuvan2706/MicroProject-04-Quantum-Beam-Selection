import numpy as np
import pytest
from src.phantom import create_phantom, calculate_beam_angles, calculate_dose_matrix
from src.qubo import (
    build_qubo,
    calculate_objective,
    calculate_energy,
    calculate_safe_penalty,
    convert_to_bqm,
    generate_all_selections,
    get_qubo_coefficients,
    is_feasible
)


@pytest.fixture(scope="module")
def setup():
    phantom = create_phantom()
    dose_matrix = calculate_dose_matrix(phantom, calculate_beam_angles(10))
    return phantom, dose_matrix, build_qubo(phantom, dose_matrix, 3)


def test_generate_all_selections():
    np.testing.assert_array_equal(generate_all_selections(2), [[0, 0], [1, 0], [0, 1], [1, 1]])


@pytest.mark.parametrize("beams", [(0, 3, 7), (1, 2, 9), (4, 5, 6)])
def test_objective_matches_direct_dose_calculation(setup, beams):
    phantom, dose_matrix, qubo = setup
    body = phantom["body"]

    selection = np.zeros(10)
    selection[list(beams)] = 1
    dose = dose_matrix @ selection / 3

    expected = (
        np.mean((dose[phantom["target"][body]] - 1.0) ** 2)
        + 2.0 * np.mean(dose[phantom["oar"][body]] ** 2)
        + 0.3 * np.mean(dose[phantom["normal"][body]] ** 2)
    )

    assert calculate_objective(qubo, selection) == pytest.approx(expected, rel=1e-10)


def test_energy_equals_objective_for_feasible_selection(setup):
    _, _, qubo = setup
    selection = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0])

    assert is_feasible(qubo, selection)
    assert calculate_energy(qubo, selection) == pytest.approx(calculate_objective(qubo, selection))


@pytest.mark.parametrize("num_selected", [0, 1, 2, 4, 10])
def test_energy_adds_penalty_for_infeasible_selection(setup, num_selected):
    _, _, qubo = setup
    selection = np.zeros(10)
    selection[:num_selected] = 1

    expected = calculate_objective(qubo, selection) + qubo["penalty"] * (num_selected - 3) ** 2

    assert not is_feasible(qubo, selection)
    assert calculate_energy(qubo, selection) == pytest.approx(expected)


def test_coefficients_reproduce_energy_for_all_selections(setup):
    _, _, qubo = setup
    selections = generate_all_selections(10)
    linear, quadratic, offset = get_qubo_coefficients(qubo)

    energies = selections @ linear + np.einsum("si,ij,sj->s", selections, quadratic, selections) + offset

    np.testing.assert_allclose(energies, calculate_energy(qubo, selections), rtol=1e-10)


def test_bqm_matches_energy(setup):
    _, _, qubo = setup
    bqm = convert_to_bqm(qubo)

    for selection in generate_all_selections(10)[::37]:
        assert bqm.energy(dict(enumerate(selection))) == pytest.approx(calculate_energy(qubo, selection), rel=1e-10)


def test_single_flip_change_is_bounded_by_safe_penalty(setup):
    _, _, qubo = setup
    bound = calculate_safe_penalty(qubo["quadratic"], qubo["linear"])

    for selection in generate_all_selections(10)[::7]:
        base = calculate_objective(qubo, selection)

        for index in range(10):
            flipped = selection.copy()
            flipped[index] = 1 - flipped[index]
            assert abs(calculate_objective(qubo, flipped) - base) <= bound + 1e-12


def test_safe_penalty_makes_minimum_feasible(setup):
    _, _, qubo = setup
    selections = generate_all_selections(10)
    best = selections[np.argmin(calculate_energy(qubo, selections))]

    assert best.sum() == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"beams_to_select": 0},
        {"beams_to_select": 10},
        {"beams_to_select": 2.5},
        {"oar_weight": -1.0},
        {"target_weight": np.nan},
        {"penalty_scale": 0.0},
        {"prescription": 0.0}
    ]
)
def test_invalid_qubo_inputs(setup, kwargs):
    phantom, dose_matrix, _ = setup
    arguments = {"beams_to_select": 3, **kwargs}

    with pytest.raises(ValueError):
        build_qubo(phantom, dose_matrix, **arguments)


@pytest.mark.parametrize(
    "selection",
    [
        [1, 0, 1],
        [2, 0, 0, 1, 0, 0, 0, 1, 0, 0],
        [0.5] * 10
    ]
)
def test_invalid_selection(setup, selection):
    _, _, qubo = setup

    with pytest.raises(ValueError):
        calculate_objective(qubo, selection)