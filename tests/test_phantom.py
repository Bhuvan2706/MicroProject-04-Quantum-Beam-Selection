import numpy as np
import pytest
from src.phantom import (
    create_phantom,
    calculate_beam_angles,
    calculate_beam_direction,
    calculate_depth_in_body,
    calculate_dose_matrix
)


@pytest.fixture(scope="module")
def phantom():
    return create_phantom()


def test_phantom_mask_shapes(phantom):
    for key in ["body", "target", "oar", "normal"]:
        assert phantom[key].shape == (64, 64)


def test_structures_lie_inside_body(phantom):
    assert np.all(phantom["body"][phantom["target"]])
    assert np.all(phantom["body"][phantom["oar"]])


def test_structures_do_not_overlap(phantom):
    assert not np.any(phantom["target"] & phantom["oar"])
    assert not np.any(phantom["normal"] & (phantom["target"] | phantom["oar"]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grid_size": 4},
        {"grid_size": 32.5},
        {"voxel_size_mm": 0},
        {"voxel_size_mm": np.nan},
        {"target_radius_mm": -1},
        {"target_center_mm": (np.inf, 0.0)},
        {"oar_center_mm": (500.0, 0.0)}
    ]
)
def test_invalid_phantom_inputs(kwargs):
    with pytest.raises(ValueError):
        create_phantom(**kwargs)


@pytest.mark.parametrize(
    "num_beams, expected",
    [
        (2, [0, 180]),
        (4, [0, 90, 180, 270]),
        (8, [0, 45, 90, 135, 180, 225, 270, 315])
    ]
)
def test_calculate_beam_angles(num_beams, expected):
    np.testing.assert_allclose(calculate_beam_angles(num_beams), expected)


@pytest.mark.parametrize("num_beams", [1, 0, -3, 2.5])
def test_invalid_beam_count(num_beams):
    with pytest.raises(ValueError):
        calculate_beam_angles(num_beams)


@pytest.mark.parametrize(
    "angle, expected",
    [
        (0, [-1, 0]),
        (90, [0, -1]),
        (180, [1, 0]),
        (270, [0, 1])
    ]
)
def test_beam_travels_towards_target(angle, expected):
    np.testing.assert_allclose(calculate_beam_direction(angle), expected, atol=1e-12)


@pytest.mark.parametrize("angle", [np.nan, np.inf, -np.inf])
def test_invalid_beam_angle(angle):
    with pytest.raises(ValueError):
        calculate_beam_direction(angle)


@pytest.mark.parametrize(
    "direction, expected",
    [
        ((-1.0, 0.0), 58.0),
        ((0.0, -1.0), 40.0)
    ]
)
def test_depth_at_body_centre(direction, expected):
    depth = calculate_depth_in_body(np.array([0.0]), np.array([0.0]), direction, (58.0, 40.0))
    np.testing.assert_allclose(depth, [expected])


def test_dose_matrix_shape(phantom):
    dose_matrix = calculate_dose_matrix(phantom, calculate_beam_angles(12))
    assert dose_matrix.shape == (phantom["body"].sum(), 12)


def test_dose_matrix_target_mean_is_one(phantom):
    dose_matrix = calculate_dose_matrix(phantom, calculate_beam_angles(12))
    in_target = phantom["target"][phantom["body"]]
    np.testing.assert_allclose(dose_matrix[in_target].mean(axis=0), 1.0)


def test_dose_is_non_negative(phantom):
    assert np.all(calculate_dose_matrix(phantom, calculate_beam_angles(12)) >= 0)


def test_lateral_beam_spares_organ_at_risk(phantom):
    dose_matrix = calculate_dose_matrix(phantom, [0.0, 90.0])
    oar_dose = dose_matrix[phantom["oar"][phantom["body"]]].mean(axis=0)
    assert oar_dose[0] < oar_dose[1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"attenuation_per_mm": -0.1},
        {"margin_mm": np.nan},
        {"penumbra_mm": 0}
    ]
)
def test_invalid_dose_parameters(phantom, kwargs):
    with pytest.raises(ValueError):
        calculate_dose_matrix(phantom, [0.0, 90.0], **kwargs)