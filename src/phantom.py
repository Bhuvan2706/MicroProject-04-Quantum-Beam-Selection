import numpy as np
from scipy.special import erf


def create_phantom(
    grid_size=64,
    voxel_size_mm=2.0,
    body_axes_mm=(58.0, 40.0),
    target_center_mm=(0.0, 4.0),
    target_radius_mm=12.0,
    oar_center_mm=(0.0, -22.0),
    oar_radius_mm=7.0
):
    if not isinstance(grid_size, (int, np.integer)) or grid_size < 8:
        raise ValueError("Grid size must be a whole number of at least 8.")

    sizes = np.array([voxel_size_mm, *body_axes_mm, target_radius_mm, oar_radius_mm], dtype=float)
    centers = np.array([*target_center_mm, *oar_center_mm], dtype=float)

    if not np.all(np.isfinite(sizes)) or np.any(sizes <= 0):
        raise ValueError("Voxel size, body axes and radii must be positive and finite.")

    if not np.all(np.isfinite(centers)):
        raise ValueError("Structure centres must be finite.")

    coordinates = (np.arange(grid_size) - (grid_size - 1) / 2) * voxel_size_mm
    x_mm, y_mm = np.meshgrid(coordinates, coordinates, indexing="xy")

    semi_axis_x, semi_axis_y = body_axes_mm
    body = (x_mm / semi_axis_x) ** 2 + (y_mm / semi_axis_y) ** 2 <= 1.0

    target_x, target_y = target_center_mm
    target = ((x_mm - target_x) ** 2 + (y_mm - target_y) ** 2 <= target_radius_mm ** 2) & body

    oar_x, oar_y = oar_center_mm
    oar = ((x_mm - oar_x) ** 2 + (y_mm - oar_y) ** 2 <= oar_radius_mm ** 2) & body & ~target

    if not target.any() or not oar.any():
        raise ValueError("Target and organ at risk must both lie inside the body.")

    return {
        "x_mm": x_mm,
        "y_mm": y_mm,
        "body": body,
        "target": target,
        "oar": oar,
        "normal": body & ~target & ~oar,
        "body_axes_mm": tuple(body_axes_mm),
        "target_center_mm": tuple(target_center_mm),
        "target_radius_mm": float(target_radius_mm)
    }


def calculate_beam_angles(num_beams):
    if not isinstance(num_beams, (int, np.integer)) or num_beams < 2:
        raise ValueError("Number of beams must be a whole number of at least 2.")

    return np.arange(num_beams) * 360.0 / num_beams


def calculate_beam_direction(angle_deg):
    if not np.isfinite(angle_deg):
        raise ValueError("Beam angle must be finite.")

    angle_rad = np.deg2rad(angle_deg)

    return np.array([-np.cos(angle_rad), -np.sin(angle_rad)])


def calculate_depth_in_body(x_mm, y_mm, direction, body_axes_mm):
    semi_axis_x, semi_axis_y = body_axes_mm
    dx, dy = direction

    a = (dx / semi_axis_x) ** 2 + (dy / semi_axis_y) ** 2
    b = -2.0 * (x_mm * dx / semi_axis_x ** 2 + y_mm * dy / semi_axis_y ** 2)
    c = (x_mm / semi_axis_x) ** 2 + (y_mm / semi_axis_y) ** 2 - 1.0

    discriminant = np.maximum(b ** 2 - 4.0 * a * c, 0.0)

    return (-b + np.sqrt(discriminant)) / (2.0 * a)


def calculate_dose_matrix(
    phantom,
    beam_angles_deg,
    attenuation_per_mm=0.005,
    margin_mm=3.0,
    penumbra_mm=3.0
):
    if not np.isfinite(attenuation_per_mm) or attenuation_per_mm < 0:
        raise ValueError("Attenuation must be finite and non-negative.")

    if not np.isfinite(margin_mm) or margin_mm < 0:
        raise ValueError("Margin must be finite and non-negative.")

    if not np.isfinite(penumbra_mm) or penumbra_mm <= 0:
        raise ValueError("Penumbra must be positive and finite.")

    body = phantom["body"]
    x_mm = phantom["x_mm"][body]
    y_mm = phantom["y_mm"][body]
    in_target = phantom["target"][body]

    center_x, center_y = phantom["target_center_mm"]
    half_width = phantom["target_radius_mm"] + margin_mm

    dose_matrix = np.empty((x_mm.size, len(beam_angles_deg)))

    for index, angle in enumerate(beam_angles_deg):
        dx, dy = calculate_beam_direction(angle)

        lateral_distance = np.abs((x_mm - center_x) * dy - (y_mm - center_y) * dx)
        profile = 0.5 * (1.0 - erf((lateral_distance - half_width) / (np.sqrt(2.0) * penumbra_mm)))
        depth = calculate_depth_in_body(x_mm, y_mm, (dx, dy), phantom["body_axes_mm"])

        beam_dose = profile * np.exp(-attenuation_per_mm * depth)
        dose_matrix[:, index] = beam_dose / beam_dose[in_target].mean()

    return dose_matrix