import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def save_figure(fig, filename):
    results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    save_path = results_dir / filename
    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    print(f"\nGraph saved to: {save_path}")


def calculate_plan_dose(phantom, dose_matrix, selection, beams_to_select, prescription=1.0):
    dose = np.zeros(phantom["body"].shape)
    dose[phantom["body"]] = (prescription / beams_to_select) * (dose_matrix @ np.asarray(selection, dtype=float))

    return dose


def calculate_dose_volume_histogram(dose_values, dose_levels):
    return np.array([(dose_values >= level).mean() * 100 for level in dose_levels])


def plot_treatment_plan(phantom, dose_matrix, beam_angles, selection, beams_to_select, save=True):
    beam_angles = np.asarray(beam_angles)
    dose = calculate_plan_dose(phantom, dose_matrix, selection, beams_to_select)

    x_mm = phantom["x_mm"]
    y_mm = phantom["y_mm"]
    extent = [x_mm.min(), x_mm.max(), y_mm.min(), y_mm.max()]

    fig, (dose_ax, dvh_ax) = plt.subplots(1, 2, figsize=(14, 6))

    image = dose_ax.imshow(
        np.ma.masked_where(~phantom["body"], dose),
        origin="lower",
        extent=extent,
        cmap="inferno"
    )

    fig.colorbar(image, ax=dose_ax, label="Dose (fraction of prescription)")

    structures = [
        (phantom["body"], "white", "Body"),
        (phantom["target"], "cyan", "Target"),
        (phantom["oar"], "lime", "Organ at risk")
    ]

    for mask, color, label in structures:
        dose_ax.contour(x_mm, y_mm, mask.astype(float), levels=[0.5], colors=color, linewidths=1.5)
        dose_ax.plot([], [], color=color, label=label)

    center_x, center_y = phantom["target_center_mm"]
    arrow_start = 0.9 * min(extent[1] - center_x, center_y - extent[2], extent[3] - center_y)
    selected_angles = beam_angles[np.flatnonzero(selection)]

    for angle in np.deg2rad(selected_angles):
        dose_ax.annotate(
            "",
            xy=(center_x + 0.6 * arrow_start * np.cos(angle), center_y + 0.6 * arrow_start * np.sin(angle)),
            xytext=(center_x + arrow_start * np.cos(angle), center_y + arrow_start * np.sin(angle)),
            arrowprops=dict(arrowstyle="->", color="deepskyblue", lw=2)
        )

    dose_ax.plot([], [], color="deepskyblue", label="Selected beam")

    dose_ax.set_xlim(extent[0], extent[1])
    dose_ax.set_ylim(extent[2], extent[3])
    dose_ax.set_xlabel("X Position (mm)")
    dose_ax.set_ylabel("Y Position (mm)")
    dose_ax.set_title(
        f"Optimal Plan: {beams_to_select} of {len(beam_angles)} Beams\n"
        f"Angles: {', '.join(f'{angle:g}°' for angle in selected_angles)}",
        fontsize=13
    )
    dose_ax.legend(loc="lower right", fontsize=8, facecolor="0.15", labelcolor="white", framealpha=0.85)

    dose_levels = np.linspace(0, dose.max() * 1.02, 300)

    histograms = [
        (phantom["target"], "tab:cyan", "Target"),
        (phantom["oar"], "tab:green", "Organ at risk"),
        (phantom["normal"], "tab:gray", "Healthy tissue")
    ]

    for mask, color, label in histograms:
        dvh_ax.plot(
            dose_levels,
            calculate_dose_volume_histogram(dose[mask], dose_levels),
            color=color,
            linewidth=2,
            label=label
        )

    dvh_ax.axvline(1.0, color="black", linestyle=":", linewidth=1, label="Prescription")
    dvh_ax.set_xlabel("Dose (fraction of prescription)")
    dvh_ax.set_ylabel("Volume Receiving at Least This Dose (%)")
    dvh_ax.set_title("Dose-Volume Histogram", fontsize=13)
    dvh_ax.grid(True, linestyle="--", alpha=0.4)
    dvh_ax.legend(loc="best")

    plt.tight_layout()

    if save:
        save_figure(fig, "optimal_plan.png")

    plt.show()
    plt.close(fig)


def plot_qaoa_results(qaoa_results, transpiled_costs, save=True):
    depths = [result["reps"] for result in qaoa_results]
    positions = np.arange(len(depths))
    width = 0.35

    fig, (probability_ax, gate_ax) = plt.subplots(1, 2, figsize=(14, 5))

    probability_ax.plot(
        depths,
        [result["approximation_ratio"] for result in qaoa_results],
        marker="s",
        linestyle="--",
        linewidth=2,
        label="Approximation ratio"
    )

    probability_ax.plot(
        depths,
        [result["feasible_probability"] for result in qaoa_results],
        marker="o",
        linewidth=2,
        label="P(feasible plan)"
    )

    probability_ax.plot(
        depths,
        [result["optimal_probability"] for result in qaoa_results],
        marker="o",
        linewidth=2,
        label="P(optimal plan)"
    )

    probability_ax.axhline(
        qaoa_results[0]["random_feasible_probability"],
        color="tab:orange",
        linestyle=":",
        label="Random guess: P(feasible)"
    )

    probability_ax.axhline(
        qaoa_results[0]["random_optimal_probability"],
        color="tab:green",
        linestyle=":",
        label="Random feasible guess: P(optimal)"
    )

    smallest_value = min(
        min(result["optimal_probability"] for result in qaoa_results),
        qaoa_results[0]["random_optimal_probability"]
    )

    probability_ax.set_yscale("log")
    probability_ax.set_ylim(max(smallest_value * 0.5, 1e-6), 1.5)
    probability_ax.set_xticks(depths)
    probability_ax.set_xlabel("QAOA Depth p")
    probability_ax.set_ylabel("Value (log scale)")
    probability_ax.set_title("QAOA Solution Quality", fontsize=13)
    probability_ax.grid(True, which="both", linestyle="--", alpha=0.3)
    probability_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)

    gate_ax.bar(
        positions - width / 2,
        [cost["all_to_all"]["two_qubit_gates"] for cost in transpiled_costs],
        width,
        label="All-to-all connectivity"
    )

    gate_ax.bar(
        positions + width / 2,
        [cost["heavy_hex"]["two_qubit_gates"] for cost in transpiled_costs],
        width,
        label="Heavy-hex layout"
    )

    gate_ax.set_xticks(positions, [f"p = {depth}" for depth in depths])
    gate_ax.set_ylabel("Two-Qubit (CZ) Gates")
    gate_ax.set_title("Hardware Cost After Transpilation", fontsize=13)
    gate_ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    gate_ax.legend(loc="best")

    plt.tight_layout()

    if save:
        save_figure(fig, "qaoa_results.png")

    plt.show()
    plt.close(fig)