#!/usr/bin/env python3
"""H3: comparison of four-point and diagonal shear under 3D deformation.

Place in python_code/examples/experiments/ and run once for each shear model.
The lower edge is fixed. The upper edge is translated sideways, twisted out
of plane, and moved slightly towards the lower edge to accommodate the twist.
Final configurations are overlaid in the xy, xz and yz planes.
"""

import csv
import inspect
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# -----------------------------------------------------------------------------
# Repository imports
# -----------------------------------------------------------------------------

HERE = Path(__file__).resolve()
PYTHON_CODE = HERE.parents[2]

if str(PYTHON_CODE) not in sys.path:
    sys.path.insert(0, str(PYTHON_CODE))

from implementation.Cloth import Cloth
from implementation.utils import createRectangularMesh

# -----------------------------------------------------------------------------
# Experiment settings (same material and solver settings as the uploaded H3)
# -----------------------------------------------------------------------------

NODES_PER_SIDE = 21
CLOTH_SIZE = 1.0
INITIAL_CURVATURE = 0.001
INITIAL_HEIGHT = 1.0

# Motion of the upper edge, initially parallel to the x-axis.
TOP_DISPLACEMENT = 0.15      # Translate the edge along +x (in-plane shear).
TWIST_ANGLE_DEG = 30.0       # Rotate about y through the edge's own centre.
TOP_SHORTENING = 0.06        # Move the edge along -y to accommodate the twist.

FRAME_DT = 1.0 / 60.0
SUB_STEPS = 8
SOLVER_TOLERANCE = 0.0075
LOADING_FRAMES = 120
HOLD_FRAMES = 40

STRETCH_COMPLIANCE = 1.0e-5
FOUR_POINT_SHEAR_COMPLIANCE = 1.0e-3
DIAGONAL_COMPLIANCE_FACTOR = 0.5
ETA_SHEAR = 0.005
SHEAR_JACOBIAN_REFRESH = 5

OUTPUT_DIRECTORY = HERE.parent / "exp_B_H3_3D_results"

# -----------------------------------------------------------------------------
# LaTeX plotting (same style as the uploaded H3)
# -----------------------------------------------------------------------------


def configure_latex_plots():
    if shutil.which("latex") is None:
        raise RuntimeError("A LaTeX installation is required for the figures.")

    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath}",
        "font.size": 16,
        "axes.labelsize": 20,
        "axes.titlesize": 20,
        "figure.titlesize": 16,
        "legend.fontsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "axes.linewidth": 2.0,
    })


def save_figure(figure, filename):
    figure.savefig(OUTPUT_DIRECTORY / f"{filename}.pdf", bbox_inches="tight")
    figure.savefig(OUTPUT_DIRECTORY / f"{filename}.png", dpi=300,
                   bbox_inches="tight")
    plt.close(figure)

# -----------------------------------------------------------------------------
# Prescribed 3D motion and deformation metrics
# -----------------------------------------------------------------------------


def smoothstep(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def top_edge_targets(initial_top, fraction):
    """Rigidly transform the upper edge, preserving its material edge lengths.

    +x translation induces in-plane shear. Rotation about the y-axis causes
    the two sides of the upper edge to move up and down in z, respectively.
    A small -y translation provides slack for the three-dimensional motion.
    The centre of rotation is the initial centre of the upper edge.
    """
    angle = fraction * np.deg2rad(TWIST_ANGLE_DEG)
    c, s = np.cos(angle), np.sin(angle)

    R = np.array([
        [ c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ])

    centre = initial_top.mean(axis=0)

    # The vertices are stored as row vectors, hence multiplication by R.T.
    targets = (initial_top - centre) @ R.T + centre

    # Translate the entire rotated edge, rather than stretching individual nodes.
    targets[:, 0] += fraction * TOP_DISPLACEMENT
    targets[:, 1] -= fraction * TOP_SHORTENING
    return targets


def material_edges(n):
    horizontal = [(j * n + i, j * n + i + 1)
                  for j in range(n) for i in range(n - 1)]
    vertical = [(j * n + i, (j + 1) * n + i)
                for j in range(n - 1) for i in range(n)]
    return np.asarray(horizontal + vertical, dtype=int)


def rms_edge_strain(positions, reference, n):
    edges = material_edges(n)
    current_lengths = np.linalg.norm(
        positions[edges[:, 1]] - positions[edges[:, 0]], axis=1)
    reference_lengths = np.linalg.norm(
        reference[edges[:, 1]] - reference[edges[:, 0]], axis=1)
    strain = current_lengths / reference_lengths - 1.0
    return float(np.sqrt(np.mean(strain**2)))

# -----------------------------------------------------------------------------
# Clothilde setup
# -----------------------------------------------------------------------------


def configure_cloth(cloth, model):
    shear_compliance = FOUR_POINT_SHEAR_COMPLIANCE
    if model == "diagonal":
        shear_compliance *= DIAGONAL_COMPLIANCE_FACTOR

    parameters = dict(
        dt=FRAME_DT, sub_steps=SUB_STEPS, tol=SOLVER_TOLERANCE,
        rho=0.1, delta=0.0, alpha=1.0, beta=0.0,
        # As in the original H3, disable gravity and bending to isolate
        # the stretching/shearing formulation, now under 3D loading.
        kappa=0.0, kappa_bnd=0.0,
        str=STRETCH_COMPLIANCE, shr=shear_compliance,
        # No table; friction is zero. Collision routines remain available.
        slf=1.0e-4, mu_f=0.0, mu_s=0.0, thck=0.95, max_mov=0.10,
    )

    signature = inspect.signature(cloth.setSimulatorParameters)
    if "eta_shr" in signature.parameters:
        parameters["eta_shr"] = ETA_SHEAR
    if "shear_refresh" in signature.parameters:
        parameters["shear_refresh"] = SHEAR_JACOBIAN_REFRESH

    cloth.setSimulatorParameters(**parameters)

    # Compatibility with Cloth.py versions where Shear.model is "four_points"
    # but simulate() checks for "four_point". Without this correction, the
    # regularization eta_shr is omitted from the four-point convergence error.
    # This changes the instance only, not the repository implementation.
    if model == "four_point":
        for block in cloth.shear:
            if getattr(block, "model", None) == "four_points":
                block.model = "four_point"
                print("Using the regularized four-point convergence criterion.")


def run_one_simulation(model):
    n = NODES_PER_SIDE
    X0, T = createRectangularMesh(a=CLOTH_SIZE, b=CLOTH_SIZE,
                                  na=n, nb=n, h=INITIAL_CURVATURE)
    X0[:, 2] += INITIAL_HEIGHT

    cloth = Cloth(X0.copy(), T.copy(), name=f"shear_3D_{model}",
                  shear_model=model)
    configure_cloth(cloth, model)

    # Fix all vertices along the lower edge (y = -L/2).
    # Prescribe the motion of the upper edge (y = +L/2).
    # All other vertices are free to deform in three dimensions.
    bottom_edge = np.arange(n)
    top_edge = np.arange((n - 1) * n, n * n)
    controlled_nodes = np.concatenate((bottom_edge, top_edge))
    control = controlled_nodes.tolist()
    initial_targets = X0[controlled_nodes].copy()
    initial_top = X0[top_edge].copy()

    for frame in range(LOADING_FRAMES):
        fraction = smoothstep((frame + 1) / LOADING_FRAMES)
        targets = initial_targets.copy()
        targets[n:] = top_edge_targets(initial_top, fraction)
        cloth.simulate(targets.copy(), control)

        if not np.isfinite(cloth.positions).all():
            raise RuntimeError(f"Non-finite positions: {model}, frame {frame + 1}")

    # Hold the prescribed boundary configuration while the cloth settles.
    final_targets = initial_targets.copy()
    final_targets[n:] = top_edge_targets(initial_top, 1.0)
    for _ in range(HOLD_FRAMES):
        cloth.simulate(final_targets.copy(), control)

    positions = cloth.positions.copy()
    if not np.isfinite(positions).all() or not np.isfinite(cloth.velocities).all():
        raise RuntimeError(f"Non-finite final state: {model}")

    # These are 3D metrics, evaluated before projecting onto any viewing plane.
    return dict(model=model, positions=positions, reference=X0, faces=T,
                rms_edge_strain=rms_edge_strain(positions, X0, n),
                rms_target_error_m=float(np.sqrt(np.mean(np.sum(
                    (positions[controlled_nodes] - final_targets)**2, axis=1)))),
                rms_final_speed_m_s=float(np.sqrt(np.mean(np.sum(
                    cloth.velocities**2, axis=1)))))

# -----------------------------------------------------------------------------
# Plot the final configurations as overlaid 2D grids, as in H3.
# -----------------------------------------------------------------------------


def draw_grid(axis, result, color, label, linestyle, coordinates):
    n = NODES_PER_SIDE
    a, b = coordinates
    grid = result["positions"].reshape(n, n, 3)

    for row in range(n):
        axis.plot(grid[row, :, a], grid[row, :, b], color=color,
                  linestyle=linestyle, label=label if row == 0 else None)

    for column in range(n):
        axis.plot(grid[:, column, a], grid[:, column, b], color=color,
                  linestyle=linestyle)


def plot_projection(four_point, diagonal, coordinates, rms_difference):
    names = ("x", "y", "z")
    a, b = coordinates
    plane = names[a] + names[b]

    figure, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
    draw_grid(ax, four_point, "tab:blue", "Four-point", "-", coordinates)
    draw_grid(ax, diagonal, "tab:orange", "Diagonal", "--", coordinates)

    # Use common limits for both models and equal physical scaling of the axes.
    all_positions = np.vstack((four_point["positions"], diagonal["positions"]))
    for coordinate, setter in ((a, ax.set_xlim), (b, ax.set_ylim)):
        lower = all_positions[:, coordinate].min()
        upper = all_positions[:, coordinate].max()
        padding = 0.05 * max(upper - lower, CLOTH_SIZE)
        setter(lower - padding, upper + padding)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(rf"${names[a]}$ [m]")
    ax.set_ylabel(rf"${names[b]}$ [m]")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right")
    figure.suptitle(
        rf"3D shear: ${names[a]}$-${names[b]}$ projection at $N={NODES_PER_SIDE}$"
        "\n"
        rf"RMS 3D configuration difference: "
        rf"${1000 * rms_difference:.2f}\,\mathrm{{mm}}$"
    )
    save_figure(figure, f"shearing_3D_{plane}_N{NODES_PER_SIDE}")

# -----------------------------------------------------------------------------
# Main experiment: one run per model, no repeated timing benchmark.
# -----------------------------------------------------------------------------


def main():
    configure_latex_plots()
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    print("Running four-point model")
    four_point = run_one_simulation("four_point")
    print("Running diagonal model")
    diagonal = run_one_simulation("diagonal")

    # Compare corresponding physical vertices using their complete 3D positions.
    difference = np.linalg.norm(four_point["positions"] - diagonal["positions"],
                                axis=1)
    rms_difference = float(np.sqrt(np.mean(difference**2)))
    maximum_difference = float(np.max(difference))

    # Retain the original xy projection and add two orthogonal views.
    for coordinates in ((0, 1), (0, 2), (1, 2)):
        plot_projection(four_point, diagonal, coordinates, rms_difference)

    with (OUTPUT_DIRECTORY / "shearing_3D_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "nodes_per_side", "rms_edge_strain",
                         "rms_target_error_m", "rms_final_speed_m_s",
                         "rms_model_difference_m", "maximum_model_difference_m"])
        for result in (four_point, diagonal):
            writer.writerow([result["model"], NODES_PER_SIDE,
                             result["rms_edge_strain"], result["rms_target_error_m"],
                             result["rms_final_speed_m_s"], rms_difference,
                             maximum_difference])
            print(f"{result['model']}: RMS edge strain = "
                  f"{100 * result['rms_edge_strain']:.4f}%")
            print(f"  RMS boundary target error = {1000 * result['rms_target_error_m']:.3f} mm")
            print(f"  RMS final speed = {result['rms_final_speed_m_s']:.3e} m/s")

    np.savez_compressed(
        OUTPUT_DIRECTORY / "shearing_3D_states.npz",
        reference_positions=four_point["reference"], faces=four_point["faces"],
        four_point_positions=four_point["positions"],
        diagonal_positions=diagonal["positions"],
    )

    print(f"RMS 3D configuration difference: {1000 * rms_difference:.3f} mm")
    print(f"Maximum nodal difference: {1000 * maximum_difference:.3f} mm")
    print(f"Results saved in: {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
