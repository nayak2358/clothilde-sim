#!/usr/bin/env python3
"""Experiment IX-C: sliding of a cloth over a table edge.

The 1 m cloth starts flat and at rest, partially extending beyond
the edge of the table. Gravity forms the hanging section.

Produces two figures with LaTeX fonts, a CSV summary and an NPZ
file containing the initial/final physical-node positions.
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve()
PYTHON_CODE = HERE.parents[2]
if str(PYTHON_CODE) not in sys.path:
    sys.path.insert(0, str(PYTHON_CODE))

from implementation.Cloth import Cloth
from implementation.utils import createRectangularMesh


# Experimental parameters
N = 21
FRICTIONS = (0.0, 0.2, 0.5, 1.0)
FRAMES = 240
OUTPUT_DIRECTORY = HERE.parent / "exp_C_table_friction_results"
FRAME_DT = 1 / 60
TABLE_TOP = 0.75
TABLE_EDGE = 0.0


def make_cloth(mu):
    X, T = createRectangularMesh(a=1, b=1, na=N, nb=N, h=0.0)
    X[:, 0] -= 0.1
    X[:, 2] = TABLE_TOP + 0.95 / (2.05 * (N - 1)) + 1e-4
    # Collision radius: r = thck / (2.05 * (N - 1))
    # 1e-4: safety margin

    # Construct the reference metric, mass and bending operators
    # directly from the initial physical configuration.
    cloth = Cloth(X.copy(), T, shear_model="four_point")
    cloth.setSimulatorParameters(
        dt=FRAME_DT, sub_steps=8, tol=0.0075,
        rho=0.1, delta=0.1,  # rho=delta -> gravitational acceleration is 9.8 m/s^2
        alpha=0.2, beta=0.0,
        kappa=0.5e-4, kappa_bnd=0.05e-4,
        str=1e-6, shr=1e-3, slf=1e-4,
        mu_f=0.0, mu_s=0.0, thck=0.95,
        eta_shr=0.005,
    )

    cloth.addTable(
        center=[-0.70, 0.0, 0.675],
        dimensions=[1.40, 1.30, 0.15],
        mu=mu,
    )

    # All physical nodes must initially lie outside the enlarged table,
    # otherwise positional contact correction can create large velocities.
    gap = np.linalg.norm(
        X - np.clip(X, cloth.box_min, cloth.box_max), axis=1
    ) - cloth.rad
    if gap.min() < -1e-6:
        raise RuntimeError(
            f"Initial table penetration {gap.min():.6g} m; aborting."
        )
    return cloth, X


def run_case(mu, frames):
    cloth, initial = make_cloth(mu)
    edge = np.arange(0, N * N, N)  # Initially supported leftmost edge
    x_start = float(initial[edge, 0].mean())
    time = np.arange(frames + 1) * FRAME_DT
    displacement = np.zeros(frames + 1)
    edge_speed = np.zeros(frames + 1)

    for frame in range(frames):
        # Free evolution under gravity, without prescribed constraints.
        cloth.simulate(np.empty((0, 3)), [])
        p = cloth.positions
        v = cloth.velocities

        # Check for numerical instability.
        if not np.isfinite(p).all() or not np.isfinite(v).all():
            raise RuntimeError(f"Nonfinite state, mu={mu:g}, frame={frame + 1}")
        if p[:, 2].max() > TABLE_TOP + 0.50:
            raise RuntimeError(
                f"Unphysical upward launch, mu={mu:g}, frame={frame + 1}, "
                f"max z={p[:, 2].max():.3f} m. Do NOT use these plots."
            )

        # Horizontal displacement and mean nodal speed of the supported edge.
        displacement[frame + 1] = p[edge, 0].mean() - x_start
        # Mean nodeal speed
        # edge_speed[frame + 1] = np.mean(np.linalg.norm(v[edge], axis=1)) 
        # RMS nodeal speed
        edge_speed[frame + 1] = np.sqrt(np.mean(np.sum(v[edge]**2, axis=1))) 

        if frame == 0 or (frame + 1) % 60 == 0:
            print(f"mu={mu:g}, t={time[frame+1]:.2f}s, "
                  f"edge displacement={displacement[frame+1]:.4f}m, "
                  f"max z={p[:, 2].max():.3f}m")

    return dict(mu=mu, time=time, displacement=displacement,
                edge_speed=edge_speed, initial=initial,
                final=cloth.positions.copy())

def save(fig, out, name):
    # Vector PDF for the manuscript and high-resolution PNG for visualization.
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_results(results, out):

    # LaTeX formatting for axis labels, tick labels and legends.
    # Requires a working LaTeX installation.
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Figure 1: Horizontal displacement of the initially supported edge.
    fig, ax = plt.subplots(figsize=(5.0, 3.3), constrained_layout=True)
    for run in results:
        ax.plot(run["time"], run["displacement"], lw=1.8,
                label=rf"$\mu_t={run['mu']:g}$")

    ax.set(xlabel=r"Time $[\mathrm{s}]$",
           ylabel=r"Displacement of supported edge $[\mathrm{m}]$")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    save(fig, out, "C_edge_sliding_vs_time")

    ### Figure 2: Final centerline profiles projected onto the x-z plane.
    fig, ax = plt.subplots(figsize=(6.2, 3.8), constrained_layout=True)

    # Table cross-section.
    ax.plot([-1.40, 0, 0, -1.40, -1.40],
            [0.75, 0.75, 0.60, 0.60, 0.75],
            color="0.45", lw=1.5, label="Table")

    centerline = slice((N // 2) * N, (N // 2 + 1) * N)
    for run in results:
        # Native material order: do NOT sort by current x coordinate.
        p = run["final"][centerline]
        ax.plot(p[:, 0], p[:, 2], "o-", ms=2.1, lw=1.5,
                label=rf"$\mu_t={run['mu']:g}$")

    ax.set(xlabel=r"Horizontal coordinate $x$ $[\mathrm{m}]$",
           ylabel=r"Height $z$ $[\mathrm{m}]$")
    ax.set_xlim(-1.45, 0.45)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="lower left", ncol=2)
    save(fig, out, "C_final_centerline_profiles")
    
    ## Figure 3: RMS nodal speed plot
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)

    for run in results:
        ax.plot(
            run["time"],
            run["edge_speed"],
            lw=1.8,
            label=rf"$\mu_t={run['mu']:g}$"
        )

    ax.set_xlabel(r"Time $[\mathrm{s}]$")
    ax.set_ylabel(r"RMS nodal speed $[\mathrm{m/s}]$")
    ax.legend()
    ax.grid(alpha=0.25)
    save(fig, out, "C_edge_RMS_speed")


def main():
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    # Run an independent simulation for each friction coefficient.
    results = [run_case(mu, FRAMES) for mu in FRICTIONS]
    plot_results(results, OUTPUT_DIRECTORY)

    # Export final edge displacement and mean speed over the final second.
    with (OUTPUT_DIRECTORY / "C_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mu_table", "final_edge_displacement_m",
                         "mean_edge_speed_final_second_m_s"])
        for run in results:
            writer.writerow([run["mu"], run["displacement"][-1],
                             np.mean(run["edge_speed"][-min(60, FRAMES):])])

    # Save simulation data for subsequent analysis and plotting.
    np.savez_compressed(
        OUTPUT_DIRECTORY / "C_states.npz",
        mu=np.array([run["mu"] for run in results]),
        time=results[0]["time"],
        displacement=np.array([run["displacement"] for run in results]),
        initial_positions=results[0]["initial"],
        final_positions=np.array([run["final"] for run in results]),
    )

    print("Saved two figures (PDF/PNG), C_summary.csv, and C_states.npz")


if __name__ == "__main__":
    main()