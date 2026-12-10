#!/usr/bin/env python3
"""Play the H3 3D shear experiment using Clothilde's Polyscope viewer.

Place this file in python_code/examples/experiments/ and run it directly.
Both models are simulated independently and replayed in the same window.
The visible grid is the original physical quadrilateral mesh (no smoothing).
"""

import sys
import time
from pathlib import Path

import numpy as np
import polyscope as ps

HERE = Path(__file__).resolve()
PYTHON_CODE = HERE.parents[2]
if str(PYTHON_CODE) not in sys.path:
    sys.path.insert(0, str(PYTHON_CODE))

from implementation.Cloth import Cloth
from implementation.utils import createRectangularMesh

# Same experiment settings as exp_B_H3_shearing_3D.py.
NODES_PER_SIDE = 21
CLOTH_SIZE = 1.0
INITIAL_CURVATURE = 0.001
INITIAL_HEIGHT = 1.0

TOP_DISPLACEMENT = 0.15     # Translate the upper edge along +x.
TWIST_ANGLE_DEG = 30.0      # Rotate the upper edge about its local y-axis.
TOP_SHORTENING = 0.06       # Move the upper edge towards the fixed lower edge.

FRAME_DT = 1.0 / 60.0
SUB_STEPS = 8
LOADING_FRAMES = 120
HOLD_FRAMES = 40

STRETCH_COMPLIANCE = 1e-5
FOUR_POINT_SHEAR_COMPLIANCE = 1e-3
DIAGONAL_COMPLIANCE_FACTOR = 0.5

# Visualization only. None of these settings changes the simulation.
BLUE = (31 / 255, 119 / 255, 180 / 255)   # Matplotlib tab:blue
ORANGE = (1.0, 127 / 255, 14 / 255)      # Matplotlib tab:orange
OPACITY = 0.65                           # 1.0 = opaque; 0.0 = invisible.
EDGE_WIDTH = 1.2                         # 0.0 hides the mesh pattern.
DISPLAY_OFFSET = 0.003                    # Raise orange by 3 mm for visibility.
SPEED = 1.0                              # 1.0 = real-time playback.
REPEAT = True


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def top_edge_targets(initial_top, fraction):
    """Move the upper edge as a rigid line, not by stretching its nodes."""
    angle = fraction * np.deg2rad(TWIST_ANGLE_DEG)
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, 0.0, s],
                  [0.0, 1.0, 0.0],
                  [-s, 0.0, c]])

    centre = initial_top.mean(axis=0)
    targets = (initial_top - centre) @ R.T + centre
    targets[:, 0] += fraction * TOP_DISPLACEMENT
    targets[:, 1] -= fraction * TOP_SHORTENING
    return targets


def make_cloth(X, T, model):
    cloth = Cloth(X.copy(), T.copy(), shear_model=model, name=model)
    shear_compliance = FOUR_POINT_SHEAR_COMPLIANCE
    if model == "diagonal":
        shear_compliance *= DIAGONAL_COMPLIANCE_FACTOR

    cloth.setSimulatorParameters(
        dt=FRAME_DT, sub_steps=SUB_STEPS, tol=0.0075,
        rho=0.1, delta=0.0, alpha=1.0, beta=0.0,
        # Same as the H3 comparison: no gravity or bending.
        kappa=0.0, kappa_bnd=0.0,
        str=STRETCH_COMPLIANCE, shr=shear_compliance,
        slf=1e-4, mu_f=0.0, mu_s=0.0, thck=0.95, max_mov=0.10,
        eta_shr=0.005, shear_refresh=5,
    )

    # Compatibility with the original Cloth.py naming typo, as in H3.
    # Fix only this instance; no edits to Cloth.py are needed.
    if model == "four_point":
        for block in cloth.shear:
            if getattr(block, "model", None) == "four_points":
                block.model = "four_point"
    return cloth


def simulate_both():
    n = NODES_PER_SIDE
    X, T = createRectangularMesh(a=CLOTH_SIZE, b=CLOTH_SIZE,
                                  na=n, nb=n, h=INITIAL_CURVATURE)
    X[:, 2] += INITIAL_HEIGHT

    four_point = make_cloth(X, T, "four_point")
    diagonal = make_cloth(X, T, "diagonal")

    # Bottom edge remains fixed, top edge follows the same prescribed motion
    # in both simulations. Interior nodes deform freely in three dimensions.
    bottom_edge = np.arange(n)
    top_edge = np.arange((n - 1) * n, n * n)
    control = np.concatenate((bottom_edge, top_edge)).tolist()
    initial_targets = X[control].copy()
    initial_top = X[top_edge].copy()

    for frame in range(LOADING_FRAMES + HOLD_FRAMES):
        fraction = smoothstep((frame + 1) / LOADING_FRAMES)
        targets = initial_targets.copy()
        targets[n:] = top_edge_targets(initial_top, fraction)

        # Independent cloths, identical boundary motion; no interaction
        # or collision between the two models.
        for cloth in (four_point, diagonal):
            cloth.simulate(targets.copy(), control)
            if not np.isfinite(cloth.positions).all():
                raise RuntimeError(f"Non-finite state at frame {frame + 1}")

        if (frame + 1) % 20 == 0:
            print(f"Frame {frame + 1}/{LOADING_FRAMES + HOLD_FRAMES}")

    return four_point, diagonal, T


def show_movie(four_point, diagonal, faces):
    """Use the same Polyscope backend as Cloth.makeMovie()."""
    history_four = four_point.history_pos
    history_diag = diagonal.history_pos
    if len(history_four) != len(history_diag):
        raise ValueError("Both histories must have the same number of frames.")
    n_frames = len(history_four)

    # Small display-only offset avoids rendering artifacts when surfaces
    # coincide. It is never passed to Cloth.simulate() or added to history.
    offset = np.array([0.0, 0.0, DISPLAY_OFFSET])

    # Unlike calling makeMovie() twice, register both surfaces once and
    # advance their physical mesh positions with a shared callback.
    ps.init()
    ps.remove_all_structures()
    ps.set_up_dir("z_up")
    ps.set_ground_plane_mode("none")

    mesh_four = ps.register_surface_mesh(
        "Four-point (blue)", history_four[0], faces,
        color=BLUE, edge_color=tuple(0.55 * np.array(BLUE)),
        edge_width=EDGE_WIDTH, smooth_shade=False,
        transparency=OPACITY,
    )
    mesh_diag = ps.register_surface_mesh(
        "Diagonal (orange)", history_diag[0] + offset, faces,
        color=ORANGE, edge_color=tuple(0.55 * np.array(ORANGE)),
        edge_width=EDGE_WIDTH, smooth_shade=False,
        transparency=OPACITY,
    )

    # One playback clock: both cloths always show the same simulation time.
    start = None
    last_frame = -1

    def update():
        nonlocal start, last_frame
        now = time.perf_counter()
        if start is None:
            start = now
        elapsed = (now - start) * SPEED
        index = int(elapsed / FRAME_DT)
        frame = index % n_frames if REPEAT else min(index, n_frames - 1)

        if frame != last_frame:
            mesh_four.update_vertex_positions(history_four[frame])
            mesh_diag.update_vertex_positions(history_diag[frame] + offset)
            last_frame = frame

        if not REPEAT and index >= n_frames - 1:
            ps.clear_user_callback()

    ps.set_user_callback(update)
    try:
        ps.show()
    finally:
        ps.clear_user_callback()


if __name__ == "__main__":
    four_point, diagonal, faces = simulate_both()
    show_movie(four_point, diagonal, faces)
