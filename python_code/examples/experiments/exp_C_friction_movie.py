"""Experiment C, Polyscope movie using the actual Clothilde solver.

Place next to exp_B_shearing_movie.py in python_code/examples/experiments/.
The initially flat 25 cm overhang bends downward under gravity.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
PYTHON_CODE = HERE.parents[2]
if str(PYTHON_CODE) not in sys.path:
    sys.path.insert(0, str(PYTHON_CODE))

from implementation.Cloth import Cloth
from implementation.utils import createRectangularMesh


MU_TABLE = 0.5      # Compare 0, 0.2, 0.5, and 1 in separate runs
FRAMES = 240
n = 21

X, T = createRectangularMesh(a=1, b=1, na=n, nb=n, h=0.0)
X[:, 0] -= 0.1              # Initially 0.25 m extends past x=0
X[:, 2] = 0.75 + 0.95 / (2.05 * (n - 1)) + 1e-4
# thck: 0.95, # collision radius: r = thck / 2.05 (N - 1): As defined in Cloth.py
# 1e-4: safety margin

# Build material and bending operators from the ACTUAL initial state.
# Do not replace cloth.positions with a sharply bent shape afterward.
cloth = Cloth(X, T, shear_model="four_point")
cloth.setSimulatorParameters(
    dt=1/60,
    sub_steps=8,
    tol=0.0075,
    rho=0.1,
    delta=0.1,
    alpha=0.2,
    beta=0.0,
    kappa=0.5e-4,
    kappa_bnd=0.05e-4,
    str=1e-6,
    shr=1e-3,
    slf=1e-4,
    mu_f=0.0,
    mu_s=0.0,
    thck=0.95,
    eta_shr=0.005,
)
cloth.addTable(
    center=[-0.70, 0, 0.675],
    dimensions=[1.40, 1.30, 0.15],
    mu=MU_TABLE,
)

# Check that no collision particle starts within the table's contact shell.
gap = np.linalg.norm(
    X - np.clip(X, cloth.box_min, cloth.box_max), axis=1
) - cloth.rad
if gap.min() < -1e-6:
    raise RuntimeError(f"Initial collision penetration: {gap.min():.5f} m")

for frame in range(FRAMES):
    cloth.simulate(np.empty((0, 3)), [])
    if not np.isfinite(cloth.positions).all():
        raise RuntimeError(f"Invalid positions at frame {frame + 1}")
    if cloth.positions[:, 2].max() > 1.25:
        raise RuntimeError(
            f"Unphysical upward launch at frame {frame + 1}. "
            "Do not use this trajectory."
        )
    if frame == 0 or (frame + 1) % 10 == 0 or frame + 1 == FRAMES:
        print(f"Friction {MU_TABLE:g}: frame {frame + 1}/{FRAMES}")

cloth.makeMovie(speed=1, repeat=True, smooth=0)
