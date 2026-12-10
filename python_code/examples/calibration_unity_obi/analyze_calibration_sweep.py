#!/usr/bin/env python3
"""
Obi-referenced calibration analysis for Clothilde.

Expected hierarchy
------------------
calibration_unity_obi/
├── analyze_calibration_sweep.py
└── calibration_results/
    ├── clothilde/
    │   ├── clothilde_calibration_StretchPulse_str_1Em2_20261120_121816.csv
    │   ├── ...
    │   ├── clothilde_calibration_ShearPulse_....csv
    │   └── ...
    └── obi/
        ├── stretch_pulse.csv
        ├── shear_pulse.csv
        ├── cantilever_sag.csv
        └── cantilever_release.csv

Important
---------
- No command-line arguments are required.
- Clothilde files may have any filename. The experiment and parameter are
  read from the CSV contents.
- The script searches recursively, so extra subfolders are also OK.
- Experiments that are not yet available are skipped automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Paths: always relative to THIS Python file, not the terminal's cwd.
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
ROOT = HERE / "calibration_results"
CLOTHILDE_DIR = ROOT / "clothilde"
OBI_DIR = ROOT / "obi"
OUTPUT_DIR = ROOT / "analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Experiment definitions
# ---------------------------------------------------------------------------

CLOTH_SIZE = 0.7

MODES = [
    "StretchPulse",
    "ShearPulse",
    "CantileverSag",
    "CantileverRelease",
]

EXPECTED_PARAMETER = {
    "StretchPulse": "str",
    "ShearPulse": "shr",
    "CantileverSag": "kappa",
    "CantileverRelease": "alpha",
}

MODE_BASENAMES = {
    "StretchPulse": "stretch_pulse",
    "ShearPulse": "shear_pulse",
    "CantileverSag": "cantilever_sag",
    "CantileverRelease": "cantilever_release",
}


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass
class Run:
    path: Path
    simulator: str
    experiment: str
    parameter_name: str
    parameter_value: float
    times: np.ndarray
    uv: np.ndarray
    positions: np.ndarray       # (n_frames, n_nodes, 3)
    phases: np.ndarray


# ---------------------------------------------------------------------------
# File discovery / diagnostics
# ---------------------------------------------------------------------------

def print_directory_diagnostics() -> None:
    print("=" * 78)
    print("CALIBRATION DIRECTORY CHECK")
    print("=" * 78)
    print(f"Python file       : {Path(__file__).resolve()}")
    print(f"Script directory  : {HERE}")
    print(f"Results root      : {ROOT}")
    print(f"Clothilde folder  : {CLOTHILDE_DIR}")
    print(f"Obi folder        : {OBI_DIR}")
    print()

    print(f"Results root exists     : {ROOT.exists()}")
    print(f"Clothilde folder exists : {CLOTHILDE_DIR.exists()}")
    print(f"Obi folder exists       : {OBI_DIR.exists()}")
    print()


def find_csv_files(directory: Path) -> list[Path]:
    """Search recursively so nested folders also work."""
    if not directory.exists():
        return []
    return sorted(
        path for path in directory.rglob("*.csv")
        if path.is_file()
    )


def print_files(title: str, files: list[Path]) -> None:
    print(title)
    if not files:
        print("  [none]")
    else:
        for path in files:
            try:
                relative = path.relative_to(HERE)
            except ValueError:
                relative = path
            print(f"  {relative}")
    print()


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def _first_text(data: pd.DataFrame, column: str) -> str:
    values = data[column].dropna()
    if values.empty:
        return ""
    return str(values.iloc[0]).strip()


def _first_numeric(data: pd.DataFrame, column: str) -> float:
    values = pd.to_numeric(data[column], errors="coerce").dropna()
    if values.empty:
        return float("nan")
    return float(values.iloc[0])


def load_run(path: Path) -> Run:
    data = pd.read_csv(path)

    required = {
        "simulator",
        "experiment",
        "parameter_name",
        "parameter_value",
        "time_s",
        "phase",
        "node_index",
        "u",
        "v",
        "x",
        "y",
        "z",
    }

    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(
            f"Missing columns: {missing}\n"
            f"Available columns: {list(data.columns)}"
        )

    # Convert only the numeric fields required for analysis.
    for column in [
        "parameter_value",
        "time_s",
        "node_index",
        "u",
        "v",
        "x",
        "y",
        "z",
    ]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(
        subset=["time_s", "u", "v", "x", "y", "z"]
    ).copy()

    if data.empty:
        raise ValueError("CSV contains no valid trajectory rows.")

    # Keys are rounded only for robust matching between the two simulators.
    data["u_key"] = data["u"].round(6)
    data["v_key"] = data["v"].round(6)

    # One row per material node.
    node_table = (
        data[["u_key", "v_key", "u", "v"]]
        .drop_duplicates(["u_key", "v_key"])
        .sort_values(["u_key", "v_key"])
        .reset_index(drop=True)
    )

    key_to_node = {
        (float(row.u_key), float(row.v_key)): index
        for index, row in node_table.iterrows()
    }

    # Round time only for grouping frames. This avoids tiny float-format
    # differences from splitting one frame into multiple timestamps.
    data["time_key"] = data["time_s"].round(8)
    times = np.sort(data["time_key"].unique())
    time_to_frame = {
        float(value): index
        for index, value in enumerate(times)
    }

    positions = np.full(
        (len(times), len(node_table), 3),
        np.nan,
        dtype=float,
    )
    phases = np.empty(len(times), dtype=object)
    phases[:] = ""

    for row in data.itertuples(index=False):
        frame = time_to_frame[float(row.time_key)]
        node = key_to_node[
            (float(row.u_key), float(row.v_key))
        ]

        positions[frame, node] = [
            float(row.x),
            float(row.y),
            float(row.z),
        ]

        if phases[frame] == "":
            phases[frame] = str(row.phase).strip()

    if np.isnan(positions).any():
        missing_count = int(np.isnan(positions).any(axis=2).sum())
        raise ValueError(
            f"Trajectory is incomplete: {missing_count} node/frame "
            f"entries are missing."
        )

    return Run(
        path=path,
        simulator=_first_text(data, "simulator"),
        experiment=_first_text(data, "experiment"),
        parameter_name=_first_text(data, "parameter_name"),
        parameter_value=_first_numeric(data, "parameter_value"),
        times=times.astype(float),
        uv=node_table[["u", "v"]].to_numpy(dtype=float),
        positions=positions,
        phases=phases,
    )


# ---------------------------------------------------------------------------
# Coordinate / node correspondence
# ---------------------------------------------------------------------------

def normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1.0e-12:
        raise ValueError("Degenerate material direction.")
    return vector / norm


def reorder_candidate_like_reference(
    reference: Run,
    candidate: Run,
) -> Run:
    ref_keys = [
        (round(float(u), 6), round(float(v), 6))
        for u, v in reference.uv
    ]

    candidate_lookup = {
        (round(float(u), 6), round(float(v), 6)): index
        for index, (u, v) in enumerate(candidate.uv)
    }

    missing = [
        key for key in ref_keys
        if key not in candidate_lookup
    ]

    if missing:
        raise ValueError(
            f"{len(missing)} material nodes from Obi are missing in "
            f"the Clothilde file. First missing key: {missing[0]}"
        )

    order = [
        candidate_lookup[key]
        for key in ref_keys
    ]

    return Run(
        path=candidate.path,
        simulator=candidate.simulator,
        experiment=candidate.experiment,
        parameter_name=candidate.parameter_name,
        parameter_value=candidate.parameter_value,
        times=candidate.times.copy(),
        uv=candidate.uv[order].copy(),
        positions=candidate.positions[:, order, :].copy(),
        phases=candidate.phases.copy(),
    )


def express_in_material_frame(run: Run) -> Run:
    """
    Express positions in a frame reconstructed from the initial cloth.

    e_u: from u-min edge toward u-max edge
    e_v: along the fixed edge in increasing v
    e_n: cloth-normal direction at t=0

    This removes irrelevant world translation/rotation differences.
    """
    initial = run.positions[0]
    u = run.uv[:, 0]
    v = run.uv[:, 1]

    min_u = float(np.min(u))
    max_u = float(np.max(u))

    fixed_mask = np.isclose(u, min_u, atol=1e-6)
    moving_mask = np.isclose(u, max_u, atol=1e-6)

    if fixed_mask.sum() < 2 or moving_mask.sum() < 2:
        raise ValueError(
            "Could not identify the u-min/u-max material edges."
        )

    origin = initial[fixed_mask].mean(axis=0)

    e_u = normalize(
        initial[moving_mask].mean(axis=0) -
        initial[fixed_mask].mean(axis=0)
    )

    fixed_indices = np.flatnonzero(fixed_mask)
    low_v_index = fixed_indices[
        np.argmin(v[fixed_indices])
    ]
    high_v_index = fixed_indices[
        np.argmax(v[fixed_indices])
    ]

    e_v_raw = (
        initial[high_v_index] -
        initial[low_v_index]
    )
    e_v_raw = (
        e_v_raw -
        np.dot(e_v_raw, e_u) * e_u
    )
    e_v = normalize(e_v_raw)

    e_n = normalize(np.cross(e_u, e_v))
    
    # Both calibration cloths are initially horizontal in Unity.
    # Force the material normal to point toward Unity world +Y in both
    # simulators, regardless of mesh winding / OBJ mirroring.
    world_up = np.array([0.0, 1.0, 0.0])

    if np.dot(e_n, world_up) < 0.0:
        e_n = -e_n

    # Columns are the material-frame axes in world coordinates.
    basis = np.column_stack([e_u, e_v, e_n])

    local_positions = (
        run.positions - origin
    ) @ basis

    return Run(
        path=run.path,
        simulator=run.simulator,
        experiment=run.experiment,
        parameter_name=run.parameter_name,
        parameter_value=run.parameter_value,
        times=run.times.copy(),
        uv=run.uv.copy(),
        positions=local_positions,
        phases=run.phases.copy(),
    )


def resample_positions(
    source_times: np.ndarray,
    source_positions: np.ndarray,
    target_times: np.ndarray,
) -> np.ndarray:
    output = np.empty(
        (
            len(target_times),
            source_positions.shape[1],
            3,
        ),
        dtype=float,
    )

    for node in range(source_positions.shape[1]):
        for coordinate in range(3):
            output[:, node, coordinate] = np.interp(
                target_times,
                source_times,
                source_positions[:, node, coordinate],
            )

    return output


# ---------------------------------------------------------------------------
# Calibration metrics
# ---------------------------------------------------------------------------

def material_weights(uv: np.ndarray) -> np.ndarray:
    """
    Simple trapezoidal area weights for a regular rectangular grid.

    Interior = 1
    edge     = 1/2
    corner   = 1/4
    """
    u = uv[:, 0]
    v = uv[:, 1]

    min_u, max_u = float(np.min(u)), float(np.max(u))
    min_v, max_v = float(np.min(v)), float(np.max(v))

    weights = np.ones(len(uv), dtype=float)

    for i, (ui, vi) in enumerate(uv):
        if np.isclose(ui, min_u) or np.isclose(ui, max_u):
            weights[i] *= 0.5
        if np.isclose(vi, min_v) or np.isclose(vi, max_v):
            weights[i] *= 0.5

    return weights / weights.sum()


def weighted_shape_rmse(
    reference_positions: np.ndarray,
    candidate_positions: np.ndarray,
    weights: np.ndarray,
) -> float:
    squared_distance = np.sum(
        (candidate_positions - reference_positions) ** 2,
        axis=2,
    )

    frame_mse = squared_distance @ weights

    return float(
        np.sqrt(np.mean(frame_mse))
    )
    
def weighted_static_rmse(
    reference_shape: np.ndarray,
    candidate_shape: np.ndarray,
    weights: np.ndarray,
) -> float:
    """
    RMSE between two single static cloth configurations.

    reference_shape, candidate_shape:
        shape = (n_nodes, 3)
    """

    squared_distance = np.sum(
        (candidate_shape - reference_shape) ** 2,
        axis=1,
    )

    return float(
        np.sqrt(
            np.sum(weights * squared_distance)
        )
    )


def grid_positions(
    run: Run,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_u = np.sort(
        np.unique(np.round(run.uv[:, 0], 6))
    )
    unique_v = np.sort(
        np.unique(np.round(run.uv[:, 1], 6))
    )

    lookup = {
        (round(float(u), 6), round(float(v), 6)): index
        for index, (u, v) in enumerate(run.uv)
    }

    grid = np.empty(
        (
            len(run.times),
            len(unique_u),
            len(unique_v),
            3,
        ),
        dtype=float,
    )

    for i, u in enumerate(unique_u):
        for j, v in enumerate(unique_v):
            key = (
                round(float(u), 6),
                round(float(v), 6),
            )
            if key not in lookup:
                raise ValueError(
                    f"Material grid is not rectangular; missing {key}."
                )
            grid[:, i, j, :] = run.positions[:, lookup[key], :]

    return unique_u, unique_v, grid


def mean_axial_strain(run: Run) -> np.ndarray:
    _, _, grid = grid_positions(run)

    # Adjacent edges in the material-u direction.
    initial_lengths = np.linalg.norm(
        grid[0, 1:, :, :] - grid[0, :-1, :, :],
        axis=2,
    )

    current_lengths = np.linalg.norm(
        grid[:, 1:, :, :] - grid[:, :-1, :, :],
        axis=3,
    )

    strain = (
        current_lengths /
        np.maximum(initial_lengths[None, :, :], 1.0e-12)
        - 1.0
    )

    return strain.mean(axis=(1, 2))


def center_angle_degrees(run: Run) -> np.ndarray:
    _, _, grid = grid_positions(run)

    i = grid.shape[1] // 2
    j = grid.shape[2] // 2

    d_u = (
        grid[:, i + 1, j, :] -
        grid[:, i - 1, j, :]
    )
    d_v = (
        grid[:, i, j + 1, :] -
        grid[:, i, j - 1, :]
    )

    denominator = (
        np.linalg.norm(d_u, axis=1) *
        np.linalg.norm(d_v, axis=1)
        + 1.0e-12
    )

    cosine = (
        np.sum(d_u * d_v, axis=1) /
        denominator
    )

    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def free_edge_normal_coordinate(run: Run) -> np.ndarray:
    max_u = float(np.max(run.uv[:, 0]))
    free_mask = np.isclose(
        run.uv[:, 0],
        max_u,
        atol=1e-6,
    )

    # Coordinate 2 is the initial cloth-normal direction after alignment.
    return run.positions[:, free_mask, 2].mean(axis=1)


def interpolate_feature(
    source_times: np.ndarray,
    source_feature: np.ndarray,
    target_times: np.ndarray,
) -> np.ndarray:
    return np.interp(
        target_times,
        source_times,
        source_feature,
    )


def evaluate_candidate(
    mode: str,
    reference_raw: Run,
    candidate_raw: Run,
) -> dict[str, float]:

    # Match Clothilde nodes to Obi using material coordinates (u,v).
    candidate_raw = reorder_candidate_like_reference(
        reference_raw,
        candidate_raw,
    )

    # Express each simulation in its own initial material frame.
    reference = express_in_material_frame(reference_raw)
    candidate = express_in_material_frame(candidate_raw)

    start_time = max(
        float(reference.times[0]),
        float(candidate.times[0]),
    )

    end_time = min(
        float(reference.times[-1]),
        float(candidate.times[-1]),
    )

    if end_time <= start_time:
        raise ValueError(
            "The two runs have no overlapping time interval."
        )

    # Use Obi timestamps as the common comparison timestamps.
    ref_mask = (
        (reference.times >= start_time - 1e-9) &
        (reference.times <= end_time + 1e-9)
    )

    common_times = reference.times[ref_mask]

    ref_positions = reference.positions[ref_mask]

    candidate_positions = resample_positions(
        candidate.times,
        candidate.positions,
        common_times,
    )

    weights = material_weights(reference.uv)

    # ================================================================
    # CANTILEVER SAG
    #
    # kappa should be identified from STATIC EQUILIBRIUM SHAPE.
    # Do not compare the transient.
    # ================================================================

    if mode == "CantileverSag":

        final_window_start = end_time - 1.0

        final_mask = (
            common_times >= final_window_start
        )

        # Mean each physical node over the final second.
        reference_equilibrium = np.mean(
            ref_positions[final_mask],
            axis=0,
        )

        candidate_equilibrium = np.mean(
            candidate_positions[final_mask],
            axis=0,
        )

        # This is the bending-calibration metric.
        shape_rmse = weighted_static_rmse(
            reference_equilibrium,
            candidate_equilibrium,
            weights,
        )

        # Free-edge position is retained only as a descriptive metric.
        max_u = np.max(reference.uv[:, 0])

        free_edge = np.isclose(
            reference.uv[:, 0],
            max_u,
            atol=1e-6,
        )

        reference_free_edge = np.mean(
            reference_equilibrium[
                free_edge, 2
            ]
        )

        candidate_free_edge = np.mean(
            candidate_equilibrium[
                free_edge, 2
            ]
        )

        feature_rmse = abs(
            candidate_free_edge -
            reference_free_edge
        )

        # IMPORTANT:
        # kappa is selected ONLY from equilibrium full-field shape.
        position_term = shape_rmse / CLOTH_SIZE
        feature_term = feature_rmse / 0.20

        total_loss = position_term

        return {
            "shape_rmse_m": shape_rmse,
            "feature_rmse": feature_rmse,
            "position_term": position_term,
            "feature_term": feature_term,
            "loss": total_loss,
        }

    # ================================================================
    # CANTILEVER RELEASE
    #
    # alpha should be identified from POST-RELEASE DYNAMICS.
    #
    # Remove the absolute release configuration so that any small
    # static-shape mismatch remaining after kappa calibration does not
    # dominate damping calibration.
    # ================================================================

    if mode == "CantileverRelease":

        # Your current timing:
        #
        # 0--5 s     settle
        # 5--5.5 s   lift
        # 5.5--6 s   hold
        # 6 s        release
        #
        release_time = 6.0

        ringdown_mask = (
            common_times >= release_time
        )

        if not np.any(ringdown_mask):
            raise ValueError(
                "No post-release samples found."
            )

        # Obtain each simulator's configuration exactly at release.
        reference_release = resample_positions(
            reference.times,
            reference.positions,
            np.array([release_time]),
        )[0]

        candidate_release = resample_positions(
            candidate.times,
            candidate.positions,
            np.array([release_time]),
        )[0]

        # Compare displacement FROM the release configuration.
        reference_displacement = (
            ref_positions[ringdown_mask]
            - reference_release[None, :, :]
        )

        candidate_displacement = (
            candidate_positions[ringdown_mask]
            - candidate_release[None, :, :]
        )

        shape_rmse = weighted_shape_rmse(
            reference_displacement,
            candidate_displacement,
            weights,
        )

        # ------------------------------------------------------------
        # Secondary damping metric:
        # free-edge displacement relative to its release position.
        # ------------------------------------------------------------

        max_u = np.max(reference.uv[:, 0])

        free_edge = np.isclose(
            reference.uv[:, 0],
            max_u,
            atol=1e-6,
        )

        reference_free_release = np.mean(
            reference_release[
                free_edge, 2
            ]
        )

        candidate_free_release = np.mean(
            candidate_release[
                free_edge, 2
            ]
        )

        reference_free_motion = (
            np.mean(
                ref_positions[
                    ringdown_mask
                ][:, free_edge, 2],
                axis=1,
            )
            - reference_free_release
        )

        candidate_free_motion = (
            np.mean(
                candidate_positions[
                    ringdown_mask
                ][:, free_edge, 2],
                axis=1,
            )
            - candidate_free_release
        )

        feature_rmse = float(
            np.sqrt(
                np.mean(
                    (
                        candidate_free_motion
                        - reference_free_motion
                    ) ** 2
                )
            )
        )

        position_term = (
            shape_rmse / CLOTH_SIZE
        )

        feature_term = (
            feature_rmse / 0.20
        )

        # For damping, both full-field motion and the free-edge
        # ring-down are useful.
        total_loss = (
            position_term
            + 0.25 * feature_term
        )

        return {
            "shape_rmse_m": shape_rmse,
            "feature_rmse": feature_rmse,
            "position_term": position_term,
            "feature_term": feature_term,
            "loss": total_loss,
        }

    # ================================================================
    # STRETCH / SHEAR
    # Keep current behavior.
    # ================================================================

    shape_rmse = weighted_shape_rmse(
        ref_positions,
        candidate_positions,
        weights,
    )

    position_term = (
        shape_rmse / CLOTH_SIZE
    )

    if mode == "StretchPulse":

        reference_feature_all = (
            mean_axial_strain(reference)
        )

        candidate_feature_all = (
            mean_axial_strain(candidate)
        )

        feature_scale = 0.05

    elif mode == "ShearPulse":

        reference_feature_all = (
            center_angle_degrees(reference)
        )

        candidate_feature_all = (
            center_angle_degrees(candidate)
        )

        feature_scale = 10.0

    else:
        raise ValueError(
            f"Unknown calibration mode: {mode}"
        )

    reference_feature = np.interp(
        common_times,
        reference.times,
        reference_feature_all,
    )

    candidate_feature = np.interp(
        common_times,
        candidate.times,
        candidate_feature_all,
    )

    feature_rmse = float(
        np.sqrt(
            np.mean(
                (
                    candidate_feature
                    - reference_feature
                ) ** 2
            )
        )
    )

    feature_term = (
        feature_rmse / feature_scale
    )

    total_loss = (
        position_term
        + 0.25 * feature_term
    )

    return {
        "shape_rmse_m": shape_rmse,
        "feature_rmse": feature_rmse,
        "position_term": position_term,
        "feature_term": feature_term,
        "loss": total_loss,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def feature_for_plot(
    mode: str,
    run_raw: Run,
) -> tuple[np.ndarray, str]:

    run = express_in_material_frame(run_raw)

    if mode == "StretchPulse":
        return (
            mean_axial_strain(run),
            r"Mean axial strain $\bar{\epsilon}_u$",
        )

    if mode == "ShearPulse":
        return (
            center_angle_degrees(run),
            r"Center angle $\theta_c$ [deg]",
        )

    if mode == "CantileverSag":
        return (
            free_edge_normal_coordinate(run),
            r"Mean free-edge normal coordinate [m]",
        )

    if mode == "CantileverRelease":

        release_time = 6.0

        free_edge_position = (
            free_edge_normal_coordinate(run)
        )

        release_position = np.interp(
            release_time,
            run.times,
            free_edge_position,
        )

        return (
            free_edge_position - release_position,
            r"Free-edge displacement from release [m]",
        )

    raise ValueError(
        f"Unknown mode: {mode}"
    )


def make_plot(
    mode: str,
    reference: Run,
    candidates: list[Run],
    results: list[dict[str, float]],
) -> None:
    best_index = int(
        np.argmin([item["loss"] for item in results])
    )
    best_candidate = candidates[best_index]

    parameter_values = np.array(
        [item.parameter_value for item in candidates],
        dtype=float,
    )
    losses = np.array(
        [item["loss"] for item in results],
        dtype=float,
    )

    order = np.argsort(parameter_values)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(8.5, 3.6),
    )

    # Calibration loss vs sampled parameter.
    axes[0].plot(
        parameter_values[order],
        losses[order],
        marker="o",
    )
    axes[0].scatter(
        [best_candidate.parameter_value],
        [results[best_index]["loss"]],
        marker="*",
        s=130,
        zorder=5,
        label="Best sampled",
    )

    positive = parameter_values > 0
    if (
        np.all(positive) and
        parameter_values.max() / parameter_values.min() >= 20
    ):
        axes[0].set_xscale("log")

    axes[0].set_xlabel(best_candidate.parameter_name)
    axes[0].set_ylabel("Normalized calibration loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(frameon=False)

    # Interpretable feature curve.
    ref_feature, feature_label = feature_for_plot(
        mode,
        reference,
    )
    best_feature, _ = feature_for_plot(
        mode,
        best_candidate,
    )

    axes[1].plot(
        reference.times,
        ref_feature,
        label="Obi reference",
    )
    axes[1].plot(
        best_candidate.times,
        best_feature,
        linestyle="--",
        label=(
            f"Clothilde "
            f"({best_candidate.parameter_name}="
            f"{best_candidate.parameter_value:.3g})"
        ),
    )

    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel(feature_label)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(frameon=False)

    fig.suptitle(mode)
    fig.tight_layout()

    base = MODE_BASENAMES[mode] + "_calibration"

    fig.savefig(
        OUTPUT_DIR / f"{base}.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        OUTPUT_DIR / f"{base}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print_directory_diagnostics()

    clothilde_files = find_csv_files(CLOTHILDE_DIR)
    obi_files = find_csv_files(OBI_DIR)

    print_files("Clothilde CSV files found:", clothilde_files)
    print_files("Obi CSV files found:", obi_files)

    if not clothilde_files:
        print(
            "ERROR: No Clothilde CSV files were found.\n\n"
            "The script is looking recursively under:\n"
            f"  {CLOTHILDE_DIR}\n\n"
            "Your expected hierarchy is:\n"
            "  calibration_unity_obi/\n"
            "    analyze_calibration_sweep.py\n"
            "    calibration_results/\n"
            "      clothilde/\n"
            "        <CSV files>\n"
            "      obi/\n"
            "        <CSV files>\n"
        )
        return

    if not obi_files:
        print(
            "ERROR: No Obi CSV files were found under:\n"
            f"  {OBI_DIR}"
        )
        return

    # Load every CSV independently. A bad file does not prevent other files
    # from being analyzed.
    clothilde_runs: list[Run] = []
    obi_runs: list[Run] = []

    print("=" * 78)
    print("LOADING CLOTHILDE FILES")
    print("=" * 78)

    for path in clothilde_files:
        try:
            run = load_run(path)
            clothilde_runs.append(run)
            print(
                f"[OK] {path.name}\n"
                f"     experiment      = {run.experiment}\n"
                f"     parameter       = {run.parameter_name}\n"
                f"     parameter value = {run.parameter_value:.10g}\n"
                f"     frames          = {len(run.times)}\n"
                f"     material nodes  = {len(run.uv)}"
            )
        except Exception as error:
            print(
                f"[FAILED] {path.name}\n"
                f"         {type(error).__name__}: {error}"
            )

    print()
    print("=" * 78)
    print("LOADING OBI FILES")
    print("=" * 78)

    for path in obi_files:
        try:
            run = load_run(path)
            obi_runs.append(run)
            print(
                f"[OK] {path.name}\n"
                f"     experiment      = {run.experiment}\n"
                f"     frames          = {len(run.times)}\n"
                f"     material nodes  = {len(run.uv)}"
            )
        except Exception as error:
            print(
                f"[FAILED] {path.name}\n"
                f"         {type(error).__name__}: {error}"
            )

    if not clothilde_runs:
        print("\nNo valid Clothilde CSV could be loaded.")
        return

    if not obi_runs:
        print("\nNo valid Obi CSV could be loaded.")
        return

    summary_rows: list[dict[str, object]] = []

    # Analyze whichever modes are currently available. You do NOT need to
    # comment out later modes while fitting str.
    for mode in MODES:
        print()
        print("=" * 78)
        print(f"ANALYZING {mode}")
        print("=" * 78)

        references = [
            run for run in obi_runs
            if run.experiment.strip() == mode
        ]

        candidates = [
            run for run in clothilde_runs
            if run.experiment.strip() == mode
        ]

        if not references:
            print(f"[SKIP] No Obi reference for {mode}.")
            continue

        if not candidates:
            print(f"[SKIP] No Clothilde candidates for {mode}.")
            continue

        if len(references) > 1:
            print(
                f"[WARNING] Found {len(references)} Obi files for {mode}; "
                f"using {references[0].path.name}"
            )

        reference = references[0]
        expected_parameter = EXPECTED_PARAMETER[mode]

        valid_candidates = []
        for candidate in candidates:
            if candidate.parameter_name.strip() != expected_parameter:
                print(
                    f"[IGNORE] {candidate.path.name}: "
                    f"parameter_name='{candidate.parameter_name}', "
                    f"expected '{expected_parameter}'."
                )
                continue

            if not np.isfinite(candidate.parameter_value):
                print(
                    f"[IGNORE] {candidate.path.name}: "
                    "parameter_value is not numeric."
                )
                continue

            valid_candidates.append(candidate)

        candidates = valid_candidates

        if not candidates:
            print(
                f"[SKIP] No valid '{expected_parameter}' candidates."
            )
            continue

        evaluated_candidates: list[Run] = []
        results: list[dict[str, float]] = []

        for candidate in candidates:
            try:
                result = evaluate_candidate(
                    mode,
                    reference,
                    candidate,
                )
                evaluated_candidates.append(candidate)
                results.append(result)
            except Exception as error:
                print(
                    f"[FAILED] {candidate.path.name}\n"
                    f"         {type(error).__name__}: {error}"
                )

        candidates = evaluated_candidates

        if not candidates:
            print("[SKIP] All candidate evaluations failed.")
            continue

        best_index = int(
            np.argmin([item["loss"] for item in results])
        )

        print()
        print("Candidate results:")
        print(
            f"{'parameter':>14}  "
            f"{'shape RMSE [m]':>16}  "
            f"{'feature RMSE':>14}  "
            f"{'loss':>12}"
        )
        print("-" * 64)

        order = np.argsort(
            [candidate.parameter_value for candidate in candidates]
        )

        for index in order:
            candidate = candidates[index]
            result = results[index]

            best_marker = "  <-- BEST" if index == best_index else ""

            print(
                f"{candidate.parameter_value:14.7g}  "
                f"{result['shape_rmse_m']:16.7g}  "
                f"{result['feature_rmse']:14.7g}  "
                f"{result['loss']:12.7g}"
                f"{best_marker}"
            )

            summary_rows.append(
                {
                    "experiment": mode,
                    "parameter_name": candidate.parameter_name,
                    "parameter_value": candidate.parameter_value,
                    "shape_rmse_m": result["shape_rmse_m"],
                    "feature_rmse": result["feature_rmse"],
                    "position_term": result["position_term"],
                    "feature_term": result["feature_term"],
                    "loss": result["loss"],
                    "is_best_sampled": index == best_index,
                    "file": candidate.path.name,
                }
            )

        best = candidates[best_index]
        best_result = results[best_index]

        print()
        print(
            f"BEST {mode}: "
            f"{best.parameter_name} = {best.parameter_value:.10g}"
        )
        print(
            f"loss = {best_result['loss']:.10g}"
        )

        make_plot(
            mode,
            reference,
            candidates,
            results,
        )

    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        summary_path = OUTPUT_DIR / "calibration_summary.csv"

        summary.to_csv(
            summary_path,
            index=False,
        )

        print()
        print("=" * 78)
        print("ANALYSIS COMPLETE")
        print("=" * 78)
        print(f"Summary: {summary_path}")
        print(f"Figures: {OUTPUT_DIR}")
    else:
        print()
        print(
            "No complete calibration mode could be analyzed.\n"
            "Read the [OK], [FAILED], and [SKIP] messages above: "
            "they identify exactly whether the issue is file loading, "
            "experiment naming, parameter naming, or node correspondence."
        )


if __name__ == "__main__":
    main()
