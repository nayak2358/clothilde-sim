#!/usr/bin/env python3
"""
Compare Clothilde self-contact parameter sweeps against fixed Obi references.

Expected hierarchy
------------------
self_collision_calibration/
├── analyze_self_collision_calibration.py
└── calibration_results/
    ├── clothilde/
    │   ├── layer_compression/
    │   │   └── *.csv
    │   └── layer_sliding/
    │       └── *.csv
    └── obi/
        ├── layer_compression.csv
        └── layer_sliding.csv

No command-line arguments are required. Missing modes are skipped.

Calibration meaning
-------------------
LayerCompression:
    Select slf using the final mean folded configuration and the normal
    separation profile between paired lower/upper layer nodes.

LayerSliding:
    With slf frozen, select mu_s using post-slide-start displacements and
    the paired relative tangential-slip curve.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Paths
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
CONTACT_DISTANCE_SCALE = 0.035
SLIDE_DISTANCE_SCALE = 0.150

MODES = ["LayerCompression", "LayerSliding"]

EXPECTED_PARAMETER = {
    "LayerCompression": "slf",
    "LayerSliding": "mu_s",
}

OBI_FILENAMES = {
    "LayerCompression": "layer_compression.csv",
    "LayerSliding": "layer_sliding.csv",
}

OUTPUT_BASENAMES = {
    "LayerCompression": "layer_compression_calibration",
    "LayerSliding": "layer_sliding_calibration",
}


@dataclass
class Run:
    path: Path
    simulator: str
    experiment: str
    parameter_name: str
    parameter_value: float
    times: np.ndarray
    uv: np.ndarray
    positions: np.ndarray
    phases: np.ndarray


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def find_csv_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []

    return sorted(
        path
        for path in directory.rglob("*.csv")
        if path.is_file()
    )


def first_text(data: pd.DataFrame, column: str) -> str:
    values = data[column].dropna()
    return "" if values.empty else str(values.iloc[0]).strip()


def first_number(data: pd.DataFrame, column: str) -> float:
    values = pd.to_numeric(data[column], errors="coerce").dropna()
    return float("nan") if values.empty else float(values.iloc[0])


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
            f"{path.name} is missing columns: {missing}"
        )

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
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data = data.dropna(
        subset=["time_s", "u", "v", "x", "y", "z"]
    ).copy()

    if data.empty:
        raise ValueError(f"{path.name} contains no valid trajectory rows.")

    data["u_key"] = data["u"].round(6)
    data["v_key"] = data["v"].round(6)
    data["time_key"] = data["time_s"].round(8)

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
        missing_entries = int(
            np.isnan(positions).any(axis=2).sum()
        )
        raise ValueError(
            f"{path.name} is incomplete: "
            f"{missing_entries} node/frame entries are missing."
        )

    return Run(
        path=path,
        simulator=first_text(data, "simulator"),
        experiment=first_text(data, "experiment"),
        parameter_name=first_text(data, "parameter_name"),
        parameter_value=first_number(data, "parameter_value"),
        times=times.astype(float),
        uv=node_table[["u", "v"]].to_numpy(dtype=float),
        positions=positions,
        phases=phases,
    )


# ---------------------------------------------------------------------------
# Material-frame alignment and correspondence
# ---------------------------------------------------------------------------

def normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1.0e-12:
        raise ValueError("Degenerate material-frame direction.")
    return vector / norm


def reorder_candidate_like_reference(
    reference: Run,
    candidate: Run,
) -> Run:
    reference_keys = [
        (round(float(u), 6), round(float(v), 6))
        for u, v in reference.uv
    ]

    candidate_lookup = {
        (round(float(u), 6), round(float(v), 6)): index
        for index, (u, v) in enumerate(candidate.uv)
    }

    missing = [
        key for key in reference_keys
        if key not in candidate_lookup
    ]

    if missing:
        raise ValueError(
            f"{candidate.path.name}: material node {missing[0]} "
            "is missing."
        )

    order = [
        candidate_lookup[key]
        for key in reference_keys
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
    initial = run.positions[0]
    u = run.uv[:, 0]
    v = run.uv[:, 1]

    min_u = float(np.min(u))
    max_u = float(np.max(u))

    fixed = np.isclose(u, min_u, atol=1e-6)
    moving = np.isclose(u, max_u, atol=1e-6)

    origin = initial[fixed].mean(axis=0)

    e_u = normalize(
        initial[moving].mean(axis=0) -
        initial[fixed].mean(axis=0)
    )

    fixed_indices = np.flatnonzero(fixed)
    low_v = fixed_indices[np.argmin(v[fixed_indices])]
    high_v = fixed_indices[np.argmax(v[fixed_indices])]

    e_v_raw = initial[high_v] - initial[low_v]
    e_v_raw -= np.dot(e_v_raw, e_u) * e_u
    e_v = normalize(e_v_raw)

    e_n = normalize(np.cross(e_u, e_v))

    # Both Unity scenes start with a horizontal cloth. Ensure that the normal
    # points toward Unity world +Y despite mirrored mesh winding.
    world_up = np.array([0.0, 1.0, 0.0])
    if np.dot(e_n, world_up) < 0.0:
        e_n = -e_n

    basis = np.column_stack([e_u, e_v, e_n])
    local_positions = (run.positions - origin) @ basis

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
# Paired folded-layer nodes
# ---------------------------------------------------------------------------

def layer_pair_indices(
    uv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pair (u,v) with (1-u,v) after the fold.

    Controlled u=0/u=1 edges, the central fold line, and v-boundary nodes
    are excluded. For a 21x21 grid this gives u-index pairs
    (1,19),...,(9,11), with v indices 1,...,19.
    """
    unique_u = np.sort(np.unique(np.round(uv[:, 0], 6)))
    unique_v = np.sort(np.unique(np.round(uv[:, 1], 6)))

    if len(unique_u) < 5 or len(unique_v) < 3:
        raise ValueError("The material grid is too small for layer pairing.")

    lookup = {
        (round(float(u), 6), round(float(v), 6)): index
        for index, (u, v) in enumerate(uv)
    }

    lower = []
    upper = []

    middle = len(unique_u) // 2

    for i in range(1, middle):
        j = len(unique_u) - 1 - i

        for v in unique_v[1:-1]:
            key_lower = (
                round(float(unique_u[i]), 6),
                round(float(v), 6),
            )
            key_upper = (
                round(float(unique_u[j]), 6),
                round(float(v), 6),
            )

            lower.append(lookup[key_lower])
            upper.append(lookup[key_upper])

    return (
        np.asarray(lower, dtype=int),
        np.asarray(upper, dtype=int),
    )


def material_weights(uv: np.ndarray) -> np.ndarray:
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


def lower_layer_weights(uv: np.ndarray) -> np.ndarray:
    """
    Area weights restricted to the dynamic lower-layer interior.

    The prescribed upper half is intentionally excluded from the full-field
    loss, otherwise its near-zero error would dilute the contact/friction
    signal. The fixed u=0 edge and the central fold line are also excluded.
    """
    weights = material_weights(uv)

    u = uv[:, 0]
    min_u = float(np.min(u))
    max_u = float(np.max(u))
    mid_u = 0.5 * (min_u + max_u)

    dynamic_lower = (
        (u > min_u + 1.0e-6) &
        (u < mid_u - 1.0e-6)
    )

    weights[~dynamic_lower] = 0.0

    total = float(weights.sum())
    if total <= 0.0:
        raise ValueError(
            "No dynamic lower-layer nodes were found for weighting."
        )

    return weights / total


def weighted_static_rmse(
    reference_shape: np.ndarray,
    candidate_shape: np.ndarray,
    weights: np.ndarray,
) -> float:
    squared_distance = np.sum(
        (candidate_shape - reference_shape) ** 2,
        axis=1,
    )

    return float(
        np.sqrt(np.sum(weights * squared_distance))
    )


def weighted_dynamic_rmse(
    reference: np.ndarray,
    candidate: np.ndarray,
    weights: np.ndarray,
) -> float:
    squared_distance = np.sum(
        (candidate - reference) ** 2,
        axis=2,
    )
    frame_mse = squared_distance @ weights
    return float(np.sqrt(np.mean(frame_mse)))


def mean_layer_gap_curve(run: Run) -> np.ndarray:
    lower, upper = layer_pair_indices(run.uv)

    gap = np.abs(
        run.positions[:, upper, 2] -
        run.positions[:, lower, 2]
    )

    return gap.mean(axis=1)


def phase_start(run: Run, phase: str) -> float:
    indices = np.flatnonzero(run.phases == phase)

    if indices.size == 0:
        raise ValueError(
            f"{run.path.name}: phase '{phase}' was not found."
        )

    return float(run.times[indices[0]])


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def evaluate_compression(
    reference_raw: Run,
    candidate_raw: Run,
) -> dict[str, float]:
    candidate_raw = reorder_candidate_like_reference(
        reference_raw,
        candidate_raw,
    )

    reference = express_in_material_frame(reference_raw)
    candidate = express_in_material_frame(candidate_raw)

    final_time = min(
        float(reference.times[-1]),
        float(candidate.times[-1]),
    )
    final_start = final_time - 0.5

    reference_times = reference.times[
        (reference.times >= final_start) &
        (reference.times <= final_time)
    ]

    if reference_times.size < 2:
        raise ValueError("Not enough final compression samples.")

    reference_positions = resample_positions(
        reference.times,
        reference.positions,
        reference_times,
    )
    candidate_positions = resample_positions(
        candidate.times,
        candidate.positions,
        reference_times,
    )

    reference_shape = reference_positions.mean(axis=0)
    candidate_shape = candidate_positions.mean(axis=0)

    weights = lower_layer_weights(reference.uv)

    shape_rmse = weighted_static_rmse(
        reference_shape,
        candidate_shape,
        weights,
    )

    lower, upper = layer_pair_indices(reference.uv)

    reference_gap_profile = np.abs(
        reference_shape[upper, 2] -
        reference_shape[lower, 2]
    )
    candidate_gap_profile = np.abs(
        candidate_shape[upper, 2] -
        candidate_shape[lower, 2]
    )

    gap_rmse = float(
        np.sqrt(
            np.mean(
                (
                    candidate_gap_profile -
                    reference_gap_profile
                ) ** 2
            )
        )
    )

    mean_reference_gap = float(reference_gap_profile.mean())
    mean_candidate_gap = float(candidate_gap_profile.mean())

    position_term = shape_rmse / CLOTH_SIZE
    gap_term = gap_rmse / CONTACT_DISTANCE_SCALE

    loss = position_term + 0.75 * gap_term

    return {
        "shape_rmse_m": shape_rmse,
        "feature_rmse": gap_rmse,
        "position_term": position_term,
        "feature_term": gap_term,
        "loss": loss,
        "reference_mean_gap_m": mean_reference_gap,
        "candidate_mean_gap_m": mean_candidate_gap,
    }


def evaluate_sliding(
    reference_raw: Run,
    candidate_raw: Run,
) -> dict[str, float]:
    candidate_raw = reorder_candidate_like_reference(
        reference_raw,
        candidate_raw,
    )

    reference = express_in_material_frame(reference_raw)
    candidate = express_in_material_frame(candidate_raw)

    reference_start = phase_start(reference, "slide")
    candidate_start = phase_start(candidate, "slide")

    reference_duration = float(reference.times[-1]) - reference_start
    candidate_duration = float(candidate.times[-1]) - candidate_start
    duration = min(reference_duration, candidate_duration)

    reference_mask = (
        (reference.times >= reference_start) &
        (reference.times <= reference_start + duration)
    )

    reference_times = reference.times[reference_mask]
    relative_times = reference_times - reference_start

    reference_positions = resample_positions(
        reference.times,
        reference.positions,
        reference_times,
    )
    candidate_positions = resample_positions(
        candidate.times,
        candidate.positions,
        candidate_start + relative_times,
    )

    reference_start_shape = resample_positions(
        reference.times,
        reference.positions,
        np.array([reference_start]),
    )[0]
    candidate_start_shape = resample_positions(
        candidate.times,
        candidate.positions,
        np.array([candidate_start]),
    )[0]

    reference_displacement = (
        reference_positions -
        reference_start_shape[None, :, :]
    )
    candidate_displacement = (
        candidate_positions -
        candidate_start_shape[None, :, :]
    )

    weights = lower_layer_weights(reference.uv)

    displacement_rmse = weighted_dynamic_rmse(
        reference_displacement,
        candidate_displacement,
        weights,
    )

    lower, upper = layer_pair_indices(reference.uv)

    reference_relative = (
        reference_positions[:, upper, 1] -
        reference_positions[:, lower, 1]
    )
    candidate_relative = (
        candidate_positions[:, upper, 1] -
        candidate_positions[:, lower, 1]
    )

    reference_baseline = (
        reference_start_shape[upper, 1] -
        reference_start_shape[lower, 1]
    )
    candidate_baseline = (
        candidate_start_shape[upper, 1] -
        candidate_start_shape[lower, 1]
    )

    reference_slip = (
        reference_relative - reference_baseline[None, :]
    ).mean(axis=1)
    candidate_slip = (
        candidate_relative - candidate_baseline[None, :]
    ).mean(axis=1)

    slip_rmse = float(
        np.sqrt(
            np.mean(
                (candidate_slip - reference_slip) ** 2
            )
        )
    )

    position_term = displacement_rmse / SLIDE_DISTANCE_SCALE
    slip_term = slip_rmse / SLIDE_DISTANCE_SCALE

    loss = position_term + 0.50 * slip_term

    return {
        "shape_rmse_m": displacement_rmse,
        "feature_rmse": slip_rmse,
        "position_term": position_term,
        "feature_term": slip_term,
        "loss": loss,
        "reference_final_slip_m": float(reference_slip[-1]),
        "candidate_final_slip_m": float(candidate_slip[-1]),
    }


def evaluate_candidate(
    mode: str,
    reference: Run,
    candidate: Run,
) -> dict[str, float]:
    if mode == "LayerCompression":
        return evaluate_compression(reference, candidate)

    if mode == "LayerSliding":
        return evaluate_sliding(reference, candidate)

    raise ValueError(f"Unknown mode: {mode}")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_compression_feature(
    axis: plt.Axes,
    reference_raw: Run,
    candidate_raw: Run,
) -> None:
    candidate_raw = reorder_candidate_like_reference(
        reference_raw,
        candidate_raw,
    )

    reference = express_in_material_frame(reference_raw)
    candidate = express_in_material_frame(candidate_raw)

    reference_gap = mean_layer_gap_curve(reference)
    candidate_gap = mean_layer_gap_curve(candidate)

    axis.plot(
        reference.times,
        reference_gap,
        label="Obi reference",
    )
    axis.plot(
        candidate.times,
        candidate_gap,
        linestyle="--",
        label=(
            f"Clothilde "
            f"({candidate.parameter_name}="
            f"{candidate.parameter_value:.3g})"
        ),
    )

    axis.set_xlabel("Time [s]")
    axis.set_ylabel("Mean paired-layer gap [m]")


def slip_curve(
    run_raw: Run,
) -> tuple[np.ndarray, np.ndarray]:
    run = express_in_material_frame(run_raw)
    start = phase_start(run, "slide")
    times = run.times[run.times >= start]
    positions = run.positions[run.times >= start]

    start_shape = resample_positions(
        run.times,
        run.positions,
        np.array([start]),
    )[0]

    lower, upper = layer_pair_indices(run.uv)

    relative = (
        positions[:, upper, 1] -
        positions[:, lower, 1]
    )
    baseline = (
        start_shape[upper, 1] -
        start_shape[lower, 1]
    )

    mean_slip = (
        relative - baseline[None, :]
    ).mean(axis=1)

    return times - start, mean_slip


def plot_sliding_feature(
    axis: plt.Axes,
    reference_raw: Run,
    candidate_raw: Run,
) -> None:
    candidate_raw = reorder_candidate_like_reference(
        reference_raw,
        candidate_raw,
    )

    reference_time, reference_slip = slip_curve(reference_raw)
    candidate_time, candidate_slip = slip_curve(candidate_raw)

    axis.plot(
        reference_time,
        reference_slip,
        label="Obi reference",
    )
    axis.plot(
        candidate_time,
        candidate_slip,
        linestyle="--",
        label=(
            f"Clothilde "
            f"({candidate_raw.parameter_name}="
            f"{candidate_raw.parameter_value:.3g})"
        ),
    )

    axis.set_xlabel("Time from slide start [s]")
    axis.set_ylabel("Mean relative layer slip [m]")


def make_plot(
    mode: str,
    reference: Run,
    candidates: list[Run],
    results: list[dict[str, float]],
) -> None:
    best_index = int(
        np.argmin([result["loss"] for result in results])
    )
    best = candidates[best_index]

    parameters = np.asarray(
        [candidate.parameter_value for candidate in candidates],
        dtype=float,
    )
    losses = np.asarray(
        [result["loss"] for result in results],
        dtype=float,
    )
    order = np.argsort(parameters)

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(8.5, 3.6),
    )

    axes[0].plot(
        parameters[order],
        losses[order],
        marker="o",
    )
    axes[0].scatter(
        [best.parameter_value],
        [results[best_index]["loss"]],
        marker="*",
        s=130,
        zorder=5,
        label="Best sampled",
    )

    if np.all(parameters > 0) and (
        parameters.max() / parameters.min() >= 20
    ):
        axes[0].set_xscale("log")

    axes[0].set_xlabel(best.parameter_name)
    axes[0].set_ylabel("Normalized calibration loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(frameon=False)

    if mode == "LayerCompression":
        plot_compression_feature(
            axes[1],
            reference,
            best,
        )
    else:
        plot_sliding_feature(
            axes[1],
            reference,
            best,
        )

    axes[1].grid(True, alpha=0.3)
    axes[1].legend(frameon=False)

    figure.suptitle(mode)
    figure.tight_layout()

    base = OUTPUT_BASENAMES[mode]

    figure.savefig(
        OUTPUT_DIR / f"{base}.pdf",
        bbox_inches="tight",
    )
    figure.savefig(
        OUTPUT_DIR / f"{base}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print("SELF-CONTACT CALIBRATION")
    print("=" * 78)
    print(f"Script directory : {HERE}")
    print(f"Results root     : {ROOT}")
    print()

    clothilde_files = find_csv_files(CLOTHILDE_DIR)

    print("Clothilde CSV files:")
    if clothilde_files:
        for path in clothilde_files:
            print("  ", path.relative_to(HERE))
    else:
        print("  [none]")
    print()

    clothilde_runs: list[Run] = []

    for path in clothilde_files:
        try:
            run = load_run(path)
            clothilde_runs.append(run)
            print(
                f"[OK] {path.name}: "
                f"{run.experiment}, "
                f"{run.parameter_name}={run.parameter_value:.8g}"
            )
        except Exception as error:
            print(
                f"[FAILED] {path.name}: "
                f"{type(error).__name__}: {error}"
            )

    summary_rows: list[dict[str, object]] = []

    for mode in MODES:
        print()
        print("=" * 78)
        print(f"ANALYZING {mode}")
        print("=" * 78)

        reference_path = OBI_DIR / OBI_FILENAMES[mode]

        if not reference_path.is_file():
            print(
                f"[SKIP] Missing Obi reference: "
                f"{reference_path}"
            )
            continue

        try:
            reference = load_run(reference_path)
        except Exception as error:
            print(
                f"[SKIP] Could not load {reference_path.name}: "
                f"{type(error).__name__}: {error}"
            )
            continue

        candidates = [
            run
            for run in clothilde_runs
            if run.experiment.strip() == mode
            and run.parameter_name.strip() ==
                EXPECTED_PARAMETER[mode]
            and np.isfinite(run.parameter_value)
        ]

        if not candidates:
            print(
                f"[SKIP] No valid Clothilde "
                f"{EXPECTED_PARAMETER[mode]} candidates."
            )
            continue

        evaluated_candidates = []
        results = []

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
                    f"[FAILED] {candidate.path.name}: "
                    f"{type(error).__name__}: {error}"
                )

        candidates = evaluated_candidates

        if not candidates:
            print("[SKIP] Every candidate evaluation failed.")
            continue

        best_index = int(
            np.argmin([result["loss"] for result in results])
        )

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
            marker = "  <-- BEST" if index == best_index else ""

            print(
                f"{candidate.parameter_value:14.7g}  "
                f"{result['shape_rmse_m']:16.7g}  "
                f"{result['feature_rmse']:14.7g}  "
                f"{result['loss']:12.7g}"
                f"{marker}"
            )

            row = {
                "experiment": mode,
                "parameter_name": candidate.parameter_name,
                "parameter_value": candidate.parameter_value,
                **result,
                "is_best_sampled": index == best_index,
                "file": candidate.path.name,
            }
            summary_rows.append(row)

        best = candidates[best_index]
        print()
        print(
            f"BEST {mode}: "
            f"{best.parameter_name} = "
            f"{best.parameter_value:.10g}"
        )

        make_plot(
            mode,
            reference,
            candidates,
            results,
        )

    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        summary_path = (
            OUTPUT_DIR /
            "self_collision_calibration_summary.csv"
        )
        summary.to_csv(summary_path, index=False)

        print()
        print("=" * 78)
        print("ANALYSIS COMPLETE")
        print("=" * 78)
        print(f"Summary: {summary_path}")
        print(f"Figures: {OUTPUT_DIR}")
    else:
        print()
        print(
            "No complete self-contact calibration mode was found. "
            "Check the directories and the [FAILED]/[SKIP] messages above."
        )


if __name__ == "__main__":
    main()
