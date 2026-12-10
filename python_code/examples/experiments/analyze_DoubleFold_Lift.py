"""Generate paper figures for the DoubleFold and LiftOscillateHold VR trials.

Place in experiments/, alongside RAL_DoubleFold_Lift/, then run directly:
    python analyze_DoubleFold_Lift.py

No command-line arguments are needed. Edit the user settings below if needed.
Dependencies: numpy, pandas, matplotlib, shapely (for projected footprint only).
Optional: LaTeX and dvipng, as in analyze_StaticStretch.py.
"""
from pathlib import Path
import shutil
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
import pandas as pd


# --------------------------- User settings ---------------------------
ROOT = Path(__file__).resolve().parents[2]
print(f'ROOT: {ROOT}')
DATA_DIR = ROOT / "data" / "Unity_RAL"
OUTPUT_DIR = ROOT / "examples" / "experiments" / "RAL_DoubleFold_Lift" / "results"          # Figures directly inside RAL_DoubleFold_Lift.
SHOW_FIGURES = False
SAVE_FORMATS = ("pdf", "png")
USE_LATEX = True
COLUMN_WIDTH_IN = 3.45
FONT_SIZE = 9
LOG_STRAIN = False              # Linear time histories, as in StaticStretch.
ALIGN_FIRST_GRASP = True        # False: t = 0 at the beginning of recording.
KEEP_PRE_GRASP = False          # True: retain the negative-time samples.
PLOT_FOOTPRINT = True
FOOTPRINT_STRIDE = 6            # Every 6th solver frame (~10 Hz at 60 Hz).
PLOT_GRIPPER_DIAGNOSTICS = False # Optional supplementary input-motion figure.

# COLORS = {"Clothilde": "#ff7f0e", "Obi": "#1f77b4"}
COLORS = {
    ("Clothilde", 4): "#ff7f0e",
    ("Obi", 4): "#1f77b4",
    ("Obi", 8): "#17becf",
}
DISPLAY_NAMES = {"Clothilde": r"$\mathit{clothilde}$", "Obi": "Obi"}

# (relative trial folder, simulator, substeps, line style)
# The listed folders must contain the CSVs written by VRClothCsvRecorder.cs.
DOUBLE_FOLD_RUNS = [
    ("Clothilde/DoubleFold/df_clo", "Clothilde", 4, "-"),
    ("Obi/DoubleFold/df_Obi4_0", "Obi", 4, "-"),
    ("Obi/DoubleFold/df_Obi8_0.025", "Obi", 8, "-"),
]
LIFT_RUNS = [
    ("Clothilde/LiftOscillatedHold/lift_clo", "Clothilde", 4, "-"),
    # Optional future trials: uncomment and replace with your actual folder names.
    ("Obi/LiftOscillatedHold/lift_Obi4_0", "Obi", 4, "-"),
    ("Obi/LiftOscillatedHold/lift_Obi8_0", "Obi", 8, "-"),
]

# Optional manual time origins in simulation seconds, using the exact path
# from the lists above. Useful if aligning a particular manipulation phase.
# Example: TIME_ORIGINS = {"Obi/DoubleFold/df_Obi4_0": 2.4}
TIME_ORIGINS = {}


def configure_style():
    """Use Computer Modern and TeX notation, matching the manuscript."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "STIXGeneral", "DejaVu Serif"],
        "font.size": FONT_SIZE,
        "mathtext.fontset": "cm",
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.linewidth": 0.65,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.labelsize": FONT_SIZE - 1,
        "ytick.labelsize": FONT_SIZE - 1,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45,
        "legend.fontsize": FONT_SIZE - 1,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "0.75",
        "legend.fancybox": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "grid.color": "0.75",
        "grid.alpha": 0.35,
        "grid.linewidth": 0.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "text.usetex": False,
    })
    if not USE_LATEX:
        print("Using Computer Modern mathtext (USE_LATEX=False).")
        return
    if not shutil.which("latex") or not shutil.which("dvipng"):
        warnings.warn("LaTeX or dvipng not found; using Computer Modern mathtext.")
        return
    # Probe both the TeX installation and the packages used by Matplotlib.
    plt.rcParams["text.usetex"] = True
    probe = plt.figure(figsize=(1.5, 0.5))
    try:
        probe.text(0.1, 0.5, r"$\varepsilon_{\mathrm{RMS}}$ ($\%$)")
        probe.canvas.draw()
        print("Using LaTeX/Computer Modern typesetting.")
    except (RuntimeError, OSError) as exc:
        plt.rcParams["text.usetex"] = False
        warnings.warn(f"LaTeX rendering unavailable; using mathtext: {exc}")
    finally:
        plt.close(probe)

def save_figure(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in SAVE_FORMATS:
        fig.savefig(folder / f"{name}.{ext}", dpi=400,
                    bbox_inches="tight", pad_inches=0.035)
    if not SHOW_FIGURES:
        plt.close(fig)

def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(True, which="major")
    ax.tick_params(direction="out", length=2.5)


def trial_path(relative):
    """Use explicit paths; accept either spelling of the lift folder."""
    folder = DATA_DIR / relative
    if not folder.is_dir() and "LiftOscillatedHold" in relative:
        alternate = DATA_DIR / relative.replace("LiftOscillatedHold", "LiftOscillateHold")
        if alternate.is_dir():
            return alternate
    return folder


def read_csv(folder, filename, columns):
    """Read only needed columns; fail clearly on unexpected export formats."""
    data = pd.read_csv(folder / filename, usecols=columns)
    if data.empty:
        raise ValueError(f"Empty {filename}: {folder}")
    return data


def load_trial(spec, experiment):
    relative, simulator, substeps, linestyle = spec
    folder = trial_path(relative)
    metrics = read_csv(folder, "metrics.csv", [
        "sample", "t_sim", "t_wall", "dt_sim", "rms_strain_pct",
        "peak_tensile_pct", "rms_speed_mps",
    ]).sort_values("sample").reset_index(drop=True)
    t = metrics.t_sim.to_numpy(dtype=float)
    dt = metrics.dt_sim.to_numpy(dtype=float)
    if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError(f"Need at least two strictly increasing simulation times: {folder}")
    if metrics["sample"].duplicated().any() or not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError(f"Invalid sample IDs or timesteps: {folder}")
    if not np.allclose(np.diff(t), dt[1:], rtol=1e-4, atol=1e-7):
        warnings.warn(f"Simulation-time increments differ from dt_sim: {folder}")
    for col in ("rms_strain_pct", "peak_tensile_pct"):
        v = metrics[col].to_numpy(dtype=float)
        if not np.isfinite(v).all() or np.any(v < 0):
            raise ValueError(f"Invalid {col}: {folder}")
    # The first speed is intentionally NaN: no previous sample exists.
    # Leave it missing rather than treating it as zero or interpolating.
    speed = metrics.rms_speed_mps.to_numpy(dtype=float)
    if not np.isfinite(speed[1:]).all() or np.any(speed[np.isfinite(speed)] < 0):
        raise ValueError(f"Invalid nodal speed after first sample: {folder}")

    grippers = None
    if (folder / "grippers.csv").is_file():
        grippers = read_csv(folder, "grippers.csv", [
            "sample", "t_sim", "hand", "x", "y", "z", "grip_pressed", "grasped_count",
        ])
    onset = float(t[0])
    if relative in TIME_ORIGINS:
        onset = float(TIME_ORIGINS[relative])
        if not t[0] <= onset <= t[-1]:
            raise ValueError(f"Manual time origin outside recording: {folder}")
    elif ALIGN_FIRST_GRASP:
        if grippers is not None:
            # Count > 0 proves a grasp; use the input button only if count is unknown.
            held = ((grippers.grasped_count > 0) |
                    ((grippers.grasped_count < 0) & (grippers.grip_pressed == 1)))
            if held.any():
                onset = float(grippers.loc[held, "t_sim"].min())
                if not t[0] <= onset <= t[-1]:
                    raise ValueError(f"Grasp onset outside metric samples: {folder}")
            else:
                warnings.warn(f"No successful grasp detected; using recording start: {folder}")
        else:
            warnings.warn(f"No grippers.csv; using recording start: {folder}")

    # Substep labels follow the settings above; flag a mismatch with the export.
    metadata_path = folder / "metadata.txt"
    if metadata_path.is_file():
        for line in metadata_path.read_text(encoding="utf-8-sig").splitlines():
            if line.startswith("substeps="):
                actual = int(line.split("=", 1)[1])
                if actual != substeps:
                    raise ValueError(f"Configured S={substeps}, but export has S={actual}: {folder}")
    # style = dict(color=COLORS[simulator], ls=linestyle, lw=1.15,
    #              label=DISPLAY_NAMES[simulator] + rf", $S={substeps}$")
    is_fold = experiment == "doublefold"
    style = dict(color=COLORS[(simulator, substeps)],
             ls=linestyle, lw=1.15,
             alpha=0.4 if not is_fold and simulator == "Obi" and substeps == 8 else 1.0,
             label=DISPLAY_NAMES[simulator] + rf", $S={substeps}$")
    elapsed_sim = t[-1] - t[0]
    elapsed_wall = metrics.t_wall.iloc[-1] - metrics.t_wall.iloc[0]
    ratio = elapsed_sim / elapsed_wall if elapsed_wall > 0 else np.nan
    print(f"Loaded: {relative} | S={substeps} | median dt_sim={np.median(dt):.9f} s | "
          f"t_sim/t_wall={ratio:.3f} | time origin={onset:.3f} s")
    return dict(folder=folder, relative=relative, metrics=metrics, grippers=grippers,
                onset=onset, style=style, real_time_factor=ratio)


def load_runs(specs, experiment):
    runs = []
    for spec in specs:
        folder = trial_path(spec[0])
        if not (folder / "metrics.csv").is_file():
            print(f"SKIP (metrics.csv not found): {folder}")
            continue
        # Do not silently drop malformed runs.
        runs.append(load_trial(spec, experiment=experiment))
    return runs


def plot_trace(ax, t, values, run):
    """Plot actual samples without smoothing, resampling, or time warping."""
    time = np.asarray(t, dtype=float) - run["onset"]
    values = np.asarray(values, dtype=float)
    mask = np.ones(len(time), dtype=bool) if KEEP_PRE_GRASP else time >= -1e-9
    if mask.any():
        ax.plot(time[mask], values[mask], **run["style"])


def projected_footprint(run):
    """Union area of projected material triangles, normalized by rest area.

    Unity's horizontal plane is XZ. A union counts overlapping layers only
    once; summing projected triangle areas would overestimate folded cloth.
    Use the same exported diagnostic triangulation for both simulators.
    """
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    folder = run["folder"]
    rest = read_csv(folder, "rest_nodes.csv", ["node_id", "x", "z"]).sort_values("node_id")
    faces = read_csv(folder, "triangles.csv", ["a", "b", "c"]).to_numpy(dtype=int)
    ids = rest.node_id.to_numpy(dtype=int)
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError(f"Unexpected material node IDs: {folder}")
    if faces.min() < 0 or faces.max() >= len(ids):
        raise ValueError(f"Invalid triangle indices: {folder}")

    # Shapely 2's vectorized construction is much faster; older versions work too.
    import shapely
    def area(xz):
        if not np.isfinite(xz).all():
            raise ValueError(f"Non-finite nodal position: {folder}")
        if hasattr(shapely, "polygons") and hasattr(shapely, "union_all"):
            polys = shapely.polygons(xz[faces])
            valid = shapely.is_valid(polys) & (shapely.area(polys) > 1e-14)
            return float(shapely.area(shapely.union_all(polys[valid]))) if valid.any() else 0.0
        polys = [Polygon(xz[face]) for face in faces]
        polys = [p for p in polys if p.is_valid and p.area > 1e-14]
        return unary_union(polys).area if polys else 0.0

    a0 = area(rest[["x", "z"]].to_numpy(dtype=float))
    if a0 <= 0:
        raise ValueError(f"Empty rest projection: {folder}")
    nodes = read_csv(folder, "nodes.csv", ["sample", "t_sim", "node_id", "x", "z"])
    results = []
    # Include the last frame even if it is not on the sampling stride.
    last = nodes["sample"].max()
    # Also retain the first frame on or after the selected time origin.
    # Otherwise downsampling can remove the initial aligned configuration.
    after_onset = nodes.loc[nodes.t_sim >= run["onset"] - 1e-9, "sample"]
    first_aligned = after_onset.min() if not after_onset.empty else last
    selected = nodes[(nodes["sample"] % FOOTPRINT_STRIDE == 0) |
                     (nodes["sample"] == last) | (nodes["sample"] == first_aligned)]
    for sample, frame in selected.groupby("sample", sort=True):
        frame = frame.sort_values("node_id")
        if not np.array_equal(frame.node_id.to_numpy(), ids):
            raise ValueError(f"Incomplete node frame {sample}: {folder}")
        time = float(frame.t_sim.iloc[0])
        if not np.allclose(frame.t_sim, time, rtol=0, atol=1e-8):
            raise ValueError(f"Inconsistent node timestamps at frame {sample}: {folder}")
        results.append((time, area(frame[["x", "z"]].to_numpy(dtype=float)) / a0))
    return np.asarray(results)


def format_strain_axis(ax):
    if not LOG_STRAIN:
        ax.set_ylim(bottom=0)
        return
    values = np.concatenate([line.get_ydata() for line in ax.lines])
    values = values[np.isfinite(values)]
    if len(values) and np.all(values > 0):
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
        ax.yaxis.set_minor_formatter(NullFormatter())
    elif np.any(values > 0):
        ax.set_yscale("symlog", linthresh=max(float(values[values > 0].min()) / 10, 1e-8))
        ax.set_ylim(bottom=0)
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(bottom=0)


def time_label():
    if ALIGN_FIRST_GRASP or TIME_ORIGINS:
        return r"Aligned simulated time $t$ (s)"
    return r"Simulated time $t$ (s)"


def finish_figure(fig, axes, name):
    for i, ax in enumerate(axes):
        style_axis(ax)
        if len(axes) > 1:
            ax.text(0.985, 0.94, f"({chr(97+i)})", transform=ax.transAxes,
                    ha="right", va="top", fontsize=FONT_SIZE - 1,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
        ax.margins(x=0.025)
    axes[-1].set_xlabel(time_label())
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 2),
               frameon=False, handlelength=2.3, columnspacing=1.2,
               bbox_to_anchor=(0.56, 0.995))
    # Shared legend, consistent with the paper's static-stretch comparison.
    top = 0.88 if len(labels) <= 2 else 0.83
    fig.subplots_adjust(left=0.23, right=0.985, bottom=0.15,
                        top=top, hspace=0.23)
    fig.align_ylabels(axes)
    save_figure(fig, OUTPUT_DIR, name)
    print(f"Saved: {OUTPUT_DIR / (name + '.pdf')}")


def plot_experiment(runs, experiment):
    if not runs:
        print(f"No {experiment} recordings found.")
        return
    is_fold = experiment == "doublefold"
    show_footprint = is_fold and PLOT_FOOTPRINT
    if show_footprint:
        try:
            import shapely  # noqa: F401
        except ImportError:
            warnings.warn("Shapely unavailable; plotting DoubleFold strain only. Install shapely for footprint.")
            show_footprint = False
        if show_footprint and any(not (r["folder"] / file).is_file() for r in runs
                                  for file in ("nodes.csv", "rest_nodes.csv", "triangles.csv")):
            warnings.warn("Missing nodal geometry CSVs; plotting DoubleFold strain only.")
            show_footprint = False
    n = 2 if not is_fold or show_footprint else 1
    fig, axes = plt.subplots(n, 1, figsize=(COLUMN_WIDTH_IN, 3.45 if n == 2 else 2.25),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]
    for run in runs:
        m = run["metrics"]
        # VR export already reports percentages; do NOT multiply by 100.
        plot_trace(axes[0], m.t_sim, m.rms_strain_pct, run)
        if show_footprint:
            print(f"Computing projected footprint: {run['relative']}")
            footprint = projected_footprint(run)
            plot_trace(axes[1], footprint[:, 0], footprint[:, 1], run)
        elif not is_fold:
            plot_trace(axes[1], m.t_sim, m.rms_speed_mps, run)
    axes[0].set_ylabel(r"$\varepsilon_{\mathrm{RMS}}$ ($\%$)")
    format_strain_axis(axes[0])
    if show_footprint:
        axes[1].set_ylabel(r"$A_{\mathrm{proj}}/A_0$")
        for level in (0.25, 0.5, 1.0):
            axes[1].axhline(level, color="0.6", ls=":", lw=0.7, zorder=0)
        axes[1].set_ylim(bottom=0)
    elif not is_fold:
        axes[1].set_ylabel(r"$v_{\mathrm{RMS}}$ (m/s)")
        axes[1].set_ylim(bottom=0)
    axes[-1].set_xlim(0, 8 if is_fold else 16)
    finish_figure(fig, axes, "doublefold_comparison" if is_fold else "lift_oscillate_hold")


def plot_gripper_diagnostics(runs, experiment):
    """Optional: compare applied motion and real-time progression.

    Pose differences are divided by simulation time, just as the nodal
    speeds are. These are frame-level snapshots, not exact boundary targets.
    """
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN_WIDTH_IN, 3.45), sharex=True)
    available = False
    for run in runs:
        g = run["grippers"]
        if g is None:
            continue
        left = g[g.hand == "L"].set_index("sample")
        right = g[g.hand == "R"].set_index("sample")
        common = left.index.intersection(right.index).sort_values()
        if len(common) < 2:
            continue
        xyz = ["x", "y", "z"]
        midpoint = (left.loc[common, xyz].to_numpy() + right.loc[common, xyz].to_numpy()) / 2
        t = left.loc[common, "t_sim"].to_numpy(dtype=float)
        if np.any(np.diff(t) <= 0):
            raise ValueError(f"Invalid gripper timestamps: {run['folder']}")
        speed = np.linalg.norm(np.diff(midpoint, axis=0), axis=1) / np.diff(t)
        plot_trace(axes[0], t[1:], speed, run)
        m = run["metrics"]
        # Wall time is evaluated relative to the first recorded frame.
        elapsed_sim = m.t_sim - m.t_sim.iloc[0]
        elapsed_wall = m.t_wall - m.t_wall.iloc[0]
        plot_trace(axes[1], m.t_sim, elapsed_wall - elapsed_sim, run)
        available = True
    if not available:
        plt.close(fig)
        return
    axes[0].set_ylabel(r"$v_{\mathrm{grip}}$ (m/s)")
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylabel(r"$t_{\mathrm{wall}}-t_{\mathrm{sim}}$ (s)")
    axes[1].axhline(0, color="0.5", ls=":", lw=0.8)
    finish_figure(fig, axes, experiment + "_gripper_diagnostics")


def main():
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Expected experiment folder: {DATA_DIR}")
    if FOOTPRINT_STRIDE < 1:
        raise ValueError("FOOTPRINT_STRIDE must be >= 1")
    configure_style()
    for specs, experiment in [(DOUBLE_FOLD_RUNS, "doublefold"), (LIFT_RUNS, "lift")]:
        runs = load_runs(specs, experiment=experiment)
        plot_experiment(runs, experiment)
        if PLOT_GRIPPER_DIAGNOSTICS and runs:
            plot_gripper_diagnostics(runs, experiment)
    print(f"\nResults saved in: {OUTPUT_DIR}")
    print("Curves are individual VR trials, aligned to first grasp by default; "
          "the manual motions are not assumed identical.")
    if SHOW_FIGURES:
        plt.show()


if __name__ == "__main__":
    main()
