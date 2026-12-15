"""Compare Clothilde and Obi vertical static-stretch benchmarks.

Put this file in the experiments folder, next to any folder(s) containing
exported Unity run folders (settings.csv + metrics.csv). Run it directly
from an IDE or with: python analyze_StaticStretch.py

Dependencies: numpy, pandas, matplotlib.
Optional: a working LaTeX installation (for publication-quality typesetting).
"""
#region Imports
from pathlib import Path
import shutil
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter
import numpy as np
import pandas as pd


#region User settings and CSV schema
# All paths are relative to this Python file, not the working directory.
ROOT = Path(__file__).resolve().parent
# Input: gravitational-loading substep sweep experiments
DATA_DIR = ROOT / "StaticStretch" / "SubstepSweep"

INCLUDE_P95 = True
OUTPUT_DIR = ROOT / "StaticStretch" / "SubstepSweep" / "RESULTS"
FINAL_WINDOW_S = 1.0             # Used ONLY for the residual-velocity diagnostic.
TIMING_WARMUP_S = 1.0            # Ignore startup time for timing statistics.
SETTLED_SPEED_MPS = 1e-3          # Mean RMS velocity in the final interval.
ANCHOR_TOLERANCE_M = 1e-4         # Maximum allowed anchor displacement.
SHOW_FIGURES = False              # False for headless/batch execution.
SAVE_FORMATS = ("pdf", "png")
USE_LATEX = True                 # Use actual LaTeX if available; otherwise mathtext.
LOG_STRAIN = True                # Log scale for positive strain data; symlog if needed.
COLUMN_WIDTH_IN = 3.45           # Single IEEE-style column (inches).
FONT_SIZE = 9

# Exact Matplotlib colors extracted from the manuscript's existing figures.
COLORS = {"Clothilde": "#ff7f0e", "Obi": "#1f77b4"}
DISPLAY_NAMES = {"Clothilde": r"$\mathit{clothilde}$", "Obi": "Obi"}
SUPPORT_TITLES = {
    "FullTopEdge": "Full top edge",
    "TwoTopCorners": "Two top corners",
}
REQUIRED_SETTINGS = ["simulator", "substeps", "compliance", "iterations",
                     "dt", "width", "height", "duration_s", "support_mode",
                     "anchor_count"]
REQUIRED_METRICS = ["step", "time_s", "solver_ms", "rms_strain", "max_tensile",
                    "pct_gt_1", "rms_u", "rms_v", "rms_speed_mps",
                    "anchor_max_error_m"]
# Per-frame percentile is dimensionless, just like rms_strain/max_tensile.
P95_COLUMN = "p95_free_tensile"
P95_METRIC = "mean_p95_free_tensile_pct"
P95_LABEL = r"$\overline{\varepsilon}_{95,\mathrm{free}}^{+}$ ($\%$)"

# Keep different numerical configurations separate, even at the same substeps.
# These optional metadata fields are present in notes.txt in the current scripts.
NOTE_KEYS = [
    "rho", "tol", "shr", "backend",
    "distanceEvaluationOrder", "stretchingScale",
    "maxCompression", "tethers", "massBeforePinningKg",
    "timingScope"
]
SERIES_KEYS = ["simulator", "compliance", "iterations", "configuration"]
METRIC_LABELS = {
    "rms_pct": r"Time-averaged RMS strain ($\%$)",
    "max_pct": r"Peak tensile strain ($\%$)",
    "edges_gt1_pct": r"Mean edges above $1\%$ strain ($\%$)",
    "rms_u_pct": r"Time-averaged RMS $u$-strain ($\%$)",
    "rms_v_pct": r"Time-averaged RMS $v$-strain ($\%$)",
    "median_ms": r"Median computation time (ms/frame)",
}
if INCLUDE_P95:
    METRIC_LABELS[P95_METRIC] = P95_LABEL


#region Matplotlib 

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


#region Unity run

def load_run(settings_path):
    """Load one export and verify its dimensions, settings and time samples."""
    folder = settings_path.parent
    s = pd.read_csv(settings_path)
    if len(s) != 1:
        raise ValueError("settings.csv must contain exactly one row")
    missing = set(REQUIRED_SETTINGS) - set(s.columns)
    if missing:
        raise ValueError(f"missing settings columns: {sorted(missing)}")
    s = s.iloc[0]
    d = pd.read_csv(folder / "metrics.csv")
    # The percentile cannot be obtained from RMS/max/percentage-above-1%.
    # Never substitute zero or take a temporal percentile of max_tensile.
    required_metrics = REQUIRED_METRICS.copy()
    if INCLUDE_P95:
        if P95_COLUMN not in d.columns:
            raise ValueError(
                f"missing {P95_COLUMN}: rerun with updated StrainCore.cs "
                "(or set INCLUDE_P95=False for legacy analysis)"
            )
        required_metrics.append(P95_COLUMN)
    missing = set(required_metrics) - set(d.columns)
    if missing:
        raise ValueError(f"missing metrics columns: {sorted(missing)}")
    d = d[required_metrics].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(d.to_numpy()).all():
        raise ValueError("metrics contain NaN or infinity")

    sim = str(s.simulator).strip()
    sim = {"unity": "Clothilde", "clothilde": "Clothilde", "obi": "Obi"}.get(
        sim.lower(), sim)
    mode = str(s.support_mode).strip()
    if mode not in SUPPORT_TITLES:
        raise ValueError(f"unknown support mode: {mode}")
    if sim not in COLORS:
        raise ValueError(f"unknown simulator: {sim}")
    dt, duration = float(s["dt"]), float(s.duration_s)
    width, height = int(s.width), int(s.height)
    substeps, iterations = int(s.substeps), int(s.iterations)
    compliance = float(s.compliance)
    if not np.isfinite([dt, duration, compliance]).all() or dt <= 0 or duration <= 0:
        raise ValueError("invalid dt, duration or compliance")
    if width < 2 or height < 2 or substeps < 1 or compliance < 0:
        raise ValueError("invalid mesh or solver settings")
    expected_anchors = width if mode == "FullTopEdge" else 2
    if int(s.anchor_count) != expected_anchors:
        raise ValueError("anchor count does not match the support mode")

    n = round(duration / dt)
    if len(d) != n or not np.array_equal(d.step.to_numpy(), np.arange(1, n + 1)):
        raise ValueError(f"incomplete run: found {len(d)} rows, expected {n} consecutive steps")
    if not np.allclose(d.time_s, d.step * dt, rtol=0, atol=max(1e-5, dt * 1e-3)):
        raise ValueError("time samples do not agree with step and dt")
    if (d.drop(columns=["step", "time_s"]) < 0).any().any() or (d.pct_gt_1 > 100).any():
        raise ValueError("negative metric or invalid percentage")
    if INCLUDE_P95:
        # A percentile over a subset of edges cannot exceed the maximum
        # tensile strain over ALL material edges in the same frame.
        if (d[P95_COLUMN] > d.max_tensile + 1e-8).any():
            raise ValueError("free-edge percentile exceeds all-edge maximum; check CSV units")

    # The exporter writes no sample at t=0. Strain statistics use all
    # recorded frames. The last second is used only to diagnose settling.
    end = n * dt
    hold = d[d.time_s > end - FINAL_WINDOW_S + dt * 1e-3]
    timing = d[d.time_s >= TIMING_WARMUP_S - dt * 1e-3]
    if hold.empty or timing.empty or end < FINAL_WINDOW_S - 1e-5:
        raise ValueError("run is too short for the requested analysis window")

    notes_path = folder / "notes.txt"
    notes = notes_path.read_text(encoding="utf-8-sig", errors="replace") if notes_path.exists() else ""
    fields = {}
    for item in notes.split(";"):
        if "=" in item:
            key, value = item.strip().split("=", 1)
            if key in NOTE_KEYS:
                fields[key] = value.strip()
    configuration = "; ".join(f"{key}={fields[key]}" for key in NOTE_KEYS if key in fields)
    timing_scope = fields.get("timingScope", "Legacy timing")

    # Do not mix old and new timing measurements.
    if timing_scope != "Unity cloth-state update":
        raise ValueError("Run uses the old timing methodology.")

    speed = hold.rms_speed_mps.mean()
    anchor = d.anchor_max_error_m.max()
    info = dict(
        folder=str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else str(folder),
        simulator=sim, support_mode=mode, substeps=substeps,
        compliance=compliance, iterations=iterations, dt=dt,
        width=width, height=height, duration_s=duration,
        anchor_count=expected_anchors, configuration=configuration,
        timing_scope=timing_scope, samples=len(d),
        # Full-duration strain statistics; no settling requirement.
        rms_pct=100 * d.rms_strain.mean(),
        max_pct=100 * d.max_tensile.max(),
        edges_gt1_pct=d.pct_gt_1.mean(),  # already a percentage in the CSV
        rms_u_pct=100 * d.rms_u.mean(),
        rms_v_pct=100 * d.rms_v.mean(),
        
        peak_tensile_entire_run_pct=100 * d.max_tensile.max(),
        median_ms=timing.solver_ms.median(),
        p95_ms=timing.solver_ms.quantile(0.95),
        speed_mps=speed, anchor_error_m=anchor,
        settled=bool(speed < SETTLED_SPEED_MPS),
        anchors_ok=bool(anchor <= ANCHOR_TOLERANCE_M),
        notes=notes,
    )
    if INCLUDE_P95:
        # First take a spatial percentile at EACH frame (in the exporter),
        # then average those values across ALL recorded frames. Convert
        # dimensionless strain to percent only once, here and in the plots.
        info[P95_METRIC] = 100.0 * d[P95_COLUMN].mean()
        # A full top edge excludes (w-1) horizontal and w vertical edges.
        # Two fixed corners exclude four incident edges (three when w=2).
        total_edges = (width - 1) * height + width * (height - 1)
        excluded_edges = (2 * width - 1 if mode == "FullTopEdge"
                          else (3 if width == 2 else 4))
        info["free_edge_count"] = total_edges - excluded_edges
    return info, d


#region Plot helpers

def save_figure(fig, folder, name):
    """Export each figure in the configured formats, then release its memory."""
    folder.mkdir(parents=True, exist_ok=True)
    for ext in SAVE_FORMATS:
        fig.savefig(folder / f"{name}.{ext}", dpi=400,
                    bbox_inches="tight", pad_inches=0.035)
    if not SHOW_FIGURES:
        plt.close(fig)


def series_label(key, multiple):
    """Keep distinct numerical configurations distinguishable in the legend."""
    sim, compliance, iterations, configuration = key
    label = DISPLAY_NAMES[sim]
    if multiple:
        if compliance == 0:
            c = "0"
        else:
            mantissa, exponent = f"{compliance:.2g}".split("e") if "e" in f"{compliance:.2g}" else (f"{compliance:.2g}", None)
            if exponent is None:
                c = mantissa
            elif float(mantissa) == 1:
                c = rf"10^{{{int(exponent)}}}"
            else:
                c = rf"{mantissa}\times10^{{{int(exponent)}}}"
        detail = rf"$c={c}$"
        if iterations >= 0:
            detail += rf", $I={int(iterations)}$"
        label += f" ({detail})"
    return label


def get_series(summary):
    """Prepare consistent colors, markers, line styles and labels."""
    groups = list(summary.groupby(SERIES_KEYS, sort=True, dropna=False))
    counts = summary[SERIES_KEYS].drop_duplicates().groupby("simulator").size()
    labels = [series_label(key, counts[key[0]] > 1) for key, _ in groups]
    seen = {}
    result = []
    for index, ((key, group), label) in enumerate(zip(groups, labels)):
        sim = key[0]
        rank = seen.get(sim, 0)
        seen[sim] = rank + 1
        if labels.count(label) > 1:
            label += f" [config {index + 1}]"
        style = dict(
            color=COLORS[sim],
            marker=("o", "^", "D", "v")[rank % 4] if sim == "Clothilde"
                   else ("s", "P", "X", "<")[rank % 4],
            linestyle=("-", ":", "-.")[rank % 3],
            linewidth=1.15,
            markersize=3.5,
            label=label,
        )
        result.append((key, group.sort_values("substeps"), style))
    return result


def iqr(group, metric):
    """Show repeat variability only when at least two runs exist."""
    y = group[f"{metric}_median"].to_numpy(dtype=float)
    error = np.maximum(0, np.array([
        y - group[f"{metric}_q25"].to_numpy(dtype=float),
        group[f"{metric}_q75"].to_numpy(dtype=float) - y,
    ]))
    repeated = group.n_runs.to_numpy() > 1
    if not repeated.any():
        return None
    error[:, ~repeated] = np.nan
    return error


def draw_series(ax, group, metric, style, x_metric=None):
    """Plot medians; IQR error bars across independent runs if available."""
    x = group.substeps.to_numpy() if x_metric is None else group[f"{x_metric}_median"].to_numpy()
    y = group[f"{metric}_median"].to_numpy()
    xerr = None if x_metric is None else iqr(group, x_metric)
    yerr = iqr(group, metric)
    if xerr is None and yerr is None:
        ax.plot(x, y, **style)
    else:
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, capsize=2,
                    elinewidth=0.65, **style)


def style_axis(ax):
    """Apply consistent grid and tick styling to an axis."""
    ax.set_axisbelow(True)
    ax.grid(True, which="major")
    ax.tick_params(direction="out", length=2.5)


def substep_axis(ax, ticks):
    """Use exactly the tested substep settings on the horizontal axis."""
    # Linear spacing is natural for this arithmetic substep sweep.
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    if len(ticks) == 1:
        ax.set_xlim(ticks[0] - 0.5, ticks[0] + 0.5)
    else:
        margin = 0.06 * (ticks[-1] - ticks[0])
        ax.set_xlim(ticks[0] - margin, ticks[-1] + margin)
    style_axis(ax)


def strain_axis(ax, summary, metric):
    """Do not drop or replace zero values merely to use a logarithmic axis."""
    values = summary[[f"{metric}_median", f"{metric}_q25", f"{metric}_q75"]].to_numpy()
    if LOG_STRAIN and np.all(values > 0):
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="minor", length=1.5)
        ax.margins(y=0.12)
    elif LOG_STRAIN and np.any(values > 0):
        positive = values[values > 0]
        ax.set_yscale("symlog", linthresh=max(float(positive.min()) / 10, 1e-8))
        ax.set_ylim(bottom=0)
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(bottom=0)
    style_axis(ax)


def plot_paper_comparison(summary, folder, dt, series, ticks):
    """Compact single-column PDF to place below the two S=2 screenshots.

    Panels: RMS strain, mean framewise free-edge P95, peak tensile strain,
    and computation time. Legacy mode omits the P95 panel. Positive strain
    data use logarithmic ordinates; zero strain is never discarded.
    """
    metrics = ["rms_pct", "max_pct", "median_ms"]
    labels = [
        r"$\overline{\varepsilon}_{\mathrm{RMS}}$ ($\%$)",
        r"$\varepsilon_{\mathrm{peak}}^{+}$ ($\%$)",
        r"$t_{\mathrm{comp}}$ (ms/frame)",
    ]
    if INCLUDE_P95:
        metrics.insert(1, P95_METRIC)
        labels.insert(1, P95_LABEL)
    fig, axes = plt.subplots(len(metrics), 1,
                             figsize=(COLUMN_WIDTH_IN, 4.55 if INCLUDE_P95 else 3.55),
                             sharex=True)
    for _, group, style in series:
        for ax, metric in zip(axes, metrics):
            draw_series(ax, group, metric, style)
    for i, (ax, metric, ylabel) in enumerate(zip(axes, metrics, labels)):
        substep_axis(ax, ticks)
        ax.set_ylabel(ylabel)
        if metric != "median_ms":
            strain_axis(ax, summary, metric)
        else:
            # Include the budget only if it fits close to the measured range.
            # The separate cost/supplementary plots always show the budget.
            max_time = float(summary["median_ms_q75"].max())
            if dt * 1000 <= 1.3 * max_time:
                ax.axhline(dt * 1000, color="0.5", ls=":", lw=0.8)
            ax.set_ylim(bottom=0)
        label_x = 0.015 if metric == "median_ms" else 0.985
        ax.text(label_x, 0.94, f"({chr(99 + i)})", transform=ax.transAxes,
                ha="left" if metric == "median_ms" else "right", va="top", fontsize=FONT_SIZE - 1,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
    axes[-1].set_xlabel(r"Number of substeps $S$")
    # Use a shared legend rather than repeating it in every panel.
    handles, labels = axes[0].get_legend_handles_labels()
    ncol = 2 if len(series) <= 2 else 1
    fig.legend(handles, labels, loc="upper center", ncol=ncol,
               frameon=False, handlelength=2.3, columnspacing=1.4,
               bbox_to_anchor=(0.57, 0.995))
    top = 0.88 if len(series) <= 2 else max(0.60, 0.94 - 0.045 * len(series))
    fig.subplots_adjust(left=0.23, right=0.985, bottom=0.13,
                        top=top, hspace=0.22)
    fig.align_ylabels(axes)
    save_figure(fig, folder, "static_stretch_comparison")


#region plots

def plot_curves(summary, folder, dt):
    """Primary single-column plot plus detailed supplementary plots."""
    series = get_series(summary)
    ticks = sorted(summary.substeps.unique())
    plot_paper_comparison(summary, folder, dt, series, ticks)

    # Detailed convergence plot; keep the original diagnostics and add P95.
    metrics = ["rms_pct", "max_pct", "edges_gt1_pct", "median_ms"]
    cost_metrics = ["rms_pct", "max_pct"]
    if INCLUDE_P95:
        metrics.insert(1, P95_METRIC)
        cost_metrics.insert(1, P95_METRIC)
    nrows = (len(metrics) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(6.9, 2.45 * nrows),
                             layout="constrained")
    # Disable the unused sixth axis in the new five-observable layout.
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    time_ax = list(axes.flat)[metrics.index("median_ms")]
    cost_fig, cost_axes = plt.subplots(1, len(cost_metrics),
                                     figsize=(3.45 * len(cost_metrics), 2.85),
                                     layout="constrained")
    for _, group, style in series:
        for ax, metric in zip(axes.flat, metrics):
            draw_series(ax, group, metric, style)
        for ax, metric in zip(cost_axes, cost_metrics):
            # Connect by substep setting, not by arbitrary measured cost.
            draw_series(ax, group, metric, style, x_metric="median_ms")
            for j, (_, row) in enumerate(group.iterrows()):
                # Alternate above/below to avoid overlap at adjacent substeps.
                ax.annotate(rf"$S={int(row.substeps)}$",
                            (row.median_ms_median, row[f"{metric}_median"]),
                            xytext=(3, 4 if j % 2 == 0 else -11),
                            textcoords="offset points", fontsize=6.5)
    for ax, metric in zip(axes.flat, metrics):
        substep_axis(ax, ticks)
        ax.set_xlabel(r"Substeps $S$")
        ax.set_ylabel(METRIC_LABELS[metric])
        if metric in ("rms_pct", "max_pct", P95_METRIC):
            strain_axis(ax, summary, metric)
        elif metric == "edges_gt1_pct":
            # Small margin below zero keeps zero-strain-violation markers visible.
            ax.set_ylim(bottom=-max(0.1, 0.025 * summary[f"{metric}_q75"].max()))
        else:
            ax.set_ylim(bottom=0)
    time_ax.axhline(dt * 1000, color="0.5", ls=":", lw=0.85,
                          label=r"Frame budget ($\Delta t_f$)")
    time_ax.set_ylim(0, 1.08 * max(dt * 1000, summary["median_ms_q75"].max()))
    axes.flat[0].legend(loc="best")
    time_ax.legend(loc="best")
    fig.suptitle(r"Gravitational loading: full-duration strain statistics")
    save_figure(fig, folder, "strain_vs_substeps")

    for ax, metric in zip(cost_axes, cost_metrics):
        ax.axvline(dt * 1000, color="0.5", ls=":", lw=0.85,
                   label=r"Frame budget ($\Delta t_f$)")
        ax.set(xlabel=r"Median computation time (ms/frame)",
               ylabel=METRIC_LABELS[metric])
        strain_axis(ax, summary, metric)
        if ax.get_yscale() == "log":
            ax.margins(y=0.19)
        ax.legend(loc="best", fontsize=FONT_SIZE - 2)
    cost_fig.suptitle(r"Strain versus reported computation time")
    save_figure(cost_fig, folder, "strain_vs_computation_time")

    directional, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.7), layout="constrained")
    for key, group, style in series:
        for metric, suffix, linestyle in [
            ("rms_u_pct", "u", "-"), ("rms_v_pct", "v", "--")
        ]:
            style2 = dict(style, linestyle=linestyle,
                          label=style["label"] + rf", ${suffix}$")
            draw_series(ax, group, metric, style2)
    substep_axis(ax, ticks)
    ax.set(xlabel=r"Substeps $S$", ylabel=r"Time-averaged RMS strain ($\%$)")
    # A common strain scale for the two directional channels.
    both = pd.concat([
        summary[[f"{m}_{q}" for q in ("median", "q25", "q75")]].rename(
            columns={f"{m}_{q}": f"directional_{q}" for q in ("median", "q25", "q75")})
        for m in ("rms_u_pct", "rms_v_pct")
    ], ignore_index=True)
    strain_axis(ax, both, "directional")
    ax.legend(loc="best", fontsize=FONT_SIZE - 2)
    save_figure(directional, folder, "directional_strain")

#region plot history

def plot_histories(items, folder):
    """All completed, anchor-valid runs; settling never filters strain data."""
    substeps = sorted({r["substeps"] for r, _ in items})
    for steps in substeps:
        runs = [(r, d) for r, d in items if r["substeps"] == steps and r["anchors_ok"]]
        if not runs:
            continue
        channels = [("rms_strain", 100, r"$\varepsilon_{\mathrm{RMS}}$ ($\%$)"),
                    ("max_tensile", 100, r"$\varepsilon_{\max}^{+}$ ($\%$)"),
                    ("rms_speed_mps", 1, r"$v_{\mathrm{RMS}}$ (m/s)")]
        if INCLUDE_P95:
            channels.insert(1, (P95_COLUMN, 100,
                                r"$\varepsilon_{95,\mathrm{free}}^{+}$ ($\%$)"))
        fig, axes = plt.subplots(len(channels), 1,
                                 figsize=(COLUMN_WIDTH_IN, 5.2 if INCLUDE_P95 else 4.1),
                                 sharex=True, layout="constrained")
        groups = {}
        for info, data in runs:
            key = tuple(info[k] for k in SERIES_KEYS)
            groups.setdefault(key, []).append((info, data))
        sim_counts = {sim: sum(k[0] == sim for k in groups) for sim in COLORS}
        for index, (key, group) in enumerate(sorted(groups.items())):
            sim = key[0]
            label = series_label(key, sim_counts[sim] > 1)
            if sim_counts[sim] > 1:
                label += f" [config {index + 1}]"
            # Independent repeats share the validated sample times. Show the
            # pointwise median and IQR, not a false uncertainty band for n=1.
            t = group[0][1].time_s.to_numpy()
            for ax, (column, factor, _) in zip(axes, channels):
                values = np.stack([d[column].to_numpy() * factor for _, d in group])
                median = np.median(values, axis=0)
                ax.plot(t, median, color=COLORS[sim], lw=1.15,
                        ls="-" if sim == "Clothilde" else "--", label=label)
                if len(group) > 1:
                    lower, upper = np.quantile(values, (0.25, 0.75), axis=0)
                    ax.fill_between(t, lower, upper, color=COLORS[sim], alpha=0.16,
                                    linewidth=0)
        for ax, (_, _, ylabel) in zip(axes, channels):
            ax.set_ylabel(ylabel)
            style_axis(ax)
            ax.set_ylim(bottom=0)
        axes[-1].set_xlabel(r"Simulated time $t$ (s)")
        axes[0].legend(loc="best")
        fig.suptitle(rf"{SUPPORT_TITLES[runs[0][0]['support_mode']]}: $S={steps}$")
        save_figure(fig, folder, f"time_history_S{steps:02d}")


#region main()

def main():
    """Run the entire analysis without changing or overwriting input exports."""
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    items, rejected = [], []
    for settings in sorted(DATA_DIR.rglob("settings.csv")):
        if OUTPUT_DIR in settings.parents:
            continue
        try:
            info, data = load_run(settings)
            items.append((info, data))
            print(f'Loaded: {info["simulator"]:9s} {info["support_mode"]:15s} '
                  f'S={info["substeps"]:2d} | {settings.parent.name}')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rejected.append({"folder": str(settings.parent), "reason": str(exc)})
            print(f"SKIP: {settings.parent.name}: {exc}")
    pd.DataFrame(rejected, columns=["folder", "reason"]).to_csv(OUTPUT_DIR / "rejected_runs.csv", index=False)
    if not items:
        print("No complete static-stretch runs found. Check the directory and CSV files.")
        return

    runs = pd.DataFrame([r for r, _ in items])
    runs = runs.sort_values(["support_mode", "simulator", "substeps", "folder"])
    runs.to_csv(OUTPUT_DIR / "runs.csv", index=False)
    print("\nPer-run results (strain in %, time in ms):")
    display_columns = ["support_mode", "simulator", "substeps", "rms_pct", "max_pct",
                       "edges_gt1_pct", "median_ms", "speed_mps", "anchor_error_m",
                       "settled", "anchors_ok"]
    if INCLUDE_P95:
        display_columns.insert(4, P95_METRIC)
        display_columns.insert(5, "free_edge_count")
    print(runs[display_columns].to_string(index=False, float_format=lambda x: f"{x:.6g}"))

    # Do not pool support modes, geometries, timesteps, durations or solver settings.
    experiment_keys = ["support_mode", "width", "height", "dt", "duration_s"]
    aggregate_keys = experiment_keys + SERIES_KEYS + ["substeps"]
    # Include every complete run whose prescribed supports remain valid.
    # Settling is diagnostic only, never an inclusion criterion.
    valid = runs[runs.anchors_ok]
    # Across repeats, take the median/IQR of the per-run statistics.
    # p95_ms is a TIMING percentile, not the new spatial strain percentile.
    values = list(METRIC_LABELS) + ["p95_ms", "peak_tensile_entire_run_pct"]
    summary_rows = []
    for key, group in valid.groupby(aggregate_keys, sort=True, dropna=False):
        row = dict(zip(aggregate_keys, key))
        row["n_runs"] = len(group)
        for metric in values:
            for label, quantile in [("median", .5), ("q25", .25), ("q75", .75)]:
                row[f"{metric}_{label}"] = group[metric].quantile(quantile)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows, columns=aggregate_keys + ["n_runs"] +
                           [f"{m}_{q}" for m in values for q in ["median", "q25", "q75"]])
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)

    print(f"\nComplete runs: {len(runs)}; anchor-valid: {len(valid)}; "
          f"settled among valid runs: {int(valid.settled.sum())}")
    print("All complete, anchor-valid runs enter the full-duration strain plots.")
    print("Settling is reported only as a velocity diagnostic.")
    if INCLUDE_P95:
        print("P95 strain: spatial nearest-rank percentile per frame, then full-run mean.")
        print("Runs missing P95 were excluded from all panels; see rejected_runs.csv.")
    for key, group in runs.groupby(experiment_keys, sort=True):
        mode, width, height, dt, duration = key
        # Include dimensions and time settings in paths to avoid accidental pooling.
        folder = OUTPUT_DIR / mode / f"{width}x{height}_dt{dt:.9g}_T{duration:g}"
        folder.mkdir(parents=True, exist_ok=True)
        selected = set(group.folder)
        plot_histories([(r, d) for r, d in items if r["folder"] in selected], folder)
        if not summary.empty:
            mask = np.logical_and.reduce([summary[c] == x for c, x in zip(experiment_keys, key)])
            subset = summary.loc[mask]
            if not subset.empty:
                plot_curves(subset, folder, dt)
                continue
        print(f"No anchor-valid runs for {mode}, {width}x{height}, dt={dt:g}, T={duration:g}. Inspect runs.csv and the prescribed supports.")

    print("\nTiming: Unity cloth-state update.")
    print("Rendering, strain analysis and logging excluded.")
    print(f"Results saved in: {OUTPUT_DIR}")
    if SHOW_FIGURES:
        plt.show()


if __name__ == "__main__":
    main()
