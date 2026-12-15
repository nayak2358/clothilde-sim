"""Obi StaticStretch sensitivity study (no argparse or custom CSV parser).

Read the existing StrainCore.cs exports, one metrics.csv per configuration.
Edit DATA_DIR and the six folder names below, then run this file normally.
Strain values in the original CSV are fractions, not percentages.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# Paths and configuration (edit only this section)
# -----------------------------------------------------------------------------
HERE = Path(__file__).resolve()
DATA_DIR = HERE.parent / "StaticStretch" / "ObiTest"
FIG_DIR = HERE.parent / "StaticStretch" / "ObiTest" / "RESULTS"
# Alternatively, use the data directory from analyze_StaticStretch.py:
# DATA_DIR = HERE.parents[2] / "data" / "StaticStretch"

# (panel, folder name, substeps, distance iterations, evaluation, SOR, tether)
# Rename your six exported folders st1,...,st6, OR replace these folder names
# with their actual timestamped names. Do not select runs by S alone!
RUNS = [
    ("a", "st1", 4, 1, "Sequential", 1.0, False),
    ("b", "st2", 8, 1, "Sequential", 1.0, False),
    ("c", "st3", 4, 2, "Sequential", 1.0, False),
    ("d", "st4", 4, 1, "Parallel",   1.0, False),
    ("e", "st5", 4, 1, "Parallel",   1.5, False),
    ("f", "st6", 4, 1, "Sequential", 1.0, True),
    ("Clothilde", "clothilde_s2", 4, None, "Block", None, False),
]
DURATION = 5.0
DT = 1.0 / 60.0
LATE_WINDOW = 1.0                 # diagnostic window: last second
STRAIN_SYMLOG = True             # linear near zero; logarithmic above 0.01%
SHOW = False

# -----------------------------------------------------------------------------
# Plotting style: compact, suited to one IEEE column
# -----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "mathtext.fontset": "stix", "axes.labelsize": 9,
    "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.3, "pdf.fonttype": 42,
})

# Consistent panel identifiers, colours and line styles in every plot.
COLORS = ["tab:blue", "tab:cyan", "tab:green", "tab:red", "tab:purple", "tab:brown"]
STYLES = ["-", "--", "-.", ":", (0, (5, 2, 1, 2)), (0, (3, 1))]
COLORS.append("orange")
STYLES.append("-")


def load_run(folder, S, I, evaluation, tether):
    """Use NumPy's standard named-column CSV reader."""
    path = folder / "metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Edit RUNS/DATA_DIR at the top.")
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))

    required = ("time_s", "rms_strain", "max_tensile", "rms_speed_mps",
                "solver_ms", "anchor_max_error_m")
    if not all(name in data.dtype.names for name in required):
        raise ValueError(f"Unexpected StaticStretch CSV header in {path}")
    if not all(np.isfinite(data[name]).all() for name in required):
        raise ValueError(f"Non-finite entries in {path}")
    t = data["time_s"]
    # The benchmark records steps 1,...,300, not an artificial t=0 sample.
    expected_t = DT * np.arange(1, round(DURATION / DT) + 1)
    if len(t) != len(expected_t) or not np.allclose(t, expected_t, atol=1e-5, rtol=0):
        raise ValueError(f"{path}: expected a complete {DURATION:g}s run at dt={DT:g} s")
    if any((data[name] < 0).any() for name in required[1:]):
        raise ValueError(f"Negative strain magnitude, speed, time or anchor error in {path}")
    if data["anchor_max_error_m"].max() > 1e-4:
        print(f"WARNING: {folder.name}: anchor error exceeds 0.1 mm")

    # Check metadata written by the existing StrainCore.Log.
    # SOR and solver-level tether enable flags are NOT exported by that logger.
    settings = folder / "settings.csv"
    if settings.is_file():
        with settings.open(newline="", encoding="utf-8-sig") as f:
            cfg = next(csv.DictReader(f))
        # expected = {"substeps": S, "iterations": I, "compliance": 0,
        #             "dt": DT, "width": 21, "height": 21,
        #             "duration_s": DURATION, "anchor_count": 21}
        
        expected = {"substeps": S,
                    "dt": DT, "width": 21, "height": 21,
                    "duration_s": DURATION, "anchor_count": 21}

        if evaluation == "Block":
            expected["compliance"] = 1e-6
        else:
            expected["compliance"] = 0
            expected["iterations"] = I
                
        for name, value in expected.items():
            if name in cfg and not np.isclose(float(cfg[name]), value, atol=1e-8, rtol=1e-5):
                raise ValueError(f"{folder.name}: {name}={cfg[name]}, expected {value}")
        if cfg.get("support_mode", "FullTopEdge") != "FullTopEdge":
            raise ValueError(f"{folder.name}: expected FullTopEdge support")
    else:
        print(f"WARNING: no settings.csv in {folder.name}; verify configuration manually")
    notes = folder / "notes.txt"
    if notes.is_file():
        info = notes.read_text(encoding="utf-8-sig")
        if "distanceEvaluationOrder=" in info and f"distanceEvaluationOrder={evaluation}" not in info:
            print(f"WARNING: {folder.name}: check distance evaluation mode in notes.txt")
        if "tethers=" in info and f"tethers={tether}" not in info:
            print(f"WARNING: {folder.name}: actor tether flag differs; verify actor AND solver flags and generated constraints")
    return data


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(3.65, 3.65), sharex=True)
    peak_fig, peak_ax = plt.subplots(figsize=(3.65, 2.45))
    summary = []

    for k, (panel, name, S, I, evaluation, sor, tether) in enumerate(RUNS):
        data = load_run(DATA_DIR / name, S, I, evaluation, tether)
        t = data["time_s"]

        # Convert dimensionless strain to percent; speed stays in m/s.
        rms = 100.0 * data["rms_strain"]
        peak = 100.0 * data["max_tensile"]
        speed = data["rms_speed_mps"]

        # All three histories are measured; no smoothing or interpolation.
        label = "Clothilde ($S=4$)" if evaluation == "Block" else f"({panel})"
        style = dict(color=COLORS[k], linestyle=STYLES[k], label=label)
        
        axes[0].plot(t, rms, **style)
        axes[1].plot(t, speed, **style)
        peak_ax.plot(t, peak, **style)

        # Same time averaging as Eq. (73), not RMS over all edges AND times.
        # Late-window statistics help distinguish a 5 s snapshot from equilibrium.
        late = t > DURATION - LATE_WINDOW + 1e-6
        timing = t > 1.0 + 1e-6  # omit first second, as in the manuscript
        summary.append([
            panel, name, S, I, evaluation, sor, int(tether),
            t[-1], rms[-1], rms.mean(), peak.max(),
            np.ptp(rms[late]), speed[-1], speed[late].mean(),
            speed[late].max(), np.median(data["solver_ms"][timing]),
            data["anchor_max_error_m"].max(),
        ])
        print(f"({panel}) {name}: mean RMS={rms.mean():.4g}%, "
              f"RMS at 5 s={rms[-1]:.4g}%, peak={peak.max():.4g}%, "
              f"speed at 5 s={speed[-1]:.4g} m/s")

    axes[0].set_ylabel(r"$\varepsilon_{\mathrm{RMS}}(t)$ [\%]".replace(r"\%", "%"))
    axes[1].set_ylabel(r"$v_{\mathrm{RMS}}(t)$ [m/s]")
    axes[0].set_title("(g) Instantaneous axial strain", loc="left")
    axes[1].set_title("(h) Nodal motion", loc="left")
    axes[1].set_xlabel("Time [s]")
    if STRAIN_SYMLOG:
        axes[0].set_yscale("symlog", linthresh=0.01)
        peak_ax.set_yscale("symlog", linthresh=0.01)
    for ax in axes:
        ax.set_xlim(0, DURATION)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.25)
    # Panel letters refer to the six screenshots. Avoid a crowded legend.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.995), handlelength=1.6, columnspacing=0.9)
    # fig.tight_layout(rect=(0, 0, 1, 0.91), pad=0.65)
    fig.tight_layout(rect=(0, 0, 1, 0.86), pad=0.65)
    fig.savefig(FIG_DIR / "obi_static_sensitivity_histories.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "obi_static_sensitivity_histories.png", dpi=300, bbox_inches="tight")

    # Optional additional plot: maximum positive strain at EACH sampled time.
    peak_ax.set_ylabel(r"$\varepsilon_{\max}^{+}(t)$ [%]")
    peak_ax.set_xlabel("Time [s]")
    peak_ax.set_xlim(0, DURATION)
    peak_ax.set_ylim(bottom=0)
    peak_ax.grid(True, alpha=0.25)
    peak_ax.legend(ncol=3, frameon=False, loc="best")
    peak_fig.tight_layout(pad=0.65)
    peak_fig.savefig(FIG_DIR / "obi_static_sensitivity_peak.pdf", bbox_inches="tight")

    # A numerical companion table for choosing the strongest tether-free baseline.
    with (FIG_DIR / "obi_static_sensitivity_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "panel", "run", "S", "I", "evaluation", "SOR", "tethers",
            "last_time_s", "final_rms_pct", "mean_rms_pct", "peak_tensile_pct",
            "last_second_rms_range_pct_points", "final_rms_speed_mps",
            "last_second_mean_rms_speed_mps", "last_second_max_rms_speed_mps",
            "median_solver_ms_after_1s", "max_anchor_error_m",
        ])
        writer.writerows(summary)
    print("Saved plots and summary in", FIG_DIR)
    print("Verify SOR, tether scale/compliance/iterations, both enable flags and backend manually.")
    if SHOW:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
