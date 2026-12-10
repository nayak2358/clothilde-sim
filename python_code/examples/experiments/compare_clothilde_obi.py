#!/usr/bin/env python3
"""
Comparison of Clothilde and Obi for the deterministic EdgeShear and
TableSlide experiments.

Place this file in:
    python_code/examples/experiments/exp_D_unity_clothilde_obi_comparison.py

Place the four CSV files in:
    python_code/examples/experiments/
        unity_clothilde_obi_comparison_results/

Expected CSV filenames:
    clothilde_edge_shear_run_final.csv
    obi_edge_shear_run_final.csv
    clothilde_table_slide_run_final.csv
    obi_table_slide_run_final.csv

Run from the repository root:
    python python_code/examples/experiments/exp_D_unity_clothilde_obi_comparison.py

Generated outputs are written into the same results directory:
    edge_shear_comparison.pdf
    edge_shear_comparison.png
    table_slide_comparison.pdf
    table_slide_comparison.png
    unity_clothilde_obi_comparison_summary.csv
    unity_clothilde_obi_plot_labels.tex
"""

import csv
import re
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# -----------------------------------------------------------------------------
# Paths and experiment settings
# -----------------------------------------------------------------------------

HERE = Path(__file__).resolve()
RESULTS_DIRECTORY = (
    HERE.parent
    / "unity_clothilde_obi_comparison_results"
)

CLOTHILDE_EDGE_SHEAR = (
    RESULTS_DIRECTORY
    / "clothilde_edge_shear_run_final.csv"
)

OBI_EDGE_SHEAR = (
    RESULTS_DIRECTORY
    / "obi_edge_shear_run_final.csv"
)

CLOTHILDE_TABLE_SLIDE = (
    RESULTS_DIRECTORY
    / "clothilde_table_slide_run_final.csv"
)

OBI_TABLE_SLIDE = (
    RESULTS_DIRECTORY
    / "obi_table_slide_run_final.csv"
)

EDGE_SHEAR_MOTION_START = 1.0
EDGE_SHEAR_MOTION_END = 3.0

EDGE_SHEAR_FIGURE_NAME = "edge_shear_comparison"
TABLE_SLIDE_FIGURE_NAME = "table_slide_comparison"

EDGE_SHEAR_LATEX_LABEL = "fig:clothilde_obi_edge_shear"
TABLE_SLIDE_LATEX_LABEL = "fig:clothilde_obi_table_slide"


# -----------------------------------------------------------------------------
# LaTeX plot style
# -----------------------------------------------------------------------------

def configure_latex_plots():
    if shutil.which("latex") is None:
        raise RuntimeError(
            "A LaTeX installation is required to generate the figures. "
            "Install LaTeX and make sure the `latex` command is on PATH."
        )

    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
            "text.latex.preamble": r"\usepackage{amsmath}",
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "lines.linewidth": 1.5,
        }
    )


def save_figure(figure, name):
    figure.savefig(
        RESULTS_DIRECTORY / f"{name}.pdf",
        bbox_inches="tight",
    )

    figure.savefig(
        RESULTS_DIRECTORY / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)


# -----------------------------------------------------------------------------
# CSV loading
# -----------------------------------------------------------------------------

NUMERIC_COLUMNS = [
    "time_s",
    "particle_count",
    "target_offset_m",
    "com_x",
    "com_y",
    "com_z",
    "com_horizontal_displacement_m",
    "center_angle_deg",
    "center_angle_change_deg",
    "rms_speed_mps",
]


def parse_number(value):
    """
    Convert one CSV entry to a float.

    The cleaning step tolerates surrounding quotes, spaces, or stray
    markdown characters. Empty strings and NaN remain np.nan.
    """
    if value is None:
        return np.nan

    text = str(value).strip()

    if text == "":
        return np.nan

    if text.lower() in {"nan", "+nan", "-nan"}:
        return np.nan

    # Retain only characters that can occur in a floating-point number.
    cleaned = re.sub(
        r"[^0-9eE+\-.]",
        "",
        text,
    )

    if cleaned == "":
        return np.nan

    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing input file:\n{path}\n\n"
            "Check the results directory and the four expected filenames "
            "listed at the top of this script."
        )

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as stream:
        reader = csv.DictReader(stream)

        if reader.fieldnames is None:
            raise ValueError(
                f"{path} does not contain a CSV header."
            )

        fieldnames = [
            field.strip()
            for field in reader.fieldnames
        ]

        required = {
            "time_s",
            "com_horizontal_displacement_m",
            "center_angle_change_deg",
            "rms_speed_mps",
        }

        missing = required.difference(fieldnames)

        if missing:
            raise ValueError(
                f"{path.name} is missing columns: "
                f"{sorted(missing)}\n"
                f"Available columns: {fieldnames}"
            )

        data = {
            field: []
            for field in fieldnames
        }

        for row in reader:
            normalized_row = {
                key.strip(): value
                for key, value in row.items()
                if key is not None
            }

            for field in fieldnames:
                value = normalized_row.get(field)

                if field in NUMERIC_COLUMNS:
                    data[field].append(
                        parse_number(value)
                    )
                else:
                    data[field].append(value)

    for field in NUMERIC_COLUMNS:
        if field in data:
            data[field] = np.asarray(
                data[field],
                dtype=float,
            )

    # Sort all columns by increasing simulation time.
    order = np.argsort(data["time_s"])

    for field, values in data.items():
        if isinstance(values, np.ndarray):
            data[field] = values[order]
        else:
            values_array = np.asarray(
                values,
                dtype=object,
            )
            data[field] = values_array[order]

    return data


# -----------------------------------------------------------------------------
# Plot utilities
# -----------------------------------------------------------------------------

SIMULATOR_STYLE = {
    "Clothilde": {
        "color": "tab:blue",
        "linestyle": "-",
    },
    "Obi": {
        "color": "tab:orange",
        "linestyle": "--",
    },
}


def plot_metric(
    axis,
    data,
    column,
    simulator,
):
    time = data["time_s"]
    values = data[column]

    valid = (
        np.isfinite(time)
        & np.isfinite(values)
    )

    axis.plot(
        time[valid],
        values[valid],
        label=simulator,
        color=SIMULATOR_STYLE[simulator]["color"],
        linestyle=SIMULATOR_STYLE[simulator]["linestyle"],
    )


def add_panel_label(axis, label):
    axis.text(
        0.015,
        0.95,
        label,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )


def add_edge_shear_phases(axis):
    axis.axvline(
        EDGE_SHEAR_MOTION_START,
        color="0.35",
        linestyle=":",
        linewidth=1.0,
    )

    axis.axvline(
        EDGE_SHEAR_MOTION_END,
        color="0.35",
        linestyle=":",
        linewidth=1.0,
    )


# -----------------------------------------------------------------------------
# EdgeShear figure
# -----------------------------------------------------------------------------

def make_edge_shear_figure(
    clothilde_data,
    obi_data,
):
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(7.2, 5.8),
        sharex=True,
    )

    plot_metric(
        axes[0],
        clothilde_data,
        "center_angle_change_deg",
        "Clothilde",
    )

    plot_metric(
        axes[0],
        obi_data,
        "center_angle_change_deg",
        "Obi",
    )

    add_edge_shear_phases(axes[0])

    axes[0].set_ylabel(
        r"Center-angle change "
        r"$\Delta\theta_{\mathrm{c}}$ [$^\circ$]"
    )

    axes[0].set_title(
        r"Prescribed edge-shear benchmark"
    )

    axes[0].grid(
        True,
        alpha=0.3,
    )

    axes[0].legend(
        loc="best",
    )

    add_panel_label(
        axes[0],
        r"\textbf{(a)}",
    )

    plot_metric(
        axes[1],
        clothilde_data,
        "rms_speed_mps",
        "Clothilde",
    )

    plot_metric(
        axes[1],
        obi_data,
        "rms_speed_mps",
        "Obi",
    )

    add_edge_shear_phases(axes[1])

    axes[1].set_xlabel(
        r"Time $t$ [s]"
    )

    axes[1].set_ylabel(
        r"RMS nodal speed "
        r"$v_{\mathrm{RMS}}$ [m\,s$^{-1}$]"
    )

    axes[1].grid(
        True,
        alpha=0.3,
    )

    add_panel_label(
        axes[1],
        r"\textbf{(b)}",
    )

    figure.tight_layout()

    save_figure(
        figure,
        EDGE_SHEAR_FIGURE_NAME,
    )


# -----------------------------------------------------------------------------
# TableSlide figure
# -----------------------------------------------------------------------------

def make_table_slide_figure(
    clothilde_data,
    obi_data,
):
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(7.2, 5.8),
        sharex=True,
    )

    plot_metric(
        axes[0],
        clothilde_data,
        "com_horizontal_displacement_m",
        "Clothilde",
    )

    plot_metric(
        axes[0],
        obi_data,
        "com_horizontal_displacement_m",
        "Obi",
    )

    axes[0].set_ylabel(
        r"Horizontal COM displacement "
        r"$\Delta d_{\mathrm{COM}}$ [m]"
    )

    axes[0].set_title(
        r"Table-edge sliding benchmark"
    )

    axes[0].grid(
        True,
        alpha=0.3,
    )

    axes[0].legend(
        loc="best",
    )

    add_panel_label(
        axes[0],
        r"\textbf{(a)}",
    )

    plot_metric(
        axes[1],
        clothilde_data,
        "rms_speed_mps",
        "Clothilde",
    )

    plot_metric(
        axes[1],
        obi_data,
        "rms_speed_mps",
        "Obi",
    )

    axes[1].set_xlabel(
        r"Time $t$ [s]"
    )

    axes[1].set_ylabel(
        r"RMS nodal speed "
        r"$v_{\mathrm{RMS}}$ [m\,s$^{-1}$]"
    )

    axes[1].grid(
        True,
        alpha=0.3,
    )

    add_panel_label(
        axes[1],
        r"\textbf{(b)}",
    )

    figure.tight_layout()

    save_figure(
        figure,
        TABLE_SLIDE_FIGURE_NAME,
    )


# -----------------------------------------------------------------------------
# Numerical summary
# -----------------------------------------------------------------------------

def final_finite_value(values):
    finite = values[np.isfinite(values)]

    if finite.size == 0:
        return np.nan

    return float(finite[-1])


def maximum_finite_value(values):
    finite = values[np.isfinite(values)]

    if finite.size == 0:
        return np.nan

    return float(np.max(finite))


def last_second_mean(data, column):
    time = data["time_s"]
    values = data[column]

    finite_time = time[np.isfinite(time)]

    if finite_time.size == 0:
        return np.nan

    final_time = float(np.max(finite_time))

    valid = (
        np.isfinite(time)
        & np.isfinite(values)
        & (time >= final_time - 1.0)
    )

    if not np.any(valid):
        return np.nan

    return float(np.mean(values[valid]))


def build_summary_rows(
    clothilde_edge,
    obi_edge,
    clothilde_table,
    obi_table,
):
    conditions = [
        (
            "Clothilde",
            "EdgeShear",
            clothilde_edge,
        ),
        (
            "Obi",
            "EdgeShear",
            obi_edge,
        ),
        (
            "Clothilde",
            "TableSlide",
            clothilde_table,
        ),
        (
            "Obi",
            "TableSlide",
            obi_table,
        ),
    ]

    rows = []

    for simulator, experiment, data in conditions:
        rows.append(
            {
                "simulator": simulator,
                "experiment": experiment,
                "final_angle_change_deg": (
                    final_finite_value(
                        data[
                            "center_angle_change_deg"
                        ]
                    )
                ),
                "maximum_angle_change_deg": (
                    maximum_finite_value(
                        data[
                            "center_angle_change_deg"
                        ]
                    )
                ),
                "final_com_displacement_m": (
                    final_finite_value(
                        data[
                            "com_horizontal_displacement_m"
                        ]
                    )
                ),
                "maximum_com_displacement_m": (
                    maximum_finite_value(
                        data[
                            "com_horizontal_displacement_m"
                        ]
                    )
                ),
                "last_second_mean_rms_speed_mps": (
                    last_second_mean(
                        data,
                        "rms_speed_mps",
                    )
                ),
            }
        )

    return rows


def write_summary_csv(rows):
    output_path = (
        RESULTS_DIRECTORY
        / "unity_clothilde_obi_comparison_summary.csv"
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def write_latex_figure_snippets():
    output_path = (
        RESULTS_DIRECTORY
        / "unity_clothilde_obi_plot_labels.tex"
    )

    content = rf"""% Automatically generated figure snippets.

% EdgeShear graph
\begin{{figure}}[t]
    \centering
    \includegraphics[width=\columnwidth]
    {{{EDGE_SHEAR_FIGURE_NAME}.pdf}}
    \caption{{Comparison of Clothilde and Obi in the prescribed
    edge-shear benchmark. The upper panel reports the central
    material-angle variation and the lower panel reports the RMS
    nodal speed.}}
    \label{{{EDGE_SHEAR_LATEX_LABEL}}}
\end{{figure}}

% TableSlide graph
\begin{{figure}}[t]
    \centering
    \includegraphics[width=\columnwidth]
    {{{TABLE_SLIDE_FIGURE_NAME}.pdf}}
    \caption{{Comparison of Clothilde and Obi in the table-edge
    sliding benchmark. The upper panel reports horizontal
    center-of-mass displacement and the lower panel reports the
    RMS nodal speed.}}
    \label{{{TABLE_SLIDE_LATEX_LABEL}}}
\end{{figure}}
"""

    output_path.write_text(
        content,
        encoding="utf-8",
    )


# -----------------------------------------------------------------------------
# Main experiment
# -----------------------------------------------------------------------------

def main():
    configure_latex_plots()
    RESULTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    clothilde_edge = load_csv(
        CLOTHILDE_EDGE_SHEAR
    )

    obi_edge = load_csv(
        OBI_EDGE_SHEAR
    )

    clothilde_table = load_csv(
        CLOTHILDE_TABLE_SLIDE
    )

    obi_table = load_csv(
        OBI_TABLE_SLIDE
    )

    make_edge_shear_figure(
        clothilde_edge,
        obi_edge,
    )

    make_table_slide_figure(
        clothilde_table,
        obi_table,
    )

    summary_rows = build_summary_rows(
        clothilde_edge,
        obi_edge,
        clothilde_table,
        obi_table,
    )

    write_summary_csv(
        summary_rows
    )

    write_latex_figure_snippets()

    print(
        "Clothilde--Obi comparison results saved in:"
    )

    print(
        RESULTS_DIRECTORY
    )

    print(
        f"  {EDGE_SHEAR_FIGURE_NAME}.pdf/.png"
    )

    print(
        f"  LaTeX label: "
        f"\\label{{{EDGE_SHEAR_LATEX_LABEL}}}"
    )

    print(
        f"  {TABLE_SLIDE_FIGURE_NAME}.pdf/.png"
    )

    print(
        f"  LaTeX label: "
        f"\\label{{{TABLE_SLIDE_LATEX_LABEL}}}"
    )

    print(
        "  unity_clothilde_obi_comparison_summary.csv"
    )

    print(
        "  unity_clothilde_obi_plot_labels.tex"
    )

    print("\nSummary values:")

    for row in summary_rows:
        print(row)


if __name__ == "__main__":
    main()
