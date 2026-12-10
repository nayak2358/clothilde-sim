#!/usr/bin/env python3
"""Non-uniform deformation and shear-only timing comparison at N=21.

Keep the original double-diagonal baseline (shear_model='diagonal') and add
both single-diagonal orientations.

Place in python_code/examples/experiments/.
Requires only the two additional shear models in Cloth.py.
Uses the existing simulator interface, including its original contact handling.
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


# -----------------------------------------------------------------------------
# Experiment settings
# -----------------------------------------------------------------------------

NODES_PER_SIDE = 21
REPEATS = 5
CLOTH_SIZE = 1.0
INITIAL_CURVATURE = 0.001
INITIAL_HEIGHT = 1.0
TOP_DISPLACEMENT = 0.15
TOP_PROFILE_HALF_WIDTH = 0.2  # preserve uploaded script, not manuscript's 0.30
FRAME_DT = 1.0 / 60.0
SUB_STEPS = 8
SOLVER_TOLERANCE = 0.0075
LOADING_FRAMES = 120
HOLD_FRAMES = 40
WARMUP_FRAMES = 10
STRETCH_COMPLIANCE = 1.0e-6
FOUR_POINT_SHEAR_COMPLIANCE = 1.0e-3
ETA_SHEAR = 0.005
SHEAR_JACOBIAN_REFRESH = 5

MODEL_SETTINGS = {
    'four_point': (1.0, 'Four-point', 'tab:blue', '-'),
    'diagonal_single_plus': (0.25, r'Single diagonal ($+$)', 'tab:orange', '--'),
    'diagonal_single_minus': (0.25, r'Single diagonal ($-$)', 'tab:red', ':'),
    'diagonal': (0.5, 'Double diagonal', 'tab:green', '-.'),
}
MODELS = ('four_point', 'diagonal_single_plus', 'diagonal_single_minus', 'diagonal')
OUTPUT_DIRECTORY = HERE.parent / 'exp_B_H3_extended_results'

# -----------------------------------------------------------------------------
# LaTeX plotting
# -----------------------------------------------------------------------------

def configure_latex_plots(use_tex=True):
    if use_tex and shutil.which('latex') is None:
        raise RuntimeError('A LaTeX installation is required.')
    plt.rcParams.update({
        'text.usetex': use_tex,
        'font.family': 'serif',
        'font.serif': ['Computer Modern Roman'] if use_tex else ['DejaVu Serif'],
        'text.latex.preamble': r'\usepackage{amsmath}',
        'font.size': 16,
        'axes.labelsize': 20,
        'axes.titlesize': 20,
        'legend.fontsize': 16,
        'xtick.labelsize': 16,
        'ytick.labelsize': 16,
        'axes.linewidth': 2.0,
    })


def save_figure(figure, filename, directory):
    figure.savefig(directory / f'{filename}.pdf', bbox_inches='tight')
    figure.savefig(directory / f'{filename}.png', dpi=300, bbox_inches='tight')
    plt.close(figure)


def save_rows(rows, path):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

# -----------------------------------------------------------------------------
# Geometry and diagnostics
# -----------------------------------------------------------------------------

def smoothstep(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def compact_top_profile(x):
    normalized = x / TOP_PROFILE_HALF_WIDTH
    displacement = np.zeros_like(normalized)
    active = np.abs(normalized) < 1.0 - 1e-12
    displacement[active] = TOP_DISPLACEMENT * (1.0 - normalized[active] ** 2) ** 2
    return displacement


def material_edges(n):
    horizontal = [(r*n+c, r*n+c+1) for r in range(n) for c in range(n-1)]
    vertical = [(r*n+c, (r+1)*n+c) for r in range(n-1) for c in range(n)]
    return np.asarray(horizontal + vertical, dtype=int)


def rms(values):
    return float(np.sqrt(np.mean(np.asarray(values)**2)))


def rms_edge_strain(positions, reference, n):
    edges = material_edges(n)
    current = np.linalg.norm(positions[edges[:, 1]] - positions[edges[:, 0]], axis=1)
    rest = np.linalg.norm(reference[edges[:, 1]] - reference[edges[:, 0]], axis=1)
    return rms((current-rest)/rest)


def rms_position_difference(a, b):
    return rms(np.linalg.norm(a-b, axis=1))


def check_model(cloth, model, n):
    actual = int(sum(block.n_conds for block in cloth.shear))
    expected = n*n if model == 'four_point' else (n-1)**2 * (2 if model == 'diagonal' else 1)
    if actual != expected:
        raise RuntimeError(f'{model}: expected {expected} intrinsic shear equations, got {actual}')
    if model.startswith('diagonal_single'):
        # Validate orientation of the quad connectivity used by the solver.
        # For this regular grid, faces must have the same diagonal convention.
        faces = np.asarray(cloth.faces, dtype=int)
        cols = (0, 2) if model.endswith('plus') else (1, 3)
        delta = cloth.positions[faces[:, cols[1]], :2] - cloth.positions[faces[:, cols[0]], :2]
        expected_sign = 1 if model.endswith('plus') else -1
        if not np.all(expected_sign * delta[:, 0] * delta[:, 1] > 0):
            raise RuntimeError('Unexpected face orientation: check local diagonal-pair selection.')
        # The equation count and face convention do not independently prove the
        # chosen pairs. Check block.bars when the pairwise class exposes it.
        if all(hasattr(block, 'bars') for block in cloth.shear):
            used = np.sort(np.vstack([block.bars for block in cloth.shear]), axis=1)
            desired = np.sort(faces[:, cols], axis=1)
            if set(map(tuple, used)) != set(map(tuple, desired)):
                raise RuntimeError('Single-diagonal block contains unexpected pairs.')
    return actual

# -----------------------------------------------------------------------------
# Clothilde setup
# -----------------------------------------------------------------------------

def configure_cloth(cloth, model, kappa=0.0, kappa_bnd=0.0,
                    delta=0.0, equal_compliance=False):
    parameters = {
        'dt': FRAME_DT, 'sub_steps': SUB_STEPS, 'tol': SOLVER_TOLERANCE,
        'rho': 0.1, 'delta': delta, 'alpha': 1.0,
        'kappa': kappa, 'kappa_bnd': kappa_bnd,
        'str': STRETCH_COMPLIANCE,
        'shr': (1.0 if equal_compliance else MODEL_SETTINGS[model][0])*FOUR_POINT_SHEAR_COMPLIANCE,
        'slf': 1.0e-4, 'mu_f': 0.0, 'mu_s': 0.0,
        'thck': 0.95, 'max_mov': 0.10,
        # Gravity is scaled by delta in the existing solver.
        # Original self-collision and floor projections remain active.
    }
    signature = inspect.signature(cloth.setSimulatorParameters)
    missing = set(parameters) - set(signature.parameters)
    if missing:
        raise RuntimeError(f'Missing Cloth.setSimulatorParameters keywords: {sorted(missing)}')
    if 'beta' in signature.parameters:
        parameters['beta'] = 0.0
    if 'eta_shr' in signature.parameters:
        parameters['eta_shr'] = ETA_SHEAR
    if 'shear_refresh' in signature.parameters:
        parameters['shear_refresh'] = SHEAR_JACOBIAN_REFRESH
    cloth.setSimulatorParameters(**parameters)


def frame_solver_iterations(cloth, previous_total):
    """Recover the sum of solver iterations over substeps in one frame.

    Cloth.simulate() accumulates n_iter_sub / cloth.sub_steps in total_iters.
    Round to the nearest integer to remove floating-point accumulation error.
    """
    return int(round((cloth.total_iters - previous_total) * cloth.sub_steps))


def run_one_simulation(model):
    from implementation.Cloth import Cloth
    from implementation.utils import createRectangularMesh

    X0, T = createRectangularMesh(a=CLOTH_SIZE, b=CLOTH_SIZE, na=NODES_PER_SIDE,
                                  nb=NODES_PER_SIDE, h=INITIAL_CURVATURE)
    X0[:, 2] += INITIAL_HEIGHT
    cloth = Cloth(X0.copy(), T.copy(), name=f'nonuniform_{model}', shear_model=model)
    configure_cloth(cloth, model)
    count = check_model(cloth, model, NODES_PER_SIDE)

    bottom = np.arange(NODES_PER_SIDE)
    top = np.arange((NODES_PER_SIDE-1)*NODES_PER_SIDE, NODES_PER_SIDE**2)
    controlled = np.concatenate((bottom, top))
    control = controlled.tolist()
    initial = X0[controlled].copy()
    displacement = compact_top_profile(X0[top, 0])
    final = initial.copy()
    final[NODES_PER_SIDE:, 0] += displacement

    times, calls, iterations = [], [], []
    for frame in range(LOADING_FRAMES):
        targets = initial.copy()
        targets[NODES_PER_SIDE:, 0] += smoothstep((frame+1)/LOADING_FRAMES)*displacement
        previous_total = cloth.total_iters
        cloth.simulate(targets.copy(), control)
        if not hasattr(cloth, 'last_shear_time'):
            raise AttributeError('Cloth.simulate() must set cloth.last_shear_time.')
        if frame >= WARMUP_FRAMES:
            times.append(float(cloth.last_shear_time))
            n_iter = frame_solver_iterations(cloth, previous_total)
            # The original solver visits each shear block once per iteration.
            calls.append(n_iter * len(cloth.shear))
            iterations.append(n_iter)

    for _ in range(HOLD_FRAMES):
        cloth.simulate(final.copy(), control)

    free = np.setdiff1d(np.arange(len(X0)), controlled)
    if not np.all(np.isfinite(cloth.positions)) or not np.all(np.isfinite(times)):
        raise RuntimeError(f'Non-finite simulation result for {model}')
    return {
        'model': model, 'positions': cloth.positions.copy(), 'reference': X0, 'faces': T,
        'shear_times': np.asarray(times), 'shear_calls': np.asarray(calls),
        'iterations': np.asarray(iterations, dtype=int), 'shear_constraints': count,
        'jacobian_entries': int(sum(len(block.I) for block in cloth.shear)),
        'block_class': type(cloth.shear[0]).__name__,
        'rms_edge_strain': rms_edge_strain(cloth.positions, X0, NODES_PER_SIDE),
        'pin_rms_error_m': rms_position_difference(cloth.positions[controlled], final),
        'free_rms_speed_m_s': rms(np.linalg.norm(cloth.velocities[free], axis=1)),
    }

# -----------------------------------------------------------------------------
# Run independent repetitions and plot
# -----------------------------------------------------------------------------

def main():
    # import argparse
    # parser = argparse.ArgumentParser(description=__doc__)
    # parser.add_argument('--no-tex', action='store_true')
    # args = parser.parse_args()
    # configure_latex_plots(use_tex=not args.no_tex)
    configure_latex_plots()
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    all_runs = {model: [] for model in MODELS}
    # Interleave models to reduce run-order effects.
    for repeat in range(REPEATS):
        order = MODELS[repeat % len(MODELS):] + MODELS[:repeat % len(MODELS)]
        for model in order:
            print(f'Running {model}: repeat {repeat+1}/{REPEATS}', flush=True)
            all_runs[model].append(run_one_simulation(model))

    rows = []
    for model in MODELS:
        runs = all_runs[model]
        ref = all_runs['four_point']
        medians = 1000*np.asarray([np.median(r['shear_times']) for r in runs])
        first = runs[0]
        errors = [np.linalg.norm(r['positions']-p['positions'], axis=1) for r,p in zip(runs,ref)]
        rows.append({
            'model': model, 'block_class': first['block_class'], 'nodes_per_side': NODES_PER_SIDE,
            'shear_compliance': MODEL_SETTINGS[model][0]*FOUR_POINT_SHEAR_COMPLIANCE,
            'top_profile_half_width_m': TOP_PROFILE_HALF_WIDTH,
            'delta': 0.0, 'contact_handling': 'original_solver',
            'shear_constraints': first['shear_constraints'], 'jacobian_entries': first['jacobian_entries'],
            'median_shear_time_ms': float(np.median(medians)),
            'q25_shear_time_ms': float(np.percentile(medians, 25)),
            'q75_shear_time_ms': float(np.percentile(medians, 75)),
            'median_shear_calls_per_frame': float(np.median([np.median(r['shear_calls']) for r in runs])),
            'median_ms_per_shear_call': float(np.median([np.median(1000*r['shear_times']/np.maximum(r['shear_calls'],1)) for r in runs])),
            'median_iterations_per_substep': float(np.median([np.median(r['iterations'])/SUB_STEPS for r in runs])),
            'rms_edge_strain': float(np.median([r['rms_edge_strain'] for r in runs])),
            'rms_model_difference_m': float(np.median([rms(e) for e in errors])),
            'maximum_model_difference_m': float(np.median([np.max(e) for e in errors])),
            'pin_rms_error_m': float(np.median([r['pin_rms_error_m'] for r in runs])),
            'free_rms_speed_m_s': float(np.median([r['free_rms_speed_m_s'] for r in runs])),
        })
    ref_time = rows[0]['median_shear_time_ms']
    for row in rows:
        row['time_ratio_to_four_point'] = row['median_shear_time_ms']/ref_time if ref_time > 0 else np.nan
        print(row)
    save_rows(rows, OUTPUT_DIRECTORY/'nonuniform_deformation_and_time_N21_summary.csv')
    save_rows([{'model': m, 'repeat': i+1, 'frame': WARMUP_FRAMES+j+1, 'shear_time_s': t, 'shear_calls': int(r['shear_calls'][j]),
               'iterations': int(r['iterations'][j])}
               for m in MODELS for i,r in enumerate(all_runs[m]) for j,t in enumerate(r['shear_times'])],
              OUTPUT_DIRECTORY/'shear_timing_per_frame.csv')

    # Figure 1: retain the original overlay style.
    fig, axis = plt.subplots(figsize=(8,8), constrained_layout=True)
    for model in MODELS:
        _, label, color, linestyle = MODEL_SETTINGS[model]
        grid = all_runs[model][0]['positions'].reshape(NODES_PER_SIDE, NODES_PER_SIDE, 3)
        for i in range(NODES_PER_SIDE):
            axis.plot(grid[i,:,0], grid[i,:,1], color=color, linestyle=linestyle,
                      linewidth=0.9, label=label if i == 0 else None)
            axis.plot(grid[:,i,0], grid[:,i,1], color=color, linestyle=linestyle, linewidth=0.9)
    axis.set_aspect('equal', adjustable='box')
    axis.set_xlabel(r'$x$ [m]'); axis.set_ylabel(r'$y$ [m]')
    axis.grid(alpha=0.25); axis.legend(loc='lower right')
    fig.suptitle(r'Non-uniform shear deformation at $N=21$')
    save_figure(fig, 'nonuniform_deformation_N21_extended', OUTPUT_DIRECTORY)

    # Figure 2: median of independent run medians, with interquartile range.
    fig, axis = plt.subplots(figsize=(8,6), constrained_layout=True)
    med = np.array([r['median_shear_time_ms'] for r in rows])
    low = np.array([r['q25_shear_time_ms'] for r in rows]); high = np.array([r['q75_shear_time_ms'] for r in rows])
    bars = axis.bar(np.arange(len(rows)), med, yerr=np.vstack((med-low,high-med)),
                    capsize=4, color=[MODEL_SETTINGS[m][2] for m in MODELS], width=0.62)
    axis.set_xticks(np.arange(len(rows)), [MODEL_SETTINGS[m][1] for m in MODELS], rotation=12, ha='right')
    axis.set_ylabel(r'Median shear-projection time [ms/frame]')
    offset = 0.04*max(np.max(high), 1e-9)
    for i, bar in enumerate(bars):
        axis.text(bar.get_x()+bar.get_width()/2, high[i]+offset,
                  rf'$m={rows[i]["shear_constraints"]}$', ha='center', va='bottom')
    axis.set_ylim(0, np.max(high)+4*offset); axis.grid(axis='y', alpha=0.3)
    save_figure(fig, 'shear_projection_time_N21_extended', OUTPUT_DIRECTORY)
    first = all_runs['four_point'][0]
    np.savez_compressed(OUTPUT_DIRECTORY/'nonuniform_deformation_N21_extended_states.npz',
                        reference_positions=first['reference'], faces=first['faces'],
                        **{m+'_positions': all_runs[m][0]['positions'] for m in MODELS})
    print(f'Results saved in: {OUTPUT_DIRECTORY}')


if __name__ == '__main__':
    main()
