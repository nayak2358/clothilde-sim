#!/usr/bin/env python3
"""Directional bending in Clothilde: two diagonally opposite pinned corners.

Inspired by Jin et al., Inequality Cloth (2017), Section 2, Figure 3.
All results come from Cloth.simulate(). No prescribed interior shape.
Compare the two support axes and bending stiffness off/on, keeping the
quad connectivity, mass, structural compliance and solver fixed.
Requires only the two additional shear models in Cloth.py.
Uses the original solver contact handling.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from exp_B_H3_shearing_non_uniform_extended import (
    configure_cloth, configure_latex_plots, save_figure, save_rows,
    rms, rms_position_difference, rms_edge_strain, check_model,
    frame_solver_iterations,
    MODEL_SETTINGS, FOUR_POINT_SHEAR_COMPLIANCE, FRAME_DT, SUB_STEPS,
)
from implementation.Cloth import Cloth
from implementation.utils import createRectangularMesh


# -----------------------------------------------------------------------------
# Experiment settings
# -----------------------------------------------------------------------------

HERE = Path(__file__).resolve()
OUTPUT_DIRECTORY = HERE.parent / 'exp_B_H4_directional_bending_results'
NODES_PER_SIDE = 21
CLOTH_SIZE = 1.0
INITIAL_CURVATURE = 0.001
INITIAL_HEIGHT = 2.0
# In Clothilde, M_dynamic = rho*M and f_g = delta*g*Fg.
# Gravity acceleration g=9.8 is set internally by the original solver.
# Setting delta=rho=0.1 gives the nominal gravitational acceleration.
DELTA = 0.1
FRAMES = 300
EQUAL_COMPLIANCE = True
MODELS = ('four_point', 'diagonal_single_plus', 'diagonal_single_minus', 'diagonal')
FOLD_AXES = (45, -45)
BENDING_CASES = {
    'off': (0.0, 0.0),
    'on': (0.5e-4, 0.05e-4),
}


# -----------------------------------------------------------------------------
# Geometry and diagnostics
# -----------------------------------------------------------------------------

def support_nodes(n, axis_deg):
    if axis_deg == 45:
        return np.array([0, n*n-1], dtype=int)
    if axis_deg == -45:
        return np.array([n-1, n*(n-1)], dtype=int)
    raise ValueError(axis_deg)


def transverse_direction(axis_deg):
    angle = np.deg2rad(axis_deg)
    return np.array([-np.sin(angle), np.cos(angle)])


def reflect_y(positions, n):
    # Reflect the geometry and restore the original row-major node order.
    X = positions.reshape(n,n,3)[::-1].copy().reshape(-1,3)
    X[:,1] *= -1
    return X


def intrinsic_energy(blocks, positions, control, compliance):
    # Use the actual Clothilde constraint evaluator on the simulated state.
    # Exclude seams and control rows, and use unscaled physical compliance.
    phi = positions.reshape(-1, order='F')
    u = positions[control].reshape(-1, order='F')
    return float(sum(np.sum(block.evaluate(phi, u, control, grad=False)[:block.n_conds]**2)
                     for block in blocks) / (2*compliance))


def diagnostics(cloth, reference, pins, free, model, equal_compliance, n_iter):
    X = cloth.positions
    relative_sag = np.mean(X[pins,2]) - X[free,2]
    shear_compliance = FOUR_POINT_SHEAR_COMPLIANCE * (
        1.0 if equal_compliance else MODEL_SETTINGS[model][0])
    return {
        'mean_sag_m': float(np.mean(relative_sag)),
        'max_sag_m': float(np.max(relative_sag)),
        'rms_sag_m': rms(relative_sag),
        'rms_edge_strain': rms_edge_strain(X, reference, NODES_PER_SIDE),
        'pin_rms_error_m': rms_position_difference(X[pins], reference[pins]),
        'free_rms_speed_m_s': rms(np.linalg.norm(cloth.velocities[free], axis=1)),
        'shear_energy_J': intrinsic_energy(cloth.shear, X, pins.tolist(), shear_compliance),
        'bending_energy_J': float(0.5*np.sum(X * ((cloth.kappa*cloth.K + cloth.kappa_bnd*cloth.Kb) @ X))),
        'shear_time_ms': float(1000*cloth.last_shear_time),
        'solver_iterations_per_substep': n_iter / cloth.sub_steps,
    }


# -----------------------------------------------------------------------------
# Clothilde simulation
# -----------------------------------------------------------------------------

def run_one_simulation(reference, faces, model, axis_deg, bending_case,
                       frames, equal_compliance):
    kappa, kappa_bnd = BENDING_CASES[bending_case]
    cloth = Cloth(reference.copy(), faces.copy(), shear_model=model,
                  name=f'bend_{model}_{axis_deg}_{bending_case}')
    configure_cloth(cloth, model, kappa=kappa, kappa_bnd=kappa_bnd,
                    delta=DELTA, equal_compliance=equal_compliance)
    count = check_model(cloth, model, NODES_PER_SIDE)
    pins = support_nodes(NODES_PER_SIDE, axis_deg)
    free = np.setdiff1d(np.arange(len(reference)), pins)
    control = pins.tolist()
    targets = reference[pins].copy()
    data = []
    for frame in range(frames):
        # Only the two corner supports are controlled. Clothilde computes
        # all remaining vertices under gravity and the elastic forces.
        previous_total = cloth.total_iters
        cloth.simulate(targets.copy(), control)
        n_iter = frame_solver_iterations(cloth, previous_total)
        if not np.all(np.isfinite(cloth.positions)):
            raise FloatingPointError(f'Non-finite state: {model}, {axis_deg}, {bending_case}, {frame}')
        row = diagnostics(cloth, reference, pins, free, model, equal_compliance, n_iter)
        data.append({'model': model, 'axis_deg': axis_deg, 'bending_case': bending_case,
                     'frame': frame+1, 'time_s': (frame+1)*FRAME_DT, **row})
    last = data[-1]
    summary = {
        'model': model, 'axis_deg': axis_deg, 'bending_case': bending_case,
        'kappa': kappa, 'kappa_bnd': kappa_bnd,
        'delta': DELTA, 'gravity_m_s2': float(cloth.g),
        'contact_handling': 'original_solver',
        'shear_compliance': FOUR_POINT_SHEAR_COMPLIANCE * (
            1.0 if equal_compliance else MODEL_SETTINGS[model][0]),
        'shear_constraints': count, 'frames': frames, 'time_s': frames*FRAME_DT,
        **{k: v for k,v in last.items() if k not in ('model','axis_deg','bending_case','frame','time_s')},
    }
    return cloth.positions.copy(), summary, data


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------

def plot_profiles(reference, states, output):
    figure, axes = plt.subplots(2,2,figsize=(12,10),sharex=True,sharey=True,
                                constrained_layout=True)
    for i, bending_case in enumerate(BENDING_CASES):
        for j, axis_deg in enumerate(FOLD_AXES):
            ax = axes[i,j]
            normal = transverse_direction(axis_deg)
            # Transverse material diagonal through the center, sampled from
            # the same vertex indices in all final simulated states.
            axis = np.array([normal[1], -normal[0]])
            ids = np.flatnonzero(np.abs(reference[:,:2] @ axis) < 1e-10)
            ids = ids[np.argsort(reference[ids,:2] @ normal)]
            for model in MODELS:
                X = states[(bending_case,axis_deg,model)]
                _, label, color, linestyle = MODEL_SETTINGS[model]
                z0 = np.mean(X[support_nodes(NODES_PER_SIDE,axis_deg),2])
                ax.plot(X[ids,:2] @ normal, X[ids,2]-z0, linestyle=linestyle,
                        color=color, marker='.', markersize=4, label=label)
            ax.set_title(rf'Support axis ${axis_deg:+d}^\circ$, bending {bending_case}')
            ax.set_aspect('equal', adjustable='box'); ax.grid(alpha=0.25)
            if i == 1: ax.set_xlabel(r'Transverse coordinate [m]')
            if j == 0: ax.set_ylabel(r'$z-z_{\rm support}$ [m]')
    axes[0,0].legend(fontsize=10, loc='best')
    save_figure(figure, 'directional_bending_profiles_N21', output)


def plot_sag(traces, output):
    figure, axes = plt.subplots(2,2,figsize=(12,10),sharex=True,sharey=True,
                                constrained_layout=True)
    for i, bending_case in enumerate(BENDING_CASES):
        for j, axis_deg in enumerate(FOLD_AXES):
            ax = axes[i,j]
            for model in MODELS:
                rows = traces[(bending_case,axis_deg,model)]
                _, label, color, linestyle = MODEL_SETTINGS[model]
                ax.plot([r['time_s'] for r in rows], [r['mean_sag_m'] for r in rows],
                        color=color, linestyle=linestyle, label=label)
            ax.set_title(rf'Support axis ${axis_deg:+d}^\circ$, bending {bending_case}')
            ax.grid(alpha=0.25)
            if i == 1: ax.set_xlabel(r'Time [s]')
            if j == 0: ax.set_ylabel(r'Mean downward displacement [m]')
    axes[0,0].legend(fontsize=10,loc='best')
    save_figure(figure, 'directional_bending_sag_time_N21', output)


def plot_surfaces(reference, faces, states, output):
    all_X = np.vstack(list(states.values()))
    lo, hi = all_X.min(axis=0), all_X.max(axis=0)
    for bending_case in BENDING_CASES:
        figure, axes = plt.subplots(2,4,figsize=(17,9),subplot_kw={'projection':'3d'},
                                    constrained_layout=True)
        for i, axis_deg in enumerate(FOLD_AXES):
            pins = support_nodes(NODES_PER_SIDE,axis_deg)
            for j, model in enumerate(MODELS):
                ax = axes[i,j]
                X = states[(bending_case,axis_deg,model)]
                grid = X.reshape(NODES_PER_SIDE,NODES_PER_SIDE,3)
                _, label, color, _ = MODEL_SETTINGS[model]
                ax.plot_surface(grid[:,:,0],grid[:,:,1],grid[:,:,2],color=color,
                                edgecolor='0.25',linewidth=0.35,alpha=0.75)
                ax.scatter(*X[pins].T, color='black', s=22)
                ax.set_xlim(lo[0]-0.03,hi[0]+0.03)
                ax.set_ylim(lo[1]-0.03,hi[1]+0.03)
                ax.set_zlim(lo[2]-0.03,hi[2]+0.03)
                ax.set_box_aspect(np.maximum(hi-lo+0.06,0.06))
                ax.view_init(elev=25,azim=-60)
                ax.set_title(label + rf', ${axis_deg:+d}^\circ$',fontsize=13)
                ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
        figure.suptitle(f'Directional bending — bending {bending_case}')
        save_figure(figure, f'directional_bending_shapes_{bending_case}_N21', output)


# -----------------------------------------------------------------------------
# Run experiments and export results
# -----------------------------------------------------------------------------

def main():
    output = OUTPUT_DIRECTORY / (
        'equal_compliance' if EQUAL_COMPLIANCE
        else 'matched_compliance'
    )

    output.mkdir(parents=True, exist_ok=True)

    configure_latex_plots()
    X0,T = createRectangularMesh(a=CLOTH_SIZE,b=CLOTH_SIZE,na=NODES_PER_SIDE,
                                 nb=NODES_PER_SIDE,h=INITIAL_CURVATURE)
    X0[:,2] += INITIAL_HEIGHT
    summaries, all_rows, states, traces = [], [], {}, {}

    for bending_case in BENDING_CASES:
        for axis_deg in FOLD_AXES:
            for model in MODELS:

                key = (bending_case, axis_deg, model)

                print(
                    f'Running {model}, '
                    f'axis {axis_deg:+d}, '
                    f'bending {bending_case}',
                    flush=True
                )

                X, row, trace = run_one_simulation(
                    X0,
                    T,
                    model,
                    axis_deg,
                    bending_case,
                    FRAMES,
                    EQUAL_COMPLIANCE
                )

                states[key] = X
                traces[key] = trace

                summaries.append(row)
                all_rows.extend(trace)

                print(row, flush=True)

    save_rows(
        summaries,
        output / 'directional_bending_summary.csv'
    )

    save_rows(
        all_rows,
        output / 'directional_bending_per_frame.csv'
    )
    # Under y reflection, +45 support becomes -45 support and the positive
    # shear family becomes the negative family. Compare both same-model and
    # swapped-family cases to separate orientation bias from numerical noise.
    free_minus = np.setdiff1d(np.arange(len(X0)),support_nodes(NODES_PER_SIDE,-45))
    rows = []
    pairs = [(m,m) for m in MODELS] + [('diagonal_single_plus','diagonal_single_minus'),
                                      ('diagonal_single_minus','diagonal_single_plus')]
    for bending_case in BENDING_CASES:
        for m1,m2 in pairs:
            A = reflect_y(states[(bending_case,45,m1)],NODES_PER_SIDE)
            B = states[(bending_case,-45,m2)]
            rows.append({'bending_case':bending_case,'model_plus45':m1,'model_minus45':m2,
                         'free_rms_reflection_difference_m':rms_position_difference(A[free_minus],B[free_minus])})
    save_rows(rows,output/'directional_bending_reflection_summary.csv')
    np.savez_compressed(output/'directional_bending_states_N21.npz', reference_positions=X0,faces=T,
                        **{f'{b}_{"plus45" if a==45 else "minus45"}_{m}':X for (b,a,m),X in states.items()})
    plot_profiles(X0,states,output)
    plot_sag(traces,output)
    plot_surfaces(X0,T,states,output)
    print(f'Results saved in: {output}')


if __name__ == '__main__':
    main()
