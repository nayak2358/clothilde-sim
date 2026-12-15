"""Controlled dynamic cloth manipulation benchmark: common trajectories, strains,
velocity histories, tracking, and stationary-hold settling time.

Copy this script into the analysis parent directory, alongside ControlledDynamic/.
Collect complete Unity run folders inside ControlledDynamic/ (both simulators).
Run: python analyze_ControlledDynamic.py
Dependencies: numpy, pandas, matplotlib.

The raw float32 vertex files are kept intact; all derived files go to results/.
No physical quantities are inferred from screenshots or from render meshes.
"""

#region 1. Imports and user settings
from pathlib import Path
import hashlib
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'ControlledDynamicMotion'
OUTPUT_DIR = DATA_DIR / 'RESULTS'
FORMATS = ('pdf', 'png')
DPI = 400
SETTLING_SPEED_MPS = 0.01
SETTLING_DWELL_S = 0.5
TRACKING_TOLERANCE_M = 0.001  # diagnostic, not silently used to discard runs
COMMAND_TOLERANCE_M = 1e-6
REST_TOLERANCE_M = 1e-4
TIMING_WARMUP_S = 1.0
PHASES = ('initial_hold', 'lift', 'oscillate', 'spread', 'hold')
BOUNDARIES = (0., 1., 2.5, 8.5, 10., 15.)
HOLD_START_S = BOUNDARIES[-2]
END_TIME_S = BOUNDARIES[-1]
HOLD_DURATION_S = END_TIME_S - HOLD_START_S
N = 441
CONTROLLED = np.array([0, 1, 21, 22, 399, 400, 420, 421], dtype=int)
FREE_CORNERS = np.array([20, 440], dtype=int)
FREE_NODES = np.setdiff1d(np.arange(N), CONTROLLED)
DT = 1 / 60
PROTOCOL = 'vertical_corner_patches_v1'
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'cm', 'font.size': 9, 'axes.labelsize': 9,
    'axes.titlesize': 9, 'legend.fontsize': 8, 'axes.linewidth': .65,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'lines.linewidth': 1.15,
    'grid.color': '.75', 'grid.alpha': .35, 'grid.linewidth': .4,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})
#endregion

#region 2. Common reference geometry and commanded trajectory

def canonical_rest():
    u = np.repeat(np.arange(21), 21)
    v = np.tile(np.arange(21), 21)
    return np.column_stack((-.35 + .7*u/20, 1.5 - .7*v/20, np.zeros(N)))


def common_edges():
    edges, direction = [], []
    for u in range(21):
        for v in range(21):
            i = u*21 + v
            if u < 20:
                edges.append((i, i+21)); direction.append('u')
            if v < 20:
                edges.append((i, i+1)); direction.append('v')
    return np.asarray(edges), np.asarray(direction)


def common_triangles():
    faces = []
    for u in range(20):
        for v in range(20):
            a = u*21 + v
            faces.extend(((a,a+1,a+22), (a,a+22,a+21)))
    return np.asarray(faces)


def ease(x):
    a = np.clip(x, 0, 1)
    return a**3 * (10 + a*(-15 + 6*a))


def expected_targets(s, t):
    """Independent reference for verifying the C# exported commands."""
    lift = float(s.lift_m) * ease((t-1)/1.5)
    inward = float(s.inward_each_m) * ease((t-1)/1.5)
    a = ease((t-8.5)/1.5)
    inward = inward*(1-a) - .5*float(s.extra_span_m)*a
    tau = t-2.5
    ramp = float(s.ramp_s)
    fore = float(s.osc_amplitude_m)*ease(tau/ramp)*ease((6-tau)/ramp)*np.sin(2*np.pi*int(s.osc_cycles)*tau/6)
    fore[(t<2.5)|(t>8.5)] = 0
    command = np.broadcast_to(canonical_rest()[CONTROLLED], (len(t),8,3)).copy()
    command[:,:4,0] += inward[:,None]
    command[:,4:,0] -= inward[:,None]
    command[:,:,1] += lift[:,None]
    command[:,:,2] += fore[:,None]
    return command


def expected_phase(t):
    return np.select([t<=1+1e-8,t<=2.5+1e-8,t<=8.5+1e-8,t<=10+1e-8],
                     PHASES[:4],default='hold')
#endregion

#region 3. Load one complete run; fail on mixed geometry or wrong protocol

def read_binary(path, shape):
    if path.stat().st_size != int(np.prod(shape))*4:
        raise ValueError(f'{path.name}: unexpected length (incomplete or incompatible run)')
    a = np.fromfile(path,dtype='<f4').reshape(shape).astype(np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f'{path.name}: nonfinite coordinates')
    return a


def load_run(folder):
    if not (folder/'complete.txt').exists():
        raise ValueError('missing completion marker (run aborted or still recording)')
    settings = pd.read_csv(folder/'settings.csv')
    if len(settings)!=1: raise ValueError('settings.csv should contain one row')
    s = settings.iloc[0]
    if s.protocol!=PROTOCOL or s.simulator not in ('Clothilde','Obi'):
        raise ValueError('unsupported simulator or protocol')
    if (int(s.width),int(s.height),int(s.steps),int(s.hold_start_step))!=(21,21,round(END_TIME_S/DT),round(HOLD_START_S/DT)):
        raise ValueError('grid size or timing protocol mismatch')
    if not np.allclose([s["dt"],s.size_m,s.total_mass_kg],[DT,.7,.049],atol=1e-7,rtol=0):
        raise ValueError('unexpected dt, size or total mass')
    parameters = np.asarray([s.lift_m,s.inward_each_m,s.osc_amplitude_m,s.osc_cycles,s.ramp_s,s.extra_span_m],float)
    if not np.isfinite(parameters).all() or float(s.ramp_s)<=0 or float(s.extra_span_m)<0 or int(s.substeps)<1:
        raise ValueError('invalid motion or solver parameters')
    rest_df = pd.read_csv(folder/'rest.csv')
    if not np.array_equal(rest_df.node.to_numpy(),np.arange(N)):
        raise ValueError('material-node order mismatch')
    rest = rest_df[['x','y','z']].to_numpy(float)
    if not np.isfinite(rest).all() or np.linalg.norm(rest-canonical_rest(),axis=1).max()>REST_TOLERANCE_M:
        raise ValueError('unexpected reference geometry')
    ctl = pd.read_csv(folder/'controlled_nodes.csv')
    if not np.array_equal(ctl.node,CONTROLLED) or not np.array_equal(ctl.target_index,np.arange(8)):
        raise ValueError('controlled material-node IDs/order differ')
    ed = pd.read_csv(folder/'edges.csv')
    edges, direction = common_edges()
    if not np.array_equal(ed[['i','j']].to_numpy(int),edges) or not np.array_equal(ed.direction,direction):
        raise ValueError('material edge set differs')
    if not np.array_equal(pd.read_csv(folder/'triangles.csv')[['i','j','k']].to_numpy(int),common_triangles()):
        raise ValueError('common analysis triangulation differs')
    frames = pd.read_csv(folder/'frames.csv')
    count = int(s.steps)+1
    steps = np.arange(count)
    t = steps*DT
    if len(frames)!=count or not np.array_equal(frames.step,steps) or not np.allclose(frames.time_s,t,atol=1e-7,rtol=0):
        raise ValueError('frame sequence/timestamps differ')
    if not np.array_equal(frames.phase,expected_phase(t)):
        raise ValueError('phase labels differ')
    p = read_binary(folder/'positions.bin',(count,N,3))
    target = read_binary(folder/'targets.bin',(count,8,3))
    if np.linalg.norm(p[0]-rest,axis=1).max()>REST_TOLERANCE_M:
        raise ValueError('initial physical configuration differs from the reference')
    command_error = np.linalg.norm(target-expected_targets(s,t),axis=2).max()
    if command_error>COMMAND_TOLERANCE_M:
        raise ValueError(f'exported commands do not match analytic trajectory: {command_error:g} m')
    actual_error = np.linalg.norm(p[:,CONTROLLED]-target,axis=2).max(axis=1)
    if not np.allclose(frames.control_max_error_m,actual_error,atol=2e-6,rtol=0):
        raise ValueError('reported target error disagrees with exported coordinates')
    # Timing from the modified Unity code, if available. Missing timing remains missing.
    timing = pd.to_numeric(frames.solver_ms,errors='raise').to_numpy(dtype=float, copy=True)
    if np.isinf(timing).any() or np.any(timing[np.isfinite(timing)]<0):
        raise ValueError('invalid timings')
    if str(s.timing_scope)=='unavailable':
        timing[:] = np.nan
    elif str(s.timing_scope)!='Unity cloth-state update + target dispatch' or not np.isfinite(timing[1:]).all():
        raise ValueError('timing scope incomplete or incompatible')
    timing[0] = np.nan
    notes = (folder/'notes.txt').read_text(encoding='utf-8-sig',errors='replace')
    signature = hashlib.sha256(np.asarray(parameters,dtype='<f8').tobytes()).hexdigest()[:10]
    return dict(folder=folder,settings=s,rest=rest,t=t,phase=frames.phase.to_numpy(),p=p,
                target=target,edges=edges,direction=direction,timing=timing,notes=notes,
                command_error=command_error,protocol_signature=signature)
#endregion

#region 4. Physical strain, speed, target tracking, and settling

def measure(run):
    p, e, r, target = run['p'],run['edges'],run['rest'],run['target']
    t, phase = run['t'],run['phase']
    rest_length = np.linalg.norm(r[e[:,0]]-r[e[:,1]],axis=1)
    if np.any(rest_length<=0): raise ValueError('degenerate rest edge')
    strain = np.linalg.norm(p[:,e[:,0]]-p[:,e[:,1]],axis=2)/rest_length-1
    free = ~np.isin(e,CONTROLLED).any(axis=1)
    tensile = np.maximum(0,strain)
    # Spatial empirical nearest-rank P95 per frame (NOT a percentile over time).
    # 824 edges have both endpoints free in this eight-node grasp arrangement.
    rank = int(np.ceil(.95*free.sum()))-1
    p95 = np.partition(tensile[:,free],rank,axis=1)[:,rank]
    rms = lambda a,axis=1: np.sqrt(np.mean(a*a,axis=axis))
    v = np.full((len(p),N),np.nan)
    v[1:] = np.linalg.norm(np.diff(p,axis=0),axis=2)/DT
    error = np.linalg.norm(p[:,CONTROLLED]-target,axis=2)
    centers = target.reshape(len(t),2,4,3).mean(axis=2)
    actual_centers = p[:,CONTROLLED].reshape(len(t),2,4,3).mean(axis=2)
    m = pd.DataFrame(dict(step=np.arange(len(t)),time_s=t,phase=phase,solver_ms=run['timing'],
        rms_strain=rms(strain), max_tensile=tensile.max(axis=1),pct_gt_1=(strain>.01).mean(axis=1)*100,
        rms_u=rms(strain[:,run['direction']=='u']),rms_v=rms(strain[:,run['direction']=='v']),
        p95_free_tensile=p95,peak_free_tensile=tensile[:,free].max(axis=1),
        pct_free_gt_1=(strain[:,free]>.01).mean(axis=1)*100,rms_free_strain=rms(strain[:,free]),
        rms_speed_mps=rms(v),rms_free_speed_mps=rms(v[:,FREE_NODES]),
        rms_corner_speed_mps=rms(v[:,FREE_CORNERS]),control_max_error_m=error.max(axis=1),
        control_rms_error_m=rms(error),command_span_m=np.linalg.norm(centers[:,1]-centers[:,0],axis=1),
        actual_span_m=np.linalg.norm(actual_centers[:,1]-actual_centers[:,0],axis=1),
        command_lift_m=centers[:,:,1].mean(axis=1)-centers[0,:,1].mean(),
        command_fore_aft_m=centers[:,:,2].mean(axis=1)-centers[0,:,2].mean(),
        minimum_y_m=p[:,:,1].min(axis=1)))
    run['metrics']=m
    run['free_edge_count']=int(free.sum())
    return m


def settling(m,threshold=SETTLING_SPEED_MPS,dwell=SETTLING_DWELL_S):
    """Velocity sample at k describes interval (t[k-1], t[k]].

    Primary settling: earliest start of the final contiguous interval with
    corner RMS speed below threshold, if it lasts at least dwell seconds.
    Also record the first dwell, even if motion subsequently resurges.
    A failure is right-censored, not assigned an artificial settling time.
    """
    h=m[m.phase=='hold']; speed=h.rms_corner_speed_mps.to_numpy(); ts=h.time_s.to_numpy()
    good=np.isfinite(speed)&(speed<threshold)
    required=int(np.ceil(dwell/DT-1e-9))
    first=np.nan; first_confirm=np.nan; n=0
    for k,b in enumerate(good):
        n=n+1 if b else 0
        if n>=required:
            first=max(0.,ts[k-required+1]-DT-HOLD_START_S)
            first_confirm=ts[k]-HOLD_START_S
            break
    bad=np.flatnonzero(~good)
    k=int(bad[-1])+1 if len(bad) else 0
    persistent=(len(good)-k)>=required
    primary=max(0.,ts[k]-DT-HOLD_START_S) if persistent else np.nan
    confirmed=ts[k+required-1]-HOLD_START_S if persistent else np.nan
    return dict(settling_time_s=primary,settling_confirm_s=confirmed,
                first_dwell_start_s=first,first_dwell_confirm_s=first_confirm,
                settled=bool(persistent),settling_observation_s=HOLD_DURATION_S,
                settling_threshold_mps=threshold,settling_dwell_s=dwell)


def describe(m):
    # Exclude frame zero from time averages, as in the original benchmark.
    d=m[m.step>0]
    return dict(mean_rms_strain_pct=100*d.rms_strain.mean(),peak_tensile_pct=100*d.max_tensile.max(),
        mean_p95_free_pct=100*d.p95_free_tensile.mean(),peak_p95_free_pct=100*d.p95_free_tensile.max(),
        mean_free_edges_gt1_pct=d.pct_free_gt_1.mean(),peak_free_tensile_pct=100*d.peak_free_tensile.max(),
        mean_rms_speed_mps=d.rms_speed_mps.mean(),peak_rms_speed_mps=d.rms_speed_mps.max(),
        peak_corner_speed_mps=d.rms_corner_speed_mps.max(),mean_corner_speed_mps=d.rms_corner_speed_mps.mean(),
        max_target_error_mm=1000*d.control_max_error_m.max(),rms_target_error_mm=1000*np.sqrt(np.mean(d.control_rms_error_m**2)))


def summarize(run):
    s,m=run['settings'],run['metrics']; result=describe(m)
    timing=m.loc[m.time_s>=TIMING_WARMUP_S,'solver_ms'].dropna()
    hold=m[m.phase=='hold']
    result.update(settling(m))
    # The stationary hold should not dilute the active-motion statistics.
    motion = describe(m[(m.time_s>1)&(m.time_s<=10)])
    hold_stats = describe(hold)
    result.update({f'motion_{k}':v for k,v in motion.items()})
    result.update({f'hold_{k}':v for k,v in hold_stats.items()})
    return dict(run=run['folder'].name,simulator=s.simulator,substeps=int(s.substeps),
                protocol_signature=run['protocol_signature'],free_edge_count=run['free_edge_count'],
                timing_scope=s.timing_scope,median_update_ms=timing.median() if len(timing) else np.nan,
                p95_update_ms=timing.quantile(.95) if len(timing) else np.nan,
                final_second_corner_speed_mps=hold.loc[hold.time_s>END_TIME_S-1,'rms_corner_speed_mps'].mean(),
                tracking_ok=bool(result['max_target_error_mm']<=1000*TRACKING_TOLERANCE_M),
                max_command_verification_error_mm=1000*run['command_error'],notes=run['notes'].strip(),**result)
#endregion

#region 5. Cross-run verification and plots

def pairwise(runs):
    rows=[]
    for i,a in enumerate(runs):
        for b in runs[i+1:]:
            if a['settings'].simulator==b['settings'].simulator: continue
            cmd=np.linalg.norm(a['target']-b['target'],axis=2)
            rest=np.linalg.norm(a['rest']-b['rest'],axis=1)
            shape=np.linalg.norm(a['p']-b['p'],axis=2)
            held=np.linalg.norm(a['p'][:,CONTROLLED]-b['p'][:,CONTROLLED],axis=2)
            same=cmd.max()<=COMMAND_TOLERANCE_M and rest.max()<=REST_TOLERANCE_M
            rows.append(dict(run_a=a['folder'].name,run_b=b['folder'].name,
                same_command_and_reference=bool(same),command_max_diff_mm=cmd.max()*1000,
                rest_max_diff_mm=rest.max()*1000,held_actual_max_diff_mm=held.max()*1000,
                actual_free_node_spatiotemporal_rmse_mm=1000*np.sqrt(np.mean(shape[:,FREE_NODES]**2)) if same else np.nan,
                both_tracking_ok=bool(a['summary']['tracking_ok'] and b['summary']['tracking_ok'])))
    return pd.DataFrame(rows,columns=['run_a','run_b','same_command_and_reference','command_max_diff_mm',
        'rest_max_diff_mm','held_actual_max_diff_mm','actual_free_node_spatiotemporal_rmse_mm','both_tracking_ok'])


def save(fig,folder,name):
    for ext in FORMATS: fig.savefig(folder/f'{name}.{ext}',dpi=DPI,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)


def decorate(ax,labels=False):
    ax.axvspan(HOLD_START_S,END_TIME_S,color='#a5a5a5',alpha=.13,zorder=0)
    for x in BOUNDARIES[1:-1]: ax.axvline(x,color='.6',lw=.65,ls=':',zorder=0)
    ax.grid(True,axis='y'); ax.set_xlim(0,END_TIME_S); ax.set_ylim(bottom=0)
    if labels:
        for name,a,b in zip(PHASES,BOUNDARIES[:-1],BOUNDARIES[1:]):
            if b-a>=3: ax.text((a+b)/2,.98,name.capitalize(),transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=8)


def plot_group(runs,folder):
    """Pool only genuine repeats with identical configuration notes and timing scope."""
    folder.mkdir(parents=True,exist_ok=True)
    groups={}
    for r in runs:
        s=r['settings']
        key=(str(s.simulator),int(s.substeps),r['notes'],str(s.timing_scope))
        groups.setdefault(key,[]).append(r)
    configs={}
    for key in groups: configs[(key[0],key[1])]=configs.get((key[0],key[1]),0)+1
    channels=[('rms_strain',100,r'$\varepsilon_{\mathrm{RMS}}$ (%)'),
              ('p95_free_tensile',100,r'$\varepsilon_{95,\mathrm{free}}^+$ (%)'),
              ('rms_speed_mps',1,r'$v_{\mathrm{RMS}}$ (m/s)'),
              ('rms_corner_speed_mps',1,r'$v_{\mathrm{corner}}$ (m/s)')]
    fig,axes=plt.subplots(4,1,figsize=(3.45,5.25),sharex=True)
    fig2,ax2=plt.subplots(figsize=(3.45,2.1),layout='constrained')
    # Compact right-hand column of Fig. 3: one legend, two motion histories,
    # and a separate time axis for the stationary hold. No P95 panel here.
    paper = plt.figure(figsize=(3.45, 3.65))
    gs = paper.add_gridspec(3, 1, height_ratios=(1, 1, 1.05), hspace=.29)
    pa = paper.add_subplot(gs[0])
    pb = paper.add_subplot(gs[1], sharex=pa)
    # A little extra separation between the two independent x-axis labels.
    pc = paper.add_subplot(gs[2])
    paper_axes = {'rms_strain': pa, 'rms_speed_mps': pb}
    paper_positive_speeds = True
    t=runs[0]['t']; counters={}
    for key,rs in sorted(groups.items()):
        sim,ss,_,_=key; base=(sim,ss); counters[base]=counters.get(base,0)+1
        label=(r'$\mathit{clothilde}$' if sim=='Clothilde' else 'Obi')+rf', $S={ss}$'
        if configs[base]>1: label+=f' [config {counters[base]}]'
        color='#ff7f0e' if sim=='Clothilde' else ('#1f77b4' if ss<=4 else '#17becf')
        ls=['-', '--', '-.', ':'][(counters[base]-1)%4]
        if any(not r['summary']['tracking_ok'] for r in rs): label+='*'
        for ax,(col,fac,_) in zip(axes,channels):
            values=np.stack([r['metrics'][col].to_numpy()*fac for r in rs])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                med=np.nanmedian(values,axis=0)
                ax.plot(t,med,color=color,ls=ls,label=label)
                if col in paper_axes:
                    paper_axes[col].plot(t,med,color=color,ls=ls,label=label)
                if len(rs)>1:
                    lo,hi=np.nanquantile(values,[.25,.75],axis=0)
                    ax.fill_between(t,lo,hi,color=color,alpha=.13,lw=0)
                    if col in paper_axes:
                        paper_axes[col].fill_between(t,lo,hi,color=color,alpha=.13,lw=0)
        hold_mask = t > HOLD_START_S + 1e-8
        hold_t = t[hold_mask]-HOLD_START_S
        speeds=np.stack([r['metrics'].rms_corner_speed_mps.to_numpy()[hold_mask] for r in rs])
        hold_med = np.median(speeds,axis=0)
        ax2.plot(hold_t,hold_med,color=color,ls=ls,label=label)
        pc.plot(hold_t,hold_med,color=color,ls=ls,label=label)
        paper_positive_speeds = paper_positive_speeds and bool(np.all(hold_med > 0))
        if len(rs)>1:
            lo,hi=np.quantile(speeds,[.25,.75],axis=0)
            pc.fill_between(hold_t,lo,hi,color=color,alpha=.13,lw=0)
            paper_positive_speeds = paper_positive_speeds and bool(np.all(lo > 0))
    for j,(ax,(_,_,label)) in enumerate(zip(axes,channels)):
        decorate(ax,labels=False);ax.set_ylabel(label)
        ax.text(.98,.96,f'({chr(97+j)})',transform=ax.transAxes,ha='right',va='top',fontsize=8)
    axes[-1].axhline(SETTLING_SPEED_MPS,color='.3',ls='--',lw=.75)
    axes[-1].set_xlabel('Simulated time (s)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=min(2,len(handles)),frameon=False,bbox_to_anchor=(.56,.995))
    fig.subplots_adjust(left=.23,right=.985,bottom=.09,top=.88 if len(handles)<=4 else .80,hspace=.22)
    fig.align_ylabels(axes);save(fig,folder,'dynamic_comparison')
    ax2.axhline(SETTLING_SPEED_MPS,color='.3',ls='--',lw=.8,label='Settling threshold')
    ax2.set(xlabel='Time since stationary hold began (s)',ylabel=r'$v_{\mathrm{corner}}$ (m/s)',xlim=(0,HOLD_DURATION_S),ylim=(0,None))
    ax2.set_yscale('symlog',linthresh=SETTLING_SPEED_MPS/10)
    ax2.grid(True);ax2.legend(loc='best',fontsize=7);save(fig2,folder,'dynamic_settling')
    # Publication figure. Panel (c) uses true log scaling if all displayed
    # values are positive, otherwise symlog preserves the zero observations.
    for ax, lab in ((pa,r'$\varepsilon_{\mathrm{RMS}}$ (%)'),(pb,r'$v_{\mathrm{RMS}}$ (m/s)')):
        decorate(ax,labels=False); ax.set_ylabel(lab)
        ax.set_xticks(np.arange(0,END_TIME_S+.01,2.5))
    pa.tick_params(labelbottom=False)
    pb.set_xlabel('Simulated time (s)',labelpad=1.5)
    pc.axhline(SETTLING_SPEED_MPS,color='.3',ls='--',lw=.8)
    pc.set(xlabel='Time since hold began (s)',ylabel=r'$v_{\mathrm{corner}}$ (m/s)',
           xlim=(0,HOLD_DURATION_S),xticks=np.arange(0,HOLD_DURATION_S+.01,1))
    if paper_positive_speeds:
        pc.set_yscale('log')
    else:
        pc.set_yscale('symlog',linthresh=SETTLING_SPEED_MPS/10)
        pc.set_ylim(bottom=0)
    pc.grid(True,which='major',axis='both')
    for i,ax in enumerate((pa,pb,pc)):
        ax.text(.98,.96,f'({chr(97+i)})',transform=ax.transAxes,ha='right',va='top',
                fontsize=8,bbox=dict(facecolor='white',edgecolor='none',pad=.35,alpha=.8))
        ax.tick_params(direction='out',length=2.5)
    ph,pl=pa.get_legend_handles_labels()
    paper.legend(ph,pl,loc='upper center',ncol=min(3,len(ph)),frameon=False,
                 fontsize=7.6,handlelength=1.9,columnspacing=.85,bbox_to_anchor=(.56,.99))
    paper.subplots_adjust(left=.215,right=.985,bottom=.115,top=.89 if len(ph)<=3 else .82)
    # Make the gap before the hold-only plot larger without enlarging the page.
    a,b,c=(ax.get_position() for ax in (pa,pb,pc))
    # Shift the shared-time pair slightly up and shrink them a little to keep
    # panel (b)'s time label clear of panel (c)'s top border.
    gap=.045
    pb.set_position([b.x0,b.y0+gap,b.width,b.height-gap])
    paper.align_ylabels((pa,pb,pc))
    save(paper,folder,'dynamic_manipulation_paper')
    # All runs in this protocol group must have the same analytic targets.
    m=runs[0]['metrics']; fig,ax=plt.subplots(3,1,figsize=(3.45,3.55),sharex=True,layout='constrained')
    for a,c,l in zip(ax,['command_lift_m','command_fore_aft_m','command_span_m'],['Lift (m)','Fore-aft (m)','Grasp span (m)']):
        a.plot(t,m[c],color='#4c4c4c');a.set_ylabel(l);a.axvspan(HOLD_START_S,END_TIME_S,color='.5',alpha=.1)
        for x in BOUNDARIES[1:-1]:a.axvline(x,color='.6',lw=.65,ls=':')
        a.grid(True);a.set_xlim(0,END_TIME_S)
    ax[-1].set_xlabel('Simulated time (s)');save(fig,folder,'prescribed_trajectory')
#endregion

#region 6. Main pipeline

def main():
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    valid=[]; rejected=[]; phase_rows=[]; sensitivity=[]
    for settings in sorted(DATA_DIR.rglob('settings.csv')):
        if OUTPUT_DIR in settings.parents:continue
        folder=settings.parent
        try:
            run=load_run(folder);m=measure(run);run['summary']=summarize(run)
            valid.append(run)
            dest=OUTPUT_DIR/'per_run'/folder.relative_to(DATA_DIR);dest.mkdir(parents=True,exist_ok=True)
            m.to_csv(dest/'metrics.csv',index=False)
            for phase,d in m.groupby('phase',sort=False):
                phase_rows.append(dict(run=folder.name,simulator=run['settings'].simulator,substeps=int(run['settings'].substeps),phase=phase,**describe(d)))
            for threshold in (.005,.01,.02):
                sensitivity.append(dict(run=folder.name,simulator=run['settings'].simulator,substeps=int(run['settings'].substeps),**settling(m,threshold)))
            print('Loaded',folder.name,'| max tracking error (mm):',round(run['summary']['max_target_error_mm'],4))
        except (OSError,ValueError,TypeError,KeyError,AttributeError,IndexError) as exc:
            rejected.append(dict(folder=str(folder),reason=str(exc)));print('SKIP',folder.name,exc)
    pd.DataFrame(rejected,columns=['folder','reason']).to_csv(OUTPUT_DIR/'rejected_runs.csv',index=False)
    if not valid:
        print('No completed compatible runs; see rejected_runs.csv.');return
    summary=pd.DataFrame([r['summary'] for r in valid]);summary.to_csv(OUTPUT_DIR/'summary.csv',index=False)
    pd.DataFrame(phase_rows).to_csv(OUTPUT_DIR/'phase_summary.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(OUTPUT_DIR/'settling_sensitivity.csv',index=False)
    pairwise(valid).to_csv(OUTPUT_DIR/'trajectory_checks.csv',index=False)
    keys=sorted(set(r['protocol_signature'] for r in valid))
    for key in keys:
        selected=[r for r in valid if r['protocol_signature']==key]
        plot_group(selected,OUTPUT_DIR if len(keys)==1 else OUTPUT_DIR/key)
    print('\nPer-run summary:')
    print(summary[['simulator','substeps','mean_rms_strain_pct','mean_p95_free_pct','peak_tensile_pct','settling_time_s','settled','max_target_error_mm','tracking_ok','median_update_ms']].to_string(index=False,float_format=lambda x:f'{x:.5g}'))
    print('\n* Plot legend: run exceeds the 1 mm boundary-tracking diagnostic; not silently discarded.')
    print(f'NaN settling time = not confirmed settled during the {HOLD_DURATION_S:g} s hold; missing timing is not imputed.')
    print('Check trajectory_checks.csv before claiming equal imposed boundary conditions.')
    print('Results:',OUTPUT_DIR)

if __name__=='__main__':main()
#endregion
