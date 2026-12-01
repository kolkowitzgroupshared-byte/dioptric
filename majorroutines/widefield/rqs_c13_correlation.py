"""Correlated RQS: two independently selected DD masks, phase-cycled SCC.

Native stochastic/quantum bath protocol, not Harvard's linear estimator.
T is the window from end of preparation to start of projection pi/2.
No hardware calls on import or during build_protocol.
"""
from __future__ import annotations
import itertools
import json
import hashlib
import numpy as np
from utils.rqs_multisine_core import compile_bank, exact_response

CLOCK_NS = 4
GAMMA_C13 = 1070.5
# Measured from 32 switch windows in the Nov 28 microwave-only simulation
# (chain 1, 92/44 ns pulses, two X refocusing pulses in each block).
PILOT_R_CC = (11, 27, 35)
PILOT_S_CC = (27, 27, 35)
PILOT_LAG_CC = 10


def _ticks(ns, name):
    n = round(float(ns) / CLOCK_NS)
    if not np.isfinite(ns) or abs(n * CLOCK_NS - ns) > 1e-6:
        raise ValueError(f"{name} must be a multiple of 4 ns")
    return int(n)


def build_protocol(*, duration_us=60., n_pi=4, n_masks=2,
                   frequencies_hz=None, field_g=31.2, seed=37,
                   bank_size=8192, mask_mode="multisine", phase_cycle="auto",
                   pairs=None, lag_ns=None, pi_ns=92, pi2_ns=44,
                   wait_corrections_cc=(0, 0, 0), wait_corrections_s_cc=None,
                   lag_correction_cc=0):
    """n_pi: integer or list of allowed counts; n_masks per count.
    P (or P4, P8 etc) is periodic; R1, R2... are random.
    Default pairs: each periodic self-pair and all ordered random pairs.
    For short T, default compiler grid scales with pulse count, NOT field.
    Explicit frequencies_hz override. mask_mode='uniform' is random timing
    without a frequency-grid conditioning requirement (not multisine RQS).
    Corrections correspond to first, internal, final waits and storage lag;
    must be measured for this QUA implementation before hardware use.
    """
    total = _ticks(duration_us * 1000, "duration")
    pc = _ticks(pi_ns, "pi width")
    p2 = _ticks(pi2_ns, "pi/2 width")
    counts = [int(n_pi)] if isinstance(n_pi, (int, np.integer)) else list(n_pi)
    if not counts or any(not isinstance(n, (int, np.integer)) or n < 1 for n in counts):
        raise ValueError("n_pi must be positive integer(s)")
    counts = sorted(set(map(int, counts)))
    if max(counts) > 64 or not 1 <= n_masks <= 64:
        raise ValueError("Pilot limit: 64 pi pulses and 64 random masks per count")
    if pc <= 0 or p2 <= 0 or total <= 0 or not np.isfinite(field_g) or field_g <= 0:
        raise ValueError("Invalid timing or field")
    if wait_corrections_s_cc is None:
        wait_corrections_s_cc = wait_corrections_cc
    if (len(wait_corrections_cc) != 3 or len(wait_corrections_s_cc) != 3
            or any(int(x) != x or x < 0 for x in
                   (*wait_corrections_cc, *wait_corrections_s_cc, lag_correction_cc))):
        raise ValueError("Corrections must be nonnegative integer clock cycles")
    corr_r = tuple(map(int, wait_corrections_cc))
    corr_s = tuple(map(int, wait_corrections_s_cc))
    corr = tuple(max(a,b) for a,b in zip(corr_r,corr_s))
    if phase_cycle not in ("auto", "X", "XY4", "XY8"):
        raise ValueError("phase_cycle must be auto, X, XY4 or XY8")
    if mask_mode not in ("multisine", "uniform"):
        raise ValueError("mask_mode must be multisine or uniform")
    f_grid_max = (max(counts)/2+1.01)/(total*4e-9)
    if frequencies_hz is not None:
        f_grid = np.asarray(frequencies_hz,float)
        if f_grid.ndim!=1 or not len(f_grid) or np.any(~np.isfinite(f_grid)) or np.any(f_grid<=0):
            raise ValueError("Frequency grid must be positive and finite")
        f_grid_max=float(f_grid.max())
    target_max_hz=max(field_g*GAMMA_C13,f_grid_max)
    if lag_ns is None:
        # At least four samples per cycle of highest nominal target;
        # keep the original 4 us spacing for the low-frequency pilot.
        spacing_ns=min(4000,4*int(1e9/(4*target_max_hz)//4))
        if spacing_ns<4:
            raise ValueError("Target frequency too high for default storage-delay grid")
        start_ns=max(200,4*(int(lag_correction_cc)+4))
        lag_ns=start_ns+np.arange(16)*spacing_ns
    lags = [_ticks(x, "lag") for x in lag_ns]
    if not lags or len(set(lags)) != len(lags) or min(lags)-lag_correction_cc < 4:
        raise ValueError("Storage waits must be unique and at least 16 ns after correction")
    rng = np.random.default_rng(seed)
    masks = {}
    banks = []
    duration_s = total * 4e-9
    f_l = field_g * GAMMA_C13
    def add(name, centers, n, kind):
        centers = list(map(int, centers))
        # Use consistent integer pulse STARTS, including odd-width pulses.
        starts = [c - pc//2 for c in centers]
        gaps = [starts[0]] + [b-a-pc for a,b in zip(starts[:-1],starts[1:])] + [total-starts[-1]-pc]
        def corrected_for(c):
            return [gaps[0]-c[0]] + [g-c[1] for g in gaps[1:-1]] + [gaps[-1]-c[2]]
        corrected = corrected_for(corr_r)
        corrected_s = corrected_for(corr_s)
        if min(corrected+corrected_s) < 4 or sum(gaps)+n*pc != total:
            raise ValueError(f"Mask {name} violates finite-pulse timing")
        cycle = phase_cycle
        if cycle == "auto":
            cycle = "XY8" if n%8 == 0 else ("XY4" if n%4 == 0 else "X")
        if (cycle == "XY4" and n%4) or (cycle == "XY8" and n%8):
            raise ValueError("XY4/XY8 requires complete phase cycles; use X or auto for other counts")
        axes = {"X":[0], "XY4":[0,90,0,90], "XY8":[0,90,0,90,90,0,90,0]}[cycle]
        actual_centers = [(a+pc/2)*CLOCK_NS for a in starts]
        # Ideal instantaneous-pulse complex response, normalized by T.
        # exact_response accepts fractional ticks for odd-width pulses.
        v = exact_response([f_l], np.array(actual_centers)/4, 4e-9, total, 1/(2*np.pi))
        masks[name] = dict(name=name, kind=kind, n_pi=n, phase_cycle=cycle,
            axes_deg=[axes[i%len(axes)] for i in range(n)],
            pulse_centers_ns=actual_centers, gaps_cc=gaps, corrected_gaps_cc=corrected,
            corrected_gaps_s_cc=corrected_s,
            filter_at_larmor=[float(v[0]/duration_s), float(v[1]/duration_s)])
    rid=0
    for n in counts:
        p = "P" if len(counts)==1 else f"P{n}"
        add(p, np.rint((np.arange(n)+.5)*total/n).astype(int), n, "periodic")
        grid = np.asarray(frequencies_hz if frequencies_hz is not None else
            [(n/2+1.01*k)/duration_s for k in (-1,0,1) if n/2+1.01*k>0], float)
        candidates=[]
        if mask_mode=="multisine":
            bank=compile_bank(grid, duration_us=duration_us, seed=seed+n,
                pool_size=bank_size, pi_ns=pi_ns, buffer_ns=max(16,4*(max(corr)+4)),
                max_pulses=max(48,n+8))
            candidates=list(dict.fromkeys(tuple(x) for x in bank.pulses_ticks if len(x)==n))
            rng.shuffle(candidates)
            banks.append(dict(n_pi=n, frequencies_hz=grid.tolist(), condition=bank.condition,
                              exact_count_candidates=len(candidates)))
        else:
            # Draw random pulse starts with sufficient free waits.
            margin=pc+max(corr)+4
            for _ in range(max(1000, n_masks*100)):
                free=total-(n+1)*margin
                if free<0: break
                x=tuple(np.sort(rng.integers(0,free+1,n))+margin*np.arange(1,n+1))
                if x not in candidates: candidates.append(x)
                if len(candidates)>=n_masks*4: break
        got=0
        for x in candidates:
            try:
                add(f"R{rid+1}", x, n, mask_mode)
            except ValueError as exc:
                if "violates finite-pulse timing" not in str(exc): raise
                continue
            rid+=1; got+=1
            if got==n_masks: break
        if got<n_masks:
            raise ValueError(f"Only {got} valid {n}-pulse masks; change grid, T, bank size or mask_mode")
    if pairs is None:
        ps=[(k,k) for k in masks if k.startswith("P")]
        rs=[k for k in masks if k.startswith("R")]
        pairs=ps+list(itertools.product(rs, repeat=2))
    pairs=[tuple(x) for x in pairs]
    if not pairs or len(set(pairs))!=len(pairs) or any(len(x)!=2 or any(k not in masks for k in x) for x in pairs):
        raise ValueError("pairs must be unique ordered pairs of existing mask names")
    rows=[]
    for r,s in pairs:
        for lag in lags:
            for a,b in itertools.product((1,-1), repeat=2):
                # Odd all-X first block reverses its Y component.
                weight=a*b*(-1)**masks[r]["n_pi"]
                rows.append(dict(r=r,s=s,lag_ns=lag*4,a=a,b=b,weight=weight))
    if len(rows)>4096:
        raise ValueError("More than 4096 settings: split into separate lag/pair batches")
    proto=dict(schema_version=2, duration_us=float(duration_us), field_g=float(field_g),
        larmor_hz=f_l, nominal_target_max_hz=target_max_hz,
        lag_nyquist_hz=(1e9/(8*max(np.diff(sorted(lags)))) if len(lags)>1 else None),
        pi_ns=int(pi_ns), pi2_ns=int(pi2_ns),
        wait_corrections_cc=list(corr_r), wait_corrections_s_cc=list(corr_s),
        lag_correction_cc=int(lag_correction_cc),
        seed=int(seed), mask_mode=mask_mode, banks=banks, masks=masks,
        pairs=[list(p) for p in pairs], lags_ns=[x*4 for x in lags], steps=rows,
        timing_convention="end prep pi2 to start projection pi2; lag end storage to start retrieval",
        signal="phase-cycled Z; ideal weight a*b*(-1)**n_pi_first")
    proto["sha256"]=hashlib.sha256(json.dumps(proto,sort_keys=True).encode()).hexdigest()
    return proto


def sequence_args(proto, order):
    """Flatten mask timings for QUA; rows are indexed in shuffled order."""
    names=list(proto["masks"])
    masks=[proto["masks"][k] for k in names]
    waits=[]; axes=[]; offsets=[0]; counts=[]
    # Duplicate mask entries by block role, not by measurement setting.
    # The QUA loop itself is unchanged, preserving its instruction structure.
    separate = any(m.get("corrected_gaps_s_cc",m["corrected_gaps_cc"]) != m["corrected_gaps_cc"] for m in masks)
    for role in (("r","s") if separate else ("r",)):
        for m in masks:
            waits.extend(m.get("corrected_gaps_s_cc",m["corrected_gaps_cc"]) if role=="s" else m["corrected_gaps_cc"])
            axes.extend(m["axes_deg"]+[0])
            offsets.append(len(waits))
            counts.append(m["n_pi"])
    rows=[proto["steps"][int(i)] for i in order]
    return [waits,axes,offsets,counts,
            [names.index(x["r"]) for x in rows],
            [names.index(x["s"])+(len(names) if separate else 0) for x in rows],
            [x["lag_ns"]//4-proto["lag_correction_cc"] for x in rows],
            [0 if x["a"]==1 else 180 for x in rows],
            [0 if x["b"]==1 else 180 for x in rows]]


def main(nv_list, *, num_reps=4, num_runs=20, uwave_ind_list=(1,),
         timing_verified=None, wait_corrections_cc=None, wait_corrections_s_cc=None,
         lag_correction_cc=None, **kwargs):
    """Use measured pilot corrections automatically for the supported configuration.
    Other pulse configurations require explicitly verified corrections.
    """
    if timing_verified is False:
        raise RuntimeError("Timing explicitly disabled; omit timing_verified to use the measured pilot defaults")
    if not nv_list or len(uwave_ind_list)!=1 or num_reps<2 or num_reps%2 or num_runs<1:
        raise ValueError("Need calibrated NVs, one MW chain, even reps and positive runs")
    from majorroutines.widefield import base_routine
    from utils import tool_belt as tb, widefield, data_manager as dm
    uw=int(uwave_ind_list[0])
    cfg=tb.get_virtual_sig_gen_dict(uw)
    pi_ns, pi2_ns = int(cfg["pi_pulse"]), int(cfg["pi_on_2_pulse"])
    pilot = (uw==1 and (pi_ns,pi2_ns)==(92,44)
             and isinstance(kwargs.get("n_pi",4),(int,np.integer))
             and kwargs.get("n_pi",4)==2 and kwargs.get("phase_cycle","auto") in ("auto","X"))
    automatic = all(x is None for x in (wait_corrections_cc,wait_corrections_s_cc,lag_correction_cc))
    if automatic and pilot:
        wait_corrections_cc,wait_corrections_s_cc,lag_correction_cc = PILOT_R_CC,PILOT_S_CC,PILOT_LAG_CC
        print("Using measured microwave-only pilot corrections; full SCC timing and physical phases not independently verified.",flush=True)
    elif timing_verified is not True or wait_corrections_cc is None or wait_corrections_s_cc is None or lag_correction_cc is None:
        raise RuntimeError("Outside measured pilot defaults: supply separate verified R/S and lag corrections with timing_verified=True")
    proto=build_protocol(pi_ns=pi_ns, pi2_ns=pi2_ns,
        wait_corrections_cc=wait_corrections_cc, wait_corrections_s_cc=wait_corrections_s_cc,
        lag_correction_cc=lag_correction_cc, **kwargs)
    proto["timing_validation_status"] = "microwave_only_measured_pilot" if automatic else "user_verified"
    proto["sha256"] = hashlib.sha256(json.dumps({k:v for k,v in proto.items() if k!="sha256"},sort_keys=True).encode()).hexdigest()
    base_args=widefield.get_base_scc_seq_args(nv_list,[uw])
    pulse_gen=tb.get_server_pulse_gen()
    def run_fn(order):
        pulse_gen.stream_load("rqs_c13_correlation.py",
            tb.encode_seq_args([base_args,*sequence_args(proto,order)]),num_reps)
    print("Correlated RQS:",len(proto["steps"]),"settings;",proto["duration_us"],"us/block")
    nyq=proto["lag_nyquist_hz"]
    if nyq is not None and nyq<proto["nominal_target_max_hz"]:
        print("WARNING: delay grid may alias target frequencies above",nyq,"Hz")
    raw=base_routine.main(nv_list=nv_list,num_steps=len(proto["steps"]),
        num_reps=num_reps,num_runs=num_runs,run_fn=run_fn,uwave_ind_list=[uw],
        num_exps=2,ref_by_rep_parity=True,load_iq=True)
    complete=sum(x is not None for x in raw["step_ind_master_list"])
    raw.update(timestamp=dm.get_time_stamp(),rqs_correlation_protocol=proto,
               rqs_complete=complete==num_runs,rqs_completed_runs=complete)
    path=dm.get_file_path(__file__,raw["timestamp"],widefield.get_repr_nv_sig(nv_list).name)
    dm.save_raw_data(raw.copy(),path)
    tb.reset_cfm()
    return raw
