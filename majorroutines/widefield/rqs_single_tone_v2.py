"""DC-balanced single-tone follow-up. No hardware action unless execute=True.
Reuse exact validated OPX timing rows, with common X/Y masks.
"""
from pathlib import Path
import hashlib,json,datetime,math
import numpy as np
import pandas as pd

PRESET="centered_single"
FREQ=16700.
AMP=.06
PHASES=(0.,90.,180.,270.)
def design(num_masks=64):
    from majorroutines.widefield import rqs_optimized_tones as opt
    bundle,timing,info=opt._read(PRESET)
    acq=pd.read_csv(timing/"opx_ready_acquisition.csv")
    pool=np.load(bundle/"pool.npz")
    x=acq[(acq.basis=="X")&(acq.pulse_count==2)&(acq.shots==1)]
    y=acq[(acq.basis=="Y")&(acq.pulse_count==2)&(acq.shots==1)]
    xx={int(r.sequence_index):int(i) for i,r in x.iterrows()}
    yy={int(r.sequence_index):int(i) for i,r in y.iterrows()}
    cand=[]
    for k in sorted(xx.keys()&yy.keys()):
        rx,ry=acq.loc[xx[k]],acq.loc[yy[k]]
        assert rx.pi_centers_ns_from_sensing_start==ry.pi_centers_ns_from_sensing_start
        assert rx.waits_cc==ry.waits_cc
        c=np.array([float(v) for v in rx.pi_centers_ns_from_sensing_start.split(";")])*1e-9
        T=info["sensing_ns"]*1e-9
        assert abs(c[1]-c[0]-T/2)<=4.1e-9
        n=len(pool["initial_signs"]); sign=int(pool["initial_signs"][k%n])*(1 if k<n else -1)
        e=np.r_[0,c,T];l,r=e[:-1],e[1:]
        f=FREQ;v=(r-l)*np.sinc((r-l)*f);ang=np.pi*f*(r+l)
        z=2*np.pi*2802.5*(sign*(-1.)**np.arange(3))@np.column_stack([v*np.cos(ang),v*np.sin(ang)])
        assert np.linalg.norm(z)>0
        cand.append((k,xx[k],yy[k],str(rx.pi_centers_ns_from_sensing_start),z))
    if not isinstance(num_masks,int) or num_masks<4 or num_masks>len(set(v[3] for v in cand)):
        raise ValueError("Unsupported number of distinct physical masks")
    chosen=[];used=set()
    for ang in np.arange(num_masks)*2*np.pi/num_masks:
        def cost(v):
            p=np.arctan2(v[4][1],v[4][0])
            return abs(np.angle(np.exp(1j*(p-ang))))
        v=min((v for v in cand if v[3] not in used),key=cost)
        chosen.append(v);used.add(v[3])
    z=np.array([v[4] for v in chosen]); cond=float(np.linalg.cond(z))
    if cond>1.25:raise RuntimeError(f"Poor mask conditioning: {cond}")
    return bundle,timing,info,acq,chosen,cond

def _check_mw(info):
    from utils import common
    mw=common.get_config_module().config["Microwaves"]["VirtualSigGens"][1]
    actual=(float(mw["frequency"]),float(mw["uwave_power"]),int(mw["pi_pulse"]),int(mw["pi_on_2_pulse"]))
    expected=(info["mw_frequency_ghz"],info["mw_power_dbm"],info["pi_ns"],info["pi2_ns"])
    if actual!=expected:raise RuntimeError(f"Microwave calibration mismatch: {actual} != {expected}")

def _atomic(p,data):
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(data,indent=2),encoding="utf-8");tmp.replace(p)

def run(nv_list,*,execute=False,num_masks=64,checkpoints=(32,64,128),phases_deg=(30.,),num_reps=2,num_runs=8,masks_per_block=32,run_id=None):
    """Averaging ladder or phase sweep; counts are phase-cycled pairs per mask/basis/condition.
    Checkpoints are cumulative within each phase; hardware runs only with execute=True.
    Reuse the same run_id to resume successful OFF/ON pairs, not incomplete pairs.
    """
    bundle,timing,info,acq,chosen,cond=design(num_masks)
    _check_mw(info)
    cp=tuple(checkpoints); phases=tuple(float(p)%360 for p in phases_deg)
    if not cp or any(type(v)!=int or v<1 for v in cp) or sorted(set(cp))!=list(cp):raise ValueError("Increasing positive integer checkpoints required")
    if any(type(v)!=int or v<1 for v in (num_reps,num_runs,masks_per_block)):raise ValueError("Positive integer repetitions and block size required")
    stride=num_reps*num_runs
    if any(v%stride for v in cp):raise ValueError("Every checkpoint must be divisible by num_reps*num_runs")
    if not phases or any(not math.isfinite(v) for v in phases) or len(set(phases))!=len(phases):raise ValueError("Distinct finite phases required")
    if 4*min(masks_per_block,num_masks)*num_reps>400:raise ValueError("Too many signal shots between drift checks")
    from servers.timing.sequencelibrary.QM_opx.camera import rqs as seq
    for phase in phases:seq.tone_settings([(FREQ,AMP,phase)],info["pi2_ns"],True)
    names=[nv.name for nv in nv_list]
    if not names or len(set(names))!=len(names):raise ValueError("Unique nonempty NV list required")
    # Randomize once; same membership across all conditions and stages.
    order=np.random.default_rng(1216).permutation(num_masks)
    blocks=[]
    for i in range(0,num_masks,masks_per_block):
        block=[row for k in order[i:i+masks_per_block] for row in (chosen[k][1],chosen[k][2])]
        seq.load_rqs_rows(timing,block)
        blocks.append(block)
    if sorted(row for block in blocks for row in block)!=sorted(row for v in chosen for row in v[1:3]):raise RuntimeError("Row coverage mismatch")
    summary=dict(source_plan_id=info["plan_id"],bundle=str(bundle),num_masks=num_masks,condition=cond,
        phases_deg=list(phases),frequency_hz=FREQ,amp_v=AMP,checkpoints=list(cp),num_reps=num_reps,num_runs=num_runs,
        blocks=blocks,mask_indices=[v[0] for v in chosen],mask_centers_ns=[v[3] for v in chosen],
        responses=[v[4].tolist() for v in chosen],nv_names=names,
        pairs_per_condition_per_phase=2*num_masks*cp[-1],
        total_physical_signal_shots=2*2*2*num_masks*cp[-1]*len(phases))
    print(json.dumps({k:v for k,v in summary.items() if k not in ("blocks","mask_indices","mask_centers_ns","responses","nv_names")},indent=2),flush=True)
    if not execute:return summary
    from majorroutines.widefield import rqs
    from utils import tool_belt as tb
    if run_id is None:run_id=datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not run_id or not all(c.isalnum() or c in "_-" for c in run_id):raise ValueError("Invalid run_id")
    out=bundle.parent/"single_tone_v2_runs"/run_id;out.mkdir(parents=True,exist_ok=True)
    manifest=out/"manifest.json"
    state=json.loads(manifest.read_text()) if manifest.exists() else dict(design=summary,completed={},attempts=[])
    if state["design"]!=summary:raise RuntimeError("Resume parameters differ from saved design")
    _atomic(manifest,state)
    print("RQS V2 run_id:",run_id,flush=True)
    # Interleave phases by round, then mask block. Each ON gets its own OFF reference.
    for round_i in range(cp[-1]//stride):
        for phase_i,phase in enumerate(phases):
            for block_i,rows in enumerate(blocks):
                key=f"{round_i}:{phase_i}:{block_i}"
                if key in state["completed"]:continue
                if tb.safe_stop():raise RuntimeError("Safe stop; resume using run_id")
                attempt=dict(key=key,conditions={});state["attempts"].append(attempt);_atomic(manifest,state)
                # Alternate order to reduce slow drift bias.
                conditions=[("OFF",[]),("ON",[(FREQ,AMP,phase)])]
                if (round_i+phase_i+block_i)%2:conditions.reverse()
                for label,tones in conditions:
                    if tb.safe_stop():raise RuntimeError("Safe stop; incomplete pair will be reacquired")
                    print("RQS V2",key,label,"phase",phase,flush=True)
                    data=rqs.main(nv_list,num_reps,num_runs,str(bundle),rows=rows,phase_cycled=True,tones=tones,phase_locked=True)
                    attempt["conditions"][label]=dict(timestamp=data.get("timestamp"),error=data.get("acquisition_error"))
                    _atomic(manifest,state)
                    expected=list(range(len(rqs.build_steps(acq,rows,True))))
                    actual=data.get("step_ind_master_list",[])
                    if data.get("acquisition_error") or len(actual)!=num_runs or any(v is None or sorted(v)!=expected for v in actual) or not np.isfinite(data["counts"]).all():raise RuntimeError(f"Incomplete {key} {label}; reacquire pair on resume")
                state["completed"][key]=attempt["conditions"].copy();_atomic(manifest,state)
        if (round_i+1)*stride in cp:
            print("Completed cumulative checkpoint",(round_i+1)*stride,"pairs per mask/basis/condition",flush=True)
    return state

def phase_sweep(nv_list,*,checkpoints=(32,64),phases_deg=PHASES,**kwargs):
    return run(nv_list,checkpoints=checkpoints,phases_deg=phases_deg,**kwargs)

def signed_echo(nv_list,*,execute=False,amps_v=(0.,.02,.04,.06),phases_deg=PHASES,num_reps=10,num_runs=30,include_x=True):
    """Run IQ Hahn echo with opposite final axes. Analyze signed differences across saved runs."""
    from majorroutines.widefield import rqs_optimized_tones as opt
    _,_,info=opt._read(PRESET);_check_mw(info)
    axes=[(90,0,270),(90,0,90)] if include_x else []
    axes.extend([(90,0,0),(90,0,180)])
    amps=tuple(float(v) for v in amps_v);phases=tuple(float(v)%360 for v in phases_deg)
    if not amps or any(not math.isfinite(v) or v<0 or v>AMP for v in amps):raise ValueError("Use calibrated 0-60 mV range")
    if not phases or any(not math.isfinite(v) for v in phases):raise ValueError("Invalid RF phases")
    if min(num_reps,num_runs)<1:raise ValueError("Positive averaging required")
    summary=dict(freq_hz=FREQ,amps_v=list(amps),phases_deg=list(phases),pulse_axes=axes,num_reps=num_reps,num_runs=num_runs,nv_count=len(nv_list))
    print("Signed IQ Hahn echo:",summary,flush=True)
    if not execute:return summary
    from majorroutines.widefield import spin_echo_tone
    from utils import tool_belt as tb
    out=[]
    for a in axes:
        if tb.safe_stop():raise RuntimeError("Safe stop; prior echo runs saved")
        data=spin_echo_tone.main(nv_list,num_reps=num_reps,num_runs=num_runs,amps_v=amps,freq_hz=FREQ,phases_deg=phases,pulse_phases_deg=a,attenuation_db=None,uwave_ind_list=(1,))
        if data.get("acquisition_error"):raise RuntimeError(str(data["acquisition_error"]))
        out.append(dict(axes=a,timestamp=data.get("timestamp")))
    return out

