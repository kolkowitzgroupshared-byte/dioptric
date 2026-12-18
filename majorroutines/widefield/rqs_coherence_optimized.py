"""Coherence-aware single-tone RQS, P1-P4, validated timing rows only.
No hardware action on import or dry run. Explicit execute and calibration approval required.
"""
import hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from majorroutines.widefield import rqs_single_tone_v2 as v2

DEFAULT_CALIBRATION=Path(r"\\192.168.0.197\G\nvdata\pc_NVOffice\branch_sc_analysis\rqs\2026_12\2026_12_17_matched_NV_visibility_reconstruction\matched_mask_coherence.csv")
MODES=("P1","P2","P3","P4")

def harmonics(t):
    a=2*np.pi*np.asarray(t)/29.94
    return np.column_stack([np.ones_like(a),np.cos(a),np.sin(a),np.cos(2*a),np.sin(2*a)])

def candidates():
    bundle,timing,info,acq,baseline,_=v2.design(64)
    with np.load(bundle/"pool.npz") as pool:
        signs=pool["initial_signs"].copy()
    x=acq[(acq.basis=="X")&(acq.pulse_count==2)&(acq.shots==1)]
    y=acq[(acq.basis=="Y")&(acq.pulse_count==2)&(acq.shots==1)]
    xx={int(r.sequence_index):int(i) for i,r in x.iterrows()}
    yy={int(r.sequence_index):int(i) for i,r in y.iterrows()}
    out=[]
    for k in sorted(xx.keys()&yy.keys()):
        rx,ry=acq.loc[xx[k]],acq.loc[yy[k]]
        text=str(rx.pi_centers_ns_from_sensing_start)
        if text!=str(ry.pi_centers_ns_from_sensing_start) or rx.waits_cc!=ry.waits_cc:
            raise RuntimeError("X/Y timing mismatch")
        c=np.asarray([float(v) for v in text.split(";")])*1e-9
        T=info["sensing_ns"]*1e-9
        if len(c)!=2 or abs(c[1]-c[0]-T/2)>4.1e-9:raise RuntimeError("DC imbalance")
        sign=int(signs[k%len(signs)])*(1 if k<len(signs) else -1)
        ed=np.r_[0,c,T];l,r=ed[:-1],ed[1:]
        f=v2.FREQ;v=(r-l)*np.sinc((r-l)*f);a=np.pi*f*(r+l)
        z=2*np.pi*2802.5*(sign*(-1.)**np.arange(3))@np.column_stack([v*np.cos(a),v*np.sin(a)])
        out.append((k,xx[k],yy[k],text,z))
    lookup={v[0]:i for i,v in enumerate(out)}
    base=np.array([lookup[v[0]] for v in baseline])
    assert np.allclose([out[i][4] for i in base],[v[4] for v in baseline])
    return bundle,timing,info,acq,out,base

def _eig(m):
    return (m[...,0]+m[...,2]-np.hypot(m[...,0]-m[...,2],2*m[...,1]))/2

def _packed(z,c):
    a=z*c[:,None]
    return np.column_stack([a[:,0]**2,a[:,0]*a[:,1],a[:,1]**2])

def _score(packed,ids,units):
    return float(_eig(units@packed[ids]))

def _weights(packed,ids,units,lo,hi):
    """Exact integer coordinate exchange. Fixed total, bounded per-mask allocation."""
    units=units.copy()
    A=packed[ids]
    delta=A[None,:,:]-A[:,None,:] # donor i, receiver j
    for _ in range(10000):
        m=units@A
        gain=_eig(m+delta)
        gain[(units<=lo),:]=-np.inf;gain[:,(units>=hi)]=-np.inf
        i,j=np.unravel_index(np.argmax(gain),gain.shape)
        if gain[i,j]<=_eig(m)+1e-11:return units
        units[i]-=1;units[j]+=1
    raise RuntimeError("Allocation optimization did not converge")

def _select(packed,keys,ids,units):
    """Exchange distinct physical masks to increase weakest-direction information."""
    ids=ids.copy()
    for _ in range(2000):
        m=units@packed[ids]
        occupied=set(keys[ids])
        allowed=np.array([k not in occupied for k in keys])
        gain=_eig(m+units[:,None,None]*(packed[None,:,:]-packed[ids,None,:]))
        gain[:,~allowed]=-np.inf
        i,j=np.unravel_index(np.argmax(gain),gain.shape)
        if gain[i,j]<=_eig(m)+1e-11:return ids
        ids[i]=j
    raise RuntimeError("Mask selection did not converge")

def _joint(packed,keys,ids,units,lo,hi):
    for _ in range(100):
        score=_score(packed,ids,units)
        ids=_select(packed,keys,ids,units)
        units=_weights(packed,ids,units,lo,hi)
        if _score(packed,ids,units)<=score+1e-11:return ids,units
    raise RuntimeError("Joint optimization did not converge")

def _stats(z,c,n):
    a=z*c[:,None];M=(a.T*n)@a/n.sum()
    ev=np.linalg.eigvalsh(M)
    if ev[0]<=0:raise RuntimeError("Rank deficient weighted design")
    return dict(eigenvalues=ev.tolist(),condition=float(np.sqrt(ev[1]/ev[0])),
                cosine_information=float(M[0,0]),sine_information=float(M[1,1]),
                trace_inverse=float(np.trace(np.linalg.inv(M))))

def design_all(*,calibration_path=DEFAULT_CALIBRATION,readout="raw",repetitions=128,num_reps=2,num_runs=8):
    if readout not in ("raw","thresholded"):raise ValueError("Use raw or thresholded design model")
    if any(type(x)!=int or x<=0 for x in (repetitions,num_reps,num_runs)):raise ValueError("Positive integer repetitions required")
    stride=num_reps*num_runs
    if repetitions%stride or repetitions//stride<4:raise ValueError("At least four complete strides per mean mask allocation")
    mean=repetitions//stride;lo=max(1,math.ceil(mean/4));hi=4*mean
    bundle,timing,info,acq,cand,base=candidates()
    keys=np.array([v[3] for v in cand]);t=np.array([float(k.split(";")[0])/1000 for k in keys])
    z=np.array([v[4] for v in cand])
    cal=Path(calibration_path);digest=hashlib.sha256(cal.read_bytes()).hexdigest()
    d=pd.read_csv(cal);model=d[d.readout==readout].copy()
    if model['mask'].duplicated().any() or len(model)!=64 or set(model['mask'])!={cand[i][0] for i in base}:raise ValueError("Calibration must match the baseline 64 masks")
    if not np.isfinite(model[['t1_us','cal_X','Fc','Fs']]).all().all():raise ValueError("Invalid calibration")
    model=model.set_index('mask').loc[[cand[i][0] for i in base]]
    if not np.allclose(model.t1_us,t[base]) or not np.allclose(model[['Fc','Fs']],z[base]):raise ValueError("Calibration timing/filter mismatch")
    coef=np.linalg.lstsq(harmonics(t[base]),model.cal_X.to_numpy(),rcond=None)[0]
    c=np.maximum(harmonics(t)@coef,0)
    packed=_packed(z,c);u=np.full(64,mean,dtype=int)
    p2=_weights(packed,base,u,lo,hi)
    p3=_select(packed,keys,base,u)
    starts=[_joint(packed,keys,base,p2,lo,hi),_joint(packed,keys,p3,u,lo,hi)]
    p4,w4=max(starts,key=lambda p:_score(packed,*p))
    ans={}
    for mode,ids,units in [('P1',base,u),('P2',base,p2),('P3',p3,u),('P4',p4,w4)]:
        n=units*stride
        assert len(set(keys[ids]))==64 and len(ids)==64 and n.sum()==64*repetitions
        assert np.all(units>=lo) and np.all(units<=hi) and np.linalg.matrix_rank(z[ids])==2
        if mode in ("P1","P2"):assert np.array_equal(ids,base)
        if mode in ("P1","P3"):assert np.all(n==repetitions)
        ans[mode]=dict(mode=mode,mask_indices=[int(cand[i][0]) for i in ids],
          mask_centers_ns=keys[ids].tolist(),responses=z[ids].tolist(),coherence=c[ids].tolist(),
          repetitions=n.tolist(),row_pairs=[[int(cand[i][1]),int(cand[i][2])] for i in ids],
          information=_stats(z[ids],c[ids],n),overlap_with_P1=len(set(keys[ids])&set(keys[base])))
    for mode in ans:
        a=ans[mode]["information"];b=ans["P1"]["information"]
        a["weakest_gain"]=a["eigenvalues"][0]/b["eigenvalues"][0]
        a["cosine_gain"]=a["cosine_information"]/b["cosine_information"]
        a["sine_gain"]=a["sine_information"]/b["sine_information"]
    meta=dict(calibration_path=str(cal),calibration_sha256=digest,readout=readout,
        model="M3 independent RF-OFF X harmonic fit; same scalar C for X/Y; small-phase equal-noise E-optimal",
        coherence_coefficients=coef.tolist(),candidate_signed_rows=len(cand),candidate_physical_timings=len(set(keys)),
        source_plan_id=info["plan_id"],source_timing_sha256=info["timing_sha256"],mean_repetitions=repetitions,
        num_reps=num_reps,num_runs=num_runs,stride=stride,allocation_min=lo*stride,allocation_max=hi*stride)
    return bundle,timing,info,acq,meta,ans

def make_schedule(d,*,stride,masks_per_block=32,seed=1217):
    """Spread each mask's allotted chunks across rounds, then interleave blocks.
    One chunk = num_reps*num_runs phase-cycled pairs per basis and condition.
    """
    if type(masks_per_block)!=int or masks_per_block<1:raise ValueError("Invalid block size")
    n=np.asarray(d["repetitions"],int)
    if np.any(n%stride):raise ValueError("Nonintegral allocation chunk")
    units=n//stride;rounds=int(units.max());rng=np.random.default_rng(seed)
    active=[[] for _ in range(rounds)]
    for k,u in enumerate(units):
        slots=(np.arange(u)*rounds//u+int(rng.integers(rounds)))%rounds
        for r in slots:active[int(r)].append(k)
    schedule=[]
    for r,ks in enumerate(active):
        ks=rng.permutation(ks).tolist()
        for start in range(0,len(ks),masks_per_block):
            m=ks[start:start+masks_per_block]
            schedule.append(dict(round=r,mask_positions=m,rows=[row for k in m for row in d["row_pairs"][k]]))
    observed=np.bincount([k for b in schedule for k in b["mask_positions"]],minlength=len(n))*stride
    assert np.array_equal(observed,n)
    return schedule

def run(nv_list,*,mode="P2",execute=False,approve_calibration=False,
        calibration_path=DEFAULT_CALIBRATION,readout="raw",repetitions=128,
        phases_deg=(30.,),num_reps=2,num_runs=8,masks_per_block=32,run_id=None,
        slm_mask_id="",note=""):
    """Dry-run by default. Reuse run_id and unchanged calibration for resume."""
    if mode not in MODES:raise ValueError("Use P1, P2, P3 or P4")
    if execute and not approve_calibration:raise ValueError("Review final calibration and dry run; set approve_calibration=True explicitly")
    bundle,timing,info,acq,meta,all_d=design_all(calibration_path=calibration_path,readout=readout,repetitions=repetitions,num_reps=num_reps,num_runs=num_runs)
    v2._check_mw(info)
    from majorroutines.widefield import rqs_calibrations as cal
    from servers.timing.sequencelibrary.QM_opx.camera import rqs as seq
    phases=tuple(float(p)%360 for p in phases_deg)
    if not phases or not all(math.isfinite(x) for x in phases) or len(set(phases))!=len(phases):raise ValueError("Distinct finite phases required")
    if 4*min(masks_per_block,64)*num_reps>400:raise ValueError("Too many shots between drift checks")
    for phase in phases:seq.tone_settings([(v2.FREQ,v2.AMP,phase)],info["pi2_ns"],True)
    d=all_d[mode];schedule=make_schedule(d,stride=meta["stride"],masks_per_block=masks_per_block)
    for block in schedule:seq.load_rqs_rows(timing,block["rows"])
    rows=sorted({row for b in schedule for row in b["rows"]})
    row_metadata=[dict(row=j,row_id=str(acq.iloc[j].row_id),sequence_index=int(acq.iloc[j].sequence_index),
        basis=str(acq.iloc[j].basis),decoder_sign=int(acq.iloc[j].outcome_sign_DECODER_ONLY)) for j in rows]
    summary=dict(kind="coherence_"+mode,**meta,**d,bundle=str(bundle),timing=str(timing),frequency_hz=v2.FREQ,amp_v=v2.AMP,
        sensing_ns=info["sensing_ns"],pi_ns=info["pi_ns"],pi2_ns=info["pi2_ns"],phases_deg=list(phases),schedule=schedule,
        masks_per_block=masks_per_block,row_metadata=row_metadata,acquisitions=2*len(schedule)*len(phases),
        total_physical_signal_shots=8*sum(d["repetitions"])*len(phases),
        **cal._nv_metadata(nv_list,slm_mask_id,note))
    print({k:summary[k] for k in ("kind","readout","candidate_physical_timings","overlap_with_P1","information","acquisitions","total_physical_signal_shots")},flush=True)
    if not execute:return summary
    from majorroutines.widefield import rqs
    from utils import tool_belt as tb
    path,state=cal._manifest(bundle.parent/"coherence_optimized_runs",summary,run_id)
    for bi,b in enumerate(schedule):
        for pi,phase in enumerate(phases):
            key=f"{bi}:{pi}"
            if key in state["completed"]:continue
            if tb.safe_stop():raise RuntimeError("Safe stop; resume with unchanged run_id")
            attempt=dict(key=key,conditions={});state["attempts"].append(attempt);v2._atomic(path,state)
            cond=[("OFF",[]),("ON",[(v2.FREQ,v2.AMP,phase)])]
            if (bi+pi)%2:cond.reverse()
            for label,tones in cond:
                if tb.safe_stop():raise RuntimeError("Safe stop; incomplete pair will be reacquired")
                data=rqs.main(nv_list,num_reps,num_runs,str(bundle),rows=b["rows"],phase_cycled=True,tones=tones,phase_locked=True)
                attempt["conditions"][label]=dict(timestamp=data.get("timestamp"),error=data.get("acquisition_error"));v2._atomic(path,state)
                cal._validate_data(data,len(rqs.build_steps(acq,b["rows"],True)),num_runs)
            state["completed"][key]=attempt["conditions"].copy();v2._atomic(path,state)
    return state

def fit_joint(responses,coherence,repetitions,x_on_minus_off,y_on_minus_off,*,noise_x=1.,noise_y=1.,bound=3.5):
    """Weighted M3 joint XY. Inputs signed ensemble contrasts with matched OFF.
    Units: field coefficients in 100 nT. Separate weighted nuisance intercepts.
    No Harvard uniform-sampling assumption. Coherence must be on observed contrast scale.
    """
    from scipy.optimize import least_squares
    z=np.asarray(responses,float);c=np.asarray(coherence,float);n=np.asarray(repetitions,float)
    x=np.asarray(x_on_minus_off,float);y=np.asarray(y_on_minus_off,float)
    if z.shape!=(len(c),2) or any(a.shape!=c.shape for a in (n,x,y)) or not all(np.isfinite(a).all() for a in (z,c,n,x,y)) or np.any(n<=0) or np.any(c<0):raise ValueError("Invalid inputs")
    wx=n/np.broadcast_to(np.asarray(noise_x,float),c.shape)**2;wy=n/np.broadcast_to(np.asarray(noise_y,float),c.shape)**2
    if not np.isfinite(wx).all() or not np.isfinite(wy).all() or min(wx.min(),wy.min())<=0:raise ValueError("Positive finite noise required")
    def centered(v,w):return v-np.average(v,weights=w)
    def resid(b):
        p=z@b
        return np.r_[np.sqrt(wx)*centered(c*(np.cos(p)-1)-x,wx),np.sqrt(wy)*centered(c*np.sin(p)-y,wy),100*max(0,np.linalg.norm(b)-bound)]
    starts=[np.zeros(2)]+[r*np.array([np.cos(a),np.sin(a)]) for r in (1.5,3.) for a in np.arange(8)*np.pi/4]
    fits=[least_squares(resid,s,bounds=(-bound,bound),max_nfev=300) for s in starts]
    f=min(fits,key=lambda v:np.sum(v.fun**2));b=f.x
    return dict(coefficients_100nT=b.tolist(),amplitude_nT=float(100*np.linalg.norm(b)),phase_deg=float(np.degrees(np.arctan2(b[1],b[0]))),weighted_cost=float(np.sum(f.fun**2)),boundary=bool(np.linalg.norm(b)>=bound-.01))
