"""Pulse-budget study for RQS: offline filter bounds and RF-OFF pulse-train QC.
Uses unchanged rqs.py loader; no hardware unless execute=True.
Same-axis +X trains only, parallel and perpendicular initial Bloch states.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from majorroutines.widefield import rqs_three_way_benchmark as base
from majorroutines.widefield import rqs_coherence_optimized as co
from majorroutines.widefield import rqs_single_tone_v2 as v2
from majorroutines.widefield import rqs_calibrations as cal

PI,PI2=76,40
DURATIONS={16000:(0,2,4,8,16),119760:(0,2,4,8,16,32,64,128)}
SEED=1219

def root():return base.root().parent/'pulse_budget_v1'

def snap(x):return int(round((x-2)/4))*4+2

def dc(cs,T):
    return int(np.dot((-1)**np.arange(len(cs)+1),np.diff([0,*cs,T])))

def cpmg(T,P):
    if P==0:return []
    cs=[snap((i+.5)*T/P) for i in range(P//2)]
    cs=cs+[T-t for t in cs[::-1]]
    # Physical pulse centers are on 4n+2 ns; exact symmetric and exact
    # DC-balanced timing can be incompatible. Shift a center by a few ns.
    j=P//2-1
    residual=dc(cs,T)
    assert residual%8==0
    cs[j]-=residual//(2*(-1)**j)
    assert dc(cs,T)==0 and np.min(np.diff([0,*cs,T]))>=400
    return cs

def prepare():
    from servers.timing.sequencelibrary.QM_opx.camera import rqs as seq
    _,_,info,*_=co.candidates();v2._check_mw(info)
    assert (info['pi_ns'],info['pi2_ns'])==(PI,PI2)
    out=root();out.mkdir(exist_ok=True)
    blocks=[]
    for T,counts in DURATIONS.items():
        for prep in ('parallel','perpendicular'):
            folder=out/f'{prep}_T{T}';folder.mkdir(exist_ok=True)
            timing=folder.with_name(folder.name+'_opx_timing');timing.mkdir(exist_ok=True)
            plan=hashlib.sha256(json.dumps([T,counts,prep,PI,PI2]).encode()).hexdigest()
            ar=[];gr=[];masks=[]
            for k,P in enumerate(counts):
                cs=cpmg(T,P);starts=[t+PI2-PI//2 for t in cs]
                waits=[a-b for a,b in zip(starts+[T+PI2],[PI2]+[t+PI for t in starts])]
                assert sum(waits)+P*PI==T and all(w%4==0 for w in waits)
                masks.append(dict(mask=k,pulse_count=P,pulse_centers_ns=cs,t1_ns=cs[0] if P else None,t2_ns=cs[1] if P else None,
                                  duration_ns=T,rows=[2*k,2*k+1],dc_ns=dc(cs,T)))
                for basis in ('X','Y'):
                    # X label denotes return along prepared axis, Y orthogonal.
                    pre='+Y' if prep=='parallel' else '+X'
                    meas=('-Y' if basis=='X' else '+X') if prep=='parallel' else ('-X' if basis=='X' else '-Y')
                    rid=f'{basis}_{k}'
                    ar.append(dict(plan_id=plan,row_id=rid,sequence_index=k,basis=basis,shots=1,outcome_sign_DECODER_ONLY=1,
                        sensing_duration_ns=T,pi_duration_ns=PI,pi2_duration_ns=PI2,pulse_count=P,
                        pi_centers_ns_from_sensing_start=';'.join(map(str,cs)),pi_starts_ns_from_first_pi2=';'.join(map(str,starts)),
                        waits_ns=';'.join(map(str,waits)),waits_cc=';'.join(str(w//4) for w in waits),
                        final_pi2_start_ns_from_first_pi2=T+PI2,full_mw_duration_ns=T+2*PI2))
                    for j,(op,pt,ax,st,du,w) in enumerate(zip(['PREPARE_PLUS_X']+['REFOCUS']*P+['MEASURE_'+basis],
                          ['PI_OVER_2']+['PI']*P+['PI_OVER_2'],[pre]+['+X']*P+[meas],[0,*starts,T+PI2],
                          [PI2]+[PI]*P+[PI2],[0,*waits])):
                        gr.append(dict(row_id=rid,sequence_index=k,measurement_basis=basis,shots=1,gate_index=j,
                            operation=op,pulse_type=pt,nominal_rotation_axis=ax,start_ns_from_first_pi2_start=st,duration_ns=du,
                            end_ns_from_first_pi2_start=st+du,wait_before_ns=w,wait_before_cc=w//4))
            paths=[timing/'opx_ready_acquisition.csv',timing/'opx_full_microwave_sequence.csv']
            for p,df in zip(paths,[pd.DataFrame(ar),pd.DataFrame(gr)]):base.write_same(p,df.to_csv(index=False,lineterminator='\n').encode())
            rows=list(range(len(ar)))
            waits,offs,axes,pre,ref=seq.load_rqs_rows(timing,rows)
            assert min(waits)>=4 and pre==(90 if prep=='parallel' else 0) and ref==0
            assert axes==([3,0] if prep=='parallel' else [2,3])*len(counts)
            assert seq.load_sensing_timing(timing)==(T,PI2)
            blocks.append(dict(duration_ns=T,preparation=prep,bundle=str(folder),timing=str(timing),plan_id=plan,
                               timing_sha256={p.name:base.digest(p) for p in paths},masks=masks,rows=rows))
    return blocks

def calibration(nv_list,*,execute=False,repetitions=64,num_reps=2,run_id='20261219_pulse_budget_cal_v1'):
    blocks=prepare()
    if type(repetitions)!=int or type(num_reps)!=int or num_reps<1 or repetitions<num_reps or repetitions%num_reps or max(len(b['rows'])*2*num_reps for b in blocks)>400:raise ValueError('Invalid repetitions')
    design=dict(kind='calibration',schedule=blocks,num_reps=num_reps,num_runs=repetitions//num_reps,repetitions=repetitions,
                acquisitions=len(blocks),total_physical_signal_shots=4*repetitions*sum(len(b['masks']) for b in blocks),
                coherent_signal_time_s=4*repetitions*sum(len(b['masks'])*b['duration_ns'] for b in blocks)*1e-9,
                **cal._nv_metadata(nv_list,'','Same-axis pulse-train calibration, parallel/perpendicular preparations; Ramsey P=0 control'))
    return base._acquire(nv_list,design,execute=execute,run_id=run_id)

def analyze(run_id='20261219_pulse_budget_cal_v1'):
    from analysis.sc_rqs_work.sc_rqs_three_way_benchmark_analysis import reduce
    m=base.root()/'runs/calibration'/run_id/'manifest.json'
    state=json.loads(m.read_text());g=state['design']
    if any('preparation' not in b for b in g['schedule']):raise ValueError('Not pulse budget calibration')
    d=reduce(m)
    expected=[(b['preparation'],b['duration_ns'],a['pulse_count']) for b in g['schedule'] for a in b['masks']]
    pieces=[]
    for tag in ('raw','thresholded'):
        a=d[d.readout==tag].copy()
        assert list(zip(a.duration_ns,a.pulse_count))==[(t,p) for _,t,p in expected]
        a['preparation']=[v[0] for v in expected]
        a['coherence_magnitude']=np.hypot(a.X,a.Y)
        pieces.append(a)
    d=pd.concat(pieces,ignore_index=True)
    d.to_csv(m.parent/'analysis'/'pulse_train_coherence.csv',index=False)
    print(d[['readout','duration_ns','preparation','pulse_count','X','Y','coherence_magnitude']].to_string(index=False))
    return d

def zfilter(cs,T,f):
    f=np.asarray(f,float)
    e=np.array([0,*cs,T])*1e-9
    l,r=e[:-1,None],e[1:,None]
    v=(r-l)*np.sinc((r-l)*f);ph=np.pi*f*(r+l)
    return 2*np.pi*2802.5*((-1)**np.arange(len(e)-1))@(v*np.exp(1j*ph))

def random_balanced(T,P,rng):
    # Two independent partitions of T/2 for the positive and negative dwell
    # intervals, then snap to the physical center grid. Balance repaired exactly.
    for _ in range(1000):
        pos=rng.dirichlet(np.ones(P//2+1))*T/2
        neg=rng.dirichlet(np.ones(P//2))*T/2
        intervals=np.empty(P+1);intervals[::2]=pos;intervals[1::2]=neg
        cs=[snap(v) for v in np.cumsum(intervals)[:-1]]
        residual=dc(cs,T)
        if residual%8:continue
        # Alter one pulse center by a grid-compatible correction.
        cs[0]-=residual//2
        if dc(cs,T)==0 and min(np.diff([0,*cs,T]))>=400:return cs
    raise RuntimeError('Could not construct balanced mask')

def offline():
    """Compare ideal response coverage under an explicit pulse-count budget.
    This is an exploratory finite-pulse bank, not Harvard Gaussian RQS.
    No RF transfer or coherence assumed; not an acquisition or sensitivity claim.
    """
    out=root();out.mkdir(exist_ok=True)
    rng=np.random.default_rng(SEED);rows=[]
    T=59880
    for P in (2,4,8,16):
        bank=[random_balanced(T,P,rng) for _ in range(256)]
        for N in (2,4,8,16):
            f=np.arange(1,N+1)*16700.
            z=np.array([zfilter(cs,T,f) for cs in bank])
            # Weakest quadrature RMS per tone; phase agnostic.
            rms=[]
            for j in range(N):
                q=np.column_stack([z[:,j].real,z[:,j].imag])
                rms.append(float(np.linalg.svd(q,compute_uv=False)[-1]/np.sqrt(len(q))))
            # Even P, arbitrary switching; triangle-inequality ceiling
            # including the finite-window endpoint term.
            bound=2*np.pi*2802.5*(2*P+np.abs(np.exp(2j*np.pi*f*T*1e-9)-1))/(2*np.pi*f)
            assert np.all(np.abs(z)<=bound[None,:]+1e-10)
            rows.append(dict(N=N,pulse_count=P,duration_us=T/1000,masks=len(bank),
                worst_tone_quadrature_rms=min(rms),highest_tone_quadrature_rms=rms[-1],
                highest_tone_max_response=float(np.max(np.abs(z[:,-1]))),
                highest_tone_bound=float(bound[-1]),
                highest_tone_khz=f[-1]/1000))
    d=pd.DataFrame(rows);d.to_csv(out/'pulse_count_filter_limits.csv',index=False)
    print(d.to_string(index=False));return d

if __name__=='__main__':offline()
