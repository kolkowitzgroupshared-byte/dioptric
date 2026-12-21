"""Three-way Hahn echo, CPMG and randomized DC-balanced timing pilot.
Separate fixed-duration bundles; existing rqs.main and OPX loader unchanged.
Stage 1: independent OFF calibration. Stage 2: optimize RQS and acquire paired
ON/OFF controls, same durations and repetitions for both methods.
"""
from pathlib import Path
import hashlib,json,math
import numpy as np
import pandas as pd
from majorroutines.widefield import rqs_coherence_optimized as co
from majorroutines.widefield import rqs_single_tone_v2 as v2
from majorroutines.widefield import rqs_calibrations as cal
from majorroutines.widefield.rqs_frequency_discrimination import response
FREQS=(16700.,20000.)
DURATIONS=(20000,32000,44000,56000,68000,80000,100000,120000)
SEED=1218

def root():
    b,*_=co.candidates()
    return b.parent/'hahn_cpmg_rqs_v1'

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write_same(p,data):
    p=Path(p)
    if p.exists():
        if p.read_bytes()!=data:raise RuntimeError(f'Existing immutable timing differs: {p}')
    else:p.write_bytes(data)

def prepare():
    from servers.timing.sequencelibrary.QM_opx.camera import rqs as seq
    b,t,info,acq,cand,base=co.candidates()
    v2._check_mw(info)
    out=root();out.mkdir(exist_ok=True)
    pi,pi2=info['pi_ns'],info['pi2_ns']
    assert (pi,pi2)==(76,40)
    records=[]
    rng=np.random.default_rng(SEED)
    for T in DURATIONS:
        bundle=out/f'T{T}';bundle.mkdir(exist_ok=True)
        timing=bundle.with_name(bundle.name+'_opx_timing');timing.mkdir(exist_ok=True)
        # Use physical pulse centers, aligned to the 4 ns OPX start grid.
        def snap(x):return int(round((x-2)/4))*4+2
        centers=[snap(T/4)]+[snap(T*a) for a in np.r_[rng.uniform(.025,.225,4),rng.uniform(.275,.475,4)]]
        if len(set(centers))!=9:raise ValueError('Duplicate mask timing')
        specs=[];ar=[];gr=[]
        plan=hashlib.sha256(json.dumps([T,centers,pi,pi2,SEED,'hahn_v1']).encode()).hexdigest()
        pulse_lists=[[t,t+T//2] for t in centers]+[[snap(T/2)]]
        for k,cs in enumerate(pulse_lists):
            npi=len(cs);starts=[t+pi2-pi//2 for t in cs]
            ends=[pi2]+[st+pi for st in starts]
            waits=[st-en for st,en in zip(starts+[T+pi2],ends)]
            assert sum(waits)+npi*pi==T and all(w%4==0 for w in waits)
            dc=sum((-1)**j*(v-u) for j,(u,v) in enumerate(zip([0]+cs,cs+[T])))
            assert abs(dc)<=4
            keys=';'.join(map(str,cs))
            spec=dict(mask=k,duration_ns=T,t1_ns=cs[0],t2_ns=cs[1] if npi==2 else None,
                pulse_centers_ns=cs,pulse_count=npi,kind='Hahn' if npi==1 else ('CPMG' if k==0 else 'RQS_candidate'),
                rows=[2*k,2*k+1],responses={str(int(f)):response(keys,T*1e-9,f).tolist() for f in FREQS})
            specs.append(spec)
            for basis in ('X','Y'):
                rid=f'{basis}_{k}'
                ar.append(dict(plan_id=plan,row_id=rid,sequence_index=k,basis=basis,shots=1,outcome_sign_DECODER_ONLY=1,
                    sensing_duration_ns=T,pi_duration_ns=pi,pi2_duration_ns=pi2,pulse_count=npi,
                    pi_centers_ns_from_sensing_start=keys,pi_starts_ns_from_first_pi2=';'.join(map(str,starts)),
                    waits_ns=';'.join(map(str,waits)),waits_cc=';'.join(str(w//4) for w in waits),
                    final_pi2_start_ns_from_first_pi2=T+pi2,full_mw_duration_ns=T+2*pi2))
                # Odd number of +X refocusing pulses reverses lab-frame Y.
                # Change the analysis axis to -X, so decoded Y is toggling-frame sin(Phi).
                meas='-Y' if basis=='X' else ('-X' if npi%2 else '+X')
                for j,(op,pt,ax,st,du,w) in enumerate(zip(
                    ['PREPARE_PLUS_X']+['REFOCUS']*npi+['MEASURE_'+basis],
                    ['PI_OVER_2']+['PI']*npi+['PI_OVER_2'],['+Y']+['+X']*npi+[meas],
                    [0,*starts,T+pi2],[pi2]+[pi]*npi+[pi2],[0,*waits])):
                    gr.append(dict(row_id=rid,sequence_index=k,measurement_basis=basis,shots=1,gate_index=j,
                        operation=op,pulse_type=pt,nominal_rotation_axis=ax,start_ns_from_first_pi2_start=st,
                        duration_ns=du,end_ns_from_first_pi2_start=st+du,wait_before_ns=w,wait_before_cc=w//4))
        paths=[timing/'opx_ready_acquisition.csv',timing/'opx_full_microwave_sequence.csv']
        for p,df in zip(paths,[pd.DataFrame(ar),pd.DataFrame(gr)]):write_same(p,df.to_csv(index=False,lineterminator='\n').encode())
        waits,offs,axes,prep,ref=seq.load_rqs_rows(timing,list(range(20)))
        assert min(waits)>=4 and prep==90 and ref==0 and axes==[3,0]*9+[3,2]
        assert seq.load_sensing_timing(timing)==(T,pi2)
        for f in FREQS:seq.tone_settings([(f,.06,30.)],pi2,True)
        records.append(dict(duration_ns=T,bundle=str(bundle),timing=str(timing),plan_id=plan,timing_sha256={p.name:digest(p) for p in paths},masks=specs))
    return records,info

def _check_timing(block):
    for name,h in block['timing_sha256'].items():
        if digest(Path(block['timing'])/name)!=h:raise RuntimeError('Timing files changed')

def _acquire(nv_list,design,*,execute,run_id):
    print({k:design[k] for k in ['kind','acquisitions','total_physical_signal_shots','coherent_signal_time_s']},flush=True)
    if not execute:return design
    from majorroutines.widefield import rqs
    from utils import tool_belt as tb
    path,state=cal._manifest(root()/'runs',design,run_id)
    for j,b in enumerate(design['schedule']):
        key=str(j)
        if key in state['completed']:continue
        if tb.safe_stop():raise RuntimeError('Safe stop; resume same run_id')
        _check_timing(b)
        acq=pd.read_csv(Path(b['timing'])/'opx_ready_acquisition.csv')
        attempt=dict(key=key,conditions={});state['attempts'].append(attempt);v2._atomic(path,state)
        cond=[('OFF',[])] if design['kind']=='calibration' else [('OFF',[]),('ON',b['tones'])]
        if j%2:cond.reverse()
        for label,tones in cond:
            if tb.safe_stop():raise RuntimeError('Safe stop; incomplete block reacquired')
            data=rqs.main(nv_list,design['num_reps'],design['num_runs'],b['bundle'],rows=b['rows'],phase_cycled=True,tones=tones,phase_locked=True)
            attempt['conditions'][label]=dict(timestamp=data.get('timestamp'),error=data.get('acquisition_error'));v2._atomic(path,state)
            cal._validate_data(data,len(rqs.build_steps(acq,b['rows'],True)),design['num_runs'])
        state['completed'][key]=attempt['conditions'].copy();v2._atomic(path,state)
    return state

def calibration(nv_list,*,execute=False,repetitions=64,num_reps=2,run_id='20261218_3way_cal_v1'):
    blocks,info=prepare()
    if type(repetitions)!=int or type(num_reps)!=int or num_reps<1 or repetitions<num_reps or repetitions%num_reps or 40*num_reps>400:raise ValueError('Invalid repetitions')
    schedule=[]
    for b in blocks:schedule.append(dict(b,rows=list(range(20))))
    design=dict(kind='calibration',schedule=schedule,num_reps=num_reps,num_runs=repetitions//num_reps,repetitions=repetitions,acquisitions=len(schedule),total_physical_signal_shots=4*10*len(schedule)*repetitions,coherent_signal_time_s=4*10*repetitions*sum(DURATIONS)*1e-9,**cal._nv_metadata(nv_list,'','Independent three-way RF OFF'))
    return _acquire(nv_list,design,execute=execute,run_id=run_id)

def score(z,c):
    # Coherence-weighted small-signal discrimination, projecting out common Y offset.
    w=np.asarray(z)*np.asarray(c)[:,None]
    w=w-w.mean(axis=0)
    A,B=w[:,:2],w[:,2:]
    def sep(a,b):
        v=a-b@np.linalg.pinv(b)@a
        return np.linalg.svd(v,compute_uv=False)[-1]
    return float(min(sep(A,B),sep(B,A)))

def select(blocks,df,readout='raw'):
    from scipy.linalg import svdvals
    rng=np.random.default_rng(SEED)
    df=df[df.readout==readout].set_index(['duration_ns','mask'])
    Z=np.array([[m['responses']['16700']+m['responses']['20000'] for m in b['masks']] for b in blocks])
    C=np.array([[max(0,float(df.loc[(b['duration_ns'],m['mask']),'X'])) for m in b['masks']] for b in blocks])
    if not np.isfinite(C).all():raise ValueError('Invalid independent calibration')
    ix=np.arange(len(blocks))
    def obj(k):return score(Z[ix,k],C[ix,k])
    best=None
    for _ in range(24):
        k=rng.integers(1,9,len(ix))
        for epoch in range(12):
            old=k.copy()
            for i in rng.permutation(ix):
                k[i]=max(range(1,9),key=lambda v:obj(np.where(ix==i,v,k)))
            if np.array_equal(old,k):break
        if best is None or obj(k)>obj(best):best=k.copy()
    return dict(Hahn=[9]*len(ix),CPMG=[0]*len(ix),RQS=best.tolist(),Hahn_score=obj(np.full(len(ix),9,int)),CPMG_score=obj(np.zeros(len(ix),int)),RQS_score=obj(best))

def benchmark(nv_list,*,calibration_csv=None,execute=False,approve_calibration=False,repetitions=128,num_reps=8,frequency_hz=16700.,phase_deg=30.,amp_v=.06,run_id='20261218_3way_16k7_v1'):
    if execute and not approve_calibration:raise ValueError('Approve independent calibration before acquisition')
    if frequency_hz not in FREQS or not math.isfinite(phase_deg) or not 0<amp_v<=.06:raise ValueError('Invalid tone')
    if type(repetitions)!=int or type(num_reps)!=int or num_reps<1 or repetitions<num_reps or repetitions%num_reps or 12*num_reps>400:raise ValueError('Invalid repetitions')
    blocks,info=prepare()
    if calibration_csv is None:calibration_csv=root()/'runs'/'calibration'/'20261218_3way_cal_v1'/'analysis'/'coherence.csv'
    calibration_csv=Path(calibration_csv)
    if not calibration_csv.exists():raise FileNotFoundError('Run and reduce independent calibration first: '+str(calibration_csv))
    manifest=calibration_csv.parent.parent/'manifest.json';cm=json.loads(manifest.read_text())
    if cm['design']['kind']!='calibration' or len(cm['completed'])!=len(blocks) or cm['design']['nv_names']!=[nv.name for nv in nv_list]:raise ValueError('Calibration manifest incomplete or NV order mismatch')
    for a,b in zip(blocks,cm['design']['schedule']):
        if a['timing_sha256']!=b['timing_sha256']:raise ValueError('Calibration timing mismatch')
    cohort_sha256={tag:digest(calibration_csv.parent/(tag+'_fixed_cohort.npz')) for tag in ('raw','thresholded')}
    df=pd.read_csv(calibration_csv);sel=select(blocks,df)
    schedule=[]
    rng=np.random.default_rng(SEED)
    for i in rng.permutation(len(blocks)):
        b=blocks[i]
        # All methods in the same acquisition block. The existing base routine
        # randomizes steps within each run; OFF/ON order alternates by duration.
        mapping={method:sel[method][i] for method in ('Hahn','CPMG','RQS')}
        rows=[row for k in mapping.values() for row in b['masks'][k]['rows']]
        schedule.append(dict(b,method_masks=mapping,rows=rows,tones=[[float(frequency_hz),float(amp_v),float(phase_deg)%360]]))
    design=dict(kind='benchmark',calibration_csv=str(calibration_csv),calibration_sha256=digest(calibration_csv),cohort_sha256=cohort_sha256,
        selection=sel,schedule=schedule,num_reps=num_reps,num_runs=repetitions//num_reps,repetitions=repetitions,
        acquisitions=2*len(schedule),total_physical_signal_shots=24*len(schedule)*repetitions,
        coherent_signal_time_s=24*repetitions*sum(DURATIONS)*1e-9,candidate_frequencies_hz=list(FREQS),
        **cal._nv_metadata(nv_list,'','Three methods in shared duration blocks; matched shot and coherent time budgets'))
    print('Selection:',sel,flush=True)
    return _acquire(nv_list,design,execute=execute,run_id=run_id)
