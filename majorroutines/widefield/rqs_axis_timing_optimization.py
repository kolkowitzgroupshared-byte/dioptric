"""E4 control-axis calibration. RF OFF only. No hardware calls on import.
E4a: existing two-pulse bank, axis sign crossover.
E4b: matched randomized timings and periodic controls.
E4c: nominal IQ-amplitude error sweep, fixed pulse width.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from majorroutines.widefield import rqs_pulse_budget as pb
from majorroutines.widefield import rqs_pulse_error_mitigation as e3
from majorroutines.widefield import rqs_three_way_benchmark as base
from majorroutines.widefield import rqs_coherence_optimized as co
from majorroutines.widefield import rqs_single_tone_v2 as v2
from majorroutines.widefield import rqs_calibrations as cal

PI,PI2=76,40
SEED=20261220
DEFAULT_REPS={'E4a':128,'E4b':64,'E4c':64}
PREPS=('parallel','perpendicular')
FREQS=(16700.,20000.,33400.,100000.)
def root():return pb.root().parent/'axis_timing_optimization_v1'
def sequence_name(stage):return 'rqs_phase_axes_scaled.py' if stage=='E4c' else e3.SEQUENCE
def sequence_module(stage):
    from servers.timing.sequencelibrary.QM_opx.camera import rqs_phase_axes,rqs_phase_axes_scaled
    return rqs_phase_axes_scaled if stage=='E4c' else rqs_phase_axes
def sequence_digest(stage):return base.digest(sequence_module(stage).__file__)
def balanced_axes(T,P,k):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,T,P,k,99]))
    a=np.array(['+X']*(P//2)+['-X']*(P//2));rng.shuffle(a)
    return a.tolist()

def random_centers(T,P,rng):
    # Lower-bounded Dirichlet partitions; unconstrained partitions become
    # vanishingly unlikely to pass the 400 ns minimum at large P.
    for _ in range(500):
        interval=np.empty(P+1)
        for parity in (0,1):
            k=len(interval[parity::2])
            budget=T/2-460*k
            if budget<=0:raise ValueError("Pulse count exceeds dwell budget")
            interval[parity::2]=460+budget*rng.dirichlet(np.ones(k))
        cs=[pb.snap(t) for t in np.cumsum(interval)[:-1]]
        residual=pb.dc(cs,T)
        if residual%8:continue
        # Try every possible correction location; preserve center grid.
        for j in rng.permutation(P):
            corrected=cs.copy();corrected[j]-=int(residual//(2*(-1)**int(j)))
            if pb.dc(corrected,T)==0 and min(np.diff([0,*corrected,T]))>=400:return corrected
    raise RuntimeError("Could not create balanced randomized timing")

def spec(T,cs,method,axes,pattern=0,timing_kind='randomized',scale=1.):
    P=len(cs)
    assert len(axes)==P and (not P or pb.dc(cs,T)==0)
    if P:assert min(np.diff([0,*cs,T]))>=400
    e3.check_identity(axes)
    if method in ('balanced_pmX','X_minusX','minusX_X'):
        assert axes.count('+X')==axes.count('-X')
    # Ideal instantaneous-pulse response. Axis errors and finite-width corrections
    # are NOT included. Physical +1 toggling convention; no virtual sign.
    resp={str(int(f)):base.response(';'.join(map(str,cs)),T*1e-9,f).tolist() for f in FREQS} if P else {}
    return dict(pulse_count=P,pulse_centers_ns=list(cs),pulse_axes=list(axes),method=method,pattern=int(pattern),
                timing_kind=timing_kind,amplitude_scale=float(scale),responses=resp)

def make_block(stage,profile,T,prep,label,specs):
    seq=sequence_module(stage)
    folder=root()/stage/profile/f'{prep}_T{T}_{label}';folder.mkdir(parents=True,exist_ok=True)
    timing=folder.with_name(folder.name+'_opx_timing');timing.mkdir(exist_ok=True)
    plan=hashlib.sha256(json.dumps([stage,profile,T,prep,PI,PI2,specs,SEED],sort_keys=True).encode()).hexdigest()
    ar=[];gr=[]
    for k,m in enumerate(specs):
        P=m['pulse_count'];cs=m['pulse_centers_ns'];ax=m['pulse_axes']
        starts=[t+PI2-PI//2 for t in cs];waits=[a-b for a,b in zip(starts+[T+PI2],[PI2]+[t+PI for t in starts])]
        assert sum(waits)+P*PI==T and all(w%4==0 for w in waits)
        m.update(mask=k,duration_ns=T,rows=[2*k,2*k+1],t1_ns=cs[0] if P else None,t2_ns=cs[1] if P else None,dc_ns=pb.dc(cs,T))
        for basis in ('X','Y'):
            pre='+Y' if prep=='parallel' else '+X'
            meas=('-Y' if basis=='X' else '+X') if prep=='parallel' else ('-X' if basis=='X' else '-Y')
            rid=f'{basis}_{k}'
            ar.append(dict(plan_id=plan,row_id=rid,sequence_index=k,basis=basis,shots=1,outcome_sign_DECODER_ONLY=1,
                sensing_duration_ns=T,pi_duration_ns=PI,pi2_duration_ns=PI2,pulse_count=P,refocus_amplitude_scale=m['amplitude_scale'],
                pi_centers_ns_from_sensing_start=';'.join(map(str,cs)),pi_starts_ns_from_first_pi2=';'.join(map(str,starts)),
                waits_ns=';'.join(map(str,waits)),waits_cc=';'.join(str(w//4) for w in waits),
                final_pi2_start_ns_from_first_pi2=T+PI2,full_mw_duration_ns=T+2*PI2))
            for j,(op,pt,axis,st,du,w) in enumerate(zip(['PREPARE_PLUS_X']+['REFOCUS']*P+['MEASURE_'+basis],
                  ['PI_OVER_2']+['PI']*P+['PI_OVER_2'],[pre]+ax+[meas],[0,*starts,T+PI2],[PI2]+[PI]*P+[PI2],[0,*waits])):
                gr.append(dict(row_id=rid,sequence_index=k,measurement_basis=basis,shots=1,gate_index=j,
                    operation=op,pulse_type=pt,nominal_rotation_axis=axis,start_ns_from_first_pi2_start=st,duration_ns=du,
                    end_ns_from_first_pi2_start=st+du,wait_before_ns=w,wait_before_cc=w//4))
    paths=[timing/'opx_ready_acquisition.csv',timing/'opx_full_microwave_sequence.csv']
    for p,df in zip(paths,[pd.DataFrame(ar),pd.DataFrame(gr)]):base.write_same(p,df.to_csv(index=False,lineterminator='\n').encode())
    rows=list(range(len(ar)));w,o,a,pre,ref=seq.load_rqs_rows(timing,rows)
    assert min(w)>=4 and pre==(90 if prep=='parallel' else 0) and seq.load_sensing_timing(timing)==(T,PI2)
    for m in specs:
        for r in m['rows']:
            assert ref[o[r]:o[r+1]-1]==[seq.AXIS_DEG[v]//90 for v in m['pulse_axes']]
            assert a[r]==([3,0] if prep=='parallel' else [2,3])[r%2]
    return dict(duration_ns=T,preparation=prep,bundle=str(folder),timing=str(timing),plan_id=plan,
                timing_sha256={p.name:base.digest(p) for p in paths},masks=specs,rows=rows)

def prepare(stage,profile='pilot'):
    if stage not in DEFAULT_REPS or profile not in ('pilot','full'):raise ValueError('E4a/E4b/E4c; pilot/full')
    _,_,info,_,cand,_=co.candidates();v2._check_mw(info);assert (info['pi_ns'],info['pi2_ns'])==(PI,PI2)
    blocks=[]
    if stage=='E4a':
        T=59880
        # 16 stratified positions across the actual two-pulse bank, no post-selection
        # based on the new data. Covers both previously high and low coherence.
        cs=sorted(set(tuple(map(int,c[3].split(';'))) for c in cand))
        cs=[v for v in cs if pb.dc(list(v),T)==0 and min(np.diff([0,*v,T]))>=400]
        count=16 if profile=='full' else 8
        chosen=[cs[i] for i in np.round(np.linspace(0,len(cs)-1,count)).astype(int)]
        for prep in PREPS:
            specs=[]
            for j,centers in enumerate(chosen):
                for method,ax in [('all_X',['+X','+X']),('X_minusX',['+X','-X']),('minusX_X',['-X','+X'])]:
                    specs.append(spec(T,list(centers),method,ax,j))
            blocks.append(make_block(stage,profile,T,prep,'sign_crossover',specs))
    elif stage=='E4b':
        counts=(8,16,32,64) if profile=='full' else (8,64)
        n=8 if profile=='full' else 4
        for T in (59880,119760):
            for P in counts:
                rng=np.random.default_rng(np.random.SeedSequence([SEED,T,P]))
                bank=[]
                while len(bank)<n:
                    cs=random_centers(T,P,rng)
                    if cs not in bank and cs!=pb.cpmg(T,P):bank.append(cs)
                for prep in PREPS:
                    specs=[]
                    cs=pb.cpmg(T,P)
                    for method in ('all_X','XY8','balanced_pmX'):
                        ax=balanced_axes(T,P,0) if method=='balanced_pmX' else e3.axes(method,P,0,T)
                        specs.append(spec(T,cs,method,ax,0,'periodic'))
                    for j,cs in enumerate(bank):
                        for method in ('all_X','XY8','balanced_pmX'):
                            ax=balanced_axes(T,P,j) if method=='balanced_pmX' else e3.axes(method,P,j,T)
                            specs.append(spec(T,cs,method,ax,j))
                    blocks.append(make_block(stage,profile,T,prep,f'P{P}',specs))
    else:
        T=119760
        counts=(8,16,32,64,128) if profile=='full' else (8,32,128)
        # IQ pulses already use 0.5 V; positive scale would clip.
        scales=(.90,.95,.98,1.) if profile=='full' else (.90,.95,1.)
        n=4 if profile=='full' else 2
        # Separate static IQ scale per acquisition; both pi/2 pulses unchanged.
        for P in counts:
            cs=pb.cpmg(T,P)
            for prep in PREPS:
                # Randomized scale order, identical sign-pattern bank for every scale.
                for scale in np.random.default_rng(np.random.SeedSequence([SEED,P])).permutation(scales):
                    specs=[]
                    for method in ('all_X','random_pmX','balanced_pmX','XY4','XY8'):
                        for j in range(n):
                            ax=balanced_axes(T,P,j) if method=='balanced_pmX' else e3.axes(method,P,j,T)
                            specs.append(spec(T,cs,method,ax,j,'periodic',scale))
                    blocks.append(make_block(stage,profile,T,prep,f'P{P}_scale{int(round(scale*100))}',specs))
    return blocks

def proof_path(stage,profile):return root()/stage/profile/'waveform_verification.json'
def fingerprint(blocks):return hashlib.sha256(json.dumps([b['timing_sha256'] for b in blocks],sort_keys=True).encode()).hexdigest()

def run(nv_list,stage,*,profile='pilot',execute=False,repetitions=None,num_reps=2,timing_verified=False,run_id=None):
    if repetitions is None:repetitions=DEFAULT_REPS[stage]
    if type(repetitions)!=int or type(num_reps)!=int or num_reps<1 or repetitions<4 or repetitions%num_reps:raise ValueError('Invalid repetitions')
    # E4c reps per method across its sign patterns/control replicates.
    n=(4 if profile=='full' else 2) if stage=='E4c' else 1
    if repetitions%(n*num_reps) or repetitions//(n*num_reps)<2:raise ValueError('Need >=2 runs per pattern')
    reps=repetitions//n;blocks=prepare(stage,profile)
    if max(len(b['rows'])*2*num_reps for b in blocks)>400:raise ValueError('Too many signal shots between drift checks')
    sha=sequence_digest(stage);fp=fingerprint(blocks)
    design=dict(kind='calibration',stage=stage,profile=profile,schedule=blocks,num_reps=num_reps,num_runs=reps//num_reps,repetitions=reps,
                requested_repetitions=repetitions,acquisitions=len(blocks),total_physical_signal_shots=4*reps*sum(len(b['masks']) for b in blocks),
                coherent_signal_time_s=4*reps*sum(len(b['masks'])*b['duration_ns'] for b in blocks)*1e-9,
                total_refocusing_pulses=4*reps*sum(m['pulse_count'] for b in blocks for m in b['masks']),
                sequence_file=sequence_name(stage),sequence_sha256=sha,timing_fingerprint=fp,
                **cal._nv_metadata(nv_list,'','E4 matched DC-balanced controls; RF OFF'))
    print({k:design[k] for k in ('stage','profile','acquisitions','total_physical_signal_shots','total_refocusing_pulses','coherent_signal_time_s','repetitions')},flush=True)
    if not execute:return design
    report=proof_path(stage,profile)
    proof=json.loads(report.read_text()) if report.exists() else {}
    if not timing_verified or not proof.get('passed') or proof.get('sequence_sha256')!=sha or proof.get('timing_fingerprint')!=fp:
        raise RuntimeError(f'Run waveform audit first: python -m analysis.sc_rqs_work.verify_rqs_E4 {stage} {profile}')
    from majorroutines.widefield import rqs
    from utils import tool_belt as tb
    path,state=cal._manifest(root()/stage/profile/'runs',design,run_id or '20261220_'+stage+'_'+profile+'_v1')
    for j,b in enumerate(blocks):
        key=str(j)
        if key in state['completed']:continue
        if tb.safe_stop():raise RuntimeError('Safe stop; resume same run_id')
        base._check_timing(b)
        if sequence_digest(stage)!=sha:raise RuntimeError('Sequence source changed')
        attempt=dict(key=key,conditions={});state['attempts'].append(attempt);v2._atomic(path,state)
        a=pd.read_csv(Path(b['timing'])/'opx_ready_acquisition.csv')
        data=rqs.main(nv_list,num_reps,design['num_runs'],b['bundle'],rows=b['rows'],phase_cycled=True,tones=[],phase_locked=True,sequence_file=sequence_name(stage))
        attempt['conditions']['OFF']=dict(timestamp=data.get('timestamp'),error=data.get('acquisition_error'));v2._atomic(path,state)
        cal._validate_data(data,len(rqs.build_steps(a,b['rows'],True)),design['num_runs'])
        state['completed'][key]=attempt['conditions'].copy();v2._atomic(path,state)
    return state
