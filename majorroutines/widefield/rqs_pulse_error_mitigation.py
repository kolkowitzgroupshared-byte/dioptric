"""E3: RF-OFF pulse-axis mitigation calibration, matched pulse trains.
All-X, independent random +/-X, XY4 and XY8. No acquisition at import.
Repetitions are TOTAL per method, per pulse count and preparation.
Four independent sign patterns; deterministic controls get four identical
replicates interleaved with the randomized patterns, for equal shot budgets.
"""
from pathlib import Path
import hashlib,json,math
import numpy as np
import pandas as pd
from majorroutines.widefield import rqs_pulse_budget as pb
from majorroutines.widefield import rqs_three_way_benchmark as base
from majorroutines.widefield import rqs_coherence_optimized as co
from majorroutines.widefield import rqs_single_tone_v2 as v2
from majorroutines.widefield import rqs_calibrations as cal

PI,PI2=76,40
SEED=20261219
PATTERNS=4
METHODS=('all_X','random_pmX','XY4','XY8')
GROUPS=((16000,(8,16)),(119760,(8,16,32)),(119760,(64,128)))
# Every P divisible by 8, so all protocols execute complete XY8 cycles.
# P=4 belongs to E2 and can be added as a separate XY4-only comparison.
SEQUENCE='rqs_phase_axes.py'
DEFAULT_RUN='20261219_E3_phase_axes_v1'

def root():return pb.root().parent/'pulse_error_mitigation_v1'

def axes(method,P,pattern,T):
    if method=='all_X':return ['+X']*P
    if method=='XY4':return ['+X','+Y','+X','+Y']*(P//4)
    if method=='XY8':return ['+X','+Y','+X','+Y','+Y','+X','+Y','+X']*(P//8)
    if method=='random_pmX':
        # Seed independent of preparation, so same patterns for both states.
        rng=np.random.default_rng(np.random.SeedSequence([SEED,T,P,pattern]))
        return ['+X' if x else '-X' for x in rng.integers(0,2,P)]
    raise ValueError(method)

def check_identity(ax):
    # Classical Bloch rotation product for ideal pi pulses.
    R=np.eye(3)
    for a in ax:
        v=np.array([1,0,0]) if a.endswith('X') else np.array([0,1,0])
        R=(2*np.outer(v,v)-np.eye(3))@R
    assert np.array_equal(R,np.eye(3))

def prepare():
    from servers.timing.sequencelibrary.QM_opx.camera import rqs_phase_axes as seq
    _,_,info,*_=co.candidates();v2._check_mw(info)
    assert (info['pi_ns'],info['pi2_ns'])==(PI,PI2)
    out=root();out.mkdir(exist_ok=True);blocks=[]
    for T,counts in GROUPS:
        for prep in ('parallel','perpendicular'):
            folder=out/f'{prep}_T{T}_P{counts[0]}_{counts[-1]}'
            folder.mkdir(exist_ok=True)
            timing=folder.with_name(folder.name+'_opx_timing');timing.mkdir(exist_ok=True)
            specs=[]
            for P in counts:
                cs=pb.cpmg(T,P)
                for method in METHODS:
                    for pattern in range(PATTERNS):
                        ax=axes(method,P,pattern,T);check_identity(ax)
                        specs.append(dict(pulse_count=P,pulse_centers_ns=cs,pulse_axes=ax,method=method,pattern=pattern))
            # Include one independent zero-pulse reference per acquisition;
            # its shot count is one quarter of the four-pattern method total.
            specs.append(dict(pulse_count=0,pulse_centers_ns=[],pulse_axes=[],method='Ramsey',pattern=0))
            plan=hashlib.sha256(json.dumps([T,prep,PI,PI2,specs,SEED],sort_keys=True).encode()).hexdigest()
            ar=[];gr=[]
            for k,m in enumerate(specs):
                cs=m['pulse_centers_ns'];P=m['pulse_count'];ax=m['pulse_axes']
                starts=[t+PI2-PI//2 for t in cs]
                waits=[a-b for a,b in zip(starts+[T+PI2],[PI2]+[t+PI for t in starts])]
                assert len(ax)==P and sum(waits)+P*PI==T and all(w%4==0 for w in waits)
                assert not P or pb.dc(cs,T)==0
                m.update(mask=k,duration_ns=T,rows=[2*k,2*k+1],t1_ns=cs[0] if P else None,t2_ns=cs[1] if P else None,dc_ns=pb.dc(cs,T))
                for basis in ('X','Y'):
                    pre='+Y' if prep=='parallel' else '+X'
                    meas=('-Y' if basis=='X' else '+X') if prep=='parallel' else ('-X' if basis=='X' else '-Y')
                    rid=f'{basis}_{k}'
                    ar.append(dict(plan_id=plan,row_id=rid,sequence_index=k,basis=basis,shots=1,outcome_sign_DECODER_ONLY=1,
                        sensing_duration_ns=T,pi_duration_ns=PI,pi2_duration_ns=PI2,pulse_count=P,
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
            rows=list(range(len(ar)))
            waits,offs,analysis,pre,ref=seq.load_rqs_rows(timing,rows)
            assert min(waits)>=4 and pre==(90 if prep=='parallel' else 0)
            for j,m in enumerate(specs):
                for r in m['rows']:
                    assert ref[offs[r]:offs[r+1]-1]==[seq.AXIS_DEG[a]//90 for a in m['pulse_axes']]
                    assert analysis[r]==([3,0] if prep=='parallel' else [2,3])[r%2]
            assert seq.load_sensing_timing(timing)==(T,PI2)
            blocks.append(dict(duration_ns=T,preparation=prep,bundle=str(folder),timing=str(timing),plan_id=plan,
                               timing_sha256={p.name:base.digest(p) for p in paths},masks=specs,rows=rows))
    return blocks

def sequence_digest():
    from servers.timing.sequencelibrary.QM_opx.camera import rqs_phase_axes as seq
    return base.digest(seq.__file__)

def calibration(nv_list,*,execute=False,repetitions=128,num_reps=2,run_id=DEFAULT_RUN,timing_verified=False):
    # No real acquisition until the NEW phase-switch timing has been checked
    # on the simulator/diagnostic, not merely its CSVs.
    if execute:
        proof=root()/'waveform_verification.json'
        report=json.loads(proof.read_text()) if proof.exists() else {}
        if not timing_verified or not report.get('passed') or report.get('sequence_sha256')!=sequence_digest():
            raise RuntimeError('E3 requires a passing waveform audit for the current sequence. Run python -m analysis.sc_rqs_work.verify_rqs_phase_axes first.')

    if type(repetitions)!=int or repetitions<16 or repetitions%PATTERNS or type(num_reps)!=int or num_reps<1 or repetitions//PATTERNS%num_reps:
        raise ValueError('Repetitions are per method; must be divisible by four patterns and num_reps.')
    per_pattern=repetitions//PATTERNS
    blocks=prepare()
    if max(len(b['rows'])*2*num_reps for b in blocks)>400:raise ValueError('Too many steps per run')
    design=dict(kind='calibration',schedule=blocks,num_reps=num_reps,num_runs=per_pattern//num_reps,
                repetitions=per_pattern,repetitions_per_method=repetitions,patterns_per_method=PATTERNS,
                acquisitions=len(blocks),total_physical_signal_shots=4*per_pattern*sum(len(b['masks']) for b in blocks),
                coherent_signal_time_s=4*per_pattern*sum(len(b['masks'])*b['duration_ns'] for b in blocks)*1e-9,
                sequence_file=SEQUENCE,sequence_sha256=sequence_digest(),
                **cal._nv_metadata(nv_list,'','E3 matched pulse-axis mitigation; RF OFF; four independent sign patterns, four control replicates'))
    print({k:design[k] for k in ('acquisitions','total_physical_signal_shots','coherent_signal_time_s','repetitions_per_method','repetitions')},flush=True)
    if not execute:return design
    from majorroutines.widefield import rqs
    from utils import tool_belt as tb
    path,state=cal._manifest(root()/'runs',design,run_id)
    for j,b in enumerate(blocks):
        key=str(j)
        if key in state['completed']:continue
        if tb.safe_stop():raise RuntimeError('Safe stop; resume same run_id')
        base._check_timing(b)
        if sequence_digest()!=design['sequence_sha256']:raise RuntimeError('Sequence source changed')
        attempt=dict(key=key,conditions={});state['attempts'].append(attempt);v2._atomic(path,state)
        a=pd.read_csv(Path(b['timing'])/'opx_ready_acquisition.csv')
        data=rqs.main(nv_list,num_reps,design['num_runs'],b['bundle'],rows=b['rows'],phase_cycled=True,
                      tones=[],phase_locked=True,sequence_file=SEQUENCE)
        attempt['conditions']['OFF']=dict(timestamp=data.get('timestamp'),error=data.get('acquisition_error'))
        v2._atomic(path,state)
        cal._validate_data(data,len(rqs.build_steps(a,b['rows'],True)),design['num_runs'])
        state['completed'][key]=attempt['conditions'].copy();v2._atomic(path,state)
    return state
