"""Simulation-only E4 audit. Does not open, execute or close a physical QM."""
import argparse,json
import numpy as np
import pandas as pd
from qm import QuantumMachinesManager
from qm.simulate import SimulationConfig
from utils import common
from servers.timing.sequencelibrary.QM_opx import seq_utils as su
from servers.timing.sequencelibrary.QM_opx.camera.rqs_sequence_check import BASE_SCC_SEQ_ARGS,find_pulses,port_outputs,group_shots
from majorroutines.widefield import rqs_axis_timing_optimization as exp

def verify(stage,profile):
    blocks=exp.prepare(stage,profile);seq=exp.sequence_module(stage)
    cfg=common.get_config_module();opx=cfg.opx_config
    i_el,q_el=su.get_sig_gen_i_element(1),su.get_sig_gen_q_element(1)
    con,ip=opx['elements'][i_el]['singleInput']['port'];cq,qp=opx['elements'][q_el]['singleInput']['port'];assert con==cq
    assert opx['elements'][i_el].get('intermediate_frequency',0)==opx['elements'][q_el].get('intermediate_frequency',0)==0
    qmm=QuantumMachinesManager(**cfg.config['DeviceIDs']['QM_opx_args'])
    def expected(axis,pulse,scale):
        vals=[]
        for el in (i_el,q_el):
            op=opx['elements'][el]['operations'][pulse+'_'+str(axis)]
            wf=opx['waveforms'][opx['pulses'][op]['waveforms']['single']]
            vals.append(float(wf['sample']) if wf['type']=='constant' else float(np.mean(wf['samples'])))
        return scale*complex(*vals)
    def mindwell(m,T):return min(np.diff([0,*m['pulse_centers_ns'],T]))
    cases=[]
    if stage=='E4a':
        for b in blocks:
            for method in ('X_minusX','minusX_X'):
                m=min((m for m in b['masks'] if m['method']==method),key=lambda m:mindwell(m,b['duration_ns']))
                cases.append((b,m,m['rows'][int(b['preparation']=='perpendicular')],int(method=='minusX_X')))
    elif stage=='E4b':
        # Cover shortest actual waits, both durations and preparations, both
        # phase switching patterns, and maximum count at each duration.
        for T in sorted(set(b['duration_ns'] for b in blocks)):
            for prep in exp.PREPS:
                bb=[b for b in blocks if b['duration_ns']==T and b['preparation']==prep]
                b=max(bb,key=lambda b:b['masks'][0]['pulse_count'])
                for method in ('XY8','balanced_pmX'):
                    m=min((m for m in b['masks'] if m['method']==method and m['timing_kind']=='randomized'),key=lambda m:mindwell(m,T))
                    cases.append((b,m,m['rows'][int(prep=='perpendicular')],int(method=='balanced_pmX')))
    else:
        for scale in sorted(set(b['masks'][0]['amplitude_scale'] for b in blocks)):
            for prep in exp.PREPS:
                b=max((b for b in blocks if b['preparation']==prep and b['masks'][0]['amplitude_scale']==scale),key=lambda b:b['masks'][0]['pulse_count'])
                m=next(m for m in b['masks'] if m['method']=='XY8')
                cases.append((b,m,m['rows'][int(prep=='perpendicular')],0))
    records=[];proof=exp.proof_path(stage,profile)
    # invalidate any earlier pass while new audit runs.
    proof.write_text(json.dumps(dict(passed=False,sequence_sha256=exp.sequence_digest(stage),timing_fingerprint=exp.fingerprint(blocks),cases=[]),indent=2))
    for b,m,row,parity in cases:
        print('Simulate',stage,b['preparation'],b['duration_ns'],m['pulse_count'],m['method'],m['amplitude_scale'],flush=True)
        p,_=seq.get_seq(BASE_SCC_SEQ_ARGS,[2*row+parity],b['timing'],b['rows'],[],True,1)
        job=qmm.simulate(opx,p,SimulationConfig(duration=100000))
        analog=port_outputs(getattr(job.get_simulated_samples(),con).analog)
        i,q=np.asarray(analog[str(ip)]),np.asarray(analog[str(qp)])
        shots=group_shots(find_pulses(i,q,0));assert shots,'No complete microwave shot'
        shot=shots[0];actual=[shot['prep'],*shot['pis'],shot['analysis']]
        g=pd.read_csv(b['timing']+'/opx_full_microwave_sequence.csv');a=pd.read_csv(b['timing']+'/opx_ready_acquisition.csv')
        gates=g[g.row_id==a.iloc[row].row_id].sort_values('gate_index')
        assert len(actual)==len(gates),'Wrong number of pulses'
        dt=np.array([v['start']-actual[0]['start'] for v in actual])-gates.start_ns_from_first_pi2_start.to_numpy()
        lengths=np.array([v['length'] for v in actual])-gates.duration_ns.to_numpy()
        targets=[]
        for r in gates.itertuples():
            axis=seq.AXIS_DEG[r.nominal_rotation_axis]
            if r.operation.startswith('MEASURE'):axis=(axis+180*parity)%360
            ref=r.operation=='REFOCUS'
            targets.append(expected(axis,'pi_pulse' if ref else 'pi_on_2_pulse',m['amplitude_scale'] if ref else 1.))
        target=np.asarray(targets)
        z=(i-np.median(i))+1j*(q-np.median(q))
        measured=np.array([z[v['start']:v['start']+v['length']].mean() for v in actual])
        # Absolute amplitude comparison normalized to preparation to allow
        # the same simulator output gain on I and Q.
        amp_err=np.max(np.abs(abs(measured)/abs(measured[0])/(abs(target)/abs(target[0]))-1))
        phase_err=np.max(np.abs(np.degrees(np.angle((measured/measured[0])/(target/target[0])))))
        rec=dict(preparation=b['preparation'],duration_ns=b['duration_ns'],pulse_count=m['pulse_count'],method=m['method'],amplitude_scale=m['amplitude_scale'],
                 max_timing_error_ns=int(np.max(abs(dt))),max_length_error_ns=int(np.max(abs(lengths))),max_relative_phase_error_deg=float(phase_err),
                 max_relative_amplitude_error=float(amp_err),timing_errors_ns=dt.tolist())
        records.append(rec);print({k:v for k,v in rec.items() if k!='timing_errors_ns'},flush=True)
        proof.write_text(json.dumps(dict(passed=False,sequence_sha256=exp.sequence_digest(stage),timing_fingerprint=exp.fingerprint(blocks),cases=records),indent=2))
    passed=all(r['max_timing_error_ns']<=4 and r['max_length_error_ns']<=1 and r['max_relative_phase_error_deg']<=10 and r['max_relative_amplitude_error']<=.03 for r in records)
    result=dict(passed=passed,sequence_sha256=exp.sequence_digest(stage),timing_fingerprint=exp.fingerprint(blocks),cases=records)
    proof.write_text(json.dumps(result,indent=2))
    if not passed:raise RuntimeError('E4 waveform audit failed')
    print(stage,profile,'waveform verification PASSED',flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=exp.DEFAULT_REPS);p.add_argument('profile',choices=('pilot','full'));a=p.parse_args();verify(a.stage,a.profile)
