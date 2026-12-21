"""E3 simulation-only waveform audit; never opens, executes, or closes a QM.
Run with the dioptric Python interpreter from the repository root.
Checks the exact dynamic-axis sequence on the longest/densest trains.
"""
import json
import numpy as np
import pandas as pd
from qm import QuantumMachinesManager
from qm.simulate import SimulationConfig
from utils import common
from servers.timing.sequencelibrary.QM_opx import seq_utils as su
from servers.timing.sequencelibrary.QM_opx.camera import rqs_phase_axes as seq
from servers.timing.sequencelibrary.QM_opx.camera.rqs_sequence_check import BASE_SCC_SEQ_ARGS,find_pulses,port_outputs,group_shots
from majorroutines.widefield import rqs_pulse_error_mitigation as exp

def verify():
    cfg=common.get_config_module()
    qmm=QuantumMachinesManager(**cfg.config['DeviceIDs']['QM_opx_args'])
    opx=cfg.opx_config
    i_el,q_el=su.get_sig_gen_i_element(1),su.get_sig_gen_q_element(1)
    con,ip=opx['elements'][i_el]['singleInput']['port']
    conq,qp=opx['elements'][q_el]['singleInput']['port']
    assert con==conq
    if opx['elements'][i_el].get('intermediate_frequency',0)!=0 or opx['elements'][q_el].get('intermediate_frequency',0)!=0:
        raise ValueError('Expected DC IQ elements')
    def expected_phase(axis,pulse):
        vals=[]
        for el in (i_el,q_el):
            op=opx['elements'][el]['operations'][pulse+'_'+str(seq.AXIS_DEG[axis])]
            wf=opx['waveforms'][opx['pulses'][op]['waveforms']['single']]
            vals.append(float(wf['sample']) if wf['type']=='constant' else float(np.mean(wf['samples'])))
        return np.degrees(np.angle(complex(*vals)))
    def circ(x):return (x+180)%360-180
    blocks=exp.prepare()
    cases=[]
    # Cover all four methods, both preparations, and both analysis axes
    # at the largest count. Also check a short eight-pulse case.
    for b in blocks:
        P=max(m['pulse_count'] for m in b['masks'])
        if P not in (16,128):continue
        chosen=('random_pmX','XY8') if P==16 else exp.METHODS
        for method in chosen:
            m=next(m for m in b['masks'] if m['pulse_count']==P and m['method']==method and m['pattern']==0)
            row=m['rows'][0 if b['preparation']=='parallel' else 1]
            cases.append((b,m,row))
    records=[]
    for b,m,row in cases:
        print('Simulating',b['preparation'],b['duration_ns'],m['pulse_count'],m['method'],flush=True)
        # Pass full row table, so arrays/dispatch match real acquisition.
        p,_=seq.get_seq(BASE_SCC_SEQ_ARGS,[2*row],b['timing'],b['rows'],[],True,1)
        job=qmm.simulate(opx,p,SimulationConfig(duration=100000))
        analog=port_outputs(getattr(job.get_simulated_samples(),con).analog)
        shots=group_shots(find_pulses(analog[str(ip)],analog[str(qp)],0))
        if not shots:raise RuntimeError('No complete microwave shot in simulator window')
        shot=shots[0];actual=[shot['prep'],*shot['pis'],shot['analysis']]
        g=pd.read_csv(b['timing']+'/opx_full_microwave_sequence.csv')
        a=pd.read_csv(b['timing']+'/opx_ready_acquisition.csv')
        gates=g[g.row_id==a.iloc[row].row_id].sort_values('gate_index')
        if len(actual)!=len(gates):raise RuntimeError('Wrong pulse count')
        st=np.array([x['start']-actual[0]['start'] for x in actual])
        dt=st-gates.start_ns_from_first_pi2_start.to_numpy()
        lengths=np.array([x['length'] for x in actual])-gates.duration_ns.to_numpy()
        target=np.array([expected_phase(r.nominal_rotation_axis,'pi_pulse' if r.operation=='REFOCUS' else 'pi_on_2_pulse') for r in gates.itertuples()])
        phase=np.array([x['phase'] for x in actual])
        phase_err=np.max(np.abs(circ((phase-phase[0])-(target-target[0]))))
        record=dict(preparation=b['preparation'],duration_ns=b['duration_ns'],pulse_count=m['pulse_count'],method=m['method'],
                    max_timing_error_ns=int(np.max(np.abs(dt))),final_timing_error_ns=int(dt[-1]),max_length_error_ns=int(np.max(np.abs(lengths))),
                    max_relative_phase_error_deg=float(phase_err),timing_errors_ns=dt.tolist())
        records.append(record);print(record,flush=True)
        (exp.root()/'waveform_verification_progress.json').write_text(json.dumps(records,indent=2))
    passed=all(x['max_timing_error_ns']<=4 and x['max_length_error_ns']<=1 and x['max_relative_phase_error_deg']<=10 for x in records)
    result=dict(passed=passed,sequence_sha256=exp.sequence_digest(),cases=records)
    (exp.root()/'waveform_verification.json').write_text(json.dumps(result,indent=2))
    if not passed:raise RuntimeError('Waveform timing/phase mismatch; adjust and verify dynamic-axis timing before acquisition')
    print('E3 waveform verification PASSED',flush=True)
    return result

if __name__=='__main__':verify()
