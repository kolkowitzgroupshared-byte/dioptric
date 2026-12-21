"""Single-tone frequency discrimination pilot, identical P3 physical masks.
No hardware action on import or dry-run. 16.7 and 20 kHz are competing hypotheses,
not a validated simultaneous two-tone inversion.
"""
from pathlib import Path
import json,hashlib,math
import numpy as np
import pandas as pd
from majorroutines.widefield import rqs_coherence_optimized as rco
from majorroutines.widefield import rqs_single_tone_v2 as v2
from majorroutines.widefield import rqs_calibrations as cal
FREQUENCIES=(16700.,20000.)
CAL=rco.DEFAULT_CALIBRATION.parent.parent/'2026_12_17_coherence_optimized_P1_P4'/'calibration_snapshot.csv'
HASH='df111f64e7a28305c29c02e09e66404a9877cf351f070dc5fb4b02f99db632a8'
CONTROL_ID='20261217_P2_P3_P4_v1'

def response(centers,T,f):
    ed=np.r_[0,np.array([float(v) for v in centers.split(';')])*1e-9,T]
    l,r=ed[:-1],ed[1:];v=(r-l)*np.sinc((r-l)*f);p=np.pi*f*(r+l)
    return 2*np.pi*2802.5*((-1.)**np.arange(len(l)))@np.column_stack([v*np.cos(p),v*np.sin(p)])

def hypotheses(g):
    T=g['sensing_ns']*1e-9
    keys=g['mask_centers_ns'];base=np.asarray(g.get('reference_responses_16700',g['responses']))
    z0=np.array([response(k,T,16700.) for k in keys])
    sign=np.sign(np.sum(z0*base,axis=1))
    if not np.allclose(z0*sign[:,None],base):raise ValueError('16.7 kHz filter convention mismatch')
    return {str(int(f)):(np.array([response(k,T,f) for k in keys])*sign[:,None]).tolist() for f in FREQUENCIES}

def run(nv_list,*,frequency_hz=20000.,amp_v=.06,phase_deg=30.,repetitions=128,
        execute=False,approve_calibration=False,run_id='20261218_P3_20k_v1'):
    if execute and not approve_calibration:raise ValueError('Explicit calibration approval required')
    if float(frequency_hz) not in FREQUENCIES:raise ValueError('Use 16700 or 20000 Hz')
    if not math.isfinite(amp_v) or not 0<amp_v<=.06:raise ValueError('Voltage must be positive and <= 60 mV')
    if not math.isfinite(phase_deg):raise ValueError('Finite phase required')
    if type(repetitions)!=int or repetitions<16 or repetitions%16:raise ValueError('Repetitions must be positive multiples of 16')
    bundle,timing,info,acq,cand,base=rco.candidates()
    v2._check_mw(info)
    control=bundle.parent/'coherence_optimized_runs'/'coherence_P3'/CONTROL_ID/'manifest.json'
    state=json.loads(control.read_text());g=state['design']
    if len(state['completed'])!=len(g['schedule'])*len(g['phases_deg']):raise RuntimeError('P3 control incomplete')
    if hashlib.sha256(CAL.read_bytes()).hexdigest()!=HASH or g['calibration_sha256']!=HASH:raise RuntimeError('Calibration snapshot changed')
    if [nv.name for nv in nv_list]!=g['nv_names']:raise RuntimeError('NV order differs from completed control')
    if info['timing_sha256']!=g['source_timing_sha256']:raise RuntimeError('Timing bundle changed')
    h=hypotheses(g)
    design=dict(g)
    design.update(kind='P3_frequency_'+str(int(frequency_hz)),frequency_hz=float(frequency_hz),amp_v=float(amp_v),
      phases_deg=[float(phase_deg)%360],mean_repetitions=repetitions,repetitions=[repetitions]*64,
      allocation_min=repetitions,allocation_max=repetitions,reference_responses_16700=g['responses'],
      responses=h[str(int(frequency_hz))],hypothesis_responses=h,hypothesis_frequencies_hz=list(FREQUENCIES),
      design_information_basis='Original P3 16.7 kHz design; not reoptimized for 20 kHz',
      control_manifest=str(control),calibration_path=str(CAL),
      **cal._nv_metadata(nv_list,'','Identical P3 physical masks; single-tone discrimination'))
    # Old P3 info describes the original 16.7 kHz design only.
    design['reference_information_16700']=design.pop('information')
    z=np.asarray(design['responses']);co=np.asarray(g['coherence'])
    design['information']=rco._stats(z,co,np.full(64,repetitions))
    z4=np.column_stack([np.asarray(h['16700']),np.asarray(h['20000'])])*co[:,None]
    design['joint_four_component_condition']=float(np.linalg.cond(z4))
    # Same schedule as the control for full repetitions, same grouping for the pilot.
    schedule=g['schedule'] if repetitions==128 else rco.make_schedule(design,stride=g['stride'],masks_per_block=g['masks_per_block'])
    design.update(schedule=schedule,acquisitions=2*len(schedule),total_physical_signal_shots=8*64*repetitions)
    from servers.timing.sequencelibrary.QM_opx.camera import rqs as seq
    tones=[(float(frequency_hz),float(amp_v),float(phase_deg)%360)]
    seq.tone_settings(tones,info['pi2_ns'],True)
    for b in schedule:seq.load_rqs_rows(timing,b['rows'])
    print({k:design[k] for k in ['kind','frequency_hz','amp_v','phases_deg','acquisitions','total_physical_signal_shots','joint_four_component_condition']},flush=True)
    if not execute:return design
    from majorroutines.widefield import rqs
    from utils import tool_belt as tb
    path,state=cal._manifest(bundle.parent/'frequency_discrimination_runs',design,run_id)
    for bi,b in enumerate(schedule):
        key=f'{bi}:0'
        if key in state['completed']:continue
        if tb.safe_stop():raise RuntimeError('Safe stop; resume same run_id')
        attempt=dict(key=key,conditions={});state['attempts'].append(attempt);v2._atomic(path,state)
        conditions=[('OFF',[]),('ON',tones)]
        if bi%2:conditions.reverse()
        for label,rf in conditions:
            if tb.safe_stop():raise RuntimeError('Safe stop; incomplete pair will be reacquired')
            data=rqs.main(nv_list,design['num_reps'],design['num_runs'],str(bundle),rows=b['rows'],phase_cycled=True,tones=rf,phase_locked=True)
            attempt['conditions'][label]=dict(timestamp=data.get('timestamp'),error=data.get('acquisition_error'));v2._atomic(path,state)
            cal._validate_data(data,len(rqs.build_steps(acq,b['rows'],True)),design['num_runs'])
        state['completed'][key]=attempt['conditions'].copy();v2._atomic(path,state)
    return state
