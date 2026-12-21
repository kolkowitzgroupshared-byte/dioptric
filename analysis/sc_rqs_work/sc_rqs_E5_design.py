"""E5 offline design from completed E4b, no RF or instrument access.

Training: odd acquisition runs (half 1). Test: even runs (half 2).
One control/mask per identical T/P stratum; exactly matched coherent time,
number of refocusing pulses, and readout counts. This is a design proxy,
not an experimental speedup or independent calibration replicate.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from majorroutines.widefield import rqs_axis_timing_optimization as exp
from majorroutines.widefield import rqs_three_way_benchmark as base
from majorroutines.widefield import rqs_single_tone_v2 as v2
FREQS=(16700.,20000.)

def matrix(a,f,half):
    z=np.array([base.response(r.centers,r.duration_ns*1e-9,f) for r in a.itertuples()])
    c=a['X_half'+str(half)].to_numpy()+1j*a['Y_half'+str(half)].to_numpy()
    d=1j*c[:,None]*z
    d-=d.mean(0)
    return np.vstack([d.real,d.imag])/np.sqrt(len(a))

def score(a,freqs,half):
    mats=[matrix(a,f,half) for f in freqs]
    def sep(A,B):
        R=A-B@np.linalg.pinv(B)@A
        return float(np.linalg.svd(R,compute_uv=False)[-1]**2)
    s=min(sep(A,B) for i,A in enumerate(mats) for j,B in enumerate(mats) if i!=j)
    return s

def choose(groups,*,freqs=FREQS,seed=20261220):
    rng=np.random.default_rng(seed);best=None;bestv=-1
    # Multistart deterministic coordinate exchange on half 1 only.
    for _ in range(12):
        ix=[int(rng.integers(len(g))) for g in groups]
        def build(i):return pd.concat([g.iloc[[j]] for g,j in zip(groups,i)],ignore_index=True)
        def obj(i):return score(build(i),freqs,1)
        for epoch in range(8):
            prior=ix.copy()
            for k in rng.permutation(len(groups)):
                j=max(range(len(groups[k])),key=lambda j:obj([*ix[:k],j,*ix[k+1:]]))
                ix[k]=j
            if ix==prior:break
        v=obj(ix)
        if v>bestv:bestv=v;best=build(ix)
    return best

def design(manifest,*,out=None,freqs=FREQS,readout='raw',preparation='parallel',repetitions=128):
    manifest=Path(manifest);state=json.loads(manifest.read_text());g=state['design']
    if g['stage']!='E4b' or len(state['completed'])!=len(g['schedule']):raise ValueError('Complete E4b first')
    if type(repetitions)!=int or repetitions<=0:raise ValueError('Invalid repetitions')
    p=manifest.parent/'analysis'/'mask_coherence_summary.csv'
    d=pd.read_csv(p);a=d[(d.readout==readout)&(d.preparation==preparation)].copy()
    if a.empty:raise ValueError('No selected calibration cohort')
    out=Path(out) if out else manifest.parent/'E5_design';out.mkdir(parents=True,exist_ok=True)
    methods={
      'periodic_all_X':('periodic',['all_X']),
      'periodic_XY8':('periodic',['XY8']),
      'periodic_balanced':('periodic',['balanced_pmX']),
      'randomized_all_X':('randomized',['all_X']),
      'randomized_XY8':('randomized',['XY8']),
      'randomized_balanced':('randomized',['balanced_pmX']),
      'joint_optimized':('randomized',['all_X','XY8','balanced_pmX'])
    }
    strata=sorted(set(zip(a.duration_ns,a.pulse_count)))
    records=[];selections=[]
    for method,(kind,axes) in methods.items():
        b=a[(a.timing_kind==kind)&a.method.isin(axes)]
        groups=[b[(b.duration_ns==T)&(b.pulse_count==P)].reset_index(drop=True) for T,P in strata]
        if any(q.empty for q in groups):raise ValueError('Incomplete matched stratum')
        q=choose(groups,freqs=freqs)
        # Exact resource accounting for paired RF ON/OFF, two quadratures,
        # both analysis phases, one selected mask per stratum.
        shots=8*repetitions*len(q)
        duration=float(8*repetitions*q.duration_ns.sum()*1e-9)
        pulses=int(8*repetitions*q.pulse_count.sum())
        test=score(q,freqs,2)
        records.append(dict(protocol=method,readout=readout,preparation=preparation,train_separation=score(q,freqs,1),
                            heldout_separation=test,heldout_separation_per_coherent_second=test/(q.duration_ns.mean()*1e-9),
                            masks=len(q),paired_signal_shots=shots,paired_coherent_time_s=duration,paired_refocusing_pulses=pulses))
        for r in q.itertuples():
            selections.append(dict(protocol=method,duration_ns=int(r.duration_ns),pulse_count=int(r.pulse_count),
                                   timing_kind=r.timing_kind,axis_method=r.method,centers=r.centers,axes=r.axes,pattern=int(r.pattern)))
    result=pd.DataFrame(records);result.to_csv(out/'matched_resource_scores.csv',index=False)
    pd.DataFrame(selections).to_csv(out/'selected_masks.csv',index=False)
    v2._atomic(out/'E5_design.json',dict(status='offline design only; RF-on waveform validation and independent field calibration required',
        source_manifest=str(manifest),source_manifest_sha256=base.digest(manifest),source_calibration_sha256=base.digest(p),
        candidate_frequencies_hz=list(freqs),repetitions=repetitions,readout=readout,preparation=preparation,
        calibration_signal_shots=g['total_physical_signal_shots'],calibration_coherent_time_s=g['coherent_signal_time_s'],
        resource_scores=records,selected_masks=selections))
    print(result.to_string(index=False))
    return result

if __name__=='__main__':
    import sys
    design(sys.argv[1])
