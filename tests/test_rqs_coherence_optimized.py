"""Offline regression tests: no hardware calls."""
import json,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from majorroutines.widefield import rqs_coherence_optimized as c
from analysis.sc_rqs_work import sc_rqs_coherence_optimized_analysis as a

def test_designs_and_simulated_raw_data():
    root=c.DEFAULT_CALIBRATION.parent.parent
    meta=json.loads((root/'2026_12_17_calibration_preliminary'/'mask_coherence_manifest_snapshot.json').read_text())['design']
    with np.load(root/'2026_12_17_calibration_preliminary'/'thresholded'/'per_nv_reduced.npz') as v:
        coords=v['coords'];thresholds=v['thresholds']
    names=meta['nv_names'];nvs=[SimpleNamespace(name=name,coords={'pixel':xy.tolist()}) for name,xy in zip(names,coords)]
    for tag in ('raw','thresholded'):
        b,t,i,ac,m,d=c.design_all(readout=tag)
        for mode,v in d.items():
            n=np.array(v['repetitions']);assert n.sum()==8192 and len(set(v['mask_centers_ns']))==64
            assert v['information']['weakest_gain']>=1
            sched=c.make_schedule(v,stride=m['stride'])
            assert np.array_equal(np.bincount([k for b in sched for k in b['mask_positions']],minlength=64)*m['stride'],n)
    # Exercise the saved data reducer end to end on synthetic P2 blocks with actual
    # timing rows, calibration thresholds, cohort identities and decoder signs.
    g=c.run(nvs,mode='P2',execute=False)
    z=np.array(g['responses']);co=np.array(g['coherence']);B=2.78*np.array([np.cos(np.deg2rad(-147)),np.sin(np.deg2rad(-147))])
    rng=np.random.default_rng(20261217);byrow={r['row']:r for r in g['row_metadata']};lookup={k:i for i,k in enumerate(g['mask_indices'])};state=dict(design=g,completed={})
    high=np.maximum(20,thresholds+5);low=np.minimum(0,thresholds-1)
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        for bi,block in enumerate(g['schedule']):
            pair={}
            for cond in ('OFF','ON'):
                nrows=len(block['rows']);steps=2*nrows;nr=g['num_runs'];rep=g['num_reps']
                counts=np.empty((2,len(nvs),nr,steps,rep),np.float32)
                counts[1,...,0]=low[:,None,None];counts[1,...,1]=high[:,None,None]
                for j,row in enumerate(block['rows']):
                    r=byrow[row];k=lookup[r['sequence_index']];phi=z[k]@B if cond=='ON' else 0
                    val=co[k]*(np.sin(phi)*r['decoder_sign'] if r['basis']=='Y' else np.cos(phi))
                    for h in [0,1]:
                        prob=(1+(-1 if h==0 else 1)*val)/2
                        rr=rng.random((len(nvs),nr,rep))<prob
                        counts[0,:,:,2*j+h,:]=np.where(rr,high[:,None,None],low[:,None,None])
                stamp=f'fake_{bi:03d}_{cond}';pair[cond]={'timestamp':stamp,'error':None}
                raw=dict(nv_list=[dict(name=nv.name,coords=nv.coords) for nv in nvs],num_steps=steps,
                         step_ind_master_list=[list(range(steps)) for _ in range(nr)],steps=list(range(steps)),
                         row_ids=[byrow[r]['row_id'] for r in block['rows']],acquisition_error=None)
                (tmp/(stamp+'.txt')).write_text(json.dumps(raw));np.savez_compressed(tmp/(stamp+'.npz'),counts=counts)
            state['completed'][f'{bi}:0']=pair
        mf=tmp/'manifest.json';mf.write_text(json.dumps(state))
        result=a.analyze_manifest(mf,raw_root=tmp)
        for r in result:
            err=np.linalg.norm(np.array(r['coefficients_100nT'])-B)*100
            print('SYNTHETIC',r['readout'],'N',r['nvs'],'amplitude',r['amplitude_nT'],'phase',r['phase_deg'],'vector error',err,flush=True)
            assert r['rank']==2 and err<50
        assert (tmp/'analysis'/'paired_observations.csv').is_file()
    print('END TO END PASSED',flush=True)
if __name__=='__main__':test_designs_and_simulated_raw_data()
