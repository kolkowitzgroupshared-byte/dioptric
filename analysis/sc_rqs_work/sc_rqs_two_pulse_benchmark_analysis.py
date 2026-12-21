"""Offline fixed-cohort calibration and blind single-tone hypothesis comparison."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from scipy.optimize import least_squares
from majorroutines.widefield import rqs_two_pulse_benchmark as exp
from analysis.sc_rqs_work.sc_rqs_coherence_optimized_analysis import _cohort,RAW

def reduce(manifest,*,out=None,raw_root=RAW):
    manifest=Path(manifest);state=json.loads(manifest.read_text());g=state['design'];is_cal=g['kind']=='calibration'
    if len(state['completed'])!=len(g['schedule']):raise ValueError('Incomplete acquisition')
    out=Path(out) if out else manifest.parent/'analysis';out.mkdir(parents=True,exist_ok=True)
    records=[]
    for tag in ('raw','thresholded'):
        coords,thresholds,weights=_cohort(tag);pairs=[]
        for j,b in enumerate(g['schedule']):
            exp._check_timing(b)
            rd={};acq=pd.read_csv(Path(b['timing'])/'opx_ready_acquisition.csv');rows=acq.iloc[b['rows']]
            for label,v in state['completed'][str(j)].items():
                files=list(Path(raw_root).glob(v['timestamp']+'*.txt'))
                if len(files)!=1:raise ValueError(f'Raw file count {len(files)} for {v}')
                f=files[0];meta=json.loads(f.read_text())
                if meta['plan_id']!=b['plan_id'] or meta['row_ids']!=rows.row_id.tolist() or not meta['phase_locked']:raise ValueError('Metadata mismatch')
                if meta.get('acquisition_error') or len(meta['step_ind_master_list'])!=g['num_runs'] or not all(sorted(s)==list(range(meta['num_steps'])) for s in meta['step_ind_master_list']):raise ValueError('Incomplete raw data')
                if [r['name'] for r in meta['nv_list']]!=g['nv_names']:raise ValueError('NV order changed')
                expected=[] if label=='OFF' else b['tones']
                if meta['tones']!=expected:raise ValueError('Applied tone mismatch')
                pos=np.array([r['coords']['pixel'] for r in meta['nv_list']]);dist=np.linalg.norm(coords[:,None,:]-pos[None,:,:],axis=2);sel=dist.argmin(1)
                if dist.min(1).max()>=.2 or len(set(sel))!=len(sel):raise ValueError('Fixed cohort missing')
                with np.load(f.with_suffix('.npz')) as nf:a=nf['counts'][:,sel].astype(np.float32)
                if not np.isfinite(a).all():raise ValueError('Invalid counts')
                if tag=='thresholded':a=(a<thresholds[None,:,None,None,None]).astype(np.float32)
                sign=1 if tag=='raw' else -1
                steps=np.asarray(meta['steps']);ps=np.array([np.flatnonzero(steps==2*i)[0] for i in range(len(rows))]);ms=np.array([np.flatnonzero(steps==2*i+1)[0] for i in range(len(rows))])
                contrast=sign*(np.take(a[0],ms,axis=2).mean((1,3))-np.take(a[0],ps,axis=2).mean((1,3)))
                ref=sign*(a[1][...,1::2].mean((1,2,3))-a[1][...,0::2].mean((1,2,3)))
                rd[label]=(contrast,ref)
            pairs.append((b,rows,rd))
        # Same reference normalization for both methods (independent OFF data only).
        scale=np.average(np.stack([x[2]['OFF'][1] for x in pairs]),axis=0,weights=[len(x[1]) for x in pairs])
        if np.any(scale<=(2.5 if tag=='raw' else .03)):raise ValueError('Fixed cohort reference degraded')
        for b,rows,rd in pairs:
            for label,(c,ref) in rd.items():
                avg=np.average(c/scale[:,None],axis=0,weights=weights)
                for k in sorted(set(rows.sequence_index)):
                    m=b['masks'][int(k)];idx=np.flatnonzero(rows.sequence_index.to_numpy()==k)
                    assert rows.iloc[idx].basis.tolist()==['X','Y']
                    rec=dict(readout=tag,nvs=len(coords),method=b.get('method','calibration'),duration_ns=b['duration_ns'],mask=int(k),t1_ns=m['t1_ns'],t2_ns=m['t2_ns'],condition=label,X=float(avg[idx[0]]),Y=float(avg[idx[1]]),repetitions=g['repetitions'])
                    records.append(rec)
    d=pd.DataFrame(records)
    d.to_csv(out/('coherence.csv' if is_cal else 'contrasts.csv'),index=False)
    return d

def fit(z,c,d,bound=8.):
    """Real coherence model, paired ON-OFF; shared offsets per basis, not per duration."""
    z,c,d=np.asarray(z),np.asarray(c),np.asarray(d)
    def pred(b):
        p=z@b
        return np.column_stack([c*(np.cos(p)-1),c*np.sin(p)])
    def center(a):return a-a.mean(0)
    def res(b):return np.r_[center(pred(b)-d).ravel(),100*max(0,np.linalg.norm(b)-bound)]
    starts=[np.zeros(2)]+[r*np.array([np.cos(t),np.sin(t)]) for r in (1.,3.,5.,7.) for t in np.arange(8)*np.pi/4]
    f=min((least_squares(res,b,bounds=(-bound,bound),max_nfev=250) for b in starts),key=lambda f:f.cost)
    return f.x,pred(f.x)

def compare(manifest,*,out=None,raw_root=RAW):
    manifest=Path(manifest);state=json.loads(manifest.read_text());g=state['design']
    if g['kind']!='benchmark':raise ValueError('Not a benchmark')
    out=Path(out) if out else manifest.parent/'analysis';out.mkdir(parents=True,exist_ok=True)
    d=reduce(manifest,out=out,raw_root=raw_root)
    if exp.digest(g['calibration_csv'])!=g['calibration_sha256']:raise ValueError('Calibration changed')
    cal=pd.read_csv(g['calibration_csv']);results=[];cv=[]
    # No use of applied tone frequency or phase in hypothesis fitting.
    for tag in ('raw','thresholded'):
        for method in ('CPMG','RQS'):
            a=d[(d.readout==tag)&(d.method==method)];on=a[a.condition=='ON'].sort_values('duration_ns');off=a[a.condition=='OFF'].sort_values('duration_ns')
            assert np.array_equal(on[['duration_ns','mask']].to_numpy(),off[['duration_ns','mask']].to_numpy())
            m=on.merge(cal[cal.readout==tag][['duration_ns','mask','X']],on=['duration_ns','mask'],suffixes=('','_cal'),validate='one_to_one')
            c0=np.maximum(m.X_cal.to_numpy(),0)
            if c0.sum()<=0:raise ValueError('Invalid calibration')
            xoff=off.X.to_numpy();scale=xoff.sum()/c0.sum()
            if scale<=0:raise ValueError('Invalid OFF scale')
            c=c0*scale;delta=on[['X','Y']].to_numpy()-off[['X','Y']].to_numpy()
            for freq in g['candidate_frequencies_hz']:
                z=np.array([exp.response(f'{r.t1_ns};{r.t2_ns}',r.duration_ns*1e-9,freq) for r in on.itertuples()])
                b,p=fit(z,c,delta);e=p-delta;e-=e.mean(0)
                results.append(dict(readout=tag,method=method,hypothesis_hz=freq,amplitude_nT=100*np.linalg.norm(b),phase_deg=np.degrees(np.arctan2(b[1],b[0])),rmse=np.sqrt(np.mean(e**2)),boundary=np.linalg.norm(b)>=7.99))
                for i in range(len(c)):
                    train=np.arange(len(c))!=i
                    ct=c0*xoff[train].sum()/c0[train].sum()
                    if not np.isfinite(ct).all() or ct.sum()<=0:raise ValueError('Invalid training OFF scale')
                    bt,pt=fit(z[train],ct[train],delta[train])
                    offset=(delta[train]-pt).mean(0);p=z[i]@bt
                    err=ct[i]*np.array([np.cos(p)-1,np.sin(p)])+offset-delta[i]
                    cv.append(dict(readout=tag,method=method,hypothesis_hz=freq,heldout_duration_ns=int(on.duration_ns.iloc[i]),squared_error=np.mean(err**2)))
    r=pd.DataFrame(results);v=pd.DataFrame(cv);r.to_csv(out/'frequency_hypothesis_fits.csv',index=False);v.to_csv(out/'heldout_duration_scores.csv',index=False)
    scores=v.groupby(['readout','method','hypothesis_hz'],as_index=False).squared_error.mean();scores['cv_rmse']=np.sqrt(scores.squared_error)
    scores.to_csv(out/'blind_frequency_scores.csv',index=False)
    print(r.to_string(index=False));print(scores.to_string(index=False))
    return r,scores
