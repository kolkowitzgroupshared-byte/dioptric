"""E3 reduction: fixed reference-QC cohort, per-NV split-half coherence,
and equal-budget comparisons of four pulse-axis strategies.
No instrument access.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from majorroutines.widefield import rqs_pulse_error_mitigation as exp
from majorroutines.widefield import rqs_three_way_benchmark as base
from analysis.sc_rqs_work.sc_rqs_coherence_optimized_analysis import _cohort,RAW

def reduce(manifest=None,*,out=None,raw_root=RAW):
    manifest=Path(manifest) if manifest else exp.root()/'runs/calibration'/exp.DEFAULT_RUN/'manifest.json'
    state=json.loads(manifest.read_text());g=state['design']
    if g['sequence_file']!=exp.SEQUENCE or len(state['completed'])!=len(g['schedule']):raise ValueError('Incomplete E3 run')
    if g['num_runs']<2:raise ValueError('Need at least two independent runs for split-half analysis')
    out=Path(out) if out else manifest.parent/'analysis';out.mkdir(parents=True,exist_ok=True)
    data=[];qc=[]
    for tag in ('raw','thresholded'):
        coords,thresholds,weights=_cohort(tag);blocks=[];names=None
        for j,b in enumerate(g['schedule']):
            base._check_timing(b)
            a=pd.read_csv(Path(b['timing'])/'opx_ready_acquisition.csv').iloc[b['rows']]
            stamp=state['completed'][str(j)]['OFF']['timestamp']
            files=list(Path(raw_root).glob(stamp+'*.txt'))
            if len(files)!=1:raise ValueError(f'Expected one raw file for {stamp}, found {len(files)}')
            f=files[0];meta=json.loads(f.read_text())
            if meta['plan_id']!=b['plan_id'] or meta['row_ids']!=a.row_id.tolist() or meta['sequence_file']!=exp.SEQUENCE or meta['tones'] or not meta['phase_locked'] or not meta['phase_cycled']:raise ValueError('Acquisition metadata mismatch')
            if meta.get('acquisition_error') or len(meta['step_ind_master_list'])!=g['num_runs'] or not all(sorted(s)==list(range(meta['num_steps'])) for s in meta['step_ind_master_list']):raise ValueError('Incomplete data')
            if [r['name'] for r in meta['nv_list']]!=g['nv_names']:raise ValueError('NV order changed')
            pos=np.array([r['coords']['pixel'] for r in meta['nv_list']]);dist=np.linalg.norm(coords[:,None,:]-pos[None,:,:],axis=2);sel=dist.argmin(1)
            if dist.min(1).max()>=.2 or len(set(sel))!=len(sel):raise ValueError('Fixed cohort missing')
            nn=[meta['nv_list'][i]['name'] for i in sel]
            if names is not None and nn!=names:raise ValueError('Matched cohort changed')
            names=nn
            with np.load(f.with_suffix('.npz')) as nf:x=nf['counts'][:,sel].astype(np.float32)
            if not np.isfinite(x).all():raise ValueError('Nonfinite counts')
            if x.shape[2]!=g['num_runs']:raise ValueError('Unexpected run dimension')
            if tag=='thresholded':x=(x<thresholds[None,:,None,None,None]).astype(np.float32)
            sign=1 if tag=='raw' else -1
            steps=np.asarray(meta['steps'])
            ps=np.array([np.flatnonzero(steps==2*i)[0] for i in range(len(a))]);ms=np.array([np.flatnonzero(steps==2*i+1)[0] for i in range(len(a))])
            # Each run is a separate randomized acquisition order.
            # Preserve run and repetition dimensions until phase subtraction.
            contrast=sign*(np.take(x[0],ms,axis=2).mean(3)-np.take(x[0],ps,axis=2).mean(3))
            ref=sign*(x[1][...,1::2].mean((1,2,3))-x[1][...,0::2].mean((1,2,3)))
            blocks.append((b,a,contrast,ref))
        scale=np.average(np.stack([z[3] for z in blocks]),axis=0,weights=[len(z[1]) for z in blocks])
        limit=2.5 if tag=='raw' else .03
        keep=np.isfinite(scale)&(scale>limit)
        for i,n in enumerate(names):
            qc.append(dict(readout=tag,nv_name=n,reference=float(scale[i]),threshold=limit,retained=bool(keep[i])))
        pd.DataFrame(qc).to_csv(out/'reference_qc.csv',index=False)
        if keep.sum()<.9*len(keep):raise ValueError(f'{tag}: more than 10% cohort failed independent reference QC')
        print(tag,'retained',int(keep.sum()),'/',len(keep),flush=True)
        np.savez(out/(tag+'_fixed_cohort.npz'),coords=coords[keep],thresholds=thresholds[keep],weights=weights[keep],names=np.array(names)[keep])
        for block_id,(b,a,c,ref) in enumerate(blocks):
            norm=c[keep]/scale[keep,None,None]
            h1=norm[:,::2,:].mean(1);h2=norm[:,1::2,:].mean(1);avg=norm.mean(1)
            for k,m in enumerate(b['masks']):
                ii=np.flatnonzero(a.sequence_index.to_numpy()==k)
                assert a.iloc[ii].basis.tolist()==['X','Y']
                for n,weight,xy,xy1,xy2 in zip(np.array(names)[keep],weights[keep],avg[:,ii],h1[:,ii],h2[:,ii]):
                    data.append(dict(readout=tag,nv_name=n,weight=float(weight),block=block_id,
                        duration_ns=b['duration_ns'],preparation=b['preparation'],pulse_count=m['pulse_count'],
                        method=m['method'],pattern=m['pattern'],X=float(xy[0]),Y=float(xy[1]),
                        X_half1=float(xy1[0]),Y_half1=float(xy1[1]),X_half2=float(xy2[0]),Y_half2=float(xy2[1]),
                        coherence_magnitude=float(np.linalg.norm(xy)),coherence_squared_split=float(xy1@xy2)))
    d=pd.DataFrame(data);d.to_csv(out/'per_nv_pattern_coherence.csv',index=False)
    individual,ensemble=summarize(d)
    individual.to_csv(out/'per_nv_method_coherence.csv',index=False)
    ensemble.to_csv(out/'method_coherence_summary.csv',index=False)
    print(ensemble[['readout','duration_ns','preparation','pulse_count','method','ensemble_coherence','median_nv_coherence','fraction_nv_ge_80pct_all_X']].to_string(index=False))
    plots(ensemble,out)
    return ensemble,individual

def summarize(d):
    keys=['readout','duration_ns','preparation','pulse_count','method']
    # Average over pattern realizations FIRST: measures usable coherence for
    # random signs, not magnitude of each pattern after erasing phase errors.
    individual=d.groupby(keys+['nv_name','weight'],as_index=False).agg(
        X=('X','mean'),Y=('Y','mean'),X_half1=('X_half1','mean'),Y_half1=('Y_half1','mean'),
        X_half2=('X_half2','mean'),Y_half2=('Y_half2','mean'),
        mean_pattern_coherence=('coherence_magnitude','mean'),
        mean_pattern_coherence_squared_split=('coherence_squared_split','mean'),patterns=('pattern','count'))
    individual['coherence_magnitude']=np.hypot(individual.X,individual.Y)
    individual['coherence_squared_split']=individual.X_half1*individual.X_half2+individual.Y_half1*individual.Y_half2
    individual['phase_deg']=np.degrees(np.arctan2(individual.Y,individual.X))
    match=['readout','duration_ns','preparation','pulse_count','nv_name']
    control=individual[individual.method=='all_X'][match+['coherence_magnitude']].rename(columns={'coherence_magnitude':'all_X_coherence'})
    individual=individual.merge(control,on=match,how='left',validate='many_to_one')
    individual['relative_to_all_X']=np.where(individual.all_X_coherence>.05,individual.coherence_magnitude/individual.all_X_coherence,np.nan)
    records=[]
    for k,a in individual.groupby(keys):
        w=a.weight.to_numpy();mean=lambda x:float(np.average(x,weights=w))
        x,y=mean(a.X),mean(a.Y)
        h1=np.array([mean(a.X_half1),mean(a.Y_half1)]);h2=np.array([mean(a.X_half2),mean(a.Y_half2)])
        nvalid=int(a.relative_to_all_X.notna().sum())
        records.append(dict(zip(keys,k),nvs=len(a),patterns=int(a.patterns.iloc[0]),
            ensemble_X=x,ensemble_Y=y,ensemble_coherence=np.hypot(x,y),ensemble_phase_deg=np.degrees(np.arctan2(y,x)),
            ensemble_coherence_squared_split=float(h1@h2),median_nv_coherence=float(a.coherence_magnitude.median()),
            p10_nv_coherence=float(a.coherence_magnitude.quantile(.1)),p90_nv_coherence=float(a.coherence_magnitude.quantile(.9)),
            mean_nv_coherence_squared_split=mean(a.coherence_squared_split),
            mean_pattern_coherence=mean(a.mean_pattern_coherence),
            fraction_nv_ge_80pct_all_X=float((a.relative_to_all_X.dropna()>=.8).mean()) if nvalid else np.nan,
            nvs_valid_all_X_ratio=nvalid))
    return individual,pd.DataFrame(records)

def plots(d,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from utils import kplotlib as kpl
    kpl.init_kplotlib()
    for tag in ('raw','thresholded'):
        for T in sorted(d.duration_ns.unique()):
            for prep in ('parallel','perpendicular'):
                a=d[(d.readout==tag)&(d.duration_ns==T)&(d.preparation==prep)&(d.pulse_count>0)]
                for col,label,stem in [('ensemble_coherence','Ensemble coherence','ensemble'),('median_nv_coherence','Median individual-NV coherence','individual_nv'),('ensemble_phase_deg','Ensemble phase (deg)','phase')]:
                    fig,ax=plt.subplots()
                    for method in exp.METHODS:
                        q=a[a.method==method].sort_values('pulse_count')
                        ax.plot(q.pulse_count,q[col],'o-',label={'all_X':'All X','random_pmX':'Random +/-X','XY4':'XY4','XY8':'XY8'}[method])
                    ax.set_xscale('log',base=2);ax.set_xticks(sorted(a.pulse_count.unique()),labels=[str(v) for v in sorted(a.pulse_count.unique())])
                    ax.set_xlabel('Number of pi pulses');ax.set_ylabel(label)
                    ax.legend();fig.tight_layout()
                    for ext in ('pdf','png','svg'):fig.savefig(out/f'{tag}_{T}_{prep}_{stem}.{ext}',dpi=200,transparent=(ext=='svg'))
                    plt.close(fig)

if __name__=='__main__':reduce()
