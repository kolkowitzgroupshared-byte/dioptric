"""E4 matched mask-level reduction; no hardware access."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from majorroutines.widefield import rqs_axis_timing_optimization as exp
from majorroutines.widefield import rqs_three_way_benchmark as base
from analysis.sc_rqs_work.sc_rqs_coherence_optimized_analysis import _cohort,RAW

def reduce(manifest,*,out=None,raw_root=RAW):
    manifest=Path(manifest)
    state=json.loads(manifest.read_text());g=state['design']
    if g['sequence_file']!=exp.sequence_name(g['stage']) or len(state['completed'])!=len(g['schedule']):raise ValueError('Incomplete E4 run')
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
            if meta['plan_id']!=b['plan_id'] or meta['row_ids']!=a.row_id.tolist() or meta['sequence_file']!=g['sequence_file'] or meta['tones'] or not meta['phase_locked'] or not meta['phase_cycled']:raise ValueError('Acquisition metadata mismatch')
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
                        method=m['method'],pattern=m['pattern'],timing_kind=m['timing_kind'],
                        amplitude_scale=m['amplitude_scale'],mask=k,centers=';'.join(map(str,m['pulse_centers_ns'])),axes=';'.join(m['pulse_axes']),X=float(xy[0]),Y=float(xy[1]),
                        X_half1=float(xy1[0]),Y_half1=float(xy1[1]),X_half2=float(xy2[0]),Y_half2=float(xy2[1]),
                        coherence_magnitude=float(np.linalg.norm(xy)),coherence_squared_split=float(xy1@xy2)))
    d=pd.DataFrame(data);d.to_csv(out/'per_nv_mask_coherence.csv',index=False)

    m=summarize(d,g['stage'])
    m.to_csv(out/'mask_coherence_summary.csv',index=False)
    paired(m,g['stage']).to_csv(out/'paired_axis_effects.csv',index=False)
    if g['stage'] in ('E4a','E4b'):
        sensing_proxy(m).to_csv(out/'filter_information_proxy.csv',index=False)
    plots(m,g['stage'],out)
    return m

def summarize(d,stage):
    # Never merge different random timings before calculating their filters.
    keys=['readout','duration_ns','preparation','pulse_count','timing_kind','amplitude_scale','method','centers']
    if stage!='E4c':keys+=['pattern','axes']
    # E4c averages independent sign realizations as complex values.
    q=d.groupby(keys+['nv_name','weight'],as_index=False).agg(X=('X','mean'),Y=('Y','mean'),
        X_half1=('X_half1','mean'),Y_half1=('Y_half1','mean'),X_half2=('X_half2','mean'),Y_half2=('Y_half2','mean'))
    records=[]
    for k,a in q.groupby(keys):
        w=a.weight.to_numpy();mean=lambda x:float(np.average(x,weights=w))
        x,y=mean(a.X),mean(a.Y)
        h1=np.array([mean(a.X_half1),mean(a.Y_half1)]);h2=np.array([mean(a.X_half2),mean(a.Y_half2)])
        records.append(dict(zip(keys,k),nvs=len(a),X=x,Y=y,X_half1=h1[0],Y_half1=h1[1],X_half2=h2[0],Y_half2=h2[1],
            ensemble_coherence=np.hypot(x,y),coherence_squared_split=float(h1@h2),phase_deg=np.degrees(np.arctan2(y,x)),
            median_nv_coherence=float(np.hypot(a.X,a.Y).median()),
            mean_nv_coherence_squared_split=mean(a.X_half1*a.X_half2+a.Y_half1*a.Y_half2)))
    return pd.DataFrame(records)

def paired(m,stage):
    k=['readout','duration_ns','preparation','pulse_count','timing_kind','amplitude_scale','centers']
    c=m[m.method=='all_X'][k+['ensemble_coherence','coherence_squared_split']].rename(columns={'ensemble_coherence':'control_coherence','coherence_squared_split':'control_squared_split'})
    assert not c.duplicated(k).any()
    z=m.merge(c,on=k,validate='many_to_one')
    z['coherence_difference']=z.ensemble_coherence-z.control_coherence
    z['split_squared_difference']=z.coherence_squared_split-z.control_squared_split
    return z

def sensing_proxy(m):
    # Local small-signal information, assuming equal quadrature noise.
    # C is complex, and dS/dB = i*C*z. No measured RF-ON data or CRLB claim.
    # Average information per sensing shot, equally weighted over each
    # T/P stratum; controls and randomized methods get same total weights.
    rows=[]
    for key,a in m.groupby(['readout','preparation','timing_kind','method']):
        for budget in sorted(a.pulse_count.unique()):
            b=a[a.pulse_count<=budget].copy()
            if len(b)<2:continue
            groups=b.groupby(['duration_ns','pulse_count']).method.transform('count').to_numpy()
            w=1./groups;w/=w.sum()
            T=b.duration_ns.to_numpy()*1e-9
            # use split-half cross product to reduce noise-floor bias; negative
            # estimates clipped ONLY for screening proxy, not raw coherence data.
            C=b.X.to_numpy()+1j*b.Y.to_numpy()
            C=np.exp(1j*np.angle(C))*np.sqrt(np.maximum(0,b.coherence_squared_split.to_numpy()))
            Z={}
            for f in exp.FREQS:
                z=np.array([base.response(r.centers,r.duration_ns*1e-9,f) for r in b.itertuples()])
                A=1j*C[:,None]*z
                # Two common quadrature offsets as nuisance.
                A=A-np.sum(w[:,None]*A,axis=0)
                D=np.vstack([np.sqrt(w)[:,None]*A.real,np.sqrt(w)[:,None]*A.imag]);Z[f]=D
                eig=np.linalg.eigvalsh(D.T@D)
                rows.append(dict(zip(['readout','preparation','timing_kind','method'],key),pulse_budget=int(budget),frequency_hz=f,
                    metric='minimum_eigenvalue_per_shot',value=float(max(0,eig[0])),mean_duration_s=float(w@T),masks=len(b)))
                rows.append(dict(zip(['readout','preparation','timing_kind','method'],key),pulse_budget=int(budget),frequency_hz=f,
                    metric='minimum_eigenvalue_per_coherent_second',value=float(max(0,eig[0])/(w@T)),mean_duration_s=float(w@T),masks=len(b)))
            for f,g in [(16700.,20000.),(16700.,33400.),(33400.,100000.)]:
                A,B=Z[f],Z[g]
                sep=lambda x,y:np.linalg.svd(x-y@np.linalg.pinv(y)@x,compute_uv=False)[-1]**2
                rows.append(dict(zip(['readout','preparation','timing_kind','method'],key),pulse_budget=int(budget),frequency_hz=f,
                    alternative_hz=g,metric='worst_pair_separation_per_shot',value=float(min(sep(A,B),sep(B,A))),mean_duration_s=float(w@T),masks=len(b)))
    return pd.DataFrame(rows)

def plots(m,stage,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from utils import kplotlib as kpl
    kpl.init_kplotlib()
    for (tag,T,prep,P),a in m.groupby(['readout','duration_ns','preparation','pulse_count']):
        fig,ax=plt.subplots()
        if stage=='E4c':
            for method,b in a.groupby('method'):
                b=b.sort_values('amplitude_scale')
                ax.plot(100*(b.amplitude_scale-1),b.ensemble_coherence,'o-',label=method)
            ax.set_xlabel('Nominal IQ amplitude error (%)')
        elif stage=='E4a':
            for method,b in a.groupby('method'):
                b=b.assign(t1=b.centers.str.split(';').str[0].astype(float)/1000).sort_values('t1')
                ax.plot(b.t1,b.ensemble_coherence,'o-',label=method)
            ax.set_xlabel('First pi pulse center (us)')
        else:
            for (timing,method),b in a.groupby(['timing_kind','method']):
                x=b.pattern.to_numpy()+1 if timing=='randomized' else np.zeros(len(b))
                ax.plot(x,b.ensemble_coherence,'o',label=timing+' '+method)
            ax.set_xlabel('Timing mask (0 = periodic)')
        ax.set_ylabel('Ensemble coherence');ax.legend(fontsize=8);fig.tight_layout()
        for ext in ('pdf','png','svg'):fig.savefig(out/f'{tag}_{T}_{prep}_P{P}.{ext}',dpi=200,transparent=ext=='svg')
        plt.close(fig)

if __name__=='__main__':
    import sys
    reduce(sys.argv[1])
