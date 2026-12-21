"""E1 post-QC analysis. Never modifies frozen acquisition/cohort files.
Primary exploratory full frozen cohort; matched OFF-QC sensitivity analysis.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from majorroutines.widefield import rqs_three_way_benchmark as exp
from analysis.sc_rqs_work.sc_rqs_three_way_benchmark_analysis import RAW

M=exp.root()/'runs/benchmark/20261218_3way_16k7_v1/manifest.json'
OUT=M.parent/'analysis_E1_review_v1'
METHODS=('Hahn','CPMG','RQS')
TAGS=('raw','thresholded')
MODELS=('constant','real','complex','paired_OFF_complex')
FREQS=(16700.,20000.)

def load(m,coords,thresholds,tag):
    state=json.loads(Path(m).read_text());g=state['design'];blocks=[];names=None
    assert len(state['completed'])==len(g['schedule'])
    for j,b in enumerate(g['schedule']):
        exp._check_timing(b)
        rows=pd.read_csv(Path(b['timing'])/'opx_ready_acquisition.csv').iloc[b['rows']]
        rd={}
        for label,v in state['completed'][str(j)].items():
            files=list(RAW.glob(v['timestamp']+'*.txt'));assert len(files)==1,files
            f=files[0];meta=json.loads(f.read_text())
            assert meta['plan_id']==b['plan_id'] and meta['row_ids']==rows.row_id.tolist() and meta['phase_locked'] and meta['phase_cycled']
            assert not meta.get('acquisition_error') and len(meta['step_ind_master_list'])==g['num_runs']
            assert all(sorted(s)==list(range(meta['num_steps'])) for s in meta['step_ind_master_list'])
            assert [r['name'] for r in meta['nv_list']]==g['nv_names']
            assert meta['tones']==([] if label=='OFF' else b['tones'])
            pos=np.array([r['coords']['pixel'] for r in meta['nv_list']]);dist=np.linalg.norm(coords[:,None,:]-pos[None,:,:],axis=2);sel=dist.argmin(1)
            assert dist.min(1).max()<.2 and len(set(sel))==len(sel)
            nn=[meta['nv_list'][i]['name'] for i in sel]
            assert names is None or names==nn
            names=nn
            with np.load(f.with_suffix('.npz')) as nf:a=nf['counts'][:,sel].astype(np.float32)
            assert np.isfinite(a).all() and a.shape[2:]==(g['num_runs'],meta['num_steps'],g['num_reps'])
            if tag=='thresholded':a=(a<thresholds[None,:,None,None,None]).astype(np.float32)
            sign=1 if tag=='raw' else -1
            steps=np.asarray(meta['steps']);ps=np.array([np.flatnonzero(steps==2*i)[0] for i in range(len(rows))]);ms=np.array([np.flatnonzero(steps==2*i+1)[0] for i in range(len(rows))])
            # retain every run and shot; contrast array NV,run,row,rep.
            contrast=sign*(np.take(a[0],ms,axis=2)-np.take(a[0],ps,axis=2))
            ref=sign*(a[1][...,1::2].mean((1,2,3))-a[1][...,0::2].mean((1,2,3)))
            rd[label]=(contrast,ref)
        blocks.append((b,rows,rd))
    scale=np.average(np.stack([x[2]['OFF'][1] for x in blocks]),axis=0,weights=[len(x[1]) for x in blocks])
    return blocks,scale,names

def reduce():
    OUT.mkdir(exist_ok=True)
    g=json.loads(M.read_text())['design'];cp=Path(g['calibration_csv']);cm=cp.parent.parent/'manifest.json'
    assert exp.digest(cp)==g['calibration_sha256']
    obs=[];qc=[];arrays={}
    for tag in TAGS:
        p=cp.parent/(tag+'_fixed_cohort.npz');assert exp.digest(p)==g['cohort_sha256'][tag]
        with np.load(p) as nf:coords,thresholds,weights=(nf[k].copy() for k in ('coords','thresholds','weights'))
        bb,bs,names=load(M,coords,thresholds,tag);cb,cs,cnames=load(cm,coords,thresholds,tag);assert names==cnames
        keep=np.isfinite(bs)&(bs>(2.5 if tag=='raw' else .03))
        assert np.all(bs>0) and np.all(cs>0)
        for i,n in enumerate(names):qc.append(dict(readout=tag,nv_name=n,cal_ref=cs[i],benchmark_ref=bs[i],passes=bool(keep[i])))
        for cohort,kp in [('frozen',np.ones(len(names),bool)),('off_qc_sensitivity',keep)]:
            if cohort!='frozen' and np.all(keep):continue
            w=weights[kp];cals={}
            for b,rows,rd in cb:
                v=np.average(rd['OFF'][0][kp].mean((1,3))/cs[kp,None],axis=0,weights=w)
                for k in sorted(set(rows.sequence_index)):
                    ix=np.flatnonzero(rows.sequence_index.to_numpy()==k)
                    cals[b['duration_ns'],int(k)]=v[ix]
            for j,(b,rows,rd) in enumerate(bb):
                for method,k in b['method_masks'].items():
                    ix=np.flatnonzero(rows.sequence_index.to_numpy()==k);assert rows.iloc[ix].basis.tolist()==['X','Y']
                    m=b['masks'][k];cal=cals[b['duration_ns'],k]
                    vals={}
                    for label in ('OFF','ON'):
                        a=rd[label][0][kp][:,:,ix,:]/bs[kp,None,None,None]
                        # aggregate NVs with identical fixed weights; preserve run,rep.
                        v=np.average(a,axis=0,weights=w).transpose(0,2,1)
                        vals[label]=v
                        arrays[f'{tag}_{cohort}_{method}_{b["duration_ns"]}_{label}']=v
                    off,on=(vals[l].mean((0,1)) for l in ('OFF','ON'))
                    obs.append(dict(readout=tag,cohort=cohort,nvs=int(kp.sum()),method=method,duration_ns=b['duration_ns'],mask=k,centers=';'.join(map(str,m['pulse_centers_ns'])),cal_X=cal[0],cal_Y=cal[1],off_X=off[0],off_Y=off[1],on_X=on[0],on_Y=on[1],block=j))
        print(tag,'frozen',len(names),'QC passes',int(keep.sum()),'failed',[n for n,v in zip(names,keep) if not v],flush=True)
    pd.DataFrame(qc).to_csv(OUT/'reference_qc_all.csv',index=False)
    d=pd.DataFrame(obs);d.to_csv(OUT/'contrasts.csv',index=False)
    np.savez_compressed(OUT/'run_rep_contrasts.npz',**arrays)
    return d

def response(a,f):return np.array([exp.response(r.centers,r.duration_ns*1e-9,f) for r in a.itertuples()])

def coherence(model,cal,off,train):
    if model=='constant':return np.full(len(cal),max(1e-8,off[train].real.mean()),complex)
    if model=='paired_OFF_complex':return off.copy()
    c=np.maximum(cal.real,0).astype(complex) if model=='real' else cal.copy()
    # Fit one nonnegative real calibration scale from independent OFF,
    # never use RF-ON data. Holdout excludes target duration in scale.
    scale=max(0.,float(np.vdot(c[train],off[train]).real/max(1e-15,np.vdot(c[train],c[train]).real)))
    if model=='real':
        scale=max(0.,float(off[train].real.sum()/max(1e-15,c[train].real.sum())))
    return c*scale

def fit(z,c,d,train=None,bound=8.,fast=False):
    if train is None:train=np.ones(len(c),bool)
    zz,cc,dd=z[train],c[train],d[train]
    def pred(b):return cc*np.expm1(1j*(zz@b))
    def res(b):
        e=pred(b)-dd;e-=e.mean()
        return np.r_[e.real,e.imag,100*max(0,np.linalg.norm(b)-bound)]
    def jac(b):
        q=(1j*cc*np.exp(1j*(zz@b)))[:,None]*zz;q-=q.mean(0)
        r=np.linalg.norm(b)
        return np.vstack([q.real,q.imag,100*b/r if r>bound else np.zeros(2)])
    starts=[np.zeros(2)]+[r*np.array([np.cos(t),np.sin(t)]) for r in ((2.5,6.) if fast else (1.,3.,5.,7.)) for t in np.arange(8)*np.pi/4]
    opt=min((least_squares(res,b,jac=jac,bounds=(-bound,bound),max_nfev=120) for b in starts),key=lambda x:x.cost)
    b=opt.x;p=c*np.expm1(1j*(z@b));offset=(d[train]-p[train]).mean()
    return b,p+offset

def analysis(d):
    fits=[];cvs=[];predictions=[]
    for key,a in d.groupby(['readout','cohort','method']):
        a=a.sort_values('duration_ns');cal=a.cal_X.to_numpy()+1j*a.cal_Y.to_numpy();off=a.off_X.to_numpy()+1j*a.off_Y.to_numpy();on=a.on_X.to_numpy()+1j*a.on_Y.to_numpy();delta=on-off
        for model in MODELS:
            for f in FREQS:
                z=response(a,f);train=np.ones(len(a),bool);c=coherence(model,cal,off,train)
                b,p=fit(z,c,delta)
                err=p-delta;rss=np.sum(abs(err)**2)
                fits.append(dict(zip(['readout','cohort','method'],key),model=model,freq_hz=f,nvs=int(a.nvs.iloc[0]),amplitude_nT=100*np.linalg.norm(b),phase_deg=np.degrees(np.arctan2(b[1],b[0])),rmse=np.sqrt(rss/(2*len(a))),rss=rss,boundary=np.linalg.norm(b)>=7.99))
                for T,dd,pp,cc in zip(a.duration_ns,delta,p,c):
                    predictions.append(dict(zip(['readout','cohort','method'],key),model=model,freq_hz=f,duration_ns=T,dX=dd.real,dY=dd.imag,fit_X=pp.real,fit_Y=pp.imag,model_coh_X=cc.real,model_coh_Y=cc.imag))
                for i in range(len(a)):
                    train=np.arange(len(a))!=i;c=coherence(model,cal,off,train);bt,pt=fit(z,c,delta,train)
                    cvs.append(dict(zip(['readout','cohort','method'],key),model=model,freq_hz=f,duration_ns=int(a.duration_ns.iloc[i]),sqerr=abs(pt[i]-delta[i])**2/2))
        print('fits completed',key,flush=True)
    r=pd.DataFrame(fits);v=pd.DataFrame(cvs);p=pd.DataFrame(predictions)
    r.to_csv(OUT/'hypothesis_fits.csv',index=False);v.to_csv(OUT/'heldout_duration_scores.csv',index=False);p.to_csv(OUT/'predictions.csv',index=False)
    cv=v.groupby(['readout','cohort','method','model','freq_hz'],as_index=False).sqerr.mean();cv['cv_rmse']=np.sqrt(cv.sqerr)
    res=r.merge(cv.drop(columns='sqerr'),on=['readout','cohort','method','model','freq_hz'])
    res.to_csv(OUT/'fit_and_cv_summary.csv',index=False)
    print(res.to_string(index=False),flush=True)
    return res

if __name__=='__main__':analysis(reduce())
