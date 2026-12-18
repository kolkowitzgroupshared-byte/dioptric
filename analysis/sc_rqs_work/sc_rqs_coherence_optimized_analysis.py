"""Offline manifest reduction for coherence-optimized RQS.
Fixed matched NV cohort and baseline reference weights; no instrument calls.
"""
from pathlib import Path
import json, hashlib, pickle
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from majorroutines.widefield import rqs_coherence_optimized as design
ROOT=design.DEFAULT_CALIBRATION.parent.parent
RAW=Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_master\rqs\2026_12")

def project(v,g,w):
    return v-np.bincount(g,weights=v*w)[g]/np.bincount(g,weights=w)[g]

def fit_blocks(z,c,y,g,d,n,*,bound=3.5):
    z,c,y,g,d,n=map(np.asarray,(z,c,y,g,d,n));y=y.astype(bool);g=g.astype(int)
    if not all(np.isfinite(v).all() for v in (z,c,d,n)) or np.any(n<=0):raise ValueError("Invalid contrast observations")
    def pred(b):
        p=z@b
        return c*np.where(y,np.sin(p),np.cos(p)-1)
    def res(b):return np.r_[np.sqrt(n)*project(pred(b)-d,g,n),100*max(0,np.linalg.norm(b)-bound)]
    starts=[np.zeros(2)]+[r*np.array([np.cos(a),np.sin(a)]) for r in (1.5,3.) for a in np.arange(8)*np.pi/4]
    fits=[least_squares(res,s,bounds=(-bound,bound),max_nfev=300) for s in starts]
    f=min(fits,key=lambda f:np.sum(f.fun**2));b=f.x
    J=f.jac[:-1];rank=np.linalg.matrix_rank(J);dof=len(d)-len(np.unique(g))-2
    covariance=np.linalg.pinv(J.T@J)*np.sum(f.fun[:-1]**2)/max(1,dof)
    A=np.linalg.norm(b);a=b/max(A,1e-12);p=np.array([-b[1],b[0]])/max(A*A,1e-12)
    return dict(coefficients_100nT=b.tolist(),amplitude_nT=float(A*100),phase_deg=float(np.degrees(np.arctan2(b[1],b[0]))),
        amplitude_se_nT=float(100*np.sqrt(max(0,a@covariance@a))),phase_se_deg=float(np.degrees(np.sqrt(max(0,p@covariance@p)))) if A>1e-8 else None,
        approximate_covariance_100nT2=covariance.tolist(),rank=int(rank),dof=int(dof),boundary=bool(A>=bound-.01)),pred(b)

def _cohort(tag):
    with np.load(ROOT/'2026_12_17_coherence_optimized_P1_P4'/(tag+'_fixed_cohort.npz')) as f:
        return f['coords'].copy(), f['thresholds'].copy(), f['weights'].copy()

def analyze_manifest(manifest,*,out=None,raw_root=RAW):
    manifest=Path(manifest);state=json.loads(manifest.read_text());g=state['design']
    if g['mode'] not in design.MODES:raise ValueError("Not a coherence-optimized run")
    expected=len(g['schedule'])*len(g['phases_deg'])
    if len(state['completed'])!=expected:raise ValueError("Run incomplete; wait for completed paired blocks")
    cal=Path(g['calibration_path'])
    if hashlib.sha256(cal.read_bytes()).hexdigest()!=g['calibration_sha256']:raise ValueError("Calibration changed; use exact saved snapshot")
    out=Path(out) if out else manifest.parent/'analysis';out.mkdir(exist_ok=True,parents=True)
    byid={r['row_id']:r for r in g['row_metadata']};idx={m:i for i,m in enumerate(g['mask_indices'])}
    z0=np.asarray(g['responses']);T=np.array([float(s.split(';')[0])/1000 for s in g['mask_centers_ns']]);caldata=pd.read_csv(cal)
    summaries=[];observations=[]
    for tag in ('raw','thresholded'):
        coords,thresholds,w=_cohort(tag);records=[]
        for key,pair in state['completed'].items():
            bi,pi=map(int,key.split(':'));block=g['schedule'][bi];rd={}
            for label in ('OFF','ON'):
                stamp=pair[label]['timestamp'];files=list(Path(raw_root).glob(stamp+'*.txt'))
                if len(files)!=1:raise ValueError(f"Raw file match count {len(files)}: {stamp}")
                f=files[0];meta=json.loads(f.read_text())
                if meta.get('acquisition_error') or not all(sorted(s)==list(range(meta['num_steps'])) for s in meta['step_ind_master_list']):raise ValueError(f"Incomplete {stamp}")
                if [r['name'] for r in meta['nv_list']]!=g['nv_names']:raise ValueError("NV order changed")
                pos=np.array([r['coords']['pixel'] for r in meta['nv_list']]);dist=np.linalg.norm(coords[:,None,:]-pos[None,:,:],axis=2);sel=dist.argmin(1)
                if np.max(dist.min(1))>=.2 or len(set(sel))!=len(sel):raise ValueError("Matched cohort missing or coordinates changed")
                with np.load(f.with_suffix('.npz')) as nf:a=nf['counts'][:,sel].astype(np.float32)
                if not np.isfinite(a).all():raise ValueError("Invalid counts")
                if tag=='thresholded':a=(a<thresholds[None,:,None,None,None]).astype(np.float32)
                sign=1 if tag=='raw' else -1;rows=[byid[k] for k in meta['row_ids']]
                if [r['row'] for r in rows]!=block['rows']:raise ValueError("Block row order mismatch")
                st=np.asarray(meta['steps']);ps=np.array([np.flatnonzero(st==2*i)[0] for i in range(len(rows))]);ms=np.array([np.flatnonzero(st==2*i+1)[0] for i in range(len(rows))])
                sg=np.array([r['decoder_sign'] if r['basis']=='Y' else 1 for r in rows])
                contrast=sign*(np.take(a[0],ms,axis=2).mean((1,3))-np.take(a[0],ps,axis=2).mean((1,3)))*sg[None,:]
                # Reference parity matches prior calibration analysis.
                rr=a[1];ref=sign*(rr[...,1::2].mean((1,2,3))-rr[...,0::2].mean((1,2,3)))
                if contrast.shape!=(len(sel),len(rows)):raise ValueError("Contrast shape mismatch")
                rd[label]=(contrast,ref)
            records.append((bi,pi,rows,rd))
        # Common normalization from OFF reference only, same fixed NV weights for all protocols.
        scale=np.average(np.stack([r[3]['OFF'][1] for r in records]),axis=0,weights=[len(r[2]) for r in records])
        if np.any(scale<=(2.5 if tag=='raw' else .03)):raise ValueError("Fixed cohort reference degraded; inspect rather than silently change cohort")
        model=caldata[caldata.readout==tag];coef=np.linalg.lstsq(design.harmonics(model.t1_us),model.cal_X,rcond=None)[0]
        c0=np.maximum(design.harmonics(T)@coef,0)
        for pi,phase in enumerate(g['phases_deg']):
            obs=[]
            for bi,p,rows,rd in records:
                if p!=pi:continue
                on=np.average(rd['ON'][0]/scale[:,None],axis=0,weights=w);off=np.average(rd['OFF'][0]/scale[:,None],axis=0,weights=w)
                for j,r in enumerate(rows):
                    mi=idx[r['sequence_index']];y=int(r['basis']=='Y')
                    obs.append(dict(block=bi,mask_index=mi,mask=r['sequence_index'],basis=y,on=on[j],off=off[j],group=2*bi+y,n=g['stride']))
            df=pd.DataFrame(obs);mi=df.mask_index.to_numpy();y=df.basis.to_numpy(bool)
            n=df.n.to_numpy();z=z0[mi];c=c0[mi];off=df.off.to_numpy();on=df.on.to_numpy()
            ratio=np.average(off[~y],weights=n[~y])/np.average(c[~y],weights=n[~y])
            if not np.isfinite(ratio) or ratio<=0:raise ValueError("Invalid same-run coherence normalization")
            c*=ratio;groups=pd.factorize(df.group)[0];fit,pred=fit_blocks(z,c,y,groups,on-off,n)
            df['predicted_difference']=pred;df['coherence']=c;df['readout']=tag;df['phase_deg']=phase;observations.append(df)
            summaries.append(dict(mode=g['mode'],readout=tag,programmed_phase_deg=phase,nvs=len(coords),coherence_scale=float(ratio),**fit))
    pd.concat(observations).to_csv(out/'paired_observations.csv',index=False);(out/'reconstruction.json').write_text(json.dumps(summaries,indent=2))
    pd.DataFrame(summaries).to_csv(out/'reconstruction.csv',index=False)
    return summaries

