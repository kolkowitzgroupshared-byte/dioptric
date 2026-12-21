"""Compare frequency hypotheses on matched paired-block observations, offline."""
from pathlib import Path
import json,numpy as np,pandas as pd
from scipy.optimize import least_squares
from majorroutines.widefield.rqs_frequency_discrimination import hypotheses
from analysis.sc_rqs_work.sc_rqs_coherence_optimized_analysis import analyze_manifest,project

def fit(z,c,y,g,n,d,bound=8.):
    def pred(b):
        p=z@b
        return c*np.where(y,np.sin(p),np.cos(p)-1)
    def res(b):return np.r_[np.sqrt(n)*project(pred(b)-d,g,n),100*max(0,np.linalg.norm(b)-bound)]
    starts=[np.zeros(2)]+[r*np.array([np.cos(t),np.sin(t)]) for r in (1.,3.,5.,7.) for t in np.arange(8)*np.pi/4]
    f=min((least_squares(res,b,bounds=(-bound,bound),max_nfev=250) for b in starts),key=lambda f:f.cost)
    return f.x,pred(f.x)

def compare(manifest,*,out,observations=None):
    mf=json.loads(Path(manifest).read_text());g=mf['design']
    if len(mf['completed'])!=len(g['schedule'])*len(g['phases_deg']):raise ValueError('Incomplete run')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if observations is None:
        analyze_manifest(manifest,out=out/'reduction')
        observations=out/'reduction'/'paired_observations.csv'
    d=pd.read_csv(observations);hs=hypotheses(g)
    result=[];cv=[]
    for tag in ('raw','thresholded'):
        for phase in sorted(d.phase_deg.unique()):
            a=d[(d.readout==tag)&(d.phase_deg==phase)]
            mi=a.mask_index.to_numpy(int)
            if not np.array_equal(np.asarray(g['mask_indices'])[mi],a['mask'].to_numpy()):raise ValueError('Mask order mismatch')
            y=a.basis.to_numpy(bool);groups=pd.factorize(a.group)[0];n=a.n.to_numpy(float);c=a.coherence.to_numpy(float)
            obs=a.on.to_numpy()-a.off.to_numpy()
            # Re-estimate coherence scale from training OFF only for held-out comparison.
            t=np.array([float(k.split(';')[0])/1000 for k in g['mask_centers_ns']])
            from majorroutines.widefield.rqs_coherence_optimized import harmonics
            cal=pd.read_csv(g['calibration_path']);q=cal[cal.readout==tag]
            c0=np.maximum(harmonics(t)@np.linalg.lstsq(harmonics(q.t1_us),q.cal_X,rcond=None)[0],0)[mi]
            off=a.off.to_numpy()
            for freq,z0 in hs.items():
                z=np.asarray(z0)[mi];b,p=fit(z,c,y,groups,n,obs)
                rmse=np.sqrt(np.average(project(p-obs,groups,n)**2,weights=n))
                result.append(dict(applied_frequency_hz=g['frequency_hz'],hypothesis_hz=int(freq),readout=tag,programmed_phase_deg=phase,amplitude_nT=100*np.linalg.norm(b),phase_deg=np.degrees(np.arctan2(b[1],b[0])),rmse=rmse,boundary=np.linalg.norm(b)>=7.99))
                for h in (0,1):
                    train=a.block.to_numpy()%2!=h;test=~train;use=train&~y
                    ct=c0*np.average(off[use],weights=n[use])/np.average(c0[use],weights=n[use])
                    bt,_=fit(z[train],ct[train],y[train],pd.factorize(groups[train])[0],n[train],obs[train])
                    ph=z[test]@bt;pr=ct[test]*np.where(y[test],np.sin(ph),np.cos(ph)-1)
                    err=project(pr-obs[test],pd.factorize(groups[test])[0],n[test])
                    cv.append(dict(readout=tag,programmed_phase_deg=phase,hypothesis_hz=int(freq),holdout=h,rmse=np.sqrt(np.average(err**2,weights=n[test]))))
    pd.DataFrame(result).to_csv(out/'frequency_hypothesis_fits.csv',index=False)
    pd.DataFrame(cv).to_csv(out/'heldout_frequency_comparison.csv',index=False)
    print(pd.DataFrame(result).to_string(index=False));print(pd.DataFrame(cv).groupby(['readout','hypothesis_hz']).rmse.mean().to_string())
    return result,cv
