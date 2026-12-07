"""Cross-seed validation: match physical NV identity, compare held-out rows and shared spectrum."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1"
import json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis.sc_rqs_work.sc_rqs_higher_moments import extract
from analysis.sc_rqs_work.sc_rqs_multimask_reconstruction import matrix
ROOT=Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_master")
OUT=ROOT.parent / "branch_sc_analysis" / "rqs_multimask_correlation" / "sc_rqs_seed92_analysis"/"2026_12"/"2026_12_05_seed92_c7e12de1a0a6"
prior=ROOT.parent / "branch_sc_analysis" / "rqs_multimask_correlation" / "sc_rqs_sample_noise_diagnostics"/"2026_12"/"2026_12_04-21_03_33"
src=[next((ROOT/"rqs_multimask_correlation"/"2026_12").glob("*"+i+"-manifest.json")) for i in ("8f37c947671b","c7e12de1a0a6")]
rs=[extract(s,2.5) for s in src]
zs=[np.load(prior/"original.npz"),np.load(OUT/"seed92.npz")]
ids=[[r["nv_ids"][i] for i in np.flatnonzero(r["selected"])] for r in rs]
common=sorted(set(ids[0])&set(ids[1]))
ix=[np.array([id.index(n) for n in common]) for id in ids]
G=[z["G"][j] for z,j in zip(zs,ix)]
E=[z["G_even"][j] for z,j in zip(zs,ix)]
O=[z["G_odd"][j] for z,j in zip(zs,ix)]
for r,z in zip(rs,zs):assert np.array_equal(np.flatnonzero(r["selected"]),z["nv_indices"])
p=[r["protocol"] for r in rs]
def rowkey(p,r):
    return (tuple(p["masks"][r["r"]]["pulse_centers_ns"]),tuple(p["masks"][r["s"]]["pulse_centers_ns"]),r["lag_ns"],p["duration_us"],p["pi_ns"],p["pi2_ns"])
keys=[[rowkey(q,k) for k in r["rows"]] for q,r in zip(p,rs)]
overlap=set(keys[0])&set(keys[1])
def cond(A):
    v=np.linalg.svd(A,compute_uv=False);return float(v[0]/v[-1])
def rms(x):return float(np.sqrt(np.mean(x*x)))
def fit(a,y,ridge=0):
    l=np.diff(np.eye(a.shape[1]),n=2,axis=0)
    Z=np.vstack([a,np.sqrt(.03)*l,np.sqrt(ridge)*np.eye(a.shape[1])])
    return nnls(Z,np.r_[y,np.zeros(len(l)+a.shape[1])],maxiter=2000)[0]
def corr(x,y):
    return float(np.corrcoef(x,y)[0,1]) if len(x)>1 and np.std(x)>0 and np.std(y)>0 else None
summary=dict(seeds=[q.get("design_seed") for q in p],common_nv_count=len(common),exact_shared_mask_delay_rows=len(overlap),unique_rows_across_seeds=len(set(keys[0]+keys[1])),same_mask_bank=p[0]["masks"]==p[1]["masks"],same_field_g=[q["field_g"] for q in p],grid_results=[])
if overlap:
    jj=[np.array([k.index(v) for v in sorted(overlap)]) for k in keys]
    x=G[0][:,jj[0]];y=G[1][:,jj[1]]
    summary["shared_rows_ensemble_pearson"]=corr(x.mean(0),y.mean(0))
    summary["shared_rows_ensemble_difference_rms"]=rms(x.mean(0)-y.mean(0))
    summary["shared_rows_individual_difference_rms"]=rms(x-y)
    summary["shared_rows_note"]="Exact tuple intersection only; repeated rows not independent design settings."
rng=np.random.default_rng(512)
folds=[(rng.permutation(128),rng.permutation(128)) for _ in range(6)]
spectra={}
for bins in (27,54):
    f=zs[0][f"f_{bins}"]; A=[matrix(q,r["rows"],f) for q,r in zip(p,rs)]
    for z,a in zip(zs,A):assert np.allclose(z[f"A_{bins}"],a)
    X=[a-a.mean(0) for a in A]
    row=dict(bins=bins,conditions=[cond(x) for x in X],combined_condition=cond(np.vstack(X)),cross_seed=[],combined_holdout=[])
    # Model learned from one seed; target offset calibrated on 16 independent target settings.
    # Remaining 112 rows are held out, testing physical shape independently of DC changes.
    for i,j in [(0,1),(1,0)]:
        for ridge in (0,1,10):
            errs=[];bases=[]
            for perms in folds:
                cal,te=perms[j][:16],perms[j][16:]
                for source_half,target_half in [(E,O),(O,E)]:
                    yy=source_half[i]; tt=target_half[j]
                    for mode in ("individual","ensemble"):
                        ys=yy if mode=="individual" else yy.mean(0,keepdims=True)
                        ts=tt if mode=="individual" else tt.mean(0,keepdims=True)
                        P=np.array([fit(X[i],y-y.mean(),ridge) for y in ys])
                        c=ts[:,cal].mean(1)-P@A[j][cal].mean(0)
                        pred=P@A[j][te].T+c[:,None]
                        err=np.sqrt(np.mean((pred-ts[:,te])**2,axis=1))
                        base=np.sqrt(np.mean((ts[:,cal].mean(1)[:,None]-ts[:,te])**2,axis=1))
                        errs.append((mode,err));bases.append((mode,base))
            row["cross_seed"].append(dict(train_seed=p[i]["design_seed"],test_seed=p[j]["design_seed"],ridge=ridge,individual_rmse=float(np.median(np.concatenate([e for m,e in errs if m=="individual"]))),individual_baseline=float(np.median(np.concatenate([e for m,e in bases if m=="individual"]))),ensemble_rmse=float(np.median(np.concatenate([e for m,e in errs if m=="ensemble"]))),ensemble_baseline=float(np.median(np.concatenate([e for m,e in bases if m=="ensemble"])))))
    # Compare single-design vs joint fit using identical held-out sets and independent run halves.
    for ridge in (0,1,10):
        errs=collections=None
        er={k:[] for k in ("single","joint","constant")}; ens={k:[] for k in er}
        for perms in folds:
            tr=[v[16:] for v in perms];te=[v[:16] for v in perms]
            for Y,T in [(E,O),(O,E)]:
                for mode in ("individual","ensemble"):
                    yy=[y if mode=="individual" else y.mean(0,keepdims=True) for y in Y]
                    tt=[t if mode=="individual" else t.mean(0,keepdims=True) for t in T]
                    ac=[a[t]-a[t].mean(0) for a,t in zip(A,tr)]
                    yc=[y[:,t]-y[:,t].mean(1,keepdims=True) for y,t in zip(yy,tr)]
                    pj=np.array([fit(np.vstack(ac),np.r_[y0,y1],ridge) for y0,y1 in zip(*yc)])
                    for i in range(2):
                        ps=np.array([fit(ac[i],y,ridge) for y in yc[i]])
                        base=yy[i][:,tr[i]].mean(1,keepdims=True)
                        ax=A[i][te[i]]-A[i][tr[i]].mean(0)
                        predictions=dict(single=ps@ax.T+base,joint=pj@ax.T+base,constant=np.broadcast_to(base,(len(base),16)))
                        store=er if mode=="individual" else ens
                        for name,pr in predictions.items():store[name].append(np.mean((pr-tt[i][:,te[i]])**2,axis=1))
        row["combined_holdout"].append(dict(ridge=ridge,individual={k:float(np.median(np.sqrt(np.mean(v,axis=0)))) for k,v in er.items()},ensemble={k:float(np.sqrt(np.mean(v))) for k,v in ens.items()}))
    s=[fit(x,g.mean(0)-g.mean(),0) for x,g in zip(X,G)]
    joint=fit(np.vstack(X),np.concatenate([g.mean(0)-g.mean() for g in G]),0)
    spectra[bins]=(f,s,joint)
    summary["grid_results"].append(row)
    print("GRID",bins,json.dumps(row),flush=True)
(OUT/"seed91_seed92_comparison.json").write_text(json.dumps(summary,indent=2))
fig,ax=plt.subplots(2,2,figsize=(12,8),layout="constrained")
for i,(bins,(f,s,j)) in enumerate(spectra.items()):
    for k in range(2):ax[i,0].plot(f/1000,s[k],".-",label=f"Seed {p[k]['design_seed']}")
    ax[i,0].plot(f/1000,j,".-",label="Joint")
    ax[i,0].axvline(p[0]["larmor_hz"]/1000,ls="--",color="gray")
    ax[i,0].set(xlabel="Frequency (kHz)",ylabel="Relative bin power",title=f"{bins} bins; exploratory ensemble fit")
    ax[i,0].legend()
    vals=summary["grid_results"][i]["combined_holdout"]
    for k in ("single","joint","constant"):ax[i,1].plot([v["ridge"] for v in vals],[v["individual"][k] for v in vals],"o-",label=k)
    ax[i,1].set(xlabel="Ridge penalty",ylabel="Independent-run held-out RMSE",title="Shared spectrum vs separate fits")
    ax[i,1].legend()
fig.savefig(OUT/"seed91_seed92_comparison.png",dpi=180)
print("SUMMARY",json.dumps({k:v for k,v in summary.items() if k!="grid_results"}),flush=True)
