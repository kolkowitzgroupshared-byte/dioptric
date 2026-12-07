"""Read-only RQS sample-count, shot-noise and forward-model diagnostics."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis.sc_rqs_work.sc_rqs_higher_moments import extract, read_raw
from analysis.sc_rqs_work.sc_rqs_multimask_reconstruction import matrix
ROOT=Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_master")
SOURCES=[("original","rqs_multimask_correlation","8f37c947671b"),("v1","rqs_optimized_correlation","48542030f9d4"),("two_pi_120","rqs_optimized_correlation","222c140b3b8a")]
from datetime import datetime
OUT=ROOT.parent / "branch_sc_analysis" / "rqs_multimask_correlation" / "sc_rqs_sample_noise_diagnostics"/"2026_12"/datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
OUT.mkdir(parents=True,exist_ok=False)
rng=np.random.default_rng(20261204)
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis=axis))
def median(x):return float(np.nanmedian(x))
def load(folder,ident):
    src=next((ROOT/folder/"2026_12").glob("*"+ident+"-manifest.json"))
    rr=extract(src,2.5)
    m=json.loads(src.read_text())
    assert m["complete"] and m["n_samples"]==128
    p=rr["protocol"]; ids=[int(row["sample_id"]) for row in rr["rows"]]
    N=len(rr["nv_ids"]); R=rr["completed_runs"]
    numer=np.empty((N,R,128)); ra=np.zeros((N,R)); rb=ra.copy(); nref=0
    for entry in m["files"]:
        raw=read_raw(src.parent/(entry["file_stem"]+".txt"))
        q=raw["rqs_correlation_protocol"]; c=np.asarray(raw["counts"],dtype=float)
        valid=[i for i,x in enumerate(raw["step_ind_master_list"]) if x is not None]
        assert len(valid)==R
        c=c[:,:,valid,:,:]
        ra+=c[1,:,:,:,::2].sum(axis=(2,3));rb+=c[1,:,:,:,1::2].sum(axis=(2,3))
        nref+=c.shape[3]*c.shape[4]//2
        for sid in entry["sample_ids"]:
            ix=[i for i,row in enumerate(q["steps"]) if row["sample_id"]==sid]
            w=np.array([q["steps"][i]["weight"] for i in ix])
            numer[:,:,ids.index(sid)]=(c[0,:,:,ix,:].mean(axis=-1).transpose(1,2,0)@w)/2
        del raw,c
    def get(ix):
        D=(ra[:,ix]-rb[:,ix]).mean(axis=1)/nref
        return numer[:,ix,:].mean(axis=1)/D[:,None]
    full=get(np.arange(R))
    assert np.allclose(full[rr["defined"]],rr["G"][rr["defined"]],atol=1e-9)
    sel=rr["selected"]; full=full[sel]
    print("LOADED",ident,"NVs",sel.sum(),"runs per setting",R,"T",p["duration_us"],"unique lags",len(set(r["lag_ns"] for r in rr["rows"])), "range us", [min(r["lag_ns"] for r in rr["rows"])/1000,max(r["lag_ns"] for r in rr["rows"])/1000],flush=True)
    return rr,full,lambda ix:get(ix)[sel],src
def fit(A,G,lam=.03):
    # Exact unconstrained intercept elimination; same second-difference penalty.
    mean=A.mean(0); X=A-mean
    L=np.diff(np.eye(A.shape[1]),n=2,axis=0)
    Z=np.vstack([X,np.sqrt(lam)*L])
    coef=np.array([nnls(Z,np.r_[g-g.mean(),np.zeros(len(L))],maxiter=1000)[0] for g in G])
    return coef,G.mean(1)-coef@mean
def predict(A,P,c):return P@A.T+c[:,None]
def metrics(A,G,train,test,Y):
    P,c=fit(A[train],G[:,train])
    pred=predict(A[test],P,c)
    err=rms(pred-Y[:,test],1)
    base=rms(G[:,train].mean(1)[:,None]-Y[:,test],1)
    return err,base,P
summary=[]
for label,folder,ident in SOURCES:
    rr,G,get,src=load(folder,ident)
    R=rr["completed_runs"]; even=np.arange(0,R,2); odd=np.arange(1,R,2)
    E,O=get(even),get(odd)
    sigma=rms((E-O)/2,1)
    sig_half=np.sqrt(np.maximum(0,np.mean((E-E.mean(1,keepdims=True))*(O-O.mean(1,keepdims=True)),axis=1)))
    row={"design":label,"source":str(src),"nv_count":len(G),"runs_per_setting":R,"shots_per_phase":int(rr["shots_per_setting"]),"duration_us":rr["protocol"]["duration_us"],"unique_lags":len(set(r["lag_ns"] for r in rr["rows"])),"lag_min_us":min(r["lag_ns"] for r in rr["rows"])/1000,"lag_max_us":max(r["lag_ns"] for r in rr["rows"])/1000,"noise_full":median(sigma),"reproducible_centered_rms":median(sig_half),"grids":[]}
    print("NOISE",label,row["noise_full"],"reproducible",row["reproducible_centered_rms"],flush=True)
    saved={"G":G,"G_even":E,"G_odd":O,"noise_full":sigma,"nv_indices":np.flatnonzero(rr["selected"])}
    # Four fixed random test folds of 16 rows; nested training sizes within each fold.
    perms=[rng.permutation(128) for _ in range(3)]
    for df in [16.4,8.2]:
        f=np.arange(df,450.001,df)*1000
        A=matrix(rr["protocol"],rr["rows"],f); X=A-A.mean(0)
        sv=np.linalg.svd(X,compute_uv=False)
        rec={"bins":len(f),"rank_centered":int(np.linalg.matrix_rank(X)),"condition_centered":float(sv[0]/sv[-1]),"min_singular":float(sv[-1]),"sample_cv":[],"shot_cv":[]}
        print("GRID",label,len(f),"condition",rec["condition_centered"],flush=True)
        for n in [32,64,96,112]:
            es=[];bs=[];ns=[]
            for perm in perms:
                tr,te=perm[16:16+n],perm[:16]
                e,b,_=metrics(A,G,tr,te,G)
                es.append(e);bs.append(b);ns.append(rms((E[:,te]-O[:,te])/2,1))
            e=np.array(es); b=np.array(bs); noise=np.array(ns)
            rec["sample_cv"].append({"n":n,"rmse":median(e),"baseline":median(b),"noise":median(noise),"median_mse_ratio":median(e**2/(b**2+1e-15)),"fraction_better":float(np.mean(e<b))})
        # Independent shot test, identical rows; trained on 10/25/50 even runs, evaluated on 50 odd runs.
        for n in [10,25,50]:
            T=get(even[:n])
            P,c=fit(A,T); pred=predict(A,P,c)
            e=rms(pred-O,1); b=rms(T.mean(1)[:,None]-O,1)
            rec["shot_cv"].append({"shots":2*n,"test_shots":len(odd)*2,"rmse":median(e),"baseline":median(b),"fraction_better":float(np.mean(e<b))})
        Pe,ce=fit(A,E);Po,co=fit(A,O);P,c=fit(A,G)
        diff=rms(predict(A,P,c)-G,1)
        rec.update({"full_fit_rmse":median(diff),"noise_half_difference":median(sigma),"split_peak_exact":float(np.mean(Pe.argmax(1)==Po.argmax(1))),"split_peak_within_16_4k":float(np.mean(abs(Pe.argmax(1)-Po.argmax(1))*df<=16.40001)),"split_spectral_l1":median(np.sum(abs(Pe-Po),axis=1)/(np.sum(Pe+Po,axis=1)+1e-12))})
        # Held-out ensemble tests: models with fixed sign, same folds. Ensemble mean is NOT per-NV validation.
        ens=[]
        for perm in perms:
            e,b,_=metrics(A,G.mean(0)[None,:],perm[16:],perm[:16],G.mean(0)[None,:])
            ens.append([float(e[0]),float(b[0])])
        rec["ensemble_cv_rmse"]=median(np.array(ens)[:,0]);rec["ensemble_cv_baseline"]=median(np.array(ens)[:,1])
        row["grids"].append(rec)
        saved.update({f"f_{len(f)}":f,f"A_{len(f)}":A,f"P_{len(f)}":P,f"P_even_{len(f)}":Pe,f"P_odd_{len(f)}":Po})
        print("RESULT",label,json.dumps(rec),flush=True)
    np.savez_compressed(OUT/(label+".npz"),**saved)
    summary.append(row)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
fig,axs=plt.subplots(len(summary),3,figsize=(13,3.7*len(summary)),squeeze=False,layout="constrained")
for row,ax in zip(summary,axs):
    for grid in row["grids"]:
        n=grid["bins"]; x=grid["sample_cv"]; y=grid["shot_cv"]
        ax[0].plot([v["n"] for v in x],[v["rmse"] for v in x],".-",label=str(n)+" bins")
        ax[0].plot([v["n"] for v in x],[v["baseline"] for v in x],"--",alpha=.5)
        ax[1].plot([v["shots"] for v in y],[v["rmse"] for v in y],".-",label=str(n)+" bins")
        ax[2].bar(str(n),grid["split_peak_within_16_4k"])
    ax[0].axhline(row["noise_full"],ls=":",color="gray",label="full-shot noise estimate")
    ax[0].set(xlabel="Training rows (16 held out)",ylabel="Median held-out G RMSE",title=row["design"])
    ax[1].set(xlabel="Training shots per phase",ylabel="Independent-run prediction RMSE")
    ax[2].set(xlabel="Frequency bins",ylabel="Split peak match within 16.4 kHz",ylim=(0,1))
    ax[0].legend(fontsize=8);ax[1].legend(fontsize=8)
fig.savefig(OUT/"diagnostics.png",dpi=200)
print("SAVED",str(OUT),flush=True)
