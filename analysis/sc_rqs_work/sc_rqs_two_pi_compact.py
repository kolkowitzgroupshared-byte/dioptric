"""Compact two-pi RQS search at reduced sample budget.
Offline; no OPX. Same 6 us block, 92/44 ns pulses, 0.2--60.2 us lag grid.
Minimize scenario-normalized Fisher variance, prioritizing individual-NV broadband
and carbon precision. Evaluate the same nonzero grid as actual reconstruction;
also test with DC added as an unknown. Holdout is never used in optimization.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[k]="1"
import csv,json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from analysis.sc_rqs_work import sc_rqs_two_pi_search as prev
from analysis.sc_rqs_work import sc_rqs_mask_search as s

def design_from_record(v):
    return [(6.,tuple(np.array(c)/1000)) for c in v["centers_ns"]],np.asarray(v["pairs"],int)

def tensor(masks,sc,dc=False):
    x=s.tensor(masks,sc)
    return x if dc else x[...,np.r_[0,2:x.shape[-1]]]

def assess(d):
    m,p=d; ans={}
    for sc in s.SC+[s.HOLD]:
        x=tensor(m,sc);x=x[p[:,0],p[:,1]]
        a=s.metrics(x)
        b=s.metrics(s.rows(m,p,sc))
        ans[sc["name"]]=dict(no_dc=a,with_dc=b,carbon_sigma=float(a["sigma"][1]))
    return ans

def weights(base,alpha,dc=False):
    # Weighted trace of coefficient covariance relative to baseline. The
    # carbon term is an additional objective, not an assumed ensemble average.
    w=[]
    for sc in s.SC:
        a=base[sc["name"]]["with_dc" if dc else "no_dc"]
        n=len(a["sigma"]);v=np.ones(n)/(n*a["rms"]**2)
        j=2 if dc else 1
        v[j]+=alpha/a["sigma"][j]**2
        w.append(v)
    return np.array(w)

def select_banks(X,w,caps):
    S,K,J,D=X.shape
    B=np.einsum("skli,sklj->skij",X,X)/J
    info=np.tile(.003*np.eye(D),(S,1,1));chosen=[];banks={}
    for k in range(max(caps)):
        inv=np.linalg.inv(info);W=(inv[:,:,1:]*w[:,None,:])@inv[:,1:,:]
        score=np.einsum("skij,sji->k",B,W);score[chosen]=-np.inf
        if chosen:
            z=X[0,:,:,1:].reshape(K,-1);norm=np.linalg.norm(z,axis=1)
            for i in chosen:score[np.linalg.norm(z-z[i],axis=1)/np.maximum(norm,norm[i])<.025]=-np.inf
        top=np.argsort(score)[-48:];top=top[np.isfinite(score[top])]
        if not len(top):break
        cand=np.linalg.inv(info[:,None]+B[:,top])
        obj=np.einsum("ski,si->k",np.diagonal(cand[:,:,1:,1:],axis1=-2,axis2=-1),w)
        i=int(top[np.argmin(obj)]);chosen.append(i);info+=B[:,i]
        if len(chosen) in caps:banks[len(chosen)]=chosen.copy()
    return banks

def allocate(X,bank,n,w,seed=91):
    S,K,J,D=X.shape;Z=X[:,bank].reshape(S,-1,D);R=Z.shape[1]
    if n>R:raise ValueError("Not enough unique rows")
    info=np.tile(.003*np.eye(D),(S,1,1));used=np.zeros(R,bool);picks=[];rng=np.random.default_rng(seed)
    def gain():
        inv=np.linalg.inv(info);u=np.einsum("sri,sij->srj",Z,inv)
        return np.sum(np.sum(u[:,:,1:]**2*w[:,None,:],axis=-1)/(1+np.sum(u*Z,axis=-1)),axis=0)
    for step in range(n):
        g=gain();g[used]=-np.inf;i=int(np.argmax(g));picks.append(i);used[i]=True
        info+=np.einsum("si,sj->sij",Z[:,i],Z[:,i])
    for _ in range(8):
        changes=0
        for k in rng.permutation(n):
            i=picks[k];info-=np.einsum("si,sj->sij",Z[:,i],Z[:,i]);used[i]=False
            g=gain();g[used]=-np.inf;j=int(np.argmax(g));picks[k]=j;used[j]=True
            info+=np.einsum("si,sj->sij",Z[:,j],Z[:,j]);changes+=i!=j
        if not changes:break
    p=np.array([(i//J,i%J) for i in picks]);active=np.unique(p[:,0]);remap={v:i for i,v in enumerate(active)}
    p[:,0]=[remap[i] for i in p[:,0]];p=p[np.lexsort((p[:,1],p[:,0]))]
    return [bank[i] for i in active],p

def sim(d,noise_sd=.285,seed=112,trials=160):
    # Independent Gaussian row noise at measured typical full-data NV scale.
    # Fixed nonnegative D2-regularized model and 27 bins; no DC in truth.
    # "Matched" uses the assumed attenuation model in both generation and inversion;
    # "mismatch" deliberately reconstructs holdout data with ideal model.
    rng=np.random.default_rng(seed);m,p=d;n=len(p)
    truth=[];freqs=[1,3,7,11,20,22]  # 32.8,65.6,131.2,196.8,344.4,377.2 kHz
    for j in freqs:
        z=np.zeros(27);z[j]=.5;truth.append(z)
    z=np.zeros(27);z[[1,11,20]]=[.3,.5,.4];truth.append(z)
    z=np.zeros(27);z[4:9]=.1;truth.append(z)
    L=np.diff(np.eye(27),n=2,axis=0);out={}
    for mode,sc,fit_sc in [("ideal",s.SC[0],s.SC[0]),("holdout_matched",s.HOLD,s.HOLD),("holdout_mismatch",s.HOLD,s.SC[0])]:
        x=tensor(m,sc)[p[:,0],p[:,1],1:];a=tensor(m,fit_sc)[p[:,0],p[:,1],1:]
        C=a-a.mean(0);X=np.vstack((C,np.sqrt(.03)*np.linalg.norm(a,2)*L))
        errors=[];peaks=[];carbon=[]
        for k,z in enumerate(truth):
            y=x@z+rng.normal(0,noise_sd,(trials,n))
            zz=np.array([nnls(X,np.r_[v-v.mean(),np.zeros(len(L))],maxiter=2000)[0] for v in y])
            errors.append(float(np.sqrt(np.mean((zz-z)**2))))
            if k<len(freqs):peaks.append(float(np.mean(np.abs(np.argmax(zz,axis=1)-freqs[k])<=1)))
        out[mode]=dict(rmse=float(np.mean(errors)),rmse_per_spectrum=errors,
                       single_line_within_one_bin=float(np.mean(peaks)),per_frequency=peaks)
    return out

def export(out,name,d,v):
    m,p=d;c=np.array([[round(z*1000) for z in x] for _,x in m],int)
    gaps=np.c_[c[:,0]-46,c[:,1]-c[:,0]-92,6000-c[:,1]-46]
    assert np.all(gaps%4==0)
    for correction in ([11,27,35],[27,27,35]):assert np.min(gaps//4-np.array(correction))>=4
    assert len(set(map(tuple,p)))==len(p)
    with (out/(name+".csv")).open("w",newline="") as fh:
        w=csv.writer(fh);w.writerow(["mask","center1_ns","center2_ns","lag_ns"])
        for i,j in p:w.writerow([i+1,*c[i],200+1000*j])
    v.update(centers_ns=c.tolist(),pairs=p.tolist(),active_masks=len(m),samples=len(p))

def main():
    import argparse
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("previous",type=Path);ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    old=json.loads(args.previous.read_text());baseline=design_from_record(old["designs"]["original"]);base=assess(baseline)
    pool=prev.shortlist(baseline[0])
    # Include frozen earlier two-pulse solutions as starting candidates.
    for v in old["designs"].values():
        for m in design_from_record(v)[0]:
            if m not in pool:pool.append(m)
    records={};designs={"original":baseline};caps=[2,3,4,6,8]
    for dc,alpha in [(False,.0),(False,.35),(False,1.),(True,.35)]:
        X=np.array([tensor(pool,sc,dc) for sc in s.SC]);w=weights(base,alpha,dc)
        banks=select_banks(X,w,caps)
        for cap,bank in banks.items():
            for n in (48,64,80,96,128):
                if n>len(bank)*X.shape[2]:continue
                ib,p=allocate(X,bank,n,w);d=([pool[i] for i in ib],p)
                try:ev=assess(d)
                except ValueError:continue
                name=f"{'dc' if dc else 'ac'}_a{alpha:g}_m{cap}_n{n}"
                ratios={sc:dict(broad=ev[sc]["no_dc"]["rms"]/base[sc]["no_dc"]["rms"],
                                 carbon=ev[sc]["carbon_sigma"]/base[sc]["carbon_sigma"]) for sc in base}
                # Select by training scenarios only. Holdout is reported separately.
                score=max(max(v.values()) for k,v in ratios.items() if k!="Holdout")
                records[name]=dict(metrics=ev,ratios=ratios,train_max_ratio=score,active_masks=len(d[0]),samples=n,dc_objective=dc,carbon_weight=alpha)
                designs[name]=d
        print("Finished",dc,alpha,flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    # Report best by training minimax at each budget and mask cap, plus a
    # compact design minimizing masks at fixed 128 samples.
    best=[]
    for n in (48,64,80,96,128):
        eligible=[k for k,v in records.items() if v["samples"]==n]
        k=min(eligible,key=lambda k:records[k]["train_max_ratio"]);best.append(k)
        v=records[k];print("BEST",k,"masks",v["active_masks"],"train max",round(v["train_max_ratio"],3),
           "ratios",[(sc,round(x["broad"],3),round(x["carbon"],3)) for sc,x in v["ratios"].items()],flush=True)
    for cap in caps:
        eligible=[k for k,v in records.items() if v["samples"]==128 and v["active_masks"]<=cap]
        if eligible:
            k=min(eligible,key=lambda k:records[k]["train_max_ratio"]);best.append(k)
            v=records[k];print("FIXED128",k,"masks",v["active_masks"],"train max",round(v["train_max_ratio"],3),
               "holdout",v["ratios"]["Holdout"],flush=True)
    best=list(dict.fromkeys(best))
    all_records={"original":dict(metrics=base,ratios={sc:dict(broad=1.,carbon=1.) for sc in base},train_max_ratio=1.),**records}
    for k in ["original",*best]:
        v=all_records[k];d=designs[k];v["simulation"]=sim(d);export(args.output,k,d,v)
        print("SIM",k, {mode:(round(q["rmse"],4),round(q["single_line_within_one_bin"],3)) for mode,q in v["simulation"].items()},flush=True)
    # Export all candidate geometry in JSON so later selection is reproducible.
    for k,v in records.items():
        if "pairs" not in v:
            m,p=designs[k];v.update(centers_ns=[[round(z*1000) for z in x] for _,x in m],pairs=p.tolist())
    (args.output/"compact_results.json").write_text(json.dumps(dict(baseline=str(args.previous),noise_sd=.285,selected=best,designs=all_records),indent=2))
    print("Saved",args.output,flush=True)
if __name__=="__main__":main()
