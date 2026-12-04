"""Two-pi-only RQS offline search. No acquisition or OPX.
Fixed T=6 us, self-pairs, 128 rows, pi/pi2=92/44 ns.
Compare saved original design, delay-only optimization (same 64 masks, two delays each),
and joint mask/delay optimization with 8/16/32 mask caps.
Fisher objective includes DC, common offset and hypothetical decoherence.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import json,csv
from pathlib import Path
import numpy as np
from analysis.sc_rqs_work import sc_rqs_mask_search as search

F=search.F; L=search.L; SC=search.SC; HOLD=search.HOLD
def original(path):
    from analysis.sc_rqs_work.sc_rqs_higher_moments import extract
    q=extract([path],min_reference=2.5)
    p=q["protocol"]; names=list(dict.fromkeys(row["r"] for row in q["rows"]))
    assert p["duration_us"]==6 and p["pi_ns"]==92 and p["pi2_ns"]==44
    assert all(row["r"]==row["s"] for row in q["rows"])
    masks=[(6.,tuple(np.array(p["masks"][k]["pulse_centers_ns"])/1000)) for k in names]
    assert all(len(c)==2 for T,c in masks)
    pairs=np.array([(names.index(row["r"]),int(round(row["lag_ns"]/1000-.2))) for row in q["rows"]])
    assert len(pairs)==128 and len(masks)==64
    return masks,pairs,q

def shortlist(old):
    # Use a deterministic dense grid and randomized legal sub-grid positions.
    rng=np.random.default_rng(37)
    grid=np.arange(.24,5.761,.04)
    a,b=np.meshgrid(grid,grid,indexing="ij");c=np.column_stack((a.ravel(),b.ravel()))
    c=c[c[:,1]-c[:,0]>=.30-1e-10]
    random=search.pool(6.,2)
    c=np.unique(np.round(np.vstack([c,random])/.004)*.004,axis=0)+.002
    # Actual centers follow nominal +2 ns hardware grid; keep conservative edge/gap margins.
    c=c[(c[:,0]>=.24)&(c[:,1]<=5.76+.002)&(c[:,1]-c[:,0]>=.30-1e-10)]
    h=search.power(6,c,F); candidates=[(6.,tuple(x)) for x in c];chosen=list(old);seen=set(chosen)
    for sc in SC:
        z=h*np.exp(-12/sc["t2"]-72*h[:,0,None]/sc["tstar"]**2)*(1-sc["loss"])**4
        for j in range(len(F)):
            top=np.argsort(z[:,j])[-150:][::-1];kept=[]
            for k in top:
                if any(np.linalg.norm(z[k]-z[i])<.055*max(np.linalg.norm(z[k]),np.linalg.norm(z[i]),1e-12) for i in kept):continue
                kept.append(k)
                if candidates[k] not in seen:chosen.append(candidates[k]);seen.add(candidates[k])
                if len(kept)==4:break
    print("Legal two-pulse candidates",len(c),"shortlist",len(chosen),flush=True)
    return chosen

def delay_only(masks,pairs,scale,seed=91):
    Z=np.array([search.tensor(masks,s) for s in SC]);D=Z.shape[-1];J=Z.shape[2]
    weights=1/np.array(scale)**2;weights/=weights.sum()
    info=np.tile(.003*np.eye(D),(len(SC),1,1))
    pairs=pairs.copy()
    used=np.zeros((len(masks),J),bool)
    for i,j in pairs:info+=np.einsum("si,sj->sij",Z[:,i,j],Z[:,i,j]);used[i,j]=True
    rng=np.random.default_rng(seed)
    for ep in range(12):
        changes=0
        for k in rng.permutation(len(pairs)):
            i,j=pairs[k];v=Z[:,i,j];info-=np.einsum("si,sj->sij",v,v);used[i,j]=False
            inv=np.linalg.inv(info);u=np.einsum("sri,sij->srj",Z[:,i],inv)
            gain=weights@(np.sum(u[:,:,1:]**2,-1)/(1+np.sum(u*Z[:,i],-1)))
            gain[used[i]]=-np.inf;new=int(np.argmax(gain));v=Z[:,i,new]
            info+=np.einsum("si,sj->sij",v,v);used[i,new]=True;pairs[k,1]=new;changes+=new!=j
        if changes==0:break
    return masks,pairs

def summarize(d):
    out={}
    for sc in SC+[HOLD]:
        X=search.rows(*d,sc)
        with_dc=search.metrics(X)
        no_dc=search.metrics(X[:,np.r_[0,2:len(F)+1]])
        out[sc["name"]]=dict(with_dc=with_dc,no_dc=no_dc,
           carbon_sigma=float(no_dc["sigma"][1]))
    return out

def recovery(d,seed=42):
    from scipy.optimize import nnls
    # same noise samples for every design at fixed budget. Synthetic, not actual NV covariance.
    rng=np.random.default_rng(seed);truths=[]
    for ids,powers in [([1],[.30]),([1,11],[.20,.22]),([1,20],[.20,.22]),([4,5,6,7,8],[.07]*5)]:
        p=np.zeros(27);p[ids]=powers;truths.append(p)
    noise=rng.normal(0,.035,(60,128))
    out={}
    for sc in [SC[0],HOLD]:
        X=search.rows(*d,sc)[:,2:];C=X-X.mean(0);pen=np.diff(np.eye(27),n=2,axis=0)
        M=np.vstack((C,np.sqrt(.03)*np.linalg.norm(X,2)*pen))
        rmse=[]
        for p in truths:
            Y=X@p+noise
            z=np.array([nnls(M,np.r_[y-y.mean(),np.zeros(len(pen))],maxiter=1000)[0] for y in Y])
            rmse.append(float(np.sqrt(np.mean((z-p)**2))))
        out[sc["name"]]=rmse
    return out

def main():
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest",type=Path);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    masks,pairs,q=original(args.manifest);base=(masks,pairs)
    initial=summarize(base);scale=[initial[s["name"]]["with_dc"]["rms"] for s in SC]
    designs={"original":base,"delay_only_64":delay_only(masks,pairs,scale)}
    pool=shortlist(masks)
    for cap in [8,16,32]:
        designs[f"joint_cap{cap}"]=search.optimize(pool,cap,scale)
        print("Finished joint cap",cap,"active",len(designs[f"joint_cap{cap}"][0]),flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    record={"manifest":str(args.manifest),"duration_us":6,"pi_ns":92,"pi2_ns":44,"n_pi":2,
            "samples":128,"scenarios":"same fixed-T assumptions as sc_rqs_mask_search; including DC optimization",
            "synthetic_noise_sd":.035,"designs":{}}
    for name,d in designs.items():
        m,p=d;assert len(p)==128 and len(set(map(tuple,p)))==128 and all(len(c)==2 for _,c in m)
        ev=summarize(d);rec=recovery(d)
        record["designs"][name]=dict(active_masks=len(m),metrics=ev,synthetic_rmse=rec,
            centers_ns=[[round(v*1000) for v in c] for _,c in m],pairs=p.tolist())
        print("RESULT",name,len(m),"noDC cond",round(ev["Ideal"]["no_dc"]["cond"],3),
            "noDC eta",[round(ev[s]["no_dc"]["rms"],3) for s in ["Ideal","Moderate","Harsh","Holdout"]],
            "DC eta",[round(ev[s]["with_dc"]["rms"],3) for s in ["Ideal","Moderate","Harsh","Holdout"]],
            "carbon",[round(ev[s]["carbon_sigma"],3) for s in ["Ideal","Holdout"]],
            "recovery",rec,flush=True)
        with open(args.output/f"{name}.csv","w",newline="") as fh:
            w=csv.writer(fh);w.writerow(["mask","center1_ns","center2_ns","lag_ns"])
            for i,j in p:w.writerow([i+1,*[round(v*1000) for v in m[i][1]],200+1000*j])
    (args.output/"results.json").write_text(json.dumps(record,indent=2))
    print("Saved",args.output,flush=True)
if __name__=="__main__":main()
