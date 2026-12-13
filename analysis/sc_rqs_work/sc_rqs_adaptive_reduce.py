"""Offline reduction for variable-duration, variable-shot RQS checkpoint manifests.
Retains per-setting pulse geometry, counts, local/global reference contrast,
run-half noise and actual phase-specific shot counts. Does not control hardware.
"""
import argparse,json
from pathlib import Path
import numpy as np
from majorroutines.widefield.rqs_adaptive_two_pulse import canonical_hash,chunk_protocol

def read_raw(path):
    p=Path(path).with_suffix(".txt")
    if p.drive.upper()=="G:" and not p.is_file():p=Path(r"\\192.168.0.197\G").joinpath(*p.parts[1:])
    raw=json.loads(p.read_text(encoding="utf-8-sig"))
    with np.load(p.with_suffix(".npz"),allow_pickle=False) as a:raw["counts"]=a["counts"]
    return raw

def reduce_chunks(manifest,raws,min_reference=2.5):
    p=manifest["compiled_protocol"]
    if p["sha256"]!=canonical_hash(p):raise ValueError("Parent hash mismatch")
    n=len(p["steps"]);n_samples=len(p["samples"]);meta=None;seen=set();S=None;records=[]
    shots=np.zeros((2,n),int);refshots=np.zeros(2,int)
    for entry,raw in zip(manifest["files"],raws,strict=True):
        j=entry["chunk_index"];c=manifest["plan"][j];q=chunk_protocol(p,c)
        if j in seen or raw["rqs_adaptive_group_id"]!=manifest["group_id"] or raw["rqs_adaptive_chunk"]!=c or raw["rqs_correlation_protocol"]!=q:raise ValueError("Chunk identity mismatch")
        seen.add(j)
        ids=[(z["name"],tuple(z["coords"]["pixel"])) for z in raw["nv_list"]]
        if meta is None:
            meta=ids;N=len(ids);S=np.zeros((2,N,n));A=np.zeros((2,N));B=np.zeros_like(A);localS=np.zeros((2,N,n));localD=np.zeros((2,N,n))
        elif meta!=ids:raise ValueError("NV identity mismatch")
        counts=np.asarray(raw["counts"]);ix=np.asarray(c["phase_indices"]);valid=raw["rqs_valid_run_indices"]
        if counts.ndim!=5 or counts.shape[:2]!=(2,N) or counts.shape[3:]!=(len(ix),c["num_reps"]):raise ValueError("Invalid count shape")
        if len(set(valid))!=len(valid) or len(valid)!=entry["completed_runs"] or len(valid)!=raw["rqs_completed_runs"]:raise ValueError("Invalid run count")
        for k in valid:
            if sorted(raw["step_ind_master_list"][k])!=list(range(len(ix))) or not np.isfinite(counts[:,:,k]).all():raise ValueError("Invalid completed run")
        for half in (0,1):
            v=[k for k in valid if k%2==half]
            if not v:continue
            x=np.take(counts,v,axis=2).astype(float)
            s=x[0].sum(axis=(1,3));aa=x[1,:,:,:,::2].sum(axis=(1,2,3));bb=x[1,:,:,:,1::2].sum(axis=(1,2,3))
            num=x.shape[2]*x.shape[4];nr=num*len(ix)//2;d=(aa-bb)/nr
            S[half][:,ix]+=s;A[half]+=aa;B[half]+=bb;shots[half,ix]+=num;refshots[half]+=nr
            localS[half][:,ix]+=s;localD[half][:,ix]+=d[:,None]*num
            records.append(dict(chunk_index=j,half=half,shots_per_phase=num,contrast=d))
    if S is None or not np.all(refshots>0):raise ValueError("No completed data in both run halves")
    def corr(s,d,shot):
        mean=np.divide(s,shot[None,:],out=np.full_like(s,np.nan),where=shot[None,:]>0)
        z=np.divide(mean,d,out=np.full_like(mean,np.nan),where=d!=0)
        return np.stack([z[:,4*i:4*i+4]@np.array([1,-1,-1,1])/2 for i in range(n_samples)],axis=1)
    fullshots=shots.sum(0);D=(A+B*0).sum(0)/refshots.sum()-B.sum(0)/refshots.sum()
    halfD=(A-B)/refshots[:,None]
    G=corr(S.sum(0),D[:,None],fullshots)
    G_even=corr(S[0],halfD[0,:,None],shots[0]);G_odd=corr(S[1],halfD[1,:,None],shots[1])
    local=np.divide(localD.sum(0),fullshots[None,:],out=np.full_like(localD[0],np.nan),where=fullshots[None,:]>0)
    G_local=corr(localS.sum(0),local,fullshots)
    if not np.all(fullshots.reshape(n_samples,4)==fullshots.reshape(n_samples,4)[:,:1]):raise ValueError("Unequal phase cycle counts")
    sample_shots=fullshots[::4];assert sample_shots.tolist()==manifest["actual_shots_per_phase"]
    factor=np.sqrt(np.divide(800.,sample_shots,out=np.full(n_samples,np.inf),where=sample_shots>0))
    noise800=np.sqrt(np.nanmean((((G_even-G_odd)/2)/factor[None,:])**2,axis=1))
    selected=np.isfinite(G).all(1)&(D<=-min_reference)
    return dict(G=G,G_even=G_even,G_odd=G_odd,G_local_reference=G_local,contrast=D,selected=selected,noise800=noise800,shot_factor=factor,shots_by_sample=sample_shots,shots_by_phase=fullshots,nv_names=np.array([z[0] for z in meta]),duration_ns=np.array([p["masks"][z["r"]]["duration_ns"] for z in p["samples"]]),pulse_centers_ns=np.array([p["masks"][z["r"]]["pulse_centers_ns"] for z in p["samples"]]),lag_ns=np.array([z["lag_ns"] for z in p["samples"]]),chunk_contrast=np.array([z["contrast"] for z in records]))
def main():
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument("manifest");pa.add_argument("--output",required=True);a=pa.parse_args()
    m=json.loads(Path(a.manifest).read_text(encoding="utf-8-sig"));r=reduce_chunks(m,(read_raw(z["path"]) for z in m["files"]))
    output=Path(a.output)
    if output.exists():raise FileExistsError(output)
    np.savez_compressed(output,**r)
    print("Saved",output,"settings",len(r["shots_by_sample"]),"selected",int(r["selected"].sum()))
if __name__=="__main__":main()
