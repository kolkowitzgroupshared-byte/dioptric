"""Shared count pooling for sparse multi-mask and higher-order RQS.
Use raw shot counts, preserve signed contrast, no clipping.
Higher-order output is a phase-cycled moment, NOT automatically a cumulant.
"""
import json
from pathlib import Path
import numpy as np
from majorroutines.widefield.rqs_multimask_correlation import digest

def read_raw(source):
    if isinstance(source,dict):return source
    path=Path(source)
    if path.suffix==".txt" and path.is_file():
        raw=json.loads(path.read_text(encoding="utf-8"))
        with np.load(path.with_suffix(".npz")) as z:raw["counts"]=z["counts"]
        return raw
    from utils import data_manager as dm
    return dm.get_raw_data(file_stem=str(source),load_npz=True)

def field(raw):
    for key in ("rqs_high_order_protocol","rqs_correlation_protocol"):
        if key in raw:return key,raw[key]
    raise ValueError("Not an RQS correlation file")

def _expand_sources(sources):
    """Expand local JSON manifests, or accept raw file stems/paths/dicts."""
    if isinstance(sources,(str,Path,dict)):sources=[sources]
    if not sources:raise ValueError("No sources")
    expanded=[]
    for source in sources:
        if isinstance(source,dict) and source.get("schema")=="rqs_multimask_batch_manifest_v1":
            manifest=source
            folder=None
        elif not isinstance(source,dict) and Path(source).suffix.lower()==".json":
            path=Path(source)
            manifest=json.loads(path.read_text(encoding="utf-8"));folder=path.parent
            if manifest.get("schema")!="rqs_multimask_batch_manifest_v1":
                raise ValueError("Unknown manifest schema")
        else:
            expanded.append((source,None))
            continue
        if not manifest.get("complete"):
            print("WARNING: batch manifest is incomplete; full-design coverage will be checked.")
        for entry in manifest["files"]:
            path=Path(entry["path"])
            local=folder/(entry["file_stem"]+".txt") if folder is not None else path
            source=local if local.is_file() else (path if path.is_file() else entry["file_stem"])
            expanded.append((source,(manifest["group_id"],int(entry["batch_index"]),manifest["parent_sha256"],entry["protocol_sha256"])))
    if not expanded:raise ValueError("No acquired batch files")
    return expanded

def extract(sources,min_reference=2.5,polarity="auto"):
    """Combine identical protocols or validated partitions of one full design.
    Pool signed references across all completed shots, as in unbatched analysis.
    Every global phase setting must have completed measurements; otherwise fail.
    Unequal shot counts are reported rather than silently assuming equal repeats.
    """
    from majorroutines.widefield.rqs_multimask_correlation import split_design
    if min_reference<0 or polarity not in ("auto","any","negative","positive"):raise ValueError("Invalid reference selection")
    S=A=B=None;shots=None;run_counts=None;ref_shots=0;meta=None;p=None;seen=set();seen_batches=set()
    batch_records=[];batched=False
    for source,expected in _expand_sources(sources):
        if not isinstance(source,dict):
            path=Path(source)
            tag=path.stem.lower() if path.suffix.lower()==".txt" else path.name.lower()
            if tag in seen:raise ValueError("Duplicate source: "+tag)
            seen.add(tag)
        raw=read_raw(source);key,q=field(raw)
        if q.get("sha256")!=digest(q):raise ValueError("Protocol hash mismatch")
        batch=raw.get("rqs_multimask_batch")
        if batch is not None:
            batched=True
            parent=batch["parent_protocol"]
            if parent.get("sha256")!=digest(parent):raise ValueError("Parent protocol hash mismatch")
            index=int(batch["batch_index"]);group=str(batch["group_id"])
            if (group,index) in seen_batches:raise ValueError("Duplicate batch identity")
            seen_batches.add((group,index))
            partitions=split_design(parent,int(batch["batch_size"]))
            if int(batch["num_batches"])!=len(partitions) or not 0<=index<len(partitions):
                raise ValueError("Batch count/index mismatch")
            if q["sha256"]!=partitions[index]["sha256"]:
                raise ValueError("Batch is not the exact saved parent partition")
            ix=np.asarray(q["global_step_indices"],dtype=int)
            if expected is not None and expected!=(group,index,parent["sha256"],q["sha256"]):
                raise ValueError("Manifest does not match batch file")
        else:
            if expected is not None or "parent_sha256" in q:
                raise ValueError("Missing batch provenance")
            parent=q;ix=np.arange(len(q["steps"]))
        nvs=raw["nv_list"]
        def identity(n):
            if isinstance(n,dict):return (n["name"],n["coords"]["pixel"])
            return (n.name,n.coords["pixel"])
        ids=[(n,tuple(x)) for n,x in map(identity,nvs)]
        if p is None:
            p=parent;meta=ids
            S=np.zeros((len(ids),len(p["steps"])),float)
            A=np.zeros(len(ids),float);B=np.zeros(len(ids),float)
            shots=np.zeros(len(p["steps"]),np.int64);run_counts=np.zeros_like(shots)
        elif digest(parent)!=digest(p) or ids!=meta:raise ValueError("Parent protocol or NV identity mismatch")
        c=np.asarray(raw["counts"])
        if c.ndim!=5 or c.shape[0]!=2 or c.shape[1]!=len(ids) or c.shape[3]!=len(q["steps"]) or c.shape[4]<2 or c.shape[4]%2:
            raise ValueError("Expected [signal/reference,NV,run,step,even rep]")
        completed=[]
        for j,order in enumerate(raw["step_ind_master_list"]):
            if order is None:continue
            if j>=c.shape[2] or sorted(order)!=list(range(c.shape[3])):raise ValueError("Invalid completed run permutation")
            completed.append(j)
        local_a=np.zeros(len(ids));local_b=np.zeros(len(ids));local_ref=0
        for k in range(0,len(completed),16):
            x=np.take(c,completed[k:k+16],axis=2).astype(np.float64)
            if not np.isfinite(x).all():raise ValueError("Nonfinite completed counts")
            s=x[0].sum(axis=(1,3));a=x[1,:,:,:,::2].sum(axis=(1,2,3));b=x[1,:,:,:,1::2].sum(axis=(1,2,3))
            S[:,ix]+=s;A+=a;B+=b;local_a+=a;local_b+=b
            n=x.shape[2]*x.shape[4];r=n*x.shape[3]//2
            shots[ix]+=n;run_counts[ix]+=x.shape[2];ref_shots+=r;local_ref+=r
        if batch is not None:
            batch_records.append(dict(group_id=group,batch_index=index,completed_runs=len(completed),
                global_sample_ids=q["global_sample_ids"],reference_shots_per_state=local_ref,
                contrast=(local_a-local_b)/local_ref if local_ref else np.full(len(ids),np.nan)))
        del c,raw
    if not ref_shots:raise ValueError("No completed runs")
    if np.any(shots==0):
        missing=np.flatnonzero(shots==0).tolist()
        raise ValueError(f"Missing {len(missing)} global phase settings: {missing[:16]} ... supply remaining batch files")
    if np.ptp(shots):
        print(f"WARNING: unequal shots per phase setting ({shots.min()} to {shots.max()}); inversion is currently unweighted across settings.")
    S/=shots[None,:];A/=ref_shots;B/=ref_shots;D=A-B
    M=np.divide(2*S-A[:,None]-B[:,None],D[:,None],
        out=np.full_like(S,np.nan),where=D[:,None]!=0)
    samples={}
    for i,row in enumerate(p["steps"]):
        if "sample_id" in row:j=int(row["sample_id"])
        else:j=(row["r"],row["s"],row["lag_ns"])
        samples.setdefault(j,[]).append(i)
    G=[];rows=[];sample_shots=[]
    for ix in samples.values():
        rr=[p["steps"][i] for i in ix];order=p.get("order",2)
        signs=[tuple(r["signs"]) if "signs" in r else (r["a"],r["b"]) for r in rr]
        expected=4**(order-1)
        if len(ix)!=expected or len(set(signs))!=expected:raise ValueError("Incomplete phase cycle")
        w=np.array([r["weight"] for r in rr])
        if np.any(abs(w)!=1) or w.sum()!=0:raise ValueError("Invalid weights")
        G.append(M[:,ix]@w/expected);rows.append(rr[0]);sample_shots.append(int(min(shots[ix])))
    G=np.array(G).T
    defined=np.isfinite(G).all(axis=1)
    selected=defined&(abs(D)>=min_reference)
    if polarity=="auto":
        polarity="negative" if np.sum(D[defined]<0)>np.sum(D[defined]>0) else "positive"
    if polarity=="negative":selected&=D<0
    if polarity=="positive":selected&=D>0
    if not defined.any():raise ValueError("No defined NVs")
    return dict(G=G,contrast=D,selected=selected,defined=defined,rows=rows,
        protocol=p,nv_ids=meta,completed_runs=int(run_counts.min()),
        shots_per_setting=int(shots[0]) if not np.ptp(shots) else shots.copy(),
        shots_by_setting=shots,completed_runs_by_setting=run_counts,
        shots_by_sample=np.asarray(sample_shots),batched=batched,batch_records=batch_records,
        reference_shots_per_state=ref_shots,
        selected_mean=G[selected].mean(0) if selected.any() else np.full(G.shape[1],np.nan),
        weighted_mean=np.average(G[defined],axis=0,weights=D[defined]**2),
        all_mean=G[defined].mean(0))

def centered_cumulants(samples):
    """For genuine joint shot samples only, shape (...,shot,contact).
    Does NOT convert separate phase-cycled acquisition means into a cumulant.
    """
    x=np.asarray(samples,float)
    n=x.shape[-1]
    if n not in (2,3,4):raise ValueError("Expected 2-4 jointly measured observables")
    x=x-x.mean(axis=-2,keepdims=True)
    m=np.prod(x,axis=-1).mean(axis=-1)
    if n==4:
        for a,b,c,d in [(0,1,2,3),(0,2,1,3),(0,3,1,2)]:
            m-=np.mean(x[...,a]*x[...,b],axis=-1)*np.mean(x[...,c]*x[...,d],axis=-1)
    return m

def connected_fourth(raw_four,pairs,means=None):
    """All six matched pair moments required; assumes zero means.
    For quantum ordered moments the meaning depends on the measured channels.
    """
    if means is None or not np.allclose(means,0,atol=1e-12):
        raise ValueError("Supply confirmed zero means, or center all moments first")
    need={"12","13","14","23","24","34"}
    if set(pairs)!=need:raise ValueError("Need six matched pair moments")
    return raw_four-pairs["12"]*pairs["34"]-pairs["13"]*pairs["24"]-pairs["14"]*pairs["23"]

def plot_moment(result,output=None,show=True):
    import matplotlib.pyplot as plt
    p=result["protocol"];n=p.get("order",2)
    if "lag_tuples_ns" not in p:raise ValueError("Use multimask reconstruction for sparse pairs")
    lags=np.asarray([r["lags_ns"] for r in result["rows"]],float)/1000
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    if np.allclose(lags,lags[:,[0]]):
        ix=np.argsort(lags[:,0])
        for k,label in [("selected_mean","selected"),("weighted_mean","weighted"),("all_mean","all")]:
            axs[0].plot(lags[ix,0],result[k][ix],".-",label=label)
        axs[0].legend();axs[0].set_xlabel("Equal adjacent storage delays (us)")
    else:
        if n==4 and not np.allclose(lags[:,1],lags[:,2]):
            raise ValueError("Plot supports 1D equal delays or 2D with second=third")
        z=axs[0].scatter(lags[:,0],lags[:,1],c=result["weighted_mean"],cmap="coolwarm")
        fig.colorbar(z,ax=axs[0]);axs[0].set(xlabel="Storage delay 1 (us)",ylabel="Storage delay 2 (us)")
    axs[0].set_title(f"{n}-contact phase-cycled signal (not cumulant)")
    ix=np.argsort(-abs(result["contrast"]))
    im=axs[1].imshow(result["G"][ix],aspect="auto",cmap="coolwarm",interpolation="nearest")
    fig.colorbar(im,ax=axs[1]);axs[1].set(xlabel="Lag-tuple index",ylabel="NV rank by contrast")
    if output:
        path=Path(output);fig.savefig(path.with_suffix(".png"),dpi=220)
        np.savez_compressed(path.with_suffix(".npz"),G=result["G"],contrast=result["contrast"],
            lags_us=lags,selected=result["selected"],weighted=result["weighted_mean"],
            all_mean=result["all_mean"],selected_mean=result["selected_mean"])
    if show:plt.show()
    return fig

if __name__=="__main__":
    import argparse
    a=argparse.ArgumentParser();a.add_argument("files",nargs="+");a.add_argument("--output",default=None);a.add_argument("--min-reference",type=float,default=2.5);a.add_argument("--no-show",action="store_true")
    x=a.parse_args()
    from utils import data_manager as dm
    result=extract(x.files,x.min_reference)
    groups=sorted({b["group_id"] for b in result.get("batch_records",[])})
    dest=x.output or dm.get_file_path(__file__,dm.get_time_stamp(),"rqs_high_order",
        source_data=[Path(f) for f in x.files], analysis_name="higher_moments",
        dataset_id=groups[0] if len(groups)==1 else None,
        parameters={"min_reference":x.min_reference})
    Path(dest).parent.mkdir(parents=True,exist_ok=True)
    plot_moment(result,dest,not x.no_show)
