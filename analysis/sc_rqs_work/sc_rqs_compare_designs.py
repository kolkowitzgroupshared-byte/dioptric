"""Matched-NV, matched-grid comparison of original, optimized V1 and V2.
No hardware access. Do not pool different protocols into one reconstruction.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from analysis.sc_rqs_work import sc_rqs_multimask_reconstruction as old
from analysis.sc_rqs_work.sc_rqs_higher_moments import extract
from utils import data_manager as dm
from uuid import uuid4

def main():
    a=argparse.ArgumentParser()
    for name in ("original","v1","v2"):
        a.add_argument("--"+name,nargs="+",required=True)
    a.add_argument("--signs",type=int,nargs=3,choices=[-1,1],required=True)
    a.add_argument("--regularization",type=float,default=.03)
    a.add_argument("--min-reference",type=float,default=2.5)
    a.add_argument("--exclude-dc",action="store_true")
    args=a.parse_args()
    f=np.arange(1 if args.exclude_dc else 0,28)*16400.
    labels=("original","v1","v2")
    results=[]
    for label in labels:
        rr=extract([old.resolve_nas_path(Path(x)) for x in getattr(args,label)],args.min_reference)
        version=rr["protocol"].get("design_version","original")
        if version!=label or rr["protocol"].get("validation_pilot"):
            raise ValueError("Wrong design or validation-pilot file: "+label)
        results.append(rr)
    common=set(results[0]["nv_ids"][i] for i in np.flatnonzero(results[0]["selected"]))
    for rr in results[1:]:
        common &= {rr["nv_ids"][i] for i in np.flatnonzero(rr["selected"])}
    common=sorted(common)
    if not common:raise RuntimeError("No common selected NVs")
    print("Matched selected NVs:",len(common))
    fig,ax=plt.subplots(figsize=(9,5))
    spectra=[];individual=[];noise=[];conditions=[]
    for label,rr,sign in zip(labels,results,args.signs):
        ix=[rr["nv_ids"].index(k) for k in common]
        g=rr["G"][ix];d=rr["contrast"][ix]
        # Identical, equal NV weighting for primary comparison.
        sub=dict(rr,G=g,contrast=d,selected=np.ones(len(ix),bool),defined=np.ones(len(ix),bool),
                 selected_mean=g.mean(0),weighted_mean=np.average(g,axis=0,weights=d*d),all_mean=g.mean(0))
        rec=old.reconstruct(sub,f_hz=f,regularization=args.regularization,sign=sign)
        spec=rec["coefficients"]["selected_mean"][1:];spectra.append(spec)
        individual.append(rec["individual"][:,1:])
        A=rec["A"]-rec["A"].mean(0)
        cov=np.linalg.pinv(A.T@A);noise.append(np.sqrt(np.diag(cov)))
        conditions.append(rec["condition_number"])
        ax.plot(f/1000,spec,".-",label=f"{label} (cond {rec['condition_number']:.2f})")
        print(label,"shots/phase",rr["shots_per_setting"],"condition",rec["condition_number"])
    ax.axvline(results[0]["protocol"]["larmor_hz"]/1000,ls="--",color="gray",label="13C")
    ax.set(xlabel="Frequency (kHz)",ylabel="Relative phase-variance bin power",
           title=f"Matched-NV comparison, N={len(common)}")
    ax.legend();fig.tight_layout()
    path=dm.get_file_path(__file__,dm.get_time_stamp(),"rqs-comparison-"+uuid4().hex[:8]+".txt")
    dm.save_figure(fig,path)
    dm.save_npz(path,f_hz=f,spectra=np.array(spectra),individual=np.array(individual),
                noise_model=np.array(noise),conditions=np.array(conditions),
                nv_names=np.array([x[0] for x in common]),nv_pixels=np.array([x[1] for x in common]))
    print("Saved",path)
    plt.show()
if __name__=="__main__":main()
