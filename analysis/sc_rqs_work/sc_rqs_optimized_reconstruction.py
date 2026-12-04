"""Separate V1/V2 reconstruction with explicit DC and same estimator as original."""
from pathlib import Path
import argparse
import numpy as np
from analysis.sc_rqs_work import sc_rqs_multimask_reconstruction as old
from analysis.sc_rqs_work.sc_rqs_higher_moments import extract

def main():
    a=argparse.ArgumentParser()
    a.add_argument("files",nargs="+")
    a.add_argument("--sign",type=int,choices=[-1,1],required=True,help="Calibrated overall readout sign")
    a.add_argument("--min-reference",type=float,default=2.5)
    a.add_argument("--regularization",type=float,default=.03)
    a.add_argument("--exclude-dc",action="store_true")
    a.add_argument("--freq-step-khz",type=float,default=None)
    args=a.parse_args()
    result=extract([old.resolve_nas_path(Path(x)) for x in args.files],args.min_reference)
    p=result["protocol"]
    if p.get("design_version") not in ("v1","v2","two_pi_120"):raise ValueError("Expected optimized protocol")
    df=args.freq_step_khz or (8.2 if p["design_version"]=="two_pi_120" else 16.4)
    if not np.isfinite(df) or df<=0:raise ValueError("Invalid grid spacing")
    start=1 if args.exclude_dc or p["design_version"]=="two_pi_120" else 0
    f=np.arange(start,int(np.floor(450/df))+1)*df*1000.
    recon=old.reconstruct(result,f_hz=f,regularization=args.regularization,sign=args.sign)
    print(p["design_version"],"rank",recon["rank"],"condition",recon["condition_number"])
    # Model omits decoherence until independently measured; DC includes mean squared and fluctuations.
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots()
    for k in ("weighted_mean","selected_mean"):
        ax.plot(f/1000,recon["coefficients"][k][1:],".-",label=k)
    ax.axvline(p["larmor_hz"]/1000,ls="--",label="13C")
    ax.set(xlabel="Frequency (kHz)",ylabel="Relative phase-variance bin power",title=p["design_version"]+" optimized RQS")
    ax.legend()
    from utils import data_manager as dm
    from uuid import uuid4
    path=dm.get_file_path(__file__,dm.get_time_stamp(),p["design_version"]+"-"+uuid4().hex[:8]+".txt")
    dm.save_figure(fig,path)
    dm.save_npz(path,f_hz=f,A=recon["A"],individual=recon["individual"],G=result["G"],
                contrast=result["contrast"],selected=result["selected"],weighted=recon["coefficients"]["weighted_mean"],
                selected_mean=recon["coefficients"]["selected_mean"])
    result["source_files"] = [str(x) for x in args.files]
    result["min_reference"] = args.min_reference
    from analysis.sc_rqs_work.sc_rqs_compact_report import save_sparse_report
    pdf_path, pages = save_sparse_report(result,recon,None,old.resolve_nas_path(path))
    print(f"Compact all-NV PDF ({pages} pages): {pdf_path}")
    print("Saved:",path)
    plt.show()
if __name__=="__main__":main()
