"""Seed-92 reconstruction using saved protocol and existing reporting code."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analysis.sc_rqs_work import sc_rqs_multimask_reconstruction as rec
from analysis.sc_rqs_work.sc_rqs_higher_moments import extract
ROOT=Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_master")
OUT=ROOT.parent / "branch_sc_analysis" / "rqs_multimask_correlation" / "sc_rqs_seed92_analysis"/"2026_12"/"2026_12_05_seed92_c7e12de1a0a6"
src=next((ROOT/"rqs_multimask_correlation"/"2026_12").glob("*c7e12de1a0a6-manifest.json"))
r=extract(src,min_reference=2.5)
assert r["protocol"]["design_seed"]==92
r["source_files"]=[str(src)]
r["min_reference"]=2.5
stats=[]
for df in (16.4,8.2):
    f=np.arange(df,450.001,df)*1000
    rr=rec.reconstruct(r,f_hz=f,regularization=.03,sign=1)
    rec.print_diagnostics(r,rr)
    n=len(f)
    output=OUT/f"seed92_{n}_bins"
    rec.SAVE_NV_PDF=True
    rec.plot(r,rr,output=output,show=False,show_all_nv_mean=True)
    row=dict(bins=n,frequency_khz=(f/1000).tolist(),condition=rr["condition_number"],spectra={},rmse={},r2={},field_g=r["protocol"]["field_g"],larmor_hz=r["protocol"]["larmor_hz"],median_abs_contrast=float(np.median(abs(r["contrast"]))))
    for k in ("selected_mean","weighted_mean","all_mean"):
        row["spectra"][k]=rr["coefficients"][k][1:].tolist()
        row["rmse"][k]=float(np.sqrt(np.mean(rr["residuals"][k]**2)))
        row["r2"][k]=float(1-np.sum(rr["residuals"][k]**2)/np.sum((r[k]-r[k].mean())**2))
    stats.append(row)
    (OUT/"reconstruction_summary.json").write_text(json.dumps(stats,indent=2))
    print("RECONSTRUCTION",json.dumps(row),flush=True)
    plt.close("all")
print("REPORTS COMPLETE",OUT,flush=True)
