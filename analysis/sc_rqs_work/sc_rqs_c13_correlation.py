"""Analyze correlated RQS: phase cycle, split-half QC and per-NV FFT.

Input is standard Dioptric SCC counts[experiment,nv,run,step,rep].
The FFT is descriptive; peaks are not automatically identified as 13C.
"""
from __future__ import annotations
import numpy as np


def extract(raw, min_reference=2.5, run_indices=None):
    p=raw["rqs_correlation_protocol"]
    counts=np.asarray(raw["counts"])
    if counts.ndim!=5 or counts.shape[0]!=2 or counts.shape[-1]%2:
        raise ValueError("Expected dual-rail SCC counts with even reps")
    if counts.shape[3]!=len(p["steps"]):
        raise ValueError("Count/step mismatch")
    valid_runs=np.array([i for i,x in enumerate(raw["step_ind_master_list"]) if x is not None],int)
    if run_indices is not None:
        valid_runs=np.intersect1d(valid_runs,run_indices)
    if len(valid_runs)==0:
        raise ValueError("No completed runs")
    # Per-run normalization is unstable at low rep count. Pool within each phase,
    # separately for full and independent split halves.
    arr=np.take(counts,valid_runs,axis=2).astype(float)
    sig=np.mean(arr[0],axis=(1,3))
    bright=np.mean(arr[1,:,:,:,::2],axis=(1,3))
    dark=np.mean(arr[1,:,:,:,1::2],axis=(1,3))
    delta=bright-dark
    with np.errstate(divide="ignore",invalid="ignore"):
        M=(2*sig-bright-dark)/delta
    M[(np.abs(delta)<min_reference)|~np.isfinite(M)]=np.nan
    pairs=[tuple(x) for x in p["pairs"]]; lags=list(p["lags_ns"])
    G=np.zeros((counts.shape[1],len(pairs),len(lags)))
    seen={}
    for j,row in enumerate(p["steps"]):
        key=(pairs.index((row["r"],row["s"])),lags.index(row["lag_ns"]))
        seen.setdefault(key,set()).add((row["a"],row["b"]))
        G[:,key[0],key[1]]+=row["weight"]*M[:,j]/4
    if len(seen)!=len(pairs)*len(lags) or any(len(v)!=4 for v in seen.values()):
        raise ValueError("Incomplete phase cycle")
    return G, M, delta, valid_runs


def spectrum(G,lags_ns):
    t=np.asarray(lags_ns,float)*1e-9
    dt=np.diff(t)
    if len(t)<4 or not np.allclose(dt,dt[0],rtol=1e-8,atol=1e-13) or dt[0]<=0:
        raise ValueError("FFT requires increasing uniform delay grid, >=4 points")
    win=np.hanning(len(t))
    # Do not fill missing delay points with zeros; retain invalid spectra as NaN.
    spec=2*np.abs(np.fft.rfft((G-np.mean(G,axis=-1,keepdims=True))*win,axis=-1))/win.sum()
    return np.fft.rfftfreq(len(t),dt[0]),spec


def main(source,min_reference=2.5):
    from analysis.sc_rqs_work.sc_rqs_c13_analysis import _load_file
    from utils import data_manager as dm
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stem,raw=_load_file(source)
    p=raw["rqs_correlation_protocol"]
    G,M,delta,valid=extract(raw,min_reference)
    f,spec=spectrum(G,p["lags_ns"])
    ga=gb=np.full_like(G,np.nan)
    if len(valid)>=4:
        ga=extract(raw,min_reference,valid[::2])[0]
        gb=extract(raw,min_reference,valid[1::2])[0]
    path=dm.get_file_path(__file__,dm.get_time_stamp(),stem+"-correlated-rqs")
    dm.save_npz(path,G=G,M=M,reference_delta=delta,G_split_a=ga,G_split_b=gb,
        frequency_hz=f,spectrum=spec,lags_ns=p["lags_ns"],pairs=np.asarray(p["pairs"]),
        completed_runs=valid)
    fig,axes=plt.subplots(len(p["pairs"]),2,squeeze=False,figsize=(11,2.7*len(p["pairs"])))
    for j,(r,s) in enumerate(p["pairs"]):
        ax=axes[j,0]; ax.plot(np.asarray(p["lags_ns"])/1000,np.nanmedian(G[:,j],axis=0))
        ax.set(xlabel="Storage lag (us)",ylabel=f"{r}-{s} median correlation")
        ax=axes[j,1]
        im=ax.imshow(spec[:,j],aspect="auto",origin="lower",extent=(f[0]/1e3,f[-1]/1e3,0,G.shape[0]))
        if f[0]<=p["larmor_hz"]<=f[-1]: ax.axvline(p["larmor_hz"]/1e3,color="w",ls="--")
        ax.set(xlabel="Frequency (kHz)",ylabel="NV index")
        fig.colorbar(im,ax=ax,label="FFT amplitude")
    fig.tight_layout()
    dm.save_figure(fig,path)
    plt.close(fig)
    print("Saved",path,"completed runs",len(valid))
    return G,f,spec


if __name__=="__main__":
    import argparse
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",help="Data stem or absolute source .txt")
    ap.add_argument("--min-reference",type=float,default=2.5)
    a=ap.parse_args()
    main(a.source,a.min_reference)
