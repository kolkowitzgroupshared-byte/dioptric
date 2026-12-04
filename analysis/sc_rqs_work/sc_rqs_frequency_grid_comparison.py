"""Compare reconstruction grids on the same completed RQS data.
No acquisition; no modification of raw data. Exact original objective with
free offset eliminated analytically, same lambda for all grids (not identical
continuous smoothness prior). Split independent interleaved run subsets.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[k]="1"
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls,lsq_linear
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from analysis.sc_rqs_work.sc_rqs_higher_moments import extract,read_raw,_expand_sources
from analysis.sc_rqs_work.sc_rqs_multimask_reconstruction import matrix
from analysis.sc_rqs_work.sc_rqs_compact_report import sequence_page,design_page,footer
from utils import data_manager as dm

SPACINGS=(16.4,10.,5.,2.5)
LAMBDA=.03
SIGN=1
BLUE="#2563a6";GREEN="#16836b";ORANGE="#b45309";GRAY="#64748b"
def get_data(path):
    q=extract([path],min_reference=2.5)
    raw=[read_raw(s) for s,_ in _expand_sources([path])]
    halves=[]
    for k in (0,1):
        halves.append(extract([dict(x,step_ind_master_list=[v if j%2==k else None for j,v in enumerate(x["step_ind_master_list"])]) for x in raw],min_reference=2.5))
    for h in halves:
        assert q["nv_ids"]==h["nv_ids"] and q["rows"]==h["rows"]
    return q,halves

def solve_grid(q,halves,df):
    f=np.arange(df,450.+1e-9,df)*1000
    A=SIGN*matrix(q["protocol"],q["rows"],f)
    C=A-A.mean(0);sv=np.linalg.svd(C,compute_uv=False);rank=int(np.linalg.matrix_rank(C))
    L=np.diff(np.eye(len(f)),n=2,axis=0)
    X=np.vstack([C,np.sqrt(LAMBDA)*np.linalg.norm(A,2)*L])
    fallback=0
    def solve(g):
        nonlocal fallback
        if not np.isfinite(g).all():return np.full(len(f),np.nan),np.nan
        y=np.r_[g-g.mean(),np.zeros(len(L))]
        try:
            z=nnls(X,y,maxiter=50*len(f))[0]
        except (RuntimeError,np.linalg.LinAlgError):
            fallback+=1
            fit=lsq_linear(X,y,bounds=(0,np.inf),tol=1e-8,max_iter=500)
            if not fit.success:raise RuntimeError(fit.message)
            z=fit.x
        return z,float(g.mean()-A.mean(0)@z)
    results=[list(map(solve,x["G"])) for x in [q,*halves]]
    P=np.array([[v[0] for v in a] for a in results]);c=np.array([[v[1] for v in a] for a in results])
    pred=P@A.T+c[:,:,None]
    print("Solved",df,"bins",len(f),"rank",rank,"fallback",fallback,flush=True)
    return dict(f=f/1000,A=A,P=P,offset=c,pred=pred,sv=sv,rank=rank,
                cond=float(sv[0]/sv[-1]) if rank==len(f) else None,
                practical_rank=int(np.sum(sv>1e-3*sv[0])),fallback=fallback)

def summarize(d,q,h,ix):
    f=d["f"];P=d["P"][:,ix];pred=d["pred"][:,ix];G=np.array([q["G"][ix],h[0]["G"][ix],h[1]["G"][ix]])
    peaks=f[np.argmax(P,axis=-1)]
    valid=np.all(P.sum(-1)>1e-10,axis=0)
    dist=abs(peaks[1]-peaks[2])
    base=[];error=[]
    for k in (1,2):
        j=3-k
        base.append(np.mean((G[j]-G[k].mean(-1,keepdims=True))**2,axis=1))
        error.append(np.mean((G[j]-pred[k])**2,axis=1))
    ratio=np.mean(error,axis=0)/np.maximum(np.mean(base,axis=0),1e-30)
    # Integrate the overlap of each bin with a common carbon window.
    # Uniform-within-bin convention used only for this diagnostic.
    df=f[1]-f[0];carbon=q["protocol"]["larmor_hz"]/1000
    weights=np.maximum(0,np.minimum(f+df/2,carbon+8.2)-np.maximum(f-df/2,carbon-8.2))/df
    cp=P@weights
    rho=spearmanr(cp[1],cp[2]).statistic
    return dict(bins=len(f),rank=d["rank"],practical_rank=d["practical_rank"],condition=d["cond"],
        full_rmse_median=float(np.median(np.sqrt(np.mean((G[0]-pred[0])**2,axis=1)))),
        exact_peak=int(np.sum(valid&(dist<1e-8))),within_8p2=int(np.sum(valid&(dist<=8.2+1e-8))),
        within_16p4=int(np.sum(valid&(dist<=16.4+1e-8))),valid_nonzero=int(valid.sum()),
        carbon_spearman=float(rho),heldout_mse_ratio=float(np.median(ratio)),heldout_improved=int(np.sum(ratio<1)),
        selected_count=len(ix),carbon_window_khz=[carbon-8.2,carbon+8.2],
        median_peak_separation_khz=float(np.median(dist[valid])) if valid.any() else None)

def report(q,h,ds,stats,ix,out,source):
    n=len(q["G"]);per=3;total=3+(n+per-1)//per;fL=q["protocol"]["larmor_hz"]/1000
    note="Same raw data | sign +1 assumed | lambda=0.03 (discrete penalty) | relative power, not calibrated PSD"
    sub=f"64 masks | 2 pi pulses/block | 6 us | 31.2 G | 128 samples | 119 NVs | {len(ix)} common quality-selected NVs"
    with PdfPages(out,metadata={"Title":"RQS | frequency grid comparison"}) as pdf:
        fig=sequence_page(q["protocol"],q["rows"],sub,"Same completed 4 x 100-run acquisition for every grid")
        footer(fig,source,1,total,note);pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(2,2,figsize=(13,9));fig.subplots_adjust(top=.83,bottom=.12,hspace=.48,wspace=.32)
        fig.suptitle("02  Frequency grid conditioning and split-run validation",fontsize=18,y=.965)
        fig.text(.08,.91,sub,fontsize=10,color=GRAY)
        labels=[str(s) for s in SPACINGS];x=np.arange(4)
        for i,(df,d) in enumerate(zip(SPACINGS,ds)):
            ax[0,0].semilogy(np.arange(1,len(d["sv"])+1),np.maximum(d["sv"]/d["sv"][0],1e-18),label=f"{df:g} kHz ({len(d['f'])} bins)")
        ax[0,0].axhline(1e-3,ls=":",color=GRAY);ax[0,0].set(title="Centered matrix singular values",xlabel="Mode",ylabel="Singular value / largest",ylim=(1e-17,2));ax[0,0].legend(fontsize=8)
        ax[0,1].bar(x-.18,[s["bins"] for s in stats],.36,label="Bins",color=GRAY)
        ax[0,1].bar(x+.18,[s["practical_rank"] for s in stats],.36,label="Modes > 0.001 of largest",color=BLUE)
        ax[0,1].set(xticks=x,xticklabels=labels,xlabel="Grid spacing (kHz)",ylabel="Count",title="Unknowns versus well-conditioned modes");ax[0,1].legend(fontsize=8)
        ax[1,0].bar(x-.18,[s["within_8p2"] for s in stats],.36,label="Within 8.2 kHz",color=BLUE)
        ax[1,0].bar(x+.18,[s["within_16p4"] for s in stats],.36,label="Within 16.4 kHz",color=GREEN)
        ax[1,0].set(xticks=x,xticklabels=labels,xlabel="Grid spacing (kHz)",ylabel=f"NV count (of {len(ix)})",title="Dominant peak agreement: even versus odd runs");ax[1,0].legend(fontsize=8)
        ax[1,1].bar(x,[s["heldout_mse_ratio"] for s in stats],color=BLUE)
        ax[1,1].axhline(1,ls="--",color=ORANGE,label="Constant-only prediction")
        ax[1,1].set(xticks=x,xticklabels=labels,xlabel="Grid spacing (kHz)",ylabel="Held-out MSE / constant-only MSE",title="Cross-prediction: lower is better");ax[1,1].legend(fontsize=8)
        footer(fig,source,2,total,note);pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(2,2,figsize=(13,9));fig.subplots_adjust(top=.83,bottom=.12,hspace=.42,wspace=.32)
        fig.suptitle("03  All individual NV spectra | same acquisition",fontsize=18,y=.965)
        fig.text(.08,.91,"Relative bin power divided by bin width for cross-grid display; color range shared across panels.",fontsize=10,color=GRAY)
        vmax=max(np.nanpercentile(np.concatenate([(d["P"][0]/df).ravel() for d,df in zip(ds,SPACINGS)]),98),1e-12)
        for a,d,df in zip(ax.flat,ds,SPACINGS):
            f=d["f"];im=a.imshow(d["P"][0]/df,aspect="auto",origin="upper",interpolation="nearest",
                extent=(f[0]-df/2,f[-1]+df/2,n-.5,-.5),vmin=0,vmax=vmax,cmap="viridis")
            a.axvline(fL,color="white",ls="--",lw=1);a.set(title=f"{df:g} kHz grid | {len(f)} bins",xlabel="Frequency (kHz)",ylabel="Original NV index",xlim=(0,450))
            fig.colorbar(im,ax=a,shrink=.85,label="Relative power / kHz")
        footer(fig,source,3,total,note);pdf.savefig(fig);plt.close(fig)
        for start in range(0,n,per):
            fig,axes=plt.subplots(per,4,figsize=(14,9),squeeze=False)
            fig.subplots_adjust(left=.07,right=.975,top=.82,bottom=.095,hspace=.58,wspace=.27)
            fig.suptitle(f"04  Individual NVs {start:03d}-{min(start+per,n)-1:03d} | grid comparison",fontsize=17,y=.965)
            fig.text(.07,.92,"Blue: all runs   Green: even runs   Orange: odd runs   Gray dashed: expected 13C",fontsize=10)
            fig.text(.07,.89,"Same y-scale across grids for each NV. Relative bin power / kHz; not absolute PSD.",fontsize=9,color=GRAY)
            for k in range(per):
                i=start+k
                if i>=n:
                    for a in axes[k]:a.axis("off")
                    continue
                v=max([np.nanmax(d["P"][:,i]/df) for d,df in zip(ds,SPACINGS)]+[1e-8])
                for a,d,df in zip(axes[k],ds,SPACINGS):
                    f=d["f"];z=d["P"][:,i]/df
                    for j,color,lw in [(1,GREEN,1),(2,ORANGE,1),(0,BLUE,1.6)]:a.plot(f,z[j],color=color,lw=lw,alpha=.85)
                    a.axvline(fL,color=GRAY,ls="--",lw=.8)
                    peak=f[np.argmax(z[0])] if np.isfinite(z[0]).all() and z[0].max()>0 else np.nan
                    a.set(title=f"NV {i} | {df:g} kHz | peak {peak:.1f}",xlim=(0,450),ylim=(0,v*1.08))
                    a.title.set_fontsize(9);a.tick_params(labelsize=8)
                    if k==per-1:a.set_xlabel("Frequency (kHz)",fontsize=8)
                    if a is axes[k,0]:a.set_ylabel(f"Power / kHz\n|D|={abs(q['contrast'][i]):.2f}",fontsize=8)
                    if i not in ix:a.title.set_color(ORANGE)
                # Do not interpret a weak-reference NV as selected.
            footer(fig,source,4+start//per,total,note);pdf.savefig(fig)
            if start in (0,12,48,57,84,114):fig.savefig(out.with_name(out.stem+f"_NV{start:03d}.png"),dpi=120)
            plt.close(fig)
    return total

def main():
    ap=argparse.ArgumentParser();ap.add_argument("manifest",type=Path);ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    q,h=get_data(args.manifest);ix=np.flatnonzero(q["selected"]&h[0]["selected"]&h[1]["selected"])
    print("Common selected",len(ix),"NVs, rows",len(q["rows"]),flush=True)
    ds=[];stats=[]
    for df in SPACINGS:
        d=solve_grid(q,h,df);s=summarize(d,q,h,ix);ds.append(d);stats.append(s)
        print("RESULT",df,json.dumps(s,allow_nan=False),flush=True)
    args.output.mkdir(parents=True,exist_ok=True);out=args.output/"RQS_frequency_grid_comparison.pdf"
    result={"source":str(args.manifest),"spacings_khz":SPACINGS,"sign":SIGN,"regularization":LAMBDA,"selected_indices":ix.tolist(),"stats":stats}
    (args.output/"grid_comparison.json").write_text(json.dumps(result,indent=2))
    save={"G":np.array([q["G"],h[0]["G"],h[1]["G"]]),"contrast":q["contrast"],"common_selected":ix}
    for df,d in zip(SPACINGS,ds):
        tag=str(df).replace(".","p")
        for key in ("f","A","P","offset","pred","sv"):save[f"{key}_{tag}"]=d[key]
    np.savez_compressed(args.output/"grid_comparison.npz",**save)
    total=report(q,h,ds,stats,ix,out,args.manifest.stem)
    import re
    n=len(re.findall(rb"/Type\s*/Page\b",out.read_bytes()));assert n==total,(n,total)
    print("VERIFIED",out,n,"pages",out.stat().st_size,"bytes",flush=True)
if __name__=="__main__":main()
