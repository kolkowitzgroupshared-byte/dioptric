"""Offline numerical simulation for recorded multi-mask RQS and frozen V1/V2.
No OPX connection. Uses the same weak-phase model as reconstruction.
All decoherence scenarios are hypothetical, not fitted physical parameters.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import nnls

SCENARIOS = {
    "Ideal": (np.inf, np.inf, np.inf, np.inf, 0.),
    "Moderate": (50., 5., 300., 5000., .01),
    "Harsh": (20., 2., 100., 5000., .02),
    "Holdout": (35., 3.5, 180., 3000., .015),
}

def response(f_hz, centers_ns, T):
    edges=np.r_[0,np.asarray(centers_ns)*1e-9,T]
    dt=np.diff(edges); mid=(edges[:-1]+edges[1:])/2
    f=np.asarray(f_hz)[:,None]
    return (np.exp(2j*np.pi*f*mid)*np.sinc(f*dt)*dt*(-1.)**np.arange(len(dt))).sum(1)/T

def kernel(p, rows, f, scenario="Ideal"):
    f=np.asarray(f,float); T=p["duration_us"]*1e-6; t=T*1e6
    t2,ts,tau,t1,loss=SCENARIOS[scenario]
    ys={k:response(f,m["pulse_centers_ns"],T) for k,m in p["masks"].items()}
    dc={k:float(abs(response([0],m["pulse_centers_ns"],T)[0])) for k,m in p["masks"].items()}
    out=[]
    for row in rows:
        r,s=row["r"],row["s"]; lag=row["lag_ns"]*1e-3
        dt=T+(row["lag_ns"]+2*p["pi2_ns"])*1e-9
        n=sum(len(p["masks"][k]["pulse_centers_ns"]) for k in (r,s))
        contrast=np.exp(-2*t/t2-t*t*(dc[r]**2+dc[s]**2)/ts**2-lag/t1)*(1-loss)**n
        decay=np.exp(-lag/tau*(f!=0))
        out.append(np.real(ys[r].conj()*ys[s]*np.exp(2j*np.pi*f*dt))*(t/6)**2*contrast*decay)
    return np.asarray(out)

def metrics(A):
    C=A-A.mean(0)
    _,s,vh=np.linalg.svd(C,full_matrices=False)
    rank=np.linalg.matrix_rank(C)
    if rank<A.shape[1]:
        return rank,np.inf,np.inf,np.full(A.shape[1],np.inf)
    sig=np.sqrt(np.sum((vh.T/s)**2,axis=1))
    return rank,s[0]/s[-1],np.sqrt(np.mean(sig**2)),sig

def designs(result):
    from majorroutines.widefield.rqs_optimized_correlation import build_design
    p=result["protocol"]
    label="Recorded "+str(p.get("design_version",p.get("mask_mode","baseline")))
    out={label:(p,result["rows"])}
    for v in ("v1","v2"):
        q=build_design(v)
        out[v.upper()+" (frozen)"]=(q,q["steps"][::4])
    return out

def synthetic(A,truth,lam,noise=.035,trials=80,seed=372,forward=None):
    """Independent Gaussian noise; same intercept and scaled D2 penalty as report."""
    C=A-A.mean(0); L=np.diff(np.eye(A.shape[1]),n=2,axis=0)
    X=np.vstack((C,np.sqrt(lam)*np.linalg.norm(A,2)*L))
    rng=np.random.default_rng(seed); fits=[]
    for _ in range(trials):
        y=(A@truth if forward is None else forward)+rng.normal(0,noise,len(A))+.1
        fits.append(nnls(X,np.r_[y-y.mean(),np.zeros(len(L))],maxiter=1000)[0])
    return np.array(fits)

def simulation_pages(result,recon):
    ds=designs(result); f=np.asarray(recon["f_hz"]); fdc=np.unique(np.r_[0,f])
    fkh=f/1000; names=list(ds); colors=["#64748b","#2563eb","#15803d"]
    p0,rows0=next(iter(ds.values())); fl=p0["larmor_hz"]/1000
    def page(title,sub):
        fig,ax=plt.subplots(2,2,figsize=(12,9))
        fig.subplots_adjust(left=.09,right=.94,bottom=.15,top=.83,wspace=.33,hspace=.42)
        fig.text(.06,.955,"SIMULATION / OFFLINE",color="#2563eb",fontsize=11,weight="bold")
        fig.text(.06,.908,title,fontsize=20,weight="bold")
        fig.text(.06,.87,sub,fontsize=10,color="#475569")
        return fig,ax
    def note(fig,s):
        fig.text(.06,.035,s,fontsize=9,color="#475569",va="bottom",linespacing=1.4)
    # 1: design geometry and filter coverage
    fig,ax=page("Mask timings and frequency coverage","Recorded sample geometry versus frozen optimized designs; ideal instantaneous pi pulses")
    for j,(name,(p,rows)) in enumerate(ds.items()):
        a=ax.flat[j]; keys=list(dict.fromkeys(row[k] for row in rows for k in ("r","s")))
        for i,k in enumerate(keys):
            t=np.asarray(p["masks"][k]["pulse_centers_ns"])/1000
            a.scatter(t,np.full(len(t),i),s=10,color=colors[j])
            if not len(t): a.plot([0,p["duration_us"]],[i,i],lw=.7,color=colors[j],ls=":")
        a.set(xlabel="Pulse center (us)",ylabel="Mask index",title=f"{name}: {len(keys)} masks, {len(rows)} samples",
              xlim=(0,p["duration_us"]),ylim=(len(keys)-.5,-.5))
        a.grid(alpha=.15)
        ff=np.linspace(0,max(500.,fkh[-1]),501)
        powers=np.array([abs(response(ff*1000,p["masks"][k]["pulse_centers_ns"],p["duration_us"]*1e-6))**2 for k in keys])
        ax[1,1].plot(ff,powers.max(0),label=name,color=colors[j])
    ax[1,1].axvline(fl,ls="--",color="#b45309",lw=1)
    ax[1,1].set(xlabel="Frequency (kHz)",ylabel="Max normalized filter power",title="Best available mask response")
    ax[1,1].legend(fontsize=8)
    note(fig,"Frozen V1/V2 use 0-4 pi pulses per block. Dotted horizontal row = no pi pulse. Centers are nominal, not measured waveforms.\nThe filter envelope alone is not spectral sensitivity; delay allocation and conditioning also matter.")
    yield fig
    # 2: conditioning, delay allocation and per-bin uncertainty
    fig,ax=page("Sampling and inverse-problem conditioning","Identical frequency grid and nuisance intercept; ideal response; unregularized noise amplification")
    for j,(name,(p,rows)) in enumerate(ds.items()):
        lag=np.array([r["lag_ns"] for r in rows])/1000
        ax[0,0].hist(lag,bins=np.arange(-.3,61.8,1),histtype="step",label=name,color=colors[j])
        A=kernel(p,rows,f); C=A-A.mean(0)
        sv=np.linalg.svd(C,compute_uv=False)
        rank,cond,eta,sig=metrics(A)
        ax[0,1].semilogy(np.arange(1,len(sv)+1),sv,".-",color=colors[j],label=name)
        ax[1,0].plot(fkh,sig,".-",color=colors[j],label=name)
        _,cd,ed,_=metrics(kernel(p,rows,fdc))
        ax[1,1].text(.01,.90-j*.30,f"{name}\nReport grid: kappa={cond:.3g}, eta={eta:.3g}\nWith DC: kappa={cd:.3g}, eta={ed:.3g}",transform=ax[1,1].transAxes,va="top",fontsize=10,color=colors[j])
    ax[0,0].set(xlabel="Storage delay (us)",ylabel="Sample count",title="Allocated storage delays")
    ax[0,1].set(xlabel="Singular-value index",ylabel="Singular value",title="Intercept-projected matrix")
    ax[1,0].set(xlabel="Frequency (kHz)",ylabel="Coefficient SD / unit G noise",title="Ideal per-bin uncertainty")
    ax[1,1].axis("off")
    for a in ax.flat[:3]:a.legend(fontsize=8);a.grid(alpha=.18)
    note(fig,"eta = RMS coefficient standard deviation for unit independent setting noise. A small singular value amplifies noise.\nDC may be nearly indistinguishable from the common offset in the original balanced mask bank. Not measured NV sensitivity.")
    yield fig
    # 3: masks/delays vs information, two different coherence metrics
    fig,ax=page("Robustness and acquisition budget","Hypothetical decoherence and pulse loss; equal independent noise per mask-delay sample")
    for j,(name,(p,rows)) in enumerate(ds.items()):
        eta=[metrics(kernel(p,rows,fdc,s))[2] for s in SCENARIOS]
        ax[0,0].plot(list(SCENARIOS),eta,"o-",color=colors[j],label=name)
        sig=metrics(kernel(p,rows,fdc,"Holdout"))[3]
        ax[0,1].plot(fdc/1000,sig,".-",color=colors[j],label=name)
        runs=np.array([5,10,25,50,100,200])
        base=metrics(kernel(p,rows,f))[2]
        ci=np.argmin(abs(f-p["larmor_hz"]))
        carbon=metrics(kernel(p,rows,f))[3][ci]
        hours=14.9*(len(rows)/128)*runs/100
        ax[1,0].loglog(hours,base*np.sqrt(100/runs),"o-",label=name,color=colors[j])
        ax[1,1].loglog(hours,carbon*np.sqrt(100/runs),"o-",label=name,color=colors[j])
    ax[0,0].set(yscale="log",ylabel="RMS coefficient SD / unit noise",title="Scenario sensitivity (including DC)")
    ax[0,1].set(xlabel="Frequency (kHz)",ylabel="Coefficient SD / unit noise",title="Unseen holdout scenario (including DC)")
    ax[1,0].set(xlabel="Projected acquisition (h)",ylabel="RMS SD / reference G noise",title="Ideal broadband precision versus time")
    ax[1,1].set(xlabel="Projected acquisition (h)",ylabel="Carbon-bin SD / reference G noise",title=f"Ideal precision near {fl:.2f} kHz")
    for a in ax.flat:a.legend(fontsize=8);a.grid(alpha=.18)
    note(fig,"Moderate / harsh / holdout: T2 = 50 / 20 / 35 us; T2* = 5 / 2 / 3.5 us; bath memory = 300 / 100 / 180 us;\nper-pulse loss = 1 / 2 / 1.5%; T1 = 5 / 5 / 3 ms. Time scaling: 14.9 h per 128 samples x 100 runs, equal frame overhead.\nThese are model projections, not measured speedup. DC and broadband performance need not track carbon sensitivity.")
    yield fig
    # Archived search, distinct from the freshly evaluated frozen protocols.
    from pathlib import Path
    import json
    archive=json.loads(Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_sc_analysis\rqs_multimask_correlation\sc_rqs_design_simulations\2026_12\rqs_fixed6_optimization_archive.json").read_text())
    cap=np.array(archive["caps"])
    fig,ax=page("Why seven masks?","Archived fixed-6-us mask-count sweep, 128 samples; adaptive storage-delay allocation")
    for scenario,values in archive["rms"].items():
        ax[0,0].semilogy(cap,values,"o-",label=scenario)
    ax[0,0].set(xlabel="Allowed mask count",ylabel="RMS SD / unit G noise",title="Robust Fisher design search")
    ax[0,0].legend(fontsize=8)
    ax[0,1].plot(cap,archive["active"],"o-",label="Active masks")
    ax[0,1].plot(cap,cap,":",color="gray",label="Allowed maximum")
    ax[0,1].scatter([12],[7],marker="*",s=130,label="Compacted V2",color="#15803d")
    ax[0,1].set(xlabel="Allowed mask count",ylabel="Distinct masks",title="Actual mask use after allocation")
    ax[0,1].legend(fontsize=8)
    x=np.arange(4);width=.34
    ax[1,0].bar(x-width/2,archive["V1"],width,label="V1",color="#2563eb")
    ax[1,0].bar(x+width/2,archive["V2"],width,label="V2",color="#15803d")
    ax[1,0].set(yscale="log",ylabel="RMS SD / unit G noise",title="Final nominal designs, including DC")
    ax[1,0].set_xticks(x,list(archive["rms"]))
    ax[1,0].legend(fontsize=8)
    ax[1,1].axis("off")
    ax[1,1].text(.02,.96,"128 mask-delay samples for every design\n\n"
        "Original: 64 masks, 2 samples per mask\n"
        "V1: 16 masks, 8 samples per mask\n"
        "V2: 7 masks, adaptive allocation\n\n"
        "The 12-mask cap produced nine active masks.\n"
        "Pruning and reallocating two single-use masks\n"
        "gave the final seven-mask V2 design.\n\n"
        "Fewer masks alone do not reduce camera frames.",va="top",fontsize=11,transform=ax[1,1].transAxes)
    for a in ax.flat[:3]:a.grid(alpha=.18)
    note(fig,"Source: archived Dec 2 fixed-duration robust optimization results.json, stored in rqs_fixed6_optimization_archive.json.\n"
        "Nominal centers precede 2 ns rounding; compare with freshly evaluated frozen protocols on the preceding pages.\n"
        "Optimization scenarios are hypothetical and do not prove acquisition speedup.")
    yield fig

    # 4,5: synthetic spectra and mismatch; use full grid including DC
    truths={}
    i=int(np.argmin(abs(fdc-p0["larmor_hz"])))
    for label,idx,amp in [("DC + carbon",[0,i],[.15,.30]),("Adjacent lines",[i,min(i+1,len(fdc)-1)],[.25,.25]),("Broadband",list(range(4,min(11,len(fdc)))),None),("Mixed",[0,i,len(fdc)//2,len(fdc)-2],[.10,.25,.14,.10])]:
        truth=np.zeros(len(fdc));truth[idx]=.07 if amp is None else amp;truths[label]=truth
    for mode in ("Ideal","Holdout"):
        fig,ax=page(f"Synthetic reconstruction | {mode.lower()} model","80 trials per design and spectrum; Gaussian G noise SD 0.035; free intercept and report regularization")
        for a,(title,truth) in zip(ax.flat,truths.items()):
            a.step(fdc/1000,truth,where="mid",color="black",lw=1.4,label="Truth")
            for j,(name,(p,rows)) in enumerate(ds.items()):
                A=kernel(p,rows,fdc,mode)
                z=synthetic(A,truth,recon["regularization"])
                med,lo,hi=np.quantile(z,[.5,.1,.9],axis=0)
                rmse=np.sqrt(np.mean((z-truth)**2))
                a.plot(fdc/1000,med,".-",label=f"{name}: {rmse:.3f}",color=colors[j],ms=3)
                a.fill_between(fdc/1000,lo,hi,color=colors[j],alpha=.09)
            a.set(xlabel="Frequency (kHz)",ylabel="Relative bin power",title=title)
            a.legend(fontsize=7);a.grid(alpha=.15)
        note(fig,"Shading = 10th-90th trial percentiles; legend values = RMSE across all bins and trials. Identical noise assumptions.\nHoldout inversion uses the known simulated response (optimistic); actual NV coherence and shot covariance are not calibrated.")
        yield fig
    # 6: off-grid and outside-band stress test, model mismatch
    fig,ax=page("Model mismatch and spectral leakage","Synthetic holdout signals reconstructed using the ideal matrix; no hardware data")
    examples=[("Off-grid carbon",np.array([p0["larmor_hz"]]),np.array([.30])),
              ("Outside band: 480 kHz",np.array([480000.]),np.array([.30])),
              ("Mixed spectrum",fdc,truths["Mixed"]),("DC + carbon",fdc,truths["DC + carbon"])]
    for a,(title,fs,power) in zip(ax.flat,examples):
        for j,(name,(p,rows)) in enumerate(ds.items()):
            A=kernel(p,rows,fdc)
            signal=kernel(p,rows,fs,"Holdout")@power
            z=synthetic(A,np.zeros(len(fdc)),recon["regularization"],forward=signal)
            a.plot(fdc/1000,np.median(z,0),".-",color=colors[j],label=name,ms=3)
        a.stem(fs/1000,power,linefmt="k-",markerfmt="k.",basefmt=" ",label="True signal")
        a.set(xlabel="Frequency (kHz)",ylabel="Relative bin power",title=title)
        a.legend(fontsize=8);a.grid(alpha=.15)
    note(fig,"An incorrect coherence model biases recovered amplitudes. Finite frequency grid and outside-band signals can generate false bins.\nUse model-aware controls before interpreting a reconstructed peak as a physical detection. V3 is excluded from this experiment.")
    yield fig

def main():
    import argparse
    from matplotlib.backends.backend_pdf import PdfPages
    from analysis.sc_rqs_work.sc_rqs_higher_moments import extract
    from analysis.sc_rqs_work.sc_rqs_multimask_reconstruction import resolve_nas_path
    from utils import data_manager as dm
    from io import BytesIO
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sources",nargs="+")
    ap.add_argument("--regularization",type=float,default=.03)
    ap.add_argument("--include-dc",action="store_true")
    args=ap.parse_args()
    result=extract([resolve_nas_path(v) for v in args.sources],min_reference=2.5)
    f=np.arange(0 if args.include_dc else 1,28)*16400.
    out=BytesIO()
    with PdfPages(out) as pdf:
        for fig in simulation_pages(result,{"f_hz":f,"regularization":args.regularization}):
            pdf.savefig(fig);plt.close(fig)
        print("Offline simulation pages:",pdf.get_pagecount())
    path=resolve_nas_path(dm.get_file_path(__file__,dm.get_time_stamp(),"rqs-design-simulations")).with_suffix(".pdf")
    dm.cloud.upload(path,out.getbuffer())
    print("Saved:",path)
if __name__=="__main__":main()
