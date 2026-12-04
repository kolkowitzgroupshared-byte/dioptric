"""Compact, consistent PDF reporting for fixed-pair FFT and sparse RQS inversion.

Programmed pulse centers and ideal instantaneous-pulse response, then measured
data. No acquisition or OPX access. All individual NVs retained; selection is
a quality flag, not a filter on the report. FFT amplitude and inverted spectral
power are different observables; neither is an absolute calibrated magnetic PSD.
"""
from pathlib import Path
from io import BytesIO
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

PAGE_SIZE=(13,9)
BLUE="#2563a6"
GREEN="#16836b"
ORANGE="#b45309"
GRAY="#64748b"
COLORS=["#2563a6","#16836b","#b45309","#7c3aed","#64748b","#be185d"]

def response(f_hz,centers_ns,T):
    edges=np.r_[0,np.asarray(centers_ns,float)*1e-9,T]
    dt=np.diff(edges);mid=(edges[:-1]+edges[1:])/2
    f=np.asarray(f_hz,float)[:,None]
    return (np.exp(2j*np.pi*f*mid)*np.sinc(f*dt)*dt*(-1.)**np.arange(len(dt))).sum(1)/T

def page(title,subtitle,rows=2,cols=2):
    fig,ax=plt.subplots(rows,cols,figsize=PAGE_SIZE,squeeze=False)
    fig.subplots_adjust(left=.083,right=.95,bottom=.11,top=.82,hspace=.46,wspace=.33)
    fig.text(.055,.955,"PURCELL  /  RANDOMIZED QUANTUM SENSING",fontsize=10,weight="bold",color=BLUE)
    fig.text(.055,.908,title,fontsize=19,weight="bold",va="center")
    fig.text(.055,.866,subtitle,fontsize=10,color=GRAY,va="center")
    return fig,ax

def footer(fig,source,index,total,note=""):
    fig.text(.055,.034,note,fontsize=8,color=GRAY,va="bottom")
    fig.text(.055,.013,source,fontsize=7.5,color=GRAY)
    fig.text(.95,.013,f"{index} / {total}",fontsize=8,color=GRAY,ha="right")

def _mask_key(name):
    import re
    match=re.fullmatch(r"(.*?)(\d+)",str(name))
    return (match.group(1),int(match.group(2))) if match else (str(name),-1)

def mask_rows(protocol,rows):
    return sorted({row[k] for row in rows for k in ("r","s")},key=_mask_key)

def mask_pairs(rows):
    return sorted({(row["r"],row["s"]) for row in rows},
                  key=lambda x:(_mask_key(x[0]),_mask_key(x[1])))


def sequence_page(p,rows,subtitle,acquisition_note=""):
    from matplotlib.patches import Rectangle
    T=float(p["duration_us"]);masks=p["masks"];names=mask_rows(p,rows)
    pairs=mask_pairs(rows)
    lags=np.asarray([row["lag_ns"] for row in rows])/1000
    # Show the first acquired pair, not an unused periodic mask or invented timing.
    r,s=rows[0]["r"],rows[0]["s"];pairlags=sorted({row["lag_ns"]/1000 for row in rows if (row["r"],row["s"])==(r,s)})
    fig=plt.figure(figsize=PAGE_SIZE)
    fig.text(.055,.955,"PURCELL  /  RANDOMIZED QUANTUM SENSING",fontsize=10,weight="bold",color=BLUE)
    fig.text(.055,.908,"01  Programmed two-block pulse sequence",fontsize=19,weight="bold",va="center")
    fig.text(.055,.866,subtitle,fontsize=10,color=GRAY)
    fig.text(.055,.832,acquisition_note,fontsize=9,color=GRAY)
    a=fig.add_axes([.085,.54,.86,.255]);a.set_xlim(-.11*T,2.85*T);a.set_ylim(-.53,1.48);a.axis("off")
    gap=.62*T;start2=T+gap;stop=2*T+gap
    a.axvspan(T,start2,color="#f1e4ca",alpha=.85)
    a.hlines(0,-.07*T,stop+.13*T,color=GRAY,lw=1)
    for j,(name,x,color) in enumerate([(r,0,BLUE),(s,start2,GREEN)]):
        c=np.asarray(masks[name]["pulse_centers_ns"],float)/1000
        axes=masks[name].get("axes_deg",[None]*len(c))
        a.add_patch(Rectangle((x,-.04),T,.87,facecolor=color,alpha=.07,edgecolor=color))
        for t,phase in zip(c,axes):
            a.vlines(x+t,0,.62,color=color,lw=3)
            a.text(x+t,.66,r"$\pi$"+({0:"X",90:"Y",180:"-X",270:"-Y"}.get(phase,"")),ha="center",fontsize=9,color=color)
        a.text(x+T/2,1.23,f"BLOCK {j+1}  |  {name}  |  {len(c)} pi pulses",ha="center",fontsize=11,weight="bold",color=color)
        a.annotate("",xy=(x+T,1.02),xytext=(x,1.02),arrowprops=dict(arrowstyle="<->",color=color,lw=1))
        a.text(x+T/2,1.06,f"T = {T:g} us",ha="center",fontsize=9,color=color)
        if len(c)<=4:
            a.text(x+T/2,-.41,"Centers: "+(", ".join(f"{t:.3f}" for t in c)+" us" if len(c) else "no pi pulses"),ha="center",fontsize=9,color=color)
    for x,lbl in [(0,r"$\pi/2_Y$"),(T,r"$a\pi/2_X$"),(start2,r"$b\pi/2_X$"),(stop,r"$\pi/2_{-Y}$")]:
        a.vlines(x,0,.43,color="#17212f",lw=3)
        a.text(x,-.10,lbl,ha="center",va="top",fontsize=10)
    a.text(T+gap/2,.53,r"Storage $\Delta$",ha="center",fontsize=11,weight="bold",color=ORANGE)
    a.text(T+gap/2,.28,f"{pairlags[0]:g}-{pairlags[-1]:g} us\n{len(pairlags)} delays for this pair",ha="center",va="center",fontsize=9)
    a.annotate("SCC",xy=(stop+.15*T,.1),xytext=(stop+.045*T,.1),arrowprops=dict(arrowstyle="->",color=GRAY),ha="left",va="center",fontsize=9)
    fig.text(.055,.485,
        f"Example acquired pair: {r}-{s}  |  Four phase cycles (a,b): ++, +-, -+, --  |  "
        f"pi = {p.get('pi_ns','?')} ns; pi/2 = {p.get('pi2_ns','?')} ns  |  Storage gap not to scale",
        fontsize=9,color=GRAY)
    a=fig.add_axes([.085,.115,.39,.28])
    for i,k in enumerate(names):
        c=np.asarray(masks[k]["pulse_centers_ns"],float)/1000;color=COLORS[i%len(COLORS)] if len(names)<=8 else BLUE
        if len(names)<=8:
            a.stairs(i-.19*(-1.)**np.arange(len(c)+1),np.r_[0,c,T],baseline=None,color=color,lw=1.6)
            for t in c:a.vlines(t,i-.27,i+.27,color=color,lw=.7,alpha=.55)
        else:
            a.hlines(i,0,T,color="#d5dce3",lw=.5)
            a.scatter(c,np.full(len(c),i),marker="|",s=23,color=color)
    ticks=np.unique(np.linspace(0,len(names)-1,min(len(names),12),dtype=int))
    a.set_yticks(ticks,[names[i] for i in ticks]);a.set(xlim=(0,T),ylim=(len(names)-.5,-.5),
        xlabel="Time within block (us)",ylabel="Mask",title=f"All {len(names)} acquired masks: fixed pulse centers");a.grid(axis="x",alpha=.18)
    a=fig.add_axes([.565,.115,.38,.28])
    for i,(r,s) in enumerate(pairs):
        ll=[row["lag_ns"]/1000 for row in rows if (row["r"],row["s"])==(r,s)]
        a.scatter(ll,np.full(len(ll),i),s=13 if len(pairs)<=16 else 6,color=COLORS[i%len(COLORS)] if len(pairs)<=8 else BLUE)
    ticks=np.unique(np.linspace(0,len(pairs)-1,min(len(pairs),12),dtype=int))
    a.set_yticks(ticks,[pairs[i][0] if pairs[i][0]==pairs[i][1] else "-".join(pairs[i]) for i in ticks])
    a.set(ylim=(len(pairs)-.5,-.5),xlabel="Storage delay (us)",ylabel="Mask pair",
          title=f"{len(rows)} samples | delays {lags.min():g}-{lags.max():g} us");a.grid(axis="x",alpha=.18)
    return fig

def design_page(p,rows,f_hz,source,subtitle,A=None):
    """Ideal sensitivity, actual sampled signed kernel, and inversion precision."""
    T=float(p["duration_us"]);larmor=p["larmor_hz"]/1000
    names=mask_rows(p,rows);masks=p["masks"]
    pairs=mask_pairs(rows)
    f=np.asarray(f_hz,float);fmax=max(f[-1]/1000,1.)
    ff=np.linspace(0,fmax,701)*1000
    cache={k:response(ff,masks[k]["pulse_centers_ns"],T*1e-6) for k in names}
    power=np.array([abs(cache[k])**2 for k in names])
    transfer=np.array([abs(cache[r].conj()*cache[s]) for r,s in pairs])
    if len(names)>12:
        fig=plt.figure(figsize=PAGE_SIZE)
        fig.text(.055,.955,"PURCELL  /  RANDOMIZED QUANTUM SENSING",fontsize=10,weight="bold",color=BLUE)
        fig.text(.055,.908,"02  Calculated frequency sensitivity",fontsize=19,weight="bold",va="center")
        fig.text(.055,.866,subtitle,fontsize=10,color=GRAY,va="center")
        ax=np.empty((2,2),dtype=object)
        ax[0,0]=fig.add_axes([.09,.11,.40,.70])
        ax[0,1]=fig.add_axes([.62,.625,.325,.175])
        ax[1,0]=fig.add_axes([.62,.365,.325,.175])
        ax[1,1]=fig.add_axes([.62,.105,.325,.175])
    else:
        fig,ax=page("02  Calculated frequency sensitivity",subtitle)
    # One row per actual mask. Keep matrix row labels readable by labelling a subset.
    a=ax[0,0];im=a.imshow(power,aspect="auto",origin="upper",interpolation="nearest",
         extent=[0,fmax,len(names)-.5,-.5],vmin=0,vmax=max(float(power.max()),1e-12),cmap="viridis")
    ticks=np.arange(len(names)) if len(names)<=80 else np.unique(np.linspace(0,len(names)-1,40,dtype=int))
    a.set_yticks(ticks,[names[i] for i in ticks])
    if len(names)>12:a.tick_params(axis="y",labelsize=6,pad=2)
    a.set(xlabel="Frequency (kHz)",ylabel="Sensing mask",
        title="Mask-by-frequency filter power")
    fig.colorbar(im,ax=a,label=r"$|Y_m/T|^2$",shrink=.85)
    a.axvline(larmor,color="white",ls="--",lw=1)
    a=ax[0,1]
    if len(pairs)<=8:
        for i,(r,s) in enumerate(pairs):a.plot(ff/1000,transfer[i],lw=1.5,color=COLORS[i%len(COLORS)],
            label=r if r==s else r+"-"+s)
    else:
        a.fill_between(ff/1000,transfer.min(0),transfer.max(0),color=BLUE,alpha=.13,label="Range across pairs")
        a.plot(ff/1000,np.median(transfer,axis=0),color=BLUE,label="Median pair response")
        a.plot(ff/1000,np.max(transfer,axis=0),color=GREEN,lw=1.5,label="Maximum across pairs (envelope)")
    a.axvline(larmor,color=ORANGE,ls="--",lw=1,label=f"13C: {larmor:.2f} kHz")
    a.set(xlabel="Frequency (kHz)",ylabel=r"$|Y_r^*Y_s|/T^2$",title="Two-block transfer magnitude",xlim=(0,fmax))
    a.legend(fontsize=7 if len(names)>12 else 8,loc="best");a.grid(alpha=.16)
    # Kernel uses the actual delay and both boundary pi/2 pulses, as in inversion.
    c={k:response(f,masks[k]["pulse_centers_ns"],T*1e-6) for k in names}
    K=np.array([np.real(c[row["r"]].conj()*c[row["s"]]*np.exp(2j*np.pi*f*(T*1e-6+(row["lag_ns"]+2*p["pi2_ns"])*1e-9))) for row in rows])
    if A is not None and not np.allclose(K,A,rtol=1e-9,atol=1e-10):raise ValueError("Report kernel differs from reconstruction matrix")
    order=sorted(range(len(rows)),key=lambda i:(pairs.index((rows[i]["r"],rows[i]["s"])),rows[i]["lag_ns"]))
    a=ax[1,0];v=max(float(abs(K).max()),1e-12);dx=(f[1]-f[0])/2000 if len(f)>1 else .5
    im=a.imshow(K[order],aspect="auto",origin="upper",interpolation="nearest",cmap="RdBu_r",
                extent=[f[0]/1000-dx,f[-1]/1000+dx,len(rows)-.5,-.5],vmin=-v,vmax=v)
    starts=[];labels=[];last=None
    for j,i in enumerate(order):
        key=rows[i]["r"],rows[i]["s"]
        if key!=last:starts.append(j);labels.append(key[0] if key[0]==key[1] else "-".join(key));last=key
    ends=starts[1:]+[len(rows)]
    for j in starts[1:]:a.axhline(j-.5,color="white",lw=.35,alpha=.65)
    if len(pairs)<=12:
        a.set_yticks([(j+k-1)/2 for j,k in zip(starts,ends)],labels)
        a.set_ylabel("Pair (delays sorted within each)")
    else:
        ticks=np.unique(np.linspace(0,len(pairs)-1,10,dtype=int))
        a.set_yticks([(starts[j]+ends[j]-1)/2 for j in ticks],[labels[j] for j in ticks])
        a.set_ylabel("Mask pairs / sorted delays")
    a.set(xlabel="Frequency (kHz)",title=f"Signed kernel A | {len(rows)} rows x {len(f)} bins")
    a.axvline(larmor,color="black",ls="--",lw=.8);fig.colorbar(im,ax=a,label="Signed kernel A",shrink=.85)
    a=ax[1,1]
    if A is not None:
        C=K-K.mean(0);_,sv,vh=np.linalg.svd(C,full_matrices=False);rank=np.linalg.matrix_rank(C)
        if rank==C.shape[1]:
            sig=np.sqrt(np.sum((vh.T/sv)**2,axis=1));a.plot(f/1000,sig,".-",color=BLUE,ms=4)
            a.set(title=f"Inversion uncertainty | rank {rank}/{C.shape[1]} | cond. {sv[0]/sv[-1]:.2f}",
                  ylabel="Bin SD / unit correlation noise")
        else:
            a.plot(f/1000,np.linalg.norm(C,axis=0),".-",color=BLUE)
            a.set(title=f"Rank deficient ({rank}/{C.shape[1]}): column norm only",ylabel="Centered kernel norm")
    else:
        for i,k in enumerate(names):a.plot(ff/1000,power[i],lw=1.4,color=COLORS[i%len(COLORS)],label=f"{k} filter power")
        if len(names)<=8:a.legend(fontsize=8)
        a.set(title="Individual sensing-block filter curves",ylabel=r"$|Y_m/T|^2$")
    a.axvline(larmor,color=ORANGE,ls="--",lw=1)
    a.set(xlabel="Frequency (kHz)",xlim=(0,fmax));a.grid(alpha=.18)
    if len(names)>12:
        for q in [ax[0,1],ax[1,0],ax[1,1]]:
            q.title.set_fontsize(10);q.tick_params(labelsize=8);q.xaxis.label.set_size(9);q.yaxis.label.set_size(9)
    return fig


def _heat(fig,a,z,x,title,xlabel,cmap,diverging=False,label=None):
    z=np.asarray(z,float);good=z[np.isfinite(z)]
    scale=float(np.percentile(abs(good),98)) if len(good) else 1.
    scale=max(scale,1e-12)
    dx=(x[1]-x[0])/2 if len(x)>1 else .5
    cm=plt.get_cmap(cmap).copy();cm.set_bad("#e5e7eb")
    im=a.imshow(np.ma.masked_invalid(z),aspect="auto",origin="upper",interpolation="nearest",
                extent=(x[0]-dx,x[-1]+dx,len(z)-.5,-.5),cmap=cm,
                vmin=-scale if diverging else 0,vmax=scale)
    a.set(title=title,xlabel=xlabel,ylabel="Original NV index")
    fig.colorbar(im,ax=a,shrink=.85,label=label or ("G" if diverging else "Relative amplitude / power"))

def data_pages(g,spec,x,f,p,contrast,selected,defined,subtitle,fit=None,spectrum_label="Relative spectral bin power",x_label="Mask-delay sample index",per_page=4,threshold=None,ref_names=None,summary_spectrum=None,summary_trace=None,include_individual=True,xlim=None):
    n=len(g);f=np.asarray(f,float);x=np.asarray(x,float)
    fig,ax=page("03  Measured data and individual spectra",subtitle)
    _heat(fig,ax[0,0],g,x,"Phase-cycled correlations",x_label,"RdBu_r",True)
    _heat(fig,ax[0,1],spec,f,"Individual NV spectra","Frequency (kHz)","viridis",label=spectrum_label)
    ax[0,1].axvline(p["larmor_hz"]/1000,color="white",ls="--",lw=1)
    if xlim is not None:ax[0,1].set_xlim(*xlim)
    a=ax[1,0]
    a.scatter(np.flatnonzero(selected),np.abs(contrast[selected]),s=15,color=BLUE,label="Selected")
    a.scatter(np.flatnonzero(~selected),np.abs(contrast[~selected]),s=15,color=ORANGE,marker="x",label="Not selected")
    if threshold is not None:a.axhline(threshold,ls="--",color=GRAY,lw=1)
    a.set(xlabel="Original NV index",ylabel="|Reference A - B| (photons)",title="SCC reference contrast");a.legend(fontsize=8)
    a=ax[1,1]
    if summary_spectrum is not None and np.isfinite(summary_spectrum).any():
        a.plot(f,summary_spectrum,".-",color=BLUE,ms=3,label="Selected-NV mean (diagnostic)")
    elif selected.any():
        a.plot(f,np.nanmedian(spec[selected],axis=0),".-",color=BLUE,ms=3,label="Median individual spectrum (diagnostic)")
    else:
        a.text(.5,.5,"No NV passes selection",ha="center",transform=a.transAxes)
    a.axvline(p["larmor_hz"]/1000,color=ORANGE,ls="--",lw=1,label=f"13C: {p['larmor_hz']/1000:.2f} kHz")
    a.set(xlabel="Frequency (kHz)",ylabel=spectrum_label,title="Reference spectrum | not primary result")
    if xlim is not None:a.set_xlim(*xlim)
    a.legend(fontsize=8);a.grid(alpha=.18)
    yield fig
    if not include_individual:return
    for start in range(0,n,per_page):
        end=min(start+per_page,n)
        fig,ax=page(f"04  Individual NVs {start:03d}-{end-1:03d}",
                    subtitle,per_page,2)
        fig.subplots_adjust(top=.81,bottom=.095,hspace=.80,wspace=.25)
        for row,i in enumerate(range(start,start+per_page)):
            a,b=ax[row]
            if i>=n:a.axis("off");b.axis("off");continue
            status="selected" if selected[i] else ("weak / excluded" if defined[i] else "undefined")
            a.set_title(f"NV {i:03d} | ref. {contrast[i]:+.2f} | {status}",fontsize=10,
                        color=GREEN if selected[i] else ORANGE,loc="left")
            a.plot(x,g[i],"o",ms=2.5,color=BLUE,label="Measured")
            if fit is not None:a.plot(x,fit[i],lw=1.2,color=GREEN,label="Fit")
            else:a.plot(x,g[i],lw=.7,color=BLUE,alpha=.6)
            a.axhline(0,lw=.6,color=GRAY);a.set(xlabel=x_label,ylabel="G")
            if row==0 and fit is not None:a.legend(fontsize=7,loc="best",ncol=2)
            zz=np.asarray(spec[i]);finite=np.isfinite(zz)
            peak=np.nan
            kk=np.flatnonzero(finite&(f>0))
            if xlim is not None:kk=kk[(f[kk]>=xlim[0])&(f[kk]<=xlim[1])]
            if len(kk) and np.max(zz[kk])>0:peak=f[kk[np.argmax(zz[kk])]]
            title=f"NV {i:03d} | largest AC bin {peak:.1f} kHz" if np.isfinite(peak) else f"NV {i:03d} | no defined AC peak"
            if not selected[i]:title+=" (excluded)"
            b.set_title(title,fontsize=10,loc="left")
            b.plot(f,zz,".-",ms=3,lw=1,color=BLUE)
            b.axvline(p["larmor_hz"]/1000,color=ORANGE,ls="--",lw=.9)
            b.set(xlabel="Frequency (kHz)",ylabel=spectrum_label)
            if xlim is not None:b.set_xlim(*xlim)
            for a0 in (a,b):
                a0.tick_params(labelsize=8);a0.xaxis.label.set_size(8);a0.yaxis.label.set_size(8);a0.grid(alpha=.12)
            if not defined[i]:
                a.text(.5,.5,"Undefined normalization",ha="center",transform=a.transAxes,fontsize=9)
        yield fig

def _save(pages,total,output,source,note,show=False,show_individual=False):
    stream=BytesIO();count=0
    with PdfPages(stream,metadata={"Title":"Purcell RQS | compact experiment report"}) if output is not None else _null() as pdf:
        for fig in pages:
            count+=1;footer(fig,source,count,total,note)
            if pdf is not None:
                with plt.rc_context({"savefig.bbox":None}):pdf.savefig(fig,bbox_inches=None)
            if not show or (count>3 and not show_individual):plt.close(fig)
    if count!=total:raise RuntimeError(f"Page count {count} != expected {total}")
    if output is not None:
        from utils import data_manager as dm
        path=Path(output).with_suffix(".pdf")
        # Same NAS backend used by existing reconstruction PDF.
        dm.cloud.upload(path,stream.getbuffer())
        return path,count
    return None,count

from contextlib import nullcontext as _null

def _short_sources(sources):
    sources=[Path(str(s)).stem for s in sources]
    if not sources:return "Saved protocol"
    if len(sources)==1:return sources[0]
    return sources[0]+f" + {len(sources)-1} compatible source(s)"

def save_sparse_report(result,recon,diagnostics,output,ensemble_fig=None,reference_fig=None,per_page=4):
    p=result["protocol"];rows=result["rows"];g=np.asarray(result["G"]);f=np.asarray(recon["f_hz"])/1000
    names=mask_rows(p,rows);counts=sorted({len(p["masks"][k]["pulse_centers_ns"]) for k in names})
    count_label="/".join(map(str,counts))
    shots=np.asarray(result["shots_per_setting"])
    shots_text=f"{int(shots.min())}" if shots.min()==shots.max() else f"{int(shots.min())}-{int(shots.max())}"
    subtitle=(f"{len(names)} masks | {count_label} pi pulses/block | T={p['duration_us']:g} us | "
              f"B={p['field_g']:g} G | {len(rows)} samples / {4*len(rows)} phase settings | {shots_text} shots/phase | "
              f"{len(g)} NVs ({sum(result['selected'])} selected)")
    source=_short_sources(result.get("source_files",[]))
    if source=="Saved protocol":
        source="Groups: "+", ".join(sorted({str(b["group_id"]) for b in result.get("batch_records",[])}))
    spec=np.asarray(recon["individual"])[:,1:];co=np.asarray(recon["individual"])
    prediction=co[:,:1]+recon["sign"]*(co[:,1:]@recon["A"].T)
    total=3+(len(g)+per_page-1)//per_page
    timing=p.get("timing_validation_status","not recorded")
    note=f"Ideal filter / relative bin power, not calibrated PSD. sign {recon['sign']:+d}, lambda {recon['regularization']:g}; timing: {timing}."
    def pages():
        yield sequence_page(p,rows,subtitle,f"Completed runs per batch: {result.get('completed_runs','not recorded')} (minimum) | {len(result.get('batch_records',[]))} batch records | 4 phase cycles per sample")
        yield design_page(p,rows,recon["f_hz"],source,subtitle,A=recon["A"])
        yield from data_pages(g,spec,np.arange(len(rows)),f,p,np.asarray(result["contrast"]),np.asarray(result["selected"]),np.asarray(result["defined"]),subtitle,
                              fit=prediction,spectrum_label="Relative bin power",per_page=per_page,threshold=result.get("min_reference"),
                              summary_spectrum=recon["coefficients"]["selected_mean"][1:])
    return _save(pages(),total,output,source,note)

def save_dense_report(raw,G,spec,f,delta,selected,defined,output,*,max_frequency_khz=500,per_page=4,
                      show=False,show_individual=False,include_individual=True,min_reference=2.5):
    p=raw["rqs_correlation_protocol"];lags=np.asarray(p["lags_ns"])/1000
    pairs=list(p["pairs"]);rows=[dict(r=r,s=s,lag_ns=int(t)) for r,s in pairs for t in p["lags_ns"]]
    names=mask_rows(p,rows);counts=sorted({len(p["masks"][k]["pulse_centers_ns"]) for k in names})
    n=len(G);nshots=raw["pooled_counts"]["signal_n"]
    subtitle=(f"{len(names)} masks | {'/'.join(map(str,counts))} pi pulses/block | T={p['duration_us']:g} us | "
              f"B={p['field_g']:g} G | {len(rows)} samples / {4*len(rows)} phase settings | {nshots} shots/phase | "
              f"{n} NVs ({sum(selected)} selected)")
    source=_short_sources([m["stem"] for m in raw["source_metadata"]])
    total=2+len(pairs)*(1+((n+per_page-1)//per_page if include_individual else 0))
    note="Ideal filter / Hann-windowed FFT amplitude of measured G; not calibrated PSD. Orange line: expected 13C."
    def pages():
        yield sequence_page(p,rows,subtitle,f"Completed runs: {sum(m['completed'] for m in raw['source_metadata'])}/{raw['num_runs']} | Reps/setting/run: {raw['num_reps']} | 4 phase cycles per sample")
        yield design_page(p,rows,np.asarray(f)[np.asarray(f)<=max_frequency_khz*1000],source,subtitle)
        for j,(r,s) in enumerate(pairs):
            sub=subtitle+f" | pair {r}-{s}"
            yield from data_pages(G[:,j],spec[:,j],lags,np.asarray(f)/1000,p,delta,selected,defined,sub,
                                  spectrum_label="FFT amplitude of G",x_label="Storage delay (us)",
                                  per_page=per_page,threshold=min_reference,include_individual=include_individual,
                                  xlim=(0,max_frequency_khz))
    return _save(pages(),total,output,source,note,show,show_individual)
