"""Multipage, all-NV diagnostics for the multimask RQS inversion."""
from io import BytesIO
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from utils import data_manager as dm
from analysis.sc_rqs_work.sc_rqs_design_simulations import simulation_pages


def nv_diagnostics(result, recon):
    g = np.asarray(result["G"], float)
    coeff = np.asarray(recon["individual"], float)
    f = np.asarray(recon["f_hz"], float) / 1000
    x = np.column_stack([np.ones(len(recon["A"])), recon["sign"] * recon["A"]])
    pred = coeff @ x.T
    residual = g - pred
    power = coeff[:, 1:]
    valid = np.isfinite(power).all(axis=1) & np.isfinite(g).all(axis=1)
    peak_index = np.full(len(g), -1, int)
    peak_khz = np.full(len(g), np.nan)
    peak_power = np.full(len(g), np.nan)
    larmor = result["protocol"]["larmor_hz"] / 1000
    carbon_index = int(np.argmin(abs(f - larmor)))
    carbon_power = power[:, carbon_index].copy()
    for i in np.flatnonzero(valid):
        if np.max(power[i]) > 0:
            peak_index[i] = int(np.argmax(power[i]))
            peak_khz[i] = f[peak_index[i]]
            peak_power[i] = power[i, peak_index[i]]
    rmse = np.sqrt(np.mean(residual**2, axis=1))
    total = np.sum((g - g.mean(axis=1, keepdims=True))**2, axis=1)
    r2 = np.full(len(g), np.nan)
    good = valid & (total > 0)
    r2[good] = 1 - np.sum(residual[good]**2, axis=1)/total[good]
    ids = result["nv_ids"]
    return dict(nv_names=np.asarray([str(v[0]) for v in ids]),
        nv_pixels=np.asarray([v[1] for v in ids], float),
        individual_predicted=pred, individual_residual=residual,
        individual_rmse=rmse, individual_r2=r2,
        individual_peak_khz=peak_khz, individual_peak_power=peak_power,
        individual_carbon_bin_power=carbon_power,
        carbon_bin_khz=float(f[carbon_index]), valid=valid)


def methods_pages(result, recon, dd):
    """Three methods pages, driven by the saved protocol rather than live config."""
    from matplotlib.patches import FancyBboxPatch
    p = result["protocol"]
    rows = result["rows"]
    n = len(result["G"])
    masks = sorted({r[k] for r in rows for k in ("r","s")})
    lags = np.array([r["lag_ns"] for r in rows])/1000
    f = recon["f_hz"]/1000
    groups = sorted({b["group_id"] for b in result.get("batch_records", [])})
    batches = result.get("batch_records", [])
    shot_min = int(np.min(result["shots_by_setting"]))
    shot_max = int(np.max(result["shots_by_setting"]))
    shot_label = str(shot_min) if shot_min == shot_max else f"{shot_min}-{shot_max}"
    def page(number, title, subtitle):
        fig = plt.figure(figsize=(12,9), facecolor="white")
        fig.text(.065,.95,f"METHODS / {number:02d}",fontsize=11,weight="bold",color="#2563eb")
        fig.text(.065,.905,title,fontsize=21,weight="bold",color="#0f172a")
        fig.text(.065,.866,subtitle,fontsize=10,color="#475569")
        return fig
    def txt(fig,x,y,s,size=11,color="#0f172a",weight="normal"):
        fig.text(x,y,s,fontsize=size,color=color,weight=weight,va="top",linespacing=1.45)
    fig=page(1,"Experiment and acquisition design","Widefield NV correlation spectroscopy | saved protocol and completed-shot metadata")
    cards=[
      ("NV centers",f"{n} measured / {np.sum(result['selected'])} selected"),
      ("Field / expected 13C",f"{p['field_g']:g} G / {p['larmor_hz']/1000:.3f} kHz"),
      ("Sensing blocks",f"{p['duration_us']:g} us each; pi / pi/2 = {p['pi_ns']}/{p['pi2_ns']} ns"),
      ("Randomized masks",f"{len(masks)} used; {p.get('mask_mode','not recorded')}"),
      ("Samples / phase settings",f"{len(rows)} mask-delay tuples / {len(p['steps'])} phase settings"),
      ("Storage delay",f"{lags.min():g}-{lags.max():g} us (sampled)"),
      ("Acquisition",f"{len(batches)} saved batches; {sum(b['completed_runs'] for b in batches)} batch-runs" if batches else f"{result['completed_runs']} completed runs"),
      ("Signal / reference statistics",f"{shot_label} signal shots/phase; {result['reference_shots_per_state']:,} refs/state/NV"),
    ]
    for j,(label,value) in enumerate(cards):
        x=.065+(j%2)*.46; y=.82-(j//2)*.088
        txt(fig,x,y,label,9,"#64748b","bold")
        txt(fig,x,y-.024,value,12)
    txt(fig,.065,.452,"What is measured",13,weight="bold")
    txt(fig,.065,.414,
        "Two sensing blocks accumulate magnetic phase from the local field at each NV. The first block's phase\n"
        "is mapped to spin population during the storage interval; the second block converts phase memory\n"
        "back into a final population signal. Spin-to-charge conversion (SCC) and camera readout measure\n"
        "that population. Four storage/retrieval phases isolate the phase-correlated contribution.",11)
    txt(fig,.065,.282,"What is randomized?",13,weight="bold")
    self_pairs=all(r["r"]==r["s"] for r in rows)
    txt(fig,.065,.245,
        f"Saved design: {'same mask in both blocks (self-pairs)' if self_pairs else 'two-mask pairs'}; fixed mask bank and sampled delays.\n"
        "This is a sparse mask-delay design, not a full mask-by-delay grid or a different mask every shot.\n"
        "The acquisition order is shuffled within runs; all four phase settings are retained for each sample.\n"
        "The inversion estimates local temporal correlations, not correlations between different NVs.",11)
    txt(fig,.065,.105,"Source group(s): "+(", ".join(groups) or "unbatched"),9,"#475569")
    txt(fig,.065,.077,"Protocol SHA-256: "+str(p.get("sha256","not recorded")),8,"#475569")
    yield fig
    fig=page(2,"Pulse sequence and phase cycling","Actual QUA microwave phases; nominal pulse centers from the first saved mask-delay sample")
    # schematic, deliberately not a full hardware waveform
    ax=fig.add_axes([.065,.64,.87,.17]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off")
    labels=[("Prep\nSCC init",.07),("$R_y(\\pi/2)$",.085),("Mask r",.13),("$R_x(a\\pi/2)$",.105),("Storage\n$\\Delta$",.105),("$R_x(b\\pi/2)$",.105),("Mask s",.13),("$R_y(-\\pi/2)$",.095),("SCC\nreadout",.085)]
    gap=.008;scale=(1-gap*(len(labels)-1))/sum(w for _,w in labels);x=0
    for j,(label,w) in enumerate(labels):
        w*=scale;face="#dbeafe" if j in (2,6) else ("#fef3c7" if j==4 else "#f1f5f9")
        ax.add_patch(FancyBboxPatch((x,.38),w,.43,boxstyle="round,pad=0.004",facecolor=face,edgecolor="#94a3b8",linewidth=.7))
        ax.text(x+w/2,.595,label,ha="center",va="center",fontsize=10)
        if j<len(labels)-1:ax.annotate("",(x+w+gap,.595),(x+w,.595),arrowprops={"arrowstyle":"->","lw":.8})
        x+=w+gap
    ax.text(.5,.18,"Schematic only; optical operations and hardware timing corrections omitted.  a,b = +/-1.",ha="center",fontsize=9,color="#475569")
    row=rows[0];T=p["duration_us"];d=row["lag_ns"]/1000
    ax=fig.add_axes([.09,.45,.83,.13])
    for k,start in [(row["r"],0),(row["s"],T+d+2*p["pi2_ns"]/1000)]:
        centers=np.array(p["masks"][k]["pulse_centers_ns"])/1000
        edges=np.r_[0,centers,T]+start
        ax.stairs((-1.)**np.arange(len(edges)-1),edges,baseline=None,color="#2563eb",linewidth=1.8)
        for c in centers:ax.axvline(start+c,ymin=.2,ymax=.8,color="#94a3b8",lw=.65,ls=":")
        ax.text(start+T/2,1.12,k,ha="center",fontsize=9)
    ax.set(xlabel="Nominal time from first sensing block (us)",ylabel="y(t)",ylim=(-1.5,1.6))
    ax.set_yticks([-1,1]);ax.spines[["top","right"]].set_visible(False)
    txt(fig,.065,.383,f"Example sample {row.get('sample_id',0)}: {row['r']} / {row['s']}, storage delay {d:g} us. Two X pi pulses per block for this design.",9,"#475569")
    txt(fig,.065,.338,"Signed normalization and four-phase combination",13,weight="bold")
    txt(fig,.07,.294,r"$D_i=A_i-B_i,\qquad M_i^{ab}=(2S_i^{ab}-A_i-B_i)/D_i$",15)
    txt(fig,.07,.241,r"$G_{ij}=\frac{1}{4}\sum_{a,b=\pm1} ab\,M_i^{ab}=\frac{M_i^{++}-M_i^{+-}-M_i^{-+}+M_i^{--}}{4}$",15)
    txt(fig,.065,.177,
        "S = mean signal counts for each setting. A and B = even/odd reference means pooled across all completed\n"
        "settings and batches. The four stored phase weights are +1, -1, -1, +1. The signed denominator is retained.\n"
        "Only complete runs enter the average. A near-zero D amplifies noise; the selected ensemble applies a\n"
        "reference magnitude and polarity cut, while the weighted ensemble uses D squared across defined NVs.",10)
    yield fig
    fig=page(3,"From correlations to a noise spectrum","Weak-phase, stationary classical forward model | nonnegative regularized least squares")
    txt(fig,.065,.815,"1  Filter response and forward model",13,weight="bold")
    txt(fig,.08,.766,r"$Y_r(f)=\frac{1}{T}\int_0^T y_r(t)e^{i2\pi ft}\,dt,\qquad d_j=T+\Delta_j+2t_{\pi/2}$",16)
    txt(fig,.08,.688,r"$A_{jk}=\mathrm{Re}[Y_r^*(f_k)Y_s(f_k)e^{i2\pi f_k d_j}],\qquad g_{ij}\simeq c_i+s\sum_k A_{jk}p_{ik}$",15)
    txt(fig,.065,.62,"The filter uses ideal instantaneous pi pulses; the saved nominal mask centers define y(t).",10)
    txt(fig,.065,.572,"2  Constrained inversion",13,weight="bold")
    txt(fig,.08,.523,r"$\min_{c_i,\;p_i\geq0}\;\|c_i\mathbf{1}+sA p_i-g_i\|_2^2+\lambda\|A\|_2^2\|L p_i\|_2^2$",16)
    txt(fig,.065,.453,
        f"L is the second-difference matrix. Sign s = {recon['sign']:+d} (requires independent calibration); lambda = {recon['regularization']:g}.\n"
        f"{len(f)} frequency bins, {f[0]:g}-{f[-1]:g} kHz; centered rank {recon['rank']}/{len(f)}, condition number {recon['condition_number']:.2f}.\n"
        "The fitted offset is unrestricted; bin powers cannot be negative. The inversion uses every sample equally.",10)
    txt(fig,.065,.337,"3  How to read the individual NV plots",13,weight="bold")
    txt(fig,.065,.298,
        f"Left: discrete spectral bin powers (bars); the orange dashed line is expected 13C at {p['larmor_hz']/1000:.2f} kHz.\n"
        f"The highlighted bar is its nearest grid bin ({dd['carbon_bin_khz']:g} kHz). Each NV has its own y-axis.\n"
        "Right: measured and predicted signed correlations, both shown as points because sample order is not time.\n"
        "Axes include the zero baseline without clipping. Near-zero bins reflect the nonnegative fit; noisy data can\n"
        "produce weak or spurious peaks. RMSE and R-squared describe fit quality, not statistical significance.",10)
    txt(fig,.065,.145,"Interpretation limits",12,weight="bold",color="#9a3412")
    txt(fig,.065,.111,
        "Relative phase-variance bin powers, not calibrated magnetic PSD. Finite-pulse effects, quantum bath dynamics,\n"
        "uncertainty, batch-dependent offsets and sign calibration are not resolved by this model. A peak alone is not a detection.",10)
    yield fig


def save_extended_nv_report(result, recon, diagnostics, output, ensemble_fig, reference_fig,
                   per_page=4):
    """Save one PDF through the same NAS backend as dm.save_figure.
    All NVs are included, even if excluded from the selected ensemble.
    """
    p = result["protocol"]
    f = recon["f_hz"]/1000
    g = result["G"]
    selected = np.asarray(result["selected"], bool)
    defined = np.asarray(result["defined"], bool)
    contrast = np.asarray(result["contrast"], float)
    dd = diagnostics
    carbon = dd["carbon_bin_khz"]
    larmor = p["larmor_hz"]/1000
    n = len(g)
    selected_peak = selected & np.isfinite(dd["individual_peak_khz"])
    at_carbon = np.isclose(dd["individual_peak_khz"], carbon)
    groups = sorted({b["group_id"] for b in result.get("batch_records", [])})
    group_label = ", ".join(groups) or "unbatched"
    batch_records = result.get("batch_records", [])
    simulation_figs=list(simulation_pages(result,recon))
    n_sim=len(simulation_figs)
    n_pages = 6 + n_sim + (n+per_page-1)//per_page
    stream = BytesIO()
    def footer(fig, page):
        fig.text(.02,.012, f"Multimask RQS | {group_label} | sign {recon['sign']:+d} | lambda {recon['regularization']:g}",
                 fontsize=8,color="#475569")
        fig.text(.98,.012,f"{page} / {n_pages}",ha="right",fontsize=8,color="#475569")
    with PdfPages(stream, metadata={"Title":"Multimask RQS - Individual NV reconstruction",
                 "Subject":"Relative spectral powers, ensemble and individual fits"}) as pdf:
        for number, method_fig in enumerate(methods_pages(result, recon, dd), 1):
            footer(method_fig,number);pdf.savefig(method_fig);plt.close(method_fig)
        # Preserve the existing summary and reference figures in the same report.
        footer(ensemble_fig,4)
        pdf.savefig(ensemble_fig)
        footer(reference_fig,5)
        pdf.savefig(reference_fig)
        fig, ax = plt.subplots(2, 2, figsize=(12,8.5))
        fig.subplots_adjust(left=.09,right=.94,bottom=.10,top=.82,wspace=.35,hspace=.42)
        fig.suptitle("Individual NV diagnostics | all NVs",fontsize=17,y=.97)
        fig.text(.09,.905,
            f"{n} NVs | {selected.sum()} selected | {defined.sum()} defined | "
            f"{np.sum(at_carbon & selected)}/{np.sum(selected_peak)} selected NVs with maximum at {carbon:g} kHz",
            fontsize=11)
        fig.text(.09,.875,"Peak counts are descriptive, not significance tests; weak-reference NVs are retained but flagged.",fontsize=9)
        pix=dd["nv_pixels"]
        for a, val, title, label in [
            (ax[0,0],np.abs(contrast),"Reference contrast | all NVs","|A-B| (photons)"),
            (ax[0,1],dd["individual_carbon_bin_power"],f"{carbon:g} kHz bin | selected NVs","Relative bin power")]:
            good=np.isfinite(val) & np.isfinite(pix).all(axis=1)
            if a is ax[0,1]:good &= selected
            a.scatter(pix[~good,0],pix[~good,1],marker="x",c="#a0a0a0",s=16)
            if good.any():
                im=a.scatter(pix[good,0],pix[good,1],c=val[good],s=24,cmap="viridis")
                fig.colorbar(im,ax=a,label=label)
            a.set(xlabel="Camera x (pixels)",ylabel="Camera y (pixels)",title=title)
            a.set_aspect("equal",adjustable="datalim");a.invert_yaxis()
        counts=[np.sum(selected_peak & np.isclose(dd["individual_peak_khz"], v)) for v in f]
        ax[1,0].bar(f,counts,width=.8*np.min(np.diff(f)),color="#2563eb")
        ax[1,0].axvline(larmor,ls="--",color="#b45309",label=f"Expected {larmor:.2f} kHz")
        ax[1,0].set(xlabel="Largest spectral bin (kHz)",ylabel="Selected NV count",title="Distribution of individual peak frequencies")
        ax[1,0].legend(fontsize=8)
        ax[1,1].scatter(np.abs(contrast[selected]),dd["individual_r2"][selected],s=16,label="Selected")
        ax[1,1].scatter(np.abs(contrast[~selected]),dd["individual_r2"][~selected],s=18,marker="x",label="Excluded")
        ax[1,1].axhline(0,color="#888888",lw=.8)
        ax[1,1].set(xlabel="Absolute reference contrast (photons)",ylabel="R-squared",title="Individual fit quality")
        ax[1,1].legend(fontsize=8)
        footer(fig,6);pdf.savefig(fig);plt.close(fig)
        for j,sim_fig in enumerate(simulation_figs,7):
            footer(sim_fig,j);pdf.savefig(sim_fig);plt.close(sim_fig)
        for start in range(0,n,per_page):
            stop=min(start+per_page,n)
            fig,axes=plt.subplots(per_page,2,figsize=(13,10),squeeze=False)
            fig.subplots_adjust(left=.075,right=.975,bottom=.075,top=.88,hspace=.78,wspace=.27)
            fig.suptitle(f"Individual NV spectra and correlation fits | NV {start:03d}-{stop-1:03d}",
                         y=.97,fontsize=16)
            fig.text(.075,.935,"Left: discrete bin powers (independent y-scales). Right: measured and fitted signed correlations (sample order).",
                     fontsize=9)
            for row in range(per_page):
                i=start+row
                a,b=axes[row]
                if i>=n:
                    a.axis("off");b.axis("off");continue
                flag="SELECTED" if selected[i] else ("WEAK / EXCLUDED" if defined[i] else "UNDEFINED / EXCLUDED")
                color="#166534" if selected[i] else "#9a3412"
                spec=recon["individual"][i,1:]
                name=dd["nv_names"][i]
                peak=dd["individual_peak_khz"][i]
                peak_text=f"{peak:.1f} kHz" if np.isfinite(peak) else "n/a"
                a.set_title(f"NV {i:03d} | {flag} | D={contrast[i]:.3f} | peak {peak_text}",loc="left",fontsize=9,color=color)
                colors = ["#d97706" if np.isclose(v,carbon) else "#2563eb" for v in f]
                a.bar(f,spec,width=.78*np.min(np.diff(f)),color=colors,linewidth=0)
                a.axhline(0,color="#64748b",lw=.65)
                finite_spec=spec[np.isfinite(spec)]
                ymax=float(np.max(finite_spec)) if finite_spec.size else 0.
                ymax=ymax if ymax>0 else 1.
                a.set_ylim(-.06*ymax,1.19*ymax)
                a.axvline(larmor,ls="--",lw=1,color="#b45309")
                a.set(xlabel="Frequency (kHz)",ylabel="Rel. power")
                a.set_xlim(f[0]-.5*(f[1]-f[0]),f[-1]+.5*(f[1]-f[0]))
                a.grid(alpha=.18)
                batches=" / ".join(f"{q['contrast'][i]:.2f}" for q in batch_records)
                r2=dd["individual_r2"][i];rmse=dd["individual_rmse"][i]
                b.set_title(f"RMSE={rmse:.3g} | R2={r2:.3f} | batch D: {batches or 'n/a'}",
                            fontsize=8,loc="left")
                b.plot(g[i],".",ms=2.7,color="#475569",label="Measured")
                b.plot(dd["individual_predicted"][i],".",ms=3.2,color="#ea580c",label="Fit")
                b.axhline(0,color="#64748b",lw=.65)
                vals=np.r_[g[i],dd["individual_predicted"][i],0.]
                vals=vals[np.isfinite(vals)]
                lo,hi=(float(vals.min()),float(vals.max())) if vals.size else (-1.,1.)
                margin=max((hi-lo)*.08,1e-9)
                b.set_ylim(lo-margin,hi+margin)
                b.set(xlabel="Mask-delay sample index",ylabel="Correlation")
                b.grid(alpha=.18)
                if row==0:b.legend(fontsize=7,loc="best")
                a.tick_params(labelsize=8);b.tick_params(labelsize=8)
                a.xaxis.label.set_size(8);a.yaxis.label.set_size(8)
                b.xaxis.label.set_size(8);b.yaxis.label.set_size(8)
                # Keep the full saved NV identity visible without long axis titles.
                a.text(.99,.96,f"{name} | P({carbon:g})={dd['individual_carbon_bin_power'][i]:.3g}",transform=a.transAxes,ha="right",va="top",fontsize=6.5,color="#64748b")
            footer(fig,7+n_sim+start//per_page)
            pdf.savefig(fig);plt.close(fig)
        assert pdf.get_pagecount()==n_pages
    pdf_path=Path(output).with_suffix(".pdf")
    dm.cloud.upload(pdf_path,stream.getbuffer())
    return pdf_path,n_pages

# Default compact PDF. The previous detailed methods/simulation appendix remains
# available as save_extended_nv_report; reconstruction and NPZ are unchanged.
from analysis.sc_rqs_work.sc_rqs_compact_report import save_sparse_report as save_nv_report
