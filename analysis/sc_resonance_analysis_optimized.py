# -*- coding: utf-8 -*-
"""
Clean wide-field ESR analysis.

Main features
-------------
- Preserves the historical file_ids block from the original script.
- Loads/combines multiple resonance files efficiently.
- Converts count arrays to float32 before reductions to avoid float16 overflow.
- Fits every NV to the same two-Voigt model using conservative multi-start fitting.
- Saves ALL requested plots as PDF.
- Produces:
    1. all-NV spectra + fits in one overlay plot
    2. resonance heatmap
    3. one combined fit-parameter scatter dashboard
    4. optional individual parameter-scatter PDFs
    5. frequency/splitting histograms
    6. SNR overview
    7. optional all-NV fit pages in ONE multipage PDF
- Fits all NVs first, then filters by user-specified resonance centers/cutoff.
- Saves all and filtered fitted parameters to CSV.
- Saves regular/scatter figures as high-resolution PNG.
- Saves only list-style multipage outputs as high-quality PDF.

Author: Saroj Chand
Cleaned/extended with ChatGPT
"""

from __future__ import annotations

import csv
import hashlib
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from networkx import johnson
import numpy as np
from joblib import Parallel, delayed, parallel_backend
from matplotlib.backends.backend_pdf import PdfPages
from scipy.optimize import least_squares


from utils import data_manager as dm
from utils import kplotlib as kpl
from utils import widefield


# ============================================================================
# USER SETTINGS
# ============================================================================

N_JOBS = 12
FIT_VERBOSE = 5
FIT_CACHE = True

# Bump this whenever the fitter changes so stale cached fits are not reused.
FIT_CACHE_VERSION = "paired_voigt_v6"

# Conservative multi-start settings. Frequencies below are specified in MHz
# and automatically converted when the dataset frequency axis is in GHz.
FIT_WIDTH_STARTS_MHZ = (5.0, 8.0, 12.0)
FIT_MIN_WIDTH_MHZ = 2.5
# Blind model-order selection: no imposed resonance frequencies or peak count.
FIT_BIC_EXTRA = 2.0
FIT_PEAK_STARTS = 4
FIT_PAIR_MIDPOINT_TOL_MHZ = 8.0
FIT_SECOND_PAIR_MIN_SIGMA = 2.0
FIT_LOW_REFERENCE_EXPLORATORY = True
SHOW_ORIENTATION_GUIDES = False
FIT_MAX_WIDTH_MHZ = 30.0
FIT_SMOOTH_POINTS = 3

# Dense-curve guard: reject candidates with large unmeasured overshoot.
FIT_SPIKE_ALLOWANCE = 0.25
FIT_DENSE_POINTS_MIN = 2001
FIT_MIN_REF_CONTRAST = 0.03
FIT_MIN_REF_SIGMA = 0.0
# Reference quality controls trusted fitting, not visibility of measured traces.
PLOT_ALL_MEASURED_NVS = True
DISPLAY_REF_FLOOR = 0.03

# Plot switches
SAVE_PNG = True
SAVE_LIST_PLOTS_AS_PDF = True
SHOW_PLOTS = True

# Output quality
PNG_DPI = 300
PDF_DPI = 300

PLOT_ALL_NV_OVERLAY = True
PLOT_HEATMAP = True
PLOT_PARAMETER_DASHBOARD = True
PLOT_INDIVIDUAL_PARAMETER_PDFS = True
PLOT_HISTOGRAMS = True
PLOT_SNR_OVERVIEW = True

# Optional detailed per-NV fits.
# This puts the selected individual fits into ONE multipage PDF.
PLOT_INDIVIDUAL_FITS_PDF = True
FITS_PER_PAGE = 12
FIT_GRID_COLS = 3

# ---------------------------------------------------------------------------
# RESONANCE-PEAK FILTER
# ---------------------------------------------------------------------------
# Peaks identified from the SNR overview (GHz).
RESONANCE_TARGETS_GHZ = (
    2.79236,
    2.95223,
    # 2.7539,
    # 2.7773,
    # 2.8212,
    # 2.8421,
    # 2.9195,
    # 2.9370,
    # 2.9758,
    # 2.9906,
)

# Main knob to edit:
# An individual fitted center is considered a match when its nearest target
# is within this distance.
RESONANCE_FILTER_CUTOFF_MHZ = 8.0

# "both"   -> BOTH fitted centers f1 and f2 must match one of the target peaks.
# "either" -> at least ONE fitted center must match.
RESONANCE_FILTER_MODE = "both"

# Usually desirable for a genuine two-peak ESR fit: do not allow f1 and f2
# to map to the exact same target resonance.
REQUIRE_DISTINCT_TARGETS = True

# Downstream PDFs are made from the filtered NVs.
# The comparison overlay/diagnostic plots still retain the full population
# for context.
USE_RESONANCE_FILTER_FOR_PLOTS = True

# Optional legacy splitting classification retained for comparison.
SPLIT_TARGETS_GHZ = (0.135, 0.212)
SPLIT_TOL_GHZ = 0.015

# Robust plotting
SCATTER_ALPHA = 0.65
SCATTER_SIZE = 12
HIST_BINS = 35


# NV selection for plots/PDFs:
#   None -> include ALL NVs
#   list -> include only those original NV indices
MANUAL_FILTERED_INDICES = [
    0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45,
    47, 48, 49, 50, 51, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 66, 67, 68, 69, 71, 72, 73, 74, 75, 76,
    77, 78, 79, 81, 82, 83, 84, 85, 86, 88, 89, 90, 91, 92,
    93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105,
    106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117,
    118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129,
    130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141,
    142, 143, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154,
    155, 156, 157, 158, 159, 161, 162, 163, 164, 165, 166, 167,
    168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179,
    180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
    192, 194, 195, 197, 198, 199, 200, 201, 202, 203, 204, 205,
    206, 207, 208, 209, 210, 211,
]

FILTERED_INDICES = None  # None = all NVs
# FILTERED_INDICES = MANUAL_FILTERED_INDICES  # use manual subset instead


def resolve_filtered_indices(num_nvs):
    """Return valid original NV indices selected for plotting/output."""
    if FILTERED_INDICES is None:
        return np.arange(num_nvs, dtype=int)

    inds = np.asarray(FILTERED_INDICES, dtype=int)
    inds = inds[(inds >= 0) & (inds < num_nvs)]
    return np.unique(inds)
# ============================================================================
# FIT MODEL
# ============================================================================

def norm_voigt(freq, g_width, l_width, center):
    """Peak-normalized Voigt; all four frequency quantities use the SAME units.
    The shared pulsed_resonance helper expects MHz widths with GHz centers,
    whereas this fitter stores widths in native axis units already.
    """
    # Import inside the worker: scipy ufuncs must not be serialized from __main__
    # by loky/cloudpickle when this script is launched directly on Windows.
    from scipy.special import voigt_profile
    return voigt_profile(np.asarray(freq, float) - center, g_width, l_width) / voigt_profile(0.0, g_width, l_width)


def two_voigt(freq, amp1, amp2, center1, center2, width, bg_offset):
    """Two equal-width normalized Voigt peaks plus a constant background."""
    freq = np.asarray(freq, dtype=float)
    return (
        amp1 * norm_voigt(freq, width, width, center1)
        + amp2 * norm_voigt(freq, width, width, center2)
        + bg_offset
    )


def _safe_sigma(ste):
    """Replace zero/non-finite STE values so weighted residuals stay finite."""
    ste = np.asarray(ste, dtype=float)
    finite_positive = ste[np.isfinite(ste) & (ste > 0)]
    fallback = np.nanmedian(finite_positive) if finite_positive.size else 1.0
    if not np.isfinite(fallback) or fallback <= 0:
        fallback = 1.0
    return np.where(np.isfinite(ste) & (ste > 0), ste, fallback)


def residuals_fn(params, freq, y, yste):
    return (np.asarray(y, float) - two_voigt(freq, *params)) / _safe_sigma(yste)


def _frequency_units_and_width_guess(freqs):
    """
    Infer whether the frequency axis is GHz-like or MHz-like.
    Return a sensible initial 5-MHz width in native units.
    """
    med = float(np.nanmedian(np.abs(freqs)))
    if med < 100.0:       # ~2.87 -> GHz
        return "GHz", 0.005
    return "MHz", 5.0     # ~2870 -> MHz


def multi_voigt(freq, baseline, peaks):
    """Positive, independently broadened peaks in native axis units."""
    freq = np.asarray(freq, dtype=float)
    result = np.full(freq.shape, baseline, dtype=float)
    for amp, center, width in np.asarray(peaks, dtype=float).reshape(-1, 3):
        result += amp * norm_voigt(freq, width, width, center)
    return result


def fit_one_nv(nv_idx, freqs, avg_counts, avg_counts_ste, freqs_dense):
    """One free doublet, optionally two nested doublets. No fixed peak centers."""
    from scipy.special import voigt_profile
    ffull=np.asarray(freqs,float);yfull=np.asarray(avg_counts[nv_idx],float)
    efull=_safe_sigma(avg_counts_ste[nv_idx])
    valid=np.isfinite(ffull)&np.isfinite(yfull)&np.isfinite(efull)
    def empty(message):
        return dict(nv_idx=nv_idx,success=False,message=message,popt=np.full(6,np.nan),
                    peaks=np.empty((0,3)),baseline=np.nan,bic=np.nan,n_peaks=0,
                    pair_ids=np.empty(0,int),pair_supported=False,
                    fit_dense=np.full_like(freqs_dense,np.nan,dtype=float),
                    fit_at_data=np.full_like(ffull,np.nan),chi2=np.nan,
                    red_chi2=np.nan,rms_resid=np.nan,nfev=0)
    if valid.sum()<8:return empty("too few finite samples")
    order=np.argsort(ffull[valid]);f=ffull[valid][order]
    y=yfull[valid][order];e=efull[valid][order]
    scale=1000. if _frequency_units_and_width_guess(f)[0]=="GHz" else 1.
    origin=f[0];x=(f-origin)*scale;span=x[-1];mid=span/2
    spacing=np.diff(np.unique(x))
    if not spacing.size:return empty("invalid frequency axis")
    step=float(np.median(spacing));wmin=max(FIT_MIN_WIDTH_MHZ,.2*step)
    wmax=min(FIT_MAX_WIDTH_MHZ,span/2)
    if wmax<=wmin:return empty("scan cannot resolve width")
    ymin,ymax=float(y.min()),float(y.max());yrange=max(ymax-ymin,1e-8)
    weight=1/e**2;total=weight.sum();base=float(weight@y/total)
    null_chi=float(np.sum(((y-base)/e)**2));nfev=0
    guard=np.linspace(0,span,max(FIT_DENSE_POINTS_MIN,16*len(x)))
    centers=np.linspace(0,span,max(2*len(x)-1,3))
    widths=np.unique(np.clip([wmin,*FIT_WIDTH_STARTS_MHZ,wmax],wmin,wmax))
    cg,wg=np.meshgrid(centers,widths,indexing="ij");cg=cg.ravel();wg=wg.ravel()
    T=voigt_profile(x[None,:]-cg[:,None],wg[:,None],wg[:,None])/voigt_profile(0,wg,wg)[:,None]
    T0=T-(T@weight/total)[:,None]
    den=np.sqrt(np.maximum((T0*T0)@weight,1e-20))
    def model(xx,p):
        a,b,l,h,w=p[1:].reshape(-1,5).T
        c=np.r_[l,h];aa=np.r_[a,b];ww=np.r_[w,w]
        V=voigt_profile(xx[None,:]-c[:,None],ww[:,None],ww[:,None])/voigt_profile(0,ww,ww)[:,None]
        return p[0]+aa@V
    def seeds(resid,old=None):
        score=T0@(weight*resid)/den
        if old is not None:
            prev=old[1:].reshape(-1,5);cs=np.r_[prev[:,2],prev[:,3]]
            score[np.min(abs(cg[:,None]-cs[None,:]),axis=1)<max(step*.8,wmin)]=-np.inf
        groups=[]
        for side in [cg<mid,cg>mid]:
            indices=np.flatnonzero(side);indices=indices[np.argsort(score[indices])[::-1]]
            keep=[]
            for i in indices:
                if not np.isfinite(score[i]):continue
                if any(abs(cg[i]-cg[j])<step*.8 for j in keep):continue
                keep.append(i)
                if len(keep)>=FIT_PEAK_STARTS:break
            groups.append(keep)
        cand=[]
        for i in groups[0]:
            for j in groups[1]:
                if old is not None:
                    prev=old[1:].reshape(-1,5)[0]
                    if abs((cg[i]+cg[j]-prev[2]-prev[3])/2)>FIT_PAIR_MIDPOINT_TOL_MHZ+step:continue
                a=max(score[i]/den[i],yrange*.02);b=max(score[j]/den[j],yrange*.02)
                cand.append((score[i]+score[j],np.array([a,b,cg[i],cg[j],(wg[i]+wg[j])/2])))
        cand.sort(key=lambda v:v[0],reverse=True)
        return [v[1] for v in cand[:max(6,FIT_PEAK_STARTS)]]
    def solve(starts,k):
        nonlocal nfev
        epsmid=max(1e-7,span*1e-8)
        lower=np.r_[ymin-yrange,np.tile([0,0,0,mid+epsmid,wmin],k)]
        upper=np.r_[ymax+yrange,np.tile([4*yrange,4*yrange,mid-epsmid,span,wmax],k)]
        best=None
        for p0 in starts:
            eps=np.maximum((upper-lower)*1e-10,1e-12);p0=np.clip(p0,lower+eps,upper-eps)
            try:q=least_squares(lambda p:(model(x,p)-y)/e,p0,bounds=(lower,upper),x_scale="jac",max_nfev=350)
            except (ValueError,RuntimeError,FloatingPointError):continue
            nfev+=q.nfev
            if not q.success or not np.isfinite(q.x).all():continue
            pk=q.x[1:].reshape(-1,5);cs=np.r_[pk[:,2],pk[:,3]]
            if k==2:
                if (pk[0,2]-pk[1,2])*(pk[0,3]-pk[1,3])>=0:continue
                if abs(np.diff((pk[:,2]+pk[:,3])/2)[0])>FIT_PAIR_MIDPOINT_TOL_MHZ:continue
                if min(abs(np.diff(pk[:,2])[0]),abs(np.diff(pk[:,3])[0]))<max(step*.75,wmin*.5):continue
            v=model(np.r_[guard,cs],q.x)
            if v.max()>ymax+FIT_SPIKE_ALLOWANCE*yrange or v.min()<ymin-FIT_SPIKE_ALLOWANCE*yrange:continue
            chi=float(2*q.cost);bic=chi+(1+5*k)*np.log(len(x))
            amps=np.r_[pk[:,0],pk[:,1]];ww=np.r_[pk[:,4],pk[:,4]]
            templates=voigt_profile(x[None,:]-cs[:,None],ww[:,None],ww[:,None])/voigt_profile(0,ww,ww)[:,None]
            design=np.c_[np.ones(len(x)),templates.T]/e[:,None]
            cov=np.linalg.pinv(design.T@design)
            ase=np.sqrt(np.maximum(np.diag(cov)[1:],1e-20))*max(1.,np.sqrt(chi/max(1,len(x)-len(q.x))))
            significant=bool(np.all(amps>=FIT_SECOND_PAIR_MIN_SIGMA*ase))
            if k==2 and not significant:continue
            if best is None or bic<best[0]:best=(bic,chi,q.x,significant)
        return best
    first=seeds(y-base)
    li=np.flatnonzero(x<mid);hi=np.flatnonzero(x>mid)
    if not len(li) or not len(hi):return empty("missing scan half")
    l=x[li[np.argmax(y[li])]];h=x[hi[np.argmax(y[hi])]]
    for w in [wmin,5.,8.]:first.append(np.array([yrange*.6,yrange*.6,l,h,np.clip(w,wmin,wmax)]))
    best=solve([np.r_[base,v] for v in first],1)
    if best is None:return empty("no spike-free pair")
    bic,chi,p,significant=best
    if len(x)>=14:
        second=solve([np.r_[p,v] for v in seeds(y-model(x,p),p)],2)
        if second is not None and second[0]<bic-FIT_BIC_EXTRA:bic,chi,p,significant=second
    pk=p[1:].reshape(-1,5);pk=pk[np.argsort(-(pk[:,0]+pk[:,1]))]
    peaks=[];pair_ids=[]
    for j,(al,ah,l,h,w) in enumerate(pk,1):
        peaks.extend([[al,origin+l/scale,w/scale],[ah,origin+h/scale,w/scale]]);pair_ids.extend([j,j])
    peaks=np.array(peaks);pair_ids=np.array(pair_ids);order=np.argsort(peaks[:,1]);peaks=peaks[order];pair_ids=pair_ids[order]
    al,ah,l,h,w=pk[0];legacy=np.array([al,ah,origin+l/scale,origin+h/scale,w/scale,p[0]])
    supported=bool(significant and null_chi+np.log(len(x))-bic>FIT_BIC_EXTRA)
    fitted=multi_voigt(ffull,p[0],peaks)
    return dict(nv_idx=nv_idx,success=True,message=f"{len(pk)} pair(s); supported={supported}",
                popt=legacy,peaks=peaks,pair_ids=pair_ids,pair_supported=supported,
                baseline=float(p[0]),bic=float(bic),n_peaks=len(peaks),
                fit_dense=multi_voigt(freqs_dense,p[0],peaks),fit_at_data=fitted,
                chi2=float(chi),red_chi2=float(chi/max(1,len(x)-len(p))),
                rms_resid=float(np.sqrt(np.mean((yfull[valid]-fitted[valid])**2))),nfev=int(nfev))


# ============================================================================
# CACHE
# ============================================================================

def _cache_key(file_id, num_nvs, freqs):
    payload = (
        FIT_CACHE_VERSION
        + "|"
        + str(file_id)
        + f"|N={num_nvs}|"
        + f"|width_starts_mhz={FIT_WIDTH_STARTS_MHZ}"
        + f"|width_bounds_mhz={FIT_MIN_WIDTH_MHZ},{FIT_MAX_WIDTH_MHZ}"
        + f"|spike_allowance={FIT_SPIKE_ALLOWANCE}|dense={FIT_DENSE_POINTS_MIN}"
        + f"|reference={FIT_MIN_REF_CONTRAST},{FIT_MIN_REF_SIGMA}|exploratory={FIT_LOW_REFERENCE_EXPLORATORY}|display={DISPLAY_REF_FLOOR}"
        + f"|bic={FIT_BIC_EXTRA}|starts={FIT_PEAK_STARTS}|pair_mid={FIT_PAIR_MIDPOINT_TOL_MHZ}|second_sigma={FIT_SECOND_PAIR_MIN_SIGMA}"
        + np.array2string(np.asarray(freqs, dtype=float), precision=10)
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _cache_path(file_id, num_nvs, freqs):
    cache_dir = Path(__file__).resolve().parent / ".resonance_fit_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"resonance_fit_{_cache_key(file_id, num_nvs, freqs)}.npz"


def save_fit_cache(path, fit_results):
    params = np.vstack([r["popt"] for r in fit_results])
    peak_offsets = np.r_[0,np.cumsum([len(r["peaks"]) for r in fit_results])]
    all_peaks = np.concatenate([r["peaks"] for r in fit_results],axis=0)
    fit_dense = np.vstack([r["fit_dense"] for r in fit_results])
    fit_at_data = np.vstack([r["fit_at_data"] for r in fit_results])
    success = np.asarray([r["success"] for r in fit_results], dtype=bool)
    chi2 = np.asarray([r["chi2"] for r in fit_results], dtype=float)
    red_chi2 = np.asarray([r["red_chi2"] for r in fit_results], dtype=float)
    rms_resid = np.asarray([r["rms_resid"] for r in fit_results], dtype=float)
    nfev = np.asarray([r["nfev"] for r in fit_results], dtype=int)

    np.savez_compressed(
        path,
        params=params,
        peak_offsets=peak_offsets, all_peaks=all_peaks,
        all_pair_ids=np.concatenate([r["pair_ids"] for r in fit_results]),
        pair_supported=np.array([r["pair_supported"] for r in fit_results]),
        baseline=np.array([r["baseline"] for r in fit_results]),
        bic=np.array([r["bic"] for r in fit_results]),
        fit_dense=fit_dense,
        fit_at_data=fit_at_data,
        success=success,
        chi2=chi2,
        red_chi2=red_chi2,
        rms_resid=rms_resid,
        nfev=nfev,
    )


def load_fit_cache(path):
    data = np.load(path, allow_pickle=False)
    n = len(data["success"])
    out = []
    for i in range(n):
        out.append(
            {
                "nv_idx": i,
                "success": bool(data["success"][i]),
                "message": "loaded from cache",
                "popt": data["params"][i],
                "peaks": data["all_peaks"][data["peak_offsets"][i]:data["peak_offsets"][i+1]],
                "n_peaks": int(data["peak_offsets"][i+1]-data["peak_offsets"][i]),
                "pair_ids": data["all_pair_ids"][data["peak_offsets"][i]:data["peak_offsets"][i+1]],
                "pair_supported": bool(data["pair_supported"][i]),
                "baseline": float(data["baseline"][i]), "bic": float(data["bic"][i]),
                "fit_dense": data["fit_dense"][i],
                "fit_at_data": data["fit_at_data"][i],
                "chi2": float(data["chi2"][i]),
                "red_chi2": float(data["red_chi2"][i]),
                "rms_resid": float(data["rms_resid"][i]),
                "nfev": int(data["nfev"][i]),
            }
        )
    return out


# ============================================================================
# DATA LOADING
# ============================================================================

def split_blocks(counts, num_steps):
    """
    Original acquisition layout:
        [sig0 | sig1 | ref0 | ref1]
    Combine sig0/sig1 along repetition axis and interleave ref0/ref1.
    """
    counts = np.asarray(counts)
    adj_num_steps = num_steps // 4

    sig0 = counts[:, :, 0:adj_num_steps, :]
    sig1 = counts[:, :, adj_num_steps : 2 * adj_num_steps, :]
    ref0 = counts[:, :, 2 * adj_num_steps : 3 * adj_num_steps, :]
    ref1 = counts[:, :, 3 * adj_num_steps :, :]

    sig = np.concatenate((sig0, sig1), axis=3)

    ref = np.empty(
        (
            counts.shape[0],
            counts.shape[1],
            adj_num_steps,
            2 * counts.shape[3],
        ),
        dtype=counts.dtype,
    )
    ref[:, :, :, 0::2] = ref0
    ref[:, :, :, 1::2] = ref1

    return sig, ref


def load_and_combine(file_ids):
    sig_chunks = []
    ref_chunks = []
    combined_data = None
    nv_list = None
    freqs = None
    expected_num_steps = None

    for ind, file_id in enumerate(file_ids):
        print(f"\nLoading {ind + 1}/{len(file_ids)}: {file_id}")

        kwargs = dict(load_npz=True, use_cache=True)
        if isinstance(file_id, str):
            data = dm.get_raw_data(file_stem=file_id, **kwargs)
        else:
            data = dm.get_raw_data(file_id=file_id, **kwargs)

        if not data:
            print(f"  WARNING: no data found for {file_id}; skipping")
            continue

        this_nv_list = data["nv_list"]
        this_freqs = np.asarray(data["freqs"], dtype=float)
        this_num_steps = int(data["num_steps"])

        if combined_data is None:
            combined_data = data
            nv_list = this_nv_list
            freqs = this_freqs
            expected_num_steps = this_num_steps
        else:
            if len(this_nv_list) != len(nv_list):
                raise ValueError(
                    f"NV-count mismatch for {file_id}: "
                    f"{len(this_nv_list)} vs {len(nv_list)}"
                )
            if this_num_steps != expected_num_steps:
                raise ValueError(
                    f"num_steps mismatch for {file_id}: "
                    f"{this_num_steps} vs {expected_num_steps}"
                )
            if not np.allclose(this_freqs, freqs, rtol=0, atol=1e-12):
                raise ValueError(f"Frequency-axis mismatch for {file_id}")

        counts = np.asarray(data["counts"])[0]
        sig, ref = split_blocks(counts, this_num_steps)

        print(f"  sig={sig.shape} {sig.dtype}, ref={ref.shape} {ref.dtype}")
        sig_chunks.append(sig)
        ref_chunks.append(ref)

    if not sig_chunks:
        raise RuntimeError("No valid datasets were loaded.")

    sig_counts = np.concatenate(sig_chunks, axis=1)
    ref_counts = np.concatenate(ref_chunks, axis=1)

    # Important: reductions on float16 can overflow.
    sig_counts = np.asarray(sig_counts, dtype=np.float32)
    ref_counts = np.asarray(ref_counts, dtype=np.float32)

    print(
        f"\nCombined: {len(sig_chunks)} file(s), "
        f"sig={sig_counts.shape} {sig_counts.dtype}, "
        f"ref={ref_counts.shape} {ref_counts.dtype}"
    )

    return combined_data, nv_list, freqs, sig_counts, ref_counts


# ============================================================================
# CLASSIFICATION / PARAMETER EXTRACTION
# ============================================================================

def _to_ghz(values):
    """Return a float array in GHz, accepting either GHz-like or MHz-like input."""
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size and np.nanmedian(np.abs(finite)) > 100.0:
        return arr / 1000.0
    return arr


def _targets_in_native_units(values, targets_ghz=RESONANCE_TARGETS_GHZ):
    """
    Convert target GHz values into the same units as `values`
    so target markers work for GHz- or MHz-style datasets.
    """
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size and np.nanmedian(np.abs(finite)) > 100.0:
        return np.asarray(targets_ghz, dtype=float) * 1000.0
    return np.asarray(targets_ghz, dtype=float)


def build_resonance_filter(
    f1,
    f2,
    success,
    targets_ghz=RESONANCE_TARGETS_GHZ,
    cutoff_mhz=RESONANCE_FILTER_CUTOFF_MHZ,
    mode=RESONANCE_FILTER_MODE,
    require_distinct=REQUIRE_DISTINCT_TARGETS,
):
    """
    Match each fitted center to its nearest user-specified resonance.

    Returns
    -------
    dict containing:
        selected
        target1_ghz, target2_ghz
        error1_mhz, error2_mhz
        matched1, matched2
        target_index1, target_index2

    Notes
    -----
    - Matching is done in GHz internally.
    - 'both' is the recommended mode for this two-Voigt model.
    """
    f1g = _to_ghz(f1)
    f2g = _to_ghz(f2)
    targets = np.asarray(targets_ghz, dtype=float)
    cutoff_ghz = float(cutoff_mhz) / 1000.0

    d1 = np.abs(f1g[:, None] - targets[None, :])
    d2 = np.abs(f2g[:, None] - targets[None, :])

    # Make all-NaN / failed fits safe.
    d1[~np.isfinite(d1)] = np.inf
    d2[~np.isfinite(d2)] = np.inf

    idx1 = np.argmin(d1, axis=1)
    idx2 = np.argmin(d2, axis=1)

    err1_ghz = d1[np.arange(len(f1g)), idx1]
    err2_ghz = d2[np.arange(len(f2g)), idx2]

    matched1 = err1_ghz <= cutoff_ghz
    matched2 = err2_ghz <= cutoff_ghz

    if mode.lower() == "both":
        selected = matched1 & matched2
    elif mode.lower() == "either":
        selected = matched1 | matched2
    else:
        raise ValueError("RESONANCE_FILTER_MODE must be 'both' or 'either'.")

    if require_distinct:
        selected &= idx1 != idx2

    selected &= np.asarray(success, dtype=bool)

    target1 = targets[idx1]
    target2 = targets[idx2]

    # Failed fits should not appear to have meaningful assignments.
    bad1 = ~np.isfinite(f1g)
    bad2 = ~np.isfinite(f2g)
    target1 = target1.astype(float)
    target2 = target2.astype(float)
    target1[bad1] = np.nan
    target2[bad2] = np.nan

    return {
        "selected": selected,
        "target1_ghz": target1,
        "target2_ghz": target2,
        "error1_mhz": err1_ghz * 1000.0,
        "error2_mhz": err2_ghz * 1000.0,
        "matched1": matched1,
        "matched2": matched2,
        "target_index1": idx1,
        "target_index2": idx2,
    }


def extract_parameters(fit_results, avg_snr):
    params = np.vstack([r["popt"] for r in fit_results])

    amp1 = params[:, 0]
    amp2 = params[:, 1]
    f1 = params[:, 2]
    f2 = params[:, 3]
    width = params[:, 4]
    bg = params[:, 5]

    splitting = np.abs(f2 - f1)
    contrast = np.array([np.mean(r["peaks"][:,0]) if len(r["peaks"]) else np.nan for r in fit_results])
    center = 0.5 * (f1 + f2)

    success = np.asarray([r["success"] for r in fit_results], dtype=bool)
    red_chi2 = np.asarray([r["red_chi2"] for r in fit_results], dtype=float)
    rms_resid = np.asarray([r["rms_resid"] for r in fit_results], dtype=float)
    nfev = np.asarray([r["nfev"] for r in fit_results], dtype=int)

    snr_arr = np.asarray(avg_snr, dtype=float)
    if snr_arr.ndim == 1:
        snr_median = snr_arr.copy()
        snr_peak = np.abs(snr_arr)
    else:
        reduce_axes = tuple(range(1, snr_arr.ndim))
        snr_median = np.nanmedian(snr_arr, axis=reduce_axes)
        snr_peak = np.nanmax(np.abs(snr_arr), axis=reduce_axes)

    filt = build_resonance_filter(f1, f2, success)

    return {
        "nv_index": np.arange(len(f1), dtype=int),
        "amp1": amp1,
        "amp2": amp2,
        "f1": f1,
        "f2": f2,
        "center": center,
        "splitting": splitting,
        "width": width,
        "background": bg,
        "contrast": contrast,
        "success": success,
        "red_chi2": red_chi2,
        "rms_resid": rms_resid,
        "nfev": nfev,
        "snr_median": snr_median,
        "snr_peak": snr_peak,
        "filter_selected": filt["selected"],
        "nearest_target_f1_ghz": filt["target1_ghz"],
        "nearest_target_f2_ghz": filt["target2_ghz"],
        "f1_target_error_mhz": filt["error1_mhz"],
        "f2_target_error_mhz": filt["error2_mhz"],
        "f1_target_match": filt["matched1"],
        "f2_target_match": filt["matched2"],
    }


def subset_parameters(p, indices):
    """Subset array-like parameter entries while leaving scalar metadata alone."""
    indices = np.asarray(indices, dtype=int)
    n = len(p["nv_index"])
    out = {}

    for key, val in p.items():
        if isinstance(val, np.ndarray) and val.shape[:1] == (n,):
            out[key] = val[indices]
        else:
            out[key] = val

    return out


# ============================================================================
# OUTPUT DIRECTORY / SAVING
# ============================================================================

def make_output_dir(file_id):
    """
    Use Dioptric's data-manager path logic only to obtain the output folder.
    We then save actual .pdf/.csv files ourselves instead of allowing a
    default '.txt' suffix to be appended.
    """
    probe = Path(dm.get_file_path(__file__, "resonance_analysis_pdf", "probe"))
    out_dir = probe.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_id = str(file_id).replace("\\", "_").replace("/", "_").replace(":", "_")
    run_dir = out_dir / f"{timestamp}_{safe_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nPDF/CSV output directory:\n  {run_dir}")
    return run_dir


def save_png(fig, path):
    if SAVE_PNG:
        fig.savefig(path, format="png", dpi=PNG_DPI, bbox_inches="tight")
        print(f"Saved: {path}")


def save_pdf_list(fig, path):
    """
    Use PDF only for list-style / collection-style outputs when requested.
    """
    if SAVE_LIST_PLOTS_AS_PDF:
        fig.savefig(path, format="pdf", dpi=PDF_DPI, bbox_inches="tight")
        print(f"Saved: {path}")


# ============================================================================
# PLOTS
# ============================================================================

def plot_all_nv_overlay(
    freqs,
    avg_counts,
    freqs_dense,
    fit_results,
    p,
    out_dir,
):
    """
    One figure containing all NVs, with selected NVs highlighted.
    """
    fig, ax = plt.subplots(figsize=(10.5, 6.5))

    selected = np.asarray(p["filter_selected"], dtype=bool)

    # Full population as faint context.
    for nv_idx in range(len(avg_counts)):
        ax.plot(
            freqs,
            np.asarray(avg_counts[nv_idx], dtype=float),
            linewidth=0.35,
            alpha=0.08,
        )

    # Selected NVs highlighted.
    for nv_idx in np.flatnonzero(selected):
        ax.plot(
            freqs,
            np.asarray(avg_counts[nv_idx], dtype=float),
            linewidth=0.65,
            alpha=0.30,
        )

    # Selected-population median.
    if np.any(selected):
        # med = np.nanmedian(
        #     np.asarray(avg_counts, dtype=float)[selected],
        #     axis=0,
        # )
        # ax.plot(
        #     freqs,
        #     med,
        #     linewidth=2.5,
        #     label=f"Median selected (N={selected.sum()})",
        # )

        selected_fit_curves = np.asarray(
            [
                fit_results[i]["fit_dense"]
                for i in np.flatnonzero(selected)
                if fit_results[i]["success"]
            ],
            dtype=float,
        )
        # if selected_fit_curves.size:
        #     ax.plot(
        #         freqs_dense,
        #         np.nanmedian(selected_fit_curves, axis=0),
        #         linewidth=2.0,
        #         linestyle="--",
        #         label="Median selected fit",
        #     )

    # Mark the eight target resonances.
    target_native = _targets_in_native_units(freqs) if SHOW_ORIENTATION_GUIDES else []
    for target in target_native:
        ax.axvline(target, linestyle=":", linewidth=0.9, alpha=0.7)

    ax.set_xlabel("Frequency")
    ax.set_ylabel("Normalized NV population")
    ax.set_title(
        "All NV resonance traces with frequency-filtered NVs highlighted\n"
        f"cutoff={RESONANCE_FILTER_CUTOFF_MHZ:.1f} MHz, "
        f"mode={RESONANCE_FILTER_MODE}"
    )
    ax.grid(True, alpha=0.22)
    ax.legend()

    save_png(fig, out_dir / "01_all_nv_overlay_with_filtered_highlight.png")
    return fig


def plot_filtered_overlay(freqs, avg_counts, freqs_dense, fit_results, p, out_dir):
    selected_idx = np.flatnonzero(p["filter_selected"])

    fig, ax = plt.subplots(figsize=(10.5, 6.5))

    if len(selected_idx) == 0:
        ax.text(
            0.5,
            0.5,
            "No NVs passed the resonance filter",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    else:
        for nv_idx in selected_idx:
            ax.plot(
                freqs,
                np.asarray(avg_counts[nv_idx], dtype=float),
                linewidth=0.55,
                alpha=0.25,
            )

        # med = np.nanmedian(
        #     np.asarray(avg_counts, dtype=float)[selected_idx],
        #     axis=0,
        # )
        # ax.plot(freqs, med, linewidth=2.5, label="Median selected data")

        fit_curves = np.asarray(
            [fit_results[i]["fit_dense"] for i in selected_idx],
            dtype=float,
        )
        # ax.plot(
        #     freqs_dense,
        #     np.nanmedian(fit_curves, axis=0),
        #     linewidth=2.0,
        #     linestyle="--",
        #     label="Median selected fit",
        # )

    for target in (_targets_in_native_units(freqs) if SHOW_ORIENTATION_GUIDES else []):
        ax.axvline(target, linestyle=":", linewidth=0.9, alpha=0.7)

    ax.set_xlabel("Frequency")
    ax.set_ylabel("Normalized NV population")
    ax.set_title(
        f"Filtered NV resonance traces — N={len(selected_idx)}\n"
        f"target cutoff={RESONANCE_FILTER_CUTOFF_MHZ:.1f} MHz"
    )
    ax.grid(True, alpha=0.22)
    ax.legend(loc="best")

    save_png(fig, out_dir / "02_filtered_nv_resonance_overlay.png")
    return fig


def plot_heatmap(freqs, avg_counts, p, out_dir):
    selected_idx = np.flatnonzero(p["filter_selected"])

    if USE_RESONANCE_FILTER_FOR_PLOTS and not PLOT_ALL_MEASURED_NVS:
        inds = selected_idx
        suffix = "filtered"
    else:
        inds = np.arange(len(avg_counts))
        suffix = "all"

    fig, ax = plt.subplots(figsize=(9.5, 8.0))

    if len(inds) == 0:
        ax.text(
            0.5,
            0.5,
            "No NVs passed the resonance filter",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    else:
        # Sort selected NVs by fitted f1.
        local_order = np.argsort(
            np.where(np.isfinite(p["f1"][inds]), p["f1"][inds], np.inf)
        )
        sorted_inds = inds[local_order]
        arr_sorted = np.asarray(avg_counts, dtype=float)[sorted_inds]

        im = ax.imshow(
            arr_sorted,
            aspect="auto",
            interpolation="nearest",
            origin="lower",
            extent=[float(freqs[0]), float(freqs[-1]), 0, len(arr_sorted)],
        )
        fig.colorbar(im, ax=ax, label="Normalized NV population")

        for target in (_targets_in_native_units(freqs) if SHOW_ORIENTATION_GUIDES else []):
            ax.axvline(target, linestyle=":", linewidth=0.8, alpha=0.7)

    ax.set_xlabel("Frequency")
    ax.set_ylabel("NVs sorted by accepted fitted f1 (unfitted last)")
    ax.set_title(f"ESR signal heatmap ({suffix}, N={len(inds)})\nLow-reference traces are display-floor normalized")

    save_png(fig, out_dir / f"03_resonance_heatmap_{suffix}.png")
    return fig


def _scatter(ax, x, y, xlabel, ylabel, title=None):
    finite = np.isfinite(x) & np.isfinite(y)
    ax.scatter(
        np.asarray(x)[finite],
        np.asarray(y)[finite],
        s=SCATTER_SIZE,
        alpha=SCATTER_ALPHA,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.25)


def plot_parameter_dashboard(p, out_dir):
    """
    Parameter scatter dashboard for the FILTERED population.
    Uses original NV indices on index-based panels.
    """
    idx = np.asarray(p["nv_index"])

    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.ravel()

    _scatter(axes[0], idx, p["f1"], "Original NV index", "f1", "Lower resonance")
    _scatter(axes[1], idx, p["f2"], "Original NV index", "f2", "Upper resonance")
    _scatter(axes[2], idx, p["splitting"], "Original NV index", "|f2-f1|", "Frequency splitting")

    _scatter(axes[3], idx, p["width"], "Original NV index", "Width", "Voigt width")
    _scatter(axes[4], idx, p["contrast"], "Original NV index", "Mean peak amplitude", "Contrast/amplitude")
    _scatter(axes[5], idx, p["red_chi2"], "Original NV index", "Reduced chi²", "Fit quality")

    _scatter(
        axes[6],
        p["splitting"],
        p["width"],
        "|f2-f1|",
        "Width",
        "Splitting vs width",
    )
    _scatter(
        axes[7],
        p["width"],
        p["contrast"],
        "Width",
        "Mean peak amplitude",
        "Width vs contrast",
    )
    _scatter(
        axes[8],
        p["snr_peak"],
        p["contrast"],
        "Peak |SNR|",
        "Mean peak amplitude",
        "SNR vs contrast",
    )

    fig.suptitle(
        f"Filtered ESR fit-parameter overview — N={len(idx)} "
        f"(cutoff {RESONANCE_FILTER_CUTOFF_MHZ:.1f} MHz)",
        y=0.995,
    )

    save_png(fig, out_dir / "04_filtered_parameter_scatter_dashboard.png")
    return fig


def plot_individual_parameter_pdfs(p, out_dir):
    idx = np.asarray(p["nv_index"])

    specs = [
        ("f1", "Filtered fitted lower resonance", "Frequency"),
        ("f2", "Filtered fitted upper resonance", "Frequency"),
        ("splitting", "Filtered resonance splitting", "|f2-f1|"),
        ("width", "Filtered Voigt width", "Width"),
        ("contrast", "Filtered mean fitted peak amplitude", "Amplitude"),
        ("red_chi2", "Filtered reduced chi-square", "Reduced chi²"),
        ("rms_resid", "Filtered fit RMS residual", "RMS residual"),
        ("snr_peak", "Filtered peak absolute SNR", "Peak |SNR|"),
    ]

    figs = []
    for num, (key, title, ylabel) in enumerate(specs, start=1):
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        _scatter(ax, idx, p[key], "Original NV index", ylabel, title)
        save_png(fig, out_dir / f"05_{num:02d}_filtered_{key}_vs_nv_index.png")
        figs.append(fig)

    return figs


def plot_histograms(p, out_dir, freqs):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))

    for arr, ax, title, xlabel in [
        (p["f1"], axes[0, 0], "Filtered lower resonance distribution", "f1"),
        (p["f2"], axes[0, 1], "Filtered upper resonance distribution", "f2"),
        (p["splitting"], axes[1, 0], "Filtered splitting distribution", "|f2-f1|"),
        (p["width"], axes[1, 1], "Filtered linewidth distribution", "Width"),
    ]:
        vals = np.asarray(arr, dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            ax.hist(vals, bins=HIST_BINS)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("NV count")
        ax.grid(True, alpha=0.25)

    # Mark target resonances on f1/f2 histograms.
    target_native = _targets_in_native_units(freqs) if SHOW_ORIENTATION_GUIDES else []
    for target in target_native:
        axes[0, 0].axvline(target, linestyle=":", linewidth=0.8, alpha=0.7)
        axes[0, 1].axvline(target, linestyle=":", linewidth=0.8, alpha=0.7)

    for target in SPLIT_TARGETS_GHZ:
        native_target = target if np.nanmedian(np.abs(freqs)) < 100 else target * 1000.0
        axes[1, 0].axvline(native_target, linestyle="--", linewidth=1)

    save_png(fig, out_dir / "06_filtered_frequency_and_width_histograms.png")
    return fig


def plot_filter_diagnostics(p_all, out_dir):
    """
    Helps choose the cutoff rather than guessing it blindly.
    """
    f1g = _to_ghz(p_all["f1"])
    f2g = _to_ghz(p_all["f2"])
    err1 = np.asarray(p_all["f1_target_error_mhz"], dtype=float)
    err2 = np.asarray(p_all["f2_target_error_mhz"], dtype=float)
    success = np.asarray(p_all["success"], dtype=bool)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # (a) all fitted centers with target lines
    finite1 = success & np.isfinite(f1g)
    finite2 = success & np.isfinite(f2g)
    axes[0, 0].hist(f1g[finite1], bins=HIST_BINS, alpha=0.65, label="f1")
    axes[0, 0].hist(f2g[finite2], bins=HIST_BINS, alpha=0.65, label="f2")
    for target in RESONANCE_TARGETS_GHZ:
        axes[0, 0].axvline(target, linestyle=":", linewidth=1)
    axes[0, 0].set_xlabel("Fitted center (GHz)")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].set_title("All fitted resonance centers")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.25)

    # (b) nearest-target error distribution
    vals1 = err1[success & np.isfinite(err1)]
    vals2 = err2[success & np.isfinite(err2)]
    axes[0, 1].hist(vals1, bins=HIST_BINS, alpha=0.65, label="f1 error")
    axes[0, 1].hist(vals2, bins=HIST_BINS, alpha=0.65, label="f2 error")
    axes[0, 1].axvline(
        RESONANCE_FILTER_CUTOFF_MHZ,
        linestyle="--",
        linewidth=2,
        label=f"cutoff={RESONANCE_FILTER_CUTOFF_MHZ:.1f} MHz",
    )
    axes[0, 1].set_xlabel("Distance to nearest target (MHz)")
    axes[0, 1].set_ylabel("Count")
    axes[0, 1].set_title("Nearest-target fit errors")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.25)

    # (c) f1 vs f2, selected highlighted
    selected = np.asarray(p_all["filter_selected"], dtype=bool)
    axes[1, 0].scatter(
        f1g[success & ~selected],
        f2g[success & ~selected],
        s=10,
        alpha=0.20,
        label="Rejected",
    )
    axes[1, 0].scatter(
        f1g[selected],
        f2g[selected],
        s=18,
        alpha=0.70,
        label="Selected",
    )
    for target in RESONANCE_TARGETS_GHZ:
        axes[1, 0].axvline(target, linestyle=":", linewidth=0.6, alpha=0.5)
        axes[1, 0].axhline(target, linestyle=":", linewidth=0.6, alpha=0.5)
    axes[1, 0].set_xlabel("f1 (GHz)")
    axes[1, 0].set_ylabel("f2 (GHz)")
    axes[1, 0].set_title("Two-peak fit classification")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.25)

    # (d) retained population vs cutoff
    cutoffs = np.linspace(0.5, 25.0, 100)
    counts = []
    for cutoff in cutoffs:
        tmp = build_resonance_filter(
            p_all["f1"],
            p_all["f2"],
            p_all["success"],
            cutoff_mhz=cutoff,
            mode=RESONANCE_FILTER_MODE,
            require_distinct=REQUIRE_DISTINCT_TARGETS,
        )
        counts.append(int(np.sum(tmp["selected"])))

    axes[1, 1].plot(cutoffs, counts, linewidth=2)
    axes[1, 1].axvline(
        RESONANCE_FILTER_CUTOFF_MHZ,
        linestyle="--",
        linewidth=1.5,
    )
    axes[1, 1].axhline(
        int(np.sum(selected)),
        linestyle=":",
        linewidth=1.0,
    )
    axes[1, 1].set_xlabel("Frequency cutoff (MHz)")
    axes[1, 1].set_ylabel("NVs retained")
    axes[1, 1].set_title("Retained population vs cutoff")
    axes[1, 1].grid(True, alpha=0.25)

    fig.suptitle(
        "Resonance-frequency filter diagnostics\n"
        f"mode={RESONANCE_FILTER_MODE}, "
        f"distinct targets={REQUIRE_DISTINCT_TARGETS}",
        y=0.995,
    )

    save_png(fig, out_dir / "07_resonance_filter_diagnostics.png")
    return fig


def plot_snr_overview(freqs, avg_snr, p_all, out_dir):
    snr = np.asarray(avg_snr, dtype=float)
    selected = np.asarray(p_all["filter_selected"], dtype=bool)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    if snr.ndim >= 2:
        snr2 = snr.reshape(snr.shape[0], -1)

        if snr2.shape[1] == len(freqs):
            # All traces faint
            for row in snr2:
                axes[0].plot(freqs, row, linewidth=0.35, alpha=0.08)

            # Filtered traces stronger
            for row in snr2[selected]:
                axes[0].plot(freqs, row, linewidth=0.55, alpha=0.25)

            # if np.any(selected):
            #     axes[0].plot(
            #         freqs,
            #         np.nanmedian(snr2[selected], axis=0),
            #         linewidth=2.2,
            #         label="Median filtered SNR",
            #     )

            for target in (_targets_in_native_units(freqs) if SHOW_ORIENTATION_GUIDES else []):
                axes[0].axvline(target, linestyle=":", linewidth=0.9, alpha=0.7)

            axes[0].set_xlabel("Frequency")
        else:
            # axes[0].plot(np.nanmedian(snr2, axis=0), linewidth=2.0)
            axes[0].set_xlabel("SNR sample index")

    axes[0].set_ylabel("SNR")
    axes[0].set_title("SNR traces with target frequencies")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="best")

    idx = np.arange(len(p_all["snr_peak"]))
    axes[1].scatter(
        idx[~selected],
        p_all["snr_peak"][~selected],
        s=10,
        alpha=0.20,
        label="Rejected",
    )
    axes[1].scatter(
        idx[selected],
        p_all["snr_peak"][selected],
        s=18,
        alpha=0.70,
        label="Selected",
    )
    axes[1].set_xlabel("Original NV index")
    axes[1].set_ylabel("Peak |SNR|")
    axes[1].set_title("Per-NV peak |SNR|")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    save_png(fig, out_dir / "08_snr_overview_with_filter.png")
    return fig


def plot_individual_fits_multipage(
    freqs,
    avg_counts,
    avg_counts_ste,
    freqs_dense,
    fit_results,
    p_all,
    out_dir,
):
    """
    Save the selected NVs in one multipage vector PDF.
    FILTERED_INDICES=None includes all NVs; otherwise only the listed indices.
    """
    pdf_path = out_dir / ("09_all_individual_nv_fits.pdf" if PLOT_ALL_MEASURED_NVS
                          else "09_selected_individual_nv_fits.pdf")

    selected_idx = (np.arange(len(avg_counts)) if PLOT_ALL_MEASURED_NVS
                    else resolve_filtered_indices(len(avg_counts)))

    rows = int(np.ceil(FITS_PER_PAGE / FIT_GRID_COLS))

    print(
        f"Saving {len(selected_idx)} selected NV fits to PDF "
        f"({FIT_GRID_COLS} columns x {rows} rows/page)..."
    )

    with PdfPages(pdf_path) as pdf:
        for start in range(0, len(selected_idx), FITS_PER_PAGE):
            page_inds = selected_idx[start : start + FITS_PER_PAGE]

            fig, axes = plt.subplots(
                rows,
                FIT_GRID_COLS,
                figsize=(5.0 * FIT_GRID_COLS, 3.6 * rows),
                squeeze=False,
            )
            axes = axes.ravel()

            for slot, nv_idx in enumerate(page_inds):
                ax = axes[slot]
                y = np.asarray(avg_counts[nv_idx], dtype=float)
                yerr = np.abs(np.asarray(avg_counts_ste[nv_idx], dtype=float))
                fit = fit_results[nv_idx]

                ax.errorbar(
                    freqs,
                    y,
                    yerr=yerr,
                    fmt="o",
                    markersize=2.5,
                    linewidth=0.7,
                    capsize=1.5,
                )

                if fit["success"] and np.any(np.isfinite(fit["fit_dense"])):
                    ax.plot(
                        freqs_dense,
                        fit["fit_dense"],
                        linewidth=1.2,
                    )

                for amp,center,width in fit["peaks"]:
                    ax.axvline(center, linestyle=":", linewidth=.8, alpha=.6)
                if SHOW_ORIENTATION_GUIDES:
                    for target in _targets_in_native_units(freqs):
                        ax.axvline(target, linestyle="--", linewidth=.45, alpha=.3)
                ref_ok = bool(p_all.get("reference_pass", np.ones(len(avg_counts), bool))[nv_idx])
                ref_val = p_all.get("reference_contrast", np.full(len(avg_counts), np.nan))[nv_idx]
                status = "reference valid" if ref_ok else "low reference; exploratory"
                title = f"NV {nv_idx} | {fit['n_peaks']//2} pair(s)\n{status} ({ref_val:.3f})" + ("; weak pair" if not fit["pair_supported"] else "")
                ax.set_title(title, fontsize=8.5)
                ax.set_xlabel("Frequency", fontsize=8)
                ax.set_ylabel("Normalized signal" if ref_ok else "Floor-normalized signal", fontsize=8)
                ax.grid(True, alpha=0.2)
                ax.tick_params(labelsize=7)

            # Hide unused panels on the final page.
            for slot in range(len(page_inds), len(axes)):
                axes[slot].axis("off")

            if len(page_inds):
                fig.suptitle(
                    f"Measured ESR traces and accepted fits: {start + 1}–"
                    f"{start + len(page_inds)} of {len(selected_idx)}",
                    fontsize=14,
                    y=0.995,
                )

            fig.tight_layout(rect=[0, 0, 1, 0.975])

            # PdfPages preserves Matplotlib lines/text as vector graphics.
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    print(f"Saved selected-NV vector PDF:\n  {pdf_path}")


# ============================================================================
# CSV EXPORT
# ============================================================================

def _write_parameter_csv(p, path):
    fieldnames = [
        "nv_index",
        "success",
        "filter_selected",
        "f1",
        "f2",
        "nearest_target_f1_ghz",
        "nearest_target_f2_ghz",
        "f1_target_error_mhz",
        "f2_target_error_mhz",
        "f1_target_match",
        "f2_target_match",
        "center",
        "splitting",
        "width",
        "amp1",
        "amp2",
        "contrast",
        "background",
        "reduced_chi2",
        "rms_residual",
        "nfev",
        "snr_median",
        "snr_peak",
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i in range(len(p["nv_index"])):
            writer.writerow(
                {
                    "nv_index": int(p["nv_index"][i]),
                    "success": bool(p["success"][i]),
                    "filter_selected": bool(p["filter_selected"][i]),
                    "f1": p["f1"][i],
                    "f2": p["f2"][i],
                    "nearest_target_f1_ghz": p["nearest_target_f1_ghz"][i],
                    "nearest_target_f2_ghz": p["nearest_target_f2_ghz"][i],
                    "f1_target_error_mhz": p["f1_target_error_mhz"][i],
                    "f2_target_error_mhz": p["f2_target_error_mhz"][i],
                    "f1_target_match": bool(p["f1_target_match"][i]),
                    "f2_target_match": bool(p["f2_target_match"][i]),
                    "center": p["center"][i],
                    "splitting": p["splitting"][i],
                    "width": p["width"][i],
                    "amp1": p["amp1"][i],
                    "amp2": p["amp2"][i],
                    "contrast": p["contrast"][i],
                    "background": p["background"][i],
                    "reduced_chi2": p["red_chi2"][i],
                    "rms_residual": p["rms_resid"][i],
                    "nfev": p["nfev"][i],
                    "snr_median": p["snr_median"][i],
                    "snr_peak": p["snr_peak"][i],
                }
            )

    print(f"Saved: {path}")


def save_parameter_csvs(p_all, p_filtered, out_dir):
    _write_parameter_csv(p_all, out_dir / "fit_parameters_all.csv")
    _write_parameter_csv(p_filtered, out_dir / "fit_parameters_filtered.csv")

    # Easy-to-copy text list of original selected NV indices.
    selected_txt = out_dir / "filtered_nv_indices.txt"
    selected_indices = [int(v) for v in p_filtered["nv_index"]]
    selected_txt.write_text(
        "Filtered NV indices:\n"
        + repr(selected_indices)
        + "\n\n"
        + f"Targets (GHz): {RESONANCE_TARGETS_GHZ}\n"
        + f"Cutoff (MHz): {RESONANCE_FILTER_CUTOFF_MHZ}\n"
        + f"Mode: {RESONANCE_FILTER_MODE}\n"
        + f"Require distinct targets: {REQUIRE_DISTINCT_TARGETS}\n",
        encoding="utf-8",
    )
    print(f"Saved: {selected_txt}")


# ============================================================================
# MAIN ANALYSIS
# ============================================================================

def process_resonance_counts_guarded(nv_list, sig_counts, ref_counts):
    """Original dynamic SCC thresholding, but never normalize an unresolved reference.
    Keep NV indexing unchanged. Invalid normalized traces are NaN, not clipped data.
    """
    sig_states, ref_states = widefield.threshold_counts(
        nv_list, sig_counts, ref_counts, dynamic_thresh=True
    )
    avg, ste, norms = widefield.average_counts(sig_states, ref_states)
    contrast = norms[1] - norms[0]
    # Pair references within each run; use run-to-run uncertainty, not independent shots.
    run_delta = (np.mean(ref_states[..., 1::2], axis=(2, 3))
                 - np.mean(ref_states[..., 0::2], axis=(2, 3)))
    if run_delta.shape[1] > 1:
        ref_se = np.std(run_delta, axis=1, ddof=1) / np.sqrt(run_delta.shape[1])
    else:
        ref_se = np.zeros_like(contrast)
    good = (np.isfinite(contrast) & np.isfinite(ref_se)
            & (contrast >= FIT_MIN_REF_CONTRAST)
            & (contrast > FIT_MIN_REF_SIGMA * ref_se))
    out = np.full_like(avg, np.nan, dtype=float)
    err = np.full_like(ste, np.nan, dtype=float)
    out[good] = (avg[good] - norms[0][good, None]) / contrast[good, None]
    err[good] = ste[good] / contrast[good, None]
    print(f"SCC reference quality: {good.sum()}/{len(good)} valid; "
          f"{(~good).sum()} low-reference NVs; exploratory peak fits enabled if configured")
    # Original floor-regularized normalization, for display ONLY.
    display_denom = np.maximum(contrast, DISPLAY_REF_FLOOR)
    display = (avg - norms[0][:, None]) / display_denom[:, None]
    display_err = ste / display_denom[:, None]
    display[good] = out[good]
    display_err[good] = err[good]
    return out, err, good, contrast, ref_se, display, display_err


def export_blind_peaks(freqs, fit_results, ref_good, ref_contrast, out_dir):
    """One row per discovered peak, and a separate count for every NV."""
    scale = 1000.0 if _frequency_units_and_width_guess(freqs)[0]=="GHz" else 1.0
    with (out_dir/"00_all_discovered_peaks.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["nv_index","peak_index","pair_index","pair_supported","center_GHz","width_MHz","peak_height",
                         "reference_pass","reference_contrast","fit_status","model_bic"])
        for i,r in enumerate(fit_results):
            for j,(a,c,w) in enumerate(r["peaks"],1):
                writer.writerow([i,j,int(r["pair_ids"][j-1]),r["pair_supported"],c*scale/1000,w*scale,a,bool(ref_good[i]),ref_contrast[i],
                                 "reference_valid" if ref_good[i] else "exploratory_low_reference",r["bic"]])
    with (out_dir/"00_peak_count_per_nv.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f);writer.writerow(["nv_index","n_peaks","n_pairs","pair_supported","reference_pass","bic"])
        for i,r in enumerate(fit_results):writer.writerow([i,r["n_peaks"],r["n_peaks"]//2,r["pair_supported"],bool(ref_good[i]),r["bic"]])
    with (out_dir/"00_resonance_pairs.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f);writer.writerow(["nv_index","pair_index","f1_GHz","f2_GHz","width_MHz","amp1","amp2","reference_pass","pair_supported"])
        for i,r in enumerate(fit_results):
            for j in np.unique(r["pair_ids"]):
                pk=r["peaks"][r["pair_ids"]==j]
                writer.writerow([i,j,pk[0,1]*scale/1000,pk[1,1]*scale/1000,pk[0,2]*scale,pk[0,0],pk[1,0],bool(ref_good[i]),r["pair_supported"]])
    fig,ax=plt.subplots(2,1,figsize=(11,8),sharex=True)
    for flag,label in [(False,"Low reference (exploratory)"),(True,"Reference valid")]:
        ids=np.flatnonzero(ref_good==flag)
        xx=[];yy=[]
        for i in ids:
            xx.extend([i]*len(fit_results[i]["peaks"]));yy.extend(fit_results[i]["peaks"][:,1]*scale/1000)
        ax[0].scatter(xx,yy,s=12,alpha=.65,label=label)
        ax[1].scatter(ids,[fit_results[i]["n_peaks"] for i in ids],s=12,alpha=.65,label=label)
    ax[0].set(ylabel="Discovered peak center (GHz)",title="Blind peak discovery: all NVs, all peaks")
    ax[1].set(xlabel="Original NV index",ylabel="Number of peaks")
    for a in ax:a.grid(alpha=.2);a.legend()
    save_png(fig,out_dir/"00_all_discovered_peaks.png")
    fig.savefig(out_dir/"00_all_discovered_peaks.pdf",bbox_inches="tight")
    if not SHOW_PLOTS:plt.close(fig)
    (out_dir/"00_blind_fit_README.txt").write_text(
        "No fixed orientation frequencies are used. One free doublet is attempted for every NV, with a second nested doublet accepted by BIC and branch significance. Weak forced pairs are flagged. "
        "Low SCC reference fits are exploratory and use floor normalization. The all-discovered-peaks CSV lists every fitted component. "
        "Legacy f1/f2/width/splitting columns summarize the strongest fitted pair; the resonance-pairs CSV contains both pairs when present. "
        "Unresolved or noise-dominated features cannot be guaranteed to be recovered.",encoding="utf-8")


def analyze(file_ids):
    t0 = time.time()

    combined_id = "_".join(map(str, file_ids))
    _, nv_list, freqs, sig_counts, ref_counts = load_and_combine(file_ids)

    print("\nProcessing thresholded resonance counts...")
    avg_counts, avg_counts_ste, ref_good, ref_contrast, ref_se, display_counts, display_ste = process_resonance_counts_guarded(
        nv_list, sig_counts, ref_counts
    )

    print("Calculating SNR...")
    avg_snr, avg_snr_ste = widefield.calc_snr(sig_counts, ref_counts)

    avg_counts = np.asarray(avg_counts, dtype=float)
    avg_counts_ste = np.asarray(avg_counts_ste, dtype=float)
    avg_snr = np.asarray(avg_snr, dtype=float)

    num_nvs = len(nv_list)
    NUM_DENSE_POINTS = max(FIT_DENSE_POINTS_MIN, 16 * len(freqs))
    freqs_dense = np.linspace(np.nanmin(freqs), np.nanmax(freqs), NUM_DENSE_POINTS)

    cache_file = _cache_path(combined_id, num_nvs, freqs)

    if FIT_CACHE and cache_file.exists():
        print(f"[fit-cache] loading {cache_file}")
        fit_results = load_fit_cache(cache_file)

        if (len(fit_results) != num_nvs
                or any(len(r["fit_dense"]) != len(freqs_dense) for r in fit_results)
                or (not FIT_LOW_REFERENCE_EXPLORATORY and any(r["success"] and not ref_good[i] for i,r in enumerate(fit_results)))):
            print("[fit-cache] size mismatch; refitting")
            fit_results = None
    else:
        fit_results = None

    if fit_results is None:
        print(f"Fitting {num_nvs} NVs with n_jobs={N_JOBS}...")

        # Avoid CPU oversubscription from BLAS/OpenMP inside each joblib worker.
        with parallel_backend("loky", inner_max_num_threads=1):
            fit_results = Parallel(
                n_jobs=N_JOBS,
                verbose=FIT_VERBOSE,
                batch_size="auto",
            )(
                delayed(fit_one_nv)(
                    nv_idx,
                    freqs,
                    display_counts if FIT_LOW_REFERENCE_EXPLORATORY else avg_counts,
                    display_ste if FIT_LOW_REFERENCE_EXPLORATORY else avg_counts_ste,
                    freqs_dense,
                )
                for nv_idx in range(num_nvs)
            )

        if FIT_CACHE:
            save_fit_cache(cache_file, fit_results)
            print(f"[fit-cache] saved {cache_file}")

    success = np.asarray([r["success"] for r in fit_results], dtype=bool)
    failed = np.flatnonzero(~success)

    valid_nfev = [r["nfev"] for r in fit_results if r["nfev"] > 0]
    median_nfev = np.median(valid_nfev) if valid_nfev else np.nan

    print(
        f"Fit success: {success.sum()}/{num_nvs}; "
        f"failed={len(failed)}; median nfev={median_nfev:.0f}"
    )
    if len(failed):
        print("Failed NV indices:", failed.tolist())

    # p_all = extract_parameters(fit_results, avg_snr)
    # selected_idx = np.flatnonzero(p_all["filter_selected"])
    # p_filtered = subset_parameters(p_all, selected_idx)

    p_all = extract_parameters(fit_results, avg_snr)
    p_all["reference_pass"] = ref_good
    p_all["reference_contrast"] = ref_contrast
    p_all["n_peaks"] = np.array([r["n_peaks"] for r in fit_results])
    p_all["pair_supported"] = np.array([r["pair_supported"] for r in fit_results])

    # Use all NVs when FILTERED_INDICES=None, otherwise use the manual subset.
    requested_idx = resolve_filtered_indices(num_nvs)
    selected_idx = requested_idx[ref_good[requested_idx] & success[requested_idx] & p_all["pair_supported"][requested_idx]]
    print(f"Manual selection: {len(requested_idx)} requested; {len(selected_idx)} reference-valid peak fits retained")
    print("Blind peak counts (all NVs):", dict(zip(*np.unique(p_all["n_peaks"],return_counts=True))))

    manual_mask = np.zeros(num_nvs, dtype=bool)
    manual_mask[selected_idx] = True
    p_all["filter_selected"] = manual_mask

    p_filtered = subset_parameters(p_all, selected_idx)

    print("Filtered idx:", selected_idx.tolist())

    print("\n=== Resonance-frequency filter ===")
    print("Targets (GHz):", RESONANCE_TARGETS_GHZ)
    print(f"Cutoff: {RESONANCE_FILTER_CUTOFF_MHZ:.2f} MHz")
    print("Mode:", RESONANCE_FILTER_MODE)
    print("Require distinct targets:", REQUIRE_DISTINCT_TARGETS)
    print(
        f"Selected: {len(selected_idx)}/{num_nvs} "
        f"({100.0 * len(selected_idx) / num_nvs:.1f}%)"
    )
    print("Selected NV indices:", selected_idx.tolist())

    # Per-target match counts for the two fitted centers.
    print("\nNearest-target counts among selected NVs:")
    for target in RESONANCE_TARGETS_GHZ:
        c1 = np.sum(
            np.isclose(
                p_all["nearest_target_f1_ghz"][selected_idx],
                target,
                atol=1e-9,
            )
        )
        c2 = np.sum(
            np.isclose(
                p_all["nearest_target_f2_ghz"][selected_idx],
                target,
                atol=1e-9,
            )
        )
        print(f"  {target:.4f} GHz: f1={int(c1):3d}, f2={int(c2):3d}")

    print("\n=== Splitting classification within filtered NVs ===")
    for target in SPLIT_TARGETS_GHZ:
        mask = (
            np.isfinite(p_filtered["splitting"])
            & (np.abs(_to_ghz(p_filtered["splitting"]) - target) <= SPLIT_TOL_GHZ)
        )
        inds = np.flatnonzero(mask)
        if len(inds):
            print(
                f"split ~{target:.3f}: N={len(inds)}, "
                f"median f1={np.nanmedian(p_filtered['f1'][inds]):.6f}, "
                f"median f2={np.nanmedian(p_filtered['f2'][inds]):.6f}, "
                f"median split={np.nanmedian(p_filtered['splitting'][inds]):.6f}"
            )
        else:
            print(f"split ~{target:.3f}: N=0")

    out_dir = make_output_dir(combined_id)
    with (out_dir / "00_reference_quality.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["nv_index", "reference_contrast", "reference_run_se", "reference_pass", "fit_success"])
        for i in range(num_nvs):
            writer.writerow([i, ref_contrast[i], ref_se[i], bool(ref_good[i]), bool(success[i])])
    save_parameter_csvs(p_all, p_filtered, out_dir)
    export_blind_peaks(freqs, fit_results, ref_good, ref_contrast, out_dir)
    np.savez_compressed(out_dir / "00_all_measured_traces.npz",
                        freqs=freqs, display_counts=display_counts, display_ste=display_ste,
                        trusted_counts=avg_counts, trusted_ste=avg_counts_ste,
                        reference_pass=ref_good, reference_contrast=ref_contrast,
                        reference_run_se=ref_se)
    print(f"All {num_nvs} measured NV traces saved; only accepted fits enter trusted fit summaries.")

    open_figs = []

    if PLOT_ALL_NV_OVERLAY:
        open_figs.append(
            plot_all_nv_overlay(
                freqs,
                display_counts if PLOT_ALL_MEASURED_NVS else avg_counts,
                freqs_dense,
                fit_results,
                p_all,
                out_dir,
            )
        )
        open_figs.append(
            plot_filtered_overlay(
                freqs,
                avg_counts,
                freqs_dense,
                fit_results,
                p_all,
                out_dir,
            )
        )

    if PLOT_HEATMAP:
        open_figs.append(plot_heatmap(freqs, display_counts if PLOT_ALL_MEASURED_NVS else avg_counts, p_all, out_dir))

    if PLOT_PARAMETER_DASHBOARD:
        open_figs.append(plot_parameter_dashboard(p_filtered, out_dir))

    if PLOT_INDIVIDUAL_PARAMETER_PDFS:
        open_figs.extend(plot_individual_parameter_pdfs(p_filtered, out_dir))

    if PLOT_HISTOGRAMS:
        open_figs.append(plot_histograms(p_filtered, out_dir, freqs))

    if SHOW_ORIENTATION_GUIDES:
        open_figs.append(plot_filter_diagnostics(p_all, out_dir))

    if PLOT_SNR_OVERVIEW:
        open_figs.append(plot_snr_overview(freqs, avg_snr, p_all, out_dir))

    if PLOT_INDIVIDUAL_FITS_PDF:
        plot_individual_fits_multipage(
            freqs,
            display_counts if PLOT_ALL_MEASURED_NVS else avg_counts,
            display_ste if PLOT_ALL_MEASURED_NVS else avg_counts_ste,
            freqs_dense,
            fit_results,
            p_all,
            out_dir,
        )

    print(f"\nAnalysis complete in {time.time() - t0:.1f} s.")
    print(f"Outputs saved in:\n  {out_dir}")

    if SHOW_PLOTS:
        plt.show(block=True)
    else:
        for fig in open_figs:
            plt.close(fig)


# ============================================================================
# HISTORICAL DATASET SELECTION
# ============================================================================

if __name__ == "__main__":
    kpl.init_kplotlib()
    # rubin 140NVs
    file_ids = [1795016507394]
    file_ids = [1796261430133]
    # rubin 107NVs
    file_ids = [1801725762770, 1801943804484]
    # after remoutnig the sample
    # rubin 304NVs
    file_ids = [1803870882950]
    # rubin 154NVs
    file_ids = [1806862148858]
    # rubib 81
    file_ids = [1809016009780]
    # rubib 75
    file_ids = [1810826711017]
    # rubib 75 after change magnet position
    file_ids = [1826522639984]
    # rubib 154 after change magnet position
    file_ids = [1827020564514]
    # # rubib 75 after change magnet position (new position)
    # file_ids = [1829782989309]
    # file_ids = [1830447165544]
    # file_ids = [1831411242534]
    file_ids = [1832069584608]
    file_ids = [1836425531438]

    # file_ids = [
    #     "2025_09_24-09_33_36-rubin-nv0_2025_09_08",
    # ]
    # file_ids = [
    #     "2025_10_03-06_59_37-rubin-nv0_2025_09_08",
    # ]
    ### 308NVs
    # file_ids = [
    #     "2025_10_04-23_59_18-rubin-nv0_2025_09_08",
    # ]

    # ### 254NVs
    # file_ids = [
    #     "2025_10_07-07_19_37-rubin-nv0_2025_09_08",
    # ]
    # ## 136
    # file_ids = [
    #     "2025_10_09-09_29_58-rubin-nv0_2025_09_08",
    # ]

    ## 118 nVs
    # file_ids = [
    #     "2025_10_17-23_28_58-rubin-nv0_2025_09_08",
    # ]

    # ====================johnson sample mounts=========================
    ## 312 nVs
    # file_ids = [
    #     "2025_10_23-08_33_06-johnson-nv0_2025_10_21",
    # ]
    ## 312 nVs
    # file_ids = [
    #     "2025_10_24-09_48_53-johnson-nv0_2025_10_21",
    # ]
    ## 312 nVs
    # file_ids = [
    #     "2025_10_25-12_06_28-johnson-nv0_2025_10_21",
    # ]
    ## 230 nVs
    # file_ids = [
    #     "2025_10_27-11_35_46-johnson-nv0_2025_10_21",
    # ]
    ## 223 nVs
    # file_ids = [
    #     "2025_10_28-03_08_17-johnson-nv0_2025_10_21",
    # ]
    ## 204 nVs
    # file_ids = [
    #     "2025_11_01-07_35_08-johnson-nv0_2025_10_21",
    # ]
    ## 204 nVs
    ## current: I_y (ch1) = 0.73, I_z(ch2)=1.54
    # file_ids = [
    #     "2025_11_04-03_46_51-johnson-nv0_2025_10_21",
    # ]
    ## 204 nVs
    # ## current: I_y (ch1) = 0, I_z(ch2)=1.0
    # file_ids = [
    #     "2025_11_05-02_06_38-johnson-nv0_2025_10_21",
    # ]
    ## 204 nVs
    ## current: I_y (ch1) = 1.0, I_z(ch2)=0
    # file_ids = [
    #     "2025_11_05-22_51_27-johnson-nv0_2025_10_21",
    # ]
    ## 204 nVs
    # # current: I_y (ch1) = 1.0, I_z(ch2)=1.0
    # file_ids = [
    #     "2025_11_06-07_31_12-johnson-nv0_2025_10_21",
    # ]
    ## 312 nVs
    ##  current: I_y (ch1) = 0.0, I_z(ch2)=1.0
    # file_ids = [
    #     "2025_11_07-02_08_20-johnson-nv0_2025_10_21",
    # ]
    ## 312 nVs
    ###  current: I_y (ch1) = 1.0, I_z(ch2)=0.0
    # file_ids = [
    #     "2025_11_07-18_12_34-johnson-nv0_2025_10_21",
    # ]
    ## 312 nVs
    ###  current: I_y (ch1) = 1.0, I_z(ch2)=1.0
    # file_ids = [
    #     "2025_11_08-03_22_11-johnson-nv0_2025_10_21",
    # ]
    ## 204 nVs
    ###  current: I_y (ch1) = 0.0, I_z(ch2)=0.0
    # file_ids = [
    #     "2025_11_09-10_40_49-johnson-nv0_2025_10_21",
    # ]

    ####### Iy=3A, IZ = -3A
    # ## 312 nVs
    # file_ids = [
    #     "2025_11_20-09_14_44-johnson-nv0_2025_10_21",
    # ]
    ## 204 nVs
    # file_ids = [
    #     "2025_11_21-06_06_26-johnson-nv0_2025_10_21",
    # ]

    ####### Iy=3A, IZ =3A
    ## 312 nVs
    # file_ids = [
    #     "2025_11_27-11_18_26-johnson-nv0_2025_10_21",
    # ]

    ####### Iy=3A, IZ =0
    ## 312 nVs
    # file_ids = [
    #     "2025_11_28-01_53_35-johnson-nv0_2025_10_21",
    # ]
    ## 204 nVs
    # file_ids = [
    #     "2025_11_29-04_02_02-johnson-nv0_2025_10_21",
    # ]

    ####### Iy=0, IZ =-3A
    ## 312 nVs
    # file_ids = [
    #     "2025_12_10-10_28_25-johnson-nv0_2025_10_21",
    # ]
    ## 312 nVs
    # file_ids = [
    #     "2025_12_20-06_01_33-johnson-nv0_2025_10_21",
    # ]

    ####### Iy=0, IZ =0
    ##204 NVs
    # file_ids = [
    #     "2026_01_14-08_06_55-johnson-nv0_2025_10_21",
    # ]

    ##312 NVs
    # file_ids = [
    #     "2026_01_19-10_59_31-johnson-nv0_2025_10_21",
    # ]
    # file_ids = [
    #     "2026_02_01-20_03_21-johnson-nv0_2025_10_21",
    # ]

    ####### Iy=0, IZ =0
    ### new set ov nvs with flexible antenna
    # file_ids = [
    #     "2026_02_02-03_48_49-johnson-nv0_2025_10_21",
    # ]

    # file_ids = [
    #     "2026_02_07-04_26_34-johnson-nv0_2025_10_21",
    # ]

    # file_ids = [
    #     "2026_02_09-05_33_54-johnson-nv0_2025_10_21",
    # ]
    ########## Rubin with beads
    # file_ids = [
    #     "2026_02_16-08_20_17-rubin-nv0_2026_02_15",
    # ]

    ##########
    # file_ids = [
    #     "2026_02_19-15_37_59-rubin-nv0_2026_02_15",
    # ]
    # file_ids = [
    #     "2026_02_19-19_16_49-rubin-nv0_2026_02_15",
    #     "2026_02_19-22_39_18-rubin-nv0_2026_02_15",
    # ]
    # ####QNami
    # file_ids = [
    #     "2026_03_04-14_45_10-qnami-nv0_2026_02_20",
    # ]

    # file_ids = [
    #     "2026_03_21-16_56_11-qnami-nv0_2026_02_20",
    #     "2026_03_21-22_26_49-qnami-nv0_2026_02_20"
    # ]
    # file_ids = [
    #     "2026_03_27-13_38_36-qnami-nv0_2026_02_20",
    #     "2026_03_27-18_02_25-qnami-nv0_2026_02_20"
    # ]
    # file_ids = [
    #     "2026_03_28-07_17_36-qnami-nv0_2026_02_20"
    # ]
    # file_ids = [
    #     "2026_03_28-21_55_48-qnami-nv0_2026_02_20"
    # ]

    # file_ids = [
    #     "2026_06_16-02_26_28-qnami-nv0_2026_02_20"
    # ]
    # file_ids = [
    #     "2026_09_05-08_06_34-qnami-nv0_2026_02_20"
    # ]
    # file_ids = [
    #     "2026_09_11-07_20_45-qnami-nv0_2026_02_20"
    # ]
    # file_ids = [
    #     "2026_09_14-00_27_42-qnami-nv0_2026_02_20"
    # ]
    # file_ids = [
    #     "2026_09_17-11_59_59-qnami-nv0_2026_02_20"
    # ]
    # file_ids = [
    #     "2026_09_22-09_09_25-qnami-nv0_2026_02_20"
    # ]
    # file_ids = [
    #     "2026_10_08-10_18_39-johnson-nv0_2026_10_02"
    # ]
    # # This line is missing the quotes and should be added to the file_ids list.
    # file_ids = [
    #     "2026_10_08-21_50_49-johnson-nv0_2026_10_02"
    # ]
    # This line is missing the quotes and should be added to the file_ids list.
    file_ids = [
        "2026_10_10-04_13_23-johnson-nv0_2026_10_02"
    ]
    # This line is missing the quotes and should be added to the file_ids list.
    file_ids = [
            "2026_10_10-20_37_51-johnson-nv0_2026_10_02"
        ]
    # This line is missing the quotes and should be added to the file_ids list.
    file_ids = [
        "2026_10_11-15_18_46-johnson-nv0_2026_10_02"
    ]
    # This line is missing the quotes and should be added to the file_ids list.
    file_ids = [
        "2026_10_11-20_23_46-johnson-nv0_2026_10_02"
    ]
    # This line is missing the quotes and should be added to the file_ids list.
    file_ids = [
        "2026_10_13-07_05_10-johnson-nv0_2026_10_02",
        "2026_10_13-02_53_21-johnson-nv0_2026_10_02"
    ]
    # This line is missing the quotes and should be added to the file_ids list.
    file_ids = ["2026_10_15-07_28_21-johnson-nv0_2026_10_02"]
    
    file_ids = ["2026_11_10-08_28_26-johnson-nv0_2026_10_02"]
    
    file_ids = ["2026_11_12-15_45_07-johnson-nv0_2026_10_02"]
    
    # new set of NVs after remounting the sample 
    # file_ids = ["2026_12_11-10_29_54-johnson-nv0_2026_10_02"]

    file_ids = ["2026_12_14-11_47_19-johnson-nv0_2026_10_02"]
    analyze(file_ids)
