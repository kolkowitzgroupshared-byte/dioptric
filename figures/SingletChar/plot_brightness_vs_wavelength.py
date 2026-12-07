# -*- coding: utf-8 -*-
"""
Average brightness vs Ti:sapph wavelength, from probe-duration sweep files.

Each input file is one probe_duration sweep taken at a single wavelength, so
this collapses the probe axis to one number per file and plots the result
against wavelength.

Usage
-----
Put your file paths in the FILES list inside main() and run the script.
Windows paths need the r"..." prefix so backslashes are not read as escapes.
A glob pattern works in place of individual names.

What "brightness" means
-----------------------
    T      = S(ms0) + S(ms1)                 total of the two arms
    dT/T   = (T_on - T_off) / T_off          fractional change with Ti:sapph

The file stores this per probe duration as brightness_mean / brightness_ste.
This script reduces the probe axis with one of:

    PROBE_REDUCE = "all"    every probe point, inverse-variance weighted
                   "range"  only probes inside PROBE_RANGE_NS
                   "max"    the single longest probe
                   "fixed"  the probe nearest PROBE_FIXED_NS

The default is "range", because the short probes carry almost no signal and
including them dilutes the mean.  probe_ns = 0, if present, is always excluded
from the average -- it is the null point, not a measurement of the effect.
"""

import glob
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- config ---
# any *_mean / *_ste pair present in the file; the useful ones are
#   brightness              (T_on - T_off)/T_off, the total-fluorescence change
#   delta_spin_contrast     C_on - C_off, the spin-selective channel
#   ms0_response / ms1_response     per-spin-state Ti:sapph response
#   differential / common   (r0-r1)/2 and (r0+r1)/2
CHANNEL = "brightness"
PROBE_REDUCE = "range"           # all | range | max | fixed
PROBE_RANGE_NS = (100_000, 1_500_000)
PROBE_FIXED_NS = 1_000_000

SCALE = 1e3                      # 1e3 -> plot in units of 1e-3
YLABEL = {"brightness": r"brightness  $\Delta$T/T",
          "delta_spin_contrast": r"$\Delta$C = C$_{on}$ - C$_{off}$",
          "delta_response": "delta response",
          "ms0_response": "Ti:sapph response, ms=0",
          "ms1_response": r"Ti:sapph response, ms=$\pm$1",
          "differential": "differential  (r$_0$-r$_1$)/2",
          "common": "common mode  (r$_0$+r$_1$)/2"}

YLIM = None                      # None, or (min, max) in plotted units
FONT_SCALE = 1.0
FONT = {"title": 12, "label": 11, "tick": 10, "legend": 9}

OUT_DIR = Path(__file__).resolve().parent / "output"   # created if absent
SAVE_PNG = "brightness_vs_wavelength.png"
SAVE_CSV = "brightness_vs_wavelength.csv"


def _fs(k):
    return FONT[k] * FONT_SCALE


def _arr(x):
    """JSON lists may contain None for probe points that were never acquired."""
    return np.array([np.nan if v is None else v for v in x], dtype=float)


def resolve(args):
    """Expand globs, keep order, drop duplicates."""
    out = []
    for a in args:
        hits = sorted(glob.glob(a)) or [a]
        for h in hits:
            if h not in out:
                out.append(h)
    missing = [p for p in out if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"not found: {missing}")
    return out


def reduce_probe(probe_ns, y, e):
    """Collapse the probe axis to one value + error."""
    ok = np.isfinite(y) & np.isfinite(e) & (e > 0) & (probe_ns > 0)
    if PROBE_REDUCE == "range":
        lo, hi = PROBE_RANGE_NS
        ok &= (probe_ns >= lo) & (probe_ns <= hi)
    elif PROBE_REDUCE == "max":
        ok &= probe_ns == probe_ns[np.isfinite(y)].max()
    elif PROBE_REDUCE == "fixed":
        ok &= probe_ns == probe_ns[np.argmin(np.abs(probe_ns - PROBE_FIXED_NS))]
    elif PROBE_REDUCE != "all":
        raise ValueError(f"unknown PROBE_REDUCE {PROBE_REDUCE!r}")

    if ok.sum() == 0:
        return np.nan, np.nan, 0
    if ok.sum() == 1:
        return float(y[ok][0]), float(e[ok][0]), 1

    # w = 1.0 / e[ok] ** 2
    # mean = float(np.sum(w * y[ok]) / np.sum(w))
    # stat = float(1.0 / np.sqrt(np.sum(w)))
    # # if the probe points scatter more than their own errors allow, inflate --
    # # a real probe dependence shows up here and should widen the error bar
    # chi2 = float(np.sum(w * (y[ok] - mean) ** 2) / (ok.sum() - 1))
    # return mean, stat * max(np.sqrt(chi2), 1.0), int(ok.sum())
    # simple unweighted mean; error from the scatter of the probe points
    mean = float(np.mean(y[ok]))
    ste = float(np.std(y[ok], ddof=1) / np.sqrt(ok.sum()))
    return mean, ste, int(ok.sum())

def load(path):
    d = json.load(open(path))
    if d.get("sweep_type") != "probe_duration":
        print(f"  ! {Path(path).name}: sweep_type={d.get('sweep_type')!r}, skipping")
        return None
    probe = _arr(d["probe_ns_list"])
    if f"{CHANNEL}_mean" not in d:
        avail = sorted(k[:-5] for k in d if k.endswith("_mean"))
        raise KeyError(f"channel {CHANNEL!r} not in {Path(path).name}.\n"
                       f"available: {avail}")
    y = _arr(d[f"{CHANNEL}_mean"])
    e = _arr(d[f"{CHANNEL}_ste"])
    m, s, n = reduce_probe(probe, y, e)
    return dict(path=path, wl=float(d["wavelength_nm"]), mean=m, ste=s, npts=n,
                cycles=d.get("cycles_completed"), reps=d.get("num_reps"),
                alt=d.get("alt_mode"), timestamp=d.get("timestamp"))


def main():
    # ------------------------------------------------------------------
    # PUT YOUR FILES HERE.  One probe-duration sweep per wavelength.
    # Use r"..." on Windows.  A glob pattern also works, e.g.
    #     FILES = [r"G:\nvdata\...\2026_09\*probesweep.txt"]
    # ------------------------------------------------------------------
    FILES = [
        r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_probe_sweep_pd\2026_09\2026_09_17-18_58_39-(DenseNV)-probesweep.txt",
        r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_probe_sweep_pd\2026_09\2026_09_24-13_44_36-(DenseNV)-probesweep.txt",
        r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_probe_sweep_pd\2026_09\2026_09_25-18_36_00-(DenseNV)-probesweep.txt",
        r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_probe_sweep_pd\2026_09\2026_09_26-15_27_20-(DenseNV)-probesweep.txt",
        r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_probe_sweep_pd\2026_09\2026_09_27-10_00_02-(DenseNV)-probesweep.txt",
    ]

    if not FILES:
        print("no files listed -- fill in the FILES list at the top of main()")
        return
    rows = [r for r in (load(p) for p in resolve(FILES)) if r is not None]
    if not rows:
        print("nothing to plot")
        return
    rows.sort(key=lambda r: r["wl"])

    lo, hi = PROBE_RANGE_NS
    reduce_txt = {"all": "all probe points",
                  "range": f"probes {lo/1e3:.0f}-{hi/1e3:.0f} us",
                  "max": "longest probe only",
                  "fixed": f"probe nearest {PROBE_FIXED_NS/1e3:.0f} us"}[PROBE_REDUCE]

    print(f"\n{CHANNEL}, reduced over {reduce_txt}   (units {1/SCALE:.0e})\n")
    print(f"{'wavelength':>11s} {'value':>10s} {'ste':>9s} {'n':>4s} "
          f"{'cycles':>7s} {'reps':>8s}  file")
    for r in rows:
        print(f"{r['wl']:9.1f} nm {r['mean']*SCALE:10.4f} {r['ste']*SCALE:9.4f} "
              f"{r['npts']:4d} {str(r['cycles']):>7s} {str(r['reps']):>8s}  "
              f"{Path(r['path']).name}")

    w = np.array([r["wl"] for r in rows])
    y = np.array([r["mean"] for r in rows]) * SCALE
    e = np.array([r["ste"] for r in rows]) * SCALE
    ok = np.isfinite(y) & np.isfinite(e) & (e > 0)
    if ok.sum() > 1:
        ww = 1 / e[ok] ** 2
        gm = np.sum(ww * y[ok]) / np.sum(ww)
        chi2 = np.sum(ww * (y[ok] - gm) ** 2)
        print(f"\n  weighted mean {gm:+.4f} +/- {1/np.sqrt(np.sum(ww)):.4f}"
              f"   chi2/dof vs flat = {chi2/(ok.sum()-1):.2f}")
        if ok.sum() > 2:
            p, c = np.polyfit(w[ok], y[ok], 1, w=1/e[ok], cov=True)
            print(f"  slope {p[0]*100:+.4f} +/- {np.sqrt(c[0,0])*100:.4f} per 100 nm "
                  f"({abs(p[0])/np.sqrt(c[0,0]):.1f} sigma)")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(w[ok], y[ok], yerr=e[ok], marker="o", ls="-", color="#8e44ad",
                mfc="#8e44ad", ms=8, capsize=4, elinewidth=1.5, lw=1.4)
    ax.axhline(0, color="0.5", lw=0.9, ls=":")
    ax.set_xlabel("Ti:sapph wavelength (nm)", fontsize=_fs("label"))
    ax.set_ylabel(f"{YLABEL.get(CHANNEL, CHANNEL)}  [$\\times$10$^{{-3}}$]",
                  fontsize=_fs("label"))
    ax.set_title(f"{YLABEL.get(CHANNEL, CHANNEL)} vs wavelength\n"
                 f"{len(rows)} probe sweeps, {reduce_txt}",
                 fontsize=_fs("title"), fontweight="bold")
    ax.tick_params(labelsize=_fs("tick"))
    ax.grid(True, ls=":", alpha=0.5)
    if YLIM is not None:
        ax.set_ylim(*YLIM)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / SAVE_PNG
    fig.savefig(png, dpi=150)
    print(f"\nSaved figure -> {png}")

    csv = OUT_DIR / SAVE_CSV
    with open(csv, "w") as f:
        f.write(f"wavelength_nm,{CHANNEL}_mean,{CHANNEL}_ste,n_probe_points,file\n")
        for r in rows:
            f.write(f"{r['wl']},{r['mean']},{r['ste']},{r['npts']},"
                    f"{Path(r['path']).name}\n")
    print(f"Saved table  -> {csv}")


if __name__ == "__main__":
    main()
