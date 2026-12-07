"""
Compare two definitions of the Ti:sapph-induced 'delta contrast' for the
DenseNV singlet scan (PD + DAQ6510), plus SNR estimates for the raw spin
contrast (panel 0) and for definition A of the delta contrast (panel 1).

Pools completed runs across ANY number of data files and averages them
together, the same way plot_singlet_scan.py does.

Usage
-----
  python compare_delta_contrast.py                        # uses DATA_FILES below
  python compare_delta_contrast.py fileA.txt fileB.txt    # explicit files
  python compare_delta_contrast.py "some/folder"          # every .txt in a folder
  python compare_delta_contrast.py "some/folder/*run*.txt"  # glob

Per-run files inside one scan folder are CUMULATIVE snapshots: "-run002.txt"
already contains runs 0 and 1.  Feeding both "-run001.txt" and "-run002.txt"
from the same scan would double-count run 0, so for each scan (identified by
its start timestamp) only the file with the most completed runs is kept.
Runs that are still all-NaN (never acquired) are dropped before pooling.

Spin contrast (per run, per wavelength), Ti:sapph OFF and ON:
    resp_off = ms1_off - ms0_off
    resp_on  = ms1_on  - ms0_on

Definition A (unnormalised): dA = resp_on - resp_off      [volts]
Definition B (spin-contrast normalised): dB = (resp_on - resp_off) / resp_off

SNR (panels 3 and 4) is the empirical run-to-run estimate

    SNR(lambda) = |mean over runs| / (sigma / sqrt(n_runs))

i.e. how many error bars from zero each plotted point sits.  Panel 3 applies
it to the panel-0 traces (resp_off, resp_on) and panel 4 applies the SAME
estimator to the panel-1 trace (dA).  Panel 4 is the figure of merit that
actually matters: panel 3 only tests that the spin contrast itself is
non-zero, whereas panel 4 tests whether the Ti:sapph changes it.  Because
resp_on and resp_off are measured within the same run, common-mode drift
partly cancels in the difference, so SNR(dA) is not simply SNR(resp)
divided by anything - it has to be computed from the dA runs directly.

This is deliberately NOT a photon shot-noise figure: the PD records a
voltage, so sqrt(N) counting statistics do not apply and the run scatter is
the only defensible noise estimate.  Sigma is evaluated independently at each
wavelength; with n runs that is n-1 dof, so with only a handful of runs each
SNR point carries tens of percent uncertainty and the curves should not be
read for fine structure.  Definition B is still plotted (panel 2) but no SNR
is reported for it: it is a ratio with resp_off in the denominator, so
wherever the OFF spin contrast approaches zero its run distribution is
heavy-tailed and the run-scatter SNR is meaningless.  SNR(dA) shares the same
numerator and has no such pathology, so it is the only delta-contrast SNR
quoted.

Both definitions are evaluated per run; the plotted point is the mean over
the POOLED runs and the error bar is the standard error of the mean over
those runs.  This is the same estimator the acquisition code used for
delta_contrast_ste.  Note that pooling weights every run equally, so mixing
files taken with different num_reps is flagged with a warning.

Five panels: spin contrast OFF vs ON, definitions A and B, SNR of the spin
contrast, SNR of definition A.
Nothing is written to disk; only a short provenance summary is printed.
"""

import glob
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
# Any mix of file paths, folders, or glob patterns. Runs are pooled across all.
DATA_FILES = [
    # r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan_pd\2026_09\2026_09_06-18_32_56-(DenseNV).txt",
    r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan_pd_powerlock\2026_10\2026_10_27-02_34_41-(DenseNV).txt",
    # r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan\2026_08\2026_08_17-08_25_12-(Wu).txt",
]

WL_TOL_NM = 1e-6          # wavelength axes must agree to this tolerance
DEDUPE_SCANS = True       # keep only the richest file per scan timestamp
STRICT_SAVED_CHECK = True # raise (vs warn) if a file's saved delta_contrast_mean
                          # does not match the value re-derived from its runs
COUNT_KEYS = ["ms0_off", "ms0_on", "ms1_off", "ms1_on"]
SAVED_KEY = "delta_contrast_mean"

# Panel layout. Five panels in one row is wide (~29 in); switch to (2, 3) if
# that is awkward on screen - the sixth cell is hidden automatically.
PANEL_ROWS, PANEL_COLS = 1, 5
# --------------------------------------------------------------------------


def resolve_paths(entries):
    """Expand files, folders and glob patterns into a sorted, unique file list."""
    paths, seen = [], set()
    for e in entries:
        e = str(e)
        p = Path(e)
        if p.is_dir():
            hits = sorted(p.glob("*.txt"))
        else:
            hits = sorted(Path(h) for h in glob.glob(e))
        if not hits:
            raise FileNotFoundError(f"No file matched: {e}")
        for h in hits:
            key = str(h.resolve())
            if key not in seen:
                seen.add(key)
                paths.append(h)
    return paths


def n_complete(d):
    """Number of runs in this file that actually have data."""
    arr = np.asarray(d["ms0_off_counts"], float)
    return int(np.sum(~np.all(np.isnan(arr), axis=1)))


def dedupe_by_scan(records):
    """Per scan timestamp, keep only the file holding the most completed runs."""
    best = {}
    for rec in records:
        key = rec["data"].get("timestamp", rec["path"].name)
        if key not in best or rec["n"] > best[key]["n"]:
            best[key] = rec
    kept = sorted(best.values(), key=lambda r: str(r["data"].get("timestamp", "")))
    for r in records:
        if r not in kept:
            print(f"  ! skipping {r['path'].name}: superseded by another snapshot "
                  f"of scan {r['data'].get('timestamp')}")
    return kept


def check_meta(ref, d, path):
    """Warn (don't fail) when acquisition settings differ between files."""
    for key in ["num_reps", "uwave_freq_ghz", "uwave_power_dbm",
                "probe_ns", "readout_ns", "pol_ns", "laser_power"]:
        if key in ref and key in d and ref[key] != d[key]:
            print(f"  ! WARNING {path.name}: {key} = {d[key]} "
                  f"but first file has {ref[key]}")
    r_name = ref.get("nv_sig", {}).get("name")
    d_name = d.get("nv_sig", {}).get("name")
    if r_name != d_name:
        print(f"  ! WARNING {path.name}: NV is {d_name}, first file is {r_name}")


def check_saved_delta(d, path, good):
    """Re-derive the normalised delta contrast and compare with the saved array.

    Same sanity check as before, now applied per file (each file carries its
    own delta_contrast_mean, so it cannot be checked against the pool).
    """
    if SAVED_KEY not in d:
        return
    a = {k: np.asarray(d[k + "_counts"], float)[good] for k in COUNT_KEYS}
    dA_norm = ((a["ms1_on"] - a["ms1_off"]) / a["ms1_off"]
               - (a["ms0_on"] - a["ms0_off"]) / a["ms0_off"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        recomputed = np.nanmean(dA_norm, axis=0)
    saved = np.asarray(d[SAVED_KEY], float)
    if not np.allclose(recomputed, saved, rtol=0, atol=1e-12, equal_nan=True):
        msg = f"definition A mismatch in {path.name}"
        if STRICT_SAVED_CHECK:
            raise AssertionError(msg)
        print(f"  ! WARNING {msg}")


def load_runs(paths):
    """Pool per-run arrays from every file.

    Returns (wl, dict of run-stacked arrays keyed by COUNT_KEYS, meta of the
    first file, provenance list of (name, n_good, n_total, num_reps)).
    """
    records = []
    for p in paths:
        with open(p, "r") as f:
            d = json.load(f)
        records.append({"path": Path(p), "data": d, "n": n_complete(d)})

    if DEDUPE_SCANS:
        records = dedupe_by_scan(records)
    if not records:
        raise RuntimeError("No usable files after de-duplication.")

    wl_ref = np.asarray(records[0]["data"]["wavelengths_nm"], float)
    meta = records[0]["data"]
    stacks = {k: [] for k in COUNT_KEYS}
    provenance = []

    for rec in records:
        d, p = rec["data"], rec["path"]
        wl = np.asarray(d["wavelengths_nm"], float)
        if wl.shape != wl_ref.shape or not np.allclose(wl, wl_ref, atol=WL_TOL_NM):
            raise ValueError(
                f"Wavelength axis of {p.name} does not match the first file "
                f"({wl.min()}-{wl.max()} nm, {wl.size} pts vs "
                f"{wl_ref.min()}-{wl_ref.max()} nm, {wl_ref.size} pts)."
            )
        check_meta(meta, d, p)

        arrs = {k: np.asarray(d[k + "_counts"], float) for k in COUNT_KEYS}
        good = ~np.all(np.isnan(arrs["ms0_off"]), axis=1)
        check_saved_delta(d, p, good)
        for k in COUNT_KEYS:
            stacks[k].append(arrs[k][good])

        provenance.append((p.name, int(good.sum()), int(good.size), d.get("num_reps")))
        print(f"  + {p.name}: {int(good.sum())}/{int(good.size)} run(s) complete")

    arrays = {k: np.vstack(v) for k, v in stacks.items()}
    return wl_ref, arrays, meta, provenance


def mean_ste(x):
    """Mean and standard error over the run axis, ignoring NaN runs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        n = np.sum(np.isfinite(x), axis=0)
        m = np.nanmean(x, axis=0)
        s = np.nanstd(x, axis=0, ddof=1) / np.sqrt(n)
    return m, s


def mask_nonfinite(x):
    """Turn +/-inf into NaN so the run count and nanmean/nanstd agree.

    Only matters for definition B, where a run in which resp_off happens to
    be exactly zero at some wavelength would otherwise poison the mean of
    that whole wavelength with an inf.
    """
    x = np.asarray(x, float)
    return np.where(np.isfinite(x), x, np.nan)


def snr_over_runs(x):
    """Empirical SNR of the run-averaged point, per wavelength.

    Returns (snr, sigma) where snr is |mean| / ste over the run axis and
    sigma is the per-wavelength run-to-run standard deviation, kept so it can
    be inspected for any wavelength dependence of the noise floor.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        n = np.sum(np.isfinite(x), axis=0)
        m = np.abs(np.nanmean(x, axis=0))
        sd = np.nanstd(x, axis=0, ddof=1)
    return m / (sd / np.sqrt(n)), sd


def snr_panel(ax, wl, traces, title, n_runs, note=None):
    """Draw one SNR panel: |mean|/ste vs wavelength for one or more traces.

    traces is a list of (label, snr, plot_kwargs).  Adds the twin axis giving
    the equivalent single-run SNR and an in-panel box with the wavelength-
    averaged values, exactly like the original SNR panel did.
    """
    for label, snr, kw in traces:
        ax.plot(wl, snr, label=label, **kw)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("SNR of run-averaged point")
    ax.set_xlabel("Ti:sapph wavelength (nm)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, loc="best")

    # mean SNR across wavelengths, annotated in-panel
    means = ",  ".join(f"{label} = {np.nanmean(snr):.2f}"
                       for label, snr, _ in traces)
    text = f"mean SNR:  {means}" + (f"\n{note}" if note else "")
    ax.text(0.02, 0.02, text, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.85))

    # right-hand axis: the same thing for a single run
    ax2 = ax.twinx()
    ax2.set_ylim(np.asarray(ax.get_ylim()) / np.sqrt(n_runs))
    ax2.set_ylabel(f"SNR of a single run  (/$\\sqrt{{{n_runs}}}$)", fontsize=9)
    ax2.grid(False)
    return ax2


# --- Load ------------------------------------------------------------------
entries = sys.argv[1:] or DATA_FILES
paths = resolve_paths(entries)
print(f"Resolved {len(paths)} file(s):")

wl, g, meta, prov = load_runs(paths)
n_runs = g["ms0_off"].shape[0]
n_files = len(prov)
total_reps = sum(n * (reps or 0) for _, n, _, reps in prov)
print(f"Pooled {n_runs} completed run(s) from {n_files} file(s), "
      f"{len(wl)} wavelengths, {total_reps:,} total reps")

# --- Spin contrast, Ti:sapph OFF and ON -------------------------------------
resp_off = g["ms1_off"] - g["ms0_off"]
resp_on = g["ms1_on"] - g["ms0_on"]

resp_off_m, resp_off_e = mean_ste(resp_off)
resp_on_m, resp_on_e = mean_ste(resp_on)

# --- Definition A (unnormalised) -------------------------------------------
dA = resp_on - resp_off
dA_m, dA_e = mean_ste(dA)

# --- Definition B (spin-contrast normalised) -------------------------------
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)   # 0/0 at dead wavelengths
    dB = mask_nonfinite((resp_on - resp_off) / resp_off)
dB_m, dB_e = mean_ste(dB)

# --- SNR of the panel-0 traces ---------------------------------------------
snr_off, sd_off = snr_over_runs(resp_off)
snr_on, sd_on = snr_over_runs(resp_on)

# --- SNR of the delta contrast, definition A only --------------------------
# Same estimator, applied to the per-run delta array rather than to the raw
# spin contrast.  This is the "is the Ti:sapph effect real?" number, whereas
# panel 3 is only the "is there any spin contrast at all?" number.
# Definition B is deliberately left out: resp_off sits in its denominator, so
# its run-to-run distribution is heavy-tailed wherever the OFF spin contrast
# approaches zero and |mean|/ste is not a meaningful SNR there.  A shares B's
# numerator, so SNR(A) is the number to quote.
snr_dA, sd_dA = snr_over_runs(dA)

# --- Plot -------------------------------------------------------------------
plt.rcParams.update({"font.size": 11, "axes.grid": True,
                     "grid.linestyle": "--", "grid.alpha": 0.5})

fig, axes = plt.subplots(PANEL_ROWS, PANEL_COLS,
                         figsize=(5.75 * PANEL_COLS, 4.8 * PANEL_ROWS),
                         sharex=True)
axes = np.atleast_1d(axes).ravel()

ax = axes[0]
ax.errorbar(wl, resp_off_m, yerr=resp_off_e, fmt="o-", color="tab:gray",
            capsize=3, ms=5, lw=1.4, label="Ti:sapph OFF")
ax.errorbar(wl, resp_on_m, yerr=resp_on_e, fmt="^-", color="tab:orange",
            capsize=3, ms=5, lw=1.4, label="Ti:sapph ON")
ax.set_title("Spin contrast, OFF vs ON\n"
             r"resp $= ms1 - ms0$", fontsize=11)
ax.set_ylabel("spin contrast (V)")
ax.set_xlabel("Ti:sapph wavelength (nm)")
ax.legend(fontsize=8, loc="best")

# zoom y to the data (error bars included), with a small margin
lo = np.nanmin(np.concatenate([resp_off_m - resp_off_e,
                               resp_on_m - resp_on_e]))
hi = np.nanmax(np.concatenate([resp_off_m + resp_off_e,
                               resp_on_m + resp_on_e]))
pad = 0.08 * (hi - lo) if hi > lo else 0.05 * abs(hi)
ax.set_ylim(lo - pad, hi + pad)

ax = axes[1]
ax.errorbar(wl, dA_m, yerr=dA_e, fmt="o-", color="tab:blue",
            capsize=3, ms=5, lw=1.4, label=r"resp$_{on}$ - resp$_{off}$")
ax.axhline(0, color="0.35", lw=1)
ax.set_title("Definition A (unnormalised)\n"
             r"$\delta = (ms1_{on}-ms0_{on})-(ms1_{off}-ms0_{off})$",
             fontsize=11)
ax.set_ylabel("delta spin contrast (V)")
ax.set_xlabel("Ti:sapph wavelength (nm)")
ax.legend(fontsize=8, loc="best")

ax = axes[2]
ax.errorbar(wl, dB_m, yerr=dB_e, fmt="s-", color="tab:red",
            capsize=3, ms=5, lw=1.4,
            label=r"$\Delta$(spin contrast) / spin contrast$_{off}$")
ax.axhline(0, color="0.35", lw=1)
ax.set_title("Definition B (spin-contrast normalised)\n"
             r"$\delta = \frac{(ms1_{on}-ms0_{on})-(ms1_{off}-ms0_{off})}"
             r"{ms1_{off}-ms0_{off}}$", fontsize=11)
ax.set_ylabel("delta contrast")
ax.set_xlabel("Ti:sapph wavelength (nm)")
ax.legend(fontsize=8, loc="best")

# --- SNR of the raw spin contrast (unchanged, now drawn by snr_panel) ------
snr_panel(
    axes[3], wl,
    [("Ti:sapph OFF", snr_off, dict(marker="o", ls="-", color="tab:gray",
                                    ms=5, lw=1.4)),
     ("Ti:sapph ON", snr_on, dict(marker="^", ls="-", color="tab:orange",
                                  ms=5, lw=1.4))],
    "SNR of spin contrast\n"
    r"$|\langle resp \rangle| \, / \, (\sigma/\sqrt{n_{runs}})$",
    n_runs,
)

# --- SNR of the delta contrast, definition A ------------------------------
snr_panel(
    axes[4], wl,
    [("definition A", snr_dA, dict(marker="o", ls="-", color="tab:blue",
                                   ms=5, lw=1.4))],
    "SNR of delta contrast (definition A)\n"
    r"$|\langle \delta \rangle| \, / \, (\sigma_\delta/\sqrt{n_{runs}})$",
    n_runs,
)
axes[4].axhline(1, color="0.35", lw=1, ls=":")   # one error bar from zero

# every panel labels its own x axis, so undo the sharex tick hiding
for a in axes[:5]:
    a.tick_params(labelbottom=True)
for extra in axes[5:]:
    extra.set_visible(False)

fig.suptitle(f"Ti:sapph singlet scan, {meta['nv_sig']['name']} - "
             f"spin contrast, delta contrast and SNR "
             f"({n_runs} pooled runs from {n_files} file(s), "
             f"{total_reps:,} total reps)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94))

# --- Console summary of the SNR figures ------------------------------------
snr_off_avg = np.nanmean(snr_off)
snr_on_avg = np.nanmean(snr_on)
snr_dA_avg = np.nanmean(snr_dA)
print("Mean SNR over wavelengths (run-averaged point):")
print(f"  spin contrast OFF = {snr_off_avg:6.2f}   "
      f"ON = {snr_on_avg:6.2f}")
print(f"  delta contrast  A = {snr_dA_avg:6.2f}")
print(f"  best wavelength for A: {wl[np.nanargmax(snr_dA)]:.3f} nm "
      f"(SNR = {np.nanmax(snr_dA):.2f})")
print(f"  wavelengths with SNR(A) > 2: "
      f"{int(np.nansum(snr_dA > 2))}/{len(wl)}")

plt.show()