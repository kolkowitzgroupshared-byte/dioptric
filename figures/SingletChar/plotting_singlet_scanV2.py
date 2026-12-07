"""
Ti:sapph singlet scan - 3 panel summary plot.

Pools completed runs across ANY number of data files and averages them together.

Usage
-----
  python plot_singlet_scan.py                        # uses DATA_FILES below
  python plot_singlet_scan.py fileA.txt fileB.txt    # explicit files
  python plot_singlet_scan.py "some/folder"          # every .txt in a folder
  python plot_singlet_scan.py "some/folder/*run*.txt"  # glob

Notes
-----
Per-run files inside one scan folder are CUMULATIVE snapshots: "-run002.txt"
already contains runs 0 and 1. Feeding both "-run001.txt" and "-run002.txt"
from the same scan would double-count run 0, so for each scan (identified by
its start timestamp) only the file with the most completed runs is kept.

Files do NOT need to share a wavelength axis. Every axis is merged into one
sorted union grid and each run is padded with NaN outside its own range, so
scans covering 850-880 nm and 880-917 nm stitch into a single 850-917 nm
figure. Averaging is NaN-safe, so each wavelength is averaged over exactly the
runs that measured it - which means the number of runs behind a point can vary
across the axis. The per-point count is printed, written to the CSV as
"n_runs", and summarised in the figure title. Because segments measured by
different scans are averaged independently, any drift between scans shows up
as a step at the join rather than being averaged away.

The one exception is a wavelength that TWO scans both measured (e.g. both a
850-880 nm scan and an 880-917 nm scan sat on 880 nm). That single grid slot
would be averaged across both scans, so it lands partway between the two
plateaus and looks like an interpolated point at the join. OVERLAP_MODE
controls this: "first" gives the slot to the earlier scan (clean step),
"drop" blanks it (visible gap), "keep" is the old averaging behaviour.

Files are grouped into SEGMENTS first: files whose axes largely coincide are
repeats of one scan and are pooled/averaged (nothing is thrown away), while
files covering different ranges become separate segments. Each segment is
drawn as its own line, so no line is ever drawn between two scans - a drift
step appears as two disconnected plateaus instead of a steep connecting
segment that looks like real data. The segment id is in the CSV.
"""

import glob
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
# Any mix of file paths, folders, or glob patterns. Runs are pooled across all.
DATA_FILES = [
    r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan\2026_07\2026_07_21-05_59_43-(Wu).txt",
    r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan\2026_07\2026_07_20-16_05_04-(Wu).txt",
    r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan\2026_07\2026_07_19-18_25_59-(Wu).txt",
    r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan\2026_07\2026_07_17-05_31_53-(Wu).txt",
    r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan\2026_07\2026_07_16-04_24_09-(Wu).txt",
    r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan\2026_07\2026_07_15-06_07_10-(Wu).txt",
    r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan\2026_07\2026_07_14-07_11_22-(Wu).txt",
    r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan\2026_07\2026_07_13-03_37_06-(Wu).txt",
    r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan\2026_07\2026_07_12-07_02_43-(Wu).txt",
    r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan\2026_07\2026_07_11-09_18_42-(Wu).txt",
    r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan\2026_07\2026_07_10-09_14_52-(Wu).txt",
    r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan\2026_07\2026_07_09-12_57_19-(Wu).txt",
]

OUT_DIR = Path(__file__).resolve().parent / "output"

WL_TOL_NM = 1e-6      # points closer than this are treated as the same wavelength
DEDUPE_SCANS = True   # keep only the richest file per scan timestamp
# What to do with a wavelength that more than one scan measured:
#   "first" - earliest scan owns it, later scans skip it (clean step at the join)
#   "drop"  - blank it entirely (leaves a visible gap at the join)
#   "keep"  - average both scans together (old behaviour; the drift between
#             scans then puts the point midway between the two plateaus)
OVERLAP_MODE = "first"
# Axes at least this similar (intersection/union of wavelengths) count as
# repeats of one scan and are pooled/averaged. Below it, the files are treated
# as different ranges: stitched into separate segments and drawn as separate
# lines. 1.0 = only identical axes are pooled.
SAME_SCAN_JACCARD = 0.5
COUNT_KEYS = ["ms0_off_counts", "ms0_on_counts", "ms1_off_counts", "ms1_on_counts"]

# Y-axis limits, per panel. None = autoscale.
# Give a (min, max) tuple to pin both ends; either element may be None to pin
# only one side, e.g. (0, None) fixes the bottom at zero and lets the top float.
#   0 = PD signal above baseline (V)
#   1 = Ti:sapph-induced contrast
#   2 = delta contrast
YLIM = {
    0: None,
    1: None,
    2: None,#(-0.0015,0.0022),
}
# Pad autoscaled panels by this fraction of their data range (0 = matplotlib
# default). Ignored for any panel with an explicit YLIM.
YPAD_FRAC = 0.0
# --------------------------------------------------------------------------
# Font sizes, in points. Set FONT_SCALE to enlarge/shrink all of them at once
# (1.0 = the sizes below as written, 1.5 = 50% bigger, etc).
FONT_SCALE = 1.7
# Typeface for every text element. "sans-serif" (matplotlib default, DejaVu
# Sans), "serif" (good match for LaTeX documents), "monospace", or the name of
# any font installed on the machine, e.g. "Arial", "Times New Roman", "Cambria".
# An unavailable name falls back to the default with a warning.
FONT_FAMILY = "sans-serif"
FONT_WEIGHT = "normal"      # "normal" or "bold"
MATHTEXT = "dejavusans"     # math/superscript styling: "dejavusans", "stix", "cm"
FONT = {
    "title": 12,      # per-axes titles
    "suptitle": 9,    # the figure header line
    "label": 10,      # x/y axis labels
    "tick": 9,        # tick numbers
    "legend": 8,      # legend entries
}
def _fs(key):
    """Font size in points for one role, after FONT_SCALE."""
    return FONT[key] * FONT_SCALE


def apply_font():
    """Set the typeface globally. Call before creating the figure."""
    plt.rcParams["font.family"] = FONT_FAMILY
    plt.rcParams["font.weight"] = FONT_WEIGHT
    plt.rcParams["axes.labelweight"] = FONT_WEIGHT
    plt.rcParams["axes.titleweight"] = FONT_WEIGHT
    plt.rcParams["mathtext.fontset"] = MATHTEXT
    installed = {f.name for f in font_manager.fontManager.ttflist}
    generic = {"sans-serif", "serif", "monospace", "cursive", "fantasy"}
    if FONT_FAMILY not in generic and FONT_FAMILY not in installed:
        warnings.warn(f"font {FONT_FAMILY!r} not found; falling back to the "
                      f"default. Available example: "
                      f"{sorted(installed)[:3]}", stacklevel=2)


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
    arr = np.array(d["ms0_off_counts"], dtype=float)
    return int(np.sum(~np.all(np.isnan(arr), axis=1)))


def dedupe_by_scan(records):
    """Per scan timestamp, keep only the file holding the most completed runs."""
    best = {}
    for rec in records:
        key = rec["data"].get("timestamp", rec["path"].name)
        if key not in best or rec["n"] > best[key]["n"]:
            best[key] = rec
    kept = sorted(best.values(), key=lambda r: str(r["data"].get("timestamp", "")))
    dropped = [r for r in records if r not in kept]
    for r in dropped:
        print(f"  ! skipping {r['path'].name}: superseded by another snapshot "
              f"of scan {r['data'].get('timestamp')}")
    return kept


def build_wl_grid(records):
    """Union of every file's wavelength axis, sorted. Points within WL_TOL_NM merge."""
    all_wl = np.sort(np.concatenate(
        [np.asarray(r["data"]["wavelengths_nm"], dtype=float) for r in records]
    ))
    grid = [all_wl[0]]
    for w in all_wl[1:]:
        if w - grid[-1] > WL_TOL_NM:
            grid.append(w)
    return np.asarray(grid)


def map_to_grid(wl, grid, path):
    """Column index on the shared grid for each wavelength of one file."""
    cols = np.empty(wl.size, dtype=int)
    for i, w in enumerate(wl):
        j = int(np.argmin(np.abs(grid - w)))
        if abs(grid[j] - w) > WL_TOL_NM:
            raise ValueError(f"{path.name}: {w} nm has no slot on the shared grid.")
        cols[i] = j
    if len(set(cols.tolist())) != cols.size:
        raise ValueError(f"{path.name}: repeated wavelengths on its own axis.")
    return cols


def group_records(records):
    """Bundle files that are repeats of the SAME scan into one segment.

    Files whose wavelength axes largely coincide (Jaccard >= SAME_SCAN_JACCARD)
    are repeats: every run is kept and averaged together. Files covering
    different ranges become separate segments, which get stitched rather than
    blended, and are drawn as separate lines.
    """
    groups = []
    for rec in records:
        cols = set(rec["cols"].tolist())
        best, best_j = None, 0.0
        for g in groups:
            union = len(cols | g["cols"])
            j = len(cols & g["cols"]) / union if union else 0.0
            if j > best_j:
                best, best_j = g, j
        if best is not None and best_j >= SAME_SCAN_JACCARD:
            best["cols"] |= cols
            best["recs"].append(rec)
        else:
            groups.append({"cols": cols, "recs": [rec]})
    return groups


def segment_slices(seg_id):
    """Contiguous blocks of columns owned by one segment."""
    if seg_id.size == 0:
        return []
    edges = np.flatnonzero(seg_id[1:] != seg_id[:-1]) + 1
    return np.split(np.arange(seg_id.size), edges)


def eb(axis, wl, m, e, segs, label=None, **kw):
    """errorbar drawn one segment at a time, so no line spans two scans."""
    for i, s in enumerate(segs):
        axis.errorbar(wl[s], m[s], yerr=e[s],
                      label=label if i == 0 else "_nolegend_", **kw)


def load_runs(paths):
    """Pool per-run arrays from every file. Returns wl, dict of arrays, meta, provenance."""
    records = []
    for p in paths:
        with open(p, "r") as f:
            d = json.load(f)
        records.append({"path": Path(p), "data": d, "n": n_complete(d)})

    if DEDUPE_SCANS:
        records = dedupe_by_scan(records)
    if not records:
        raise RuntimeError("No usable files after de-duplication.")

    # earliest scan first, so OVERLAP_MODE="first" is deterministic
    records.sort(key=lambda r: str(r["data"].get("timestamp", r["path"].name)))

    wl_grid = build_wl_grid(records)
    meta = records[0]["data"]
    for rec in records:
        rec["wl"] = np.array(rec["data"]["wavelengths_nm"], dtype=float)
        rec["cols"] = map_to_grid(rec["wl"], wl_grid, rec["path"])

    groups = group_records(records)
    seg_id = np.full(wl_grid.size, -1, dtype=int)   # which segment owns each slot
    contested = np.zeros(wl_grid.size, dtype=bool)  # slots >1 segment measured
    stacks = {k: [] for k in COUNT_KEYS}
    provenance = []

    for gi, g in enumerate(groups):
        own = np.array(sorted(g["cols"]), dtype=int)
        taken = seg_id[own] >= 0
        keep_col = np.ones(wl_grid.size, dtype=bool)
        if taken.any():
            contested[own[taken]] = True
            if OVERLAP_MODE != "keep":
                keep_col[own[taken]] = False
        seg_id[own[~taken]] = gi   # contested slots stay with the earlier segment

        print(f"  segment {gi + 1}: {wl_grid[own].min():g}-{wl_grid[own].max():g} nm "
              f"({own.size} pts) from {len(g['recs'])} file(s)"
              + (f", {int(taken.sum())} pt(s) overlap an earlier segment "
                 f"-> {OVERLAP_MODE}" if taken.any() else ""))

        for rec in g["recs"]:
            d, p, wl, cols = rec["data"], rec["path"], rec["wl"], rec["cols"]
            check_meta(meta, d, p)

            arrs = {}
            for k in COUNT_KEYS:
                arr = np.atleast_2d(np.array(d[k], dtype=float))
                if arr.shape[1] != wl.size:
                    raise ValueError(
                        f"{p.name}: {k} has shape {arr.shape}, expected "
                        f"(n_runs, {wl.size}) to match its wavelength axis."
                    )
                arrs[k] = arr

            good = ~np.all(np.isnan(arrs["ms0_off_counts"]), axis=1)
            ngood = int(good.sum())
            keep = keep_col[cols]
            # pad each run onto the shared grid; wavelengths this file never
            # visited stay NaN and are simply skipped by the NaN-safe averaging
            for k in COUNT_KEYS:
                block = np.full((ngood, wl_grid.size), np.nan)
                block[:, cols[keep]] = arrs[k][good][:, keep]
                stacks[k].append(block)

            provenance.append({
                "name": p.name, "n": ngood, "ntot": int(good.size),
                "reps": d.get("num_reps"), "npts": int(wl.size),
                "wl_min": float(wl.min()), "wl_max": float(wl.max()),
                "dropped": int((~keep).sum()), "segment": gi + 1,
            })
            print(f"    + {p.name}: {ngood}/{int(good.size)} run(s) complete, "
                  f"{wl.min():g}-{wl.max():g} nm ({wl.size} pts)")

    arrays = {k: (np.vstack(v) if v else np.empty((0, wl_grid.size)))
              for k, v in stacks.items()}
    if OVERLAP_MODE == "drop" and contested.any():
        print(f"  ! blanking {int(contested.sum())} overlapping wavelength(s): "
              f"{np.array2string(wl_grid[contested], precision=4)}")
        for k in COUNT_KEYS:
            arrays[k][:, contested] = np.nan
    return wl_grid, arrays, meta, provenance, seg_id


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


def mean_ste(x):
    """Mean and standard error across runs, NaN-safe. STE is NaN when n < 2."""
    n = np.sum(~np.isnan(x), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(x, axis=0)
        s = np.nanstd(x, axis=0, ddof=1)
    ste = np.where(n > 1, s / np.sqrt(np.maximum(n, 1)), np.nan)
    return m, ste


def main(argv=None):
    if OVERLAP_MODE not in ("first", "drop", "keep"):
        raise ValueError("OVERLAP_MODE must be 'first', 'drop' or 'keep', "
                         f"got {OVERLAP_MODE!r}")
    entries = argv if argv else DATA_FILES
    paths = resolve_paths(entries)
    print(f"Resolved {len(paths)} file(s):")

    wl, a, meta, prov, seg_id = load_runs(paths)
    segs = segment_slices(seg_id)
    off0, on0 = a["ms0_off_counts"], a["ms0_on_counts"]
    off1, on1 = a["ms1_off_counts"], a["ms1_on_counts"]
    nruns = off0.shape[0]
    nfiles = len(prov)
    total_reps = sum(r["n"] * (r["reps"] or 0) for r in prov)
    n_per_wl = np.sum(~np.isnan(off0), axis=0)
    print(f"Pooled {nruns} completed run(s) from {nfiles} file(s), "
          f"{len(wl)} wavelengths ({wl.min():g}-{wl.max():g} nm), "
          f"{total_reps:,} total reps")
    if n_per_wl.size and n_per_wl.min() != n_per_wl.max():
        print(f"  ! wavelength ranges differ between files: each point is averaged "
              f"over {n_per_wl.min()}-{n_per_wl.max()} run(s), not all {nruns}")
    if n_per_wl.size and n_per_wl.min() == 0:
        print("  ! some wavelengths have no completed runs and will be blank")

    levels = {name: mean_ste(arr) for name, arr in
              [("ms0_off", off0), ("ms0_on", on0), ("ms1_off", off1), ("ms1_on", on1)]}

    # contrast computed per run, then averaged (keeps on/off pairing intact)
    r0 = (on0 - off0) / off0
    r1 = (on1 - off1) / off1
    c0_m, c0_e = mean_ste(r0)
    c1_m, c1_e = mean_ste(r1)
    dc_m, dc_e = mean_ste(r1 - r0)

    BLUE, ORANGE = "#1f77b4", "#ff7f0e"
    ekw = dict(capsize=3, elinewidth=1.0, markersize=5)

    apply_font()
    fig, ax = plt.subplots(3, 1, figsize=(9, 11), sharex=True)

    for key, color, label, ls, mk in [
        ("ms0_off", BLUE, "ms=0, OFF", "--", "o"),
        ("ms1_off", ORANGE, "ms=+-1, OFF", "--", "o"),
        ("ms0_on", BLUE, "ms=0, ON", "-", "s"),
        ("ms1_on", ORANGE, "ms=+-1, ON", "-", "s"),
    ]:
        m, e = levels[key]
        eb(ax[0], wl, m, e, segs, color=color, ls=ls, marker=mk, label=label, **ekw)
    ax[0].set_ylabel("PD signal (V)")
    ax[0].set_title("Ti:sapph singlet scan (PD + DAQ6510)", fontsize=_fs("title"))
    ax[0].legend(fontsize=_fs("legend"), loc="upper right", ncol=2)

    eb(ax[1], wl, c0_m, c0_e, segs, color=BLUE, marker="o",
       label="(ms0_on - ms0_off)/ms0_off", **ekw)
    eb(ax[1], wl, c1_m, c1_e, segs, color=ORANGE, marker="o",
       label="(ms1_on - ms1_off)/ms1_off", **ekw)
    ax[1].axhline(0, color="0.4", lw=0.8)
    ax[1].set_ylabel("Ti:sapph-induced contrast")
    ax[1].legend(fontsize=_fs("legend"), loc="upper right")

    eb(ax[2], wl, dc_m, dc_e, segs, color=BLUE, marker="o",
       label="resp(ms+-1) - resp(ms0)", **ekw)
    ax[2].axhline(0, color="0.4", lw=0.8)
    ax[2].set_ylabel("Delta contrast")
    ax[2].set_xlabel("Ti:sapph wavelength (nm)")
    ax[2].legend(fontsize=_fs("legend"), loc="upper right")

    for i, axis in enumerate(ax):
        axis.grid(True, ls=":", alpha=0.6)
        axis.xaxis.label.set_size(_fs("label"))
        axis.yaxis.label.set_size(_fs("label"))
        axis.tick_params(axis="both", labelsize=_fs("tick"))
        lim = YLIM.get(i)
        if lim is not None:
            if len(lim) != 2:
                raise ValueError(f"YLIM[{i}] must be a (min, max) pair, got {lim!r}")
            lo, hi = lim
            if lo is not None and hi is not None and lo >= hi:
                raise ValueError(f"YLIM[{i}] min must be < max, got {lim!r}")
            axis.set_ylim(bottom=lo, top=hi)
        elif YPAD_FRAC:
            lo, hi = axis.get_ylim()
            pad = (hi - lo) * YPAD_FRAC
            axis.set_ylim(lo - pad, hi + pad)

    runs_txt = f"{nruns} run(s)"
    if n_per_wl.size and n_per_wl.min() != n_per_wl.max():
        runs_txt = f"{n_per_wl.min()}-{n_per_wl.max()} runs/point ({nruns} total)"

    fig.suptitle(
        f"{meta['nv_sig']['name']}  |  {runs_txt} from {nfiles} file(s)"
        f" x {meta['num_reps']:,} reps"
        f"  |  {meta['uwave_freq_ghz']} GHz, {meta['uwave_power_dbm']} dBm"
        f"  |  probe {meta['probe_ns'] / 1e3:.0f} us, readout {meta['readout_ns']} ns",
        fontsize=_fs("suptitle"), y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / "singlet_scan_3panel.png"
    fig.savefig(png, dpi=200)
    print("Saved figure ->", png)

    cols, names = [wl], ["wavelength_nm"]
    for key in ["ms0_off", "ms0_on", "ms1_off", "ms1_on"]:
        m, e = levels[key]
        cols += [m, e]
        names += [f"{key}_mean_V", f"{key}_ste_V"]
    cols += [c0_m, c0_e, c1_m, c1_e, dc_m, dc_e, n_per_wl, seg_id + 1]
    names += ["contrast_ms0", "contrast_ms0_ste", "contrast_ms1",
              "contrast_ms1_ste", "delta_contrast", "delta_contrast_ste",
              "n_runs", "segment"]
    csv = OUT_DIR / "singlet_scan_averaged.csv"
    np.savetxt(csv, np.column_stack(cols), delimiter=",",
               header=",".join(names), comments="", fmt="%.8g")
    print("Saved table  ->", csv)

    # provenance sidecar so you know what went into the average
    with open(OUT_DIR / "singlet_scan_sources.txt", "w") as f:
        f.write(f"{nruns} runs pooled from {nfiles} file(s) onto a "
                f"{len(wl)}-point grid, {wl.min():g}-{wl.max():g} nm\n")
        if n_per_wl.size and n_per_wl.min() != n_per_wl.max():
            f.write(f"runs per wavelength: {n_per_wl.min()}-{n_per_wl.max()} "
                    f"(ranges differ between files)\n")
        f.write(f"overlap mode: {OVERLAP_MODE}, "
                f"{seg_id.max() + 1} segment(s) drawn as separate lines\n")
        for r in prov:
            extra = (f"\t-{r['dropped']} pt(s) ceded to an earlier scan"
                     if r["dropped"] else "")
            f.write(f"seg{r['segment']}\t{r['name']}\t{r['n']}/{r['ntot']} runs"
                    f"\t{r['reps']} reps/run"
                    f"\t{r['wl_min']:g}-{r['wl_max']:g} nm ({r['npts']} pts){extra}\n")
    print("Saved sources ->", OUT_DIR / "singlet_scan_sources.txt")

    plt.show()


if __name__ == "__main__":
    main(sys.argv[1:] or None)