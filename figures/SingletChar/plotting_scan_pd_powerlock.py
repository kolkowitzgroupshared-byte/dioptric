# -*- coding: utf-8 -*-
"""
plot_confocal_resonance_singlet_scan_pd_powerlock

Redraws the two figures confocal_resonance_singlet_scan_pd_powerlock.main()
makes, from a .txt it saved: the final file, or a per-run snapshot
(per_run/...-run001.txt etc.), which gives the figures as they stood after
that run.

  * The scan figure comes from _build_live_figure() and _update_live_figure()
    in confocal_resonance_singlet_scan_pd, imported from the repo exactly as
    the experiment imports them, and fed the same arguments, rebuilt from the
    saved per-run arrays.
  * The power figure comes from _update_power_figure(), copied unchanged from
    the experiment file below, so it needs only numpy and matplotlib.

The experiment updates both figures at the end of every run. This replays
those updates in the same order, so the result is the experiment's figure
whatever the update functions do inside.

metric_mode is the one input the file does not record. main() defaults to
"per_run"; if you ran it with "pooled", pass that here too.

Usage:
    python plot_confocal_resonance_singlet_scan_pd_powerlock.py FILE.txt
        [--metric-mode pooled] [--save]
or set FILE_PATH below and run the file (F5 in Spyder).

Run it in the environment you run the experiment in, so utils.kplotlib and
majorroutines.confocal.confocal_resonance_singlet_scan_pd import. If they
don't, it tries REPO_PATH and then the repo path saved in the file's config;
failing that it draws the power figure only, in matplotlib's default style.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Used when the file is run without command-line arguments (e.g. in Spyder).
FILE_PATH = r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_scan_pd_powerlock\2026_10\per_run\2026_10_15-00_50_12-(DenseNV)\2026_10_15-02_16_58-(DenseNV)-run001.txt"          # the saved .txt
METRIC_MODE = "per_run"  # main()'s metric_mode: "per_run" (default) or "pooled"
SAVE = False             # also save PNGs next to the .txt
REPO_PATH = None         # the dioptric repo, if it isn't importable already


# ======================================================================
# POWER FIGURE -- copied unchanged from
# confocal_resonance_singlet_scan_pd_powerlock.py
# ======================================================================


def _update_power_figure(fig, ax, wavelengths_nm, targets, lock_power,
                         power_after):
    """Redraw the power figure: the target, the power the plate set before
    each point, and the power read again after acquiring, for every run so
    far. Drawn on screen by the plt.pause() in _update_live_figure()."""
    wl = np.tile(wavelengths_nm, len(lock_power))
    ax.cla()
    ax.plot(wavelengths_nm, 1e3 * np.asarray(targets), "-", color="k", lw=1,
            label="target")
    ax.plot(wl, 1e3 * np.ravel(lock_power), "o", ms=4, alpha=0.6,
            label="set by the plate")
    if np.isfinite(power_after).any():
        ax.plot(wl, 1e3 * np.ravel(power_after), "x", ms=5, alpha=0.6,
                label="after acquiring")
    ax.set_xlabel("Ti:sapph wavelength (nm)")
    ax.set_ylabel("before the dichroic (mW)")
    ax.set_title("Ti:sapph power, held by the plate")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()


# ======================================================================
# LOADING
# ======================================================================


def _import_repo(data):
    """kplotlib and the scan module, imported as the experiment imports them.
    Returns (kpl, scan), or (None, None) if they can't be imported."""

    def _import():
        import utils.kplotlib as kpl
        import majorroutines.confocal.confocal_resonance_singlet_scan_pd as scan
        return kpl, scan

    try:
        return _import()
    except Exception:
        pass
    config = data.get("config") or {}
    for root in (REPO_PATH, config.get("windows_repo_path"),
                 config.get("linux_repo_path")):
        if root and Path(root).is_dir():
            # utils/ as well, for kplotlib's bare `import data_manager`.
            for p in (Path(root), Path(root) / "utils"):
                if str(p) not in sys.path:
                    sys.path.insert(0, str(p))
    try:
        return _import()
    except Exception as err:
        print(f"Couldn't import the repo's plotting code "
              f"({type(err).__name__}: {err}), so only the power figure will "
              f"be drawn, in matplotlib's default style. Set REPO_PATH to the "
              f"dioptric repo to get the scan figure.")
        return None, None


def _array(data, key):
    """A saved array, with JSON's nulls back as NaN."""
    return np.asarray(data[key], dtype=float)


# ======================================================================
# PLOTTING
# ======================================================================


def plot(file_path, metric_mode=METRIC_MODE, save=SAVE):
    """Redraw the experiment's figures from file_path. Returns (scan figure,
    power figure); either is None if it couldn't be drawn."""
    file_path = Path(file_path)
    with open(file_path) as f:
        data = json.load(f)

    kpl, scan = _import_repo(data)
    if kpl is not None:
        kpl.init_kplotlib()

    wavelengths_nm = _array(data, "wavelengths_nm")
    ms0_off_counts = _array(data, "ms0_off_counts")
    ms0_on_counts = _array(data, "ms0_on_counts")
    ms1_off_counts = _array(data, "ms1_off_counts")
    ms1_on_counts = _array(data, "ms1_on_counts")
    burst_shapes = _array(data, "burst_avg_v")
    # The burst windows the experiment froze after priming.
    windows = None
    if data.get("burst_window_bump") is not None:
        windows = {k: tuple(data[f"burst_window_{k}"])
                   for k in ("bump", "base", "pre")}
        windows["warnings"] = []

    # The runs that ran; a per-run snapshot holds NaN for the ones after it.
    gates = np.stack([ms0_off_counts, ms0_on_counts, ms1_off_counts,
                      ms1_on_counts])
    ran = np.flatnonzero(np.isfinite(gates).any(axis=(0, 2)))
    if ran.size == 0:
        raise ValueError(f"No data in {file_path}")
    num_done = int(ran[-1]) + 1

    power_lock = bool(data.get("power_lock"))
    if power_lock:
        targets = _array(data, "target_power_w")
        lock_power = _array(data, "lock_power_w")
        power_after = _array(data, "power_after_w")

    print(f"{file_path.name}: {wavelengths_nm.size} wavelengths, "
          f"{num_done} of {data['num_runs']} run(s), "
          f"metric_mode={metric_mode!r}")

    # In the experiment's order: the power figure first, so the scan's figure
    # stays the current one for the plt.tight_layout() in
    # _update_live_figure().
    power_fig = power_ax = fig = axes = handles = None
    if power_lock:
        power_fig, power_ax = plt.subplots(figsize=(7, 3.6))
    if scan is not None:
        fig, axes, handles = scan._build_live_figure()

    # The experiment's end-of-run plot update, replayed run by run.
    for run_ind in range(num_done):
        if power_fig is not None:
            _update_power_figure(power_fig, power_ax, wavelengths_nm, targets,
                                 lock_power[:run_ind + 1],
                                 power_after[:run_ind + 1])
        if fig is None:
            continue
        sl = slice(None, run_ind + 1)
        ms0_off_m, ms0_off_s = scan._nanmean_ste(ms0_off_counts[sl])
        ms1_off_m, ms1_off_s = scan._nanmean_ste(ms1_off_counts[sl])
        ms0_on_m, ms0_on_s = scan._nanmean_ste(ms0_on_counts[sl])
        ms1_on_m, ms1_on_s = scan._nanmean_ste(ms1_on_counts[sl])
        if metric_mode == "pooled":
            pooled_m, pooled_e = scan.pooled_metrics(
                ms0_off_counts[sl], ms0_on_counts[sl],
                ms1_off_counts[sl], ms1_on_counts[sl])
            resp0_m, resp0_s = pooled_m["ms0_response"], pooled_e["ms0_response"]
            resp1_m, resp1_s = pooled_m["ms1_response"], pooled_e["ms1_response"]
            dresp_m, dresp_s = pooled_m["delta_response"], pooled_e["delta_response"]
        else:
            mr = scan._compute_all_metrics(
                ms0_off_counts[sl], ms0_on_counts[sl],
                ms1_off_counts[sl], ms1_on_counts[sl])
            resp0_m, resp0_s = scan._nanmean_ste(mr["ms0_response"])
            resp1_m, resp1_s = scan._nanmean_ste(mr["ms1_response"])
            dresp_m, dresp_s = scan._nanmean_ste(mr["delta_response"])
        scan._update_live_figure(
            wavelengths_nm, axes, handles,
            ms0_off_m, ms1_off_m, ms0_on_m, ms1_on_m,
            ms0_off_ste=ms0_off_s, ms1_off_ste=ms1_off_s,
            ms0_on_ste=ms0_on_s, ms1_on_ste=ms1_on_s,
            resp_ms0_mean=resp0_m, resp_ms1_mean=resp1_m,
            resp_ms0_ste=resp0_s, resp_ms1_ste=resp1_s,
            delta_resp_mean=dresp_m, delta_resp_ste=dresp_s,
            burst_by_gate=np.nanmean(burst_shapes[run_ind], axis=0),
            windows=windows)

    if save:
        # PNG at 300 dpi, as dm.save_figure does, named as the experiment
        # names its figures.
        for f, suffix in ((fig, ""), (power_fig, "-power")):
            if f is not None:
                out = file_path.with_name(f"{file_path.stem}{suffix}.png")
                f.savefig(out, dpi=300, bbox_inches="tight")
                print(f"saved {out}")

    # kplotlib switches interactive mode on, under which show() doesn't wait,
    # so `python this_file.py` would close the windows as soon as it ended.
    interactive = plt.isinteractive()
    plt.ioff()
    plt.show()
    if interactive:
        plt.ion()
    return fig, power_fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Redraw the figures of "
                    "confocal_resonance_singlet_scan_pd_powerlock from one "
                    "of its saved .txt files.")
    parser.add_argument("file", nargs="?", default=FILE_PATH,
                        help="the .txt (default: FILE_PATH in this file)")
    parser.add_argument("--metric-mode", choices=("per_run", "pooled"),
                        default=METRIC_MODE,
                        help="the metric_mode main() ran with; the file "
                             "doesn't record it (default: %(default)s)")
    parser.add_argument("--save", action="store_true", default=SAVE,
                        help="also save the figures as PNGs next to the .txt")
    args = parser.parse_args()
    if not args.file:
        parser.error("give the .txt to plot, or set FILE_PATH at the top")
    plot(args.file, metric_mode=args.metric_mode, save=args.save)