#!/usr/bin/env python3
"""
Reflection and transmission spectra from Ti:Sapph power-vs-wavelength scans.

Combines up to three files saved by the `tisapph_power_vs_wavelength` routine
(JSON written with a .txt extension):

    incident     power meter in the incident beam
    reflected    power meter in the beam reflected by the sample
    transmitted  power meter in the beam transmitted by the sample (optional)

and plots R = P_reflected / P_incident and T = P_transmitted / P_incident.

The scans are taken one after another, and the laser does not always land in
the same state (power) at a given wavelength each time. That shows up as
isolated spikes in R and T, such as T = 130 %. Before smoothing, the script
removes
  * points where the laser was unstable during the readings (std/mean of a
    scan above UNSTABLE_REL_STD, usually a mode hop), and
  * spikes: points far from the smoothed curve through their neighbours.
The remaining points are drawn faintly with the smoothed curve on top; the
power panel stays raw, since those are the values the ratios are built from.

Usage
-----
    python plot_reflection_transmission.py               # file names set below
    python plot_reflection_transmission.py -t <transmission file>.txt
    python plot_reflection_transmission.py -i inc.txt -r ref.txt -t trans.txt --no-show

Saves <incident timestamp>-R-spectrum.png/.csv (-RT- once T is included) next
to the incident file, or in the folder given with --out.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

# =============================================================================
# Settings
# =============================================================================
INCIDENT_FILE = r"G:\nvdata\pc_cryo\branch_master\Tisapph_power_vs_wavelength\2026_11\2026_11_24-17_28_07-tisapph-power-vs-wavelength.txt"
REFLECTED_FILE = r"G:\nvdata\pc_cryo\branch_master\Tisapph_power_vs_wavelength\2026_11\2026_11_24-17_56_08-tisapph-power-vs-wavelength.txt"
# TRANSMITTED_FILE = r"G:\nvdata\pc_cryo\branch_master\Tisapph_power_vs_wavelength\2026_11\2026_11_16-16_35_41-tisapph-power-vs-wavelength.txt"  # None = R only
TRANSMITTED_FILE =  r"G:\nvdata\pc_cryo\branch_master\Tisapph_power_vs_wavelength\2026_11\2026_11_24-18_59_05-tisapph-power-vs-wavelength.txt"
# Folder with the data files (None = the folder this script is in). Names are
# also looked up in the current working directory; full paths work as well.
DATA_DIR = None

# Power-meter reading with the laser blocked, for each configuration [W].
# Subtracted before taking ratios -- this matters where the reflected power is
# only a few uW. Leave at 0.0 if you didn't measure it.
BACKGROUND_W = {"incident": 0.0, "reflected": 0.0, "transmitted": 0.0}

# Drop points whose incident power is below this fraction of its maximum
# (ratios get unreliable at the edges of the tuning range). 0 keeps everything.
MIN_INCIDENT_FRACTION = 0.0

# --- Removing bad points -------------------------------------------------------
# Removed before the final smoothing:
#   * unstable laser: std/mean of a scan involved is above UNSTABLE_REL_STD;
#   * spikes: points more than SPIKE_SIGMA times the local scatter away from
#     the smoothed curve (repeated until nothing changes). Judged on log scale,
#     so it works the same for R ~ 0.3 % and T ~ 100 %. Lower SPIKE_SIGMA
#     removes more points; None turns spike removal off.
# There is deliberately no flat "T > 100 %" cut: T is close to 100 %, so normal
# scatter puts about half of the good points above 100 %. A flat cut would drop
# those and keep the low spikes, biasing T low.
UNSTABLE_REL_STD = 0.01
SPIKE_SIGMA = 3.0
SHOW_REMOVED = False    # True = also draw removed points as grey crosses

# --- Smoothing -----------------------------------------------------------------
# FWHM (nm) of the smoothing per panel, also used as the reference curve for
# spike removal. R gets a narrow window so its fringes survive; the flat T can
# take more. 0 = no smoothing (spike removal then uses the default widths).
SMOOTH_FWHM_NM = {"R": 3.0, "T": 12.0}

RT_YSCALE = "linear"       # R and T panels: "linear", "log", or "auto" (log if >1.5 decades)
SAMPLE_NAME = ""         # added to the figure title
FIG_FORMATS = ("png",)   # add "pdf" or "svg" for vector output

# =============================================================================
SCAN_COLORS = {"incident": "0.25", "reflected": "tab:blue", "transmitted": "tab:red"}
DEFAULT_FWHM_NM = {"R": 4.0, "T": 12.0}  # reference widths when smoothing is off
NOISE_HALF_WINDOW = 10                   # local scatter from +/-10 points
PANELS = {  # spectrum -> (y label, color)
    "R": ("Reflectance R (%)", SCAN_COLORS["reflected"]),
    "T": ("Transmittance T (%)", SCAN_COLORS["transmitted"]),
}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def find_file(name, data_dir):
    """Path to `name`, looked up as given, then inside data_dir."""
    path = Path(name).expanduser()
    for candidate in (path, data_dir / path):
        if candidate.is_file():
            return candidate.resolve()
    looked = sorted({str(Path.cwd().resolve()), str(data_dir.resolve())})
    sys.exit(f"Can't find '{name}' (looked in: {', '.join(looked)}).\n"
             "Set DATA_DIR at the top of the script or pass the full path.")


def load_scan(path, background_w=0.0):
    """Wavelength [nm], mean power [W] and its std [W] from one scan file."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    wl = np.asarray(d["wavelength_nm"], dtype=float)
    p = np.asarray(d["mean_power_w"], dtype=float)
    s = np.asarray(d.get("std_power_w") or [np.nan] * len(p), dtype=float)

    # An unfinished scan can hold fewer points than the wavelength list, or nulls.
    n = min(len(wl), len(p), len(s))
    if isinstance(d.get("points_completed"), int):
        n = min(n, d["points_completed"])
    wl, p, s = wl[:n], p[:n], s[:n]
    keep = np.isfinite(wl) & np.isfinite(p)
    if not keep.any():
        sys.exit(f"{path.name}: no completed points.")
    wl, p, s = wl[keep], p[keep], s[keep]
    order = np.argsort(wl)
    return {
        "path": path,
        "timestamp": d.get("timestamp", path.stem),
        "wl": wl[order],
        "p": p[order] - background_w,
        "s": s[order],
    }


def on_grid(scan, wl_ref, label):
    """Power and std of `scan` on the wavelength grid wl_ref (NaN where not measured)."""
    wl, p, s = scan["wl"], scan["p"], scan["s"]
    p_new = np.full(wl_ref.shape, np.nan)
    s_new = np.full(wl_ref.shape, np.nan)

    # Same wavelength list (or part of it, e.g. an unfinished scan): match point by point.
    idx = np.abs(wl_ref[:, None] - wl[None, :]).argmin(axis=0)
    if np.allclose(wl_ref[idx], wl, atol=1e-3) and np.unique(idx).size == idx.size:
        p_new[idx], s_new[idx] = p, s
        return p_new, s_new

    # Otherwise interpolate. The laser power jumps a lot between neighbouring
    # wavelengths, so this is only approximate.
    print(f"  WARNING: the {label} scan uses a different wavelength list than the "
          "incident scan, so it is interpolated.\n  Expect a few % of point-to-point "
          "error; rerun with the same wavelength settings for accurate ratios.")
    inside = (wl_ref >= wl[0]) & (wl_ref <= wl[-1])
    p_new[inside] = np.interp(wl_ref[inside], wl, p)
    s_new[inside] = np.interp(wl_ref[inside], wl, s)
    return p_new, s_new


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def ratio(num, num_err, den, den_err):
    """num / den with first-order (uncorrelated) error propagation."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num / den
        r_err = np.sqrt(num_err**2 + (r * den_err) ** 2) / np.abs(den)
    return r, r_err


def find_spikes(wl, y, usable, fwhm_nm, n_sigma):
    """Sigma-clip around the smoothed curve: True for points more than n_sigma
    times the local scatter (robust, from the kept points nearby) away from the
    curve predicted by their neighbours. Repeats with the remaining points
    until nothing changes; points dropped early can come back once a big
    neighbouring spike is gone. Points that can't be judged are kept."""
    keep = usable & np.isfinite(y) & (y > 0)
    if keep.sum() < 10:  # too few points to tell a spike from structure
        return np.zeros_like(usable)
    for _ in range(10):
        with np.errstate(invalid="ignore", divide="ignore"):
            ref = smooth(wl, y, keep, fwhm_nm, at=usable, leave_out=True)
            resid = np.abs(np.log(y / ref))
        scale = np.full(y.shape, np.nan)
        for i in range(y.size):
            near = slice(max(0, i - NOISE_HALF_WINDOW), i + NOISE_HALF_WINDOW + 1)
            r = resid[near][keep[near]]
            if r.size >= 5:
                scale[i] = 1.4826 * np.median(r)
        with np.errstate(invalid="ignore"):
            new_keep = usable & ~(resid > n_sigma * scale)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return usable & ~keep


def smooth(wl, y, keep, fwhm_nm, at=None, leave_out=False):
    """Gaussian-weighted local quadratic fit to log(y) over the kept points: a
    Savitzky-Golay-style smoother that also bridges the gaps left by removed
    points. Evaluated where `at` is True (default: between the first and last
    kept point, i.e. no extrapolation). With leave_out=True, the value at each
    wavelength is predicted from its neighbours only, so a spike can't pull
    the curve towards itself."""
    out = np.full(wl.shape, np.nan)
    ok = keep & np.isfinite(y) & (y > 0)
    if not fwhm_nm or ok.sum() < 5:
        return out
    x, z = wl[ok], np.log(y[ok])
    if at is None:
        at = (wl >= x[0]) & (wl <= x[-1])
    sigma = fwhm_nm / 2.3548
    for i in np.where(at)[0]:
        dx = x - wl[i]
        w = np.exp(-0.5 * (dx / sigma) ** 2)
        near = (w > 1e-3) & ~(leave_out & (np.abs(dx) < 1e-6))
        if near.sum() < 5:
            continue
        sw = np.sqrt(w[near])
        coef = np.linalg.lstsq(np.vander(dx[near], 3) * sw[:, None], z[near] * sw,
                               rcond=None)[0]
        out[i] = np.exp(coef[-1])
    return out


def analyse(wl, P, S):
    """R and T with their errors, which points to remove, and the smoothed curves."""
    with np.errstate(divide="ignore", invalid="ignore"):
        unstable = {k: S[k] / np.abs(P[k]) > UNSTABLE_REL_STD for k in P}
    low = ~(P["incident"] > MIN_INCIDENT_FRACTION * np.nanmax(P["incident"]))

    results = {}
    for name, key in (("R", "reflected"), ("T", "transmitted")):
        if key not in P:
            continue
        y, err = ratio(P[key], S[key], P["incident"], S["incident"])
        measured = np.isfinite(y)
        low_pts = measured & low
        unstable_pts = measured & ~low & (unstable["incident"] | unstable[key])
        usable = measured & ~low_pts & ~unstable_pts
        fwhm = SMOOTH_FWHM_NM.get(name) or 0.0
        if SPIKE_SIGMA:
            spikes = find_spikes(wl, y, usable, fwhm or DEFAULT_FWHM_NM[name], SPIKE_SIGMA)
        else:
            spikes = np.zeros_like(usable)
        keep = usable & ~spikes
        results[name] = {
            "y": y, "err": err, "keep": keep, "removed": measured & ~keep,
            "reasons": {"spike": spikes, "unstable laser": unstable_pts,
                        "low incident power": low_pts},
            "smooth": smooth(wl, y, keep, fwhm),
        }
    return results


# --------------------------------------------------------------------------- #
# Plotting / saving
# --------------------------------------------------------------------------- #
def scan_time(timestamp):
    """'2026_11_16-15_34_33' -> '15:34:33'."""
    parts = str(timestamp).split("-")
    return parts[1].replace("_", ":") if len(parts) > 1 else str(timestamp)


def pick_scale(y, setting):
    if setting in ("linear", "log"):
        return setting
    pos = y[np.isfinite(y) & (y > 0)]
    return "log" if pos.size and pos.max() / pos.min() > 30 else "linear"


def plot(wl, P, results, scans):
    n_rows = 1 + len(results)
    fig, axes = plt.subplots(n_rows, 1, sharex=True, figsize=(8, 1.0 + 2.6 * n_rows))
    plain = FuncFormatter(lambda v, _: f"{v:g}")  # 0.1, 1, 10 instead of 10^-1 ...

    # Measured powers (raw: these are what the ratios are built from)
    ax = axes[0]
    for key, p in P.items():
        ax.plot(wl, 1e3 * p, color=SCAN_COLORS[key], lw=1.2,
                label=f"{key.capitalize()}  ({scan_time(scans[key]['timestamp'])})")
    ax.set_yscale("linear")
    ax.yaxis.set_major_formatter(plain)
    ax.set_ylabel("Power (mW)")
    ax.legend(fontsize=8)
    title = "Reflection / transmission spectrum"
    ax.set_title(f"{title} — {SAMPLE_NAME}" if SAMPLE_NAME else title)

    # R and T: kept points faint, smoothed curve on top
    for ax, (name, res) in zip(axes[1:], results.items()):
        ylabel, color = PANELS[name]
        y, keep, removed = 100 * res["y"], res["keep"], res["removed"]
        ax.set_yscale(pick_scale(y[keep], RT_YSCALE))
        ax.plot(wl[keep], y[keep], ".", color=color, ms=4, alpha=0.35, label="measured")
        if SHOW_REMOVED and removed.any():
            ax.plot(wl[removed], y[removed], "x", color="0.5", ms=5, mew=1,
                    label=f"removed ({removed.sum()})")
        if np.isfinite(res["smooth"]).any():
            ax.plot(wl, 100 * res["smooth"], "-", color=color, lw=2,
                    label=f"smoothed")
        if ax.get_yscale() == "log":
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(plain)
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Wavelength (nm)")
    fig.tight_layout()
    return fig


def write_csv(path, wl, P, S, results, scans):
    cols = {"wavelength_nm": wl}
    for key in P:
        cols[f"P_{key}_W"] = P[key]
        cols[f"P_{key}_std_W"] = S[key]
    for name, res in results.items():
        cols[name] = res["y"]
        cols[f"{name}_err"] = res["err"]
        cols[f"{name}_removed"] = res["removed"].astype(float)
        cols[f"{name}_smooth"] = res["smooth"]

    header = [f"# {key}: {scans[key]['path'].name} (background {BACKGROUND_W.get(key, 0.0):g} W subtracted)"
              for key in P]
    header += ["# R and T are fractions (not %). *_err = +/-1 sigma spread of the readings, "
               "propagated. *_removed = 1 for spikes / unstable laser / low incident power "
               "(left out of the smoothing). *_smooth = smoothed curve.",
               ",".join(cols)]
    np.savetxt(path, np.column_stack(list(cols.values())), delimiter=",",
               fmt="%.8g", header="\n".join(header), comments="")


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description="Plot R and T spectra from tisapph_power_vs_wavelength scans.")
    parser.add_argument("-i", "--incident", default=INCIDENT_FILE)
    parser.add_argument("-r", "--reflected", default=REFLECTED_FILE)
    parser.add_argument("-t", "--transmitted", default=TRANSMITTED_FILE)
    parser.add_argument("-o", "--out", default=None,
                        help="output folder (default: folder of the incident file)")
    parser.add_argument("--no-show", action="store_true",
                        help="save the figure without opening a window")
    args, unknown = parser.parse_known_args()  # tolerant of IDE / notebook args
    if unknown:
        print("Ignoring unrecognized arguments:", " ".join(unknown))

    if DATA_DIR is not None:
        data_dir = Path(DATA_DIR).expanduser()
    else:
        try:
            data_dir = Path(__file__).resolve().parent
        except NameError:  # pasted into a notebook / interactive console
            data_dir = Path.cwd()

    # Load
    names = {"incident": args.incident, "reflected": args.reflected,
             "transmitted": args.transmitted}
    if not names["incident"] or not (names["reflected"] or names["transmitted"]):
        sys.exit("Need an incident scan plus a reflected and/or transmitted scan.")
    scans = {}
    for key, name in names.items():
        if name:
            scans[key] = load_scan(find_file(name, data_dir), BACKGROUND_W.get(key, 0.0))
            sc = scans[key]
            print(f"{key:<12s} {sc['path'].name}   {sc['wl'].size} pts, "
                  f"{sc['wl'][0]:.1f}-{sc['wl'][-1]:.1f} nm")
        else:
            print(f"{key:<12s} (none)")

    # Put everything on the incident wavelength grid
    wl = scans["incident"]["wl"]
    P = {"incident": scans["incident"]["p"]}
    S = {"incident": scans["incident"]["s"]}
    for key in ("reflected", "transmitted"):
        if key in scans:
            P[key], S[key] = on_grid(scans[key], wl, key)

    results = analyse(wl, P, S)

    # Console summary
    print()

    def pct(v):
        return f"{100 * v:.1f}" if v >= 0.1 else f"{100 * v:.3g}"

    for name, res in results.items():
        y, ys = res["y"], res["smooth"]
        line = f"{name}: median {pct(np.nanmedian(y[res['keep']]))} % of kept points"
        if np.isfinite(ys).any():
            i, j = np.nanargmin(ys), np.nanargmax(ys)
            line += (f";  smoothed curve {pct(ys[i])} % ({wl[i]:.1f} nm) to "
                     f"{pct(ys[j])} % ({wl[j]:.1f} nm)")
        print(line)
        for why, m in res["reasons"].items():
            if m.any():
                print(f"   removed {m.sum()} ({why}): " + ", ".join(f"{w:.1f}" for w in wl[m]) + " nm")
        if np.nanmedian(y) > 1.5:
            key = "reflected" if name == "R" else "transmitted"
            print(f"   warning: {name} >> 100 % -- are the incident and {key} files swapped?")

    # Save
    fig = plot(wl, P, results, scans)
    out_dir = Path(args.out).expanduser() if args.out else scans["incident"]["path"].parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{scans['incident']['timestamp']}-{''.join(results)}-spectrum"
    saved = [out_dir / f"{stem}.{ext}" for ext in FIG_FORMATS]
    for path in saved:
        fig.savefig(path, dpi=200)
    write_csv(out_dir / f"{stem}.csv", wl, P, S, results, scans)
    print("\nSaved:", *saved, out_dir / f"{stem}.csv", sep="\n  ")

    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()