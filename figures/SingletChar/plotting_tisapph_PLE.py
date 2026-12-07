# -*- coding: utf-8 -*-
"""
plot_tisapph_ple.py -- plots a data file saved by
confocal_tisapph_ple_pd_dig.py. Plotting only: no hardware, nothing is
measured or changed.

    data = load_data(r"G:\\nvdata\\...\\2026_10_25-06_18_33-_DenseNV_.txt")
    plot_ple(data)                       # sweep="auto": decided from the data
    plot_ple(data, sweep="wavelength")   # PLE spectrum at fixed power
    plot_ple(data, sweep="power")        # power dependence at fixed wavelength
    plot_ple(data, sweep="both")         # both figures

sweep
-----
"wavelength"  The routine's own figure: the averaged trace of one point,
              pl against wavelength, the Ti:sapph power, and every trace as
              a map. With several target powers in one file, one curve per
              power.
"power"       The same four panels with power on the axes: pl against the
              MEASURED power on log-log axes with the fitted slope (1 for
              reflection or one-photon fluorescence, 2 for two-photon; see
              fit_power_law for how it is fitted),
              the measured power against the target, and the map by power.
              One curve per wavelength. Measure it by repeating a wavelength
              with one target per entry, e.g. wavelengths_nm=[750] * 6,
              target_power_w=[4e-3, 6e-3, 9e-3, 13e-3, 20e-3, 30e-3].
"both"        Both figures, e.g. for a file with several wavelengths, each
              at several powers.
"auto"        "wavelength" if only the wavelength varies, "power" if only
              the power does, "both" if both do.

Compared with the routine's live figure, the pl panel shows the readout
only: no "last 10 % of it" curve and no "power not on target" marks.

Units on the plots: mV on the PD (pd_sign applied), mW between the PBS and
the dichroic, ms from the Ti:sapph turning on.
"""

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scipy.optimize import curve_fit

SWEEPS = ("auto", "wavelength", "power", "both")


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_data(source):
    """The saved data as a dict, from a path to the .txt file or, failing
    that, from a file stem through utils.data_manager. A dict is passed
    through unchanged."""
    if isinstance(source, dict):
        return source
    path = Path(source)
    for candidate in (path, path.with_suffix(".txt")):
        if candidate.is_file():
            return json.loads(candidate.read_text())
    from utils import data_manager as dm   # only needed for a bare file stem
    return dm.get_raw_data(file_stem=str(source), load_npz=True)


def _nanmean0(a):
    """nanmean over axis 0 that stays quiet about all-NaN columns."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(np.asarray(a, dtype=float), axis=0)


def _points(data, power_from):
    """Everything plotted, one entry per point of the file (per wavelength
    entry, averaged over runs)."""
    wl = np.asarray(data["wavelengths_nm"], dtype=float)
    n = wl.size
    target = (np.full(n, np.nan) if data.get("target_power_w") is None
              else np.asarray(data["target_power_w"], dtype=float))
    before = _nanmean0(data["power_w"])
    after = (_nanmean0(data["power_after_w"]) if "power_after_w" in data
             else np.full(n, np.nan))
    if power_from == "before":
        measured = before
    elif power_from == "after":
        measured = after
    elif power_from == "mean":
        measured = np.where(np.isfinite(after), (before + after) / 2, before)
    else:
        raise ValueError('power_from must be "before", "after" or "mean"')
    traces = np.asarray(data["traces"], dtype=float)   # [run][entry][bin]
    dark = np.asarray(data["dark_v"], dtype=float)     # [run][entry]
    pl = np.asarray(data["pl_mean_v"], dtype=float)
    return {
        "wl": wl,
        "target": target,
        "before": before,
        "after": after,
        "measured": measured,
        "pl": pl,
        "err": np.asarray(data["pl_ste_v"], dtype=float),
        "traces_runs": traces,                          # raw, as on the PD
        "trace": _nanmean0(traces),                     # ... averaged over runs
        "trace_sub": _nanmean0(traces - dark[..., None]),
        "ok": np.isfinite(pl),
        "t_ms": np.asarray(data["t_ms"], dtype=float),
        "windows_ms": data["daq"]["windows_ms"],
        "edges_ms": data["daq"]["edges_ms"],
        "readout_s": float(data.get("readout_s", np.nan)),
        "step_order": data.get("step_order"),
    }


def _groups(values, decimals):
    """Indices of the entries sharing each value (NaNs together), the
    values in ascending order."""
    key = np.round(np.nan_to_num(values, nan=-1.0), decimals)
    return [(float(np.asarray(values)[key == k][0]), np.flatnonzero(key == k))
            for k in np.unique(key)]


def _choose(sweep, pts):
    if sweep not in SWEEPS:
        raise ValueError(f"sweep must be one of {SWEEPS}")
    if sweep != "auto":
        return ["wavelength", "power"] if sweep == "both" else [sweep]
    ok = pts["ok"]
    n_wl = len(_groups(pts["wl"][ok], 3))
    n_p = len(_groups(pts["target"][ok], 9))
    if n_wl > 1 and n_p > 1:
        return ["wavelength", "power"]
    return ["power"] if n_p > 1 else ["wavelength"]


def _trace_index(trace, pts):
    """(entry, run) shown in the first panel. "last": the last point
    measured, from the run it was measured in -- exactly the live figure's
    last frame. "max" (largest pl) or an entry index: averaged over runs
    (run None)."""
    ok = np.flatnonzero(pts["ok"])
    if ok.size == 0:
        raise ValueError("the file holds no measured point")
    if isinstance(trace, (int, np.integer)):
        return int(trace), None
    if trace == "max":
        return int(ok[np.nanargmax(pts["pl"][ok])]), None
    if trace != "last":
        raise ValueError('trace must be "last", "max" or an entry index')
    order = pts["step_order"] or []
    traces = pts["traces_runs"]
    for run in range(len(order) - 1, -1, -1):
        done = [k for k in order[run]
                if k >= 0 and np.any(np.isfinite(traces[run][k]))]
        if done:
            return int(done[-1]), run
    return int(ok[-1]), None


# ---------------------------------------------------------------------------
# the figure, as the routine builds it
# ---------------------------------------------------------------------------
_SHADE = {"dark": "gray", "readout": "tab:green", "post": "gray"}


def _shade(ax, windows_ms, edges_ms):
    """Shade the averaged windows and mark the Ti:sapph edges."""
    for name, color in _SHADE.items():
        span = windows_ms.get(name)
        if span is not None:
            ax.axvspan(span[0], span[1], color=color, alpha=0.12, lw=0)
    for edge in edges_ms:
        ax.axvline(edge, color="tab:red", lw=0.8, ls="--")


def _build_figure():
    # The tight layout from the start. kplotlib switches on matplotlib's
    # constrained layout, and once a colorbar exists matplotlib refuses to
    # change layouts, so a tight_layout() later would raise. (The routine's
    # live figure ends up tight too: its first redraw comes before the
    # colorbar does.)
    try:
        fig = plt.figure(figsize=(13, 8), layout="tight")
    except TypeError:   # matplotlib < 3.5 has no layout engines
        fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.04])
    axes = np.array([[fig.add_subplot(gs[i, j]) for j in range(2)]
                     for i in range(2)])
    cax = fig.add_subplot(gs[1, 2])   # the map's colour bar
    fig.suptitle("Ti:sapph PLE")
    return fig, axes, cax


def _thin(img, t, max_cols):
    """Average neighbouring columns so the map has at most max_cols."""
    k = max(1, -(-img.shape[1] // max_cols))
    n = img.shape[1] // k
    return (img[:, : n * k].reshape(img.shape[0], n, k).mean(axis=2),
            t[: n * k].reshape(n, k).mean(axis=1))


def _panel_trace(ax, pts, k, run, title):
    """Entry k's period-averaged trace from one run, or averaged over runs
    (run None)."""
    trace = pts["trace"][k] if run is None else pts["traces_runs"][run][k]
    if run is None:
        title = title.replace("period-averaged", "averaged over runs")
    ax.plot(pts["t_ms"], trace * 1e3, lw=0.8, color="k")
    _shade(ax, pts["windows_ms"], pts["edges_ms"])
    ax.set_title(title)
    ax.set_xlabel("time from Ti:sapph on (ms)")
    ax.set_ylabel("PD (mV)")


def _panel_map(ax, cax, pts, rows, y_values, y_label, tick_labels=None):
    """Dark-subtracted traces, one row per entry in `rows` (in that order).
    y_values: the row positions, or None for evenly spaced rows labelled
    with tick_labels."""
    img = pts["trace_sub"][rows]
    cax.set_visible(len(rows) >= 2)
    if len(rows) >= 2:
        img_t, t_t = _thin(img, pts["t_ms"], 800)
        y = np.arange(len(rows)) if y_values is None else y_values
        mesh = ax.pcolormesh(t_t, y, np.ma.masked_invalid(img_t * 1e3),
                             shading="nearest")
        ax.figure.colorbar(mesh, cax=cax, label="PD - dark (mV)")
        for edge in pts["edges_ms"]:
            ax.axvline(edge, color="w", lw=0.6, ls="--")
        if y_values is None:
            step = max(1, -(-len(rows) // 12))     # at most ~12 labels
            ax.set_yticks(np.arange(len(rows))[::step])
            ax.set_yticklabels(tick_labels[::step], fontsize=8)
    else:
        ax.text(0.5, 0.5, "the map needs 2 points or more", ha="center",
                va="center", transform=ax.transAxes)
    ax.set_xlabel("time from Ti:sapph on (ms)")
    ax.set_ylabel(y_label)
    ax.set_title("traces, dark subtracted")


def _finish(fig):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fig.tight_layout()
        except RuntimeError:   # another layout engine with a colorbar: keep it
            pass


# ---------------------------------------------------------------------------
# wavelength sweep at fixed power
# ---------------------------------------------------------------------------
def _figure_wavelength(pts, k_trace, run):
    fig, axes, cax = _build_figure()
    ok = pts["ok"]
    by_power = _groups(pts["target"][ok], 9)
    several = len(by_power) > 1
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    _panel_trace(axes[0, 0], pts, k_trace, run,
                 f"{pts['wl'][k_trace]:.3f} nm, period-averaged")

    # pl against wavelength: the readout only, one curve per target power
    ax = axes[0, 1]
    for g, (p, idx) in enumerate(by_power):
        idx = np.flatnonzero(ok)[idx]
        idx = idx[np.argsort(pts["wl"][idx])]
        err = pts["err"][idx] * 1e3
        ax.errorbar(pts["wl"][idx], pts["pl"][idx] * 1e3,
                    yerr=np.where(np.isfinite(err), err, 0.0), fmt="o-",
                    ms=4, capsize=2, color=colors[g % len(colors)],
                    label=f"target {p * 1e3:g} mW" if several else None)
    ax.axhline(0.0, color="gray", lw=0.7, ls="--")
    ax.set_xlabel("Ti:sapph wavelength (nm)")
    ax.set_ylabel("pl = readout - dark (mV)")
    ax.set_title(f"PLE, readout {pts['readout_s'] * 1e3:.1f} ms, over runs")
    if several:
        ax.legend(fontsize=8)

    # the power: before and after the periods, and the target
    ax = axes[1, 0]
    for g, (p, idx) in enumerate(by_power):
        idx = np.flatnonzero(ok)[idx]
        idx = idx[np.argsort(pts["wl"][idx])]
        c = colors[g % len(colors)] if several else None
        wl = pts["wl"][idx]
        ax.plot(wl, pts["before"][idx] * 1e3, "o", ms=4, color=c,
                label=f"target {p * 1e3:g} mW" if several
                else "before the periods")
        if np.any(np.isfinite(pts["after"][idx])):
            ax.plot(wl, pts["after"][idx] * 1e3, ".", color=c,
                    label=None if several else "after")
        if np.any(np.isfinite(pts["target"][idx])):
            ax.plot(wl, pts["target"][idx] * 1e3, "-", lw=1, color=c,
                    label=None if several else "target")
    ax.set_xlabel("Ti:sapph wavelength (nm)")
    ax.set_ylabel("power before the dichroic (mW)")
    ax.set_title("Ti:sapph power" + (" (dots: before, small: after)"
                                     if several else ""))
    ax.legend(fontsize=8)

    # the map: by wavelength, as the routine draws it when each wavelength
    # is there once; labelled rows when some appear at several powers
    rows = np.flatnonzero(ok)
    rows = rows[np.lexsort((pts["target"][rows], pts["wl"][rows]))]
    if len(np.unique(np.round(pts["wl"][rows], 3))) == len(rows):
        _panel_map(axes[1, 1], cax, pts, rows, pts["wl"][rows],
                   "Ti:sapph wavelength (nm)")
    else:
        labels = [f"{pts['wl'][k]:g} nm, {pts['target'][k] * 1e3:g} mW"
                  for k in rows]
        _panel_map(axes[1, 1], cax, pts, rows, None, "point", labels)
    _finish(fig)
    return fig


# ---------------------------------------------------------------------------
# power sweep at fixed wavelength
# ---------------------------------------------------------------------------
def fit_power_law(power_w, pl_v, err_v=None):
    """pl = A * (power / p0)**slope, fitted to the points as they are, in
    linear space -- so points with pl <= 0 count too, though they cannot be
    drawn on log axes. The noise on pl is the PD's, the same at every
    power, so every point gets one error bar: the pooled (rms) standard
    error of the points. The slope's error comes from that bar, widened
    when the points scatter more than it says. (Weighting by each point's
    own error bar is worse: from a few runs those bars are themselves very
    noisy, and in tests that made the quoted error up to 4x too small.)

    Returns (slope, slope_err, A, p0), p0 the geometric mean power, or None
    with fewer than 2 usable points or when the fit fails.
    """
    p = np.asarray(power_w, dtype=float)
    y = np.asarray(pl_v, dtype=float)
    e = (np.full(p.size, np.nan) if err_v is None
         else np.asarray(err_v, dtype=float))
    ok = np.isfinite(p) & np.isfinite(y) & (p > 0)
    n = int(ok.sum())
    if n < 2:
        return None
    p, y, e = p[ok], y[ok], e[ok]
    p0 = float(np.exp(np.mean(np.log(p))))
    good = np.isfinite(e) & (e > 0)
    pooled = float(np.sqrt(np.mean(e[good] ** 2))) if good.any() else np.nan

    # starting guess from the positive points in log-log
    pos = y > 0
    slope0 = (np.polyfit(np.log(p[pos]), np.log(y[pos]), 1)[0]
              if pos.sum() >= 2 else 1.0)

    def model(pp, amp, slope):
        return amp * (pp / p0) ** slope

    try:
        if np.isfinite(pooled):
            popt, pcov = curve_fit(model, p, y, p0=[np.median(y), slope0],
                                   sigma=np.full(n, pooled),
                                   absolute_sigma=True, maxfev=10_000)
            slope_err = float(np.sqrt(pcov[1, 1]))
            if n > 2:
                chi2 = np.sum(((y - model(p, *popt)) / pooled) ** 2) / (n - 2)
                slope_err *= float(np.sqrt(max(chi2, 1.0)))
        else:   # no error bars at all: from the scatter alone
            popt, pcov = curve_fit(model, p, y, p0=[np.median(y), slope0],
                                   maxfev=10_000)
            slope_err = (float(np.sqrt(pcov[1, 1])) if n > 2
                         else float("nan"))
    except (RuntimeError, ValueError):
        return None
    return float(popt[1]), slope_err, float(popt[0]), p0


def _figure_power(pts, k_trace, run, power_from):
    fig, axes, cax = _build_figure()
    ok = pts["ok"]
    by_wl = _groups(pts["wl"][ok], 3)
    several = len(by_wl) > 1
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    p_mw = pts["measured"] * 1e3

    _panel_trace(axes[0, 0], pts, k_trace, run,
                 f"{pts['wl'][k_trace]:.3f} nm, {p_mw[k_trace]:.2f} mW, "
                 "period-averaged")

    # pl against the measured power, log-log, with the fitted slope
    ax = axes[0, 1]
    shown_x, shown_y, hidden, fits = [], [], 0, []
    for g, (wl, idx) in enumerate(by_wl):
        idx = np.flatnonzero(ok)[idx]
        idx = idx[np.argsort(p_mw[idx])]
        c = colors[g % len(colors)]
        pos = (pts["pl"][idx] > 0) & np.isfinite(p_mw[idx]) & (p_mw[idx] > 0)
        hidden += int((~pos).sum())
        x, y = p_mw[idx][pos], pts["pl"][idx][pos] * 1e3
        err = pts["err"][idx][pos] * 1e3
        fit = fit_power_law(pts["measured"][idx], pts["pl"][idx],
                            pts["err"][idx])
        label = f"{wl:g} nm"
        if fit is not None and x.size:
            slope, slope_err, amp, p0 = fit
            fits.append((wl, slope, slope_err))
            xx = np.geomspace(x.min(), x.max(), 50)
            ax.plot(xx, amp * (xx * 1e-3 / p0) ** slope * 1e3, "-", color=c,
                    lw=1)
            label += f": slope {slope:.2f} ± {slope_err:.2f}"
        ax.errorbar(x, y, yerr=np.where(np.isfinite(err), err, 0.0),
                    fmt="o", ms=4, capsize=2, color=c, label=label)
        shown_x.extend(x)
        shown_y.extend(y)
    if len(shown_x) >= 2:
        # slope 1 and slope 2 through the middle of the data, to compare by eye
        xs = np.geomspace(min(shown_x), max(shown_x), 50)
        x0 = np.exp(np.mean(np.log(shown_x)))
        y0 = np.exp(np.mean(np.log(shown_y)))
        ax.plot(xs, y0 * (xs / x0), ":", color="gray", lw=1, label="slope 1")
        ax.plot(xs, y0 * (xs / x0) ** 2, "--", color="gray", lw=1,
                label="slope 2")
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):   # 5, 10, 20 rather than 2x10^1
            axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())
    title = f"Power dependence, readout {pts['readout_s'] * 1e3:.1f} ms"
    if len(fits) == 1:
        title += f": slope {fits[0][1]:.2f} ± {fits[0][2]:.2f}"
    ax.set_title(title)
    if hidden:
        ax.text(0.02, 0.02, f"{hidden} point(s) with pl <= 0: in the fit, "
                "not drawn",
                transform=ax.transAxes, fontsize=8)
    ax.set_xlabel(f"Ti:sapph power, measured ({power_from}) (mW)")
    ax.set_ylabel("pl = readout - dark (mV)")
    ax.legend(fontsize=8)

    # measured power against the target
    ax = axes[1, 0]
    has_target = np.any(np.isfinite(pts["target"][ok]))
    for g, (wl, idx) in enumerate(by_wl):
        idx = np.flatnonzero(ok)[idx]
        idx = idx[np.argsort(pts["target"][idx])]
        c = colors[g % len(colors)] if several else None
        x = pts["target"][idx] * 1e3 if has_target else np.arange(idx.size)
        ax.plot(x, pts["before"][idx] * 1e3, "o", ms=4, color=c,
                label=f"{wl:g} nm" if several else "before the periods")
        if np.any(np.isfinite(pts["after"][idx])):
            ax.plot(x, pts["after"][idx] * 1e3, ".", color=c,
                    label=None if several else "after")
    if has_target:
        span = pts["target"][ok] * 1e3
        lim = [np.nanmin(span), np.nanmax(span)]
        ax.plot(lim, lim, "-", lw=1, color="gray", label="target")
        ax.set_xlabel("target power (mW)")
    else:
        ax.set_xlabel("point")
    ax.set_ylabel("power before the dichroic (mW)")
    ax.set_title("Ti:sapph power" + (" (dots: before, small: after)"
                                     if several else ""))
    ax.legend(fontsize=8)

    # the map: by power (within each wavelength), labelled rows
    rows = np.flatnonzero(ok)
    rows = rows[np.lexsort((p_mw[rows], pts["wl"][rows]))]
    labels = [(f"{pts['wl'][k]:g} nm, " if several else "")
              + f"{p_mw[k]:.1f} mW" for k in rows]
    _panel_map(axes[1, 1], cax, pts, rows, None,
               "Ti:sapph power, measured (mW)", labels)
    _finish(fig)
    return fig, fits


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def plot_ple(data, sweep="auto", power_from="mean", trace="last",
             use_kplotlib=True, show=True, save_to=None):
    """Plot a saved Ti:sapph PLE file.

    Args:
        data: the loaded dict (load_data), a path to the .txt, or a stem.
        sweep: "auto", "wavelength", "power" or "both" (module docstring).
        power_from: the measured power used on the power axes: "mean" of
            the readings before and after the periods (the best estimate of
            the power during them), "before" or "after".
        trace: the point in the first panel: "last" -- the last point
            measured, from its own run, exactly as the live figure ends;
            "max" -- the largest pl; or an entry index. The last two are
            averaged over runs.
        use_kplotlib: style the figures as the lab's other plots, if
            utils.kplotlib is importable.
        show: show the figures and wait until they are closed.
        save_to: a path without extension; each figure is saved there as
            <save_to>-wavelength.png / <save_to>-power.png.

    Returns {"wavelength": fig, "power": fig, "fits": [(nm, slope, err)]}
    with the figures that were made.
    """
    if use_kplotlib:
        try:
            from utils import kplotlib as kpl
            kpl.init_kplotlib()
        except Exception:
            pass
    data = load_data(data)
    pts = _points(data, power_from)
    k, run = _trace_index(trace, pts)
    out = {}
    for kind in _choose(sweep, pts):
        if kind == "wavelength":
            out["wavelength"] = _figure_wavelength(pts, k, run)
        else:
            out["power"], out["fits"] = _figure_power(pts, k, run,
                                                      power_from)
            for wl, slope, err in out["fits"]:
                print(f"{wl:g} nm: pl ~ power^{slope:.2f} (+/- {err:.2f})")
    if save_to is not None:
        for kind in ("wavelength", "power"):
            if kind in out:
                out[kind].savefig(f"{save_to}-{kind}.png", dpi=150,
                                  bbox_inches="tight")
    if show:
        # block=True, as everywhere in the lab code: kplotlib turns on
        # interactive mode, where a plain plt.show() returns at once and the
        # windows close as soon as the script ends.
        plt.show(block=True)
    return out


if __name__ == "__main__":
    # Put the path of a saved file here (or its file stem) and run.
    file = r"G:\nvdata\pc_cryo\branch_master\confocal_tisapph_PLE_pd_dig\2026_10\2026_10_25-06_18_33-(DenseNV).txt"
    if file:
        plot_ple(file, sweep="auto")