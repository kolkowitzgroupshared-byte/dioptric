# -*- coding: utf-8 -*-
"""
plot_probe_sweep.py -- standalone plotter for a saved probe-duration sweep.

Reads the .txt written by confocal_resonance_singlet_probe_sweep_pd and draws
four panels. Imports nothing from the acquisition code, so it runs anywhere
numpy and matplotlib do -- including on a partially finished run, while the
sweep is still going.

    python plot_probe_sweep.py path/to/...-probesweep.txt

or from a notebook:

    from plot_probe_sweep import plot_probe_sweep
    fig, res = plot_probe_sweep(path)


PANELS
------
1.  Spin contrast with the Ti:sapph off and on. The probe interval is a dark
    wait, so this is a T1 decay, and the ON/OFF pair is T1 under illumination
    versus intrinsic.
2.  ms0_response and ms1_response separately. This is the decomposition: it
    says WHERE the Ti:sapph acts, which the difference alone cannot.
3.  Both difference metrics together, in different colours (see below).
4.  delta_brightness -- the Ti:sapph-induced change in overall brightness,
    spin-averaged. This is the COMMON mode of panel 2; panel 3 is the
    DIFFERENTIAL mode. See the section below.

(Panel ORDER changed: the T1 decay now leads, delta_brightness now sits last.
Only the drawing order moved -- every metric is computed exactly as before.
Old 4,1,3,2 -> new 1,2,3,4.)


PANEL 4: delta_brightness
-------------------------
With a = ms0_off, b = ms0_on, c = ms1_off, d = ms1_on:

    delta_brightness = [(b + d) - (a + c)] / (a + c)

i.e. sum the two spin states to get a spin-independent brightness, then ask
what fraction the Ti:sapph adds to it. Positive means the Ti:sapph makes the
spot brighter.

THIS IS NOT INDEPENDENT OF PANEL 2. Expanding it,

    delta_brightness = (a*r0 + c*r1) / (a + c)

with r0 = b/a - 1 and r1 = d/c - 1 the two curves of panel 2: it is their
brightness-weighted average. Since a and c differ only by the spin contrast
(a few percent), it is within ~0.003% of the plain mean (r0 + r1)/2. So
panels 2, 3 and 4 are two numbers and their sum and difference:

    panel 4  ~  (r0 + r1)/2      common mode  -- charge state, overall yield
    panel 3  =   r1 - r0         differential -- the spin-selective effect

The reason to plot the common mode separately is SNR, not new information.
Averaging r0 and r1 instead of subtracting them cuts the cycle-to-cycle error
by roughly the same factor it would for any pair of noisy numbers -- in this
file delta_brightness carries error bars about 1.8x smaller than
delta_response. A common-mode effect too small to see in panel 2 can be
visible here.

NOTE ON THE SAVED KEY. The acquisition code saves this under the key
"brightness_mean" / "brightness_per_cycle", which is a misleading name: those
arrays are already the FRACTIONAL CHANGE, not a brightness level (values of
order 1e-4, not the ~0.026 V the photodiode actually sits at). This script
recomputes from the raw gate levels and cross-checks against that key; they
agree exactly. The absolute level is plotted separately, on the right-hand
axis of panel 4 -- see the warning below.

THE GREY DOTTED TRACE ON THE RIGHT-HAND AXIS OF PANEL 4 is a different
quantity in different units, and it is there as a control. It is the absolute
Ti:sapph-OFF level, (ms0_off + ms1_off)/2, in MILLIVOLTS, read against the
right axis -- the raw photodiode level the sweep sits on, which is also the
denominator of delta_brightness. Its vertical position carries no meaning
relative to the blue curve; only its SHAPE does. It does not belong on the
left axis and is not a second measurement of the brightness change.

Why plot it: delta_brightness is a ratio, so if the level it is normalised by
wanders across the sweep, structure can be written into the ratio that was
never in the light. In this file that level moves 2.6% and is NOT monotonic --
it climbs to a maximum near 170 us of probe and falls away on both sides -- so
it is not a simple duty-cycle ramp and no single obvious systematic explains
it. That is exactly the situation where you want the control drawn next to the
result.

HOW TO READ THE TWO TOGETHER. If the blue curve mirrors the grey one, that is
suggestive but proves nothing by itself, because a wandering denominator and a
real effect produce the same picture. The decisive test is whether the
NUMERATOR alone -- bright_on minus bright_off, an absolute voltage difference
that never touches the denominator -- carries the same shape. The summary
prints both correlations:

    corr(delta_brightness, off level)      the ratio
    corr(numerator, off level)             the ratio's numerator alone

If those two agree, the shape lives in the numerator and the normalisation is
innocent: the Ti:sapph increment genuinely tracks the overall level, which is
a result, not an artefact. If only the ratio correlates, the normalisation is
doing it and the shape is an artefact. The summary also prints the largest
wobble the denominator drift could possibly fake, |dB|_max x (its fractional
drift), against the swing actually observed; in this file that bound is ~70x
too small to matter.


THE TWO METRICS IN PANEL 3 ARE NEARLY MIRROR IMAGES, AND THAT IS EXPECTED
-------------------------------------------------------------------------
With the same a, b, c, d:

    delta_response      = d/c - b/a
    delta_spin_contrast = c/a - d/b

Writing r = b/a, s = d/c, k = c/a = 1 - C_off:

    delta_spin_contrast = (k/r)(r - s) = -(k/r) * delta_response

so the two curves should sit on top of each other after a reflection about
zero, scaled by k/r ~ 1 - C_off. At a few percent contrast that factor is
~0.95, i.e. they differ in magnitude by only a few percent.

That makes panel 3 a consistency check rather than two independent results:
if the curves are NOT near-mirrors, r has drifted away from 1, meaning the
Ti:sapph is changing overall brightness and the two estimators are being
pulled apart by their different denominators. The printed summary reports the
measured ratio so you do not have to eyeball it.

Which to believe: delta_response. Each of its terms divides a gate by the SAME
spin state's Ti:sapph-off level, so laser drift cancels within the term, and
under ALT_PER_REP both gates of a term sit at the same mean block position.
delta_spin_contrast divides ms1 by ms0 -- different gates, two block positions
apart -- and only recovers at second order.


ERROR BARS
----------
Taken from scatter ACROSS cycles when there is more than one, which is the
noise that actually limits the measurement and the only estimate that sees
drift between visits.

With a single cycle finished, the saved *_ste arrays are all NaN by
construction, so this falls back to the scatter of the points about their own
mean and says so on the figure. That fallback assumes the curve is flat, so it
is an estimate of the noise floor, NOT a valid error bar for testing whether
the curve has structure. Treat single-cycle plots as a look, not a result.

Do NOT use paired_delta_per_cycle from the saved file. It divides gate levels
per repetition, and at 100k reps the per-repetition scatter is ~44% of the
level, so individual repetitions land near zero and the ratio diverges --
values past 300 appear in real files. delta_response is built from gate means
and is unaffected.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ======================================================================
# EDIT THESE TWO LINES, THEN JUST RUN THIS FILE
# ======================================================================

DATA_DIR = r"G:\nvdata\pc_cryo\branch_master\confocal_resonance_singlet_probe_sweep_pd\2026_10"

FILE_NAME = "2026_10_27-11_01_30-(DenseNV)-probesweep.txt"

# Notes:
#   * r"..." keeps Windows backslashes literal -- do not drop the r.
#   * DATA_DIR may be the routine folder OR the month folder inside it; the
#     month subfolders are searched automatically either way.
#   * the ".txt" on FILE_NAME is optional.
#   * set FILE_NAME = "" to plot the NEWEST file under DATA_DIR instead, which
#     is the one a running sweep is still writing to.

# Write a .png next to the data file every time? Set False to only show the
# figure on screen and leave the data folder alone.
SAVE_PNG = False

# Overlay the absolute Ti:sapph-off level on the right-hand axis of panel 4.
# This is the denominator of delta_brightness and the thing that drifts with
# duty cycle; leaving it on is recommended. See the panel-4 note above.
SHOW_ABS_BRIGHTNESS = False

FILE_PATTERN = "*probesweep*.txt"      # used only when FILE_NAME is blank

GATES = ("ms0_off", "ms0_on", "ms1_off", "ms1_on")


# ======================================================================
# FINDING FILES
# ======================================================================


def find_files(data_dir=None, pattern=FILE_PATTERN):
    """Every matching file under data_dir, newest first.

    Searches recursively, so the YYYY_MM subfolders the data manager creates
    are handled without naming them.
    """
    root = Path(data_dir or DATA_DIR)
    if not root.exists():
        raise FileNotFoundError(
            f"DATA_DIR does not exist:\n    {root}\n"
            f"Edit DATA_DIR at the top of this file, or pass "
            f"data_dir=... / a full path.")
    files = [p for p in root.rglob(pattern) if p.is_file()]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def list_files(n=20, data_dir=None):
    """Print the most recent sweeps so you can pick one."""
    files = find_files(data_dir)
    if not files:
        print(f"no files matching {FILE_PATTERN} under {data_dir or DATA_DIR}")
        return []
    print(f"{len(files)} file(s) under {data_dir or DATA_DIR}, newest first:\n")
    for i, p in enumerate(files[:n]):
        mb = p.stat().st_size / 1e6
        try:
            with open(p) as fh:
                d = json.load(fh)
            tag = (f"{d.get('wavelength_nm', '?')} nm, "
                   f"{d.get('num_reps', '?')} reps, "
                   f"{d.get('cycles_completed', '?')}/"
                   f"{d.get('num_cycles', '?')} cycles")
        except Exception:
            tag = "unreadable"
        print(f"  [{i}] {p.name}   ({mb:.1f} MB)  {tag}")
    return files


def resolve(spec=None, data_dir=None):
    """Turn DATA_DIR + FILE_NAME (or an override) into a real path.

    Tried in order: a full path, DATA_DIR/name, DATA_DIR/name.txt, that exact
    name anywhere in a subfolder, then any filename containing it. Blank or
    None means the newest sweep under DATA_DIR.
    """
    root = Path(data_dir or DATA_DIR)
    if spec is None:
        spec = FILE_NAME or None
    if isinstance(spec, str) and not spec.strip():
        spec = None

    # A full path is self-sufficient: honour it before complaining about
    # DATA_DIR, which is irrelevant in that case and may well be a drive that
    # is not mounted on whatever machine this is running on.
    if isinstance(spec, str) and Path(spec).is_file():
        return Path(spec)

    if not root.exists():
        raise FileNotFoundError(
            f"DATA_DIR does not exist:\n    {root}\n\n"
            f"Edit DATA_DIR at the top of this file.")

    if spec is None:
        files = find_files(root)
        if not files:
            raise FileNotFoundError(
                f"no files matching {FILE_PATTERN} under {root}")
        return files[0]

    if isinstance(spec, int):
        return find_files(root)[spec]

    spec = str(spec)

    p = Path(spec)
    if p.is_file():
        return p

    for cand in (root / spec, root / (spec + ".txt")):
        if cand.is_file():
            return cand

    # Exact name in a month subfolder. Parentheses are literal to rglob, so
    # "(DenseNV)" needs no escaping here.
    for name in (spec, spec + ".txt"):
        hits = [f for f in root.rglob(name) if f.is_file()]
        if hits:
            return hits[0]

    hits = [f for f in find_files(root) if spec in f.name]
    if hits:
        return hits[0]

    avail = find_files(root)
    msg = [f"could not find {spec!r} under {root}"]
    if avail:
        msg.append(f"\n{len(avail)} file(s) are there -- newest first:")
        msg += [f"    {f.name}" for f in avail[:12]]
        msg.append("\nCopy one of those into FILE_NAME at the top of this "
                   "file, or set FILE_NAME = \"\" for the newest.")
    else:
        msg.append(f"\nnothing matching {FILE_PATTERN} is under that folder "
                   f"-- check DATA_DIR.")
    raise FileNotFoundError("\n".join(msg))


def load(path):
    with open(path, "r") as fh:
        return json.load(fh)


def _arr(d, key, default=None):
    if key not in d:
        return default
    return np.asarray(d[key], dtype=float)


def _mean_ste(per_cycle):
    """Mean and standard error over the cycle axis, ignoring unfinished rows.

    A partially finished run has all-NaN rows, and a single finished cycle
    makes ddof=1 undefined; both are expected here, so the warnings numpy
    raises for them are suppressed rather than printed at the user.
    """
    a = np.asarray(per_cycle, dtype=float)
    n = np.sum(np.isfinite(a), axis=0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.nanmean(a, axis=0)
            ste = np.nanstd(a, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
    return mean, np.where(n > 1, ste, np.nan), n


# Computed name -> the key the acquisition code saved it under. Mostly
# identical; delta_brightness is the exception, because the routine calls it
# "brightness" even though it stores a fractional change.
_SAVED_KEY = {
    "delta_response": "delta_response_mean",
    "delta_spin_contrast": "delta_spin_contrast_mean",
    "ms0_response": "ms0_response_mean",
    "ms1_response": "ms1_response_mean",
    "delta_brightness": "brightness_mean",
}

# Everything that needs the single-cycle error fallback.
_METRICS = ("ms0_response", "ms1_response", "delta_response",
            "spin_contrast_off", "spin_contrast_on", "delta_spin_contrast",
            "delta_brightness", "bright_off", "bright_on")


def compute(d):
    """Recompute every metric from the raw gate levels.

    Deliberately recomputed rather than read from the *_mean keys, so a
    disagreement with the saved values is caught and reported instead of
    silently trusted. They should match to floating-point precision.
    """
    probes = _arr(d, "probe_ns_list")
    lv = {g: _arr(d, f"{g}_per_cycle") for g in GATES}
    a, b, c, e = lv["ms0_off"], lv["ms0_on"], lv["ms1_off"], lv["ms1_on"]

    with np.errstate(divide="ignore", invalid="ignore"):
        r0 = b / a - 1.0                      # ms0_response
        r1 = e / c - 1.0                      # ms1_response
        d_resp = r1 - r0                      # delta_response
        c_off = (a - c) / a                   # spin contrast, Ti:sapph off
        c_on = (b - e) / b                    # spin contrast, Ti:sapph on
        d_spin = c_on - c_off                 # delta_spin_contrast ("dC")

        # Spin-averaged brightness. Summing the two spin states removes the
        # spin dependence, so what is left is the overall photon yield --
        # charge state, ionization, background fluorescence.
        bright_off = 0.5 * (a + c)            # absolute level, volts
        bright_on = 0.5 * (b + e)
        d_bright = (bright_on - bright_off) / bright_off   # delta_brightness

    out = {"probes_ns": probes, "n_cycles_done": int(d.get("cycles_completed", 0)),
           "n_cycles_planned": int(d.get("num_cycles", 0)),
           "num_reps": int(d.get("num_reps", 0)),
           "wavelength_nm": float(d.get("wavelength_nm", np.nan))}

    for name, arr in (("ms0_response", r0), ("ms1_response", r1),
                      ("delta_response", d_resp), ("spin_contrast_off", c_off),
                      ("spin_contrast_on", c_on), ("delta_spin_contrast", d_spin),
                      ("delta_brightness", d_bright),
                      ("bright_off", bright_off), ("bright_on", bright_on)):
        m, s, n = _mean_ste(arr)
        out[name] = m
        out[name + "_ste"] = s
        out[name + "_n"] = n

    # Cross-check against what the routine saved.
    out["mismatch"] = {}
    for name, key in _SAVED_KEY.items():
        saved = _arr(d, key)
        if saved is not None and saved.shape == out[name].shape:
            diff = float(np.nanmax(np.abs(saved - out[name])))
            if diff > 1e-9:
                out["mismatch"][name] = diff

    # Single cycle -> no cycle scatter. Fall back to the spread of the points
    # about their own mean, and flag it as a floor rather than an error bar.
    out["fallback_err"] = not np.any(np.isfinite(out["delta_response_ste"]))
    if out["fallback_err"]:
        for name in _METRICS:
            v = out[name][np.isfinite(out[name])]
            out[name + "_ste"] = np.full_like(
                out[name], np.std(v, ddof=1) if v.size > 2 else np.nan)
    return out


def _fmt_ns(x):
    if x == 0:
        return "0"
    for lim, unit, div in ((1e3, "ns", 1), (1e6, "µs", 1e3), (np.inf, "ms", 1e6)):
        if abs(x) < lim:
            return f"{x / div:g} {unit}"
    return f"{x:g}"


def _weighted_flat_fit(y, ye):
    """Weighted mean of y and the chi2 of a constant fit. None if unusable."""
    ok = np.isfinite(y) & np.isfinite(ye) & (ye > 0)
    if ok.sum() < 2:
        return None
    w = 1.0 / ye[ok] ** 2
    m = float(np.sum(w * y[ok]) / np.sum(w))
    sm = float(1.0 / np.sqrt(np.sum(w)))
    dof = int(ok.sum() - 1)
    red = float(np.sum(w * (y[ok] - m) ** 2)) / max(dof, 1)
    return m, sm, red, dof


def _flat_fit_verdict(red, what="curve"):
    # A reduced chi2 far BELOW 1 is not a good fit -- it means the error
    # bars exceed the scatter they are meant to describe.
    if red < 0.5:
        return ("    -> chi2/dof << 1: the error bars are LARGER than the\n"
                "       scatter, so this says the data is uninformative, NOT\n"
                f"       that the {what} is flat.")
    if red < 1.5:
        return "    -> consistent with a constant: no probe dependence."
    return "    -> varies with probe duration."


def summarize(res):
    p = res["probes_ns"]
    dR, dRe = res["delta_response"], res["delta_response_ste"]
    dC, dCe = res["delta_spin_contrast"], res["delta_spin_contrast_ste"]
    dB, dBe = res["delta_brightness"], res["delta_brightness_ste"]
    c_off = res["spin_contrast_off"]

    print("=" * 74)
    print(f"probe sweep @ {res['wavelength_nm']:.1f} nm   "
          f"{res['num_reps']:,} reps x {res['n_cycles_done']}/"
          f"{res['n_cycles_planned']} cycles")
    print("=" * 74)
    if res["mismatch"]:
        print("  WARNING: recomputed values differ from the saved keys:")
        for k, v in res["mismatch"].items():
            print(f"    {k} (saved as {_SAVED_KEY[k]}): max |diff| = {v:.3e}")
    if res["fallback_err"]:
        print("  ONE CYCLE ONLY -- error bars are the scatter of the points\n"
              "  about their own mean, i.e. a NOISE FLOOR, not a valid error\n"
              "  bar for testing structure. Wait for more cycles.")

    fit = _weighted_flat_fit(dR, dRe)
    if fit:
        m, sm, red, dof = fit
        print(f"\n  mean delta_response = {m * 100:+.4f} +/- {sm * 100:.4f} %"
              f"   ({abs(m) / sm:.1f} sigma from zero)")
        print(f"  flat-line fit: chi2/dof = {red:.2f} ({dof} dof)")
        print(_flat_fit_verdict(red))

    # ---- the common mode ----
    fit = _weighted_flat_fit(dB, dBe)
    if fit:
        m, sm, red, dof = fit
        print(f"\n  mean delta_brightness = {m * 100:+.4f} +/- "
              f"{sm * 100:.4f} %   ({abs(m) / sm:.1f} sigma from zero)")
        print(f"  flat-line fit: chi2/dof = {red:.2f} ({dof} dof)")
        print(_flat_fit_verdict(red, "brightness"))

    # Is the common-mode structure real, or is it the denominator wandering?
    # delta_brightness is a ratio, so drift in the Ti:sapph-off level could in
    # principle write structure into it. Correlation with that level does NOT
    # settle it -- a real effect and a normalisation artefact look identical.
    # The decisive test is whether the NUMERATOR carries the same shape, since
    # it is an absolute voltage that never touches the denominator.
    off = res["bright_off"]
    num = res["bright_on"] - res["bright_off"]
    good = np.isfinite(dB) & np.isfinite(off) & np.isfinite(num)
    if good.sum() > 3:
        rho_r = float(np.corrcoef(dB[good], off[good])[0, 1])
        rho_n = float(np.corrcoef(num[good], off[good])[0, 1])
        span = (np.nanmax(off) - np.nanmin(off)) / np.nanmean(off)
        print(f"\n  Ti:sapph-off level: {np.nanmean(off) * 1e3:.3f} mV, "
              f"drifting {span * 100:.2f} % across the sweep")
        print(f"  corr(delta_brightness, off level) = {rho_r:+.2f}   (the ratio)")
        print(f"  corr(numerator,        off level) = {rho_n:+.2f}   "
              f"(numerator alone)")
        if abs(rho_r) > 0.4:
            if abs(rho_n - rho_r) < 0.15:
                print("    -> the SAME shape is in the numerator, which never\n"
                      "       sees the denominator. So this is NOT a\n"
                      "       normalisation artefact: the Ti:sapph increment\n"
                      "       really does track the overall level.")
            else:
                print("    -> the ratio tracks the off level but the numerator\n"
                      "       does not. That IS a normalisation artefact --\n"
                      "       the shape is being written in by the division.")
        else:
            print("    -> weak: the shape is not the baseline drift.")

        # Hard bound on how much the drift could fake, from d(n/x) = -(n/x)dx/x.
        fake = float(np.nanmax(np.abs(dB))) * span
        obs = float(np.nanmax(dB) - np.nanmin(dB))
        if fake > 0:
            print(f"  denominator drift can fake at most {fake * 100:.4f} % of "
                  f"swing;\n  observed swing is {obs * 100:.4f} % "
                  f"({obs / fake:.0f}x larger).")

    # Error-bar comparison: why the common mode is worth plotting at all.
    okb = np.isfinite(dBe) & np.isfinite(dRe) & (dBe > 0)
    if okb.sum() > 2:
        print(f"  delta_brightness error bars are "
              f"{np.nanmedian(dRe[okb] / dBe[okb]):.1f}x smaller than "
              f"delta_response's\n  (common mode averages r0 and r1 where the "
              f"differential subtracts them).")

    # The mirror relationship between the two panel-3 metrics.
    good = np.isfinite(dR) & np.isfinite(dC) & (np.abs(dR) > 0)
    if good.sum() > 2:
        ratio = float(np.median(dC[good] / dR[good]))
        pred = float(-np.nanmean(1.0 - c_off))
        print(f"\n  delta_spin_contrast / delta_response = {ratio:+.3f} "
              f"(median)")
        print(f"  predicted -(1 - C_off)               = {pred:+.3f}"
              f"   [C_off = {np.nanmean(c_off) * 100:.2f} %]")
        if abs(ratio - pred) < 0.05:
            print("    -> the two metrics agree; they are the same information.")
        else:
            print("    -> they DISAGREE. The Ti:sapph is shifting overall\n"
                  "       brightness, so the differing denominators matter.\n"
                  "       Trust delta_response.")

    lo, hi = np.nanmin(c_off), np.nanmax(c_off)
    print(f"\n  spin contrast (Ti:sapph off): {hi * 100:.2f} % at short probe "
          f"-> {lo * 100:.2f} % at long probe")
    if hi > 0 and lo / hi < 0.9:
        print("    -> the contrast decays across the sweep; that is T1 during\n"
              "       the dark probe interval. Panel 1 is the useful one.")
    print("=" * 74)


def plot_probe_sweep(spec=None, save_png=None, show=False, data_dir=None,
                     show_abs=None):
    """Plot a saved sweep.

    Panel order: 1 spin contrast (T1), 2 ms0/ms1 response, 3 the two
    difference metrics, 4 delta_brightness.

    spec      None for the newest file in DATA_DIR, or an index, a filename
              fragment (a timestamp is enough), or a full path.
    save_png  None follows the SAVE_PNG constant at the top of this file.
              True writes a .png beside the data file, False writes nothing,
              or pass a path string to choose where it goes.
    show_abs  None follows SHOW_ABS_BRIGHTNESS. Draws the absolute Ti:sapph-off
              level on the right-hand axis of panel 4.
    """
    path = resolve(spec, data_dir)
    print(f"reading {path}\n")
    d = load(path)
    res = compute(d)
    summarize(res)

    if show_abs is None:
        show_abs = SHOW_ABS_BRIGHTNESS

    p = res["probes_ns"]
    x = p / 1e3                                   # µs
    pos = x[x > 0]
    linthresh = float(pos.min()) if pos.size else 1.0

    fig, ax = plt.subplots(4, 1, figsize=(9.5, 13.0), sharex=True,
                           layout="constrained")
    # symlog, NOT log: a log axis silently drops probe_ns = 0, the null point.
    for A in ax:
        A.set_xscale("symlog", linthresh=linthresh)
        A.grid(True, ls="--", alpha=0.4)
        A.axhline(0, color="k", lw=0.8, alpha=0.5)

    def eb(A, name, scale=100.0, **kw):
        A.errorbar(x, res[name] * scale, yerr=res[name + "_ste"] * scale,
                   capsize=3, elinewidth=0.9, **kw)

    # ---- panel 1: the T1 decay ----
    eb(ax[0], "spin_contrast_off", fmt="o--", color="0.45", markersize=5,
       mfc="white", label="Ti:sapph OFF")
    eb(ax[0], "spin_contrast_on", fmt="o-", color="#e67e22", markersize=5,
       label="Ti:sapph ON")
    ax[0].set_ylabel(r"spin contrast $(ms0-ms1)/ms0$ [%]")
    # The title rides on whichever panel is drawn first.
    ax[0].set_title(
        f"probe sweep @ {res['wavelength_nm']:.0f} nm — "
        f"{res['num_reps']:,} reps × {res['n_cycles_done']}/"
        f"{res['n_cycles_planned']} cycles"
        + ("   [1 cycle: error bars are a noise floor]"
           if res["fallback_err"] else ""))
    ax[0].legend(fontsize=8)

    # ---- panel 2: where the effect sits ----
    eb(ax[1], "ms0_response", fmt="o-", color="#2980b9", markersize=5,
       label=r"ms0:  $(ms0_{on}-ms0_{off})\,/\,ms0_{off}$")
    eb(ax[1], "ms1_response", fmt="s-", color="#c0392b", markersize=5,
       label=r"ms1:  $(ms1_{on}-ms1_{off})\,/\,ms1_{off}$")
    ax[1].set_ylabel("Ti:sapph-induced response [%]")
    ax[1].legend(fontsize=8)

    # ---- panel 3: DIFFERENTIAL mode, both metrics, different colours ----
    eb(ax[2], "delta_response", fmt="o-", color="#8e44ad", markersize=5,
       label=r"$\Delta$response $=$ resp(ms1) $-$ resp(ms0)")
    eb(ax[2], "delta_spin_contrast", fmt="s--", color="#16a085", markersize=5,
       label=r"$\Delta C$ $=$ contrast(on) $-$ contrast(off)")
    ax[2].set_ylabel("difference metrics [%]")
    ax[2].legend(fontsize=8, loc="best")
    # The two are near-mirrors by construction; say so on the figure so nobody
    # reads the anticorrelation as two independent results agreeing.
    ax[2].text(0.012, 0.04,
               r"mirror by construction:  $\Delta C \approx -(1-C_{off})\,"
               r"\Delta$response",
               transform=ax[2].transAxes, fontsize=8, alpha=0.75)

    # ---- panel 4: COMMON mode -- the brightness change ----
    eb(ax[3], "delta_brightness", fmt="D-", color="#1f6f8b", markersize=5,
       label=r"$\Delta$brightness $=\;\Sigma_{on}/\Sigma_{off}-1$,   "
             r"$\Sigma\equiv ms0+ms1$")
    ax[3].set_ylabel("brightness change [%]")
    ax[3].set_xlabel("Ti:sapph probe duration [µs]")
    ax[3].margins(y=0.22)          # headroom so the legend clears the data
    # It is the spin-weighted mean of panel 2, not a new observable.
    ax[3].text(0.012, 0.04,
               r"common mode of panel 2:  $\Delta$brightness $\approx$ "
               r"$(r_{ms0}+r_{ms1})/2$",
               transform=ax[3].transAxes, fontsize=8, alpha=0.75)

    if show_abs:
        # The denominator, in volts. Moves with duty cycle as the sequence
        # period grows, so it is the first thing to blame for structure in
        # the blue curve. Deliberately drawn thin and grey: it is a
        # diagnostic, not a result.
        axb = ax[3].twinx()
        axb.plot(x, res["bright_off"] * 1e3, ls=":", color="0.45", lw=1.2,
                 marker=".", markersize=4,
                 label=r"CONTROL: abs. Ti:sapph-OFF level "
                       r"$(ms0_{off}{+}ms1_{off})/2$  [mV, RIGHT axis]")
        axb.set_ylabel("Ti:sapph-off level [mV]", color="0.35", fontsize=9)
        axb.tick_params(axis="y", colors="0.35", labelsize=8)
        axb.grid(False)
        h1, l1 = ax[3].get_legend_handles_labels()
        h2, l2 = axb.get_legend_handles_labels()
        ax[3].legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
    else:
        ax[3].legend(fontsize=8, loc="best")

    if save_png is None:
        save_png = SAVE_PNG
    if save_png is True:
        save_png = str(Path(path).with_suffix(".png"))
    if save_png:
        fig.savefig(save_png, dpi=130)
        print(f"\nfigure -> {save_png}")
    if show:
        plt.show()
    return fig, res


if __name__ == "__main__":
    # No arguments needed -- edit DATA_DIR and FILE_NAME at the top and run.
    # Optional overrides, still supported:
    #     python plot_probe_sweep.py --list        what is in DATA_DIR
    #     python plot_probe_sweep.py <name or fragment or full path>
    args = [a for a in sys.argv[1:] if a != "--no-png"]
    save = False if "--no-png" in sys.argv[1:] else None   # None -> SAVE_PNG

    if args and args[0] in ("-l", "--list"):
        try:
            list_files()
        except FileNotFoundError as exc:
            print(exc)
        sys.exit(0)

    spec = None
    if args:
        spec = int(args[0]) if args[0].lstrip("-").isdigit() else args[0]

    try:
        plot_probe_sweep(spec, save_png=save, show=True)
    except FileNotFoundError as exc:
        print(f"\n{exc}\n")
        sys.exit(1)