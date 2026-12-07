# -*- coding: utf-8 -*-
"""
confocal_tisapph_ple_pd_dig.py -- the NV excited by the Ti:sapph (NIR, NO
green), its PL read by the photodiode on the Keithley DAQ6510 in digitize
mode, at one locked Ti:sapph power over a list of Ti:sapph wavelengths: a
photoluminescence-excitation (PLE) scan. Sequence file: tisapph_ple_pd.py.
The readout is built like confocal_resonance_pd_dig.py; the power is held
by Tisapph_power_lock.HwpPowerLock.

ONE POINT
---------
At each wavelength:
  1. tune the Ti:sapph and the power meter's correction wavelength, turn the
     half-wave plate until the power between the PBS and the dichroic is
     target_power_w, and read it (Tisapph_power_lock);
  2. close the AOM and play num_reps periods of tisapph_ple_pd.py, the PD
     digitized all through each one (one DAQ burst per period);
  3. read the power again (check_power_after), to see that it held.

ONE PERIOD -- THE READOUT KNOBS
-------------------------------
            trigger        Ti:sapph ON (t = 0)          Ti:sapph OFF
    |  skip  | dark_ns |g|  skip  |  readout_ns  |g|  skip  | post_ns |

readout_ns is the exposure, as on a camera: how long the PL is integrated
in each period. The Ti:sapph is on only for skip_ns + readout_ns + g (a
100 us guard for the DAQ's trigger latency): skip_ns lets the AOM and the
PD amp rise first -- raise it to integrate only once the PL has settled.
dark_ns (default: equal to readout_ns, the best split for a fixed period)
is integrated just before the light comes on, as that period's own
background. post_ns of dark is recorded after the light goes off, as a
check. One period is one "frame"; num_reps frames are averaged per point.
Once a window is a mains cycle or longer, its length is rounded to whole
cycles so hum averages out of it; the readout actually used is printed.

What a longer readout gives you: the PD reports a LEVEL -- volts, set by
the photon rate -- so pl in V does not grow with readout_ns. What grows is
the PL collected, pl_int = pl * readout (V*s, the camera's counts; times
the PD's W/V and over h*c/lambda, photons), and the signal-to-noise, about
as sqrt(readout) until slow drift takes over. check_step_response() prints
that exposure series from a single run, so you can see where a longer
readout stops paying on your setup.

Per period:
    pl = readout - dark         the PL level the Ti:sapph adds
    pl_early, pl_late           the same over the first EARLY_FRAC and the
                                last LATE_FRAC of the readout: they differ
                                if the PL changes while the light stays on
    post_shift = post - dark    what is left once the light is off
Each period's dark window is its own background (amp offset, dark current,
room light), so no global offset is subtracted. The averaged trace of every
point is saved too (binned to at most SAVE_MAX_POINTS points), and
rewindow() re-cuts any time slice of it.

WHAT pl CONTAINS, AND WHY READING OUT AFTER THE TURN-OFF DOES NOT HELP
----------------------------------------------------------------------
pl is everything that reaches the PD while the Ti:sapph is on and not
before: NV PL, but also Ti:sapph light getting through the detection
filters and PL from anything else in the spot. Over 700-1000 nm the leak
through a filter edge can change by orders of magnitude, which looks just
like a spectral feature.

Reading out after the Ti:sapph turns off does not separate them. The PL
stops within ~12 ns of the light (the NV's excited-state lifetime), far
faster than the AOM edge, the PD amp or the DAQ, so post_shift comes back
zero. What the PD shows right after the turn-off is its amp relaxing, and
that carries PL and leak in the same ratio as the readout did.

What does remove the leak: a short-pass filter in front of the PD, its edge
below the bluest wavelength of the scan (the NIR sits red of the blue part
of the NV emission, which it keeps), and/or the same sweep with the spot
moved off the NV, taken away with subtract_background(). That second run
also shows any slow change of the Ti:sapph power while the light is on (the
AOM warming up, say), which would otherwise look like NV dynamics.

THE POWER
---------
target_power_w is the power between the PBS and the dichroic, as in
Tisapph_power_lock: one number, one per wavelength, or a function of the
wavelength in nm (e.g. lambda nm: 1e-3 * 800 / nm for a constant photon
rate). None skips the lock and only reads the power. With the meter after
the AOM (meter_after_aom=True, as in Tisapph_power_lock's __main__) the AOM
is held open while the plate moves and the meter reads, so the NV is lit
then -- at full power during the plate calibration at the first point --
and the AOM is closed again before the periods start.

RUN check_step_response() FIRST, at one wavelength: it shows the averaged
trace with the windows and the exposure series, for setting readout_ns,
skip_ns and vrange.

Units: volts on the PD, pd_sign applied, nothing subtracted. Powers in W
between the PBS and the dichroic.
"""

import time
import traceback
import warnings

import labrad
import matplotlib.pyplot as plt
import numpy as np

from utils import tool_belt as tb
from utils import data_manager as dm
from utils import kplotlib as kpl
import majorroutines.targeting as targeting

# EDIT THESE IMPORTS to wherever get_pd_digitizer and Tisapph_power_lock.py
# actually live.
from utils.pd_daq_counter import get_pd_digitizer
import majorroutines.calibration.Tisapph_power_lock as tpl

SEQ_FILE = "tisapph_ple_pd.py"

# The exposure: PL integrated per period. dark_ns defaults to the same.
# DEFAULT_READOUT_NS = 1_000_000_000
DEFAULT_READOUT_NS = 10_000_000
# Dark recorded after the light goes off, as a check; 0 for none.
DEFAULT_POST_NS = 1_000_000

# Settling left out after every edge before a window starts: the AOM rise
# and the PD amp (and, after the trigger, the trigger pulse itself).
# check_step_response() shows what yours needs. Raise it to integrate only
# once the PL has settled.
DEFAULT_SKIP_NS = 1_000_000
# The settle after the trigger edge is at least this, to clear the
# sequence's 50 us trigger pulse.
TRIG_CLEAR_NS = 100_000

# Left out before an edge that ends a window, for the DAQ's trigger latency.
EDGE_GUARD_NS = 100_000

# Fractions of the readout in the early and late means.
EARLY_FRAC = 0.1
LATE_FRAC = 0.1

# srate=None picks the highest of these at which one period's burst fits in
# MAX_CHUNK_SAMPLES. The aperture is AUTO (= 1/srate), so the samples tile
# the burst at any rate and window means do not get noisier at lower rates;
# only the time resolution of the trace drops.
SRATES = (50_000, 25_000, 20_000, 10_000, 5_000, 2_500, 2_000, 1_000)

# As in confocal_resonance_pd_dig.py
REARM_GAP_NS = 1_500_000
CHUNK_TARGET_S = 5.0
MAX_CHUNK_SAMPLES = 200_000
MAX_FAILED_CHUNKS = 3
DARK_S = 0.2

# Burst start times must be one period apart to within this, plus CLOCK_PPM
# of the period: the DAQ's clock and the pulse streamer's drift apart over
# a multi-second period.
EDGE_TOL_NS = 200_000
CLOCK_PPM = 100

# Gate-to-light delay of the Ti:sapph AOM, passed to the sequence (editing it
# here needs no pulse streamer server restart).
TISAPPH_DELAY_NS = 0

# Wait after closing the AOM before the first period of a point.
DARK_WAIT_S = 0.2

# Saved traces are binned to at most this many points each; raise it for
# finer saved traces (the data file grows with it).
SAVE_MAX_POINTS = 4_000

# Rewrite the data file every this many points, and after every run.
SAVE_EVERY = 10

SCAN_ORDERS = ("up", "alternate", "shuffle")
WINDOWS = ("dark", "readout", "early", "late", "post")
STATS = (
    "dark", "readout", "early", "late", "post", "dark_std",
    "pl", "pl_sem", "pl_early", "pl_early_sem", "pl_late", "pl_late_sem",
    "post_shift", "post_shift_sem",
)

_rel_note_shown = False


# ---------------------------------------------------------------------------
# timing
# ---------------------------------------------------------------------------
def _layout(readout_ns, dark_ns, post_ns, skip_ns, srate, mains_hz):
    """Sample indices of one burst at this rate (see the module docstring's
    picture). Window lengths a mains cycle or longer are rounded to whole
    cycles."""
    dt_ns = 1e9 / srate
    cycle = srate / float(mains_hz) if mains_hz else None

    def length(ns):
        n = int(round(ns / dt_ns))
        if cycle is not None and n >= cycle:
            n = int(round(round(n / cycle) * cycle))
        return n

    def whole_floor(n):
        if cycle is None or n < cycle:
            return int(n)
        return int(np.floor(np.floor(n / cycle) * cycle))

    n_settle = int(np.ceil(max(skip_ns, TRIG_CLEAR_NS) / dt_ns))
    n_skip = int(np.ceil(skip_ns / dt_ns))
    n_guard = int(np.ceil(EDGE_GUARD_NS / dt_ns))
    n_dark, n_read = length(dark_ns), length(readout_ns)
    n_post = length(post_ns) if post_ns > 0 else 0
    if n_dark < 2 or n_read < 2:
        raise ValueError(
            f"at {srate} S/s the dark or readout window holds under 2 "
            "samples: lengthen it, or raise srate")

    d0 = n_settle
    d1 = d0 + n_dark
    i_on = d1 + n_guard                # the Ti:sapph comes on
    r0 = i_on + n_skip
    r1 = r0 + n_read
    i_off = r1 + n_guard               # and goes off
    if n_post:
        post = (i_off + n_skip, i_off + n_skip + n_post)
        n_samp = post[1]
    else:
        post, n_samp = None, i_off
    n_early = min(n_read, max(2, whole_floor(int(EARLY_FRAC * n_read))))
    n_late = min(n_read, max(2, whole_floor(int(LATE_FRAC * n_read))))
    return {
        "dt_ns": dt_ns, "n_samp": n_samp, "i_on": i_on, "i_off": i_off,
        "n_dark": n_dark, "n_read": n_read, "n_post": n_post,
        "windows": {"dark": (d0, d1), "readout": (r0, r1),
                    "early": (r0, r0 + n_early), "late": (r1 - n_late, r1),
                    "post": post},
    }


def _plan(readout_ns, dark_ns, post_ns, skip_ns, srate, mains_hz, channel):
    """Everything fixed for the whole sweep: the rate, the burst layout, the
    windows and the sequence args."""
    readout_ns = int(readout_ns)
    dark_ns = readout_ns if dark_ns is None else int(dark_ns)
    post_ns, skip_ns = int(post_ns), int(skip_ns)
    if readout_ns <= 0 or dark_ns <= 0 or post_ns < 0 or skip_ns < 0:
        raise ValueError("need readout_ns > 0, dark_ns > 0, post_ns >= 0 "
                         "and skip_ns >= 0")
    args = (readout_ns, dark_ns, post_ns, skip_ns)
    if srate is None:
        for rate in SRATES:
            if _layout(*args, rate, mains_hz)["n_samp"] <= MAX_CHUNK_SAMPLES:
                srate = rate
                break
        else:
            raise ValueError(
                f"one period ({(dark_ns + readout_ns + post_ns) / 1e9:.1f} s "
                f"of windows) is more than MAX_CHUNK_SAMPLES "
                f"({MAX_CHUNK_SAMPLES}) samples even at {SRATES[-1]} S/s: "
                "shorten dark_ns or readout_ns")
    srate = int(srate)
    if not 1_000 <= srate <= 1_000_000:
        raise ValueError(f"srate must be 1e3 .. 1e6 S/s, got {srate}")
    lay = _layout(*args, srate, mains_hz)
    n_samp, i_on, i_off = lay["n_samp"], lay["i_on"], lay["i_off"]
    if n_samp > MAX_CHUNK_SAMPLES:
        raise ValueError(
            f"one burst is {n_samp} samples, more than MAX_CHUNK_SAMPLES "
            f"({MAX_CHUNK_SAMPLES}): lower srate, or pass srate=None to have "
            "one picked")
    dt_ns = lay["dt_ns"]

    # Edges in ns from the trigger, on the sample grid, so the windows of
    # the trace and the edges of the sequence line up
    t_on = int(round(i_on * dt_ns))
    t_off = int(round(i_off * dt_ns))
    t_end = int(np.ceil(n_samp * dt_ns))
    save_bin = max(1, -(-n_samp // SAVE_MAX_POINTS))
    n_saved = n_samp // save_bin
    to_ms = dt_ns * 1e-6
    return {
        "srate": srate,
        "dt_ns": dt_ns,
        "mains_hz": float(mains_hz) if mains_hz else None,
        "skip_ns": skip_ns,
        # the windows as used, and the readout as asked
        "readout_ns": lay["n_read"] * dt_ns,
        "readout_asked_ns": readout_ns,
        "dark_ns": lay["n_dark"] * dt_ns,
        "post_window_ns": lay["n_post"] * dt_ns,
        # the sequence: Ti:sapph off / on / off
        "pre_ns": t_on,
        "on_ns": t_off - t_on,
        "post_ns": t_end - t_off,
        "i_on": i_on,
        "n_samp": n_samp,
        "windows": lay["windows"],
        # the same windows in ms from the Ti:sapph turning on
        "windows_ms": {k: None if w is None else
                       [(w[0] - i_on) * to_ms, (w[1] - i_on) * to_ms]
                       for k, w in lay["windows"].items()},
        "edges_ms": [0.0, (i_off - i_on) * to_ms],
        # sample centres, ms from the Ti:sapph turning on
        "t_ms": (np.arange(n_samp) + 0.5 - i_on) * to_ms,
        "save_bin": save_bin,
        "n_saved": n_saved,
        "t_saved_ms": ((np.arange(n_saved) + 0.5) * save_bin - i_on) * to_ms,
        # tisapph_ple_pd.py: pre, on, post, rearm, AOM channel, AOM delay,
        # trig width (None -> module default)
        "seq_args": [t_on, t_off - t_on, t_end - t_off, int(REARM_GAP_NS),
                     int(channel), int(TISAPPH_DELAY_NS), None],
    }


def _load_sequence(pulsegen, plan):
    """Load tisapph_ple_pd.py and return the timing it actually plays."""
    ret = pulsegen.stream_load(SEQ_FILE, tb.encode_seq_args(plan["seq_args"]))
    vals = [int(v) for v in np.atleast_1d(ret)]
    if len(vals) < 4:
        raise RuntimeError(
            f"{SEQ_FILE} returned {vals}; expected [period, pre, on, post]. "
            "Restart the pulse streamer server if the file was edited.")
    planned = [plan["pre_ns"], plan["on_ns"], plan["post_ns"]]
    if vals[1:4] != planned:
        raise RuntimeError(
            f"{SEQ_FILE} is playing pre/on/post = {vals[1:4]} ns but the "
            f"routine planned {planned} ns. Restart the pulse streamer server "
            "if the file was edited.")
    return {"period_ns": vals[0], "pre_ns": vals[1], "on_ns": vals[2],
            "post_ns": vals[3]}


def _chunk_reps(period_ns, n_samp, num_reps):
    by_time = max(1, int(CHUNK_TARGET_S / (period_ns * 1e-9)))
    by_buffer = max(1, MAX_CHUNK_SAMPLES // n_samp)
    return int(min(num_reps, by_time, by_buffer))


def _print_plan(plan, timing, reps_per_chunk):
    ms = 1e-6
    cycles = ""
    if plan["mains_hz"]:
        cycles = f" = {plan['readout_ns'] * 1e-9 * plan['mains_hz']:.4g} mains cycles"
    print(f"Readout : {plan['readout_ns'] * ms:.3f} ms per period{cycles}, "
          f"from {plan['skip_ns'] * ms:.3f} ms after the Ti:sapph comes on; "
          f"dark reference {plan['dark_ns'] * ms:.3f} ms just before")
    if abs(plan["readout_ns"] - plan["readout_asked_ns"]) > plan["dt_ns"]:
        print(f"          (asked {plan['readout_asked_ns'] * ms:.3f} ms; "
              "rounded to whole mains cycles so hum averages out -- pass "
              "mains_hz=None to keep it exact)")
    print(f"Period  : Ti:sapph on {plan['on_ns'] * ms:.3f} ms of "
          f"{timing['period_ns'] * ms:.3f} ms")
    spans = ", ".join(f"{k} {w[0]:+.2f}..{w[1]:+.2f}"
                      for k, w in plan["windows_ms"].items() if w is not None)
    print(f"Windows : (ms from Ti:sapph on) {spans}")
    print(f"Digitize: {plan['srate']} S/s, {plan['n_samp']} samples per "
          f"burst, {reps_per_chunk} period(s) per arm; traces saved binned "
          f"x{plan['save_bin']} ({plan['n_saved']} points)")


# ---------------------------------------------------------------------------
# acquisition
# ---------------------------------------------------------------------------
def _measure_dark(dig, srate, vrange, duration_s=DARK_S):
    """(mean, per-sample std) of the PD in raw volts, free-running, at the
    sweep's range and rate, with everything off. For the record and as an
    early check that the DAQ answers; the per-period dark windows are what
    gets subtracted."""
    dig.connect()
    n = max(1_000, int(float(duration_s) * int(srate)))
    # PDDaqDigitizer has no public free-running read, so call the server
    volts, _rel = dig._daq.digitize_burst(n, int(srate), 0.0, float(vrange),
                                          30.0)
    v = np.asarray(volts, dtype=float)
    if v.size < 10:
        raise RuntimeError("free-running PD measurement returned no data")
    return float(v.mean()), float(v.std(ddof=1))


def _as_bursts(traces, n_trig, n_samp):
    """read_traces() output -> (n_trig, n_samp), or None if short."""
    if traces is None:
        return None
    arr = np.asarray(traces, dtype=float).ravel()
    if arr.size < n_trig * n_samp:
        return None
    return arr[: n_trig * n_samp].reshape(n_trig, n_samp)


def _check_burst_starts(rel, n_trig, n_samp, period_ns):
    """None if the bursts started one period apart, else why. A gap of two
    periods is a missed edge, a short one an extra edge (ringing on the gate
    line)."""
    global _rel_note_shown
    rel = np.asarray([] if rel is None else rel, dtype=float).ravel()
    gaps_ns = (np.diff(rel[::n_samp]) * 1e9 if rel.size == n_trig * n_samp
               else np.empty(0))
    if (gaps_ns.size == 0 or not np.all(np.isfinite(gaps_ns))
            or not np.all(gaps_ns > 0)):
        if not _rel_note_shown:
            print("    note: no usable per-sample timestamps, so burst start "
                  "times are not being checked")
            _rel_note_shown = True
        return None
    tol = EDGE_TOL_NS + CLOCK_PPM * 1e-6 * period_ns
    bad = np.flatnonzero(np.abs(gaps_ns - period_ns) > tol)
    if bad.size:
        k = int(bad[0])
        return (f"bursts {k} and {k + 1} started {gaps_ns[k] / 1e6:.3f} ms "
                f"apart, expected {period_ns / 1e6:.3f} ms (missed or extra "
                "edge)")
    return None


def _window_means(bursts, windows):
    """(n_bursts, len(WINDOWS)): the mean of every window of every burst,
    NaN for a window that does not exist (post, with post_ns=0)."""
    out = np.full((bursts.shape[0], len(WINDOWS)), np.nan)
    for j, name in enumerate(WINDOWS):
        if windows[name] is not None:
            i0, i1 = windows[name]
            out[:, j] = bursts[:, i0:i1].mean(axis=1)
    return out


def acquire_trace(dig, pulsegen, plan, timing, num_reps, reps_per_chunk,
                  verify_triggers=True, stop_check=None, keep_bursts=False):
    """Play num_reps periods, one DAQ burst each, and average them.

    Returns (avg, per_rep, reps_used, chunks_failed, vmax, bursts):
      avg      (n_samp,) the period-averaged burst, V
      per_rep  (reps_used, len(WINDOWS)) every period's window means
      vmax     the largest |V| seen, for the range check
      bursts   (reps_used, n_samp) every period, if keep_bursts, else None
    avg and per_rep are None if no chunk succeeded. stop_check, if given, is
    asked between chunks (after the first) and ends the point early.
    """
    n_samp = plan["n_samp"]
    period_s = timing["period_ns"] * 1e-9
    # Timestamps only mean something with several bursts in a chunk
    check = bool(verify_triggers and reps_per_chunk >= 2)
    acc = np.zeros(n_samp)
    per_rep = []
    kept = []
    vmax = 0.0
    done = failed = 0
    while done < num_reps:
        if done and stop_check is not None and stop_check():
            break
        n = int(min(reps_per_chunk, num_reps - done))
        # One chunk of sequence plus the transfer, with room to spare
        dig.timeout_s = 1.5 * n * period_s + 5.0
        dig.arm(num_triggers=n, samples_per_trigger=n_samp)
        # EXACTLY n periods: a missed edge then comes back as a short
        # capture instead of being made up by an edge that is not there
        pulsegen.stream_start(n)
        bursts = _as_bursts(dig.read_traces(), n, n_samp)

        if bursts is None:
            problem = "short capture (an edge was missed)"
        elif check:
            problem = _check_burst_starts(dig.last_rel, n, n_samp,
                                          timing["period_ns"])
        else:
            problem = None
        if problem:
            dig.abort()
            failed += 1
            print(f"    {problem} at period {done}/{num_reps}; chunk "
                  "discarded")
            if failed >= MAX_FAILED_CHUNKS:
                break
            continue

        acc += bursts.sum(axis=0)
        per_rep.append(_window_means(bursts, plan["windows"]))
        if keep_bursts:
            kept.append(bursts)
        vmax = max(vmax, float(np.max(np.abs(bursts))))
        done += n

    if done == 0:
        return None, None, 0, failed, vmax, None
    return (acc / done, np.concatenate(per_rep, axis=0), done, failed, vmax,
            np.concatenate(kept, axis=0) if keep_bursts else None)


def _point_stats(per_rep):
    """Window means, and the steps against the dark window with standard
    errors, from the (periods, windows) array of per-period means. The
    steps are taken period by period, so whatever the windows of one period
    share (slow drift, laser-independent offsets) cancels."""
    n = per_rep.shape[0]
    col = {name: per_rep[:, j] for j, name in enumerate(WINDOWS)}
    dark = col["dark"]
    st = {name: float(np.mean(v)) for name, v in col.items()}
    st["dark_std"] = float(np.std(dark, ddof=1)) if n > 1 else float("nan")
    for key, name in (("pl", "readout"), ("pl_early", "early"),
                      ("pl_late", "late"), ("post_shift", "post")):
        d = col[name] - dark
        st[key] = float(np.mean(d))
        st[key + "_sem"] = (float(np.std(d, ddof=1) / np.sqrt(n)) if n > 1
                            else float("nan"))
    return st


def _exposure_series(bursts, plan):
    """pl over a readout grown from its start in factors of 2, from the same
    periods: at each readout time the level and its standard error, the
    integral (PL collected) and the SNR. Each length a mains cycle or longer
    is rounded to whole cycles, as the readout itself is."""
    d0, d1 = plan["windows"]["dark"]
    r0, r1 = plan["windows"]["readout"]
    dark = bursts[:, d0:d1].mean(axis=1)
    n = bursts.shape[0]
    dt_s = plan["dt_ns"] * 1e-9
    cycle = plan["srate"] / plan["mains_hz"] if plan["mains_hz"] else None
    shortest = max(2, int(round(1e-3 / dt_s)))   # down to ~1 ms
    lengths, m = set(), r1 - r0
    while m >= shortest:
        k = m
        if cycle is not None and k >= cycle:
            k = int(round(round(k / cycle) * cycle))
        lengths.add(min(k, r1 - r0))
        m //= 2
    rows = []
    for k in sorted(lengths):
        pl_k = bursts[:, r0:r0 + k].mean(axis=1) - dark
        pl = float(pl_k.mean())
        sem = float(pl_k.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        rows.append({"readout_s": k * dt_s, "pl": pl, "pl_sem": sem,
                     "pl_int": pl * k * dt_s,
                     "snr": abs(pl) / sem if sem > 0 else float("nan")})
    return rows


def _print_series(rows):
    print("\n  Exposure series -- the same periods, the readout grown from its "
          "start:")
    print(f"  {'readout':>12s}  {'pl (level)':>24s}  {'pl collected':>14s}"
          f"  {'SNR':>7s}")
    for row in rows:
        print(f"  {row['readout_s'] * 1e3:9.2f} ms  "
              f"{_fmt_pm(row['pl'], row['pl_sem']):>24s}  "
              f"{_fmt_pm(row['pl_int'], suffix='*s'):>14s}  "
              f"{row['snr']:7.0f}")


def _nanmean0(a):
    """nanmean over axis 0 that stays quiet about all-NaN columns."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(a, axis=0)


def _bin(trace, plan):
    """A burst-long trace averaged down to the saved resolution."""
    k, n = plan["save_bin"], plan["n_saved"]
    return np.asarray(trace)[: n * k].reshape(n, k).mean(axis=1)


def _fmt_pm(x, err=float("nan"), suffix=""):
    """x +/- err as text, in V, mV or uV (then suffix), whichever reads
    best."""
    if not np.isfinite(x):
        return "n/a"
    ref = max(abs(x), abs(err) if np.isfinite(err) else 0.0)
    scale, unit = next(((s, u) for s, u in ((1.0, "V"), (1e-3, "mV"))
                        if ref >= s), (1e-6, "uV"))
    text = f"{x / scale:+.4g}"
    if np.isfinite(err):
        text += f" +/- {err / scale:.2g}"
    return f"{text} {unit}{suffix}"


def _snr(st):
    sem = st["pl_sem"]
    return abs(st["pl"]) / sem if np.isfinite(sem) and sem > 0 else float(
        "nan")


def _check_signal(st):
    """At the first point: is there a step at all, and which way?"""
    pl, sem = st["pl"], st["pl_sem"]
    if not np.isfinite(sem) or sem <= 0:
        return
    if pl < -3 * sem:
        print("note: the PD reads LESS with the Ti:sapph on. pd_sign is "
              "probably backwards for your amp: flip it.")
    elif pl < 3 * sem:
        print("note: no step resolved at this wavelength (|pl| < 3 standard "
              "errors). That can be real -- the NIR barely exciting here -- "
              "or no light reaching the PD: check with "
              "check_step_response(), or lengthen readout_ns / num_reps.")


def _check_inputs(**inputs):
    """Fail fast -- before anything is connected or turned on -- on an input
    that is not a usable number. A None or a typo caught here costs nothing;
    caught after the plate calibration it costs a full-power turn.
    inputs: name=(value, lowest allowed, must be a whole number)."""
    for name, (value, low, whole) in inputs.items():
        is_num = (isinstance(value, (int, float, np.integer, np.floating))
                  and not isinstance(value, bool))
        if not (is_num and np.isfinite(value) and value >= low
                and (not whole or float(value).is_integer())):
            kind = "a whole number" if whole else "a number"
            raise ValueError(f"{name} must be {kind} >= {low:g}, got "
                             f"{value!r}")


def _check_range(vmax, vrange):
    if vmax >= 0.98 * float(vrange):
        print(f"  *** the PD reached {vmax:.4g} V on the {float(vrange):g} V "
              "range: readings may be clipped. Raise vrange.")


# ---------------------------------------------------------------------------
# the Ti:sapph: wavelength, power lock, AOM
# ---------------------------------------------------------------------------
class _Excitation:
    """The Ti:sapph side of the measurement: tune it, hold its power with
    the half-wave plate (Tisapph_power_lock.HwpPowerLock), read the power,
    and keep the AOM closed whenever the periods are not playing."""

    def __init__(self, pulsegen, channel, meter_after_aom, wavelengths_nm, *,
                 tolerance, readings_per_step, num_power_readings,
                 average_count, settle_s, min_power_w, recalibrate_every,
                 leak_calibration, leak_smooth_nm):
        wavelengths_nm = np.atleast_1d(np.asarray(wavelengths_nm, dtype=float))
        if int(num_power_readings) < 2:
            raise ValueError("num_power_readings must be at least 2, for a "
                             "scatter")
        if recalibrate_every is not None and int(recalibrate_every) < 1:
            raise ValueError("recalibrate_every must be at least 1, or None")
        # The leak calibration first: it raises now if the sweep leaves it,
        # before anything is connected or turned on
        if leak_calibration is None:
            self.ratio = lambda nm: np.ones_like(np.asarray(nm, dtype=float))
            self.leak_record = None
        else:
            self.ratio, self.leak_record = tpl.leak_ratio(
                *leak_calibration, smooth_nm=leak_smooth_nm)
        self.ratio(wavelengths_nm)

        self.pulsegen = pulsegen
        self.channel = int(channel)
        self.meter_after_aom = bool(meter_after_aom)
        self.num_power_readings = int(num_power_readings)
        self.settle_s = float(settle_s)
        self.min_power_w = float(min_power_w)
        self.recalibrate_every = (None if recalibrate_every is None
                                  else int(recalibrate_every))
        self.calibrations = []   # every plate calibration turn
        self.reach_warned = False
        self.n_locks = 0
        self.settings = {
            "power_meter": tpl.POWER_METER,
            "motor": tpl.MOTOR,
            "tisapph_channel": self.channel,
            "meter_after_aom": self.meter_after_aom,
            "tolerance": float(tolerance),
            "readings_per_step": int(readings_per_step),
            "num_power_readings": self.num_power_readings,
            "settle_s": self.settle_s,
            "min_power_w": self.min_power_w,
            "recalibrate_every": self.recalibrate_every,
            "leak_smooth_nm": float(leak_smooth_nm or 0),
        }

        self.tisapph = tb.get_server_tisapph()
        self.cxn = labrad.connect()
        try:
            self.pm = getattr(self.cxn, tpl.POWER_METER)
            self.motor = getattr(self.cxn, tpl.MOTOR)
            # Fail now, not at point 37, if the sensor does not cover the sweep
            self.pm.set_wavelength(float(wavelengths_nm.max()))
            self.pm.set_wavelength(float(wavelengths_nm.min()))
            self.settings["average_count"] = int(
                self.pm.set_average_count(int(average_count)))
            self.lock = tpl.HwpPowerLock(self.pm, self.motor, tolerance,
                                         readings_per_step)
        except Exception:
            self.close()
            raise

    def _aom(self, is_open):
        """Open the AOM for the meter, or close it -- only when the meter
        sits after the AOM and needs the light."""
        if not self.meter_after_aom:
            return
        if is_open:
            # digital channel high, no analog outputs, as Tisapph_power_lock
            self.pulsegen.constant([self.channel], [], [])
        else:
            self.pulsegen.reset()   # closes the AOM, as Tisapph_power_lock

    def _read(self, wavelength_nm):
        """(mean, std) of num_power_readings readings, in W between the PBS
        and the dichroic. The light must be on the meter."""
        p = np.array([float(self.pm.get_power())
                      for _ in range(self.num_power_readings)])
        p = p / float(self.ratio(wavelength_nm))
        return float(p.mean()), float(p.std(ddof=1))

    def lock_point(self, wavelength_nm, target_w):
        """Tune to wavelength_nm, turn the plate until the power is target_w
        (W between the PBS and the dichroic; None leaves the plate alone),
        then read the power. Leaves the AOM closed. Returns the record."""
        wavelength_nm = float(wavelength_nm)
        ratio = float(self.ratio(wavelength_nm))
        out = {"status": None, "moves": 0}
        self._aom(True)
        try:
            self.tisapph.set_wavelength_nm(wavelength_nm)
            out["meter_wavelength_nm"] = float(
                self.pm.set_wavelength(wavelength_nm))
            time.sleep(self.settle_s)
            if target_w is not None:
                every = self.recalibrate_every
                if self.lock.fit is None or (every
                                             and self.n_locks % every == 0):
                    print(f"  calibrating the plate at {wavelength_nm:.3f} nm "
                          "(it turns through full transmission"
                          + (": the NV gets the full power for this)"
                             if self.meter_after_aom else ")"))
                    fit = self.lock.calibrate(self.min_power_w)
                    self.calibrations.append({
                        "lock_index": self.n_locks,
                        "wavelength_nm": wavelength_nm,
                        "leak_ratio": ratio, **fit})
                result = self.lock.set_power(float(target_w) * ratio)
                self.n_locks += 1
                if (result["status"] == "above_max"
                        and result["power_w"] < self.min_power_w):
                    raise RuntimeError(
                        f"Only {result['power_w']:.3g} W on the meter at full "
                        f"transmission at {wavelength_nm:.3f} nm, below "
                        f"min_power_w = {self.min_power_w:.3g} W: the light "
                        "is gone. Check the shutter and the Ti:sapph.")
                out["status"] = result["status"]
                out["moves"] = int(result["moves"])
                meter_target = float(target_w) * ratio
                if (result["status"] == "above_max" and not self.reach_warned
                        and result["power_w"] < 0.5 * meter_target):
                    self.reach_warned = True
                    print(f"  *** at full transmission the meter reads only "
                          f"{tpl._fmt_w(result['power_w'])}, "
                          f"{100 * result['power_w'] / meter_target:.1f} % of "
                          f"what the target needs on it "
                          f"({tpl._fmt_w(meter_target)}): this point runs at "
                          "full power, not at the target."
                          + (" With leak_calibration=None the meter's reading "
                             "is taken as the main-beam power; if the meter "
                             "sits on the dichroic leak, set leak_calibration."
                             if self.leak_record is None else
                             " Lower target_power_w below the laser's power "
                             "at this wavelength."))
            out["plate_angle_deg"] = float(self.lock.angle)
            out["power_w"], out["power_std_w"] = self._read(wavelength_nm)
        finally:
            self._aom(False)
        return out

    def check_power(self, wavelength_nm):
        """(mean, std) of the power now, opening the AOM for it if needed."""
        self._aom(True)
        try:
            time.sleep(tpl.MOTOR_SETTLE_S)  # the meter head's own settling
            return self._read(wavelength_nm)
        finally:
            self._aom(False)

    def close(self):
        try:
            self.cxn.disconnect()
        except Exception:
            pass


def _print_power(wavelength_nm, target_w, lk):
    p = lk["power_w"]
    spread = 100 * lk["power_std_w"] / abs(p) if p else float("nan")
    text = (f"Ti:sapph at {wavelength_nm:.3f} nm: {tpl._fmt_w(p)} between "
            f"the PBS and the dichroic (+/- {spread:.2f} %)")
    if target_w is not None:
        text += (f"; target {tpl._fmt_w(target_w)}, {lk['status']} after "
                 f"{lk['moves']} moves")
    print(text)


# ---------------------------------------------------------------------------
# one wavelength -- RUN THIS FIRST
# ---------------------------------------------------------------------------
def check_step_response(
    wavelength_nm,
    target_power_w=None,
    num_reps=10,
    *,
    readout_ns=DEFAULT_READOUT_NS,
    dark_ns=None,
    post_ns=DEFAULT_POST_NS,
    skip_ns=DEFAULT_SKIP_NS,
    srate=None,
    vrange=10.0,
    pd_sign=1.0,
    mains_hz=60.0,
    meter_after_aom=True,
    tisapph_channel=None,
    settle_s=1.0,
    dark_wait_s=DARK_WAIT_S,
    tolerance=0.01,
    readings_per_step=5,
    num_power_readings=5,
    average_count=20,
    min_power_w=10e-9,
    leak_calibration=(tpl.LEAK_CAL_INPUT, tpl.LEAK_CAL_LEAK),
    leak_smooth_nm=tpl.LEAK_SMOOTH_NM,
    verify_triggers=True,
    do_plot=True,
):
    """One wavelength: tune, lock the power (target_power_w, W between the
    PBS and the dichroic; None leaves the plate where it is and only reads
    the power), take num_reps periods, print the windows and the exposure
    series, and plot the averaged trace, close-ups of the turn-on and the
    turn-off, and the exposure series.

    What you want to see: a flat dark baseline, a step at 0 that settles
    inside skip_ns, whatever the PL does during the readout, and a step back
    down at the turn-off that is over before the post window starts. Set
    skip_ns just past the rise, readout_ns from the exposure series, and
    vrange as low as the trace allows without clipping.

    The exposure series re-cuts the same periods with the readout grown
    from its start: pl collected should grow in proportion to the readout
    and the SNR about as its square root; where the SNR stops rising, slow
    drift has taken over and more periods beat a longer readout. num_reps
    of 10 or more makes its SNR column worth reading.

    Worth doing once each:
      * the beam blocked before the objective, the AOM still switching: any
        step left is the AOM gate coupling into the PD electronics;
      * the spot off the NV: what is left is Ti:sapph light reaching the PD
        plus PL from everything else -- what subtract_background() removes.
    Nothing is saved; the trace and every period come back in the returned
    dict.
    """
    _check_inputs(
        wavelength_nm=(wavelength_nm, 1, False),
        num_reps=(num_reps, 1, True),
        settle_s=(settle_s, 0, False),
        dark_wait_s=(dark_wait_s, 0, False),
        tolerance=(tolerance, 1e-6, False),
        readings_per_step=(readings_per_step, 1, True),
        num_power_readings=(num_power_readings, 2, True),
        average_count=(average_count, 1, True),
        min_power_w=(min_power_w, 0, False),
        vrange=(vrange, 1e-9, False),
    )
    if pd_sign not in (1, -1):
        raise ValueError(f"pd_sign must be 1.0 or -1.0, got {pd_sign!r}")
    wl = float(wavelength_nm)
    target = (None if target_power_w is None
              else float(tpl._targets(target_power_w, np.array([wl]))[0]))
    channel = (tpl.TISAPPH_AOM_CHANNEL if tisapph_channel is None
               else int(tisapph_channel))
    plan = _plan(readout_ns, dark_ns, post_ns, skip_ns, srate, mains_hz,
                 channel)

    tb.reset_cfm()
    kpl.init_kplotlib()
    pulsegen = tb.get_server_pulse_streamer()
    exc = _Excitation(
        pulsegen, channel, meter_after_aom, [wl], tolerance=tolerance,
        readings_per_step=readings_per_step,
        num_power_readings=num_power_readings, average_count=average_count,
        settle_s=settle_s, min_power_w=min_power_w, recalibrate_every=None,
        leak_calibration=leak_calibration, leak_smooth_nm=leak_smooth_nm)
    dig = saved = None
    try:
        dig = get_pd_digitizer(srate=plan["srate"], vrange=float(vrange),
                               pd_sign=float(pd_sign), offset_v=0.0,
                               aperture_us=0.0, timeout_s=30.0)
        # Everything is off here: nothing streamed since reset_cfm()
        dark0, dark0_std = _measure_dark(dig, plan["srate"], vrange)
        print(f"PD with everything off: {dark0:.6g} V raw "
              f"({dark0_std * 1e3:.3f} mV rms per sample)")

        lk = exc.lock_point(wl, target)   # leaves the AOM closed
        _print_power(wl, target, lk)
        time.sleep(dark_wait_s)
        timing = _load_sequence(pulsegen, plan)
        reps_per_chunk = _chunk_reps(timing["period_ns"], plan["n_samp"],
                                     int(num_reps))
        _print_plan(plan, timing, reps_per_chunk)
        saved = (dig.want_rel, dig.timeout_s)
        dig.want_rel = bool(verify_triggers and reps_per_chunk >= 2)
        avg, per_rep, used, failed, vmax, bursts = acquire_trace(
            dig, pulsegen, plan, timing, int(num_reps), reps_per_chunk,
            verify_triggers, keep_bursts=True)
    finally:
        if dig is not None:
            try:
                dig.abort()
            except Exception:
                pass
            if saved is not None:
                dig.want_rel, dig.timeout_s = saved
        tb.reset_cfm()
        exc.close()

    if avg is None:
        print(f"No data captured ({failed} chunk(s) failed). If every chunk "
              "came back short, check that do_pd_gate reaches EXT TRIG IN.")
        return None

    st = _point_stats(per_rep)
    series = _exposure_series(bursts, plan)
    _check_signal(st)
    _check_range(vmax, vrange)
    readout_s = plan["readout_ns"] * 1e-9
    print(f"\n  periods averaged : {used} ({failed} chunk(s) discarded)")
    for name in WINDOWS:
        w = plan["windows_ms"][name]
        if w is not None:
            print(f"  {name:<7s} {w[0]:+10.2f} .. {w[1]:+10.2f} ms : "
                  f"{st[name]:.6g} V")
    print(f"  pl = readout - dark : {_fmt_pm(st['pl'], st['pl_sem'])}, "
          f"SNR {_snr(st):.0f}")
    print(f"  pl collected        : "
          f"{_fmt_pm(st['pl'] * readout_s, suffix='*s')} over "
          f"{readout_s * 1e3:.2f} ms")
    print(f"  pl early / late     : "
          f"{_fmt_pm(st['pl_early'], st['pl_early_sem'])} / "
          f"{_fmt_pm(st['pl_late'], st['pl_late_sem'])}")
    print(f"  post - dark         : "
          f"{_fmt_pm(st['post_shift'], st['post_shift_sem'])}  (the PL "
          "stops with the light)")
    _print_series(series)

    if do_plot:
        _plot_check(plan, avg, st, wl, used, series)
    return {"wavelength_nm": wl, "trace": avg, "t_ms": plan["t_ms"],
            "bursts": bursts, "per_rep": per_rep,
            "per_rep_columns": list(WINDOWS), "exposure_series": series,
            "readout_s": readout_s, "power": lk, "plan": plan,
            "timing": timing, **st}


def _plot_check(plan, avg, st, wl, used, series):
    t = plan["t_ms"]
    fig = plt.figure(figsize=(13, 7))
    ax = fig.add_subplot(2, 1, 1)
    ax.plot(t, avg * 1e3, lw=0.8, color="k")
    _shade(ax, plan["windows_ms"], plan["edges_ms"])
    ax.set_xlabel("time from Ti:sapph on (ms)")
    ax.set_ylabel("PD (mV)")
    ax.set_title(f"{wl:.3f} nm, {used} periods averaged, readout "
                 f"{plan['readout_ns'] * 1e-6:.1f} ms: pl = "
                 f"{_fmt_pm(st['pl'], st['pl_sem'])}")
    # Close-ups of the two edges, to set skip_ns
    half = max(5 * plan["skip_ns"], 100 * plan["dt_ns"]) * 1e-6
    for k, (edge, label) in enumerate(zip(plan["edges_ms"],
                                          ("turn-on", "turn-off"))):
        ax = fig.add_subplot(2, 3, 4 + k)
        sel = (t >= edge - half) & (t <= edge + half)
        ax.plot(t[sel], avg[sel] * 1e3, ".-", ms=2, lw=0.8, color="k")
        _shade(ax, plan["windows_ms"], plan["edges_ms"])
        ax.set_xlim(edge - half, edge + half)
        ax.set_xlabel("time from Ti:sapph on (ms)")
        ax.set_ylabel("PD (mV)")
        ax.set_title(f"{label} (shaded: averaged windows)")
    # Exposure series: PL collected ~ readout, SNR ~ sqrt(readout)
    ax = fig.add_subplot(2, 3, 6)
    t_s = np.array([r["readout_s"] for r in series])
    collected = np.array([abs(r["pl_int"]) for r in series]) * 1e3
    ax.loglog(t_s * 1e3, collected, "o-", color="tab:blue")
    ax.set_xlabel("readout (ms)")
    ax.set_ylabel("|pl| collected (mV*s)", color="tab:blue")
    ax2 = ax.twinx()
    ax2.loglog(t_s * 1e3, [r["snr"] for r in series], "s--",
               color="tab:orange")
    ax2.set_ylabel("SNR", color="tab:orange")
    ax.set_title("exposure series")
    fig.tight_layout()
    plt.show(block=True)


_SHADE = {"dark": "gray", "readout": "tab:green", "post": "gray"}


def _shade(ax, windows_ms, edges_ms):
    """Shade the averaged windows and mark the Ti:sapph edges."""
    for name, color in _SHADE.items():
        span = windows_ms.get(name)
        if span is not None:
            ax.axvspan(span[0], span[1], color=color, alpha=0.12, lw=0)
    for edge in edges_ms:
        ax.axvline(edge, color="tab:red", lw=0.8, ls="--")


# ---------------------------------------------------------------------------
# main sweep
# ---------------------------------------------------------------------------
def main(
    nv_sig,
    wavelengths_nm,
    target_power_w,
    num_reps,
    num_runs=1,
    *,                      # everything below is keyword-only
    readout_ns=DEFAULT_READOUT_NS,
    dark_ns=None,
    post_ns=DEFAULT_POST_NS,
    skip_ns=DEFAULT_SKIP_NS,
    srate=None,
    vrange=10.0,
    pd_sign=1.0,
    mains_hz=60.0,
    scan_order="shuffle",
    meter_after_aom=True,
    tisapph_channel=None,
    settle_s=1.0,
    dark_wait_s=DARK_WAIT_S,
    tolerance=0.01,
    readings_per_step=5,
    num_power_readings=5,
    average_count=20,
    recalibrate_every=None,
    min_power_w=10e-9,
    leak_calibration=(tpl.LEAK_CAL_INPUT, tpl.LEAK_CAL_LEAK),
    leak_smooth_nm=tpl.LEAK_SMOOTH_NM,
    check_power_after=True,
    optimize_between_runs=False,
    verify_triggers=True,
    do_plot=True,
):
    """Ti:sapph PLE sweep: at every wavelength, lock the power, then take
    num_reps periods of dark -> Ti:sapph on (readout) -> dark, the PD
    digitized all through. The module docstring has the details.

    Args:
        wavelengths_nm: the Ti:sapph wavelengths in nm, e.g.
            np.linspace(720, 900, 37).
        target_power_w: W between the PBS and the dichroic: one number, one
            per wavelength, a function of the wavelength in nm, or None to
            skip the lock and only read the power.
        num_reps: periods ("frames") averaged per wavelength per run.
        num_runs: passes over the wavelengths. scan_order sets each pass:
            "shuffle" (default, as in the CW-ODMR: a new random order every
            pass, so slow drift and each point's history -- the NV was just
            lit at the previous wavelength -- land as scatter, not as a
            slope or a feature in the spectrum), "alternate" (as given, then
            reversed, ...: small steps only, for a Ti:sapph that dislikes
            big jumps; with an even number of runs a linear drift cancels)
            or "up" (as given). step_order in the data records the order.
        readout_ns: the exposure -- PL integrated per period. The Ti:sapph
            is on for skip_ns + readout_ns + 100 us.
        dark_ns: dark integrated just before, per period; None: readout_ns.
        post_ns: dark recorded after the light goes off; 0 for none.
        skip_ns: settling after every edge before a window starts; also the
            delay from the Ti:sapph coming on to the readout starting.
        srate: digitizer S/s, 1e3 .. 1e6; None picks the highest of SRATES
            at which one burst fits in MAX_CHUNK_SAMPLES.
        vrange: DAQ range in V (0.1 | 1 | 10 | 100). Digitize mode has no
            autorange; lower it once check_step_response() shows the levels.
        pd_sign: -1 for an inverting PD amp.
        mains_hz: windows a cycle or longer are rounded to whole cycles of
            it; None: kept as given.
        meter_after_aom: the power meter sits after the Ti:sapph AOM, so the
            AOM is held open for the lock and the power readings.
        tisapph_channel: pulse streamer channel of the AOM; None takes
            Tisapph_power_lock.TISAPPH_AOM_CHANNEL.
        settle_s: wait after tuning, for the Ti:sapph and the meter.
        dark_wait_s: wait after closing the AOM, before the first period.
        tolerance, readings_per_step, average_count, recalibrate_every,
            min_power_w, leak_calibration, leak_smooth_nm: as in
            Tisapph_power_lock.main.
        num_power_readings: meter readings in each power measurement.
        check_power_after: read the power again after the periods.
        optimize_between_runs: targeting.compensate_for_drift(nv_sig) before
            each run. That uses targeting's own laser -- green, if that is
            your imaging laser -- which also resets the NV's charge state.
        verify_triggers: check burst start times when a chunk holds several
            periods.

    Returns the dict that is saved.
    """
    wavelengths = np.atleast_1d(np.asarray(wavelengths_nm, dtype=float))
    if wavelengths.ndim != 1 or wavelengths.size == 0:
        raise ValueError("wavelengths_nm must be a 1D list of wavelengths, nm")
    num_steps = int(wavelengths.size)
    _check_inputs(num_reps=(num_reps, 1, True), num_runs=(num_runs, 1, True))
    num_reps, num_runs = int(num_reps), int(num_runs)
    _check_inputs(
        settle_s=(settle_s, 0, False),
        dark_wait_s=(dark_wait_s, 0, False),
        tolerance=(tolerance, 1e-6, False),
        readings_per_step=(readings_per_step, 1, True),
        num_power_readings=(num_power_readings, 2, True),
        average_count=(average_count, 1, True),
        min_power_w=(min_power_w, 0, False),
        vrange=(vrange, 1e-9, False),
    )
    if pd_sign not in (1, -1):
        raise ValueError(f"pd_sign must be 1.0 or -1.0, got {pd_sign!r}")
    if scan_order not in SCAN_ORDERS:
        raise ValueError(f"scan_order must be one of {SCAN_ORDERS}")
    targets = (None if target_power_w is None
               else tpl._targets(target_power_w, wavelengths))
    channel = (tpl.TISAPPH_AOM_CHANNEL if tisapph_channel is None
               else int(tisapph_channel))
    plan = _plan(readout_ns, dark_ns, post_ns, skip_ns, srate, mains_hz,
                 channel)
    readout_s = plan["readout_ns"] * 1e-9

    tb.reset_cfm()
    kpl.init_kplotlib()
    pulsegen = tb.get_server_pulse_streamer()
    # Loads the leak calibration (raises if the sweep leaves it) and connects
    # the meter and the plate
    exc = _Excitation(
        pulsegen, channel, meter_after_aom, wavelengths, tolerance=tolerance,
        readings_per_step=readings_per_step,
        num_power_readings=num_power_readings, average_count=average_count,
        settle_s=settle_s, min_power_w=min_power_w,
        recalibrate_every=recalibrate_every,
        leak_calibration=leak_calibration, leak_smooth_nm=leak_smooth_nm)

    dig = saved_dig = rec = file_path = timing = meta = None
    fig = axes = cax = None
    runs_completed = points_done = 0
    t_start = time.monotonic()

    def package():
        return _package(meta, rec, exc, plan, timing, runs_completed,
                        points_done, time.monotonic() - t_start)

    try:
        dig = get_pd_digitizer(srate=plan["srate"], vrange=float(vrange),
                               pd_sign=float(pd_sign), offset_v=0.0,
                               aperture_us=0.0, timeout_s=30.0)
        # Everything is off here: nothing streamed since reset_cfm()
        dark0, dark0_std = _measure_dark(dig, plan["srate"], vrange)
        print(f"PD with everything off: {dark0:.6g} V raw "
              f"({dark0_std * 1e3:.3f} mV rms per sample)")

        # First load up front, so a bad argument fails before anything is on
        timing = _load_sequence(pulsegen, plan)
        reps_per_chunk = _chunk_reps(timing["period_ns"], plan["n_samp"],
                                     num_reps)
        timestamp = dm.get_time_stamp()
        file_path = dm.get_file_path(__file__, timestamp,
                                     getattr(nv_sig, "name", "nv"))
        print("=" * 72)
        print(f"Ti:sapph PLE  {wavelengths.min():.3f} .. "
              f"{wavelengths.max():.3f} nm, {num_steps} points x {num_runs} "
              f"run(s), order '{scan_order}'")
        if targets is None:
            print("Power   : NOT locked, only read")
        elif np.ptp(targets) == 0:
            print(f"Power   : {tpl._fmt_w(targets[0])} between the PBS and "
                  "the dichroic")
        else:
            print(f"Power   : {tpl._fmt_w(targets.min())} to "
                  f"{tpl._fmt_w(targets.max())} between the PBS and the "
                  "dichroic")
        print(f"AOM     : D{channel}"
              + (", opened for the meter" if meter_after_aom else ""))
        print("Meter   : " + ("its reading is taken as the main-beam power "
                              "(leak_calibration=None)"
                              if leak_calibration is None else
                              "on the dichroic leak, converted with the leak "
                              "calibration"))
        _print_plan(plan, timing, reps_per_chunk)
        est_s = (num_runs * num_steps * num_reps
                 * timing["period_ns"] * 1e-9)
        print(f"Estimate: {est_s / 60:.1f} min of periods, plus the lock and "
              "the transfers at every point")
        print(f"Saving to {file_path}")
        print("=" * 72)

        meta = {
            "timestamp": timestamp,
            "nv_sig": nv_sig,
            "wavelengths": wavelengths,
            "targets": targets,
            "num_reps": num_reps,
            "num_runs": num_runs,
            "scan_order": scan_order,
            "pd_sign": float(pd_sign),
            "vrange": float(vrange),
            "pd_dark_raw_v": dark0,
            "pd_dark_std_v": dark0_std,
        }
        rec = _new_record(num_runs, num_steps, plan["n_saved"])
        if do_plot:
            fig, axes, cax = _build_figure()

        rng = np.random.default_rng()
        tb.init_safe_stop()
        # Restored in the finally below; the digitizer is shared with the
        # other DIG routines
        saved_dig = (dig.want_rel, dig.timeout_s)
        dig.want_rel = bool(verify_triggers and reps_per_chunk >= 2)
        signal_checked = False

        for run_ind in range(num_runs):
            if tb.safe_stop():
                break
            print(f"Run {run_ind + 1}/{num_runs}")
            if optimize_between_runs:
                targeting.compensate_for_drift(nv_sig)
            order = _scan_order(num_steps, run_ind, scan_order, rng)
            rec["step_order"][run_ind] = order

            stopped = False
            for step_ind in order:
                if tb.safe_stop():
                    stopped = True
                    break
                wl = float(wavelengths[step_ind])
                target = None if targets is None else float(targets[step_ind])
                t0 = time.perf_counter()

                # 1. Tune and lock. Leaves the AOM closed.
                lk = exc.lock_point(wl, target)
                _store_lock(rec, run_ind, step_ind, lk)

                # 2. Dark, then the periods. Reload every point: the lock's
                # constant()/reset() replaced the loaded sequence.
                time.sleep(dark_wait_s)
                if _load_sequence(pulsegen, plan) != timing:
                    raise RuntimeError("sequence timing changed between points")
                avg, per_rep, used, failed, vmax, _ = acquire_trace(
                    dig, pulsegen, plan, timing, num_reps, reps_per_chunk,
                    verify_triggers, stop_check=tb.safe_stop)
                rec["chunks_failed"][run_ind, step_ind] = failed

                # 3. Did the power hold?
                if check_power_after:
                    (rec["power_after_w"][run_ind, step_ind],
                     rec["power_after_std_w"][run_ind, step_ind]) = (
                        exc.check_power(wl))

                if avg is None:
                    print(f"  {wl:8.3f} nm | no data ({failed} chunk(s) "
                          "failed)")
                    continue
                st = _point_stats(per_rep)
                for key in STATS:
                    rec[key][run_ind, step_ind] = st[key]
                rec["reps_used"][run_ind, step_ind] = used
                rec["vmax"][run_ind, step_ind] = vmax
                rec["traces"][run_ind, step_ind] = _bin(avg, plan)
                points_done += 1

                if not signal_checked:
                    signal_checked = True
                    _check_signal(st)
                _check_range(vmax, vrange)
                _print_point(points_done, wl, target, lk, st, readout_s,
                             used, failed, time.perf_counter() - t0)
                if do_plot:
                    _update_figure(axes, cax, wavelengths, targets, rec,
                                   readout_s, plan["t_saved_ms"],
                                   plan["windows_ms"], plan["edges_ms"],
                                   (wl, rec["traces"][run_ind, step_ind]))
                if points_done % SAVE_EVERY == 0:
                    _save(file_path, package())

            if not stopped:
                runs_completed = run_ind + 1
            # Incremental save: a crash on run 9 of 10 should not cost 1-8
            _save(file_path, package())
            if stopped:
                break

    finally:
        if dig is not None:
            try:
                dig.abort()
            except Exception:
                pass
            if saved_dig is not None:
                dig.want_rel, dig.timeout_s = saved_dig
        tb.reset_cfm()   # AOM closed, every output low
        try:
            tb.reset_safe_stop()
        except Exception:
            pass
        exc.close()
        raw = None
        if rec is not None and points_done:
            try:
                raw = package()
                _save(file_path, raw, fig)
                _print_final(raw, runs_completed, points_done,
                             time.monotonic() - t_start)
                print(f"Saved data to {file_path}")
            except Exception:
                print("  [final save] failed:")
                print(traceback.format_exc())
    return raw


def _scan_order(num_steps, run_ind, scan_order, rng):
    order = np.arange(num_steps)
    if scan_order == "shuffle":
        rng.shuffle(order)
    elif scan_order == "alternate" and run_ind % 2 == 1:
        order = order[::-1].copy()
    return order


def _new_record(num_runs, num_steps, n_saved):
    """Everything measured, per [run][step]; NaN / None / -1 = not measured."""
    shape = (num_runs, num_steps)
    rec = {k: np.full(shape, np.nan) for k in STATS + (
        "vmax", "power_w", "power_std_w", "power_after_w",
        "power_after_std_w", "plate_angle_deg", "meter_wavelength_nm")}
    rec["lock_moves"] = np.full(shape, -1, dtype=int)
    rec["reps_used"] = np.zeros(shape, dtype=int)
    rec["chunks_failed"] = np.zeros(shape, dtype=int)
    rec["step_order"] = np.full(shape, -1, dtype=int)
    rec["lock_status"] = [[None] * num_steps for _ in range(num_runs)]
    rec["traces"] = np.full((num_runs, num_steps, n_saved), np.nan)
    return rec


def _store_lock(rec, run_ind, step_ind, lk):
    rec["lock_status"][run_ind][step_ind] = lk["status"]
    rec["lock_moves"][run_ind, step_ind] = lk["moves"]
    for key in ("power_w", "power_std_w", "plate_angle_deg",
                "meter_wavelength_nm"):
        rec[key][run_ind, step_ind] = lk[key]


def _print_point(i, wl, target, lk, st, readout_s, used, failed, wall):
    p = lk["power_w"]
    power = f"P {tpl._fmt_w(p)}"
    if target is not None:
        power += f" ({100 * (p - target) / target:+.2f} %, {lk['status']})"
    # late/early only means something when the early step is resolved
    if np.isfinite(st["pl_early_sem"]) and abs(st["pl_early"]) > 3 * st[
            "pl_early_sem"]:
        trend = f" | late/early {st['pl_late'] / st['pl_early']:.3f}"
    else:
        trend = ""
    note = f", {failed} chunk(s) dropped" if failed else ""
    print(f"  [{i:>3d}] {wl:8.3f} nm | {power} | pl "
          f"{_fmt_pm(st['pl'], st['pl_sem'])}, SNR {_snr(st):.0f}, "
          f"collected {_fmt_pm(st['pl'] * readout_s, suffix='*s')}{trend} | "
          f"post-dark {_fmt_pm(st['post_shift'], st['post_shift_sem'])} | "
          f"{used} periods{note}, {wall:.1f} s", flush=True)


def _run_mean(rec_pl, rec_pl_sem):
    """pl averaged over runs, and its standard error: run to run with 2+
    runs, else from the per-period scatter."""
    n = np.sum(np.isfinite(rec_pl), axis=0)
    mean = _nanmean0(rec_pl)
    if np.max(n, initial=0) >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            ste = np.nanstd(rec_pl, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
    else:
        ste = _nanmean0(rec_pl_sem)
    return mean, ste


def _print_final(raw, runs_completed, points_done, elapsed_s):
    mean = np.asarray(raw["pl_mean_v"], dtype=float)
    wl = np.asarray(raw["wavelengths_nm"], dtype=float)
    if np.any(np.isfinite(mean)):
        k_hi, k_lo = int(np.nanargmax(mean)), int(np.nanargmin(mean))
        print(f"Final: pl largest {_fmt_pm(mean[k_hi])} at {wl[k_hi]:.3f} nm,"
              f" smallest {_fmt_pm(mean[k_lo])} at {wl[k_lo]:.3f} nm; "
              f"{points_done} points, {runs_completed} full run(s), "
              f"{elapsed_s / 60:.1f} min")
    else:
        print("Final: no valid points collected.")


def _package(meta, rec, exc, plan, timing, runs_completed, points_done,
             elapsed_s):
    """One flat dict with everything needed to re-analyse offline. Per
    [run][step] unless noted; NaN / None / -1 = not measured."""
    wavelengths = meta["wavelengths"]
    targets = meta["targets"]
    readout_s = plan["readout_ns"] * 1e-9
    pl_mean, pl_ste = _run_mean(rec["pl"], rec["pl_sem"])
    raw = {
        "timestamp": meta["timestamp"],
        "nv_sig": meta["nv_sig"],
        "routine": "confocal_tisapph_ple_pd_dig",
        "seq_file": SEQ_FILE,
        "readout_type": "pd_daq6510_digitize",
        "excitation": "tisapph",
        "wavelengths_nm": wavelengths.tolist(),
        "target_power_w": None if targets is None else targets.tolist(),
        # the meter's reading per W between the PBS and the dichroic
        "leak_ratio": np.atleast_1d(exc.ratio(wavelengths)).tolist(),
        "num_reps": meta["num_reps"],
        "num_runs": meta["num_runs"],
        "runs_completed": int(runs_completed),
        "points_completed": int(points_done),
        "scan_order": meta["scan_order"],
        "step_order": rec["step_order"].tolist(),
        # the windows as used, s
        "readout_s": readout_s,
        "dark_s": plan["dark_ns"] * 1e-9,
        "post_s": plan["post_window_ns"] * 1e-9,
        "skip_s": plan["skip_ns"] * 1e-9,
        # per wavelength, over runs: the PL level, and the PL collected over
        # one readout (V*s; the level times the readout)
        "pl_mean_v": pl_mean.tolist(),
        "pl_ste_v": pl_ste.tolist(),
        "pl_collected_mean_vs": (pl_mean * readout_s).tolist(),
    }
    # Window means and steps, VOLTS on the PD with pd_sign applied
    for key in STATS:
        raw[key + "_v"] = rec[key].tolist()
    raw["pl_collected_vs"] = (rec["pl"] * readout_s).tolist()
    raw["vmax_v"] = rec["vmax"].tolist()
    # Ti:sapph power in W between the PBS and the dichroic, and the lock
    for key in ("power_w", "power_std_w", "power_after_w",
                "power_after_std_w", "plate_angle_deg",
                "meter_wavelength_nm", "lock_moves", "reps_used",
                "chunks_failed"):
        raw[key] = rec[key].tolist()
    raw["lock_status"] = [list(r) for r in rec["lock_status"]]
    raw.update({
        "plate_calibrations": list(exc.calibrations),
        "leak_calibration": exc.leak_record,
        "lock": dict(exc.settings),
        "traces": rec["traces"].tolist(),
        "traces-units": ("volts on the PD, pd_sign applied, nothing "
                         "subtracted, period-averaged, binned to t_ms: "
                         "[run][step][bin]"),
        "t_ms": plan["t_saved_ms"].tolist(),
        "timing": {**{k: int(v) for k, v in timing.items()},
                   "rearm_gap_ns": int(REARM_GAP_NS),
                   "tisapph_delay_ns": int(TISAPPH_DELAY_NS)},
        "daq": {
            "mode": "digitize",
            "srate": int(plan["srate"]),
            "samples_per_burst": int(plan["n_samp"]),
            "edge_guard_ns": int(EDGE_GUARD_NS),
            "mains_hz": plan["mains_hz"],
            "early_frac": EARLY_FRAC,
            "late_frac": LATE_FRAC,
            "windows_idx": {k: None if w is None else [int(w[0]), int(w[1])]
                            for k, w in plan["windows"].items()},
            "windows_ms": plan["windows_ms"],
            "edges_ms": plan["edges_ms"],
            "save_bin": int(plan["save_bin"]),
            "pd_sign": meta["pd_sign"],
            "vrange": meta["vrange"],
            # free-running, everything off, at the start; raw (no pd_sign)
            "pd_dark_raw_v": meta["pd_dark_raw_v"],
            "pd_dark_std_v": meta["pd_dark_std_v"],
        },
        "elapsed_s": float(elapsed_s),
    })
    return raw


def _save(file_path, raw, fig=None):
    """Write the data file (and the figure). A failed save is reported, not
    fatal: the next one catches up."""
    try:
        dm.save_raw_data(raw, file_path)
        if fig is not None:
            dm.save_figure(fig, file_path)
    except Exception:
        print("  [save] failed -- continuing")
        print(traceback.format_exc())


# ---------------------------------------------------------------------------
# live figure
# ---------------------------------------------------------------------------
def _build_figure():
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


def _update_figure(axes, cax, wavelengths, targets, rec, readout_s, t_ms,
                   windows_ms, edges_ms, last=None):
    """Redraw from scratch: the latest averaged trace, pl against
    wavelength, the Ti:sapph power, and every wavelength's trace as a map.
    last = (wavelength_nm, trace) for the first panel, or None."""
    for ax in (*axes.flat, cax):
        ax.cla()
    srt = np.argsort(wavelengths)
    wl = np.asarray(wavelengths)[srt]
    t_ms = np.asarray(t_ms)

    ax = axes[0, 0]
    if last is not None:
        ax.plot(t_ms, np.asarray(last[1]) * 1e3, lw=0.8, color="k")
        _shade(ax, windows_ms, edges_ms)
        ax.set_title(f"{last[0]:.3f} nm, period-averaged")
    ax.set_xlabel("time from Ti:sapph on (ms)")
    ax.set_ylabel("PD (mV)")

    ax = axes[0, 1]
    mean, ste = _run_mean(rec["pl"], rec["pl_sem"])
    pl, err = mean[srt] * 1e3, ste[srt] * 1e3
    ax.errorbar(wl, pl, yerr=np.where(np.isfinite(err), err, 0.0), fmt="o-",
                ms=4, capsize=2, label="readout")
    # ax.plot(wl, _nanmean0(rec["pl_late"])[srt] * 1e3, ".--", lw=0.8,
    #         label=f"last {LATE_FRAC:.0%} of it")
    # off_target = np.array([any(s not in (None, "ok") for s in col)
    #                        for col in zip(*rec["lock_status"])])[srt]
    # if off_target.any():
    #     ax.plot(wl[off_target], pl[off_target], "x", color="red", ms=8,
    #             label="power not on target")
    ax.axhline(0.0, color="gray", lw=0.7, ls="--")
    ax.set_xlabel("Ti:sapph wavelength (nm)")
    ax.set_ylabel("pl = readout - dark (mV)")
    ax.set_title(f"PLE, readout {readout_s * 1e3:.1f} ms, over runs")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(wl, _nanmean0(rec["power_w"])[srt] * 1e3, "o", ms=4,
            label="before the periods")
    if np.any(np.isfinite(rec["power_after_w"])):
        ax.plot(wl, _nanmean0(rec["power_after_w"])[srt] * 1e3, ".",
                label="after")
    if targets is not None:
        ax.plot(wl, np.asarray(targets)[srt] * 1e3, "-", lw=1, label="target")
    ax.set_xlabel("Ti:sapph wavelength (nm)")
    ax.set_ylabel("power before the dichroic (mW)")
    ax.set_title("Ti:sapph power")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    img = _nanmean0(rec["traces"] - rec["dark"][..., None])[srt]
    rows = np.flatnonzero(np.any(np.isfinite(img), axis=1))
    cax.set_visible(rows.size >= 2)
    if rows.size >= 2:
        img_t, t_t = _thin(img[rows], t_ms, 800)
        mesh = ax.pcolormesh(t_t, wl[rows], np.ma.masked_invalid(img_t * 1e3),
                             shading="nearest")
        ax.figure.colorbar(mesh, cax=cax, label="PD - dark (mV)")
        for edge in edges_ms:
            ax.axvline(edge, color="w", lw=0.6, ls="--")
    else:
        ax.text(0.5, 0.5, "the map starts at the 2nd wavelength",
                ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("time from Ti:sapph on (ms)")
    ax.set_ylabel("Ti:sapph wavelength (nm)")
    ax.set_title("traces, dark subtracted")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ax.figure.tight_layout()
    plt.pause(0.01)


# ---------------------------------------------------------------------------
# offline
# ---------------------------------------------------------------------------
def rewindow(raw_data, readout_ms, dark_ms=None):
    """pl re-cut from the saved traces: the mean over readout_ms minus the
    mean over dark_ms, each (start, stop) in ms from the Ti:sapph turning
    on. dark_ms=None uses each point's saved dark window. E.g.
    readout_ms=(1, 21) for a 20 ms readout at the start of the light; times
    the readout length, that is the PL collected over it.

    The saved traces are binned (daq/save_bin), so the spans snap to bins.
    Returns (wavelengths_nm, pl over runs, pl per [run][step]).
    """
    t = np.asarray(raw_data["t_ms"], dtype=float)
    traces = np.asarray(raw_data["traces"], dtype=float)

    def mean_over(span):
        sel = (t >= span[0]) & (t < span[1])
        if not sel.any():
            raise ValueError(f"no saved bin in {span} ms; the trace runs "
                             f"{t[0]:.3f} .. {t[-1]:.3f} ms")
        return traces[..., sel].mean(axis=-1)

    dark = (np.asarray(raw_data["dark_v"], dtype=float) if dark_ms is None
            else mean_over(dark_ms))
    pl = mean_over(readout_ms) - dark
    return np.asarray(raw_data["wavelengths_nm"]), _nanmean0(pl), pl


def subtract_background(raw_nv, raw_bg):
    """The NV's own PL: pl from a sweep on the NV minus pl from the same
    sweep with the spot moved off it (same wavelengths and power target).
    The Ti:sapph leak and PL from everything else in the spot are in both
    and cancel. pl is a level, so the two sweeps may use different readout
    times and numbers of periods.

    Returns (wavelengths_nm, pl_v, pl_err_v); the error is the two standard
    errors in quadrature.
    """
    wl = np.asarray(raw_nv["wavelengths_nm"], dtype=float)
    wl_bg = np.asarray(raw_bg["wavelengths_nm"], dtype=float)
    if wl.shape != wl_bg.shape or not np.allclose(wl, wl_bg):
        raise ValueError("the two sweeps must cover the same wavelengths")
    p_nv = _nanmean0(np.asarray(raw_nv["power_w"], dtype=float))
    p_bg = _nanmean0(np.asarray(raw_bg["power_w"], dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.abs(p_nv / p_bg - 1)
    if np.any(off[np.isfinite(off)] > 0.02):
        print(f"note: the Ti:sapph power differed by up to "
              f"{100 * np.nanmax(off):.1f} % between the two sweeps, and "
              "the leak scales with it")
    pl = (np.asarray(raw_nv["pl_mean_v"], dtype=float)
          - np.asarray(raw_bg["pl_mean_v"], dtype=float))
    err = np.hypot(np.asarray(raw_nv["pl_ste_v"], dtype=float),
                   np.asarray(raw_bg["pl_ste_v"], dtype=float))
    return wl, pl, err


def replot(raw_data):
    """Redraw a saved sweep's figure from its data. The first panel shows
    the wavelength with the largest pl."""
    d = raw_data
    wl = np.asarray(d["wavelengths_nm"], dtype=float)
    targets = (None if d.get("target_power_w") is None
               else np.asarray(d["target_power_w"], dtype=float))
    rec = {k: np.asarray(d[k + "_v"], dtype=float)
           for k in ("pl", "pl_sem", "pl_late", "dark")}
    rec.update({k: np.asarray(d[k], dtype=float)
                for k in ("power_w", "power_after_w", "traces")})
    rec["lock_status"] = d["lock_status"]
    mean = _nanmean0(rec["pl"])
    last = None
    if np.any(np.isfinite(mean)):
        k = int(np.nanargmax(mean))
        last = (wl[k], _nanmean0(rec["traces"][:, k, :]))
    fig, axes, cax = _build_figure()
    _update_figure(axes, cax, wl, targets, rec, d["readout_s"], d["t_ms"],
                   d["daq"]["windows_ms"], d["daq"]["edges_ms"], last)
    return fig


if __name__ == "__main__":
    # Re-plot a saved sweep: put its file stem here.
    file_stem = None
    if file_stem:
        kpl.init_kplotlib()
        data = dm.get_raw_data(file_stem=file_stem, load_npz=True)
        replot(data)
        kpl.show(block=True)