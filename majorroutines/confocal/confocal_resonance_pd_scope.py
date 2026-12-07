# -*- coding: utf-8 -*-
"""
confocal_resonance_pd_scope.py -- CW-ODMR with a photodiode read out by the
Rigol DS1054Z, on the same sequence file as the Keithley routine
(resonance_pd.py). Sibling of confocal_resonance_pd_dig.py.

WIRING
------
  CH1  do_pd_gate, the pulse streamer line that went to the DAQ's EXT TRIG IN
  CH2  photodiode / transimpedance amp output
The laser and MW parts of the sequence are untouched. Only the gate pulse's
width changes (see THE GATE PULSE below).

HOW THE READOUT WORKS
---------------------
Each period of resonance_pd.py has two windows, REF (MW off) then SIG (MW
on), with a rising edge on do_pd_gate at the start of each, exactly as for
the Keithley. What changes is how the edges are used:

  * The scope is armed for ONE acquisition (single sweep, edge trigger on
    CH1), then the streamer plays EXACTLY n periods. The scope triggers on
    the first edge, REF of period 1, and keeps recording through all the
    others into one long record.
  * CH1 is read back with CH2. Every rising edge on CH1 starts a burst, cut
    out of CH2 from the first sample after the edge, so edge k belongs to
    gate k % 2 (0 = REF, 1 = SIG), and every burst re-anchors to its own
    edge: no clock slip, no fold.
  * The record must hold exactly 2n edges, the first at the trigger point,
    spaced as the sequence spaces them. Anything else (scope armed late, an
    extra edge from ringing, the streamer stopping early) discards the
    chunk, so REF and SIG cannot be silently swapped.

From there it is the Keithley routine: REF and SIG are the means over the
window after skip_ns, the rep-averaged bursts are saved, and rewindow() can
re-cut them offline.

THE GATE PULSE
--------------
resonance_pd.py makes a 50 us gate pulse. At 10 kS/s, the rate long records
run at, the scope takes a sample every 100 us, so a 50 us pulse can fall
between two samples and be missing from the CH1 record. The routine
therefore passes a wider pulse through the sequence's existing trig_width
argument: 10 samples wide (1 ms at 10 kS/s), and never under 50 us. The
RISING edges, which are all the trigger and the burst cutting use, do not
move, and resonance_pd.py itself is unchanged. To keep 50 us, pass
trig_width_ns=50_000 together with min_srate=100_000.

SCOPE SETUP
-----------
The routine sets the scope up itself, so it overwrites the front-panel
setup: CH1 and CH2 on, CH3 and CH4 off, probe 1X, DC, 20 MHz limit, edge
trigger on CH1 at TRIG_LEVEL_V, single sweep.

Every arm costs one whole record plus reading it back, however few periods
it holds, so the record is sized to the job (_size_record): the timebase and
memory depth that get num_reps periods per point in the least time, with at
least min_srate samples per second. num_reps=1 gets a ~60 ms record and a
point takes well under a second; num_reps around 150 gets a 6 s record
(MAX_RECORD_S) holding all of them. Larger num_reps make better use of the
time (a 1-period point spends most of it arming and reading back), and
timebase_s / mdepth override the choice.

RESOLUTION: THE CH2 ZOOM
------------------------
The scope is 8-bit. At 1 V/div a few-percent dip on a 1 V level is one or
two ADC steps, so CH2 is zoomed in on the PD level. The routine records one
chunk at a coarse setting (SURVEY_SCALE_V), sets the finest V/div and offset
that hold REF and SIG plus ch2_headroom (a fraction of the signal, for laser
drift and deeper lines elsewhere in the sweep), and repeats at the new
setting until it stops changing. Samples that hit the ADC rail inside a
window are counted and reported as "clipped": if you see that, raise
ch2_headroom. check_readout_windows() returns the setting it picked; pass it
to main() as ch2_scale_v / ch2_offset_v to skip the zoom.

BACKGROUND
----------
Measured automatically, as in the Keithley routine. tb.reset_cfm() at the
start leaves the laser off; a free-running record of CH2 is taken then, at
the coarse setting and again zoomed in on the level found, and that level is
subtracted from every REF and SIG value. It removes the amp offset, PD dark
current and room light. Because the data are taken at a different CH2
setting, the scope's DC offset accuracy (about 1% of the offset) enters the
subtraction: that scales the contrast by a percent or so but does not move
or reshape lines, and sig - ref (diff_v) does not depend on the background
at all. pd_offset_v overrides the measurement.

RUN check_readout_windows() FIRST.

Units: ref/sig are VOLTS above that background, with pd_sign applied.
"""

import math
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np

from utils import tool_belt as tb
from utils import data_manager as dm
from utils import kplotlib as kpl
from utils.constants import VirtualLaserKey
import majorroutines.targeting as targeting

# EDIT THIS IMPORT to wherever pd_scope_reader.py actually lives.
from utils.pd_scope_reader import (
    find_rising_edges,
    get_pd_scope_reader,
    n_clipped,
    screen_span_v,
    vertical_for_range,
)

SEQ_FILE = "resonance_pd.py"

# ---- scope record ---------------------------------------------------------
# The record is sized to the job (_size_record): the timebase and memory
# depth that get num_reps periods per point in the least time, with at least
# DEFAULT_MIN_SRATE samples per second. timebase_s / mdepth override it.
DEFAULT_MIN_SRATE = 10_000
MAX_RECORD_S = 6.0                  # longest record it picks (0.5 s/div)
TIMEBASE_STEPS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
MDEPTHS_2CH = (6_000, 60_000, 600_000, 6_000_000)   # with CH1 + CH2 on
H_DIVS = 12                         # the record is 12 divisions long
# Rough LAN readback speed, only used to choose the record size
TRANSFER_PTS_PER_S = 250_000
# Time per channel read beyond the bytes themselves (SCPI round trips). A
# DS1054Z over LAN took ~0.55 s on the first real run. Each sweep measures
# its own on the first record and sizes the record again with that.
READ_OVERHEAD_S = 0.5
# Allowance for resonance_pd.py's front buffer (laser/MW delays) when the
# period is estimated, before the sequence is loaded
FRONT_EST_NS = 100_000
# Trigger this many divisions in from the left edge of the screen. The bit of
# record before the trigger shows CH1 low before the first edge, which is
# part of proving the scope triggered on REF of period 1.
TRIG_POS_DIV = 0.1

# ---- CH1, the trigger -----------------------------------------------------
TRIG_SCALE_V = 1.0      # V/div
TRIG_OFFSET_V = -1.5    # 1.5 V at the centre of the screen
TRIG_LEVEL_V = 1.5      # between low and high for 3.3 V and 5 V logic

# ---- CH2, the photodiode --------------------------------------------------
# The coarse setting the background and the first zoom survey use: about
# +/-4 V on screen. Raise it if your amp's output goes beyond that.
SURVEY_SCALE_V = 1.0
DEFAULT_HEADROOM = 0.15
MAX_ZOOM_SURVEYS = 3
# Smallest half-range used when zooming in on the background level
DARK_MIN_HALF_V = 0.02

# ---- sequence timing ------------------------------------------------------
# Default skip: past the MW switching transient and the settling of a PD amp
# down to ~1 kHz bandwidth. check_readout_windows() shows what yours needs.
DEFAULT_SKIP_NS = 1_000_000
# Gap between the end of a burst and the next edge, which is also when the MW
# toggles. The scope does not re-arm between edges, so it does not need this
# gap; it stays at the Keithley routine's REARM_GAP_NS so the sequence keeps
# the same layout, and resonance_pd.py's re-arm check stays quiet.
GAP_NS = 1_500_000
SEQ_TRIG_WIDTH_NS = 50_000      # resonance_pd.py's own gate pulse width
TRIG_MIN_SAMPLES = 10           # default gate pulse: this many samples wide

# ---- chunks and checks ----------------------------------------------------
MAX_SAMPLES_PER_BURST = 50_000
MAX_FAILED_CHUNKS = 3           # per point, before the point is skipped
FREQ_SETTLE_S = 0.01
DARK_SETTLE_S = 0.1             # PD amp settling after the laser goes off
EDGE_TOL_NS = 200_000           # edge spacing must match the sequence's
ARM_OVERHEAD_S = 0.3            # arm + LabRAD per chunk, for the estimate

# 14N hyperfine splitting, used by the optional fit.
N14_SPLITTING_MHZ = 2.158


# ---------------------------------------------------------------------------
# scope setup and timing
# ---------------------------------------------------------------------------
def _end_margin_s(dt_s, record_s):
    """Room left after the last burst of an arm: a few samples, plus 200 ppm
    of the record for the scope's and the streamer's clocks disagreeing."""
    return 3.0 * dt_s + 2e-4 * record_s


def _size_record(num_reps, window_ns, skip_ns, mains_hz, min_srate,
                 timebase_s=None, mdepth=None,
                 read_overhead_s=READ_OVERHEAD_S):
    """(s/div, memory depth) for the scope record.

    Every arm costs a whole record plus its readback, however few periods it
    holds. So of the 1-2-5 timebases up to MAX_RECORD_S, this takes the one
    that gets num_reps periods per point in the least total time, each with
    the smallest memory depth that still gives min_srate. A given timebase_s
    and/or mdepth is used as it is.

    The period is estimated here, before the sequence is loaded, and a little
    long on purpose: estimating short could leave the last period of an arm
    hanging off the end of the record and cost a whole extra arm.
    """
    if float(min_srate) <= 0:
        raise ValueError("min_srate must be > 0")
    if window_ns is None:
        window_ns = 1e9 / float(mains_hz)
    dt_max = 1.0 / float(min_srate)
    burst = (float(skip_ns) + float(window_ns)) * 1e-9 + 2 * dt_max
    spacing = burst + GAP_NS * 1e-9
    period = 2 * spacing + FRONT_EST_NS * 1e-9

    def depth_for(scale):
        if mdepth is not None:
            return int(mdepth)
        for m in MDEPTHS_2CH:
            # tolerance: 12 * 0.05 is 0.6000000000000001 in floating point
            if m / (H_DIVS * scale) >= float(min_srate) * (1 - 1e-9):
                return m
        return MDEPTHS_2CH[-1]

    if timebase_s is not None:
        return float(timebase_s), depth_for(float(timebase_s))

    best = None
    for scale in TIMEBASE_STEPS:
        record = H_DIVS * scale
        if record > MAX_RECORD_S + 1e-9:
            break
        m = depth_for(scale)
        dt = record / m
        room = ((H_DIVS - TRIG_POS_DIV) * scale - _end_margin_s(dt, record)
                - (spacing + burst + dt))
        if room < 0:
            continue                # not even one period fits
        n_fit = int(room // period) + 1
        arms = -(-int(num_reps) // n_fit)
        read = float(read_overhead_s) + m / TRANSFER_PTS_PER_S
        t = arms * (record + ARM_OVERHEAD_S + 2.0 * read)
        if best is None or t < best[0]:
            best = (t, scale, m)
    if best is None:
        raise ValueError(
            f"one period (~{period * 1e3:.1f} ms) does not fit in any record "
            f"up to MAX_RECORD_S ({MAX_RECORD_S} s); shorten window_ns")
    return best[1], best[2]


def _setup_sized(reader, num_reps, window_ns, skip_ns, mains_hz, min_srate,
                 timebase_s, mdepth):
    """Size the record, set the scope up, take the first record. Returns
    (config, record), as _setup_scope().

    When the timebase is left to _size_record(), it sizes again with the
    readback time just measured on this scope, and sets up again if that
    picks a different record.
    """
    tb, md = _size_record(num_reps, window_ns, skip_ns, mains_hz, min_srate,
                          timebase_s, mdepth)
    cfg, rec = _setup_scope(reader, tb, md)
    if timebase_s is None and np.isfinite(reader.last_read_s):
        overhead = max(0.0, reader.last_read_s - md / TRANSFER_PTS_PER_S)
        tb2, md2 = _size_record(num_reps, window_ns, skip_ns, mains_hz,
                                min_srate, timebase_s, mdepth,
                                read_overhead_s=overhead)
        if (tb2, md2) != (tb, md):
            cfg, rec = _setup_scope(reader, tb2, md2)
    return cfg, rec


def _setup_scope(reader, timebase_s, mdepth):
    """Configure the scope and take one free-running record, with CH2 at the
    survey setting. Returns (config, record).

    That record fixes the timing everything else is planned from (t0, dt,
    length, straight from the scope), and with the laser off it is also the
    first look at the background.
    """
    cfg = reader.configure(
        timebase_s=float(timebase_s), mdepth=int(mdepth),
        trig_pos_div=TRIG_POS_DIV, trig_scale_v=TRIG_SCALE_V,
        trig_offset_v=TRIG_OFFSET_V, trig_level_v=TRIG_LEVEL_V,
        sig_scale_v=SURVEY_SCALE_V, sig_offset_v=0.0)
    time.sleep(DARK_SETTLE_S)
    rec = reader.forced_record()

    if not rec["t0"] <= 0.0 <= rec["t_end"]:
        raise RuntimeError(
            f"The trigger point is not inside the record (record runs "
            f"{rec['t0']:.4g} s to {rec['t_end']:.4g} s from it). Check "
            "TRIG_POS_DIV and the scope's horizontal position.")
    length = rec["t_end"] - rec["t0"]
    if -rec["t0"] > 0.2 * length:
        print(f"note: {-rec['t0']:.3f} s of the {length:.3f} s record is "
              "before the trigger, and unused. The scope did not take the "
              "horizontal offset asked for; a shorter timebase_s may help.")
    # The scope's own sample-rate report can be stale while it is stopped,
    # so check the record against what memory depth and timebase imply
    if cfg["mdepth"] > 0 and cfg["timebase_s"] > 0:
        want = cfg["mdepth"] / (H_DIVS * cfg["timebase_s"])
        if abs(1.0 / rec["dt"] - want) > 0.01 * want:
            print(f"note: {cfg['mdepth']} points over "
                  f"{H_DIVS * cfg['timebase_s']:.4g} s should be "
                  f"{want:.6g} S/s, but the record's sample interval is "
                  f"{rec['dt'] * 1e6:.4g} us; going by the record.")
    return cfg, rec


def _window_samples(skip_ns, window_ns, dt_ns):
    """(n_skip, n_window) in samples. The window is rounded DOWN so it never
    reaches past the span that was asked for."""
    n_skip = int(round(float(skip_ns) / dt_ns))
    n_win = int(math.floor(float(window_ns) / dt_ns + 1e-9))
    if n_skip < 0:
        raise ValueError("skip_ns must be >= 0")
    if n_win < 2:
        raise ValueError(
            f"a {window_ns} ns window at {dt_ns / 1e3:.4g} us per sample is "
            f"{n_win} sample(s); raise min_srate")
    return n_skip, n_win


def _plan(uwave_ind, laser_power, window_ns, skip_ns, mains_hz, rec,
          trig_width_ns=None):
    """Everything fixed for the whole sweep, including the seq args.
    `rec` is a record from this scope setup: its dt sets the samples."""
    dt_s = float(rec["dt"])
    dt_ns = dt_s * 1e9
    line_cycle = window_ns is None
    if line_cycle:
        window_ns = int(round(1e9 / float(mains_hz)))
    n_skip, n_win = _window_samples(skip_ns, window_ns, dt_ns)
    n_samp = n_skip + n_win
    if n_samp > MAX_SAMPLES_PER_BURST:
        raise ValueError(
            f"one burst would be {n_samp} samples at {1 / dt_s:.4g} S/s; "
            "lower min_srate (or mdepth, if you set it)")
    # Burst length in ns, rounded up so the samples fit inside it
    burst_ns = int(math.ceil(n_samp * dt_ns))

    # Gate pulse: wide enough that CH1 cannot miss it between samples
    if trig_width_ns is None:
        tw = max(SEQ_TRIG_WIDTH_NS,
                 int(math.ceil(TRIG_MIN_SAMPLES * dt_ns / 1000.0)) * 1000)
    else:
        tw = int(trig_width_ns)
        if tw < 3 * dt_ns:
            raise ValueError(
                f"a {tw} ns gate pulse is under 3 samples at "
                f"{dt_ns / 1e3:.4g} us per sample, so CH1 can miss it. "
                "Widen it, or raise min_srate (100_000 suits 50 us).")
    if tw >= burst_ns:
        raise ValueError(
            f"the gate pulse ({tw} ns) must be shorter than the burst "
            f"({burst_ns} ns)")
    # A burst starts up to one sample after its edge, so it can end up to one
    # sample late: that has to stay clear of the MW edge after it.
    if GAP_NS < 2 * dt_ns:
        raise ValueError(
            f"GAP_NS ({GAP_NS} ns) must be at least 2 samples "
            f"({2 * dt_ns:.0f} ns); raise min_srate")

    # resonance_pd.py arguments, as in the Keithley routine: the gate window
    # is the burst, MW settle is 0 (skip_ns does that job), meas_buffer is
    # the gap, the "aperture" is the burst, and the gate pulse is tw.
    seq_args = [
        int(burst_ns),
        int(uwave_ind),
        VirtualLaserKey.SPIN_READOUT,
        laser_power,
        0,
        int(GAP_NS),
        int(burst_ns),
        int(tw),
    ]
    return {
        "dt_s": dt_s,
        "srate": 1.0 / dt_s,
        "window_ns": int(window_ns),
        "skip_ns": int(skip_ns),
        "line_cycle_window": line_cycle,
        "mains_hz": float(mains_hz),
        "n_skip": n_skip,
        "n_win": n_win,
        "n_samp": n_samp,
        "burst_ns": int(burst_ns),
        "spacing_ns": int(burst_ns + GAP_NS),
        "trig_width_ns": int(tw),
        "t0_s": float(rec["t0"]),
        "post_s": float(rec["t_end"]),
        "record_s": float(rec["t_end"] - rec["t0"] + dt_s),
        "seq_args": seq_args,
    }


def _load_sequence(pulsegen, plan):
    """Load resonance_pd.py and return the timing it actually plays."""
    ret = pulsegen.stream_load(SEQ_FILE, tb.encode_seq_args(plan["seq_args"]))
    vals = [int(v) for v in np.atleast_1d(ret)]
    if len(vals) < 4:
        raise RuntimeError(
            f"{SEQ_FILE} returned {vals}; expected [period, spacing, "
            "ref_trig, sig_trig]. Restart the pulse streamer server if the "
            "file was edited.")
    timing = {
        "period_ns": vals[0],
        "spacing_ns": vals[1],
        "ref_trig_ns": vals[2],
        "sig_trig_ns": vals[3],
    }
    if timing["spacing_ns"] != plan["spacing_ns"]:
        raise RuntimeError(
            f"{SEQ_FILE} is playing a trigger spacing of "
            f"{timing['spacing_ns']} ns but the routine planned "
            f"{plan['spacing_ns']} ns. Restart the pulse streamer server if "
            "the file was edited.")
    return timing


def _chunk_reps(plan, timing, num_reps):
    """(periods per arm, the most periods that fit in one record).

    Every arm streams the SAME number of periods, and a point gets at least
    num_reps (10 -> 5 + 5, 11 -> 6 + 6). A pulse streamer server can take
    the repeat count from the first stream_start after a load and replay it
    on later calls; a smaller last arm would then play too many periods and
    fail the edge count every time.
    """
    period_s = timing["period_ns"] * 1e-9
    # REF of period k comes k * period after the trigger. The SIG burst of
    # the last period ends spacing + burst after its REF edge, plus a sample
    # because a burst starts on the first sample after its edge.
    last_s = (timing["spacing_ns"] + plan["burst_ns"]) * 1e-9 + plan["dt_s"]
    room_s = (plan["post_s"] - _end_margin_s(plan["dt_s"], plan["record_s"])
              - last_s)
    if room_s < 0:
        raise ValueError(
            f"one period ({period_s * 1e3:.2f} ms) does not fit after the "
            f"trigger in the {plan['record_s']:.3f} s record; raise "
            "timebase_s")
    n_fit = int(room_s // period_s) + 1
    n_arms = -(-int(num_reps) // n_fit)
    return -(-int(num_reps) // n_arms), n_fit


def _print_plan(plan, timing, reps_per_chunk, num_reps, read_s):
    """Print the plan; return the estimated seconds per frequency point."""
    ms = 1e-6
    src = (f" (1 mains cycle at {plan['mains_hz']:.0f} Hz)"
           if plan["line_cycle_window"] else "")
    dt_ms = plan["dt_s"] * 1e3
    print(f"Window: {plan['n_win'] * dt_ms:.3f} ms averaged{src}, after a "
          f"{plan['n_skip'] * dt_ms:.3f} ms skip")
    print(f"Timing: burst {plan['burst_ns'] * ms:.3f} ms, trigger spacing "
          f"{timing['spacing_ns'] * ms:.3f} ms, period "
          f"{timing['period_ns'] * ms:.3f} ms, gate pulse "
          f"{plan['trig_width_ns'] * ms:.3f} ms")
    print(f"Scope: {plan['record_s']:.3f} s record, "
          f"{-plan['t0_s'] * 1e3:.1f} ms of it before the trigger; "
          f"{plan['srate'] / 1e3:.4g} kS/s ({dt_ms * 1e3:.4g} us per "
          f"sample), {plan['n_samp']} samples per burst")
    n_arms = -(-int(num_reps) // int(reps_per_chunk))
    # Two channels are read per arm; read_s was measured on one
    read_s = read_s if np.isfinite(read_s) else 1.0
    per_point = n_arms * (plan["record_s"] + 2.0 * read_s + ARM_OVERHEAD_S)
    print(f"Chunks: {reps_per_chunk} periods per arm, {n_arms} arm(s) per "
          f"point ({n_arms * reps_per_chunk} periods), ~{per_point:.1f} s "
          "per point")
    return per_point


# ---------------------------------------------------------------------------
# background and CH2 zoom
# ---------------------------------------------------------------------------
def _fine_dark(reader, rec0):
    """(mean, per-sample std, V/div, offset) of CH2 in RAW volts, and the
    setting they were read at, from rec0 (a free-running
    record at the survey setting) refined by a second record zoomed in on
    the level it found. One ADC step at the survey setting is tens of mV,
    too coarse for a background to subtract."""
    v = rec0["sig"]
    if n_clipped(v, rec0):
        raise RuntimeError(
            f"CH2 is off scale at {SURVEY_SCALE_V} V/div in the background "
            "record. Raise SURVEY_SCALE_V.")
    mean, std = float(v.mean()), float(v.std(ddof=1))
    setting = (SURVEY_SCALE_V, 0.0)
    half = max(6.0 * std, 3.0 * rec0["step_v"], DARK_MIN_HALF_V)
    scale, offset = vertical_for_range(mean - half, mean + half)
    if scale < SURVEY_SCALE_V:
        scale, offset = reader.set_sig_vertical(scale, offset)
        rec = reader.forced_record()
        if n_clipped(rec["sig"], rec) == 0:
            mean = float(rec["sig"].mean())
            std = float(rec["sig"].std(ddof=1))
            setting = (scale, offset)
        reader.set_sig_vertical(SURVEY_SCALE_V, 0.0)
    return mean, std, setting[0], setting[1]


def _background(reader, rec0, pd_offset_v):
    """(offset_v, dark_std_v, source, (V/div, offset) it was read at, or
    None if given).

    Unless pd_offset_v is given, measures CH2 with the laser off. Call it
    after tb.reset_cfm() and before anything is streamed, while the laser is
    still off. rec0 is the record _setup_scope() took.
    """
    if pd_offset_v is not None:
        print(f"Background: {float(pd_offset_v):.6g} V (given)")
        return float(pd_offset_v), float("nan"), "given", None
    mean, std, scale, offset = _fine_dark(reader, rec0)
    print(f"Background: {mean:.6g} V, measured with the laser off "
          f"({std * 1e3:.3f} mV rms per sample)")
    return mean, std, "auto_dark", (scale, offset)


def _offset_tol_v(scale_v, offset_v):
    """How far off the scope's DC reading can be at one CH2 setting: its DC
    offset accuracy, 0.1 div + 2 mV + 1% of the offset."""
    return 0.1 * float(scale_v) + 0.002 + 0.01 * abs(float(offset_v))


def _light_tol_v(dark_setting, zoom):
    """Two readings of the same level, one at the background's CH2 setting
    and one at the data's, can differ by up to this much."""
    if dark_setting is None:
        return 0.0
    return (_offset_tol_v(*dark_setting)
            + _offset_tol_v(zoom["scale_v"], zoom["offset_v"]))


def _check_light(ref_v, dark_std_v, setting_tol_v=0.0):
    """Say so if REF is not clearly above the laser-off level.

    The background and the data are read at different CH2 settings, and the
    scope can read one level up to setting_tol_v differently on the two
    (_light_tol_v). A REF closer than that to the background means "no
    light", not "backwards".
    """
    if not np.isfinite(dark_std_v):
        return
    tol = 3.0 * dark_std_v + float(setting_tol_v)
    if ref_v < -tol:
        print(f"note: REF is {-ref_v * 1e3:.3f} mV BELOW the laser-off "
              f"level, more than the {tol * 1e3:.1f} mV the scope's settings "
              "and noise account for, so pd_sign is probably backwards for "
              "your amp: flip it.")
    elif ref_v < tol:
        print(f"note: REF is {ref_v * 1e3:+.3f} mV from the laser-off level, "
              f"inside the {tol * 1e3:.1f} mV the scope's settings and noise "
              "account for: hardly any light reaches the PD. Expected if the "
              "collection path is blocked (read sig - ref then, not "
              "sig/ref). Otherwise check that the PD output reaches CH2 and "
              "the laser reaches the sample, or that the laser was really "
              "off for the background (else pass pd_offset_v).")


def _survey(reader, pulsegen, plan, timing, reps, verify_triggers):
    """One chunk at the current CH2 setting, in RAW volts. Returns the REF
    and SIG levels, per-sample noise, ADC step and clipped-sample count."""
    saved = (reader.offset_v, reader.pd_sign)
    reader.offset_v, reader.pd_sign = 0.0, 1.0
    try:
        avg, per_rep, _, _, diag = acquire_point(
            reader, pulsegen, plan, timing, reps, reps, plan["n_skip"],
            plan["n_samp"], verify_triggers)
    finally:
        reader.offset_v, reader.pd_sign = saved
    if avg is None:
        raise RuntimeError(
            "The CH2 survey got no usable chunk; why is printed above for "
            "each one. 'no pulses on CH1' or a scope timeout means do_pd_gate "
            "is not reaching CH1, or its pulses do not cross TRIG_LEVEL_V.")
    return {
        "ref_v": float(per_rep[:, 0].mean()),
        "sig_v": float(per_rep[:, 1].mean()),
        "noise_v": float(diag["win_std"]),
        "step_v": float(diag["step_v"]),
        "clipped": int(diag["clipped"]),
    }


def _zoom_ch2(reader, pulsegen, plan, timing, reps, dark_v, headroom,
              verify_triggers):
    """Survey CH2 and zoom in, repeating at the new setting until the V/div
    stops shrinking. The sequence must be loaded and the MW set up."""
    scale, offset = reader.set_sig_vertical(SURVEY_SCALE_V, 0.0)
    surveys = []
    good = None     # last setting a survey ran at without clipping
    for k in range(MAX_ZOOM_SURVEYS):
        lv = _survey(reader, pulsegen, plan, timing, reps, verify_triggers)
        lv.update(scale_v=scale, offset_v=offset)
        surveys.append(lv)
        print(f"  CH2 survey at {scale * 1e3:g} mV/div: REF "
              f"{lv['ref_v']:+.5f} V, SIG {lv['sig_v']:+.5f} V, noise "
              f"{lv['noise_v'] * 1e3:.3f} mV rms, step "
              f"{lv['step_v'] * 1e3:.3f} mV")
        if lv["clipped"]:
            if good is None:
                raise RuntimeError(
                    f"CH2 clips at the survey setting ({SURVEY_SCALE_V} "
                    "V/div): the PD output is beyond what it shows. Raise "
                    "SURVEY_SCALE_V.")
            # The last zoom was too tight: back to the one before it
            scale, offset = reader.set_sig_vertical(*good)
            print(f"  clipped there: back to {scale * 1e3:g} mV/div")
            break
        good = (scale, offset)

        signal = abs(lv["ref_v"] - dark_v)
        half = float(headroom) * signal + 5.0 * lv["noise_v"] + lv["step_v"]
        new_scale, new_offset = vertical_for_range(
            min(lv["ref_v"], lv["sig_v"]) - half,
            max(lv["ref_v"], lv["sig_v"]) + half)
        finer = new_scale < scale
        if finer and k == MAX_ZOOM_SURVEYS - 1:
            break           # no survey left to check a finer one: keep this
        scale, offset = reader.set_sig_vertical(new_scale, new_offset)
        if not finer:
            break           # same V/div, re-centred, or coarser: done

    lo, hi = screen_span_v(scale, offset)
    print(f"CH2: {scale * 1e3:g} mV/div, offset {offset:+.4f} V -> "
          f"{lo:+.4f} to {hi:+.4f} V on screen")
    if scale >= 0.5 and abs(offset) > 2.0:
        print("  (the offset limit stops the zoom here: below 500 mV/div the "
              "scope's offset only reaches +/-2 V)")
    return {"scale_v": float(scale), "offset_v": float(offset),
            "source": "auto", "surveys": surveys}


def _set_ch2(reader, pulsegen, plan, timing, reps, dark_v, headroom,
             scale_v, offset_v, verify_triggers):
    """Given CH2 setting, or the auto zoom."""
    if scale_v is None:
        return _zoom_ch2(reader, pulsegen, plan, timing, reps, dark_v,
                         headroom, verify_triggers)
    scale, offset = reader.set_sig_vertical(float(scale_v), float(offset_v))
    lo, hi = screen_span_v(scale, offset)
    print(f"CH2: {scale * 1e3:g} mV/div, offset {offset:+.4f} V (given) -> "
          f"{lo:+.4f} to {hi:+.4f} V on screen")
    return {"scale_v": float(scale), "offset_v": float(offset),
            "source": "given", "surveys": []}


def _quantization_note(noise_steps, scale_v, offset_v):
    """A warning if the noise is too small to smooth over the ADC steps,
    else None. With less than about half a step of noise, window means stick
    to the steps instead of averaging between them: REF and SIG pick up
    different biases, and the contrast can come out a few percent off."""
    if not noise_steps < 0.5:
        return None
    msg = (f"note: the noise is {noise_steps:.2f} ADC steps per sample, too "
           "little to smooth over the steps, so window means can stick to "
           "them and bias the contrast.")
    if scale_v >= 0.5 and abs(offset_v) > 2.0:
        msg += (f" CH2 cannot zoom further: below 500 mV/div the scope's "
                f"offset only reaches +/-2 V, and the PD sits at about "
                f"{-offset_v:.2f} V. Bring the PD output under about 2 V "
                "(lower amp gain or a divider) for finer steps.")
    else:
        msg += (" A finer CH2 setting gives smaller steps: lower "
                "ch2_headroom, or pass ch2_scale_v / ch2_offset_v.")
    return msg


# ---------------------------------------------------------------------------
# acquisition
# ---------------------------------------------------------------------------
def _slice_bursts(rec, n, plan, timing, reader, verify_triggers):
    """Cut the 2n bursts out of one record.

    Returns (bursts, None, diag) on success, with bursts (2n, n_samp) in
    signal units (offset and sign applied), or (None, reason, None).
    """
    n_trig = 2 * n
    n_samp, i0, i1 = plan["n_samp"], plan["n_skip"], plan["n_samp"]
    dt = rec["dt"]

    edges = find_rising_edges(rec["trig"])
    if edges is None:
        return None, "no pulses on CH1 in the record", None
    if edges.size != n_trig:
        why = ("too few: the scope triggered late or the streamer stopped "
               "early" if edges.size < n_trig else
               "too many: ringing or glitches on the gate line")
        return None, (f"{edges.size} rising edges on CH1, expected {n_trig} "
                      f"({why})"), None

    # The first edge has to be the one the scope triggered on. If the scope
    # was not ready in time for REF of period 1, it triggers on SIG, and REF
    # sits before the trigger point: the edge count alone can still match.
    t_first = rec["t0"] + edges[0] * dt
    if abs(t_first) > 3 * dt + 5e-6:
        missed_ref = (abs(t_first + timing["spacing_ns"] * 1e-9)
                      <= max(EDGE_TOL_NS * 1e-9, 3 * dt))
        why = ("the scope missed REF of period 1 and triggered on SIG: it "
               "was not ready in time (raise ARM_MARGIN_S in the scope "
               "server if this keeps happening)" if missed_ref else
               "so it is not the edge the scope triggered on")
        return None, (f"the first edge is {t_first * 1e3:+.3f} ms from the "
                      f"trigger point; {why}"), None

    if verify_triggers:
        # Edge k+1 follows edge k by `spacing` when k is even (REF -> SIG)
        # and by `period - spacing` when k is odd (SIG -> next REF)
        gaps_ns = np.diff(edges) * dt * 1e9
        want = np.where(np.arange(gaps_ns.size) % 2 == 0,
                        timing["spacing_ns"],
                        timing["period_ns"] - timing["spacing_ns"])
        tol = max(EDGE_TOL_NS, 3 * dt * 1e9)
        bad = np.flatnonzero(np.abs(gaps_ns - want) > tol)
        if bad.size:
            k = int(bad[0])
            return None, (f"edges {k} and {k + 1} are {gaps_ns[k] / 1e6:.3f} "
                          f"ms apart, expected {want[k] / 1e6:.3f} ms"), None

    if edges[-1] + n_samp > rec["sig"].size:
        return None, "the record ends before the last burst does", None

    idx = edges[:, None] + np.arange(n_samp)[None, :]
    raw = rec["sig"][idx]                       # (2n, n_samp), RAW volts
    win = raw[:, i0:i1]
    diag = {
        "clipped": n_clipped(win, rec),
        # per-sample scatter about each window's own mean
        "win_std": float(np.sqrt(np.mean(np.var(win, axis=1, ddof=1)))),
        "step_v": rec["step_v"],
    }
    return reader.to_signal(raw), None, diag


def acquire_point(reader, pulsegen, plan, timing, num_reps, reps_per_chunk,
                  i0, i1, verify_triggers=True):
    """Average the REF and SIG bursts over at least num_reps periods: every
    arm streams reps_per_chunk periods (see _chunk_reps()).

    Returns (avg, per_rep, reps_used, chunks_failed, diag):
      avg      (2, n_samp) rep-averaged bursts; row 0 REF, row 1 SIG
      per_rep  (reps_used, 2) window mean of every REF and SIG burst
      diag     clipped (samples on an ADC rail inside the windows), win_std
               (per-sample noise, V), step_v (V per ADC step), last_record
    avg and per_rep are None if no chunk succeeded.
    """
    n_samp = plan["n_samp"]
    acc = np.zeros((2, n_samp))
    per_rep = []
    done = failed = clipped = 0
    stds = []
    step_v = float("nan")
    last_rec = None
    timeout_s = plan["post_s"] + 10.0
    while done < num_reps:
        n = int(reps_per_chunk)     # same every arm: see _chunk_reps()
        bursts = None
        try:
            # Arm, then stream EXACTLY n periods: the record then has to
            # hold exactly 2n edges, which is what the check relies on
            rec = reader.capture(lambda: pulsegen.stream_start(n),
                                 timeout_s=timeout_s)
        except Exception as exc:
            problem = ("scope: " + str(exc).strip().splitlines()[-1]
                       if str(exc).strip() else repr(exc))
        else:
            bursts, problem, d = _slice_bursts(rec, n, plan, timing, reader,
                                               verify_triggers)
        if problem:
            failed += 1
            print(f"    {problem} at rep {done}/{num_reps}; chunk discarded")
            if failed >= MAX_FAILED_CHUNKS:
                break
            continue

        b = bursts.reshape(n, 2, n_samp)
        acc += b.sum(axis=0)
        per_rep.append(b[:, :, i0:i1].mean(axis=2))
        done += n
        clipped += d["clipped"]
        stds.append(d["win_std"])
        step_v = d["step_v"]
        last_rec = rec

    diag = {
        "clipped": int(clipped),
        "win_std": float(np.mean(stds)) if stds else float("nan"),
        "step_v": float(step_v),
        "last_record": last_rec,
    }
    if done == 0:
        return None, None, 0, failed, diag
    return acc / done, np.concatenate(per_rep, axis=0), done, failed, diag


def _point_stats(per_rep):
    """Means, per-rep scatter and standard errors from (reps, 2) means."""
    ref_k, sig_k = per_rep[:, 0], per_rep[:, 1]
    n = per_rep.shape[0]
    ddof = 1 if n > 1 else 0
    ref, sig = float(ref_k.mean()), float(sig_k.mean())
    # Per-rep ratios keep the REF/SIG correlation (laser noise common to
    # both windows cancels), which propagating two separate stds would not
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_k = sig_k / ref_k
    norm_sem = (float(np.std(ratio_k, ddof=ddof) / np.sqrt(n))
                if np.all(np.isfinite(ratio_k)) else float("nan"))
    return {
        "ref": ref,
        "sig": sig,
        "ref_std": float(ref_k.std(ddof=ddof)),
        "sig_std": float(sig_k.std(ddof=ddof)),
        "diff": sig - ref,
        "diff_sem": float((sig_k - ref_k).std(ddof=ddof) / np.sqrt(n)),
        "norm": sig / ref if ref != 0 else float("nan"),
        "norm_sem": norm_sem,
    }


def _nanmean0(a):
    """nanmean over axis 0 that stays quiet about all-NaN columns."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(a, axis=0)


# ---------------------------------------------------------------------------
# calibration -- RUN THIS FIRST
# ---------------------------------------------------------------------------
def check_readout_windows(
    freq_ghz,
    num_reps=200,
    uwave_ind=0,
    *,
    uwave_power_dbm=7,
    laser_power=None,
    rf_on=True,
    pd_offset_v=None,
    pd_sign=1.0,
    window_ns=None,
    skip_ns=DEFAULT_SKIP_NS,
    mains_hz=60.0,
    timebase_s=None,
    mdepth=None,
    min_srate=DEFAULT_MIN_SRATE,
    ch2_scale_v=None,
    ch2_offset_v=None,
    ch2_headroom=DEFAULT_HEADROOM,
    trig_width_ns=None,
    verify_triggers=True,
    do_plot=True,
):
    """Capture at one frequency and plot the rep-averaged REF and SIG bursts,
    SIG - REF, and the start of the last raw record (CH1 and CH2), against
    time, skip and window shaded.

    On resonance with light you want two flat traces with SIG below REF.
    With the collection path blocked, look at SIG - REF: it does not depend
    on pd_offset_v, and its shape tells a switching transient (a spike that
    dies away inside the skip) from a steady offset (flat from the first
    sample). Set skip_ns just past whatever transient you see.

    rf_on=False leaves the sig gen's RF off while the sequence still toggles
    the MW gate line, separating coupling from the gate signal itself from
    coupling from the microwaves.

    The background and the CH2 zoom are done as in main(). The returned
    dict has the CH2 setting as ch2_scale_v / ch2_offset_v: pass those to
    main() to skip the zoom.
    """
    tb.reset_cfm()
    kpl.init_kplotlib()
    if (ch2_scale_v is None) != (ch2_offset_v is None):
        raise ValueError("give ch2_scale_v and ch2_offset_v together, or "
                         "neither")

    pulsegen = tb.get_server_pulse_streamer()
    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    reader = get_pd_scope_reader(pd_sign=float(pd_sign), offset_v=0.0)

    # Laser still off here: nothing has been streamed since reset_cfm()
    scope_cfg, rec0 = _setup_sized(reader, num_reps, window_ns, skip_ns,
                                   mains_hz, min_srate, timebase_s, mdepth)
    plan = _plan(uwave_ind, laser_power, window_ns, skip_ns, mains_hz, rec0,
                 trig_width_ns)
    i0, i1 = plan["n_skip"], plan["n_samp"]
    offset, dark_std, offset_src, dark_setting = _background(
        reader, rec0, pd_offset_v)

    try:
        timing = _load_sequence(pulsegen, plan)
        reps_per_chunk, _ = _chunk_reps(plan, timing, int(num_reps))
        _print_plan(plan, timing, reps_per_chunk, num_reps,
                    reader.last_read_s)

        if uwave_power_dbm is not None:
            sig_gen.set_amp(float(uwave_power_dbm))
        sig_gen.set_freq(float(freq_ghz))
        if rf_on:
            sig_gen.uwave_on()
        else:
            sig_gen.uwave_off()
            print("RF output OFF: the MW gate line still toggles")
        time.sleep(FREQ_SETTLE_S)

        zoom = _set_ch2(reader, pulsegen, plan, timing, reps_per_chunk, offset,
                        ch2_headroom, ch2_scale_v, ch2_offset_v,
                        verify_triggers)
        reader.offset_v = offset
        avg, per_rep, used, failed, diag = acquire_point(
            reader, pulsegen, plan, timing, int(num_reps), reps_per_chunk,
            i0, i1, verify_triggers)
    finally:
        reader.abort()
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        tb.reset_cfm()

    if avg is None:
        print(f"No data captured: {failed} chunk(s) failed, for the reasons "
              "printed above. 'no pulses on CH1' or a scope timeout means "
              "do_pd_gate is not reaching CH1.")
        return None

    st = _point_stats(per_rep)
    _check_light(st["ref"], dark_std, _light_tol_v(dark_setting, zoom))
    d = avg[1] - avg[0]
    n_early = max(1, (i1 - i0) // 10)
    n_late = max(1, (i1 - i0) // 2)
    dt_ms = plan["dt_s"] * 1e3
    noise_steps = diag["win_std"] / diag["step_v"]

    print(f"\n  reps averaged : {used} ({failed} chunk(s) discarded)")
    print(f"  REF           : {st['ref']:.6g} V  (per-rep std "
          f"{st['ref_std'] * 1e6:.1f} uV)")
    print(f"  SIG           : {st['sig']:.6g} V  (per-rep std "
          f"{st['sig_std'] * 1e6:.1f} uV)")
    print(f"  SIG - REF     : {st['diff'] * 1e6:+.2f} +/- "
          f"{st['diff_sem'] * 1e6:.2f} uV over the window")
    print(f"    in the skip : {d[:i0].mean() * 1e6:+.2f} uV" if i0 else
          "    (no skip)")
    print(f"    first {n_early * dt_ms:.3f} ms of window: "
          f"{d[i0:i0 + n_early].mean() * 1e6:+.2f} uV; last "
          f"{n_late * dt_ms:.3f} ms: {d[i1 - n_late:i1].mean() * 1e6:+.2f} uV")
    if st["ref"] != 0:
        print(f"  sig/ref       : {st['norm']:.6f} +/- {st['norm_sem']:.6f} "
              f"(contrast {(1 - st['norm']) * 100:+.3f} %)")
    print(f"  CH2           : {zoom['scale_v'] * 1e3:g} mV/div, "
          f"{diag['step_v'] * 1e3:.3f} mV per ADC step, noise "
          f"{diag['win_std'] * 1e3:.3f} mV rms per sample "
          f"({noise_steps:.2f} steps)")
    if diag["clipped"]:
        print(f"  ** {diag['clipped']} window samples sat on an ADC rail: "
              "CH2 is zoomed in too far. Raise ch2_headroom.")
    note = _quantization_note(noise_steps, zoom["scale_v"], zoom["offset_v"])
    if note:
        print("  " + note)

    if do_plot:
        fig = plt.figure(figsize=(9, 9))
        ax0 = fig.add_subplot(3, 1, 1)
        ax1 = fig.add_subplot(3, 1, 2, sharex=ax0)
        ax2 = fig.add_subplot(3, 1, 3)
        t_ms = np.arange(plan["n_samp"]) * dt_ms
        ax0.plot(t_ms, avg[0] * 1e3, lw=1, label="REF (MW off)")
        ax0.plot(t_ms, avg[1] * 1e3, lw=1, label="SIG (MW on)")
        ax0.set_ylabel("photodiode (mV)")
        ax1.plot(t_ms, d * 1e6, lw=1, color="k")
        ax1.axhline(0.0, color="gray", lw=0.7, ls="--")
        ax1.set_ylabel("SIG - REF (uV)")
        ax1.set_xlabel("time after trigger edge (ms)")
        for ax in (ax0, ax1):
            if i0:
                ax.axvspan(0, i0 * dt_ms, color="gray", alpha=0.12,
                           label="skip" if ax is ax0 else None)
            ax.axvspan(i0 * dt_ms, i1 * dt_ms, color="tab:green", alpha=0.08,
                       label="averaging window" if ax is ax0 else None)
        ax0.legend(fontsize=8)
        title = f"{freq_ghz:.4f} GHz, {used} reps"
        if not rf_on:
            title += ", RF OFF"
        if st["ref"] != 0:
            title += f", contrast {(1 - st['norm']) * 100:.3f} %"
        ax0.set_title(title)

        # The start of the last raw record, to check wiring and timing
        rec = diag["last_record"]
        if rec is not None:
            t_rec = rec["t0"] + np.arange(rec["n"]) * rec["dt"]
            show = t_rec <= 2.2 * timing["period_ns"] * 1e-9
            ax2.plot(t_rec[show] * 1e3, rec["trig"][show], lw=0.8,
                     color="gray", label="CH1 gate (V)")
            ax2.set_ylabel("CH1 (V)")
            ax2.set_xlabel("time from the trigger (ms)")
            ax2b = ax2.twinx()
            ax2b.plot(t_rec[show] * 1e3, reader.to_signal(rec["sig"][show])
                      * 1e3, lw=0.8, color="tab:blue")
            ax2b.set_ylabel("CH2, above background (mV)", color="tab:blue")
            edges = find_rising_edges(rec["trig"])
            for j, e in enumerate(edges if edges is not None else []):
                t_e = (rec["t0"] + e * rec["dt"]) * 1e3
                if t_e > t_rec[show][-1] * 1e3:
                    break
                ax2.axvspan(t_e + i0 * dt_ms, t_e + i1 * dt_ms,
                            color="tab:orange" if j % 2 else "tab:green",
                            alpha=0.12)
            ax2.set_title("raw record: REF windows green, SIG orange",
                          fontsize=9)
        plt.tight_layout()
        plt.show(block=True)

    return {"avg": avg, "per_rep": per_rep, "plan": plan, "timing": timing,
            "scope": scope_cfg, "ch2_scale_v": zoom["scale_v"],
            "ch2_offset_v": zoom["offset_v"], "clipped": diag["clipped"],
            **st}


# ---------------------------------------------------------------------------
# main sweep
# ---------------------------------------------------------------------------
def main(
    nv_sig,
    freq_center_ghz,
    freq_span_mhz,
    num_steps,
    num_reps,              # periods per point per run; 1 period = REF + SIG
    num_runs,
    uwave_ind,
    *,                     # everything below is keyword-only
    uwave_power_dbm=7,     # None = the sig gen's power from the config
    laser_power=None,      # analog-modulated laser only; None = digital
    pd_offset_v=None,      # None = measured with the laser off at start
    pd_sign=1.0,           # -1 for an inverting PD amp
    window_ns=None,        # averaged span per window; None = 1 mains cycle
    skip_ns=DEFAULT_SKIP_NS,  # recorded but not averaged, after each edge
    mains_hz=60.0,         # only used for the default window
    timebase_s=None,       # scope s/div (record = 12 div); None = sized
    mdepth=None,           # points per channel: 6k/60k/600k/6M; None = sized
    min_srate=DEFAULT_MIN_SRATE,  # lowest scope sample rate the sizing picks
    ch2_scale_v=None,      # CH2 V/div; None = auto zoom (needs offset too)
    ch2_offset_v=None,     # CH2 offset, with ch2_scale_v
    ch2_headroom=DEFAULT_HEADROOM,  # zoom room, as a fraction of the signal
    trig_width_ns=None,    # gate pulse; None = 10 samples, at least 50 us
    optimize_between_runs=False,
    shuffle=True,
    do_plot=True,
    do_fit=False,
    verify_triggers=True,  # check edge spacing (count is always checked)
    save_bursts=True,      # keep averaged traces for rewindow()
):
    """CW-ODMR sweep with the DS1054Z. num_reps is periods per (run,
    frequency).

    For the timing of confocal_resonance_pd.py (NPLC 0.6, settle 0) pass
    window_ns=10_000_000, skip_ns=0.
    """
    tb.reset_cfm()
    kpl.init_kplotlib()

    if int(num_reps) < 1:
        raise ValueError("num_reps must be >= 1")
    if (ch2_scale_v is None) != (ch2_offset_v is None):
        raise ValueError("give ch2_scale_v and ch2_offset_v together, or "
                         "neither")

    pulsegen = tb.get_server_pulse_streamer()
    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    if uwave_power_dbm is None:
        uwave_power_dbm = tb.get_virtual_sig_gen_dict(
            int(uwave_ind)).get("uwave_power", None)
    reader = get_pd_scope_reader(pd_sign=float(pd_sign), offset_v=0.0)

    # Laser still off here: nothing has been streamed since reset_cfm()
    scope_cfg, rec0 = _setup_sized(reader, num_reps, window_ns, skip_ns,
                                   mains_hz, min_srate, timebase_s, mdepth)
    plan = _plan(uwave_ind, laser_power, window_ns, skip_ns, mains_hz, rec0,
                 trig_width_ns)
    n_samp, i0, i1 = plan["n_samp"], plan["n_skip"], plan["n_samp"]
    offset, dark_std, offset_src, dark_setting = _background(
        reader, rec0, pd_offset_v)

    # First load up front so a bad argument fails before anything is on
    timing = _load_sequence(pulsegen, plan)
    reps_per_chunk, _ = _chunk_reps(plan, timing, int(num_reps))
    per_point_s = _print_plan(plan, timing, reps_per_chunk, num_reps,
                              reader.last_read_s)
    print(f"Estimated time: {num_runs * num_steps * per_point_s / 60:.1f} "
          "min (excl. setup and drift compensation)")

    span_ghz = freq_span_mhz * 1e-3
    freqs_ghz = np.linspace(freq_center_ghz - span_ghz / 2,
                            freq_center_ghz + span_ghz / 2, num_steps)

    shape = (num_runs, num_steps)
    arrays = {k: np.full(shape, np.nan) for k in (
        "ref", "sig", "ref_std", "sig_std", "diff_sem", "norm_sem")}
    reps_used = np.zeros(shape, dtype=int)
    chunks_failed = np.zeros(shape, dtype=int)
    clipped = np.zeros(shape, dtype=int)
    freq_order = np.tile(np.arange(num_steps), (num_runs, 1))
    bursts = (np.full((num_runs, num_steps, 2, n_samp), np.nan)
              if save_bursts else None)

    timestamp = dm.get_time_stamp()
    file_path = dm.get_file_path(__file__, timestamp,
                                 getattr(nv_sig, "name", "nv"))

    fig = ax = line_norm = None
    if do_plot:
        fig, ax = plt.subplots()
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("Normalized signal")
        ax.set_title("Confocal ESR")
        (line_norm,) = ax.plot([], [], "o-")

    zoom = {"scale_v": float("nan"), "offset_v": float("nan"),
            "source": "none", "surveys": []}
    save_args = dict(
        file_path=file_path, timestamp=timestamp, nv_sig=nv_sig,
        freqs_ghz=freqs_ghz, num_reps=num_reps, num_runs=num_runs,
        uwave_ind=uwave_ind, uwave_power_dbm=uwave_power_dbm,
        laser_power=laser_power, plan=plan, timing=timing, arrays=arrays,
        reps_used=reps_used, chunks_failed=chunks_failed, clipped=clipped,
        freq_order=freq_order, bursts=bursts, offset=offset,
        offset_src=offset_src, dark_std=dark_std, pd_sign=pd_sign,
        scope_cfg=scope_cfg, zoom=zoom,
    )

    tb.init_safe_stop()
    runs_completed = 0
    light_checked = False
    t_start = time.monotonic()

    # Everything below is inside try/finally so a mid-sweep exception still
    # leaves the hardware safe, and what was collected is still saved.
    try:
        # CH2 zoom: the laser comes on here, MW at the centre frequency
        if uwave_power_dbm is not None:
            sig_gen.set_amp(float(uwave_power_dbm))
        sig_gen.set_freq(float(freq_center_ghz))
        sig_gen.uwave_on()
        time.sleep(FREQ_SETTLE_S)
        zoom.update(_set_ch2(reader, pulsegen, plan, timing, reps_per_chunk,
                             offset,
                             ch2_headroom, ch2_scale_v, ch2_offset_v,
                             verify_triggers))
        reader.offset_v = offset
        light_tol = _light_tol_v(dark_setting, zoom)

        for run_ind in range(num_runs):
            if tb.safe_stop():
                break
            print(f"Run {run_ind + 1}/{num_runs}")

            # Before each run, so every run (the first too) starts on the NV
            if optimize_between_runs:
                targeting.compensate_for_drift(nv_sig)
            # Reload every run: drift compensation loads its own sequence
            if _load_sequence(pulsegen, plan) != timing:
                raise RuntimeError("sequence timing changed between runs")

            if uwave_power_dbm is not None:
                sig_gen.set_amp(float(uwave_power_dbm))
            sig_gen.set_freq(float(freq_center_ghz))
            sig_gen.uwave_on()

            order = np.arange(num_steps)
            if shuffle:
                np.random.shuffle(order)
            freq_order[run_ind] = order

            for step_ind in order:
                if tb.safe_stop():
                    break
                f = float(freqs_ghz[step_ind])
                sig_gen.set_freq(f)
                time.sleep(FREQ_SETTLE_S)

                t0 = time.perf_counter()
                avg, per_rep, used, failed, diag = acquire_point(
                    reader, pulsegen, plan, timing, int(num_reps),
                    reps_per_chunk, i0, i1, verify_triggers)
                wall = time.perf_counter() - t0
                chunks_failed[run_ind, step_ind] = failed
                clipped[run_ind, step_ind] = diag["clipped"]
                if avg is None:
                    print(f"  f={f:.6f} GHz | no data ({failed} chunk(s) "
                          "failed)")
                    continue

                st = _point_stats(per_rep)
                if not light_checked:
                    light_checked = True
                    _check_light(st["ref"], dark_std, light_tol)
                    print(f"  (CH2: {diag['step_v'] * 1e3:.3f} mV per ADC "
                          f"step, noise {diag['win_std'] * 1e3:.3f} mV rms "
                          "per sample)")
                    note = _quantization_note(
                        diag["win_std"] / diag["step_v"], zoom["scale_v"],
                        zoom["offset_v"])
                    if note:
                        print("  " + note)
                for key in arrays:
                    arrays[key][run_ind, step_ind] = st[key]
                reps_used[run_ind, step_ind] = used
                if bursts is not None:
                    bursts[run_ind, step_ind] = avg

                note = f", {failed} chunk(s) dropped" if failed else ""
                if diag["clipped"]:
                    note += f", {diag['clipped']} samples CLIPPED"
                print(f"  f={f:.6f} GHz | ref={st['ref']:.6g} V, "
                      f"sig={st['sig']:.6g} V, sig-ref="
                      f"{st['diff'] * 1e6:+.1f} +/- {st['diff_sem'] * 1e6:.1f}"
                      f" uV, norm={st['norm']:.6f} | {wall:.2f} s, "
                      f"{used} reps{note}", flush=True)

                if do_plot:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        norm_live = _nanmean0(arrays["sig"] / arrays["ref"])
                    line_norm.set_data(freqs_ghz, norm_live)
                    ax.relim()
                    ax.autoscale_view()
                    plt.pause(0.01)

            runs_completed = run_ind + 1
            # Incremental save: a crash on run 9 of 10 should not cost 1-8.
            _save(runs_completed=runs_completed, **save_args)

    finally:
        reader.abort()
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        tb.reset_cfm()

    # ---- analysis ---------------------------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        norm_runs = arrays["sig"] / arrays["ref"]
    n_finite = np.sum(np.isfinite(norm_runs), axis=0)
    norm_mean = _nanmean0(norm_runs)
    if np.max(n_finite, initial=0) >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            norm_ste = (np.nanstd(norm_runs, axis=0, ddof=1)
                        / np.sqrt(np.maximum(n_finite, 1)))
    else:
        # Run-to-run STE needs >= 2 runs; fall back on the per-rep scatter
        norm_ste = _nanmean0(arrays["norm_sem"])

    if np.any(np.isfinite(norm_mean)):
        print(f"Final: norm_mean min={np.nanmin(norm_mean):.6f} "
              f"max={np.nanmax(norm_mean):.6f}, runs averaged="
              f"{runs_completed}, elapsed="
              f"{(time.monotonic() - t_start) / 60:.1f} min")
    else:
        print("Final: no valid points collected.")
    if clipped.sum():
        print(f"note: {int(clipped.sum())} window samples were clipped over "
              "the sweep (per point in 'clipped_samples'). Raise "
              "ch2_headroom next time.")

    fit_result = None
    if do_fit and np.sum(np.isfinite(norm_mean)) >= 6:
        fit_result = fit_odmr(freqs_ghz, norm_mean, norm_ste)
        if fit_result is not None:
            print(f"Fit: center {fit_result['center_ghz']:.6f} GHz, "
                  f"FWHM {fit_result['fwhm_mhz']:.3f} MHz, "
                  f"contrast {fit_result['contrast'] * 100:.2f}%")
            if do_plot:
                dense = np.linspace(freqs_ghz[0], freqs_ghz[-1], 500)
                ax.plot(dense, fit_result["model"](dense), "-", lw=1.5)
                plt.pause(0.01)

    raw_data = _save(runs_completed=runs_completed, fig=fig,
                     norm_mean=norm_mean, norm_ste=norm_ste,
                     fit_result=fit_result, **save_args)
    print(f"Saved data to {file_path}")
    return raw_data


def _plain(x):
    """numpy scalars inside small dicts/lists -> plain Python, for saving."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def _save(file_path, timestamp, nv_sig, freqs_ghz, num_reps, num_runs,
          uwave_ind, uwave_power_dbm, laser_power, plan, timing, arrays,
          reps_used, chunks_failed, clipped, freq_order, bursts, offset,
          offset_src, dark_std, pd_sign, scope_cfg, zoom, runs_completed,
          fig=None, norm_mean=None, norm_ste=None, fit_result=None):
    with np.errstate(divide="ignore", invalid="ignore"):
        norm_runs = arrays["sig"] / arrays["ref"]
    if norm_mean is None:
        norm_mean = _nanmean0(norm_runs)
    if norm_ste is None:
        norm_ste = np.full(np.asarray(freqs_ghz).size, np.nan)

    raw_data = {
        "timestamp": timestamp,
        "nv_sig": nv_sig,
        "freqs_ghz": np.asarray(freqs_ghz).tolist(),
        "num_reps": int(num_reps),
        "num_runs": int(num_runs),
        "runs_completed": int(runs_completed),
        "uwave_ind": int(uwave_ind),
        "uwave_power_dbm": uwave_power_dbm,
        "laser_power": laser_power,
        "readout_type": "pd_ds1054z_scope",
        "seq_file": SEQ_FILE,
        # Same key names as the Keithley routines. VOLTS, not counts.
        "sig_counts": arrays["sig"].tolist(),
        "ref_counts": arrays["ref"].tolist(),
        "sig_std_per_rep": arrays["sig_std"].tolist(),
        "ref_std_per_rep": arrays["ref_std"].tolist(),
        # sig - ref does not depend on the background
        "diff_v": (arrays["sig"] - arrays["ref"]).tolist(),
        "diff_sem_v": arrays["diff_sem"].tolist(),
        "norm_sem_per_point": arrays["norm_sem"].tolist(),
        "reps_used": reps_used.tolist(),
        "chunks_failed": chunks_failed.tolist(),
        "clipped_samples": clipped.tolist(),
        "freq_order": freq_order.tolist(),
        "norm_mean": np.asarray(norm_mean).tolist(),
        "norm_ste": np.asarray(norm_ste).tolist(),
        "diff_mean_v": _nanmean0(arrays["sig"] - arrays["ref"]).tolist(),
        "timing": {
            **{k: int(v) for k, v in timing.items()},
            "burst_ns": int(plan["burst_ns"]),
            "gap_ns": int(GAP_NS),
            "trig_width_ns": int(plan["trig_width_ns"]),
        },
        "scope": _plain({
            "model": "DS1054Z",
            "srate": float(plan["srate"]),
            "dt_s": float(plan["dt_s"]),
            "timebase_s_per_div": scope_cfg.get("timebase_s"),
            "mdepth": scope_cfg.get("mdepth"),
            "record_s": float(plan["record_s"]),
            "pre_trigger_s": -float(plan["t0_s"]),
            "window_ns": int(plan["window_ns"]),
            "skip_ns": int(plan["skip_ns"]),
            "line_cycle_window": bool(plan["line_cycle_window"]),
            "mains_hz": plan["mains_hz"],
            "samples_per_burst": int(plan["n_samp"]),
            "window_idx": [int(plan["n_skip"]), int(plan["n_samp"])],
            "offset_v": float(offset),
            "offset_source": offset_src,
            "dark_std_v": float(dark_std),
            "pd_sign": float(pd_sign),
            "trig_channel": scope_cfg.get("trig_channel"),
            "trig_level_v": scope_cfg.get("trig_level_v"),
            "sig_channel": scope_cfg.get("sig_channel"),
            "ch2_scale_v": zoom["scale_v"],
            "ch2_offset_v": zoom["offset_v"],
            "ch2_zoom_source": zoom["source"],
            "ch2_surveys": zoom["surveys"],
        }),
    }
    if bursts is not None:
        raw_data["bursts"] = bursts.tolist()
        raw_data["bursts-units"] = (
            "volts after offset and sign, rep-averaged, "
            "[run][freq][gate: 0=REF 1=SIG][sample]")
    if fit_result is not None:
        raw_data["fit"] = {k: v for k, v in fit_result.items()
                           if k != "model"}
    dm.save_raw_data(raw_data, file_path)
    if fig is not None:
        dm.save_figure(fig, file_path)
    return raw_data


# ---------------------------------------------------------------------------
# offline / helpers
# ---------------------------------------------------------------------------
def rewindow(raw_data, skip_ns=None, window_ns=None):
    """Re-cut the saved bursts with a different skip and/or window.

    None keeps the value the sweep used, so rewindow(raw_data) reproduces
    the saved result. Returns (freqs_ghz, norm_mean, diff_mean_v).
    """
    sc = raw_data["scope"]
    dt_ns = float(sc["dt_s"]) * 1e9
    bursts = np.asarray(raw_data["bursts"], dtype=float)
    skip = sc["skip_ns"] if skip_ns is None else skip_ns
    if window_ns is not None:
        window = window_ns
    elif skip_ns is None:
        window = sc["window_ns"]
    else:
        # a new skip with the old window would run off the end; keep the
        # window ending where the burst ends
        window = bursts.shape[-1] * dt_ns - float(skip)
    n_skip, n_win = _window_samples(skip, window, dt_ns)
    if n_skip + n_win > bursts.shape[-1]:
        raise ValueError(
            f"skip + window = {n_skip + n_win} samples, but the saved bursts "
            f"are {bursts.shape[-1]} samples long")
    w = bursts[..., n_skip:n_skip + n_win].mean(axis=-1)   # (run, step, gate)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = w[..., 1] / w[..., 0]
    return (np.asarray(raw_data["freqs_ghz"]), _nanmean0(norm),
            _nanmean0(w[..., 1] - w[..., 0]))


def measure_pd_background(timebase_s=0.1, mdepth=60_000):
    """Measure a PD background by hand. Returns (mean_v, std_v), raw volts.

    Not needed for a sweep: main() and check_readout_windows() measure the
    laser-off background themselves. Use this when you also want to
    subtract laser scatter and non-NV fluorescence: park off the NV with the
    laser on, call this, and pass the mean as pd_offset_v.
    """
    reader = get_pd_scope_reader()
    _, rec0 = _setup_scope(reader, timebase_s, mdepth)
    mean, std, _, _ = _fine_dark(reader, rec0)
    print(f"PD background (scope CH2): {mean:.6g} V (std {std:.3g} V)")
    return mean, std


def _triple_lorentzian(f_ghz, baseline, contrast, center_ghz, fwhm_ghz):
    """Three equal-weight Lorentzians at the 14N hyperfine positions."""
    split = N14_SPLITTING_MHZ * 1e-3
    hwhm = fwhm_ghz / 2.0
    out = np.zeros_like(np.asarray(f_ghz, dtype=float))
    for offset in (-split, 0.0, split):
        out = out + 1.0 / (1.0 + ((f_ghz - (center_ghz + offset)) / hwhm) ** 2)
    return baseline * (1.0 - contrast * out / 3.0)


def fit_odmr(freqs_ghz, norm_mean, norm_ste=None):
    """Fit a 14N hyperfine triplet. Returns a dict, or None if the fit fails."""
    try:
        from scipy.optimize import curve_fit
    except Exception:
        print("scipy not available; skipping fit")
        return None

    f = np.asarray(freqs_ghz, dtype=float)
    y = np.asarray(norm_mean, dtype=float)
    ok = np.isfinite(f) & np.isfinite(y)
    if ok.sum() < 6:
        return None
    f, y = f[ok], y[ok]

    sigma = None
    if norm_ste is not None:
        s = np.asarray(norm_ste, dtype=float)[ok]
        if np.all(np.isfinite(s)) and np.all(s > 0):
            sigma = s

    baseline0 = float(np.nanmedian(y))
    depth0 = baseline0 - float(np.nanmin(y))
    p0 = [
        baseline0,
        max(depth0 / max(baseline0, 1e-12), 1e-3),
        float(f[np.nanargmin(y)]),
        5e-3,   # 5 MHz
    ]
    bounds = (
        [-np.inf, 0.0, f.min(), 1e-4],
        [np.inf, 1.0, f.max(), max(0.5 * (f.max() - f.min()), 2e-3)],
    )
    try:
        popt, pcov = curve_fit(
            _triple_lorentzian, f, y, p0=p0, sigma=sigma,
            absolute_sigma=sigma is not None, bounds=bounds, maxfev=20000,
        )
    except Exception as exc:
        print(f"fit failed: {exc}")
        return None

    perr = np.sqrt(np.diag(pcov))
    baseline, contrast, center, fwhm = popt
    return {
        "baseline": float(baseline),
        "contrast": float(contrast),
        "center_ghz": float(center),
        "center_err_ghz": float(perr[2]),
        "fwhm_mhz": float(fwhm * 1e3),
        "fwhm_err_mhz": float(perr[3] * 1e3),
        "model": lambda x: _triple_lorentzian(x, *popt),
    }


if __name__ == "__main__":
    # Re-plot a saved sweep: put its file stem here.
    file_stem = None
    if file_stem:
        kpl.init_kplotlib()
        data = dm.get_raw_data(file_stem=file_stem, load_npz=True)
        freqs = np.asarray(data["freqs_ghz"])
        fig, ax = plt.subplots()
        ax.errorbar(freqs, data["norm_mean"], yerr=data["norm_ste"], fmt="o-")
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("Normalized signal")
        ax.set_title("Confocal ESR")
        kpl.show(block=True)