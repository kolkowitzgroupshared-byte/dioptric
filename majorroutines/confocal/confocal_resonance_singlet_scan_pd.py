# -*- coding: utf-8 -*-
"""
Ti:sapph wavelength sweep for singlet / triplet-sensitive readout, with an
ANALOG photodiode read by a Keithley DAQ6510 in DIGITIZE mode (1 MS/s).

PD/DAQ counterpart of resonance_tisapph_singlet_scan.py.  Runs
`resonance_tisapph_singlet_scan_pd.py` and reports the same four quantities
per wavelength, with the same saved-data keys, so every plot_*_from_loaded()
helper you already have keeps working unchanged:

    gate 0 = ms0, Ti:sapph OFF        gate 2 = ms1, Ti:sapph OFF
    gate 1 = ms0, Ti:sapph ON         gate 3 = ms1, Ti:sapph ON

    response      = (on - off) / off              per spin state
    spin_contrast = (ms0 - ms1) / ms0             per Ti:sapph state
    delta_*       = the ms1 - ms0 / on - off differences

Units are VOLTS ABOVE THE IN-BURST BASELINE, not photon counts.  All the
metrics above are ratios, so they stay dimensionless and directly comparable
to the APD numbers -- but only because the baseline is subtracted first.  See
WHY THE BASELINE IS NOT OPTIONAL.


HOW THIS DIFFERS FROM THE APD VERSION
-------------------------------------
1.  ONE TRIGGER EDGE PER GATE, four per repetition, each starting a short
    contiguous burst straddling one readout pulse.  `read_traces()` returns
    (4*num_reps, burst_samples), reshaped here to (num_reps, 4, burst).

    This is the whole reason this routine is simpler than
    measure_spin_contrast_pd.py.  There the period was ~31 us, far too fast
    for the DAQ's trigger model to re-arm, so it had to arm once, free-run
    through thousands of repetitions, and recover the period phase by
    cross-correlation against a template -- with a matched filter for the PD
    sign, an end pad to break the half-period symmetry, and a drift check
    because the two clocks slip a whole sample in a fraction of a second.

    At ~1 ms of gate spacing none of that is needed.  The hardware puts each
    burst where you asked for it.  There is no clock-drift problem, because
    every burst is re-referenced to its own trigger edge.

2.  PER-REPETITION DATA IS KEPT.  The tagger summed inside the instrument and
    handed back four integers, so the only error bar available was
    run-to-run: five numbers.  Here every repetition is retained, which gives

      * a real within-run error bar (thousands of samples, not five), and
      * PAIRED differencing.  All four gates of one repetition sit inside the
        same ~4 ms, so forming (on - off) per repetition and averaging that
        cancels common-mode laser drift instead of averaging it in.  Both
        the paired and unpaired numbers are computed and saved; they should
        agree, and if they do not, the difference IS the drift.

3.  SNR IS MEASURED, NOT ASSUMED.  As in measure_spin_contrast_pd.py, the
    per-repetition scatter is used directly.  sqrt(N) shot-noise expressions
    are meaningless for volts.


WHY THE BASELINE IS NOT OPTIONAL HERE
-------------------------------------
Every metric is a RATIO, and a photodiode reports V = signal + background.
The numerators are safe -- background cancels in (ms0 - ms1) and (on - off)
-- but the DENOMINATORS are not.  Leaving the background in means computing
S/(R+B) rather than S/R, so every contrast comes out compressed by R/(R+B),
by a factor nobody downstream can recover.

This is the opposite of the situation in measure_spin_contrast_pd.py, where
the dark level cancelled twice over and `offset_v` was a genuine no-op.  Here
it is load-bearing, which is why each burst carries its own baseline window
and subtraction happens per repetition, per gate, before any ratio is formed.


THE FAILURE MODE TO WATCH: Ti:sapph LEAKAGE
-------------------------------------------
A photodiode has no confocal pinhole, and silicon is still responsive at
840-850 nm.  If probe light reaches the diode during the READOUT window it
raises ms0_on and ms1_on but not the OFF gates, which inflates both response
curves -- and then CANCELS in delta_response.  So the headline metric would
look clean while the numbers underneath it were wrong.

Two defences, both automatic:

  * the pre-window (inside the probe, before the readout) is captured on
    every burst.  Differencing it between the ON and OFF gates measures the
    leakage directly, in situ, at every wavelength.  It is printed each run
    and saved as `leakage_v`.
  * the baseline window sits in the settled tail AFTER the readout response
    has decayed.  If the ON-gate and OFF-gate tails differ significantly,
    the probe's contribution has not settled by readout time and the routine
    says so.

The prerequisite for both is knowing the amplifier's response time.  RUN
check_bandwidth() FIRST.  A high-gain TIA built for NV photoluminescence is
often 1-10 kHz, and at 1 kHz the readout response is smeared over ~350 us --
far past the end of the burst, in which case there is no settled tail, no
valid baseline, and nothing downstream can repair it.


READOUT WINDOWING WITH A 1 us PULSE
-----------------------------------
readout_ns defaults to 1000, matching your spin-contrast measurements, so the
SNR-per-repetition figure those produced carries over directly and the
repetition count below is derived from a number measured under the same
conditions.

But one microsecond of light is NOT one 1 us sample of signal.  A slow
transimpedance stage spreads the same collected charge over several samples;
the charge is conserved, so integrating the whole response bump recovers it,
while reading only the sample during the optical pulse throws most of it
away.  So the routine finds the bump empirically from the averaged burst and
integrates across it, rather than assuming an index.  That also absorbs the
DAQ's fixed trigger latency, which shifts where the readout lands within the
burst by a constant nobody has measured.

The full averaged burst shape is saved per gate per wavelength, so you can
re-window the entire dataset offline if the automatic choice was wrong.  That
is the thing the tagger could never give you.

@author: derived from Yael Sternfeld's APD version
"""

import time
import traceback

import matplotlib.pyplot as plt
import numpy as np

import utils.kplotlib as kpl
import utils.tool_belt as tb
from utils import data_manager as dm
from utils.constants import VirtualLaserKey
from majorroutines.confocal import check_transfer_change

SEQ_NAME = "resonance_tisapph_singlet_scan_pd.py"

SAMPLE_NS = 1000
N_GATES = 4

# ----------------------------------------------------------------------
# GATE ORDER
#
# CANON_LABELS is the order every formula, every saved key and every plot in
# this file assumes.  It is a DEFINITION, not a statement about the hardware:
# raw captures are permuted into it the moment they arrive (see
# canonicalize()), so nothing downstream ever has to know which physical gate
# the Ti:sapph was on.
#
# PATTERN_LABELS says what the hardware actually plays for each alt_mode
# group, and the permutations are derived from it -- so if a pattern ever
# changes, PATTERN_LABELS is the only edit.
# ----------------------------------------------------------------------
CANON_LABELS = ("ms0_off", "ms0_on", "ms1_off", "ms1_on")
GATE_LABELS = CANON_LABELS            # what the plots label their traces

# Fixed orders 0-3, then the two alternating cycles. Mode 4 swaps the
# Ti:sapph within each ms pair, which cancels drift in the RESPONSES. Mode 5
# also swaps the microwave, which is what cancels it in the SPIN CONTRASTS --
# ms0 and ms1 are two blocks apart and the Ti:sapph swap moves both together,
# so mode 4 alone leaves those biased.
ALT_FIXED_A = 0     # ms0_off, ms0_on,  ms1_off, ms1_on
ALT_FIXED_B = 1     # ms0_on,  ms0_off, ms1_on,  ms1_off   (Ti:sapph swapped)
ALT_FIXED_C = 2     # ms1_off, ms1_on,  ms0_off, ms0_on    (MW swapped)
ALT_FIXED_D = 3     # ms1_on,  ms1_off, ms0_on,  ms0_off   (both swapped)
ALT_PER_REP = 4     # A,B     --  8 blocks, 2 reps/period
ALT_FULL_CYCLE = 5  # A,B,C,D -- 16 blocks, 4 reps/period

PATTERN_LABELS = {
    ALT_FIXED_A: ("ms0_off", "ms0_on", "ms1_off", "ms1_on"),
    ALT_FIXED_B: ("ms0_on", "ms0_off", "ms1_on", "ms1_off"),
    ALT_FIXED_C: ("ms1_off", "ms1_on", "ms0_off", "ms0_on"),
    ALT_FIXED_D: ("ms1_on", "ms1_off", "ms0_on", "ms0_off"),
}
# GATE_PERM[pattern][i] = which PHYSICAL gate supplies canonical slot i.
GATE_PERM = {
    k: [v.index(name) for name in CANON_LABELS]
    for k, v in PATTERN_LABELS.items()
}
# Which four-block group each pattern contributes, in play order.
ALT_GROUPS = {
    ALT_FIXED_A: (ALT_FIXED_A,), ALT_FIXED_B: (ALT_FIXED_B,),
    ALT_FIXED_C: (ALT_FIXED_C,), ALT_FIXED_D: (ALT_FIXED_D,),
    ALT_PER_REP: (ALT_FIXED_A, ALT_FIXED_B),
    ALT_FULL_CYCLE: (ALT_FIXED_A, ALT_FIXED_B, ALT_FIXED_C, ALT_FIXED_D),
}
ALT_NAMES = {
    ALT_FIXED_A: "fixed A", ALT_FIXED_B: "fixed B (Ti:sapph swapped)",
    ALT_FIXED_C: "fixed C (MW swapped)", ALT_FIXED_D: "fixed D (both)",
    ALT_PER_REP: "alternating Ti:sapph",
    ALT_FULL_CYCLE: "full cycle (Ti:sapph + MW)",
}

# In CANONICAL order these are definitions, so they never move again.
ON_GATES = [1, 3]      # ms0_on, ms1_on
OFF_GATES = [0, 2]     # ms0_off, ms1_off


def canonicalize(arr, pattern, axis=-2):
    """Reorder a raw gate axis into CANON_LABELS order.

    arr: array with a length-4 gate axis (default the second-to-last, which
    is where reduce_traces and the burst arrays put it).
    """
    perm = GATE_PERM[int(pattern)]
    return np.take(np.asarray(arr), perm, axis=axis)


# Scalar fields returned by the sequence, in order.  The readout and trigger
# start times follow -- n_blocks of each, so they are variable length and
# must be read after n_blocks.  Mirrors RETURN_SCALARS in the sequence file.
RETURN_SCALARS = (
    "period_ns", "block_ns", "front_ns", "pol_ns", "transient_ns",
    "uwave_ns", "probe_ns", "readout_ns", "tail_ns", "rep_pad_ns",
    "pre_ns", "post_ns", "burst_samples", "trig_guard_samples",
    "trig_trim_ns", "gap_ns", "probe_window_samples",
    "n_blocks", "alt_mode",
)


# ======================================================================
# DAQ ADAPTER -- utils.pd_daq_counter.PDDaqDigitizer
#
# NOT tb.get_server_counter(): that is the Swabian tagger, which cannot
# digitize.  And NOT PDDaqCounter either -- that class hardcodes TWO gates
# (expected = 2*num_reps, de-interleaved as volts[0::2] / volts[1::2]) and
# runs in DC-volts mode at NPLC 1, i.e. 16.67 ms per reading against gates
# that are ~1 ms apart.  It is wrong on both counts for this experiment.
#
# PDDaqDigitizer needs no modification: arm(num_triggers=4*num_reps,
# samples_per_trigger=burst) is exactly the right shape.
# ======================================================================

def do_check_transfer(nv_sig, label, want_rel):
    check_transfer_change.measure(
        nv_sig, label=label, vrange=1.0, max_samples_per_arm=12000, want_rel=want_rel)





def get_digitizer(vrange=0.1, srate=1_000_000, aperture_us=0.0,
                  offset_v=0.0, pd_sign=1.0, timeout_s=60.0, edge="RIS"):
    """Configure the shared PDDaqDigitizer singleton.

    vrange defaults to 0.1 V, NOT the class default of 1.0.  There is no
    autorange in digitize mode and the instrument SNAPS UP to the next legal
    range (0.1 | 1 | 10 | 100 | 1000), so an innocuous-looking 1.0 costs you
    real SNR: the digitizer is 16-bit, so the LSB grows from ~3 uV on the
    0.1 V range to ~30 uV on the 1 V range, against a signal of order a few
    hundred microvolts.  Note this is a SINGLETON -- any other call that
    omits vrange will silently reconfigure it.

    offset_v and pd_sign default to raw volts so this routine's own sign
    detection and in-burst baseline see unmodified data.
    """
    from utils.pd_daq_counter import get_pd_digitizer

    return get_pd_digitizer(
        srate=int(srate),
        aperture_us=float(aperture_us),
        vrange=float(vrange),
        edge=str(edge),
        timeout_s=float(timeout_s),
        offset_v=float(offset_v),
        pd_sign=float(pd_sign),
    )


def check_bandwidth(readout_ns=1000, post_ns=10000, vrange=0.1,
                    srate=1_000_000, digitizer=None, do_plot=True):
    """Measure the PD + transimpedance amp rise time. RUN THIS FIRST.

    Needs no sequence -- chop the laser with the pulse streamer at a few kHz
    and call this.  It free-runs the digitizer with no trigger.

    The verdict compares the rise time against BOTH the readout pulse and the
    post-readout capture window, because this routine needs two things from
    the amplifier: that the response is resolvable at all, and that it has
    SETTLED before the end of the burst so the tail can serve as a baseline.
    """
    dig = digitizer or get_digitizer(vrange=vrange, srate=srate)
    t_us, volts, rise_us = dig.measure_step_response()
    if rise_us is None:
        print("No clean edge found -- is the laser actually being chopped?")
        return t_us, volts, None

    read_us = readout_ns / 1000.0
    post_us = post_ns / 1000.0
    # A single-pole response is ~99% settled after ~2 time constants beyond
    # the 10-90% rise; 3x rise is a serviceable rule of thumb.
    settle_us = 3.0 * rise_us

    print(f"\nrise time {rise_us:.2f} us")
    print(f"  vs readout pulse   {read_us:.2f} us")
    if rise_us > read_us:
        print("    the amplifier is SLOWER than the optical pulse. This is "
              "survivable -- the routine integrates the whole response bump, "
              "and the collected charge is conserved -- but the peak height "
              "will be well below the true photocurrent and the bump will "
              "span several samples. Check the burst-shape plot.")
    else:
        print("    fine, the pulse is resolved.")

    print(f"  vs post-readout capture  {post_us:.2f} us "
          f"(need ~{settle_us:.1f} us to settle)")
    if settle_us > post_us:
        print("    NOT ENOUGH TAIL. The response will not have settled by the "
              f"end of the burst, so there is no valid baseline window. "
              f"Raise post_ns to at least {int(np.ceil(settle_us * 1.5)) * 1000} "
              "ns, or use baseline_mode='pre'.")
    else:
        print("    fine, the tail settles inside the burst.")

    if do_plot and len(volts):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(t_us, volts, lw=0.8)
        ax.set_xlabel("us")
        ax.set_ylabel("PD (V)")
        ax.set_title(f"PD step response -- 10-90% rise {rise_us:.2f} us")
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
    return t_us, volts, rise_us


# ======================================================================
# TIMING -- taken from the SEQUENCE's return, never re-derived locally.
#
# The routine and the sequence run in different processes and read the
# config at different times, so anything re-derived here can silently
# disagree with what the hardware actually plays. In measure_spin_contrast_pd
# that produced a mis-placed readout window; here it would mis-place every
# window in the burst.
# ======================================================================


def build_seq_args(pol_ns, probe_ns, readout_ns, uwave_ind,
                   spin_pol_vkey, readout_vkey, pre_ns, post_ns,
                   rep_pad_ns=None, trig_trim_ns=0, gap_ns=1000,
                   alt_mode=ALT_PER_REP, uwave_ns=None):
    """The ONE place a sequence arg list is built.

    The sequence reads its optional args by position, so a caller that builds
    a short list silently gets defaults for everything past its end. That has
    bitten this pair of files twice -- gap_ns fell off a 10-item list, and
    alt_mode would fall off an 11-item one. Every call site goes through
    here, so a new arg can only ever be forgotten in one place.

    Pass the enum NAMES, not the enum objects: LabRAD flattens a
    VirtualLaserKey to its lowercase value on the way to the pulse gen
    server, and the sequence's lookup is name-first.
    """
    name = lambda k: k.name if hasattr(k, "name") else str(k)
    return [int(pol_ns), int(probe_ns), int(readout_ns), int(uwave_ind),
            name(spin_pol_vkey), name(readout_vkey),
            int(pre_ns), int(post_ns),
            None if rep_pad_ns is None else int(rep_pad_ns),
            int(trig_trim_ns), int(gap_ns), int(alt_mode),
            None if uwave_ns is None else int(uwave_ns)]


def plan_from_seq_ret(ret):
    """Build the timing plan from what the sequence says it is doing."""
    if ret is None:
        return None
    vals = [int(v) for v in list(ret)]
    n_scalar = len(RETURN_SCALARS)
    if len(vals) < n_scalar:
        raise RuntimeError(
            f"{SEQ_NAME} returned {len(vals)} values, fewer than the "
            f"{n_scalar} scalars this routine expects. The sequence file is "
            f"an older revision -- copy the matching one over it."
        )
    plan = dict(zip(RETURN_SCALARS, vals[:n_scalar]))
    n_blocks = int(plan["n_blocks"])
    rest = vals[n_scalar:]
    if len(rest) != 2 * n_blocks:
        raise RuntimeError(
            f"{SEQ_NAME} returned {len(rest)} start times, expected "
            f"{2 * n_blocks} for n_blocks={n_blocks}")
    plan["readout_starts_ns"] = rest[:n_blocks]
    plan["trig_starts_ns"] = rest[n_blocks:]
    # One streamer period plays this many experimental repetitions: 1 in the
    # fixed modes, 2 when alternating.
    plan["reps_per_period"] = n_blocks // N_GATES
    plan["group_patterns"] = list(ALT_GROUPS[int(plan["alt_mode"])])
    plan["gate_spacing_ns"] = plan["block_ns"]
    plan["rep_boundary_extra_ns"] = plan["front_ns"] + plan["rep_pad_ns"]
    plan["n_pre"] = plan["pre_ns"] // SAMPLE_NS
    # With a gap between probe and readout the pre-capture covers two
    # different things: probe (Ti:sapph on for gates 1,3) then gap (off for
    # every gate). Split them so the leakage diagnostic stays meaningful --
    # measured in the gap it would read a false zero.
    plan["n_probe"] = int(plan.get("probe_window_samples", plan["n_pre"]))
    return plan


# ======================================================================
# ANALYSIS -- pure numpy, no hardware. Unit-testable offline.
# ======================================================================


def detect_sign(burst_avg):
    """+1 if the readout reads above the settled tail, -1 if the front end
    inverts.

    Trivial here compared to the spin-contrast routine's matched filter: the
    burst position is known exactly, so this only has to answer "which way is
    up", which the extremes of the trace already tell us.
    """
    b = np.asarray(burst_avg, dtype=float)
    tail = float(b[-3:].mean()) if b.size >= 3 else float(b[-1])
    return 1 if (b.max() - tail) >= (tail - b.min()) else -1


def auto_windows(burst_avg, plan, frac=0.2, min_base=3, min_gap=1):
    """Locate the readout response bump and the settled baseline.

    burst_avg must already be sign-corrected. Returns a dict of index bounds
    plus a list of human-readable warnings.

    The bump is found rather than assumed because the DAQ applies a fixed
    trigger latency to the first sample of every burst, and because a slow
    transimpedance stage spreads a 1 us optical pulse over several samples.
    Integrating the whole bump recovers the collected charge; reading only
    the nominal sample throws most of it away.
    """
    b = np.asarray(burst_avg, dtype=float)
    n = b.size
    n_pre = plan["n_pre"]
    guard = plan["trig_guard_samples"]
    warnings = []

    base_guess = float(b[-min_base:].mean())
    x = b - base_guess

    # Search from one sample before the nominal readout start, to allow for
    # trigger latency pulling the response earlier in the burst.
    lo_search = max(guard, n_pre - 1)
    if lo_search >= n:
        raise ValueError("burst is shorter than its own pre-window")
    peak = lo_search + int(np.argmax(x[lo_search:]))
    thresh = frac * x[peak]
    if not np.isfinite(thresh) or thresh <= 0:
        warnings.append(
            "no positive readout response found in the burst -- check pd_sign, "
            "that the readout laser is firing, and the burst-shape plot")
        return dict(bump=(n_pre, min(n_pre + 1, n)),
                    base=(max(n - min_base, 0), n),
                    pre=(guard, max(int(plan.get("n_probe", n_pre)), guard+1)),
                    gap=(int(plan.get("n_probe", n_pre)), n_pre),
                    peak=peak, warnings=warnings)

    # Grow the window outward from the peak, one sample at a time, keeping a
    # sample only if it IMPROVES the signal-to-noise ratio.
    #
    # The obvious rule -- "include everything above some fraction of the peak"
    # -- is wrong, and wrong in a way that costs real SNR. Signal adds up
    # linearly across samples but noise adds up as sqrt(N), so a sample on the
    # falling edge can carry a quarter of the signal while bringing a full
    # share of the noise, and including it makes the measurement WORSE. With a
    # 20%-of-peak threshold on a typical bump here, the third sample gets
    # included and costs ~7%.
    #
    # Adding a sample of height s to a window of sum S and size N helps iff
    #     (S + s)/sqrt(N+1) > S/sqrt(N)   <=>   s > S*(sqrt((N+1)/N) - 1)
    # which for larger N is about "s must exceed half the window average".
    #
    # CAVEAT: this is the optimum for INDEPENDENT noise in each sample. A
    # bandwidth-limited transimpedance stage smears the noise across samples
    # exactly as it smears the signal, which correlates neighbours and pushes
    # the true optimum NARROWER still. scan_windows() measures the real answer;
    # this rule is the sensible default until it has been run.
    lo = hi = peak
    S = float(x[peak])
    N = 1
    while True:
        cand = []
        if lo - 1 >= lo_search:
            cand.append((float(x[lo - 1]), "L"))
        if hi + 1 < n:
            cand.append((float(x[hi + 1]), "R"))
        if not cand:
            break
        s, side = max(cand)
        # must clear both the SNR test and the absolute floor
        if s <= S * (np.sqrt((N + 1) / N) - 1) or s <= thresh:
            break
        if side == "L":
            lo -= 1
        else:
            hi += 1
        S += s
        N += 1
    hi += 1   # exclusive upper bound, matching Python slicing

    # Baseline: the settled tail, kept clear of the bump by min_gap samples.
    base0 = min(hi + min_gap, n - 1)
    base1 = n
    if base1 - base0 < 2:
        warnings.append(
            f"the readout response reaches sample {hi} of {n}, leaving no "
            f"settled tail for a baseline. The amplifier is slower than the "
            f"capture window -- raise post_ns (check_bandwidth() will tell "
            f"you how much) or set baseline_mode='pre'.")
        base0, base1 = max(n - min_base, 0), n

    if lo <= lo_search:
        warnings.append(
            "the readout response starts at the very beginning of the search "
            "window, so part of it may fall before the capture. Raise pre_ns.")

    # Is the tail actually SETTLED?  Bump width alone cannot answer this: with
    # a slow amplifier the tail-derived base_guess absorbs the un-decayed
    # response, which flattens `x` and makes the bump look narrow -- the
    # failure disguises itself as success.  The pre-window is genuinely dark
    # (a full block after the previous optical pulse), so the honest test is
    # whether the tail has returned to it.
    if n_pre > guard and base1 > base0:
        pre_level = float(b[guard:n_pre].mean())
        base_level = float(b[base0:base1].mean())
        residual = base_level - pre_level
        amp = float(x[peak])
        if amp > 0 and abs(residual) > 0.25 * amp:
            warnings.append(
                f"the baseline window sits {residual:+.3g} V away from the "
                f"pre-readout level, {abs(residual) / amp * 100:.0f}% of the "
                f"response amplitude -- so it is NOT a settled tail. Either "
                f"the amplifier is slower than the capture window (raise "
                f"post_ns; check_bandwidth() sizes it) or Ti:sapph light is "
                f"reaching the diode. check_gate_timing() separates the two "
                f"by comparing the ON and OFF gates.")

    n_probe = int(plan.get("n_probe", n_pre))
    return dict(bump=(lo, hi), base=(base0, base1),
                pre=(guard, max(n_probe, guard + 1)),   # inside the probe
                gap=(n_probe, n_pre),                   # dark for every gate
                peak=peak, warnings=warnings)


def reduce_traces(traces, windows, baseline_mode="tail"):
    """(num_reps, 4, burst) -> per-gate value and per-gate raw window levels.

    Returns
        vals  (num_reps, 4)  bump mean minus baseline mean, per repetition
        bump  (num_reps, 4)  raw bump level
        base  (num_reps, 4)  raw baseline level
        pre   (num_reps, 4)  raw pre-window level (Ti:sapph leakage probe)

    Baseline is subtracted per repetition and per gate, BEFORE any ratio is
    formed anywhere downstream. See WHY THE BASELINE IS NOT OPTIONAL.
    """
    t = np.asarray(traces, dtype=float)
    b0, b1 = windows["bump"]
    s0, s1 = windows["base"]
    p0, p1 = windows["pre"]

    bump = t[:, :, b0:b1].mean(axis=2)
    base = t[:, :, s0:s1].mean(axis=2)
    pre = (t[:, :, p0:p1].mean(axis=2) if p1 > p0
           else np.full(t.shape[:2], np.nan))
    g0, g1 = windows.get("gap", (0, 0))
    gap = (t[:, :, g0:g1].mean(axis=2) if g1 > g0
           else np.full(t.shape[:2], np.nan))

    ref = pre if baseline_mode == "pre" else base
    if baseline_mode == "none":
        vals = bump
    else:
        vals = bump - ref
    return vals, bump, base, pre, gap


def check_edge_pattern(rel, burst_samples, plan, tol=0.5):
    """Read the gate phase straight out of the DAQ's relative timestamps.

    Four evenly spaced gates would make a single spurious edge indistinguish-
    able from correct data: the gate assignment rotates -- ms0_off becomes
    ms0_on -- while the reading COUNT stays exactly as expected, so nothing
    downstream would notice. The sequence pads the end of each repetition so
    the gate3 -> gate0 gap is measurably longer than the three within, which
    turns that into a directly observable quantity.

    Returns (ok, rotation, message).
    """
    rel = np.asarray(rel, dtype=float).ravel()
    n_blocks = int(plan.get("n_blocks", N_GATES))
    n_bursts = rel.size // burst_samples
    # The marker is the LONGER gap BETWEEN periods, so a capture holding a
    # single period has no boundary inside it to find. Requiring 8 bursts was
    # right when a period was 4 blocks; at 16 it silently rejected every
    # one-period arm as corrupt. Report unverified rather than bad -- the data
    # is fine, it just cannot self-check, and the DAQ is armed before the
    # streamer starts so block 0 is the expectation anyway.
    if n_bursts < 2 * n_blocks or np.all(rel == 0):
        return True, 0, ("capture spans fewer than two periods; gate phase "
                         "not independently verified")

    starts = rel[:n_bursts * burst_samples].reshape(n_bursts, burst_samples)[:, 0]
    gaps = np.diff(starts)
    block_s = plan["block_ns"] * 1e-9
    extra_s = plan["rep_boundary_extra_ns"] * 1e-9
    if extra_s <= 0:
        return True, 0, "no repetition pad in the sequence; phase not verified"

    boundaries = np.flatnonzero(gaps > block_s + tol * extra_s) + 1
    if boundaries.size == 0:
        return False, 0, (
            "no repetition boundary found in the trigger timestamps -- "
            "rep_pad_ns is too small to resolve, or edges are being dropped")

    # Modulo the number of blocks in a STREAMER period, not the number of
    # gates in a repetition: when alternating there are eight blocks between
    # pads, and a rotation by four would swap pattern A with pattern B.
    phases = boundaries % int(plan.get("n_blocks", N_GATES))
    if not np.all(phases == phases[0]):
        return False, 0, (
            f"repetition boundaries fall at irregular gate positions "
            f"{sorted(set(phases.tolist()))} -- trigger edges are being "
            f"dropped, so gate assignment cannot be trusted")

    within = np.delete(gaps, boundaries - 1)
    if within.size and float(np.max(within)) > 1.5 * block_s:
        return False, int(phases[0]), (
            f"a gate-to-gate gap of {np.max(within) * 1e3:.2f} ms appeared "
            f"where {block_s * 1e3:.2f} ms was expected -- an edge was missed")

    return True, int(phases[0]), ""


# ---- metrics: identical to the APD version, so saved keys and every
# ---- plot_*_from_loaded() helper carry over unchanged ------------------


def _safe_ratio(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / den
    return np.where(np.isfinite(out), out, np.nan)


def _compute_tisapph_response(ms0_off, ms0_on, ms1_off, ms1_on):
    ms0_response = _safe_ratio(
        np.asarray(ms0_on, dtype=float) - np.asarray(ms0_off, dtype=float),
        np.asarray(ms0_off, dtype=float))
    ms1_response = _safe_ratio(
        np.asarray(ms1_on, dtype=float) - np.asarray(ms1_off, dtype=float),
        np.asarray(ms1_off, dtype=float))
    return ms0_response, ms1_response, ms1_response - ms0_response


def _compute_spin_contrast(ms0, ms1):
    return _safe_ratio(np.asarray(ms0, dtype=float) - np.asarray(ms1, dtype=float),
                       np.asarray(ms0, dtype=float))


def _compute_all_metrics(ms0_off, ms0_on, ms1_off, ms1_on):
    ms0_response, ms1_response, delta_response = _compute_tisapph_response(
        ms0_off, ms0_on, ms1_off, ms1_on)
    spin_contrast_off = _compute_spin_contrast(ms0_off, ms1_off)
    spin_contrast_on = _compute_spin_contrast(ms0_on, ms1_on)
    return {
        "ms0_response": ms0_response,
        "ms1_response": ms1_response,
        "delta_response": delta_response,
        "spin_contrast_off": spin_contrast_off,
        "spin_contrast_on": spin_contrast_on,
        "delta_spin_contrast": spin_contrast_on - spin_contrast_off,
    }


def split_drift(pattern_levels):
    """Separate the drift-free response from the millisecond-scale drift.

    pattern_levels: (..., 2, 4) gate levels in CANONICAL order, indexed by
    Ti:sapph pattern.  Pattern A puts the ON gate one block AFTER its OFF
    control; pattern B puts it one block BEFORE.  So a baseline slope over
    that block enters the two with opposite sign while the real response and
    any Ti:sapph leakage enter with the same sign:

        resp(A) = true + leakage + drift
        resp(B) = true + leakage - drift

    Hence the half-sum is the drift-free number and the half-difference is a
    direct measurement of the drift.  Note what this does NOT separate:
    leakage rides along with the true response, because leakage follows the
    Ti:sapph and so swaps with it.  That is what leakage_probe_v is for.

    Returns a dict of arrays with the leading shape of pattern_levels.
    """
    pl = np.asarray(pattern_levels, dtype=float)
    n_pat = pl.shape[-2]
    per = {g: _compute_all_metrics(*[pl[..., g, i] for i in range(4)])
           for g in range(n_pat) if np.any(np.isfinite(pl[..., g, :]))}
    if len(per) < 2:
        raise ValueError(
            "split_drift needs at least two patterns; this scan ran a fixed "
            "gate order, so there is nothing to difference")
    names = "ABCD"
    keys = next(iter(per.values())).keys()
    out = {}
    for k in keys:
        vals = [per[g][k] for g in sorted(per)]
        # The mean over the cycle is the drift-free estimate: each pattern
        # carries the same physics with a different sign of drift, and the
        # cycle is constructed so the signs sum to zero.
        out[k] = np.mean(vals, axis=0)
        # Half-difference of the FIRST pair, which is the Ti:sapph swap --
        # the drift term the responses actually carry.
        out[k + "_drift"] = 0.5 * (vals[0] - vals[1])
        for g in sorted(per):
            out[f"{k}_{names[g]}"] = per[g][k]
    return out


def _report_drift(pattern_levels, indent="  "):
    """One-line-per-quantity summary of what alternating removed."""
    pl = np.asarray(pattern_levels, dtype=float)
    if pl.ndim < 2 or pl.shape[-2] < 2 or not np.any(np.isfinite(pl)):
        return None
    finite = np.all(np.isfinite(pl), axis=(-2, -1))
    if not np.any(finite):
        return None
    d = split_drift(pl)
    print(f"{indent}alternation (A = Ti:sapph late, B = Ti:sapph early)")
    print(f"{indent}  {'':22s}{'drift-free':>13}{'drift term':>13}"
          f"{'|drift/signal|':>16}")
    for key, label in (("ms0_response", "ms0 response"),
                       ("ms1_response", "ms1 response"),
                       ("spin_contrast_off", "spin contrast off"),
                       ("spin_contrast_on", "spin contrast on"),
                       ("delta_response", "delta response"),
                       ("delta_spin_contrast", "delta spin contrast")):
        clean = float(np.nanmean(d[key]))
        drift = float(np.nanmean(d[key + "_drift"]))
        frac = abs(drift / clean) if clean else np.nan
        flag = ""
        if np.isfinite(frac) and frac > 0.3:
            flag = "  <- drift dominates; the fixed-order number was wrong"
        print(f"{indent}  {label:22s}{clean:>13.4e}{drift:>13.4e}"
              f"{frac:>15.1%}{flag}")
    return d


def _nanmean_ste(arr):
    arr = np.asarray(arr, dtype=float)
    mean = np.nanmean(arr, axis=0)
    counts = np.sum(np.isfinite(arr), axis=0)
    ste = np.full_like(mean, np.nan, dtype=float)
    valid = counts > 1
    if np.any(valid):
        std = np.nanstd(arr[:, valid], axis=0, ddof=1)
        ste[valid] = std / np.sqrt(counts[valid])
    return mean, ste


def pooled_metrics(ms0_off, ms0_on, ms1_off, ms1_on):
    """Average the gate levels over runs FIRST, then form the ratios.

    The alternative to what _compute_all_metrics + _nanmean_ste do, and the
    statistically cleaner one.

    WHY IT MATTERS
    --------------
    Dividing by a noisy number is BIASED: the mean of X/Y is not the mean of X
    over the mean of Y, because small values of Y blow up and drag the average.
    So forming the ratio inside each run and then averaging the ratios
    systematically overestimates, by roughly the denominator's relative
    variance.  Averaging the levels first removes that -- the denominator you
    divide by is then an average over all runs and much quieter.

    THE COST, AND HOW IT IS PAID
    ----------------------------
    Collapsing the runs first leaves ONE number, so there is no run-to-run
    spread left to make an error bar from.  This recovers it by JACKKNIFE:
    recompute the whole thing n times, each time leaving one run out, and take

        ste = sqrt( (n-1)/n * sum_i (x_i - mean(x))^2 )

    which is the standard leave-one-out estimator.  It needs no assumption
    about the noise, same as the run-to-run recipe.

    IS IT WORTH SWITCHING?  On real data from this experiment the two agree to
    about 1% of the signal -- roughly 3% of one error bar -- because the
    denominators here are stable (relative variance ~1e-3).  Both are saved so
    the comparison is on the record rather than an argument.

    Returns (means, stes): two dicts keyed exactly like _compute_all_metrics.
    """
    arrs = [np.asarray(x, dtype=float)
            for x in (ms0_off, ms0_on, ms1_off, ms1_on)]
    n = arrs[0].shape[0]

    full = _compute_all_metrics(*[np.nanmean(a, axis=0) for a in arrs])
    if n < 2:
        return full, {k: np.full(np.shape(v), np.nan) for k, v in full.items()}

    jk = {k: [] for k in full}
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        m = _compute_all_metrics(*[np.nanmean(a[keep], axis=0) for a in arrs])
        for k in full:
            jk[k].append(m[k])

    ste = {}
    for k in full:
        J = np.asarray(jk[k], dtype=float)
        ste[k] = np.sqrt((n - 1) / n
                         * np.nansum((J - np.nanmean(J, axis=0)) ** 2, axis=0))
    return full, ste


# ======================================================================
# ACQUISITION
# ======================================================================


def _arm_sizing(num_reps, burst_samples, reps_per_arm=None,
                max_samples_per_arm=400_000, reps_per_period=1):
    """How many repetitions per DAQ arm.

    Unlike measure_spin_contrast_pd.py there is NO clock-drift ceiling here --
    every burst is re-referenced to its own trigger edge, so an arm can be as
    long as the buffer allows. The bound is transfer size and how much work a
    single dropped edge should cost.
    """
    per_rep = N_GATES * burst_samples
    auto = max(1, int(max_samples_per_arm // per_rep))
    reps = int(reps_per_arm) if reps_per_arm else auto
    reps = max(1, min(reps, int(num_reps)))
    # An arm has to be a whole number of STREAMER periods, since that is the
    # unit stream_start() counts. When alternating, one period is two
    # repetitions, so round down to even (and never below one period).
    rpp = max(1, int(reps_per_period))
    reps = max(rpp, (reps // rpp) * rpp)
    return reps, reps * per_rep


def acquire_point(dig, pulsegen_server, plan, num_reps, reps_per_arm,
                  pd_sign, windows, baseline_mode="tail", verbose=False):
    """Capture one wavelength point. Returns per-repetition values and levels.

    Nothing about a wavelength is known here -- this is purely the capture
    loop, so calibrate_probe_ns() and check_gate_timing() can reuse it.
    """
    burst = plan["burst_samples"]
    n_blocks = int(plan.get("n_blocks", N_GATES))
    rpp = int(plan.get("reps_per_period", 1))          # reps per streamer loop
    groups = list(plan.get("group_patterns", [ALT_FIXED_A]))

    vals, bumps, bases, pres, gaps, pats = [], [], [], [], [], []
    burst_sum = np.zeros((N_GATES, burst))
    burst_n = 0
    # Burst shape kept per PATTERN as well, so the two orders can be compared
    # sample by sample -- that is how a window sitting slightly differently on
    # the A and B responses would show itself.
    burst_sum_pat = {g: np.zeros((N_GATES, burst)) for g in set(groups)}
    burst_n_pat = {g: 0 for g in set(groups)}
    n_bad = 0
    messages = []

    # num_reps still MEANS what it always did -- one repetition is one full set
    # of four gates. What is new is only that the streamer's loop unit is a
    # PERIOD, which now holds rpp of them, so a request has to be a whole
    # number of periods. Rounded here rather than in main() so every caller
    # (the diagnostics included) gets identical, balanced behaviour instead of
    # a short arm overshooting to the next period.
    num_reps = max(rpp, (int(num_reps) // rpp) * rpp)

    reps_done = 0
    while reps_done < int(num_reps):
        this = int(min(reps_per_arm, int(num_reps) - reps_done))
        this = max(rpp, (this // rpp) * rpp)      # whole streamer periods only
        n_periods = this // rpp
        expected_s = this * plan["period_ns"] * 1e-9 / rpp
        dig.timeout_s = float(max(10.0, 4.0 * expected_s))

        # arm() returns only once the trigger model is verifiably out of IDLE,
        # so the streamer can start immediately -- no sleep, no lost edge.
        dig.arm(num_triggers=n_blocks * n_periods, samples_per_trigger=burst)

        # EXACTLY this many periods, deliberately not padded. The streamer
        # then emits exactly n_blocks*n_periods edges, so ANY missed edge
        # shortens the capture and read_traces() rejects it. Padding would let
        # a missed opening edge be silently absorbed, rotating every gate
        # assignment -- and when alternating, swapping the two patterns.
        pulsegen_server.stream_start(int(n_periods))

        traces = dig.read_traces()
        if traces is None:
            n_bad += 1
            messages.append(f"arm at rep {reps_done}: capture failed")
            reps_done += this
            continue

        ok, rot, msg = check_edge_pattern(dig.last_rel, burst, plan)
        if msg and verbose:
            messages.append(msg)
        if not ok:
            n_bad += 1
            messages.append(f"arm at rep {reps_done}: {msg}")
            reps_done += this
            continue
        if rot:
            # Should not happen: the DAQ is armed before the streamer starts,
            # so the first edge is block 0. Recoverable, but say so loudly --
            # when alternating, a rotation of 4 would silently exchange the
            # two Ti:sapph patterns, which is exactly what this guards.
            messages.append(
                f"arm at rep {reps_done}: capture began at block {rot}, not "
                f"block 0 -- dropping the leading partial period")
            usable = n_blocks * ((traces.shape[0] - rot) // n_blocks)
            traces = traces[rot:rot + usable]

        n_per = traces.shape[0] // n_blocks
        if n_per < 1:
            n_bad += 1
            messages.append(f"arm at rep {reps_done}: short capture")
            reps_done += this
            continue

        # (periods, reps_in_period, gate, sample). The gate axis is PHYSICAL
        # here; each sub-repetition gets its own pattern's permutation, after
        # which everything downstream sees CANON_LABELS order and no formula
        # has to know the wiring.
        raw = (traces[:n_per * n_blocks]
               .reshape(n_per, rpp, N_GATES, burst) * pd_sign)
        t = np.stack(
            [canonicalize(raw[:, j], groups[j], axis=-2) for j in range(rpp)],
            axis=1,
        ).reshape(n_per * rpp, N_GATES, burst)
        # Which pattern produced each repetition, in the same order as t.
        pat = np.tile(np.asarray(groups, dtype=int), n_per)

        v, bump, base, pre, gap = reduce_traces(t, windows, baseline_mode)
        vals.append(v)
        bumps.append(bump)
        bases.append(base)
        pres.append(pre)
        gaps.append(gap)
        pats.append(pat)
        burst_sum += t.sum(axis=0)
        burst_n += t.shape[0]
        for j, g in enumerate(groups):
            burst_sum_pat[g] += canonicalize(raw[:, j], g, axis=-2).sum(axis=0)
            burst_n_pat[g] += n_per
        reps_done += this

    if not vals:
        return None
    return {
        "vals": np.concatenate(vals, axis=0),
        "bump": np.concatenate(bumps, axis=0),
        "base": np.concatenate(bases, axis=0),
        "pre": np.concatenate(pres, axis=0),
        "gap": np.concatenate(gaps, axis=0),
        # Ti:sapph pattern for each repetition: ALT_FIXED_A or ALT_FIXED_B.
        "pattern": np.concatenate(pats, axis=0),
        "burst_avg": burst_sum / max(burst_n, 1),
        "burst_avg_by_pattern": {
            g: burst_sum_pat[g] / max(burst_n_pat[g], 1)
            for g in burst_sum_pat},
        "n_bad_arms": n_bad,
        "messages": messages,
    }


def _prime(dig, pulsegen_server, plan, pd_sign, prime_reps, baseline_mode,
           window_override=None):
    """One short capture to fix the PD sign and the burst windows.

    Both are then FROZEN for the whole scan. Re-deriving windows per
    wavelength would let the window follow the signal, which quietly biases
    every ratio; freezing them means all 55 points are measured identically.
    """
    burst = plan["burst_samples"]
    n_blocks = int(plan.get("n_blocks", N_GATES))
    rpp = int(plan.get("reps_per_period", 1))
    groups = list(plan.get("group_patterns", [ALT_FIXED_A]))
    n_periods = max(1, int(prime_reps) // rpp)
    dig.timeout_s = float(max(10.0, 4.0 * n_periods * plan["period_ns"] * 1e-9))
    dig.arm(num_triggers=n_blocks * n_periods, samples_per_trigger=burst)
    pulsegen_server.stream_start(int(n_periods))
    traces = dig.read_traces()
    if traces is None:
        raise RuntimeError(
            "Priming capture returned nothing.\n"
            "  * no edges at all -> the DAQ trigger line is not reaching EXT "
            "TRIG IN. Check the sequence's do_daq_trigger wiring entry.\n"
            "  * short capture -> edges are being dropped, i.e. the trigger "
            "model cannot re-arm within the gate spacing of "
            f"{plan['gate_spacing_ns'] * 1e-3:.1f} us. Lengthen probe_ns, or "
            "switch to the free-running + fold approach from "
            "spin_contrast_simple_pd.py.")

    n_per = max(1, traces.shape[0] // n_blocks)
    raw4 = traces[:n_per * n_blocks].reshape(n_per, rpp, N_GATES, burst)
    raw = np.stack(
        [canonicalize(raw4[:, j], groups[j], axis=-2) for j in range(rpp)],
        axis=1,
    ).reshape(n_per * rpp, N_GATES, burst)
    avg_all = raw.mean(axis=(0, 1))

    if pd_sign is None:
        pd_sign = detect_sign(avg_all)
        print(f"  PD sign detected: {pd_sign:+d}")

    windows = auto_windows(avg_all * pd_sign, plan)
    if window_override is not None:
        windows = dict(windows)
        windows.update(window_override)
    return pd_sign, windows, raw.mean(axis=0) * pd_sign


def _describe_windows(windows, plan):
    b0, b1 = windows["bump"]
    s0, s1 = windows["base"]
    p0, p1 = windows["pre"]
    n_pre = plan["n_pre"]
    return (f"burst {plan['burst_samples']} samples | "
            f"pre [{p0}:{p1}] | readout nominally at {n_pre} | "
            f"bump [{b0}:{b1}] ({b1 - b0} samples, peak {windows['peak']}) | "
            f"baseline [{s0}:{s1}] | gap {tuple(windows.get('gap', ()))}")


# ======================================================================
# DIAGNOSTICS -- run these before a long scan
# ======================================================================


def metric_errors(vals, n_boot=200, seed=0):
    """Bootstrap error bar on every metric, from the per-repetition scatter.

    Resampling needs no algebra and handles all six ratios uniformly, which
    matters because the responses have a level in the DENOMINATOR -- when that
    level is small the error is not remotely Gaussian and propagating by hand
    understates it badly.
    """
    v = np.asarray(vals, dtype=float)
    n = v.shape[0]
    if n < 8:
        return {k: np.nan for k in
                ("ms0_response", "ms1_response", "delta_response",
                 "spin_contrast_off", "spin_contrast_on",
                 "delta_spin_contrast")}
    rng = np.random.default_rng(seed)
    draws = {}
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, n)
        m = _compute_all_metrics(*np.nanmean(v[idx], axis=0))
        for k, x in m.items():
            draws.setdefault(k, []).append(x)
    return {k: float(np.nanstd(a, ddof=1)) for k, a in draws.items()}


def compare_alt_modes(nv_sig, wavelength_nm=None, num_reps=2048, uwave_ind=0,
                      modes=(ALT_FIXED_A, ALT_FIXED_B, ALT_PER_REP,
                             ALT_FULL_CYCLE),
                      probe_ns=1_000_000, readout_ns=1000, pol_ns=None,
                      pre_ns=5000, post_ns=10000, trig_trim_ns=0, gap_ns=1000,
                      uwave_freq_ghz=None, uwave_power_dbm=None,
                      vrange=1.0, srate=1_000_000, pd_sign=None,
                      digitizer=None, reps_per_arm=None,
                      max_samples_per_arm=400_000, baseline_mode="tail",
                      prime_reps=32, settle_s=0.3, do_plot=True):
    """THE hardware test for alternation. Measures the drift two independent
    ways and checks they agree.

    At ONE wavelength, run the same number of repetitions in several gate
    orders back to back. The prediction, if there is drift:

        mode 0 (Ti:sapph late)   response = true + leakage + drift
        mode 1 (Ti:sapph early)  response = true + leakage - drift
        mode 4 (alternating)     response = true + leakage

    So mode 4 must land BETWEEN modes 0 and 1, and half their difference must
    equal the drift term mode 4 reports from its own internal A/B split. Those
    are two separate measurements of the same quantity -- one from two fixed
    scans, one from a single alternating scan -- and if they agree, the
    alternation is doing what it claims on your hardware, not just in
    simulation.

    Takes about num_reps x 4 ms x len(modes). At the 2048 default that is
    roughly 35 s.
    """
    kpl.init_kplotlib()
    pulsegen_server = tb.get_server_pulse_streamer()
    dig = digitizer or get_digitizer(vrange=vrange, srate=srate)
    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))

    readout_vkey = VirtualLaserKey.SPIN_READOUT
    spin_pol_vkey = VirtualLaserKey.SPIN_POL
    if pol_ns is None:
        pol_ns = _get_pulse_duration_ns(
            nv_sig, spin_pol_vkey,
            tb.get_virtual_laser_dict(spin_pol_vkey)["duration"])

    if wavelength_nm is not None:
        tisapph = tb.get_server_tisapph()
        tisapph.set_wavelength_nm(float(wavelength_nm))
        time.sleep(settle_s)

    sig_gen.set_amp(float(uwave_power_dbm if uwave_power_dbm is not None
                          else vsg["uwave_power"]))
    sig_gen.set_freq(float(uwave_freq_ghz if uwave_freq_ghz is not None
                           else vsg["frequency"]))
    sig_gen.uwave_on()

    out = {}
    windows = None
    try:
        for mode in modes:
            args = build_seq_args(pol_ns, probe_ns, readout_ns, uwave_ind,
                                  spin_pol_vkey, readout_vkey, pre_ns,
                                  post_ns, trig_trim_ns=trig_trim_ns,
                                  gap_ns=gap_ns, alt_mode=mode)
            ret = pulsegen_server.stream_load(SEQ_NAME,
                                              tb.encode_seq_args(args))
            plan = plan_from_seq_ret(ret)

            # Sign and windows are fixed on the FIRST mode and reused, so the
            # modes are compared through an identical analysis. Re-deriving
            # them per mode would let the window chase each one's response.
            if windows is None:
                pd_sign, windows, _ = _prime(dig, pulsegen_server, plan,
                                             pd_sign, prime_reps,
                                             baseline_mode)
                print(f"  {_describe_windows(windows, plan)}")
                pulsegen_server.stream_load(SEQ_NAME,
                                            tb.encode_seq_args(args))

            rpa, _ = _arm_sizing(num_reps, plan["burst_samples"],
                                 reps_per_arm, max_samples_per_arm,
                                 plan["reps_per_period"])
            res = acquire_point(dig, pulsegen_server, plan, num_reps, rpa,
                                pd_sign, windows, baseline_mode)
            if res is None:
                print(f"  alt_mode {mode}: no usable data")
                continue
            lv = np.nanmean(res["vals"], axis=0)
            err = metric_errors(res["vals"])
            out[mode] = {"levels": lv, "n": int(res["vals"].shape[0]),
                         "metrics": _compute_all_metrics(*lv), "err": err,
                         "pattern": res["pattern"],
                         "vals": res["vals"], "bad": res["n_bad_arms"]}
            m = out[mode]["metrics"]
            print(f"  alt_mode {mode} ({ALT_NAMES[mode]}): "
                  f"resp0={m['ms0_response']:+.4e}+/-{err['ms0_response']:.1e} "
                  f"resp1={m['ms1_response']:+.4e}+/-{err['ms1_response']:.1e} "
                  f"({out[mode]['n']} reps"
                  + (f", {res['n_bad_arms']} arms lost)"
                     if res["n_bad_arms"] else ")"))
    finally:
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        tb.reset_cfm()

    if not out:
        print("no mode produced usable data")
        return None

    # ---------------- the comparison ----------------
    print("\n" + "=" * 74)
    print("GATE-ORDER COMPARISON" + (f"   {wavelength_nm} nm"
                                     if wavelength_nm else ""))
    print("=" * 74)
    hdr = f"  {'':24}" + "".join(f"{f'mode {m}':>22}" for m in sorted(out))
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for k in ("ms0_response", "ms1_response", "spin_contrast_off",
              "spin_contrast_on", "delta_response", "delta_spin_contrast"):
        row = f"  {k:24}"
        for m in sorted(out):
            row += (f"{out[m]['metrics'][k]:>13.5f}"
                    f" +/-{out[m]['err'].get(k, np.nan):7.5f}")
        print(row)

    # ---- is anything here bigger than its own error bar? ----
    ref_k = "ms0_response"
    worst = max(abs(out[m]["metrics"][ref_k]) / max(out[m]["err"][ref_k], 1e-15)
                for m in out)
    print(f"\n  largest single-mode significance on {ref_k}: "
          f"{worst:.1f} sigma")

    verdict = {}
    if ALT_FIXED_A in out and ALT_FIXED_B in out:
        print("\n  DRIFT TEST   modes 0 and 1 differ only in gate ORDER, so any")
        print("               real difference between them is a timing effect")
        any_sig = False
        for k in ("ms0_response", "ms1_response"):
            a, b = out[ALT_FIXED_A]["metrics"][k], out[ALT_FIXED_B]["metrics"][k]
            ea = out[ALT_FIXED_A]["err"][k]
            eb = out[ALT_FIXED_B]["err"][k]
            d_fix = 0.5 * (a - b)
            e_fix = 0.5 * np.hypot(ea, eb)
            sig = abs(d_fix) / max(e_fix, 1e-15)
            any_sig |= sig >= 3.0
            mark = "SIGNIFICANT" if sig >= 3 else "not significant"
            print(f"    {k:20} drift = {d_fix:+.4e} +/- {e_fix:.4e}"
                  f"   ({sig:.1f} sigma, {mark})")
            verdict[(k, "significant")] = bool(sig >= 3.0)

            for alt in (ALT_PER_REP, ALT_FULL_CYCLE):
                if alt not in out:
                    continue
                pl = np.stack([np.nanmean(
                    out[alt]["vals"][out[alt]["pattern"] == g], axis=0)
                    for g in sorted(set(out[alt]["pattern"].tolist()))])
                try:
                    d_alt = float(split_drift(pl)[k + "_drift"])
                except ValueError:
                    continue
                e_alt = out[alt]["err"][k]
                gap = abs(d_fix - d_alt) / max(np.hypot(e_fix, e_alt), 1e-15)
                # Only meaningful once at least one of them is itself resolved.
                if sig < 3.0:
                    print(f"      vs mode {alt}: {d_alt:+.4e}"
                          f"   (both consistent with zero -- nothing to compare)")
                    verdict[(k, alt)] = True
                else:
                    ok = gap < 3.0
                    print(f"      vs mode {alt}: {d_alt:+.4e}"
                          f"   ({gap:.1f} sigma apart, "
                          f"{'AGREE' if ok else 'DISAGREE'})")
                    verdict[(k, alt)] = bool(ok)

        print()
        if worst < 3.0:
            need = int(np.ceil(out[ALT_FIXED_A]["n"] * (3.0 / max(worst, 1e-9)) ** 2))
            print("  -> INCONCLUSIVE. Every number here is within its own error")
            print(f"     bar, so this run cannot tell drift from noise. The four")
            print(f"     modes scatter because {out[ALT_FIXED_A]['n']} repetitions")
            print( "     is not enough, not because the gate order matters.")
            print(f"     A verdict at 3 sigma needs roughly {need:,} reps per mode")
            print(f"     (~{need * 4.08e-3 / 60:.0f} min each).")
            print()
            print("     CHEAPER: skip this test and run your real scan in")
            print("     alt_mode=5. It reports the same drift term from the")
            print("     same data at full statistics, for free.")
        elif any_sig:
            print("  -> DRIFT IS REAL and resolved. A fixed-order scan carries")
            print("     all of it in resp0/resp1. Use alt_mode 4 or 5.")
        else:
            print("  -> no drift resolved at 3 sigma, and the responses ARE")
            print("     resolved -- so the gate order is not biasing you today.")
            print("     Alternating is free, so keep it on as insurance.")
    print("=" * 74)

    fig = None
    if do_plot and len(out) > 1:
        # Dots with error bars, NOT bars. These are four estimates of the same
        # quantity and the whole question is whether they differ by more than
        # their uncertainty -- a bar chart hides exactly that, and invites
        # reading a height difference that is pure noise.
        keys = ("ms0_response", "ms1_response", "spin_contrast_off",
                "delta_spin_contrast")
        ms = sorted(out)
        fig, axes = plt.subplots(1, len(keys), figsize=(3.9 * len(keys), 3.9))
        for ax, k in zip(np.atleast_1d(axes), keys):
            y = np.array([out[m]["metrics"][k] for m in ms])
            e = np.array([out[m]["err"].get(k, np.nan) for m in ms])
            x = np.arange(len(ms))
            cols = ["#8a8985" if m < ALT_PER_REP else "#2a78d6" for m in ms]
            if ALT_FIXED_A in out and ALT_FIXED_B in out:
                mid = 0.5 * (out[ALT_FIXED_A]["metrics"][k]
                             + out[ALT_FIXED_B]["metrics"][k])
                emid = 0.5 * np.hypot(out[ALT_FIXED_A]["err"].get(k, 0),
                                      out[ALT_FIXED_B]["err"].get(k, 0))
                ax.axhspan(mid - emid, mid + emid, color="#eb6834", alpha=.12)
                ax.axhline(mid, color="#eb6834", lw=1.3, ls="--",
                           label="midpoint of 0 and 1")
            ax.axhline(0, color="#c9c8c3", lw=1.0)
            for xi, yi, ei, c in zip(x, y, e, cols):
                ax.errorbar(xi, yi, yerr=ei, fmt="o", ms=8, color=c,
                            ecolor=c, elinewidth=1.8, capsize=5, capthick=1.8)
            ax.set_xticks(x)
            ax.set_xticklabels([str(m) for m in ms])
            ax.set_xlim(-0.6, len(ms) - 0.4)
            ax.set_title(k, fontsize=10.5, loc="left", weight="bold")
            ax.set_xlabel("alt_mode", fontsize=9)
            ax.grid(True, axis="y", ls="--", alpha=.3)
            ax.legend(fontsize=7.5, frameon=False, loc="best")
            # how significant is the spread, compared with the error bars?
            if np.all(np.isfinite(e)) and np.nanmax(e) > 0:
                spread = float(np.nanmax(y) - np.nanmin(y))
                typ = float(np.nanmean(e))
                ax.text(0.5, -0.235, f"spread {spread:+.4f}  vs  "
                        f"typical error +/-{typ:.4f}",
                        transform=ax.transAxes, ha="center", va="top",
                        fontsize=8.4,
                        color="#0b0b0b" if spread > 3 * typ else "#8a8985")
        n_txt = ", ".join(f"mode {m}: {out[m]['n']}" for m in ms)
        fig.suptitle("Gate-order comparison — grey = fixed, blue = alternating."
                     "  Bars that overlap are the SAME measurement.\n"
                     f"reps per mode — {n_txt}", fontsize=11.5)
        plt.tight_layout(rect=[0, 0.05, 1, 0.99])
        plt.show(block=False)
        plt.pause(0.3)

    return {"per_mode": out, "verdict": verdict, "fig": fig}


def check_gate_timing(nv_sig, uwave_ind=0, num_reps=20, probe_ns=1_000_000,
                      readout_ns=1000, pol_ns=None, pre_ns=5000,
                      post_ns=10000, trig_trim_ns=0, gap_ns=2000,
                      alt_mode=ALT_PER_REP, vrange=1.0, srate=1_000_000,
                      uwave_freq_ghz=None, uwave_power_dbm=None,
                      pd_sign=None, digitizer=None, do_plot=True):
    """The 30-second check to run before committing to a scan.

    Answers, in one capture:
      * does every trigger edge arrive (can the model re-arm in time)?
      * which way up is the photodiode?
      * where did the readout response actually land in the burst, and has it
        settled before the end?
      * how much Ti:sapph light is reaching the diode?
    """
    kpl.init_kplotlib()
    pulsegen_server = tb.get_server_pulse_streamer()
    dig = digitizer or get_digitizer(vrange=vrange, srate=srate)
    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))

    readout_vkey = VirtualLaserKey.SPIN_READOUT
    spin_pol_vkey = VirtualLaserKey.SPIN_POL
    if pol_ns is None:
        pol_ns = _get_pulse_duration_ns(
            nv_sig, spin_pol_vkey, tb.get_virtual_laser_dict(spin_pol_vkey)["duration"])

    args = build_seq_args(pol_ns, probe_ns, readout_ns, uwave_ind,
                          spin_pol_vkey, readout_vkey, pre_ns, post_ns,
                          trig_trim_ns=trig_trim_ns, gap_ns=gap_ns,
                          alt_mode=alt_mode)
    ret = pulsegen_server.stream_load(SEQ_NAME, tb.encode_seq_args(args))
    plan = plan_from_seq_ret(ret)

    print(f"\nperiod {plan['period_ns'] * 1e-6:.4f} ms, gates "
          f"{plan['gate_spacing_ns'] * 1e-3:.1f} us apart, "
          f"burst {plan['burst_samples']} samples")

    sig_gen.set_amp(float(uwave_power_dbm if uwave_power_dbm is not None
                          else vsg["uwave_power"]))
    sig_gen.set_freq(float(uwave_freq_ghz if uwave_freq_ghz is not None
                           else vsg["frequency"]))
    sig_gen.uwave_on()
    try:
        pd_sign, windows, burst_by_gate = _prime(
            dig, pulsegen_server, plan, pd_sign, num_reps, "tail")
    finally:
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        tb.reset_cfm()

    print(f"  {_describe_windows(windows, plan)}")
    for w in windows["warnings"]:
        print(f"  WARNING: {w}")

    p0, p1 = windows["pre"]
    s0, s1 = windows["base"]
    pre_lv = burst_by_gate[:, p0:p1].mean(axis=1)
    base_lv = burst_by_gate[:, s0:s1].mean(axis=1)
    leak_pre = float(np.mean(pre_lv[ON_GATES]) - np.mean(pre_lv[OFF_GATES]))
    leak_tail = float(np.mean(base_lv[ON_GATES]) - np.mean(base_lv[OFF_GATES]))
    b0, b1 = windows["bump"]
    signal = float(np.mean(burst_by_gate[:, b0:b1].mean(axis=1) - base_lv))

    print("\n  Ti:sapph leakage")
    print(f"    during the probe (ON - OFF gates)   {leak_pre:+.6f} V")
    print(f"    in the settled tail (ON - OFF)      {leak_tail:+.6f} V")
    print(f"    readout signal above baseline       {signal:+.6f} V")
    if abs(signal) > 0:
        print(f"    tail leakage as a fraction of signal "
              f"{abs(leak_tail) / abs(signal) * 100:.2f} %")
    if abs(leak_tail) > 0.05 * abs(signal):
        print("    WARNING: the probe's contribution has NOT settled by "
              "readout time. It will inflate both response curves and cancel "
              "in delta_response, so the delta will look fine while the "
              "single-state curves are wrong. Lengthen the gap between probe "
              "and readout, or filter 840-850 nm out of the PD path.")
    elif abs(leak_pre) > 0.05 * abs(signal):
        print("    Ti:sapph is visible to the diode during the probe but has "
              "settled by readout time. Acceptable; keep an eye on it.")
    else:
        print("    no measurable leakage.")

    if do_plot:
        fig, ax = plt.subplots(figsize=(9, 5))
        for g in range(N_GATES):
            ax.plot(np.arange(plan["burst_samples"]), burst_by_gate[g],
                    drawstyle="steps-mid", label=GATE_LABELS[g])
        ax.axvspan(b0 - 0.5, b1 - 0.5, color="tab:green", alpha=0.15,
                   label="bump")
        ax.axvspan(s0 - 0.5, s1 - 0.5, color="tab:gray", alpha=0.15,
                   label="baseline")
        ax.axvspan(p0 - 0.5, p1 - 0.5, color="tab:purple", alpha=0.12,
                   label="pre (Ti:sapph ON)")
        gq0, gq1 = windows.get("gap", (0, 0))
        if gq1 > gq0:
            ax.axvspan(gq0 - 0.5, gq1 - 0.5, color="tab:orange", alpha=0.12,
                       label="gap (Ti:sapph OFF)")
        # Samples are integers; without this matplotlib labels 2.5, 7.5, ...
        # which reads as though there were half-samples.
        ax.set_xticks(np.arange(plan["burst_samples"]))
        ax.set_xlabel("Sample within burst (us from trigger edge)")
        ax.set_ylabel("PD (V)")
        ax.set_title("Burst shape per gate -- check the bands sit on the pulse")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.5)

    return {"plan": plan, "windows": windows, "pd_sign": pd_sign,
            "burst_by_gate": burst_by_gate, "leakage_probe_v": leak_pre,
            "leakage_tail_v": leak_tail, "signal_v": signal}


def _get_pulse_duration_ns(nv_sig, vkey, fallback_ns):
    pulse_durations = getattr(nv_sig, "pulse_durations", None)
    if pulse_durations is None:
        return int(fallback_ns)
    try:
        return int(pulse_durations.get(vkey, fallback_ns))
    except Exception:
        return int(fallback_ns)


# ======================================================================
# LIVE FIGURE
# ======================================================================


def _build_live_figure():
    fig, axes = plt.subplots(4, 1, figsize=(8, 13))
    axes[0].set_title("Ti:sapph singlet scan (PD + DAQ6510)")
    axes[0].set_ylabel("PD signal (V)")
    axes[1].set_ylabel("Ti:sapph-induced contrast")
    axes[2].set_ylabel("delta contrast")
    axes[2].set_xlabel("Ti:sapph wavelength (nm)")
    axes[3].set_ylabel("PD (V)")
    axes[3].set_xlabel("Sample within burst (us from trigger edge)")
    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.5)
    # Errorbar containers cannot be cheaply updated in place, so the axes are
    # cleared and redrawn once per RUN -- not once per wavelength step.
    return fig, axes, {}


def _update_live_figure(wavelengths_nm, axes, handles,
                        ms0_off_mean, ms1_off_mean, ms0_on_mean, ms1_on_mean,
                        ms0_off_ste=None, ms1_off_ste=None,
                        ms0_on_ste=None, ms1_on_ste=None,
                        resp_ms0_mean=None, resp_ms1_mean=None,
                        resp_ms0_ste=None, resp_ms1_ste=None,
                        delta_resp_mean=None, delta_resp_ste=None,
                        burst_by_gate=None, windows=None):
    ax_raw, ax_resp, ax_delta, ax_burst = axes

    ax_raw.clear()
    for m, s, lbl, fmt, col in (
        (ms0_off_mean, ms0_off_ste, "ms=0, OFF", "o-", "tab:blue"),
        (ms1_off_mean, ms1_off_ste, "ms=+-1, OFF", "o-", "tab:orange"),
        (ms0_on_mean, ms0_on_ste, "ms=0, ON", "s--", "tab:blue"),
        (ms1_on_mean, ms1_on_ste, "ms=+-1, ON", "s--", "tab:orange"),
    ):
        ax_raw.errorbar(wavelengths_nm, m, yerr=s, fmt=fmt, capsize=3,
                        label=lbl, color=col)
    ax_raw.set_title("Ti:sapph singlet scan (PD + DAQ6510)")
    ax_raw.set_ylabel("PD signal above baseline (V)")
    ax_raw.grid(True, linestyle="--", alpha=0.5)
    ax_raw.legend(fontsize=8)

    ax_resp.clear()
    if resp_ms0_mean is not None:
        ax_resp.errorbar(wavelengths_nm, resp_ms0_mean, yerr=resp_ms0_ste,
                         fmt="o-", capsize=3,
                         label="(ms0_on - ms0_off)/ms0_off")
    if resp_ms1_mean is not None:
        ax_resp.errorbar(wavelengths_nm, resp_ms1_mean, yerr=resp_ms1_ste,
                         fmt="o-", capsize=3,
                         label="(ms1_on - ms1_off)/ms1_off")
    ax_resp.set_ylabel("Ti:sapph-induced contrast")
    ax_resp.grid(True, linestyle="--", alpha=0.5)
    ax_resp.legend(fontsize=8)

    ax_delta.clear()
    if delta_resp_mean is not None:
        ax_delta.errorbar(wavelengths_nm, delta_resp_mean, yerr=delta_resp_ste,
                          fmt="o-", capsize=3, label="resp(ms+-1) - resp(ms0)")
    ax_delta.axhline(0, color="k", lw=0.8, alpha=0.5)
    ax_delta.set_ylabel("delta contrast")
    ax_delta.set_xlabel("Ti:sapph wavelength (nm)")
    ax_delta.grid(True, linestyle="--", alpha=0.5)
    ax_delta.legend(fontsize=8)

    # The essential diagnostic: were the right samples read?
    ax_burst.clear()
    if burst_by_gate is not None:
        for g in range(N_GATES):
            ax_burst.plot(np.arange(burst_by_gate.shape[1]), burst_by_gate[g],
                          drawstyle="steps-mid", lw=1.0, label=GATE_LABELS[g])
        if windows is not None:
            bands = [(windows["bump"], "bump", "tab:green"),
                     (windows["base"], "baseline", "tab:gray"),
                     (windows["pre"], "pre (Ti:sapph ON)", "tab:purple")]
            gq = windows.get("gap", (0, 0))
            if gq[1] > gq[0]:
                bands.append((gq, "gap (Ti:sapph OFF)", "tab:orange"))
            for (a, b), lbl, col in bands:
                ax_burst.axvspan(a - 0.5, b - 0.5, color=col, alpha=0.15,
                                 label=lbl)
        # Samples are integers; without this matplotlib labels 2.5, 7.5, ...
        ax_burst.set_xticks(np.arange(burst_by_gate.shape[1]))
        ax_burst.legend(fontsize=7, ncol=2)
    ax_burst.set_ylabel("PD (V)")
    ax_burst.set_xlabel("Sample within burst (us from trigger edge)")
    ax_burst.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.pause(0.01)


# ======================================================================
# MAIN
# ======================================================================


def main(
    nv_sig,
    wavelength_start_nm=840,
    wavelength_stop_nm=850,
    num_steps=11,
    num_reps=4096,
    num_runs=5,
    uwave_ind=0,
    uwave_freq_ghz=None,
    uwave_power_dbm=None,
    probe_ns=1_000_000,
    readout_ns=1000,
    pol_ns=None,
    pre_ns=5000,
    post_ns=10000,
    trig_trim_ns=0,
    gap_ns=1000,
    alt_mode=ALT_PER_REP,
    do_plot=True,
    shuffle=True,
    settle_s=0.3,
    # ---- PD / DAQ ----
    vrange=0.1,
    srate=1_000_000,
    offset_v=0.0,
    pd_sign=None,
    digitizer=None,
    reps_per_arm=None,
    max_samples_per_arm=12_000,
    baseline_mode="tail",
    window_override=None,
    prime_reps=32,
    check_edges="first",
    metric_mode="per_run",
):
    """Ti:sapph wavelength sweep with PD + DAQ6510 readout.

    Args:
        num_reps: repetitions per wavelength per run. The default of 4096 is
            the equal-SNR figure derived from your spin-contrast comparison
            (SNR/rep 0.178 on the ensemble vs 0.0208 on a single NV, i.e. 73x
            fewer repetitions for the same total SNR). CAVEAT: that ratio was
            measured on the spin-contrast sequence, not this one. Carrying it
            over is an assumption -- the printed SNR/rep here is what actually
            tests it, so check it on the first run.
        probe_ns: the period is 4 x this and essentially nothing else (99.4%
            of a block at 1 ms). It is the ONLY parameter that meaningfully
            changes scan time. Use calibrate_probe_ns() to find how short it
            can be rather than guessing.
        readout_ns: 1000 by default, matching the spin-contrast measurements
            so their SNR figure carries over. The routine integrates the
            amplifier's whole response bump, so a 1 us pulse does not mean a
            single sample of signal.
        gap_ns: dark gap between the Ti:sapph switching off and the green
            readout starting. The APD sequence had none; a photodiode needs
            one, because without it the only thing separating probe light
            from signal is the amplifier's decay time. 1 us costs 0.1% of the
            period. It also splits the pre-capture into a probe window and a
            gap window, which together measure how fast any leakage decays --
            see the leakage report printed each run.
        trig_trim_ns: SUB-microsecond shift of the trigger, signed, within
            +/-1000 ns. pre_ns moves the trigger only in whole 1 us samples;
            this moves it inside one. Use it to stop a 1 us optical pulse
            straddling two samples -- the DAQ's own trigger latency is an
            unmeasured constant, so the right value is whatever
            calibrate_trigger_trim() measures, not zero by assumption.
            NOTE it cannot close the gap between the green pulse and the PD
            response: that gap is the amplifier's response time, and moving
            the trigger shifts the pulse and the response together.
        pre_ns / post_ns: burst extent before and after the readout. post_ns
            must be long enough for the response to settle or there is no
            baseline -- check_bandwidth() tells you how much you need.
        baseline_mode: 'tail' (default; the settled part of each burst),
            'pre' (the pre-readout window, only valid once leakage is
            confirmed absent), or 'none'.
        NOTE there is no drift compensation and no tracking in this routine.
            Both were removed: a point takes ~17 s now, not ~20 min, so an
            optimize cycle costs more than the measurement it guards. Use
            shuffle=True (the default) so any drift lands as noise across the
            spectrum rather than as a slope, and watch the run-to-run scatter
            against the within-run error bars to tell whether drift matters.

        vrange: 0.1 V. There is no autorange in digitize mode and the
            instrument snaps UP to the next legal range, so 1.0 costs real
            SNR at these signal levels.
        metric_mode: which estimator the PLOT uses -- "per_run" (default;
            form the ratio inside each run, then average, with the error bar
            from the run-to-run spread) or "pooled" (average the gate levels
            over runs first, then form the ratio once, with a jackknife error
            bar). "pooled" avoids the ratio bias that comes from dividing by a
            noisy denominator; "per_run" gives the more direct error bar. BOTH
            are always computed and saved regardless of this setting, under
            plain and `pooled_` keys, so the two can be compared afterwards.
            On this experiment they agree to ~3% of one error bar.
        check_edges: whether to ask the DAQ for relative timestamps.
            They are used only to verify the gate phase -- and they DOUBLE
            the transfer, because fetch() pulls READ,REL. Since transfer
            dominates a long scan, the default "first" verifies on the
            opening arm and then asks for READ alone, halving every transfer
            after it. True keeps them for every arm; False never asks.
            Requires the want_rel patch in pd_daq_counter.py /
            triggered_KEIT_daq6510.py; without it this is silently ignored
            and you simply keep paying for the timestamps.
        window_override: dict to force the burst windows, e.g.
            {"bump": (5, 9), "base": (14, 16)}. Left alone, they are found
            once from a priming capture and then frozen for the whole scan.
    """
    tb.reset_cfm()
    kpl.init_kplotlib()

    pulsegen_server = tb.get_server_pulse_streamer()
    # NOT tb.get_server_counter() -- that is the tagger, which cannot digitize.
    dig = digitizer or get_digitizer(vrange=vrange, srate=srate,
                                     offset_v=offset_v)
    tisapph = tb.get_server_tisapph()
    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))

    if uwave_freq_ghz is None:
        uwave_freq_ghz = float(vsg["frequency"])
    if uwave_power_dbm is None:
        uwave_power_dbm = float(vsg["uwave_power"])

    readout_vkey = VirtualLaserKey.SPIN_READOUT
    spin_pol_vkey = VirtualLaserKey.SPIN_POL
    if pol_ns is None:
        pol_ns = _get_pulse_duration_ns(
            nv_sig, spin_pol_vkey,
            tb.get_virtual_laser_dict(spin_pol_vkey)["duration"])
    pol_ns, readout_ns, probe_ns = int(pol_ns), int(readout_ns), int(probe_ns)

    # Pass the enum NAMES, not the enum objects: LabRAD flattens a
    # VirtualLaserKey to its lowercase value on the way to the pulse gen
    # server, and the sequence's lookup is name-first.
    seq_args = build_seq_args(pol_ns, probe_ns, readout_ns, uwave_ind,
                              spin_pol_vkey, readout_vkey, pre_ns, post_ns,
                              trig_trim_ns=trig_trim_ns, gap_ns=gap_ns,
                              alt_mode=alt_mode)
    seq_args_string = tb.encode_seq_args(seq_args)

    ret = pulsegen_server.stream_load(SEQ_NAME, seq_args_string)
    plan = plan_from_seq_ret(ret)
    if plan is None:
        raise RuntimeError(f"{SEQ_NAME} returned no timing breakdown")

    burst = plan["burst_samples"]
    reps_per_arm, samples_per_arm = _arm_sizing(
        num_reps, burst, reps_per_arm, max_samples_per_arm,
        plan["reps_per_period"])
    # num_reps must be a whole number of streamer periods too, or the last
    # arm would deliver an unequal number of A and B repetitions and the
    # alternation would no longer cancel.
    rpp = int(plan["reps_per_period"])
    if int(num_reps) % rpp:
        num_reps = max(rpp, (int(num_reps) // rpp) * rpp)
        print(f"num_reps rounded to {num_reps} so each pattern gets the same "
              f"count ({rpp} repetitions per streamer period)")
    arms_per_point = int(np.ceil(int(num_reps) / reps_per_arm))

    wavelengths_nm = np.linspace(wavelength_start_nm, wavelength_stop_nm,
                                 num_steps)
    point_s = (int(num_reps) / rpp) * plan["period_ns"] * 1e-9
    total_s = point_s * num_steps * num_runs

    print(f"seq file  = {SEQ_NAME}")
    print(f"seq args  = {seq_args}")
    print(f"freq      = {uwave_freq_ghz} GHz   power = {uwave_power_dbm} dBm")
    print(f"pol       = {pol_ns} ns   probe = {probe_ns} ns   "
          f"read = {readout_ns} ns")
    print(f"period    = {plan['period_ns']} ns "
          f"({plan['period_ns'] * 1e-6:.4f} ms), gates "
          f"{plan['gate_spacing_ns'] * 1e-3:.1f} us apart")
    print(f"probe is {100 * probe_ns / plan['block_ns']:.1f}% of a block -- "
          f"it is the only lever on scan time")
    print(f"burst     = {burst} samples/gate, "
          f"{N_GATES * burst} samples/rep")
    print(f"reps      = {num_reps} x {num_runs} runs x {num_steps} steps")
    print(f"arms      = {reps_per_arm} reps/arm ({samples_per_arm} samples), "
          f"{arms_per_point} arm(s)/point")
    print(f"acquisition {point_s:.1f} s/point, {total_s / 60:.1f} min total "
          f"(plus transfer, settle and tracking)")

    total_samples = int(num_reps) * N_GATES * burst * num_steps * num_runs
    if samples_per_arm > 20_000:
        print(f"NOTE: {total_samples:,} samples will be transferred over the "
              f"whole scan. triggered_KEIT_daq6510.py currently has "
              f"USE_BINARY_TRANSFER = False, so these come back as ASCII -- "
              f"and fetch() pulls READ,REL, so twice that many numbers. On a "
              f"scan this size the transfer can rival the acquisition; "
              f"setting USE_BINARY_TRANSFER = True is the single biggest "
              f"speedup available.")
    if int(num_runs) < 3:
        print("NOTE: num_runs<3 gives poor run-to-run scatter, so those error "
              "bars will be unreliable. The within-run per-repetition error "
              "bars are unaffected.")

    # -------------------- Storage --------------------
    shape = (num_runs, num_steps)
    ms0_off_counts = np.full(shape, np.nan)
    ms0_on_counts = np.full(shape, np.nan)
    ms1_off_counts = np.full(shape, np.nan)
    ms1_on_counts = np.full(shape, np.nan)
    gate_std = np.full((num_runs, num_steps, N_GATES), np.nan)
    gate_n = np.zeros((num_runs, num_steps), dtype=int)
    paired_delta = np.full(shape, np.nan)      # per-rep (on-off) differencing
    paired_delta_ste = np.full(shape, np.nan)
    leakage_v = np.full(shape, np.nan)
    leakage_tail_v = np.full(shape, np.nan)
    leakage_gap_v = np.full(shape, np.nan)
    burst_shapes = np.full((num_runs, num_steps, N_GATES, burst), np.nan)
    snr_per_rep = np.full(shape, np.nan)

    # ---- per-pattern gate levels, the point of alternating ----
    # (runs, steps, pattern, gate) in CANONICAL gate order, pattern 0 = A
    # (Ti:sapph on the late gate of each pair), 1 = B (on the early gate).
    #
    #   resp(A) = true + leakage + drift        resp(B) = true + leakage - drift
    #
    # so the half-sum is the drift-free answer and the half-difference IS the
    # drift -- which is what separates a real Ti:sapph effect from a
    # millisecond-scale baseline slope, because leakage swaps with the pattern
    # and drift does not. In the fixed modes only one slice is filled.
    n_pat = len(PATTERN_LABELS)
    pattern_levels = np.full((num_runs, num_steps, n_pat, N_GATES), np.nan)
    pattern_n = np.zeros((num_runs, num_steps, n_pat), dtype=int)

    timestamp = dm.get_time_stamp()
    windows = None
    bad_arm_total = 0

    fig = axes = handles = None
    if do_plot:
        fig, axes, handles = _build_live_figure()

    def _build_raw_data_dict(elapsed_s_local):
        metrics_local = _compute_all_metrics(
            ms0_off_counts, ms0_on_counts, ms1_off_counts, ms1_on_counts)
        # The other estimator: average the levels over runs, then divide.
        # Saved alongside so the ratio-bias question is answerable from the
        # file rather than by re-deriving it. See pooled_metrics().
        pooled_m, pooled_e = pooled_metrics(
            ms0_off_counts, ms0_on_counts, ms1_off_counts, ms1_on_counts)
        ms0_off_m, ms0_off_s = _nanmean_ste(ms0_off_counts)
        ms1_off_m, ms1_off_s = _nanmean_ste(ms1_off_counts)
        ms0_on_m, ms0_on_s = _nanmean_ste(ms0_on_counts)
        ms1_on_m, ms1_on_s = _nanmean_ste(ms1_on_counts)
        resp_ms0_m, resp_ms0_s = _nanmean_ste(metrics_local["ms0_response"])
        resp_ms1_m, resp_ms1_s = _nanmean_ste(metrics_local["ms1_response"])
        delta_resp_m, delta_resp_s = _nanmean_ste(metrics_local["delta_response"])
        spin_off_m, spin_off_s = _nanmean_ste(metrics_local["spin_contrast_off"])
        spin_on_m, spin_on_s = _nanmean_ste(metrics_local["spin_contrast_on"])
        delta_spin_m, delta_spin_s = _nanmean_ste(
            metrics_local["delta_spin_contrast"])
        return {
            # ---- keys identical to the APD version, so every existing
            # ---- plot_*_from_loaded() helper works on this data unchanged.
            # ---- The *_counts arrays hold VOLTS above baseline, not counts.
            "timestamp": timestamp,
            "elapsed_s": elapsed_s_local,
            "nv_sig": nv_sig,
            "wavelengths_nm": wavelengths_nm.tolist(),
            "num_reps": int(num_reps),
            "num_runs": int(num_runs),
            "uwave_ind": int(uwave_ind),
            "uwave_freq_ghz": float(uwave_freq_ghz),
            "uwave_power_dbm": float(uwave_power_dbm),
            "pol_ns": int(pol_ns),
            "probe_ns": int(probe_ns),
            "readout_ns": int(readout_ns),
            "laser_power": None,
            "ms0_off_counts": ms0_off_counts.tolist(),
            "ms0_on_counts": ms0_on_counts.tolist(),
            "ms1_off_counts": ms1_off_counts.tolist(),
            "ms1_on_counts": ms1_on_counts.tolist(),
            "ms0_off_mean": ms0_off_m.tolist(), "ms0_off_ste": ms0_off_s.tolist(),
            "ms1_off_mean": ms1_off_m.tolist(), "ms1_off_ste": ms1_off_s.tolist(),
            "ms0_on_mean": ms0_on_m.tolist(), "ms0_on_ste": ms0_on_s.tolist(),
            "ms1_on_mean": ms1_on_m.tolist(), "ms1_on_ste": ms1_on_s.tolist(),
            "contrast_ms0_mean": resp_ms0_m.tolist(),
            "contrast_ms0_ste": resp_ms0_s.tolist(),
            "contrast_ms1_mean": resp_ms1_m.tolist(),
            "contrast_ms1_ste": resp_ms1_s.tolist(),
            "delta_contrast_mean": delta_resp_m.tolist(),
            "delta_contrast_ste": delta_resp_s.tolist(),
            "spin_contrast_off_mean": spin_off_m.tolist(),
            "spin_contrast_off_ste": spin_off_s.tolist(),
            "spin_contrast_on_mean": spin_on_m.tolist(),
            "spin_contrast_on_ste": spin_on_s.tolist(),
            "delta_spin_contrast_mean": delta_spin_m.tolist(),
            "delta_spin_contrast_ste": delta_spin_s.tolist(),
            # ---- PD/DAQ additions ----
            "readout_units": "volts_above_baseline",
            "detector": "photodiode + Keithley DAQ6510 digitize",
            "gate_labels": list(GATE_LABELS),
            "gate_std_v": gate_std.tolist(),
            "gate_n": gate_n.tolist(),
            "paired_delta_response": paired_delta.tolist(),
            "paired_delta_response_ste": paired_delta_ste.tolist(),
            "snr_per_rep": snr_per_rep.tolist(),
            "leakage_probe_v": leakage_v.tolist(),
            "leakage_tail_v": leakage_tail_v.tolist(),
            "burst_avg_v": burst_shapes.tolist(),
            # Gate levels split by Ti:sapph pattern: (runs, steps, 2, 4) in
            # CANONICAL gate order. Half-sum = drift-free, half-difference =
            # the drift itself. Only meaningful when alt_mode == 2.
            "pattern_levels_v": pattern_levels.tolist(),
            "pattern_n": pattern_n.tolist(),
            "pattern_labels": {str(k): list(v)
                               for k, v in PATTERN_LABELS.items()},
            "alt_mode": int(plan["alt_mode"]),
            "alt_mode_name": ALT_NAMES[int(plan["alt_mode"])],
            "n_blocks": int(plan["n_blocks"]),
            "reps_per_period": int(plan["reps_per_period"]),
            # Canonical from here on: raw captures are permuted at acquisition
            # so every saved array is already in CANON_LABELS order.
            "gate_order_canonical": True,
            "burst_samples": int(burst),
            "burst_window_bump": list(windows["bump"]) if windows else None,
            "burst_window_base": list(windows["base"]) if windows else None,
            "burst_window_pre": list(windows["pre"]) if windows else None,
            "baseline_mode": baseline_mode,
            "pd_sign": int(pd_sign) if pd_sign is not None else None,
            "vrange": float(vrange),
            "srate": int(srate),
            "pre_ns": int(plan["pre_ns"]),
            "post_ns": int(plan["post_ns"]),
            "gap_ns": int(plan.get("gap_ns", 0)),
            "leakage_gap_v": leakage_gap_v.tolist(),
            "trig_trim_ns": int(plan["trig_trim_ns"]),
            "period_ns": int(plan["period_ns"]),
            "block_ns": int(plan["block_ns"]),
            "rep_pad_ns": int(plan["rep_pad_ns"]),
            "reps_per_arm": int(reps_per_arm),
            "bad_arms": int(bad_arm_total),
            "check_edges": str(check_edges),
            "shuffle": bool(shuffle),
            "settle_s": float(settle_s),
        }

    # Timestamps double the transfer; see check_edges in the docstring.
    _rel_capable = hasattr(dig, "want_rel")
    if _rel_capable:
        dig.want_rel = (check_edges is not False)
        if check_edges == "first":
            print("edge check: timestamps on for the first arm, then off "
                  "(halves every transfer after it)")
        elif check_edges is False:
            print("edge check: OFF for the whole scan -- transfers are halved, "
                  "but a dropped trigger edge will not be caught")
    elif check_edges != "first":
        print("NOTE: this pd_daq_counter.py has no want_rel support, so "
              "timestamps are always fetched and check_edges is ignored. "
              "Patching it halves every transfer.")

    tb.init_safe_stop()
    start_time = time.time()
    _first_point_done = False

    try:
        for run_ind in range(int(num_runs)):
            if tb.safe_stop():
                break
            print(f"\nRun {run_ind + 1}/{num_runs}")

            # NO drift compensation anywhere in this routine, deliberately.
            # Every wavelength point is now ~17 s rather than ~20 min, so an
            # optimize cycle costs more than the measurement it protects. With
            # shuffle=True the sweep order is randomised, so any drift that
            # does occur spreads across the spectrum as noise instead of
            # piling up as a slope -- which is the failure that tracking
            # existed to prevent. Run-to-run scatter is the check: if it
            # exceeds the within-run error bars, drift is real and worth
            # revisiting.
            pulsegen_server.stream_load(SEQ_NAME, seq_args_string)
            sig_gen.set_amp(float(uwave_power_dbm))
            sig_gen.set_freq(float(uwave_freq_ghz))
            sig_gen.uwave_on()

            # Sign and windows are fixed ONCE, on the first run, and frozen
            # for the whole scan. Re-deriving them per wavelength would let
            # the window follow the signal and bias every ratio.
            if windows is None:
                pd_sign, windows, _shape0 = _prime(
                    dig, pulsegen_server, plan, pd_sign, prime_reps,
                    baseline_mode, window_override)
                print(f"  {_describe_windows(windows, plan)}")
                for w in windows["warnings"]:
                    print(f"  WARNING: {w}")
                pulsegen_server.stream_load(SEQ_NAME, seq_args_string)

            sweep_order = np.arange(num_steps)
            if shuffle:
                np.random.shuffle(sweep_order)

            for step_ind in sweep_order:
                if tb.safe_stop():
                    break

                wl_nm = float(wavelengths_nm[step_ind])
                tisapph.set_wavelength_nm(wl_nm)
                time.sleep(settle_s)

                res = acquire_point(dig, pulsegen_server, plan, num_reps,
                                    reps_per_arm, pd_sign, windows,
                                    baseline_mode)
                if res is None:
                    print(f"  wl={wl_nm:.3f} nm | no usable data")
                    continue
                for msg in res["messages"]:
                    print(f"    {msg}")
                bad_arm_total += res["n_bad_arms"]

                # Already in CANON_LABELS order -- acquire_point permutes
                # each repetition by its own pattern, so from here down the
                # wiring is invisible and every formula below is the original.
                v = res["vals"]                      # (n_rep, 4), canonical
                means = np.nanmean(v, axis=0)
                stds = np.nanstd(v, axis=0, ddof=1) if v.shape[0] > 1 else np.zeros(4)

                ms0_off_counts[run_ind, step_ind] = means[0]
                ms0_on_counts[run_ind, step_ind] = means[1]
                ms1_off_counts[run_ind, step_ind] = means[2]
                ms1_on_counts[run_ind, step_ind] = means[3]
                gate_std[run_ind, step_ind] = stds
                gate_n[run_ind, step_ind] = v.shape[0]
                burst_shapes[run_ind, step_ind] = res["burst_avg"]

                # Split the same repetitions by Ti:sapph pattern. Nothing
                # above is affected -- this is a second view of identical data.
                pat = res.get("pattern")
                if pat is not None:
                    for g in range(n_pat):
                        sel = (np.asarray(pat) == g)
                        if sel.any():
                            pattern_levels[run_ind, step_ind, g] = np.nanmean(
                                v[sel], axis=0)
                            pattern_n[run_ind, step_ind, g] = int(sel.sum())

                # Paired differencing: all four gates of one repetition sit
                # inside the same ~4 ms, so common-mode laser drift cancels
                # here instead of averaging in.
                with np.errstate(divide="ignore", invalid="ignore"):
                    d0 = (v[:, 1] - v[:, 0]) / v[:, 0]
                    d1 = (v[:, 3] - v[:, 2]) / v[:, 2]
                    dd = d1 - d0
                dd = dd[np.isfinite(dd)]
                if dd.size > 1:
                    paired_delta[run_ind, step_ind] = float(np.mean(dd))
                    paired_delta_ste[run_ind, step_ind] = float(
                        np.std(dd, ddof=1) / np.sqrt(dd.size))

                # SNR per repetition of the ms0 Ti:sapph response -- the
                # number that tests whether the 73x reps assumption holds.
                raw_d0 = v[:, 1] - v[:, 0]
                if raw_d0.size > 1 and np.std(raw_d0, ddof=1) > 0:
                    snr_per_rep[run_ind, step_ind] = float(
                        np.mean(raw_d0) / np.std(raw_d0, ddof=1))

                pre_lv = np.nanmean(res["pre"], axis=0)
                base_lv = np.nanmean(res["base"], axis=0)
                leakage_v[run_ind, step_ind] = float(
                    np.mean(pre_lv[ON_GATES]) - np.mean(pre_lv[OFF_GATES]))
                leakage_tail_v[run_ind, step_ind] = float(
                    np.mean(base_lv[ON_GATES]) - np.mean(base_lv[OFF_GATES]))
                gap_lv = np.nanmean(res["gap"], axis=0)
                leakage_gap_v[run_ind, step_ind] = float(
                    np.mean(gap_lv[ON_GATES]) - np.mean(gap_lv[OFF_GATES]))

                if (not _first_point_done) and _rel_capable \
                        and check_edges == "first":
                    dig.want_rel = False
                    _first_point_done = True

                m = _compute_all_metrics(means[0], means[1], means[2], means[3])
                pl = pattern_levels[run_ind, step_ind]
                drift = np.nan
                if np.all(np.isfinite(pl)):
                    ma = _compute_all_metrics(*pl[ALT_FIXED_A])
                    mb = _compute_all_metrics(*pl[ALT_FIXED_B])
                    drift = 0.5 * (ma["ms0_response"] - mb["ms0_response"])
                print(f"  wl={wl_nm:.3f} nm | "
                      f"ms0_off={means[0]:.6g} ms0_on={means[1]:.6g} "
                      f"ms1_off={means[2]:.6g} ms1_on={means[3]:.6g} V | "
                      f"resp0={m['ms0_response']:.4e} "
                      f"resp1={m['ms1_response']:.4e} "
                      f"delta={m['delta_response']:.4e} | "
                      f"SNR/rep={snr_per_rep[run_ind, step_ind]:.4f}"
                      + ("" if not np.isfinite(drift)
                         else f" | drift={drift:+.4e}"))


            # ---- end of run ----
            leak = np.nanmean(leakage_v[run_ind])
            leak_gap = np.nanmean(leakage_gap_v[run_ind])
            leak_tail = np.nanmean(leakage_tail_v[run_ind])
            sig_level = np.nanmean(
                [ms0_off_counts[run_ind], ms0_on_counts[run_ind]])
            # Three points on the same decay: probe (Ti:sapph on), gap
            # (gap_ns after it switched off), tail (much later). The ratio
            # between them is what says whether any of it survives to the
            # readout window, which sits between the gap and the tail.
            print(f"  Ti:sapph leakage this run  "
                  f"probe {leak:+.6f} | gap {leak_gap:+.6f} | "
                  f"tail {leak_tail:+.6f} V   (signal {sig_level:.6f} V)")
            if np.isfinite(leak) and np.isfinite(leak_gap) and abs(leak) > 0:
                print(f"    decayed to {100 * abs(leak_gap / leak):.1f}% of "
                      f"its probe value in the {int(plan.get('gap_ns', 0))} ns "
                      f"gap")
            if np.isfinite(leak_tail) and np.isfinite(sig_level) and sig_level:
                if abs(leak_tail) > 0.05 * abs(sig_level):
                    print("  WARNING: the probe has not settled by readout "
                          "time. It inflates BOTH response curves and cancels "
                          "in delta_response -- the delta will look clean "
                          "while the single-state curves are wrong.")

            # ---- what the alternation bought, this run ----
            _report_drift(pattern_levels[run_ind])

            if do_plot:
                sl = slice(None, run_ind + 1)
                ms0_off_m, ms0_off_s = _nanmean_ste(ms0_off_counts[sl])
                ms1_off_m, ms1_off_s = _nanmean_ste(ms1_off_counts[sl])
                ms0_on_m, ms0_on_s = _nanmean_ste(ms0_on_counts[sl])
                ms1_on_m, ms1_on_s = _nanmean_ste(ms1_on_counts[sl])
                if metric_mode == "pooled":
                    # Average the gate levels over runs, THEN divide. Avoids
                    # the bias from dividing by a noisy per-run denominator;
                    # error bars come from leave-one-run-out. See
                    # pooled_metrics().
                    pm, pe = pooled_metrics(
                        ms0_off_counts[sl], ms0_on_counts[sl],
                        ms1_off_counts[sl], ms1_on_counts[sl])
                    resp0_m, resp0_s = pm["ms0_response"], pe["ms0_response"]
                    resp1_m, resp1_s = pm["ms1_response"], pe["ms1_response"]
                    dresp_m, dresp_s = pm["delta_response"], pe["delta_response"]
                else:
                    mr = _compute_all_metrics(
                        ms0_off_counts[sl], ms0_on_counts[sl],
                        ms1_off_counts[sl], ms1_on_counts[sl])
                    resp0_m, resp0_s = _nanmean_ste(mr["ms0_response"])
                    resp1_m, resp1_s = _nanmean_ste(mr["ms1_response"])
                    dresp_m, dresp_s = _nanmean_ste(mr["delta_response"])
                _update_live_figure(
                    wavelengths_nm, axes, handles,
                    ms0_off_m, ms1_off_m, ms0_on_m, ms1_on_m,
                    ms0_off_ste=ms0_off_s, ms1_off_ste=ms1_off_s,
                    ms0_on_ste=ms0_on_s, ms1_on_ste=ms1_on_s,
                    resp_ms0_mean=resp0_m, resp_ms1_mean=resp1_m,
                    resp_ms0_ste=resp0_s, resp_ms1_ste=resp1_s,
                    delta_resp_mean=dresp_m, delta_resp_ste=dresp_s,
                    burst_by_gate=np.nanmean(burst_shapes[run_ind], axis=0),
                    windows=windows)

            # Per-run incremental save -- wrapped so save failures never abort
            # the routine. Each file is a self-contained snapshot through
            # `run_ind`; remaining runs stay NaN.
            try:
                nv_name = getattr(nv_sig, "name", "nv")
                per_run_path = dm.get_file_path(
                    __file__, dm.get_time_stamp(),
                    f"{nv_name}-run{run_ind + 1:03d}",
                    subfolder=f"per_run/{timestamp}-{nv_name}")
                dm.save_raw_data(
                    _build_raw_data_dict(time.time() - start_time),
                    per_run_path)
                print(f"  [per-run save] {per_run_path}")
            except Exception:
                print("  [per-run save] FAILED -- continuing")
                print(traceback.format_exc())

    except Exception:
        print(traceback.format_exc())
        raise
    finally:
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        # PDDaqDigitizer is a module-level singleton, so leaving want_rel off
        # would silently disable the dropped-edge check for anything run later
        # in this session. Put it back.
        if _rel_capable:
            dig.want_rel = True
        tb.reset_cfm()

    elapsed_s = time.time() - start_time
    raw_data = _build_raw_data_dict(elapsed_s)

    ts = dm.get_time_stamp()
    file_path = dm.get_file_path(__file__, ts, getattr(nv_sig, "name", "nv"))
    dm.save_raw_data(raw_data, file_path)
    if fig is not None:
        dm.save_figure(fig, file_path)

    print(f"\nSaved data to {file_path}")
    print(f"Elapsed time = {elapsed_s:.1f} s "
          f"({elapsed_s / max(total_s, 1e-9):.2f}x the bare acquisition time)")
    if bad_arm_total:
        print(f"WARNING: {bad_arm_total} arm(s) were discarded. Run "
              f"check_gate_timing() -- the trigger model may not be keeping "
              f"up with the gate spacing.")
    med_snr = np.nanmedian(snr_per_rep)
    if np.isfinite(med_snr):
        print(f"median SNR per repetition = {med_snr:.4f} "
              f"-> {med_snr * np.sqrt(int(num_reps)):.1f} per point per run")

    if do_plot and fig is not None:
        plt.show(block=False)
        plt.pause(0.5)

    return raw_data


# ======================================================================
# CALIBRATION -- the probe is the whole period, so this is where scan
# time actually comes from
# ======================================================================


def calibrate_probe_ns(nv_sig, wavelength_nm, probe_list_ns=None,
                       num_reps=4096, num_runs=3, uwave_ind=0,
                       readout_ns=1000, pol_ns=None, pre_ns=5000,
                       post_ns=10000, gap_ns=1000, alt_mode=ALT_PER_REP,
                       uwave_freq_ghz=None,
                       uwave_power_dbm=None, vrange=0.1, srate=1_000_000,
                       pd_sign=None, digitizer=None, settle_s=1.0,
                       do_plot=True, **main_kwargs):
    """Measure the singlet response against probe duration, at ONE wavelength.

    The period is 4 x probe_ns and essentially nothing else -- at the 1 ms
    default the probe is 99.4% of a block. Shortening every other parameter
    to zero would buy 0.6%. So this is the only measurement that meaningfully
    shortens the scan, and it is a measurement rather than a guess: run it at
    the wavelength where you already see the largest delta_response, and read
    off where the response stops growing.

    Halving the probe halves the whole scan. Going 1 ms -> 100 us takes the
    15 min scan to under 2 min.

    NOTE the crossover: gate spacing is ~probe_ns, and below roughly 100 us
    the DAQ trigger model may not re-arm between gates. That failure is loud
    (arms get discarded and the routine says so), but if you land there you
    need the free-running + fold approach from spin_contrast_simple_pd.py
    rather than this per-gate scheme.
    """
    if probe_list_ns is None:
        probe_list_ns = [1_000_000, 500_000, 200_000, 100_000, 50_000, 20_000]

    results = []
    for probe in probe_list_ns:
        print(f"\n{'=' * 62}\nprobe_ns = {probe} "
              f"({probe * 1e-6:.3f} ms) -> period ~{4 * probe * 1e-6:.3f} ms"
              f"\n{'=' * 62}")
        try:
            data = main(
                nv_sig,
                wavelength_start_nm=wavelength_nm,
                wavelength_stop_nm=wavelength_nm,
                num_steps=1,
                num_reps=num_reps, num_runs=num_runs, uwave_ind=uwave_ind,
                uwave_freq_ghz=uwave_freq_ghz, uwave_power_dbm=uwave_power_dbm,
                probe_ns=int(probe), readout_ns=readout_ns, pol_ns=pol_ns,
                pre_ns=pre_ns, post_ns=post_ns, gap_ns=gap_ns,
                vrange=vrange, srate=srate,
                pd_sign=pd_sign, digitizer=digitizer, settle_s=settle_s,
                shuffle=False, do_plot=False, **main_kwargs)
        except Exception:
            print(traceback.format_exc())
            print(f"probe_ns={probe} failed -- continuing")
            continue
        results.append({
            "probe_ns": int(probe),
            "period_ns": data["period_ns"],
            "delta_response": float(np.asarray(data["delta_contrast_mean"])[0]),
            "delta_response_ste": float(np.asarray(data["delta_contrast_ste"])[0]),
            "ms0_response": float(np.asarray(data["contrast_ms0_mean"])[0]),
            "ms1_response": float(np.asarray(data["contrast_ms1_mean"])[0]),
            "snr_per_rep": float(np.nanmedian(data["snr_per_rep"])),
            "bad_arms": int(data["bad_arms"]),
        })
        r = results[-1]
        print(f"  delta_response = {r['delta_response']:.4e} "
              f"+/- {r['delta_response_ste']:.2e}   "
              f"SNR/rep = {r['snr_per_rep']:.4f}   "
              f"bad arms = {r['bad_arms']}")

    if do_plot and results:
        probes = np.array([r["probe_ns"] for r in results]) * 1e-6
        delta = np.array([r["delta_response"] for r in results])
        derr = np.array([r["delta_response_ste"] for r in results])
        fig, axes = plt.subplots(2, 1, figsize=(7, 8), sharex=True)
        axes[0].errorbar(probes, delta, yerr=derr, fmt="o-", capsize=3)
        axes[0].set_ylabel("delta response")
        axes[0].set_title(f"Probe calibration at {wavelength_nm:.2f} nm")
        axes[0].grid(True, linestyle="--", alpha=0.5)
        scan_min = (np.array([r["period_ns"] for r in results]) * 1e-9
                    * num_reps * 11 * 5 / 60)
        axes[1].plot(probes, scan_min, "s--", color="seagreen")
        axes[1].set_ylabel("11-step, 5-run scan (min)")
        axes[1].set_xlabel("probe (ms)")
        axes[1].set_xscale("log")
        axes[1].grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.5)

    return results


def calibrate_trigger_trim(nv_sig, trims_ns=None, num_reps=400, uwave_ind=0,
                           probe_ns=1_000_000, readout_ns=1000, pol_ns=None,
                           pre_ns=5000, post_ns=10000, gap_ns=1000,
                           alt_mode=ALT_PER_REP, vrange=0.1,
                           srate=1_000_000, uwave_freq_ghz=None,
                           uwave_power_dbm=None, pd_sign=None, digitizer=None,
                           do_plot=True):
    """Find the sub-microsecond trigger offset that measures the flash best.

    WHAT THIS CAN AND CANNOT FIX
    ----------------------------
    It CANNOT bring the PD response closer to the green pulse. That lag is the
    transimpedance amplifier's response time; moving the trigger shifts the
    pulse and the response together and changes nothing between them.

    What it CAN fix is where the 1 us sample boundaries fall relative to the
    1 us optical pulse. The DAQ's own trigger latency is an unmeasured
    hardware constant. If it happens to be a few hundred nanoseconds, the
    light is split across two samples instead of landing inside one, and you
    pay for that in every measurement afterwards. pre_ns cannot correct it --
    it only moves the trigger in whole samples.

    Expect a modest effect while the amplifier is slow: it already spreads the
    pulse over ~3 us, so shifting the grid within one sample mostly moves
    signal between neighbouring samples rather than concentrating it. The
    calibration matters much more if the front end ever gets faster.

    Runs the same sequence at each trim and reports the measured
    signal-to-noise per repetition -- not the peak height. A taller peak with
    proportionally more noise is not an improvement, and only the SNR says
    which is which.

    Returns a list of dicts, one per trim, and marks the best.
    """
    kpl.init_kplotlib()
    if trims_ns is None:
        trims_ns = list(range(-800, 801, 200))

    pulsegen_server = tb.get_server_pulse_streamer()
    dig = digitizer or get_digitizer(vrange=vrange, srate=srate)
    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))

    readout_vkey = VirtualLaserKey.SPIN_READOUT
    spin_pol_vkey = VirtualLaserKey.SPIN_POL
    if pol_ns is None:
        pol_ns = _get_pulse_duration_ns(
            nv_sig, spin_pol_vkey,
            tb.get_virtual_laser_dict(spin_pol_vkey)["duration"])

    sig_gen.set_amp(float(uwave_power_dbm if uwave_power_dbm is not None
                          else vsg["uwave_power"]))
    sig_gen.set_freq(float(uwave_freq_ghz if uwave_freq_ghz is not None
                           else vsg["frequency"]))
    sig_gen.uwave_on()

    results = []
    try:
        for trim in trims_ns:
            args = build_seq_args(pol_ns, probe_ns, readout_ns, uwave_ind,
                                  spin_pol_vkey, readout_vkey, pre_ns,
                                  post_ns, trig_trim_ns=trim, gap_ns=gap_ns,
                                  alt_mode=alt_mode)
            ret = pulsegen_server.stream_load(SEQ_NAME, tb.encode_seq_args(args))
            plan = plan_from_seq_ret(ret)

            # Windows are re-found at each trim on purpose: the whole point is
            # that the flash moves within the burst, so a frozen window would
            # measure the trim rather than the alignment.
            sign, windows, shape = _prime(dig, pulsegen_server, plan, pd_sign,
                                          64, "tail")
            pulsegen_server.stream_load(SEQ_NAME, tb.encode_seq_args(args))
            reps_per_arm, _ = _arm_sizing(num_reps, plan["burst_samples"])
            res = acquire_point(dig, pulsegen_server, plan, num_reps,
                                reps_per_arm, sign, windows, "tail")
            if res is None:
                print(f"  trim {trim:+5d} ns: capture failed")
                continue

            v = res["vals"]                       # (n_rep, 4)
            level = float(np.nanmean(v))
            noise = float(np.nanmean(np.nanstd(v, axis=0, ddof=1)))
            snr = level / noise if noise > 0 else np.nan
            peak = float(np.max(res["burst_avg"].mean(axis=0)
                                - res["burst_avg"][:, windows["base"][0]:
                                                   windows["base"][1]].mean()))
            results.append({
                "trim_ns": int(trim), "signal_v": level, "noise_v": noise,
                "snr_per_rep": snr, "peak_v": peak,
                "bump": tuple(windows["bump"]),
                "n_bump": windows["bump"][1] - windows["bump"][0],
            })
            print(f"  trim {trim:+5d} ns: signal {level:.6f} V   "
                  f"noise {noise:.6f} V   SNR/rep {snr:6.3f}   "
                  f"bump {windows['bump']} ({results[-1]['n_bump']} samples)")
    finally:
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        tb.reset_cfm()

    if not results:
        print("no usable points")
        return results

    best = max(results, key=lambda r: (r["snr_per_rep"]
                                       if np.isfinite(r["snr_per_rep"])
                                       else -np.inf))
    base = next((r for r in results if r["trim_ns"] == 0), None)
    print("\n" + "=" * 62)
    print(f"  best trim_ns = {best['trim_ns']:+d}  "
          f"(SNR/rep {best['snr_per_rep']:.3f}, bump {best['bump']})")
    if base and np.isfinite(base["snr_per_rep"]) and base["snr_per_rep"] > 0:
        gain = best["snr_per_rep"] / base["snr_per_rep"]
        print(f"  vs trim_ns = 0:  {gain:.3f}x "
              f"({100 * (gain - 1):+.1f}%)")
        if gain < 1.05:
            print("  -- under 5%, which is what to expect while the amplifier "
                  "spreads the pulse over several samples. Not worth chasing; "
                  "leave trig_trim_ns at 0.")
        else:
            print(f"  -- worth taking. Pass trig_trim_ns={best['trim_ns']} "
                  f"to main().")
    print("=" * 62)

    if do_plot:
        t = np.array([r["trim_ns"] for r in results])
        fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
        axes[0].plot(t, [r["snr_per_rep"] for r in results], "o-",
                     color="seagreen")
        axes[0].axvline(best["trim_ns"], color="k", ls=":", alpha=.6)
        axes[0].set_ylabel("SNR per repetition")
        axes[0].set_title("Trigger trim calibration")
        axes[0].grid(True, ls="--", alpha=.5)
        axes[1].plot(t, [1e3 * r["signal_v"] for r in results], "o-",
                     label="signal (mV)")
        axes[1].plot(t, [1e3 * r["noise_v"] for r in results], "s--",
                     label="noise (mV)")
        axes[1].set_xlabel("trig_trim_ns  (positive = trigger fires earlier)")
        axes[1].set_ylabel("mV")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, ls="--", alpha=.5)
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.5)

    return results


def _predict_scan_s(reps, fit, plan, num_runs, num_steps, settle_s=0.3,
                    optimize_s=20.0, max_samples_per_arm=400_000):
    """Wall-clock estimate for a full scan, from a measured transfer fit."""
    a, b = fit["arm_overhead_s"], fit["s_per_sample"]
    per_rep = N_GATES * plan["burst_samples"]
    rpp = int(plan.get("reps_per_period", 1))
    reps_per_arm, _ = _arm_sizing(reps, plan["burst_samples"], None,
                                  max_samples_per_arm, rpp)
    arms = int(np.ceil(reps / reps_per_arm))
    # One streamer period carries rpp repetitions, so the wall-clock time is
    # set by the period COUNT, not the repetition count.
    acq = (reps / rpp) * plan["period_ns"] * 1e-9
    xfer = arms * a + b * reps * per_rep
    pts = num_runs * num_steps
    return pts * (acq + xfer + settle_s) + num_runs * optimize_s, acq, xfer


def benchmark_transfer(nv_sig=None, rep_list=None, target_min=20.0,
                       num_runs=5, num_steps=11, uwave_ind=0,
                       probe_ns=1_000_000, readout_ns=1000, pol_ns=None,
                       pre_ns=5000, post_ns=10000, trig_trim_ns=0,
                       gap_ns=1000, alt_mode=ALT_PER_REP,
                       vrange=1.0, srate=1_000_000, settle_s=0.3,
                       optimize_s=20.0, digitizer=None, do_plot=True):
    """Measure how fast this DAQ actually hands data back, then size a scan.

    Acquisition time is exactly reps x period -- arithmetic, no measurement
    needed. Everything on top of that is the transfer, and NOTHING in this
    codebase predicts it: it depends on the link, on how the instrument
    formats readings, and on whether USE_BINARY_TRANSFER is set in
    triggered_KEIT_daq6510.py. So it has to be measured once, here.

    Captures at several sizes, subtracts the known acquisition time from each,
    and fits

        transfer_s = arm_overhead + rate * n_samples

    The two terms matter separately: a large fixed overhead per arm argues for
    fewer, bigger arms; a large per-sample rate argues for trimming post_ns or
    turning on binary transfer.

    Then it solves the question you actually have -- how many repetitions fit
    in `target_min` minutes -- instead of guessing at it.

    Takes a couple of minutes. MW is left off; timing does not depend on it.
    """
    kpl.init_kplotlib()
    if rep_list is None:
        rep_list = [200, 800, 900, 1000, 1100, 1200]

    pulsegen_server = tb.get_server_pulse_streamer()
    dig = digitizer or get_digitizer(vrange=vrange, srate=srate)

    readout_vkey = VirtualLaserKey.SPIN_READOUT
    spin_pol_vkey = VirtualLaserKey.SPIN_POL
    if pol_ns is None:
        pol_ns = (2000 if nv_sig is None else _get_pulse_duration_ns(
            nv_sig, spin_pol_vkey,
            tb.get_virtual_laser_dict(spin_pol_vkey)["duration"]))

    args = build_seq_args(pol_ns, probe_ns, readout_ns, uwave_ind,
                          spin_pol_vkey, readout_vkey, pre_ns, post_ns,
                          trig_trim_ns=trig_trim_ns, gap_ns=gap_ns,
                          alt_mode=alt_mode)
    ret = pulsegen_server.stream_load(SEQ_NAME, tb.encode_seq_args(args))
    plan = plan_from_seq_ret(ret)
    burst = plan["burst_samples"]
    period_s = plan["period_ns"] * 1e-9
    n_blocks = int(plan["n_blocks"])
    rpp = int(plan["reps_per_period"])

    print(f"\nperiod {period_s * 1e3:.4f} ms ({rpp} rep(s)), burst {burst} "
          f"samples, {N_GATES * burst} samples per repetition\n")
    print(f"{'reps':>7} {'samples':>10} {'wall':>8} {'acq':>8} "
          f"{'transfer':>9} {'rate':>14}")
    print("-" * 60)

    rows = []
    for reps in rep_list:
        n_per = max(1, int(reps) // rpp)
        reps = n_per * rpp
        n_samp = n_blocks * n_per * burst
        acq = n_per * period_s
        dig.timeout_s = float(max(30.0, 20.0 * acq + 120.0))
        t0 = time.time()
        dig.arm(num_triggers=n_blocks * n_per, samples_per_trigger=burst)
        pulsegen_server.stream_start(int(n_per))
        traces = dig.read_traces()
        wall = time.time() - t0
        if traces is None:
            print(f"{reps:>7} {n_samp:>10,}   capture failed -- skipped")
            continue
        xfer = max(wall - acq, 1e-6)
        rows.append({"reps": reps, "n_samples": n_samp, "wall_s": wall,
                     "acq_s": acq, "transfer_s": xfer,
                     "samples_per_s": n_samp / xfer})
        print(f"{reps:>7} {n_samp:>10,} {wall:>7.1f}s {acq:>7.1f}s "
              f"{xfer:>8.1f}s {n_samp / xfer:>10,.0f}/s")

    if len(rows) < 2:
        print("\nneed at least two successful sizes to fit; try smaller reps")
        return {"rows": rows, "fit": None}

    # transfer_s = a + b * n_samples
    x = np.array([r["n_samples"] for r in rows], dtype=float)
    y = np.array([r["transfer_s"] for r in rows], dtype=float)
    b, a = np.polyfit(x, y, 1)
    a = max(float(a), 0.0)
    fit = {"arm_overhead_s": a, "s_per_sample": float(b),
           "samples_per_s": (1.0 / b) if b > 0 else np.inf}

    print(f"\n  fixed overhead per arm : {a:.2f} s")
    print(f"  sustained rate         : {fit['samples_per_s']:,.0f} samples/s")

    # Is the transfer or the acquisition the bottleneck?
    acq_rate = n_blocks * burst / period_s       # samples produced per second
    ratio = acq_rate / fit["samples_per_s"]
    print(f"  the sequence produces  : {acq_rate:,.0f} samples/s")
    if ratio > 1:
        print(f"  -> TRANSFER BOUND. It is {ratio:.1f}x slower than "
              f"acquisition, so most of your scan is spent moving data.\n"
              f"     Set USE_BINARY_TRANSFER = True in "
              f"triggered_KEIT_daq6510.py -- this is exactly what it is for.\n"
              f"     Trimming post_ns also helps, proportionally.")
    else:
        print(f"  -> acquisition bound ({1 / ratio:.1f}x headroom). "
              f"Transfer is not your limit; more reps cost only real time.")

    # ---- solve for the target ----
    pts = num_runs * num_steps
    print(f"\n  predicted wall clock for {num_runs} runs x {num_steps} steps:")
    print(f"  {'reps':>7} {'acquisition':>12} {'transfer':>10} {'total':>10}")
    print("  " + "-" * 44)
    grid = [1024, 2048, 4096, 6000, 8192, 10000, 12000, 16384, 20000]
    for reps in grid:
        tot, acq, xfer = _predict_scan_s(reps, fit, plan, num_runs, num_steps,
                                         settle_s, optimize_s)
        print(f"  {reps:>7} {pts * acq / 60:>9.1f} min "
              f"{pts * xfer / 60:>7.1f} min {tot / 60:>7.1f} min")

    target_s = float(target_min) * 60.0
    best, best_t = None, None
    for reps in range(256, 200_001, 256):
        tot, _, _ = _predict_scan_s(reps, fit, plan, num_runs, num_steps,
                                    settle_s, optimize_s)
        if tot <= target_s:
            best, best_t = reps, tot
        else:
            break
    print("\n" + "=" * 60)
    if best is None:
        print(f"  even 256 reps exceeds {target_min:.0f} min -- the fixed "
              f"overhead dominates. Reduce num_steps or num_runs.")
    else:
        print(f"  for a {target_min:.0f} min scan:  num_reps = {best}")
        print(f"  predicted total {best_t / 60:.1f} min   "
              f"(SNR {(best / 4096) ** 0.5:.2f}x vs 4096 reps)")
    print("=" * 60)

    if do_plot and rows:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(x * 1e-6, y, "o", ms=8, color="steelblue", label="measured")
        xs = np.linspace(0, x.max() * 1.1, 50)
        ax.plot(xs * 1e-6, a + b * xs, "--", color="k", alpha=.7,
                label=f"{fit['samples_per_s']:,.0f} samples/s")
        ax.set_xlabel("samples transferred (millions)")
        ax.set_ylabel("transfer time (s)")
        ax.set_title("DAQ transfer rate")
        ax.grid(True, ls="--", alpha=.5)
        ax.legend(fontsize=9)
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.5)

    return {"rows": rows, "fit": fit, "target_reps": best,
            "plan": plan}


def analyze_snr(raw_data, target_snr=3.0, verbose=True):
    """Quantify the SNR of a finished scan, and say what it implies.

    Answers four separate questions that are easy to conflate:

      1. How well is the READOUT LEVEL measured?  Per-repetition scatter on
         each gate.  This is an apparatus number -- it says nothing about
         whether the Ti:sapph is doing anything.
      2. How well is the RESPONSE measured?  Two independent estimates:
         WITHIN-run (from per-repetition scatter, thousands of samples) and
         RUN-TO-RUN (from the scatter of the run means, only a handful).
      3. Do those two agree?  They should.  If run-to-run scatter is much
         larger than the per-repetition statistics predict, something moved
         between runs that the repetitions could not see -- drift.  With the
         tracking removed from this routine, THIS is the check that tells you
         whether that was the right call.
      4. How many repetitions would a given SNR need?  Noise falls as
         sqrt(N), so this is a direct extrapolation from what you measured.

    Accepts the dict returned by main(), or one loaded with dm.get_raw_data().
    """
    g = lambda k: np.asarray(raw_data[k], dtype=float)
    ms0_off, ms0_on = g("ms0_off_counts"), g("ms0_on_counts")
    ms1_off, ms1_on = g("ms1_off_counts"), g("ms1_on_counts")
    n_runs, n_steps = ms0_off.shape
    reps = int(raw_data.get("num_reps", 0))
    gate_std = (np.asarray(raw_data["gate_std_v"], dtype=float)
                if "gate_std_v" in raw_data else None)
    gate_n = (np.asarray(raw_data["gate_n"], dtype=float)
              if "gate_n" in raw_data else None)

    metrics = _compute_all_metrics(ms0_off, ms0_on, ms1_off, ms1_on)
    delta = metrics["delta_response"]                     # (runs, steps)
    delta_mean = float(np.nanmean(delta))

    # ---- run-to-run: the scatter of the run means ----
    per_step = np.nanmean(delta, axis=0)                  # (steps,)
    n_ok = int(np.sum(np.isfinite(delta[:, 0]))) if n_steps else 0
    run_to_run = (float(np.nanstd(np.nanmean(delta, axis=1), ddof=1)
                        / np.sqrt(max(n_ok, 1)))
                  if n_runs > 1 else np.nan)

    # ---- within-run: propagate the per-repetition scatter ----
    within = np.nan
    level_snr = np.nan
    if gate_std is not None and gate_n is not None:
        lv = np.stack([ms0_off, ms0_on, ms1_off, ms1_on], axis=-1)
        sem = gate_std / np.sqrt(np.maximum(gate_n[..., None], 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b, c, d = (lv[..., 0], lv[..., 1], lv[..., 2], lv[..., 3])
            sa, sb, sc, sd = (sem[..., 0], sem[..., 1], sem[..., 2], sem[..., 3])
            var_r0 = (b / a**2)**2 * sa**2 + (1 / a)**2 * sb**2
            var_r1 = (d / c**2)**2 * sc**2 + (1 / c)**2 * sd**2
            var_delta = var_r0 + var_r1
            # averaging over every run and step
            within = float(np.sqrt(np.nansum(var_delta)) / np.sum(np.isfinite(var_delta)))
            level_snr = float(np.nanmean(lv / np.maximum(gate_std, 1e-15)))

    paired = (np.asarray(raw_data["paired_delta_response_ste"], dtype=float)
              if "paired_delta_response_ste" in raw_data else None)
    paired_err = (float(np.sqrt(np.nansum(paired**2)) / np.sum(np.isfinite(paired)))
                  if paired is not None and np.any(np.isfinite(paired)) else np.nan)

    best_err = paired_err if np.isfinite(paired_err) else within
    snr = abs(delta_mean) / best_err if best_err and np.isfinite(best_err) else np.nan

    out = {
        "num_reps": reps, "num_runs": n_runs, "num_steps": n_steps,
        "delta_response": delta_mean,
        "err_within_run": best_err,
        "err_run_to_run": run_to_run,
        "snr": snr,
        "level_snr_per_rep": level_snr,
        "drift_ratio": (run_to_run / best_err
                        if best_err and np.isfinite(run_to_run) else np.nan),
    }

    # ---- how many reps for a target SNR ----
    if np.isfinite(snr) and snr > 0:
        out["reps_for_target"] = int(np.ceil(reps * (target_snr / snr)**2))
    else:
        out["reps_for_target"] = None

    if not verbose:
        return out

    print("\n" + "=" * 64)
    print(f"SNR REPORT   {reps} reps x {n_runs} runs x {n_steps} step(s)")
    print("=" * 64)
    if np.isfinite(level_snr):
        print(f"  readout level, per repetition   SNR = {level_snr:7.2f}")
        print( "     (how well one repetition measures brightness --")
        print( "      an apparatus number, not a result)")
    print("-" * 64)
    print(f"  delta_response                  = {delta_mean:+.5e}")
    if np.isfinite(best_err):
        print(f"    +/- {best_err:.2e}   (within-run, from per-rep scatter)")
    if np.isfinite(run_to_run):
        print(f"    +/- {run_to_run:.2e}   (run-to-run, {n_runs} runs)")
    print("-" * 64)
    if np.isfinite(snr):
        print(f"  SNR on delta_response           = {snr:7.2f}")
        if snr < 2:
            print("     -> NOT a detection. The response is within noise.")
        elif snr < 3:
            print("     -> marginal. Do not read a spectrum into this yet.")
        else:
            print("     -> real signal.")
    if np.isfinite(best_err):
        print(f"  smallest response you could see at 3 sigma: "
              f"{3 * best_err:.2e}")
    print("-" * 64)

    r = out["drift_ratio"]
    if np.isfinite(r):
        print(f"  DRIFT CHECK   run-to-run / within-run = {r:.2f}")
        if r < 1.5:
            print("     -> consistent. The repetitions predict the run-to-run")
            print("        scatter, so nothing is moving between runs and")
            print("        removing the tracking cost you nothing.")
        elif r < 3:
            print("     -> mild excess. Something drifts between runs, but")
            print("        shuffle=True spreads it across the spectrum as")
            print("        noise rather than a slope. Watch it.")
        else:
            print("     -> REAL DRIFT. Run-to-run scatter is far larger than")
            print("        the repetitions predict. More reps will NOT help;")
            print("        the noise is not statistical. Use more runs (they")
            print("        average the drift) or put the tracking back.")
    else:
        print("  DRIFT CHECK   needs num_runs >= 3")
    print("-" * 64)

    if out["reps_for_target"]:
        n = out["reps_for_target"]
        per = raw_data.get("period_ns", 4.08e6) * 1e-9
        scan = n * n_runs * max(n_steps, 1) * per
        print(f"  for SNR {target_snr:.0f} you would need "
              f"{n:,} reps  ({n / max(reps,1):.2f}x)")
        print(f"    at {n_steps} step(s) x {n_runs} runs that is "
              f"{scan / 60:.1f} min of acquisition")
        print(f"    at 11 steps x {n_runs} runs: "
              f"{n * n_runs * 11 * per / 60:.1f} min")
    print("=" * 64 + "\n")
    return out


# ======================================================================
# OFFLINE PLOTTING
#
# The saved keys match the APD version exactly, so plot_raw_counts_from_loaded,
# plot_spin_contrast_from_loaded, plot_tisapph_response_from_loaded,
# plot_ms_contrast_from_loaded and combine_tisapph_raw_data all work on this
# data unchanged -- import them from the APD module. Only the two below need
# PD-specific handling.
# ======================================================================


def plot_live_style_from_loaded(raw_data):
    """Reproduce the live figure from a saved raw_data dict."""
    g = lambda k: np.asarray(raw_data[k], dtype=float)
    wl = g("wavelengths_nm")
    burst = raw_data.get("burst_avg_v")
    burst_by_gate = None
    if burst is not None:
        b = np.asarray(burst, dtype=float)
        if b.ndim == 4:
            burst_by_gate = np.nanmean(b.reshape(-1, *b.shape[2:]), axis=0)
    windows = None
    if raw_data.get("burst_window_bump"):
        windows = {"bump": tuple(raw_data["burst_window_bump"]),
                   "base": tuple(raw_data["burst_window_base"]),
                   "pre": tuple(raw_data["burst_window_pre"])}

    fig, axes, _ = _build_live_figure()
    _update_live_figure(
        wl, axes, {},
        g("ms0_off_mean"), g("ms1_off_mean"), g("ms0_on_mean"), g("ms1_on_mean"),
        ms0_off_ste=g("ms0_off_ste"), ms1_off_ste=g("ms1_off_ste"),
        ms0_on_ste=g("ms0_on_ste"), ms1_on_ste=g("ms1_on_ste"),
        resp_ms0_mean=g("contrast_ms0_mean"), resp_ms1_mean=g("contrast_ms1_mean"),
        resp_ms0_ste=g("contrast_ms0_ste"), resp_ms1_ste=g("contrast_ms1_ste"),
        delta_resp_mean=g("delta_contrast_mean"),
        delta_resp_ste=g("delta_contrast_ste"),
        burst_by_gate=burst_by_gate, windows=windows)
    return fig


def rewindow_from_loaded(raw_data, bump=None, base=None):
    """Re-integrate a saved scan with different burst windows.

    Only the averaged burst SHAPE is saved, not every repetition, so this
    recovers the four gate levels and every ratio derived from them -- but not
    the per-repetition scatter. It is the check to run when the burst-shape
    plot shows the automatic window sitting slightly off the response.
    """
    b = np.asarray(raw_data["burst_avg_v"], dtype=float)   # (runs, steps, 4, n)

    # Files written before gate canonicalisation stored the burst shapes in
    # RAW gate order. With the reversed wiring that swaps on and off, so a
    # re-window of such a file would silently invert every response. Anything
    # saved by this revision carries gate_order_canonical.
    if not raw_data.get("gate_order_canonical", False):
        labels = tuple(raw_data.get("gate_labels", CANON_LABELS))
        if tuple(labels) != CANON_LABELS and set(labels) == set(CANON_LABELS):
            perm = [labels.index(n) for n in CANON_LABELS]
            b = np.take(b, perm, axis=-2)
            print(f"legacy file: burst shapes reordered "
                  f"{list(labels)} -> {list(CANON_LABELS)}")

    bump = tuple(bump or raw_data["burst_window_bump"])
    base = tuple(base or raw_data["burst_window_base"])
    lv = (b[..., bump[0]:bump[1]].mean(axis=-1)
          - b[..., base[0]:base[1]].mean(axis=-1))         # (runs, steps, 4)
    m = _compute_all_metrics(lv[..., 0], lv[..., 1], lv[..., 2], lv[..., 3])
    out = {"ms0_off": lv[..., 0], "ms0_on": lv[..., 1],
           "ms1_off": lv[..., 2], "ms1_on": lv[..., 3],
           "bump": bump, "base": base}
    for k, v in m.items():
        mean, ste = _nanmean_ste(v)
        out[k + "_mean"], out[k + "_ste"] = mean, ste
    return out


def analyze_drift(raw_data, do_print=True):
    """Read the drift/leakage split out of a saved alternating scan.

    Only meaningful for a file taken with alt_mode=2; anything else has one
    pattern and nothing to difference.
    """
    if "pattern_levels_v" not in raw_data:
        raise KeyError(
            "this file has no pattern_levels_v -- it predates alternation, "
            "or was taken with alt_mode 0/1 where there is only one order")
    pl = np.asarray(raw_data["pattern_levels_v"], dtype=float)
    if not np.all(np.isfinite(pl)):
        n_ok = int(np.sum(np.all(np.isfinite(pl), axis=(-2, -1))))
        if n_ok == 0:
            raise ValueError(
                f"no point in this file has both patterns filled "
                f"(alt_mode={raw_data.get('alt_mode')}, "
                f"{raw_data.get('alt_mode_name', '?')})")
    d = split_drift(pl)
    if do_print:
        _report_drift(pl, indent="")
    return d