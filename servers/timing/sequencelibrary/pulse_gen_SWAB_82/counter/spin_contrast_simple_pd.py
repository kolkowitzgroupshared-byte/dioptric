# -*- coding: utf-8 -*-
"""
Spin-contrast sequence for ANALOG photodiode readout with a Keithley DAQ6510
in DIGITIZE mode (1 MS/s, 1 us aperture).

This is the PD/DAQ counterpart of spin_contrast_simple.py, produced by
applying exactly the same transformations that took rabi.py -> rabi_pd.py.
Drop it in the same directory as those; seq_file = "spin_contrast_simple_pd.py".

Two experiments per period:
    first half  = reference (MW OFF)
    second half = signal    (MW ON, one pi pulse)

WHAT IS DIFFERENT FROM spin_contrast_simple.py, AND WHY
-------------------------------------------------------
1.  No APD gate.  The DAQ is not gated -- once triggered it free-runs at
    1 MS/s.  The two readout windows are cut out of the recorded trace by
    array index afterwards, in the routine, not by hardware here.

2.  ONE trigger edge per period, at t = 0, with NO delay compensation.  The
    DAQ is armed for a SINGLE edge and then digitizes straight through many
    repetitions; every edge after the first is ignored.  Per-repetition
    re-arming is impossible at a ~30 us period -- the trigger model cannot
    get back to WAIT that fast.

3.  FIXED PERIOD comes for free here.  rabi_pd.py had to pad the MW pulse
    out to max_tau because tau is swept; spin contrast uses a single fixed
    pi pulse, so the period is already identical on every repetition.  This
    is the one place the PD spin-contrast file is simpler than rabi_pd.py.
    Everything else below carries over unchanged.

4.  The period is forced to a whole number of microseconds, so every
    repetition starts on a DAQ sample boundary and the flat capture can be
    reshaped to (num_reps, samples_per_period) and averaged down the
    repetition axis.  The half-period (exp_ns) is forced to a whole number
    of samples too, so ref and sig sit at the same sub-sample phase.

5.  Wide dark gaps (gap_ns) either side of the MW window, replacing the
    1 us `transient` of spin_contrast_simple.py.  With transient = 1000 ns
    and readout = 440 ns the polarization pulse and the readout pulse are
    close enough to land in adjacent (or the same) 1 us samples.  They have
    to be several microseconds apart to be separable at all.

6.  A long dark pad at the end of the period (>= MIN_END_PAD_NS).  This
    makes the period pattern asymmetric, so the cross-correlation in the
    routine can identify the period start unambiguously.  This matters MORE
    here than it did for Rabi: the ref and sig halves of a spin-contrast
    period are optically identical, so without the pad they are related by
    an exact half-period shift and you can silently swap them -- which
    flips the sign of the contrast.

7.  The end pad doubles as the BACKGROUND window.  Every period contains a
    stretch with the laser and MW off, so the routine measures the PD dark
    level (TIA offset + PD dark current + DAQ offset) and the electronic
    noise floor in-sequence, on every repetition, instead of taking a
    manually entered offset.  The pad is sized to hold at least one
    readout-length window of whole samples plus a 1 us margin each side,
    so the dark noise can be measured with exactly the same estimator as
    the readout.  For readout_ns <= 2000 this changes nothing (the 4 us
    asymmetry pad was already long enough); above that the pad grows by
    1 us per extra microsecond of readout.

SIZING NOTE FOR 1 MS/s
----------------------
    The APD version used readout_ns = 440 ns.  At 1 us/sample that is a
    fraction of a single sample and mostly averages with the dark level
    around it.  Use readout_ns >= 2000 ns so at least one sample sits
    entirely inside the readout pulse.  Be aware of the physics cost: the
    NV repolarizes within roughly the first microsecond of readout light,
    so a multi-microsecond PD window necessarily averages the spin-
    dependent transient together with the repolarized tail, and the
    measured contrast comes out smaller than the APD number.  That is a
    property of the detector and the sample rate, not of this file.

    Keep pol_ns and readout_ns clearly different from each other (e.g.
    4000 / 2000).  The end pad alone is enough to fix the period phase,
    but four equal-width pulses give the correlation nothing to lock onto
    except the dark gaps; unequal widths buy you margin for free.

Args:
    [pol_ns, readout_ns, gap_ns, tail_ns, uwave_ind, spin_pol_vkey,
     readout_vkey, laser_power, align_ns (optional), uwave_ns (optional)]

    align_ns  extra front padding, same knob as rabi_pd.py; default 0.
    uwave_ns  MW pulse length; default None -> pi_pulse from the virtual
              sig gen dict, matching spin_contrast_simple.py.

Returns [period_ns, ref_readout_ns, sig_readout_ns, front_ns, pol_ns,
         readout_ns, uwave_ns, gap_ns, tail_ns, dark_start_ns, dark_end_ns]
so the routine places every window from the numbers the hardware actually
plays (it reads the first 9 the same way as before; the last 2 are the
background window).
"""

from pulsestreamer import Sequence, OutputState
import numpy as np

from utils import tool_belt as tb
from utils.constants import Digital, VirtualLaserKey

LOW = Digital.LOW
HIGH = Digital.HIGH

SAMPLE_NS = 1000        # 1 us at 1 MS/s
MIN_END_PAD_NS = 4000   # asymmetry marker; see note 6 above
DARK_MARGIN_NS = 1000   # dark-window margin each side (TIA settle); note 7

# Width of the DAQ trigger pulse.  The DAQ6510 rear-panel EXT TRIG input
# wants a pulse comfortably wider than its own input filter -- 100 ns (what
# the tagger sample clock used) may be too narrow.  If arm() times out
# waiting to leave IDLE, widen this first.
TRIG_PULSE_NS = 2000

# Soft sanity limits -- warned about, not enforced, so you can still run a
# deliberately marginal test.
MIN_GAP_NS = 2 * SAMPLE_NS
MIN_TAIL_NS = 2 * SAMPLE_NS
MIN_READOUT_NS = 2 * SAMPLE_NS


def _as_int(name, value):
    try:
        value = int(value)
    except Exception:
        raise TypeError(f"{name} must be int-like, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _vkey_from_arg(x):
    """Accept a VirtualLaserKey, its NAME, or its VALUE.

    Both spellings really do turn up. A routine that passes the enum
    directly gets flattened by LabRAD to the enum's VALUE ("spin_readout"),
    while a routine that passes a literal gets the NAME ("SPIN_READOUT").
    VirtualLaserKey[...] only resolves names, so it must not be the only
    lookup or one of the two callers dies with a bare KeyError.
    """
    if isinstance(x, VirtualLaserKey):
        return x
    if isinstance(x, int):
        return VirtualLaserKey(x)
    if isinstance(x, str):
        name = x.split(".")[-1]
        for lookup in (
            lambda: VirtualLaserKey[name],           # exact name
            lambda: VirtualLaserKey[name.upper()],   # case-insensitive name
            lambda: VirtualLaserKey(x),              # exact value
            lambda: VirtualLaserKey(name),           # value, dotted form
        ):
            try:
                return lookup()
            except (KeyError, ValueError):
                continue
        raise KeyError(
            f"{x!r} is not a VirtualLaserKey name or value. "
            f"Names: {[k.name for k in VirtualLaserKey]}. "
            f"Values: {[k.value for k in VirtualLaserKey]}."
        )
    raise TypeError(f"Bad virtual laser key: {x!r}")


def _clean(train):
    """Drop zero-length entries and merge neighbours at the same level.

    front_buffer - delay is 0 whenever one channel holds the largest delay,
    and a zero tail or zero gap is easy to ask for, so zero-length entries
    happen constantly.  Some pulse streamer firmware rejects them.
    """
    out = []
    for dur, lvl in train:
        dur = int(dur)
        if dur <= 0:
            continue
        if out and out[-1][1] == lvl:
            out[-1] = (out[-1][0] + dur, lvl)
        else:
            out.append((dur, lvl))
    return out


def _check_train(name, train, period_ns):
    """Every channel must span exactly one period, or the pulse streamer
    silently stretches/truncates the loop and the DAQ indices drift."""
    total = sum(int(d) for d, _ in train)
    if total != int(period_ns):
        raise ValueError(
            f"{name} train spans {total} ns but the period is {period_ns} ns "
            f"(off by {total - int(period_ns):+d})"
        )
    return train


def plan_timing(pol_ns, readout_ns, uwave_ns, gap_ns, tail_ns,
                uwave_delay_ns, laser_delay_ns, align_ns=0):
    """All sequence arithmetic in one pure function.

    The routine keeps its own copy of this and compares results, so a change
    here that is not mirrored there shows up immediately instead of as a
    quietly mis-placed readout window.

    All times are nanoseconds measured from the DAQ TRIGGER EDGE (t = 0),
    i.e. after delay compensation, which is the frame the light lives in.
    """
    pol_ns = _as_int("pol_ns", pol_ns)
    readout_ns = _as_int("readout_ns", readout_ns)
    uwave_ns = _as_int("uwave_ns", uwave_ns)
    gap_ns = _as_int("gap_ns", gap_ns)
    tail_ns = _as_int("tail_ns", tail_ns)

    front = max(int(uwave_delay_ns), int(laser_delay_ns)) + int(align_ns)
    if front < int(uwave_delay_ns) or front < int(laser_delay_ns):
        raise ValueError(
            f"align_ns={align_ns} pulls the front buffer to {front} ns, "
            f"below uwave_delay={uwave_delay_ns} / laser_delay="
            f"{laser_delay_ns}; a channel would need a negative lead-in"
        )

    # One experiment = polarize, dark gap, MW window, dark gap, read, tail
    exp_ns = pol_ns + gap_ns + uwave_ns + gap_ns + readout_ns + tail_ns

    # The two readouts are exactly exp_ns apart, so exp_ns must be a whole
    # number of samples or they land at different sub-sample phases.  Absorb
    # the remainder into the tail -- it is dead time anyway.
    exp_pad = (-exp_ns) % SAMPLE_NS
    tail_ns += exp_pad
    exp_ns += exp_pad
    core = front + 2 * exp_ns

    # Pad so the period is a whole number of microseconds AND the trailing
    # dark run is at least MIN_END_PAD_NS longer than the mid-period one
    # AND (note 7) it holds one readout-length background window of whole
    # samples plus DARK_MARGIN_NS each side.
    read_samples = -(-readout_ns // SAMPLE_NS)            # ceil
    pad_min = max(MIN_END_PAD_NS,
                  read_samples * SAMPLE_NS + 2 * DARK_MARGIN_NS)
    end_pad = pad_min + (-(core + pad_min)) % SAMPLE_NS
    period_ns = core + end_pad

    ref_readout_ns = front + pol_ns + gap_ns + uwave_ns + gap_ns
    sig_readout_ns = ref_readout_ns + exp_ns

    return {
        "front_ns": front,
        "exp_ns": exp_ns,
        "core_ns": core,
        "end_pad_ns": end_pad,
        "period_ns": period_ns,
        "samples_per_period": period_ns // SAMPLE_NS,
        "pol_ns": pol_ns,
        "readout_ns": readout_ns,
        "uwave_ns": uwave_ns,
        "gap_ns": gap_ns,
        "tail_ns": tail_ns,
        # Laser-on intervals, for the template the routine correlates against
        "laser_pulses": [
            (front, front + pol_ns),
            (ref_readout_ns, ref_readout_ns + readout_ns),
            (front + exp_ns, front + exp_ns + pol_ns),
            (sig_readout_ns, sig_readout_ns + readout_ns),
        ],
        # MW-on interval, signal half only
        "uwave_pulse": (front + exp_ns + pol_ns + gap_ns,
                        front + exp_ns + pol_ns + gap_ns + uwave_ns),
        "ref_readout_ns": ref_readout_ns,
        "sig_readout_ns": sig_readout_ns,
        # Background window: dark, MW-free, well clear of any laser pulse
        "base_start_ns": core + DARK_MARGIN_NS,
        "base_end_ns": period_ns - DARK_MARGIN_NS,
    }


def _unpack_args(args):
    args = list(args)
    if len(args) < 8:
        raise ValueError(
            "args must be [pol_ns, readout_ns, gap_ns, tail_ns, uwave_ind, "
            "spin_pol_vkey, readout_vkey, laser_power, (align_ns), "
            f"(uwave_ns)]; got {len(args)} entries"
        )
    (pol_ns, readout_ns, gap_ns, tail_ns, uwave_ind,
     spin_pol_vkey, readout_vkey, laser_power) = args[:8]
    align_ns = int(args[8]) if len(args) > 8 and args[8] is not None else 0
    uwave_ns = args[9] if len(args) > 9 else None
    return (pol_ns, readout_ns, gap_ns, tail_ns, uwave_ind, spin_pol_vkey,
            readout_vkey, laser_power, align_ns, uwave_ns)


def get_seq(pulse_streamer, config, args, num_reps=1):
    # num_reps is accepted for call-signature compatibility with
    # spin_contrast_simple.py and is deliberately unused: the pulse streamer
    # loops this one-period sequence, and the DAQ is armed once for the
    # whole train, so nothing in here depends on the repetition count.
    (pol_ns, readout_ns, gap_ns, tail_ns, uwave_ind, spin_pol_vkey,
     readout_vkey_arg, laser_power, align_ns, uwave_ns_arg) = _unpack_args(args)

    uwave_ind = int(uwave_ind)
    readout_vkey = _vkey_from_arg(readout_vkey_arg)
    # spin_pol_vkey is accepted but unused, exactly as in
    # spin_contrast_simple.py: polarization and readout both ride the
    # readout laser path, resonance.py style.

    pulser_wiring = config["Wiring"]["PulseGen"]

    # The BNC that goes to the DAQ6510 rear-panel EXT TRIG IN.  If you have
    # a dedicated line, add "do_daq_trigger" to the wiring dict; otherwise
    # this reuses the PD gate channel.
    do_daq_trigger = pulser_wiring.get("do_daq_trigger",
                                       pulser_wiring["do_pd_gate"])
    do_sample_clock = pulser_wiring["do_sample_clock"]

    vsg = tb.get_virtual_sig_gen_dict(uwave_ind)
    sig_gen_name = vsg["physical_name"]
    do_sig_gen_gate = pulser_wiring[f"do_{sig_gen_name}_dm"]
    uwave_delay = int(
        config["Microwaves"]["PhysicalSigGens"][sig_gen_name]["delay"])

    # Fixed pi pulse from the virtual sig gen dict unless overridden
    uwave_ns = vsg["pi_pulse"] if uwave_ns_arg is None else uwave_ns_arg
    uwave_ns = _as_int("uwave_ns", uwave_ns)

    laser_name = tb.get_physical_laser_name(readout_vkey)
    laser_delay = int(config["Optics"]["PhysicalLasers"][laser_name]["delay"])

    p = plan_timing(pol_ns, readout_ns, uwave_ns, gap_ns, tail_ns,
                    uwave_delay, laser_delay, align_ns)

    front = p["front_ns"]
    exp_ns = p["exp_ns"]
    end_pad = p["end_pad_ns"]
    period = p["period_ns"]
    pol = p["pol_ns"]
    read = p["readout_ns"]
    gap = p["gap_ns"]
    tail = p["tail_ns"]

    if read < MIN_READOUT_NS:
        print(f"[spin_contrast_simple_pd.py] WARNING: readout_ns={read} is "
              f"under {MIN_READOUT_NS} ns; at 1 MS/s no sample sits fully "
              f"inside the readout pulse and the contrast will be diluted")
    if gap < MIN_GAP_NS:
        print(f"[spin_contrast_simple_pd.py] WARNING: gap_ns={gap} is under "
              f"{MIN_GAP_NS} ns; polarization and readout may not be "
              f"separable at 1 us/sample")
    if tail < MIN_TAIL_NS:
        print(f"[spin_contrast_simple_pd.py] WARNING: tail_ns={tail} is under "
              f"{MIN_TAIL_NS} ns; the ref readout and the sig polarization "
              f"may not be separable at 1 us/sample")

    print(f"[spin_contrast_simple_pd.py] pol={pol} read={read} "
          f"uwave={uwave_ns} gap={gap} tail={tail} -> period={period} ns "
          f"({p['samples_per_period']} samples @ 1 MS/s); "
          f"ref@{p['ref_readout_ns']} sig@{p['sig_readout_ns']} "
          f"dark@[{p['base_start_ns']},{p['base_end_ns']})")

    seq = Sequence()

    # -- DAQ trigger: one edge at t = 0, no delay compensation ----------
    trig_train = _clean([
        (TRIG_PULSE_NS, HIGH),
        (period - TRIG_PULSE_NS, LOW),
    ])
    seq.setDigital(do_daq_trigger, _check_train("daq_trigger", trig_train,
                                                period))

    # -- Sample clock: kept so anything downstream that still counts
    #    periods sees an edge; the DAQ itself ignores it ----------------
    clk_train = _clean([
        (period - 200, LOW),
        (100, HIGH),
        (100, LOW),
    ])
    seq.setDigital(do_sample_clock, _check_train("sample_clock", clk_train,
                                                 period))

    # -- Microwaves: off through the reference half, one pi pulse in the
    #    signal half ---------------------------------------------------
    mw_train = _clean([
        (front - uwave_delay, LOW),
        (exp_ns, LOW),                       # reference experiment, MW off
        (pol + gap, LOW),
        (uwave_ns, HIGH),                    # signal experiment, MW on
        (gap + read + tail, LOW),
        (end_pad + uwave_delay, LOW),
    ])
    seq.setDigital(do_sig_gen_gate, _check_train("microwave", mw_train,
                                                 period))

    # -- Laser: polarize + read, twice ----------------------------------
    laser_train = _clean([
        (front - laser_delay, LOW),
        # reference
        (pol, HIGH),
        (gap + uwave_ns + gap, LOW),
        (read, HIGH),
        (tail, LOW),
        # signal
        (pol, HIGH),
        (gap + uwave_ns + gap, LOW),
        (read, HIGH),
        (tail, LOW),
        # asymmetry pad
        (end_pad + laser_delay, LOW),
    ])
    _check_train("laser", laser_train, period)
    tb.process_laser_seq(seq, readout_vkey, laser_train)

    final = OutputState([], 0.0, 0.0)
    # Full breakdown, so the routine never has to re-derive anything from
    # its own (possibly stale) copy of the config.  Order matters: the
    # routine reads the first 9 positionally.
    return seq, final, [int(period),
                        int(p["ref_readout_ns"]),
                        int(p["sig_readout_ns"]),
                        int(front),
                        int(pol),
                        int(read),
                        int(uwave_ns),
                        int(gap),
                        int(tail),
                        int(p["base_start_ns"]),
                        int(p["base_end_ns"])]


if __name__ == "__main__":
    # Pure-arithmetic check first: no config, no hardware.
    demo = plan_timing(pol_ns=4000, readout_ns=2000, uwave_ns=100,
                       gap_ns=3000, tail_ns=3000,
                       uwave_delay_ns=0, laser_delay_ns=0)
    for k in ("front_ns", "exp_ns", "period_ns", "samples_per_period",
              "ref_readout_ns", "sig_readout_ns", "end_pad_ns",
              "base_start_ns", "base_end_ns"):
        print(f"  {k:20s} {demo[k]}")

    from utils import common

    cfg = common.get_config_dict()
    #        pol   read  gap   tail  ind  pol_vkey    readout_vkey     power align
    args = [4000, 2000, 3000, 3000, 0, "SPIN_POL", "SPIN_READOUT", None, 0]
    seq, final, ret = get_seq(None, cfg, args)
    print("period, ref, sig, front, pol, read, uwave, gap, tail, "
          "dark_start, dark_end (ns):", ret)
    seq.plot()