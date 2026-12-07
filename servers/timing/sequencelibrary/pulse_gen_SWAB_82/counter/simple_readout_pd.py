# -*- coding: utf-8 -*-
"""
Simple readout for ANALOG photodiode readout with a Keithley DAQ6510 in
DIGITIZE mode.  PD/DAQ counterpart of simple_readout.py.

One period = one brightness measurement:

    [front][delay][      pre      ][      readout      ][   post   ][guard]
                  ^trigger              laser HIGH          laser LOW
                  |<--------------- one DAQ burst ------------->|

The burst starts at the trigger edge and runs on the instrument's own clock
through the whole readout, so ONE capture carries both the lit level and the
dark level either side of it.


WHAT IS DIFFERENT FROM THE APD VERSION, AND WHY
-----------------------------------------------
1.  THE LASER IS PULSED, NOT LEFT ON.  simple_readout.py did not touch the
    laser at all -- with a gated APD the gate defines the measurement and a
    CW laser is fine.  A photodiode reports a LEVEL, not a count, so the only
    way to know how much of that level is fluorescence and how much is dark
    current + room light + amplifier offset is to look at the same diode with
    the laser off.  That dark window is what `pre_ns` and `post_ns` are for,
    and it is the reason this sequence has to drive the laser line.

    IF YOUR IMAGING LASER HAS NO DIGITAL MODULATION LINE this sequence cannot
    give you a baseline.  Run the routine with baseline_mode="none" and accept
    that the number carries an unknown pedestal.  For a z-scan that is
    survivable -- a constant pedestal is absorbed by the Gaussian fit's
    `offset` and does not move the fitted centre -- but drift in it looks
    exactly like a change in brightness, so prefer a real baseline.

2.  ONE TRIGGER EDGE PER READOUT.  The DAQ trigger model has milliseconds to
    return to WAIT between periods, so nothing like the free-running + fold
    machinery in spin_contrast_simple_pd.py is needed here.

3.  THE TRIGGER PULSE IS 2 us WIDE, not the 100 ns the tagger sample clock
    used.  The DAQ6510 rear-panel EXT TRIG input has an input filter that
    swallows a 100 ns pulse, and the failure is silent-ish: the capture comes
    back with ZERO readings, NOT with arm() failing, because the trigger model
    leaves IDLE on :INIT before any edge arrives.

4.  THE SAMPLE RATE IS LOW ON PURPOSE.  The singlet scan runs at 1 MS/s
    because it has to resolve a 1 us flash.  Here the readout is milliseconds
    and all that is wanted is its mean level, so 20 kS/s (50 us per sample,
    50 us aperture) gives the same answer with 50x fewer samples to transfer
    and a longer aperture, i.e. LOWER noise per sample.  The rate is an
    argument because the burst windows have to land on whole samples, which
    means the sequence needs to know it.

5.  THE SAMPLE CLOCK IS VESTIGIAL.  It latched samples for the tagger; the
    DAQ ignores it.  Kept as a once-per-period scope marker.


Args (positional -- build them with the routine's build_seq_args()):
    [delay_ns, readout_ns, readout_vkey,
     (srate), (pre_ns), (post_ns), (settle_ns)]

    delay_ns    dark time before the trigger fires.  This is the positioner
                delay simple_readout.py carried; it also gives the
                transimpedance amp somewhere to settle after the previous
                readout.                                    (required)
    readout_ns  how long the laser is on.  With a PD this sets the NOISE, not
                the signal: brightness is a level, so a longer window averages
                more and measures the same number better.   (required)
    readout_vkey  VirtualLaserKey (or its name/value) for the imaging laser.
    srate       DAQ digitize rate, S/s.  Must divide 1e9 exactly.  (20000)
    pre_ns      dark capture before the laser turns on -- the BASELINE.  (2e6)
    post_ns     dark capture after the laser turns off.                 (2e6)
    settle_ns   skipped at the start of the lit window and at the start of the
                tail, to step over the amplifier's rise.                (5e5)

Returns a flat list of ints -- the full timing breakdown, so the routine
places its windows from what the hardware is ACTUALLY playing rather than
from its own copy of this arithmetic fed by a possibly-different config.
Read it with parse_return(), not by index.

PD/DAQ counterpart of simple_readout.py.
"""

import numpy as np
from pulsestreamer import OutputState, Sequence

from utils import tool_belt as tb
from utils.constants import Digital, VirtualLaserKey

LOW = Digital.LOW
HIGH = Digital.HIGH

# See note 3.  100 ns is too narrow for the DAQ6510 EXT TRIG input.
TRIG_PULSE_NS = 2000

# Dead time between the end of the burst and the end of the period.
GUARD_NS = 2000

DEFAULT_SRATE = 20_000          # 50 us per sample
DEFAULT_PRE_NS = 2_000_000      # 2 ms of dark before the laser turns on
DEFAULT_POST_NS = 2_000_000     # 2 ms of dark after it turns off
DEFAULT_SETTLE_NS = 500_000     # amplifier settling skipped at each edge

# Scalar fields, always present and always in this order.
RETURN_SCALARS = (
    "period_ns", "front_ns", "delay_ns", "readout_ns", "pre_ns", "post_ns",
    "settle_ns", "srate", "sample_ns", "burst_samples", "trig_guard_samples",
    "n_pre", "n_readout", "n_post", "n_settle",
    "trig_start_ns", "readout_start_ns",
)


def parse_return(ret):
    """Flat int list from get_seq() -> dict.  Use this rather than indexing."""
    vals = [int(v) for v in list(ret)]
    if len(vals) != len(RETURN_SCALARS):
        raise ValueError(
            f"sequence returned {len(vals)} values, expected "
            f"{len(RETURN_SCALARS)} -- mismatched file revisions")
    return dict(zip(RETURN_SCALARS, vals))


def _as_int(name, value, allow_zero=True):
    try:
        value = int(value)
    except Exception:
        raise TypeError(f"{name} must be int-like, got {value!r}")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be >{'=' if allow_zero else ''} 0, "
                         f"got {value}")
    return value


def _vkey_from_arg(x):
    """Accept a VirtualLaserKey, its NAME, or its VALUE.

    Both spellings really do turn up: a routine that passes the enum directly
    gets flattened by LabRAD to the enum's VALUE, while a routine that passes
    a literal gets the NAME.  VirtualLaserKey[...] only resolves names, so it
    must not be the only lookup or one of the two callers dies with a bare
    KeyError.
    """
    if isinstance(x, VirtualLaserKey):
        return x
    if isinstance(x, int):
        return VirtualLaserKey(x)
    if isinstance(x, str):
        name = x.split(".")[-1]
        for lookup in (
            lambda: VirtualLaserKey[name],
            lambda: VirtualLaserKey[name.upper()],
            lambda: VirtualLaserKey(x),
            lambda: VirtualLaserKey(name),
        ):
            try:
                return lookup()
            except (KeyError, ValueError):
                continue
        raise KeyError(
            f"{x!r} is not a VirtualLaserKey name or value. "
            f"Names: {[k.name for k in VirtualLaserKey]}. "
            f"Values: {[k.value for k in VirtualLaserKey]}.")
    raise TypeError(f"Bad virtual laser key: {x!r}")


def sample_ns_for(srate):
    """Nanoseconds per DAQ sample, with the rates that do not divide evenly
    rejected up front.

    A rate like 30 kS/s gives 33333.33 ns per sample.  Rounding that would put
    the lit window a fraction of a sample off, growing linearly across the
    burst until the last window boundary lands in the wrong place.  Cheaper to
    refuse the rate.
    """
    srate = int(srate)
    if not (1000 <= srate <= 1_000_000):
        raise ValueError(f"srate must be 1e3..1e6 S/s, got {srate}")
    if 1_000_000_000 % srate:
        ok = [r for r in (1000, 2000, 2500, 4000, 5000, 10000, 12500, 20000,
                          25000, 50000, 100000, 200000, 250000, 500000,
                          1_000_000) if r <= 1_000_000]
        raise ValueError(
            f"srate={srate} does not divide 1e9 exactly, so one sample is not "
            f"a whole number of nanoseconds and the burst windows would drift "
            f"across the capture. Use one of {ok}.")
    return 1_000_000_000 // srate


def _clean(train):
    """Drop zero-length entries and merge neighbours at the same level.

    front - delay is 0 whenever a channel holds the largest delay, so
    zero-length entries happen constantly and some pulse streamer firmware
    rejects them.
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
    silently stretches/truncates the loop and every burst drifts."""
    total = sum(int(d) for d, _ in train)
    if total != int(period_ns):
        raise ValueError(
            f"{name} train spans {total} ns but the period is {period_ns} ns "
            f"(off by {total - int(period_ns):+d})")
    return train


def plan_timing(delay_ns, readout_ns, laser_delay_ns,
                srate=DEFAULT_SRATE, pre_ns=DEFAULT_PRE_NS,
                post_ns=DEFAULT_POST_NS, settle_ns=DEFAULT_SETTLE_NS):
    """All sequence arithmetic in one pure function -- no hardware, no config.

    All times are nanoseconds in the LIGHT frame, i.e. measured from the front
    buffer after delay compensation.  That is the frame the DAQ trigger lives
    in too, since the trigger line has no delay of its own.
    """
    delay_ns = _as_int("delay_ns", delay_ns)
    readout_ns = _as_int("readout_ns", readout_ns, allow_zero=False)
    laser_delay_ns = _as_int("laser_delay_ns", laser_delay_ns)
    settle_ns = _as_int("settle_ns", settle_ns)

    sample_ns = sample_ns_for(srate)
    srate = int(srate)

    def up(x):
        """Round up to a whole number of samples."""
        x = int(x)
        return x + ((-x) % sample_ns)

    # Every burst boundary must be a whole sample or the windows land at
    # inconsistent sub-sample phases from one capture to the next.
    readout_ns = up(readout_ns)
    pre_ns = up(_as_int("pre_ns", pre_ns))
    post_ns = up(_as_int("post_ns", post_ns))

    trig_guard_samples = int(np.ceil(TRIG_PULSE_NS / sample_ns))

    # The dark window is what makes the number mean anything, so it has to
    # survive the trigger pulse with samples to spare.
    need_pre = (trig_guard_samples + 2) * sample_ns
    if pre_ns < need_pre:
        print(f"[simple_readout_pd] pre_ns {pre_ns} -> {need_pre} so the dark "
              f"baseline still has samples clear of the {TRIG_PULSE_NS} ns "
              f"trigger pulse")
        pre_ns = need_pre

    # Settling is skipped at the start of the lit window; it cannot eat the
    # whole window.  Clamped rather than raised: an over-long default should
    # not stop a short-readout scan from running.
    max_settle = max(0, (readout_ns // sample_ns - 1)) * sample_ns
    if settle_ns > max_settle:
        print(f"[simple_readout_pd] settle_ns {settle_ns} -> {max_settle}; it "
              f"has to leave at least one lit sample in a {readout_ns} ns "
              f"readout")
        settle_ns = max_settle
    settle_ns = up(settle_ns) if settle_ns else 0
    if settle_ns > max_settle:
        settle_ns = max_settle

    front_ns = int(laser_delay_ns)
    trig_start_ns = front_ns + delay_ns
    readout_start_ns = trig_start_ns + pre_ns
    period_ns = front_ns + delay_ns + pre_ns + readout_ns + post_ns + GUARD_NS

    n_pre = pre_ns // sample_ns
    n_readout = readout_ns // sample_ns
    n_post = post_ns // sample_ns
    n_settle = settle_ns // sample_ns
    burst_samples = n_pre + n_readout + n_post

    return {
        "period_ns": period_ns,
        "front_ns": front_ns,
        "delay_ns": delay_ns,
        "readout_ns": readout_ns,
        "pre_ns": pre_ns,
        "post_ns": post_ns,
        "settle_ns": settle_ns,
        "srate": srate,
        "sample_ns": sample_ns,
        "burst_samples": int(burst_samples),
        "trig_guard_samples": trig_guard_samples,
        "n_pre": int(n_pre),
        "n_readout": int(n_readout),
        "n_post": int(n_post),
        "n_settle": int(n_settle),
        "trig_start_ns": trig_start_ns,
        "readout_start_ns": readout_start_ns,
    }


ARG_NAMES = ("delay_ns", "readout_ns", "readout_vkey",
             "srate", "pre_ns", "post_ns", "settle_ns")


def _unpack_args(args):
    """Positional args -> named values.

    Optional entries are read BY INDEX, so a caller that builds a short list
    silently gets defaults for everything past its end.  Build the list with
    the routine's build_seq_args() rather than by hand.
    """
    args = list(args)
    if len(args) < 3:
        raise ValueError(
            f"args must be [{', '.join(ARG_NAMES[:3])}] followed by the "
            f"optional [{', '.join(ARG_NAMES[3:])}]; got {len(args)} entries")

    def _opt(i, default):
        if len(args) > i and args[i] is not None:
            return int(args[i])
        return default

    delay_ns, readout_ns, readout_vkey = args[:3]
    srate = _opt(3, DEFAULT_SRATE)
    pre_ns = _opt(4, DEFAULT_PRE_NS)
    post_ns = _opt(5, DEFAULT_POST_NS)
    settle_ns = _opt(6, DEFAULT_SETTLE_NS)
    return (delay_ns, readout_ns, readout_vkey, srate, pre_ns, post_ns,
            settle_ns)


def get_seq(pulse_streamer, config, args, num_reps=1):
    # num_reps is accepted for call-signature compatibility and is deliberately
    # unused: the streamer loops this one-period sequence and the DAQ is armed
    # per period, so nothing in here depends on the repetition count.
    (delay_ns, readout_ns, readout_vkey_arg, srate, pre_ns, post_ns,
     settle_ns) = _unpack_args(args)

    readout_vkey = _vkey_from_arg(readout_vkey_arg)
    pulser_wiring = config["Wiring"]["PulseGen"]

    # The BNC that goes to the DAQ6510 rear-panel EXT TRIG IN.  If you have a
    # dedicated line, add "do_daq_trigger" to the wiring dict; otherwise this
    # falls back to the PD gate line, then to the (now unused) APD gate line.
    if "do_daq_trigger" in pulser_wiring:
        do_daq_trigger = pulser_wiring["do_daq_trigger"]
    elif "do_pd_gate" in pulser_wiring:
        do_daq_trigger = pulser_wiring["do_pd_gate"]
        print("[simple_readout_pd] no do_daq_trigger in wiring; using "
              "do_pd_gate")
    else:
        do_daq_trigger = pulser_wiring["do_apd_gate"]
        print("[simple_readout_pd] no do_daq_trigger or do_pd_gate in wiring; "
              "reusing do_apd_gate for the DAQ trigger")

    do_sample_clock = pulser_wiring.get("do_sample_clock")
    do_camera_trigger = pulser_wiring.get("do_camera_trigger")

    readout_laser_name = tb.get_physical_laser_name(readout_vkey)
    laser_delay = int(
        config["Optics"]["PhysicalLasers"][readout_laser_name]["delay"])

    p = plan_timing(delay_ns, readout_ns, laser_delay, srate, pre_ns, post_ns,
                    settle_ns)

    period = p["period_ns"]
    front = p["front_ns"]
    sample_ns = p["sample_ns"]

    n_dark = p["n_pre"] - p["trig_guard_samples"]
    n_lit = p["n_readout"] - p["n_settle"]
    n_tail = p["n_post"] - p["n_settle"]
    print(f"[simple_readout_pd] delay={p['delay_ns']} pre={p['pre_ns']} "
          f"read={p['readout_ns']} post={p['post_ns']} -> period={period} ns "
          f"({period * 1e-6:.3f} ms)")
    print(f"[simple_readout_pd] {srate} S/s = {sample_ns} ns/sample, burst "
          f"{p['burst_samples']} samples: dark {n_dark}, lit {n_lit} "
          f"(after {p['n_settle']} settle), tail {max(n_tail, 0)}")
    if n_lit < 4:
        print(f"[simple_readout_pd] WARNING: only {n_lit} lit sample(s) per "
              f"burst. Lengthen readout_ns, raise srate, or lower settle_ns.")
    if n_dark < 2:
        print(f"[simple_readout_pd] WARNING: only {n_dark} dark sample(s) per "
              f"burst, so the baseline is barely measured. Raise pre_ns.")

    seq = Sequence()

    # ---- DAQ trigger: one edge per period, pre_ns before the laser ----
    trig_train = _clean([
        (p["trig_start_ns"], LOW),
        (TRIG_PULSE_NS, HIGH),
        (period - p["trig_start_ns"] - TRIG_PULSE_NS, LOW),
    ])
    seq.setDigital(do_daq_trigger,
                   _check_train("daq_trigger", trig_train, period))

    # ---- Sample clock: an APD-era leftover.  The DAQ ignores it -- it
    #      latched samples for the tagger.  Kept only as a per-period marker
    #      to trigger a scope on while debugging the PD front end. ----
    if do_sample_clock is not None and do_sample_clock != do_daq_trigger:
        clk_train = _clean([(period - 200, LOW), (100, HIGH), (100, LOW)])
        seq.setDigital(do_sample_clock,
                       _check_train("sample_clock", clk_train, period))

    # ---- Camera trigger: held HIGH for the whole period, as before ----
    if do_camera_trigger is not None:
        seq.setDigital(do_camera_trigger,
                       _check_train("camera_trigger",
                                    [(period, HIGH)], period))

    # ---- Imaging laser: HIGH for the readout only.  The dark either side of
    #      it IS the measurement's baseline -- see note 1. ----
    laser_train = _clean([
        (front - laser_delay + p["delay_ns"] + p["pre_ns"], LOW),
        (p["readout_ns"], HIGH),
        (p["post_ns"] + GUARD_NS + laser_delay, LOW),
    ])
    _check_train("readout_laser", laser_train, period)
    tb.process_laser_seq(seq, readout_vkey, laser_train)

    final = OutputState([], 0.0, 0.0)

    # Return the FULL breakdown, not just the period.  The routine runs in a
    # different process from this one (LabRAD), reading a config that may have
    # been loaded at a different time, so anything it re-derives locally can
    # silently disagree with what actually runs.
    ret = [int(p[name]) for name in RETURN_SCALARS]
    return seq, final, ret


if __name__ == "__main__":
    # Pure-arithmetic check first: no config, no hardware.
    for srate in (1000, 20_000, 100_000, 1_000_000):
        d = plan_timing(delay_ns=1000, readout_ns=10_000_000,
                        laser_delay_ns=0, srate=srate)
        print(f"\n{srate:>9} S/s  ({d['sample_ns']} ns/sample)")
        print(f"  {'period (ms)':22s} {d['period_ns'] * 1e-6:.4f}")
        print(f"  {'burst samples':22s} {d['burst_samples']}")
        print(f"  {'dark / lit / tail':22s} "
              f"{d['n_pre'] - d['trig_guard_samples']} / "
              f"{d['n_readout'] - d['n_settle']} / "
              f"{d['n_post'] - d['n_settle']}")

    from utils import common

    cfg = common.get_config_dict()
    #       delay  readout    vkey       srate   pre      post     settle
    args = [1000, 10_000_000, "IMAGING", 20_000, 2_000_000, 2_000_000, 500_000]
    seq, final, ret = get_seq(None, cfg, args)
    print("\nreturn:")
    for name, val in parse_return(ret).items():
        print(f"  {name:22s} {val}")
    seq.plot()