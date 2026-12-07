# -*- coding: utf-8 -*-
"""
Pulsed ODMR sequence for ANALOG photodiode readout with a Keithley DAQ6510
in DIGITIZE mode (1 MS/s, 1 us aperture), with ONE DAQ TRIGGER PER GATE in
the style of resonance_tisapph_singlet_scan_pd.py.

PD/DAQ counterpart of the pulsed block in resonance.py.  Two gates per
repetition:

    gate 0 = REF   pol | gap | MW window, MW OFF | gap | READ | tail
    gate 1 = SIG   pol | gap | pi pulse,  MW ON  | gap | READ | tail
    rep pad (dark)

Each gate's trigger edge starts a short burst that straddles that gate's
readout.  The routine sweeps the MW frequency; nothing here depends on
frequency, so the sequence is loaded once per sweep.


CHOOSING THE LASER
------------------
Edit the HIGH/LOW levels in the LASERS block of get_seq(), the same way as
in resonance_pd.py.  The green goes through readout_vkey and the Ti:sapph
is TI_SAPPH_CHANNEL.  Each is compensated with its own delay, so the
period, the triggers and the readout windows stay exactly where they are
when you swap lasers.

The pulse-gen server caches this module with importlib: restart it after
editing, or the old version keeps running.  The print-out at load time
says which lasers are pulsing, so you can check.


WHAT TO KNOW
------------
1.  GATES ARE PADDED TO >= MIN_GATE_SPACING_NS (default 100 us).  One
    experiment is only ~7 us long, but the singlet scan's note 1 puts the
    point where the DAQ trigger model stops getting back to WAIT at roughly
    100 us of gate spacing.  So each gate's tail is stretched with dark
    time.  That is the big gap in seq.plot().  Measure the real limit with
    check_gate_timing() before lowering it.

2.  BURST LAYOUT, as in the singlet scan:
        [0 : trig_guard]        the trigger pulse itself -- discarded
        [trig_guard : n_pre]    pre-window: dark, spans the MW window
        [n_pre : ...]           readout response
        [... : end]             settled tail = baseline
    The baseline is mandatory: contrast = (REF - SIG) / REF is a ratio, and
    the PD offset sits in the denominator.

3.  THE PRE-WINDOW MEASURES MW PICKUP.  By default pre_ns is sized so the
    pre-window covers the MW window, in the dark, so SIG minus REF there is
    a direct measurement of microwave pickup on the PD/amp.  It should be
    zero.  Pickup that reaches the readout window looks exactly like
    contrast -- and it is frequency dependent, because the delivered MW
    power varies with frequency, so it can fake spectral features too.

4.  A REP PAD AT THE END OF THE PERIOD makes the gate 1 -> next gate 0
    spacing longer than gate 0 -> gate 1, so the routine can read the gate
    phase off the DAQ timestamps.  With two gates, one spurious edge would
    swap REF and SIG and turn the ODMR dips into peaks.


Args:
    [pol_ns, readout_ns, uwave_ind, spin_pol_vkey, readout_vkey,
     laser_power, (pre_ns), (post_ns), (rep_pad_ns), (trig_trim_ns),
     (gap_ns), (uwave_ns), (min_gate_spacing_ns)]

    Indices 0-5 match the pulsed block in resonance.py, including
    spin_pol_vkey and laser_power being unused.  The rest are optional and
    read BY POSITION (missing or None = default), as in the singlet scan:
      pre_ns        capture this long before each readout.  Default: just
                    enough for the pre-window to cover the MW window.
      post_ns       capture this long after each readout   (default 10000)
      rep_pad_ns    end-of-period pad, see note 4          (default 10000)
      trig_trim_ns  sub-microsecond trigger trim, signed, within +/-1000;
                    positive fires the trigger earlier     (default 0)
      gap_ns        dark time on each side of the MW window (default 2000)
      uwave_ns      MW pulse length; None = the sig gen's pi_pulse.  An
                    explicit 0 gives a null run (SIG = REF).
      min_gate_spacing_ns   overrides MIN_GATE_SPACING_NS for this call

Returns a flat list of ints: RETURN_SCALARS, then the n_blocks readout
starts, then the n_blocks trigger starts.  Read it with parse_return().
Gate 0 is always REF and gate 1 is always SIG.
"""

from pulsestreamer import Sequence, OutputState

from utils import tool_belt as tb
from utils.constants import Digital, VirtualLaserKey

LOW = Digital.LOW
HIGH = Digital.HIGH

# ----------------------------------------------------------------------
# Settings you may want to edit.  Restart the pulse-gen server afterwards.
# Which laser pulses is set in the LASERS block of get_seq().
# ----------------------------------------------------------------------

# Ti:sapph digital line (D3), as in resonance_pd.py.  None = never touch it.
TI_SAPPH_CHANNEL = 3

# The big dark gap in the plot: every gate is padded to at least this long
# so the DAQ can re-arm between triggers (note 1).
MIN_GATE_SPACING_NS = 100_000

# ----------------------------------------------------------------------

SAMPLE_NS = 1000          # 1 us at 1 MS/s

# DAQ trigger pulse width.  Same value and reason as the singlet scan: a
# too-narrow pulse gives a capture that returns ZERO readings.
TRIG_PULSE_NS = 2000

# Dead time kept between the end of a burst and the next polarization pulse
GUARD_NS = 2000

DEFAULT_POST_NS = 10000
DEFAULT_REP_PAD_NS = 10000
DEFAULT_TRIG_TRIM_NS = 0
DEFAULT_GAP_NS = 2000

# Below this gate spacing the singlet scan expects dropped trigger edges.
# Warned about, not enforced.
SAFE_GATE_SPACING_NS = 100_000

# Fixed gate order: REF, then SIG
GATE_LABELS = ("ref", "sig")
BLOCK_USE_MW = (False, True)

# Scalar fields, always present and always in this order.  The readout and
# trigger start times follow, n_blocks of each.
RETURN_SCALARS = (
    "period_ns", "block_ns", "front_ns", "pol_ns", "gap_ns", "uwave_ns",
    "readout_ns", "tail_ns", "rep_pad_ns", "pre_ns", "post_ns",
    "burst_samples", "trig_guard_samples", "trig_trim_ns", "n_blocks",
)

ARG_NAMES = (
    "pol_ns", "readout_ns", "uwave_ind", "spin_pol_vkey", "readout_vkey",
    "laser_power", "pre_ns", "post_ns", "rep_pad_ns", "trig_trim_ns",
    "gap_ns", "uwave_ns", "min_gate_spacing_ns",
)


def parse_return(ret):
    """Flat int list from get_seq() -> dict.  Use this instead of positional
    indexing; the readout/trigger arrays are variable length."""
    vals = [int(v) for v in list(ret)]
    if len(vals) < len(RETURN_SCALARS):
        raise ValueError(
            f"sequence returned {len(vals)} values, fewer than the "
            f"{len(RETURN_SCALARS)} scalars -- mismatched file revisions")
    out = dict(zip(RETURN_SCALARS, vals))
    n = out["n_blocks"]
    rest = vals[len(RETURN_SCALARS):]
    if len(rest) != 2 * n:
        raise ValueError(
            f"sequence returned {len(rest)} start times, expected {2 * n} "
            f"for n_blocks={n}")
    out["readout_starts_ns"] = rest[:n]
    out["trig_starts_ns"] = rest[n:]
    return out


def _as_int(name, value):
    try:
        value = int(value)
    except Exception:
        raise TypeError(f"{name} must be int-like, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _vkey_from_arg(x):
    """Accept a VirtualLaserKey, its NAME, or its VALUE (see the singlet
    scan: LabRAD flattens an enum to its value, a literal arrives as the
    name)."""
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
            f"Names: {[k.name for k in VirtualLaserKey]}.")
    raise TypeError(f"Bad virtual laser key: {x!r}")


def _clean(train):
    """Drop zero-length entries and merge neighbours at the same level.

    A NEGATIVE length means the arithmetic is wrong; dropping it would
    quietly shift everything after it, so it raises instead.
    """
    out = []
    for dur, lvl in train:
        dur = int(dur)
        if dur < 0:
            raise ValueError(f"Negative duration {dur} in pulse train {train}")
        if dur == 0:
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


def plan_timing(pol_ns, readout_ns, uwave_ns, gap_ns,
                uwave_delay_ns, laser_delay_ns, ti_sapph_delay_ns=0,
                pre_ns=None, post_ns=DEFAULT_POST_NS,
                rep_pad_ns=DEFAULT_REP_PAD_NS,
                trig_trim_ns=DEFAULT_TRIG_TRIM_NS,
                min_gate_spacing_ns=None):
    """All sequence arithmetic in one pure function, no hardware, no config.

    All times are nanoseconds in the LIGHT frame (after delay
    compensation), which is also the frame of the DAQ trigger, since that
    line has no delay of its own.
    """
    if min_gate_spacing_ns is None:
        min_gate_spacing_ns = MIN_GATE_SPACING_NS
    pol_ns = _as_int("pol_ns", pol_ns)
    readout_ns = _as_int("readout_ns", readout_ns)
    uwave_ns = _as_int("uwave_ns", uwave_ns)
    gap_ns = _as_int("gap_ns", gap_ns)
    rep_pad_ns = _as_int("rep_pad_ns", rep_pad_ns)
    min_gate_spacing_ns = _as_int("min_gate_spacing_ns", min_gate_spacing_ns)
    # The Ti:sapph delay is included even when it is not pulsing, so that
    # swapping lasers never moves anything else.
    max_delay = max(_as_int("uwave_delay_ns", uwave_delay_ns),
                    _as_int("laser_delay_ns", laser_delay_ns),
                    _as_int("ti_sapph_delay_ns", ti_sapph_delay_ns))

    trig_guard_samples = -(-TRIG_PULSE_NS // SAMPLE_NS)      # ceil

    readout_in_block = pol_ns + gap_ns + uwave_ns + gap_ns
    experiment_ns = readout_in_block + readout_ns

    # Signed, and deliberately NOT rounded -- that is its whole purpose
    trig_trim_ns = int(trig_trim_ns)
    if abs(trig_trim_ns) >= SAMPLE_NS:
        raise ValueError(
            f"trig_trim_ns={trig_trim_ns} is a whole sample or more; use "
            f"pre_ns for that and keep the trim inside +/-{SAMPLE_NS} ns")

    # Default pre_ns: the pre-window (after the trigger guard) just reaches
    # back over the MW window, see note 3.  The trim moves the trigger, so
    # it is part of the sum.
    if pre_ns is None:
        pre_ns = (trig_guard_samples * SAMPLE_NS + gap_ns + uwave_ns
                  - trig_trim_ns)
    pre_ns = _as_int("pre_ns", pre_ns)
    post_ns = _as_int("post_ns", post_ns)
    # Whole samples, so the burst windows sit at consistent phases
    pre_ns += (-pre_ns) % SAMPLE_NS
    post_ns += (-post_ns) % SAMPLE_NS

    # The first trigger fires pre_ns + trig_trim_ns before the first
    # readout.  If that would be before t = 0, lengthen the dark lead-in.
    front = max(max_delay, pre_ns + trig_trim_ns - readout_in_block)

    readout_samples = -(-readout_ns // SAMPLE_NS)
    burst_samples = (pre_ns // SAMPLE_NS + readout_samples
                     + post_ns // SAMPLE_NS)

    # Natural block: long enough that (a) the burst's settled tail ends
    # before the next polarization pulse, and (b) the burst ends before the
    # next gate's trigger.  Then padded up to the minimum gate spacing
    # (note 1); the padding is all dark tail.
    natural_block = max(experiment_ns + post_ns + GUARD_NS,
                        burst_samples * SAMPLE_NS + GUARD_NS)
    block_ns = max(natural_block, min_gate_spacing_ns)
    tail_ns = block_ns - experiment_ns

    n_blocks = len(BLOCK_USE_MW)
    period_ns = front + n_blocks * block_ns + rep_pad_ns

    readout_starts = [front + b * block_ns + readout_in_block
                      for b in range(n_blocks)]
    # Positive trim fires the trigger EARLIER, same sense as the singlet scan
    trig_starts = [r - pre_ns - trig_trim_ns for r in readout_starts]
    sig_block = BLOCK_USE_MW.index(True)
    mw_start = front + sig_block * block_ns + pol_ns + gap_ns

    # How far the pre-window reaches back into the polarization pulse
    pre_window_start = trig_starts[0] + trig_guard_samples * SAMPLE_NS
    pre_window_pol_overlap_ns = max(0, front + pol_ns - pre_window_start)

    return {
        "period_ns": period_ns,
        "block_ns": block_ns,
        "front_ns": front,
        "pol_ns": pol_ns,
        "gap_ns": gap_ns,
        "uwave_ns": uwave_ns,
        "readout_ns": readout_ns,
        "tail_ns": tail_ns,
        "rep_pad_ns": rep_pad_ns,
        "pre_ns": pre_ns,
        "post_ns": post_ns,
        "burst_samples": burst_samples,
        "trig_guard_samples": trig_guard_samples,
        "trig_trim_ns": trig_trim_ns,
        "n_blocks": n_blocks,
        "experiment_ns": experiment_ns,
        "natural_block_ns": natural_block,
        "readout_starts_ns": readout_starts,
        "trig_starts_ns": trig_starts,
        "mw_pulse_ns": (mw_start, mw_start + uwave_ns),
        "gate_spacing_ns": block_ns,
        # The gap from the last gate of a period to the first gate of the
        # next is longer than the in-period gap by exactly this much
        "rep_boundary_extra_ns": front + rep_pad_ns,
        "pre_window_pol_overlap_ns": pre_window_pol_overlap_ns,
        "gate_labels": GATE_LABELS,
        "block_use_mw": BLOCK_USE_MW,
    }


def _unpack_args(args):
    """Positional args -> named values.  Optional entries are read BY INDEX,
    so a short list silently takes defaults for everything past its end."""
    args = list(args)
    if not 6 <= len(args) <= len(ARG_NAMES):
        raise ValueError(
            f"args must be [{', '.join(ARG_NAMES[:6])}] followed by up to "
            f"{len(ARG_NAMES) - 6} optional "
            f"[{', '.join(ARG_NAMES[6:])}]; got {len(args)} entries")

    def _opt(i, default):
        if len(args) > i and args[i] is not None:
            return int(args[i])
        return default

    (pol_ns, readout_ns, uwave_ind,
     spin_pol_vkey, readout_vkey, laser_power) = args[:6]
    pre_ns = _opt(6, None)                         # None = auto, see note 3
    post_ns = _opt(7, DEFAULT_POST_NS)
    rep_pad_ns = _opt(8, DEFAULT_REP_PAD_NS)
    trig_trim_ns = _opt(9, DEFAULT_TRIG_TRIM_NS)   # may be negative
    gap_ns = _opt(10, DEFAULT_GAP_NS)
    uwave_ns = args[11] if len(args) > 11 else None
    min_gate_spacing_ns = _opt(12, None)           # None = MIN_GATE_SPACING_NS
    return (pol_ns, readout_ns, uwave_ind, spin_pol_vkey, readout_vkey,
            laser_power, pre_ns, post_ns, rep_pad_ns, trig_trim_ns, gap_ns,
            uwave_ns, min_gate_spacing_ns)


def _block_train(pol_lvl, mw_lvl, readout_lvl, p):
    """One block's worth of (duration, level) entries for one channel."""
    return [
        (p["pol_ns"], pol_lvl),
        (p["gap_ns"], LOW),
        (p["uwave_ns"], mw_lvl),
        (p["gap_ns"], LOW),
        (p["readout_ns"], readout_lvl),
        (p["tail_ns"], LOW),
    ]


def _channel_train(delay, block_levels, p):
    """Full-period train: delay-compensated lead-in, one block per gate,
    then the rep pad."""
    train = [(p["front_ns"] - delay, LOW)]
    for levels in block_levels:
        train.extend(_block_train(*levels, p))
    train.append((p["rep_pad_ns"] + delay, LOW))
    return _clean(train)


def _laser_train(delay, pol_lvl, readout_lvl, p):
    """One laser: the polarization and readout pulses of every gate at the
    given levels, dark everywhere else.  Same in both gates, so REF and SIG
    always see identical light."""
    return _channel_train(
        delay, [(pol_lvl, LOW, readout_lvl)] * p["n_blocks"], p)


def _on_off(lvl):
    return "ON " if lvl == HIGH else "off"


def get_seq(pulse_streamer, config, args, num_reps=1):
    # num_reps is accepted for call-signature compatibility and unused: the
    # pulse streamer loops this one-period sequence and the DAQ is armed per
    # gate, so nothing in here depends on the repetition count.
    (pol_ns, readout_ns, uwave_ind, spin_pol_vkey, readout_vkey_arg,
     laser_power, pre_ns, post_ns, rep_pad_ns, trig_trim_ns, gap_ns,
     uwave_ns_arg, min_gate_spacing_ns) = _unpack_args(args)

    uwave_ind = int(uwave_ind)
    readout_vkey = _vkey_from_arg(readout_vkey_arg)
    pulser_wiring = config["Wiring"]["PulseGen"]

    # The BNC to the DAQ6510 rear-panel EXT TRIG IN, same fallback chain as
    # the singlet scan
    if "do_daq_trigger" in pulser_wiring:
        do_daq_trigger = pulser_wiring["do_daq_trigger"]
    elif "do_pd_gate" in pulser_wiring:
        do_daq_trigger = pulser_wiring["do_pd_gate"]
    else:
        do_daq_trigger = pulser_wiring["do_apd_gate"]
        print("[pulsed_resonance_pd] no do_daq_trigger or do_pd_gate in "
              "wiring; reusing do_apd_gate for the DAQ trigger")
    do_sample_clock = pulser_wiring["do_sample_clock"]

    # Microwaves
    vsg = tb.get_virtual_sig_gen_dict(uwave_ind)
    sig_gen_name = vsg["physical_name"]
    do_sig_gen_gate = pulser_wiring[f"do_{sig_gen_name}_dm"]
    uwave_delay = _as_int(
        "uwave_delay",
        config["Microwaves"]["PhysicalSigGens"][sig_gen_name]["delay"])
    if uwave_ns_arg is None:
        pi_pulse = vsg.get("pi_pulse")
        if pi_pulse is None or int(pi_pulse) <= 0:
            raise ValueError(
                f"uwave_ns is None and virtual sig gen {uwave_ind} has no "
                f"usable pi_pulse ({pi_pulse!r}); SIG would just be a second "
                "REF. Pass uwave_ns, or set pi_pulse in the config.")
        uwave_ns_arg = pi_pulse

    # Laser delays: green from readout_vkey, Ti:sapph from the same config
    # entry the singlet scan uses
    laser_name = tb.get_physical_laser_name(readout_vkey)
    laser_delay = _as_int(
        "laser_delay",
        config["Optics"]["PhysicalLasers"][laser_name]["delay"])
    ti_sapph_delay = 0
    if TI_SAPPH_CHANNEL is not None:
        ti_sapph_delay = _as_int(
            "ti_sapph_delay",
            config["Optics"]["PhysicalLasers"]["laser_TISAPPH"]["delay"])

    p = plan_timing(pol_ns, readout_ns, uwave_ns_arg, gap_ns,
                    uwave_delay, laser_delay, ti_sapph_delay,
                    pre_ns, post_ns, rep_pad_ns, trig_trim_ns,
                    min_gate_spacing_ns)
    period = p["period_ns"]

    # ---- sanity checks, warned about rather than enforced ----
    if p["block_ns"] < SAFE_GATE_SPACING_NS:
        print(f"[pulsed_resonance_pd] WARNING: gates are only "
              f"{p['block_ns']} ns apart. The DAQ trigger model may not "
              f"return to WAIT in time and edges will be dropped. Run "
              f"check_gate_timing() before trusting a long scan.")
    if p["pre_ns"] <= TRIG_PULSE_NS:
        print(f"[pulsed_resonance_pd] WARNING: pre_ns={p['pre_ns']} leaves "
              f"no sample between the {TRIG_PULSE_NS} ns trigger pulse and "
              f"the readout, so there is no clean pre-window.")
    if p["pre_window_pol_overlap_ns"] > 0:
        print(f"[pulsed_resonance_pd] WARNING: the pre-window reaches "
              f"{p['pre_window_pol_overlap_ns']} ns back into the "
              f"polarization pulse, so it is not dark. Lengthen gap_ns or "
              f"shorten pre_ns.")

    padded = (" (padded to MIN_GATE_SPACING_NS)"
              if p["block_ns"] > p["natural_block_ns"] else "")
    print(f"[pulsed_resonance_pd] pol={p['pol_ns']} read={p['readout_ns']} "
          f"uwave={p['uwave_ns']} gap={p['gap_ns']} -> "
          f"experiment={p['experiment_ns']} ns, block={p['block_ns']} ns"
          f"{padded}, period={period} ns; burst={p['burst_samples']} samples "
          f"(pre={p['pre_ns']}, post={p['post_ns']})")

    seq = Sequence()

    # ---- DAQ trigger: one edge per gate, pre_ns before each readout ----
    trig_train = []
    cursor = 0
    for t in p["trig_starts_ns"]:
        trig_train.append((t - cursor, LOW))
        trig_train.append((TRIG_PULSE_NS, HIGH))
        cursor = t + TRIG_PULSE_NS
    trig_train.append((period - cursor, LOW))
    seq.setDigital(do_daq_trigger, _check_train(
        "daq_trigger", _clean(trig_train), period))

    # ---- Sample clock: APD-era leftover, kept as a per-period scope
    #      marker.  Skipped if it shares the trigger's channel. ----
    if do_sample_clock != do_daq_trigger:
        clk_train = _clean([(period - 200, LOW), (100, HIGH), (100, LOW)])
        seq.setDigital(do_sample_clock,
                       _check_train("sample_clock", clk_train, period))

    # ---- Microwaves: dark in REF, the pulse in SIG ----
    seq.setDigital(do_sig_gen_gate, _check_train("microwave", _channel_train(
        uwave_delay,
        [(LOW, HIGH if use_mw else LOW, LOW) for use_mw in p["block_use_mw"]],
        p), period))

    # ==================================================================
    # LASERS.  Edit the HIGH/LOW levels here to choose which laser pulses.
    # Each laser gets (polarization pulse, readout pulse), used in both
    # gates.  Timing does not change when you swap.
    #
    #   green only (default):          green = HIGH, HIGH   Ti:s = LOW,  LOW
    #   Ti:sapph only:                 green = LOW,  LOW    Ti:s = HIGH, HIGH
    #   green pol + Ti:sapph readout:  green = HIGH, LOW    Ti:s = LOW,  HIGH
    # ==================================================================

    # Green, through readout_vkey
    green_pol, green_read = LOW, LOW
    laser_train = _laser_train(laser_delay, green_pol, green_read, p)
    tb.process_laser_seq(seq, readout_vkey,
                         _check_train("green", laser_train, period))

    # Ti:sapph, on TI_SAPPH_CHANNEL
    if TI_SAPPH_CHANNEL is not None:
        ti_sapph_pol, ti_sapph_read = HIGH,HIGH
        ti_sapph_train = _laser_train(ti_sapph_delay, ti_sapph_pol,
                                      ti_sapph_read, p)
        # Or ON for the whole period, as in resonance_pd.py:
        # ti_sapph_train = [(period, HIGH)]
        seq.setDigital(TI_SAPPH_CHANNEL,
                       _check_train("ti_sapph", ti_sapph_train, period))
        ti_txt = (f"Ti:sapph (D{TI_SAPPH_CHANNEL}): "
                  f"pol {_on_off(ti_sapph_pol)} read {_on_off(ti_sapph_read)}")
    else:
        ti_txt = "Ti:sapph not driven"
    print(f"[pulsed_resonance_pd] green: pol {_on_off(green_pol)} "
          f"read {_on_off(green_read)} | {ti_txt}")

    final = OutputState([], 0.0, 0.0)

    # The full breakdown, not just the period: the routine runs in another
    # process with a config that may have been loaded at a different time,
    # so it should place its windows from what the hardware actually plays.
    ret = [p[name] for name in RETURN_SCALARS]
    ret.extend(p["readout_starts_ns"])
    ret.extend(p["trig_starts_ns"])
    return seq, final, [int(v) for v in ret]


if __name__ == "__main__":
    from utils import common

    cfg = common.get_config_dict()
    #        pol   read  ind  spin_pol_vkey  readout_vkey    power
    args = [2000, 1000, 0, "SPIN_POL", "SPIN_READOUT", None]
    seq, final, ret = get_seq(None, cfg, args)
    parsed = parse_return(ret)
    print("\nreturn:")
    for name in RETURN_SCALARS:
        print(f"  {name:22s} {parsed[name]}")
    print(f"  {'readout_starts_ns':22s} {parsed['readout_starts_ns']}")
    print(f"  {'trig_starts_ns':22s} {parsed['trig_starts_ns']}")
    seq.plot()