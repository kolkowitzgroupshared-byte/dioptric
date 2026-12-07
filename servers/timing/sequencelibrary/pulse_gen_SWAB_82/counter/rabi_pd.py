# -*- coding: utf-8 -*-
"""
Rabi sequence for ANALOG photodiode readout with a Keithley DAQ6510 in
DIGITIZE mode (1 MS/s, 1 us aperture).

Drop this in the same directory as rabi.py.  seq_file = "rabi_pd.py".

WHAT IS DIFFERENT FROM rabi.py, AND WHY
---------------------------------------
1.  No APD gate.  The DAQ is not gated -- once triggered it free-runs at
    1 MS/s.  Readout windows are cut out of the recorded trace by array
    index afterwards, in the routine, not by hardware here.

2.  ONE trigger edge per period, at t = 0.  The DAQ is armed for a SINGLE
    edge and then digitizes straight through many repetitions; every edge
    after the first is ignored.  Per-repetition re-arming is impossible at
    a ~20 us period -- the trigger model cannot get back to WAIT that fast.

3.  FIXED PERIOD.  The MW pulse is padded out to max_tau, so the period is
    identical for every tau in the sweep.  Sample indices found once are
    then valid for the whole sweep, and you are not re-locating windows at
    every step.

4.  The period is forced to a whole number of microseconds, so every
    repetition starts on a DAQ sample boundary and the flat capture can be
    reshaped to (num_reps, samples_per_period) and averaged down the
    repetition axis.

5.  Wide dark gaps (gap_ns) either side of the MW pulse.  In rabi.py the
    polarization pulse and the readout pulse are only ~400 ns apart, which
    at 1 us/sample lands them in the SAME sample.  They have to be several
    microseconds apart to be separable at all.

6.  A long dark pad at the end of the period (>= 4 us).  This makes the
    period pattern asymmetric, so the cross-correlation in the routine can
    identify the period start unambiguously.  Without it the ref and sig
    halves are identical under a half-period shift and you can silently
    swap them -- which inverts the Rabi curve.

Args:
    [tau_ns, max_tau_ns, polarization_ns, readout_ns, gap_ns, tail_ns,
     uwave_ind, readout_vkey, laser_power]

Returns [period_ns, ref_readout_ns, sig_readout_ns] so the routine can
cross-check its own copy of the timing arithmetic.
"""

from pulsestreamer import Sequence, OutputState
import numpy as np

from utils import tool_belt as tb
from utils.constants import Digital, VirtualLaserKey

LOW = Digital.LOW
HIGH = Digital.HIGH

SAMPLE_NS = 1000        # 1 us at 1 MS/s
MIN_END_PAD_NS = 4000   # asymmetry marker; see note 6 above

# Width of the DAQ trigger pulse.  The DAQ6510 rear-panel EXT TRIG input
# wants a pulse comfortably wider than its own input filter -- 100 ns (what
# rabi.py used for the tagger sample clock) may be too narrow.  If arm()
# times out waiting to leave IDLE, widen this first.
TRIG_PULSE_NS = 2000


def _as_int(name, value):
    try:
        value = int(value)
    except Exception:
        raise TypeError(f"{name} must be int-like, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _vkey_from_arg(x):
    if isinstance(x, VirtualLaserKey):
        return x
    if isinstance(x, str):
        return VirtualLaserKey[x.split(".")[-1]]
    raise TypeError(f"Bad virtual laser key: {x!r}")


def _clean(train):
    """Drop zero-length entries and merge neighbours at the same level.

    tau_ns = 0 is a legitimate Rabi point, and front_buffer - delay is 0
    whenever one channel holds the largest delay, so zero-length entries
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


def plan_timing(polarization_ns, readout_ns, max_tau_ns, gap_ns, tail_ns,
                uwave_delay_ns, laser_delay_ns, align_ns=0):
    """All sequence arithmetic in one pure function.

    The routine has its own copy of this and compares results, so a change
    here that is not mirrored there shows up immediately instead of as a
    quietly mis-placed readout window.

    All times are nanoseconds measured from the DAQ TRIGGER EDGE (t = 0),
    i.e. after delay compensation, which is the frame the light lives in.
    """
    polarization_ns = _as_int("polarization_ns", polarization_ns)
    readout_ns = _as_int("readout_ns", readout_ns)
    max_tau_ns = _as_int("max_tau_ns", max_tau_ns)
    gap_ns = _as_int("gap_ns", gap_ns)
    tail_ns = _as_int("tail_ns", tail_ns)

    # front = max(int(uwave_delay_ns), int(laser_delay_ns))
    front = max(int(uwave_delay_ns), int(laser_delay_ns)) + int(align_ns)
    # One experiment = polarize, dark gap, MW window, dark gap, read, tail
    # exp_ns = (polarization_ns + gap_ns + max_tau_ns + gap_ns
    #           + readout_ns + tail_ns)
    # core = front + 2 * exp_ns
    exp_ns = (polarization_ns + gap_ns + max_tau_ns + gap_ns
              + readout_ns + tail_ns)
    # The two readouts are exactly exp_ns apart, so exp_ns must be a whole
    # number of samples or they land at different sub-sample phases. Absorb
    # the remainder into the tail -- it is dead time anyway.
    exp_pad = (-exp_ns) % SAMPLE_NS
    tail_ns += exp_pad
    exp_ns += exp_pad
    core = front + 2 * exp_ns

    # Pad so the period is a whole number of microseconds AND the trailing
    # dark run is at least MIN_END_PAD_NS longer than the mid-period one.
    end_pad = MIN_END_PAD_NS + (-(core + MIN_END_PAD_NS)) % SAMPLE_NS
    period_ns = core + end_pad

    ref_readout_ns = front + polarization_ns + gap_ns + max_tau_ns + gap_ns
    sig_readout_ns = ref_readout_ns + exp_ns

    return {
        "front_ns": front,
        "exp_ns": exp_ns,
        "core_ns": core,
        "end_pad_ns": end_pad,
        "period_ns": period_ns,
        "samples_per_period": period_ns // SAMPLE_NS,
        "polarization_ns": polarization_ns,
        "readout_ns": readout_ns,
        "max_tau_ns": max_tau_ns,
        "gap_ns": gap_ns,
        "tail_ns": tail_ns,
        # Laser-on intervals, for the template the routine correlates against
        "laser_pulses": [
            (front, front + polarization_ns),
            (ref_readout_ns, ref_readout_ns + readout_ns),
            (front + exp_ns, front + exp_ns + polarization_ns),
            (sig_readout_ns, sig_readout_ns + readout_ns),
        ],
        "ref_readout_ns": ref_readout_ns,
        "sig_readout_ns": sig_readout_ns,
        # Baseline: dark, MW-free, well clear of any laser pulse
        "base_start_ns": core + 1000,
        "base_end_ns": period_ns - 1000,
    }


def get_seq(pulse_streamer, config, args):
    # (tau_ns, max_tau_ns, polarization_ns, readout_ns, gap_ns, tail_ns,
    #  uwave_ind, readout_vkey_arg, laser_power) = args
    (tau_ns, max_tau_ns, polarization_ns, readout_ns, gap_ns, tail_ns,
     uwave_ind, readout_vkey_arg, laser_power, align_ns) = args

    tau_ns = _as_int("tau_ns", tau_ns)
    max_tau_ns = _as_int("max_tau_ns", max_tau_ns)
    if tau_ns > max_tau_ns:
        raise ValueError(f"tau_ns {tau_ns} exceeds max_tau_ns {max_tau_ns}")

    uwave_ind = int(uwave_ind)
    readout_vkey = _vkey_from_arg(readout_vkey_arg)

    pulser_wiring = config["Wiring"]["PulseGen"]

    # The BNC that goes to the DAQ6510 rear-panel EXT TRIG IN.  If you have
    # a dedicated line, add "do_daq_trigger" to the wiring dict; otherwise
    # this reuses the sample clock channel.
    do_daq_trigger = pulser_wiring.get("do_daq_trigger",
                                       pulser_wiring["do_pd_gate"])

    vsg = tb.get_virtual_sig_gen_dict(uwave_ind)
    sig_gen_name = vsg["physical_name"]
    do_sig_gen_gate = pulser_wiring[f"do_{sig_gen_name}_dm"]
    uwave_delay = int(
        config["Microwaves"]["PhysicalSigGens"][sig_gen_name]["delay"])

    laser_name = tb.get_physical_laser_name(readout_vkey)
    laser_delay = int(config["Optics"]["PhysicalLasers"][laser_name]["delay"])

    # p = plan_timing(polarization_ns, readout_ns, max_tau_ns, gap_ns, tail_ns,
    #                 uwave_delay, laser_delay)
    p = plan_timing(polarization_ns, readout_ns, max_tau_ns, gap_ns, tail_ns,
                    uwave_delay, laser_delay, align_ns)

    front = p["front_ns"]
    exp_ns = p["exp_ns"]
    end_pad = p["end_pad_ns"]
    period = p["period_ns"]
    pol = p["polarization_ns"]
    read = p["readout_ns"]
    gap = p["gap_ns"]
    tail = p["tail_ns"]

    print(f"[rabi_daq.py] tau={tau_ns} max_tau={max_tau_ns} pol={pol} "
          f"read={read} gap={gap} tail={tail} -> period={period} ns "
          f"({p['samples_per_period']} samples @ 1 MS/s)")

    seq = Sequence()

    # -- DAQ trigger: one edge at t = 0, no delay compensation ----------
    seq.setDigital(do_daq_trigger, _clean([
        (TRIG_PULSE_NS, HIGH),
        (period - TRIG_PULSE_NS, LOW),
    ]))
    do_sample_clock = pulser_wiring["do_sample_clock"]
    seq.setDigital(do_sample_clock, _clean([
            (period - 200, LOW),
            (100, HIGH),
            (100, LOW),
    ]))
    # -- Microwaves: off through the reference half, on for tau in the
    #    signal half, then padded out to max_tau so the period is fixed --
    seq.setDigital(do_sig_gen_gate, _clean([
        (front - uwave_delay, LOW),
        (exp_ns, LOW),                       # reference experiment, MW off
        (pol + gap, LOW),
        (tau_ns, HIGH),
        # (tau_ns, LOW),
        (max_tau_ns - tau_ns, LOW),
        (gap + read + tail, LOW),
        (end_pad + uwave_delay, LOW),
    ]))

    # -- Laser: polarize + read, twice ----------------------------------
    laser_train = _clean([
        (front - laser_delay, LOW),
        # reference
        (pol, HIGH),
        (gap + max_tau_ns + gap, LOW),
        (read, HIGH),
        (tail, LOW),
        # signal
        (pol, HIGH),
        (gap + max_tau_ns + gap, LOW),
        (read, HIGH),
        (tail, LOW),
        # asymmetry pad
        (end_pad + laser_delay, LOW),
    ])
    tb.process_laser_seq(seq, readout_vkey, laser_train)

    final = OutputState([], 0.0, 0.0)
    return seq, final, [int(period),
                        int(p["ref_readout_ns"]),
                        int(p["sig_readout_ns"])]


if __name__ == "__main__":
    from utils import common

    cfg = common.get_config_dict()
    #        tau  max_tau  pol   read  gap   tail  ind  vkey            power
    args = [200, 500, 2000, 1000, 2000, 2000, 0, "SPIN_READOUT", None, 0]
    seq, final, ret = get_seq(None, cfg, args)
    print("period, ref_readout, sig_readout (ns):", ret)
    seq.plot()