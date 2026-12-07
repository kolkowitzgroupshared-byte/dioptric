# # -*- coding: utf-8 -*-
# """
# resonance_pd.py -- CW-ODMR sequence with the APD gate swapped for a DAQ6510
# external trigger.

# Layout of one period (all times from the start of the period):

#     front_buffer      settle   REF window        meas_buffer
#     |-----------------|--------|=================|-----------|
#                                ^ ref_trig
#                       settle   SIG window        meas_buffer
#     |--------------------------|=================|-----------|
#                                ^ sig_trig
#     MW physically OFF ........................ ON from (sig_trig - settle)
#                                                   through the end of the period

# What is different from the APD version, and why it matters
# ----------------------------------------------------------
# With the tagger, the GATE WIDTH *was* the integration time. With the DAQ6510
# it is not. The DAQ triggers on the RISING edge and then integrates for its own
# aperture:

#     aperture_s = NPLC / mains_hz          (NPLC 1.0 -> 16.67 ms at 60 Hz)

# which is set in a completely different file. The aperture can and often does
# run PAST the end of the gate. So every timing constraint here is written
# against `aperture_ns`, not against `readout_ns`. Pass the real aperture in
# (the routine computes it from nplc) or the checks below are decoration.

# Two constraints, and they collapse into one inequality:
#     (a) the MW must not turn on while the REF reading is still integrating
#     (b) the MW must not turn off while the SIG reading is still integrating
# both reduce to
#         readout_ns + meas_buffer >= aperture_ns
# and separately the DAQ must finish and re-arm inside the trigger spacing:
#         aperture_ns + overhead <= settle + readout_ns + meas_buffer

# The MW train is built explicitly from ref_trig / sig_trig rather than from
# period // 2. The old half-period form happened to satisfy both constraints,
# but only as an accident of the arithmetic -- change meas_buffer and it stops
# being true with nothing to tell you.

# Trigger edge
# ------------
# Use "RIS". With "EITH" and a wide gate you get two readings per window and
# ref/sig pairing breaks.
# """

# from pulsestreamer import Sequence, OutputState
# import numpy as np

# from utils import tool_belt as tb
# from utils.constants import Digital, VirtualLaserKey

# LOW = Digital.LOW
# HIGH = Digital.HIGH

# # All three of these are overridable per-call from the routine (see get_seq's
# # arg list). Prefer the arg: the pulse-gen server caches this module with
# # importlib, so a constant edited HERE needs a server restart.

# # Dead time between the MW gate toggling and the DAQ trigger edge. This is
# # also the settling margin the PD/transimpedance amp gets before the DAQ
# # starts integrating.
# MW_SETTLE_NS = 200_000

# # Gap between the two readout gates. None = config CommonDurations/
# # cw_meas_buffer. Override here rather than in the config -- that key is
# # shared with every other sequence that reads it.
# MEAS_BUFFER_NS = None

# # Width of the HIGH pulse on do_pd_gate. The DAQ triggers on the rising edge
# # and ignores everything after it, so a narrow pulse and a full-window gate are
# # electrically equivalent -- but narrow guarantees a long LOW time between
# # pulses, and a too-short LOW is a classic cause of dropped triggers.
# TRIG_WIDTH_NS = 50_000

# # Assumed DAQ aperture if the caller does not pass one. NPLC 1.0 at 60 Hz.
# DEFAULT_APERTURE_NS = 16_667_000

# # Rough per-reading overhead (re-arm, buffer write) on top of the aperture.
# OVERHEAD_NS = 1_500_000

# # Leave the readout laser ON in the sequence's final output state. Otherwise
# # the laser goes dark between frequency points, and both the laser output and
# # the PD/amp offset have thermal time constants in that range -- the first reps
# # of every point then sit on a transient.
# KEEP_LASER_ON = True


# def _as_int64(name, v):
#     try:
#         iv = int(v)
#     except Exception:
#         raise TypeError(f"{name} must be int-like, got {type(v).__name__}: {v!r}")
#     if iv < 0:
#         raise ValueError(f"{name} must be >= 0, got {iv}")
#     return np.int64(iv)


# def _vkey_from_arg(x):
#     if isinstance(x, VirtualLaserKey):
#         return x
#     if isinstance(x, str):
#         name = x.split(".")[-1]
#         try:
#             return VirtualLaserKey[name]
#         except Exception:
#             return VirtualLaserKey(x)
#     raise TypeError(f"Bad virtual laser key: {x!r}")


# def _nonzero(train):
#     """Pulse streamer dislikes zero-length segments; drop them."""
#     return [(int(d), lvl) for (d, lvl) in train if int(d) > 0]


# def _laser_on_final_state(pulser_wiring, laser_name, laser_power):
#     """Best-effort OutputState with the readout laser still on.

#     Falls back to all-low with a printed warning if the wiring keys are not
#     where this expects them -- worth checking once against your config.
#     """
#     if not KEEP_LASER_ON:
#         return OutputState([], 0.0, 0.0)

#     digital = []
#     analog = [0.0, 0.0]
#     found = False

#     dm_key = f"do_{laser_name}_dm"
#     am_key = f"ao_{laser_name}_am"

#     if dm_key in pulser_wiring:
#         digital.append(int(pulser_wiring[dm_key]))
#         found = True
#     if am_key in pulser_wiring:
#         ch = int(pulser_wiring[am_key])
#         if laser_power is None:
#             print(
#                 f"  note: {laser_name} is analog-modulated but laser_power is "
#                 "None, so the final state cannot hold it on."
#             )
#         elif ch in (0, 1):
#             analog[ch] = float(laser_power)
#             found = True

#     if not found:
#         print(
#             f"  note: no wiring entry {dm_key!r} or {am_key!r}; the laser will "
#             "go dark between points. Adjust _laser_on_final_state() or set "
#             "KEEP_LASER_ON = False."
#         )
#     return OutputState(digital, analog[0], analog[1])


# def get_seq(pulse_streamer, config, args):
#     """args = [readout_ns, uwave_ind, readout_vkey, laser_power,
#                mw_settle_ns, meas_buffer_ns, aperture_ns, trig_width_ns]

#     Everything from index 4 on is optional; a 4-item call still works.
#     """
#     args = list(args) + [None] * (8 - len(args))
#     (
#         readout_ns,
#         uwave_ind,
#         readout_vkey_arg,
#         laser_power,
#         mw_settle_arg,
#         meas_buffer_arg,
#         aperture_arg,
#         trig_width_arg,
#     ) = args[:8]

#     readout_ns = _as_int64("readout_ns", readout_ns)
#     uwave_ind = int(uwave_ind)
#     readout_vkey = _vkey_from_arg(readout_vkey_arg)

#     pulser_wiring = config["Wiring"]["PulseGen"]
#     do_sample_clock = pulser_wiring["do_sample_clock"]
#     # was do_apd_gate -- this is the channel patched to DAQ6510 EXT TRIG IN
#     do_pd_gate = pulser_wiring["do_pd_gate"]

#     # MW source from virtual sig gen
#     vsg = tb.get_virtual_sig_gen_dict(uwave_ind)
#     sig_gen_name = vsg["physical_name"]
#     uwave_delay = _as_int64(
#         "uwave_delay",
#         config["Microwaves"]["PhysicalSigGens"][sig_gen_name]["delay"],
#     )
#     do_sig_gen_gate = pulser_wiring[f"do_{sig_gen_name}_dm"]

#     # Laser timing
#     laser_name = tb.get_physical_laser_name(readout_vkey)
#     laser_delay = _as_int64(
#         "laser_delay",
#         config["Optics"]["PhysicalLasers"][laser_name]["delay"],
#     )

#     # precedence for each knob: seq arg -> module constant -> config default
#     if meas_buffer_arg is not None:
#         mb = meas_buffer_arg
#     elif MEAS_BUFFER_NS is not None:
#         mb = MEAS_BUFFER_NS
#     else:
#         mb = config["CommonDurations"]["cw_meas_buffer"]
#     meas_buffer = _as_int64("meas_buffer", mb)

#     settle = _as_int64(
#         "mw_settle", MW_SETTLE_NS if mw_settle_arg is None else mw_settle_arg
#     )
#     aperture = _as_int64(
#         "aperture", DEFAULT_APERTURE_NS if aperture_arg is None else aperture_arg
#     )
#     trig_width = TRIG_WIDTH_NS if trig_width_arg is None else trig_width_arg

#     front_buffer = np.int64(max(int(uwave_delay), int(laser_delay)))
#     spacing = np.int64(settle + readout_ns + meas_buffer)
#     ref_trig = np.int64(front_buffer + settle)
#     sig_trig = np.int64(ref_trig + spacing)
#     period = np.int64(front_buffer + 2 * spacing)

#     # ------------------------------------------------------------------
#     # Constraint checks, all against the APERTURE, not the gate width.
#     # ------------------------------------------------------------------
#     quiet_after_trig = np.int64(readout_ns + meas_buffer)   # trig -> MW edge
#     if quiet_after_trig < aperture:
#         raise ValueError(
#             f"readout_ns + meas_buffer ({int(quiet_after_trig)} ns) is shorter "
#             f"than the DAQ aperture ({int(aperture)} ns). The MW would toggle "
#             f"while a reading is still integrating -- REF would be "
#             f"contaminated and SIG truncated. Lengthen meas_buffer or lower "
#             f"NPLC."
#         )
#     if aperture + OVERHEAD_NS > spacing:
#         print(
#             f"  *** WARNING: aperture {int(aperture) / 1e6:.2f} ms + overhead "
#             f"does not fit in the trigger spacing {int(spacing) / 1e6:.2f} ms. "
#             f"Expect ~half the triggers to be dropped."
#         )

#     seq = Sequence()

#     # Sample clock
#     clk_train = (
#         [(int(period - 200), LOW), (100, HIGH), (100, LOW)]
#         if period >= 300
#         else [(int(period), LOW)]
#     )
#     seq.setDigital(do_sample_clock, _nonzero(clk_train))

#     # PD gate -> DAQ6510 EXT TRIG IN. The DAQ triggers on the RISING edge at
#     # the start of each window and ignores the rest of the pulse.
#     if trig_width is None:
#         gate = [(int(readout_ns), HIGH)]
#     else:
#         tw = _as_int64("trig_width", trig_width)
#         if tw >= readout_ns:
#             raise ValueError(
#                 f"trig_width ({int(tw)}) must be < readout_ns ({int(readout_ns)})"
#             )
#         gate = [(int(tw), HIGH), (int(readout_ns - tw), LOW)]

#     pd_train = _nonzero(
#         [
#             (int(front_buffer), LOW),
#             (int(settle), LOW),
#             *gate,
#             (int(meas_buffer), LOW),   # end of REF
#             (int(settle), LOW),
#             *gate,
#             (int(meas_buffer), LOW),   # end of SIG
#         ]
#     )
#     seq.setDigital(do_pd_gate, pd_train)

#     # ------------------------------------------------------------------
#     # MW gate, built from the trigger positions rather than period // 2.
#     # The gate is issued uwave_delay EARLY so the microwaves are physically
#     # present when we want them.
#     # ------------------------------------------------------------------
#     mw_phys_rise = np.int64(sig_trig - settle)      # settled `settle` before SIG
#     mw_gate_rise = np.int64(mw_phys_rise - uwave_delay)
#     mw_gate_fall = np.int64(period - uwave_delay)   # physically high to period end
#     if mw_gate_rise < 0 or mw_gate_fall <= mw_gate_rise:
#         raise ValueError(
#             f"MW gate window is degenerate (rise {int(mw_gate_rise)}, fall "
#             f"{int(mw_gate_fall)}). uwave_delay is probably larger than the "
#             "front buffer allows."
#         )
#     mw_train = _nonzero(
#         [
#             (int(mw_gate_rise), LOW),
#             (int(mw_gate_fall - mw_gate_rise), HIGH),
#             (int(period - mw_gate_fall), LOW),
#         ]
#     )
#     seq.setDigital(do_sig_gen_gate, mw_train)

#     # Laser: on continuously across both windows.
#     laser_train = [(int(period), HIGH)]
#     tb.process_laser_seq(seq, readout_vkey, laser_train)


#     # ------------------------------------------------------------------
#     # Diagnostics
#     # ------------------------------------------------------------------
#     lead_sig = int(sig_trig - mw_phys_rise)                     # == settle
#     clear_ref = int(mw_phys_rise - (ref_trig + aperture))
#     tail_sig = int(period - (sig_trig + aperture))
#     period_s = int(period) * 1e-9

#     print(
#         f"  period {period_s * 1e3:.3f} ms -> {2.0 / period_s:.1f} readings/s; "
#         f"trigger spacing {int(spacing) / 1e6:.3f} ms; "
#         f"aperture {int(aperture) / 1e6:.3f} ms"
#     )
#     print(
#         f"  trigger edges at {int(ref_trig) / 1e6:.4f} ms (ref) and "
#         f"{int(sig_trig) / 1e6:.4f} ms (sig); MW rises at "
#         f"{int(mw_phys_rise) / 1e6:.4f} ms"
#     )
#     print(
#         f"  MW settled {lead_sig / 1e3:+.1f} us before SIG; REF integration "
#         f"ends {clear_ref / 1e3:+.1f} us before MW rises; SIG integration ends "
#         f"{tail_sig / 1e3:+.1f} us before MW falls"
#     )
#     headroom = int(spacing - aperture - OVERHEAD_NS)
#     print(f"  spacing headroom over aperture+overhead: {headroom / 1e6:+.3f} ms")

#     final = _laser_on_final_state(pulser_wiring, laser_name, laser_power)
#     # period, spacing, ref_trig, sig_trig -- the routine reads [0] and [1]
#     return seq, final, [int(period), int(spacing), int(ref_trig), int(sig_trig)]


# if __name__ == "__main__":
#     from utils import common

#     cfg = common.get_config_dict()
#     #      readout, uwave_ind, vkey, power, settle,   meas_buf,   aperture
#     args = [10_000_000, 0, "IMAGING", None, 200_000, 23_133_000, 16_667_000]
#     seq, final, ret = get_seq(None, cfg, args)
#     print("Period (ns):", ret[0])
#     seq.plot()









# -*- coding: utf-8 -*-
"""
resonance_pd.py -- CW-ODMR sequence with the APD gate swapped for a DAQ6510
external trigger.

Layout of one period (all times from the start of the period):

    front_buffer      settle   REF window        meas_buffer
    |-----------------|--------|=================|-----------|
                               ^ ref_trig
                      settle   SIG window        meas_buffer
    |--------------------------|=================|-----------|
                               ^ sig_trig
    MW physically OFF ........................ ON from (sig_trig - settle)
                                                  through the end of the period

What is different from the APD version, and why it matters
----------------------------------------------------------
With the tagger, the GATE WIDTH *was* the integration time. With the DAQ6510
it is not. The DAQ triggers on the RISING edge and then integrates for its own
aperture:

    aperture_s = NPLC / mains_hz          (NPLC 1.0 -> 16.67 ms at 60 Hz)

which is set in a completely different file. The aperture can and often does
run PAST the end of the gate. So every timing constraint here is written
against `aperture_ns`, not against `readout_ns`. Pass the real aperture in
(the routine computes it from nplc) or the checks below are decoration.

Two constraints, and they collapse into one inequality:
    (a) the MW must not turn on while the REF reading is still integrating
    (b) the MW must not turn off while the SIG reading is still integrating
both reduce to
        readout_ns + meas_buffer >= aperture_ns
and separately the DAQ must finish and re-arm inside the trigger spacing:
        aperture_ns + overhead <= settle + readout_ns + meas_buffer

The MW train is built explicitly from ref_trig / sig_trig rather than from
period // 2. The old half-period form happened to satisfy both constraints,
but only as an accident of the arithmetic -- change meas_buffer and it stops
being true with nothing to tell you.

Trigger edge
------------
Use "RIS". With "EITH" and a wide gate you get two readings per window and
ref/sig pairing breaks.
"""

from pulsestreamer import Sequence, OutputState
import numpy as np

from utils import tool_belt as tb
from utils.constants import Digital, VirtualLaserKey

LOW = Digital.LOW
HIGH = Digital.HIGH

# All three of these are overridable per-call from the routine (see get_seq's
# arg list). Prefer the arg: the pulse-gen server caches this module with
# importlib, so a constant edited HERE needs a server restart.

# Dead time between the MW gate toggling and the DAQ trigger edge. This is
# also the settling margin the PD/transimpedance amp gets before the DAQ
# starts integrating.
MW_SETTLE_NS = 200_000

# Gap between the two readout gates. None = config CommonDurations/
# cw_meas_buffer. Override here rather than in the config -- that key is
# shared with every other sequence that reads it.
MEAS_BUFFER_NS = None

# Width of the HIGH pulse on do_pd_gate. The DAQ triggers on the rising edge
# and ignores everything after it, so a narrow pulse and a full-window gate are
# electrically equivalent -- but narrow guarantees a long LOW time between
# pulses, and a too-short LOW is a classic cause of dropped triggers.
TRIG_WIDTH_NS = 50_000

# Assumed DAQ aperture if the caller does not pass one. NPLC 1.0 at 60 Hz.
DEFAULT_APERTURE_NS = 16_667_000

# Rough per-reading overhead (re-arm, buffer write) on top of the aperture.
OVERHEAD_NS = 1_500_000

# Leave the readout laser ON in the sequence's final output state. Otherwise
# the laser goes dark between frequency points, and both the laser output and
# the PD/amp offset have thermal time constants in that range -- the first reps
# of every point then sit on a transient.
KEEP_LASER_ON = True

# Ti:Sapph digital line (D3). Held HIGH for the whole period, and in the final
# state too when KEEP_LASER_ON is set, so it stays on continuously alongside
# the readout laser. None = leave the Ti:Sapph off.
TI_SAPPH_CHANNEL = 3


def _as_int64(name, v):
    try:
        iv = int(v)
    except Exception:
        raise TypeError(f"{name} must be int-like, got {type(v).__name__}: {v!r}")
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return np.int64(iv)


def _vkey_from_arg(x):
    if isinstance(x, VirtualLaserKey):
        return x
    if isinstance(x, str):
        name = x.split(".")[-1]
        try:
            return VirtualLaserKey[name]
        except Exception:
            return VirtualLaserKey(x)
    raise TypeError(f"Bad virtual laser key: {x!r}")


def _nonzero(train):
    """Pulse streamer dislikes zero-length segments; drop them."""
    return [(int(d), lvl) for (d, lvl) in train if int(d) > 0]


def _laser_on_final_state(pulser_wiring, laser_name, laser_power):
    """Best-effort OutputState with the readout laser still on.

    Falls back to all-low with a printed warning if the wiring keys are not
    where this expects them -- worth checking once against your config.
    """
    if not KEEP_LASER_ON:
        return OutputState([], 0.0, 0.0)

    # Ti:Sapph stays on between points too
    digital = [] if TI_SAPPH_CHANNEL is None else [int(TI_SAPPH_CHANNEL)]
    analog = [0.0, 0.0]
    found = False

    dm_key = f"do_{laser_name}_dm"
    am_key = f"ao_{laser_name}_am"

    if dm_key in pulser_wiring:
        digital.append(int(pulser_wiring[dm_key]))
        found = True
    if am_key in pulser_wiring:
        ch = int(pulser_wiring[am_key])
        if laser_power is None:
            print(
                f"  note: {laser_name} is analog-modulated but laser_power is "
                "None, so the final state cannot hold it on."
            )
        elif ch in (0, 1):
            analog[ch] = float(laser_power)
            found = True

    if not found:
        print(
            f"  note: no wiring entry {dm_key!r} or {am_key!r}; the laser will "
            "go dark between points. Adjust _laser_on_final_state() or set "
            "KEEP_LASER_ON = False."
        )
    return OutputState(digital, analog[0], analog[1])


def get_seq(pulse_streamer, config, args):
    """args = [readout_ns, uwave_ind, readout_vkey, laser_power,
               mw_settle_ns, meas_buffer_ns, aperture_ns, trig_width_ns]

    Everything from index 4 on is optional; a 4-item call still works.
    """
    args = list(args) + [None] * (8 - len(args))
    (
        readout_ns,
        uwave_ind,
        readout_vkey_arg,
        laser_power,
        mw_settle_arg,
        meas_buffer_arg,
        aperture_arg,
        trig_width_arg,
    ) = args[:8]

    readout_ns = _as_int64("readout_ns", readout_ns)
    uwave_ind = int(uwave_ind)
    readout_vkey = _vkey_from_arg(readout_vkey_arg)

    pulser_wiring = config["Wiring"]["PulseGen"]
    do_sample_clock = pulser_wiring["do_sample_clock"]
    # was do_apd_gate -- this is the channel patched to DAQ6510 EXT TRIG IN
    do_pd_gate = pulser_wiring["do_pd_gate"]

    # MW source from virtual sig gen
    vsg = tb.get_virtual_sig_gen_dict(uwave_ind)
    sig_gen_name = vsg["physical_name"]
    uwave_delay = _as_int64(
        "uwave_delay",
        config["Microwaves"]["PhysicalSigGens"][sig_gen_name]["delay"],
    )
    do_sig_gen_gate = pulser_wiring[f"do_{sig_gen_name}_dm"]

    # Laser timing
    laser_name = tb.get_physical_laser_name(readout_vkey)
    laser_delay = _as_int64(
        "laser_delay",
        config["Optics"]["PhysicalLasers"][laser_name]["delay"],
    )

    # precedence for each knob: seq arg -> module constant -> config default
    if meas_buffer_arg is not None:
        mb = meas_buffer_arg
    elif MEAS_BUFFER_NS is not None:
        mb = MEAS_BUFFER_NS
    else:
        mb = config["CommonDurations"]["cw_meas_buffer"]
    meas_buffer = _as_int64("meas_buffer", mb)

    settle = _as_int64(
        "mw_settle", MW_SETTLE_NS if mw_settle_arg is None else mw_settle_arg
    )
    aperture = _as_int64(
        "aperture", DEFAULT_APERTURE_NS if aperture_arg is None else aperture_arg
    )
    trig_width = TRIG_WIDTH_NS if trig_width_arg is None else trig_width_arg

    front_buffer = np.int64(max(int(uwave_delay), int(laser_delay)))
    spacing = np.int64(settle + readout_ns + meas_buffer)
    ref_trig = np.int64(front_buffer + settle)
    sig_trig = np.int64(ref_trig + spacing)
    period = np.int64(front_buffer + 2 * spacing)

    # ------------------------------------------------------------------
    # Constraint checks, all against the APERTURE, not the gate width.
    # ------------------------------------------------------------------
    quiet_after_trig = np.int64(readout_ns + meas_buffer)   # trig -> MW edge
    if quiet_after_trig < aperture:
        raise ValueError(
            f"readout_ns + meas_buffer ({int(quiet_after_trig)} ns) is shorter "
            f"than the DAQ aperture ({int(aperture)} ns). The MW would toggle "
            f"while a reading is still integrating -- REF would be "
            f"contaminated and SIG truncated. Lengthen meas_buffer or lower "
            f"NPLC."
        )
    if aperture + OVERHEAD_NS > spacing:
        print(
            f"  *** WARNING: aperture {int(aperture) / 1e6:.2f} ms + overhead "
            f"does not fit in the trigger spacing {int(spacing) / 1e6:.2f} ms. "
            f"Expect ~half the triggers to be dropped."
        )

    seq = Sequence()

    # Sample clock
    clk_train = (
        [(int(period - 200), LOW), (100, HIGH), (100, LOW)]
        if period >= 300
        else [(int(period), LOW)]
    )
    seq.setDigital(do_sample_clock, _nonzero(clk_train))

    # PD gate -> DAQ6510 EXT TRIG IN. The DAQ triggers on the RISING edge at
    # the start of each window and ignores the rest of the pulse.
    if trig_width is None:
        gate = [(int(readout_ns), HIGH)]
    else:
        tw = _as_int64("trig_width", trig_width)
        if tw >= readout_ns:
            raise ValueError(
                f"trig_width ({int(tw)}) must be < readout_ns ({int(readout_ns)})"
            )
        gate = [(int(tw), HIGH), (int(readout_ns - tw), LOW)]

    pd_train = _nonzero(
        [
            (int(front_buffer), LOW),
            (int(settle), LOW),
            *gate,
            (int(meas_buffer), LOW),   # end of REF
            (int(settle), LOW),
            *gate,
            (int(meas_buffer), LOW),   # end of SIG
        ]
    )
    seq.setDigital(do_pd_gate, pd_train)

    # ------------------------------------------------------------------
    # MW gate, built from the trigger positions rather than period // 2.
    # The gate is issued uwave_delay EARLY so the microwaves are physically
    # present when we want them.
    # ------------------------------------------------------------------
    mw_phys_rise = np.int64(sig_trig - settle)      # settled `settle` before SIG
    mw_gate_rise = np.int64(mw_phys_rise - uwave_delay)
    mw_gate_fall = np.int64(period - uwave_delay)   # physically high to period end
    if mw_gate_rise < 0 or mw_gate_fall <= mw_gate_rise:
        raise ValueError(
            f"MW gate window is degenerate (rise {int(mw_gate_rise)}, fall "
            f"{int(mw_gate_fall)}). uwave_delay is probably larger than the "
            "front buffer allows."
        )
    mw_train = _nonzero(
        [
            (int(mw_gate_rise), LOW),
            (int(mw_gate_fall - mw_gate_rise), HIGH),
            (int(period - mw_gate_fall), LOW),
        ]
    )
    seq.setDigital(do_sig_gen_gate, mw_train)

    # Laser: on continuously across both windows.
    # laser_train = [(int(period),LOW)]
    laser_train = [(int(period),HIGH)]
    tb.process_laser_seq(seq, readout_vkey, laser_train)

    # Ti:Sapph: also on continuously across both windows. It never toggles,
    # so its delay does not matter.
    if TI_SAPPH_CHANNEL is not None:
        # ti_sapph_train = [(int(period), HIGH)]
        ti_sapph_train = [(int(period),LOW)]
        seq.setDigital(TI_SAPPH_CHANNEL, ti_sapph_train)


    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    lead_sig = int(sig_trig - mw_phys_rise)                     # == settle
    clear_ref = int(mw_phys_rise - (ref_trig + aperture))
    tail_sig = int(period - (sig_trig + aperture))
    period_s = int(period) * 1e-9

    print(
        f"  period {period_s * 1e3:.3f} ms -> {2.0 / period_s:.1f} readings/s; "
        f"trigger spacing {int(spacing) / 1e6:.3f} ms; "
        f"aperture {int(aperture) / 1e6:.3f} ms"
    )
    print(
        f"  trigger edges at {int(ref_trig) / 1e6:.4f} ms (ref) and "
        f"{int(sig_trig) / 1e6:.4f} ms (sig); MW rises at "
        f"{int(mw_phys_rise) / 1e6:.4f} ms"
    )
    print(
        f"  MW settled {lead_sig / 1e3:+.1f} us before SIG; REF integration "
        f"ends {clear_ref / 1e3:+.1f} us before MW rises; SIG integration ends "
        f"{tail_sig / 1e3:+.1f} us before MW falls"
    )
    headroom = int(spacing - aperture - OVERHEAD_NS)
    print(f"  spacing headroom over aperture+overhead: {headroom / 1e6:+.3f} ms")

    final = _laser_on_final_state(pulser_wiring, laser_name, laser_power)
    # period, spacing, ref_trig, sig_trig -- the routine reads [0] and [1]
    return seq, final, [int(period), int(spacing), int(ref_trig), int(sig_trig)]


if __name__ == "__main__":
    from utils import common

    cfg = common.get_config_dict()
    #      readout, uwave_ind, vkey, power, settle,   meas_buf,   aperture
    args = [10_000_000, 0, "IMAGING", None, 200_000, 23_133_000, 16_667_000]
    seq, final, ret = get_seq(None, cfg, args)
    print("Period (ns):", ret[0])
    seq.plot()