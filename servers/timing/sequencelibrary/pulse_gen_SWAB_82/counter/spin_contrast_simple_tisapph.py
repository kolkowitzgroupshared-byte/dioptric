# -*- coding: utf-8 -*-
"""
Simple spin-contrast test sequence, Ti:Sapph version.

Same sequence as the green version (resonance.py style), but the polarization
and readout pulses are delivered by the Ti:Sapph instead of the green laser.

Two APD-gated experiments per repetition:
    gate 0 = reference (MW OFF)
    gate 1 = signal    (MW ON)

Args:
    [pol_ns, readout_ns, uwave_ind, spin_pol_vkey, readout_vkey, laser_power]

Notes:
    - The laser is hard-wired to the physical laser TISAPPH_LASER_NAME (set
      below). spin_pol_vkey / readout_vkey are still accepted so the call
      signature is unchanged, but they are ignored.
    - laser_power is only used if the Ti:Sapph AOM is analog-modulated
      (HIGH -> laser_power volts). For a digital/TTL AOM it is ignored.
    - Each output is advanced by its own delay (Ti:Sapph AOM, MW) so the
      pulses line up at the sample; the APD gate starts at front_buffer.
    - Pulls uwave_ns = pi_pulse from virtual sig gen config
"""

from pulsestreamer import Sequence, OutputState
import numpy as np

from utils import tool_belt as tb
from utils.constants import Digital

LOW = Digital.LOW
HIGH = Digital.HIGH

# Key of the Ti:Sapph entry in config["Optics"]["PhysicalLasers"]. Its AOM is
# expected in config["Wiring"]["PulseGen"] as f"do_{name}_dm" (TTL gate) or
# f"ao_{name}_am" (analog amplitude), same naming as the other lasers.
TISAPPH_LASER_NAME = "laser_TISAPPH"  # <-- set to the name in your config


def _as_int64(name, v):
    try:
        iv = int(v)
    except Exception:
        raise TypeError(f"{name} must be int-like, got {type(v).__name__}: {v!r}")
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return np.int64(iv)


def _get_tisapph_dict(config):
    physical_lasers = config["Optics"]["PhysicalLasers"]
    if TISAPPH_LASER_NAME not in physical_lasers:
        raise KeyError(
            f"Ti:Sapph laser {TISAPPH_LASER_NAME!r} not found in "
            f"config['Optics']['PhysicalLasers'] (available: "
            f"{list(physical_lasers)}). Set TISAPPH_LASER_NAME at the top of "
            f"this sequence file."
        )
    return physical_lasers[TISAPPH_LASER_NAME]


def _set_tisapph_train(seq, pulser_wiring, tisapph_dict, laser_train, laser_power):
    """
    Put laser_train on the Ti:Sapph AOM channel, the same way
    tb.process_laser_seq handles a physical laser:
        digital -> do_<name>_dm, train used as-is
        analog  -> ao_<name>_am, HIGH -> laser_power (V), LOW -> 0 V
    """
    do_key = f"do_{TISAPPH_LASER_NAME}_dm"
    ao_key = f"ao_{TISAPPH_LASER_NAME}_am"

    mod_mode = tisapph_dict.get("mod_mode")
    if mod_mode is not None:
        is_analog = "ANALOG" in getattr(mod_mode, "name", str(mod_mode)).upper()
    else:  # no mod_mode in config: go by what's wired
        is_analog = do_key not in pulser_wiring and ao_key in pulser_wiring

    if not is_analog:
        if do_key not in pulser_wiring:
            raise KeyError(f"{do_key!r} not found in config['Wiring']['PulseGen']")
        seq.setDigital(pulser_wiring[do_key], laser_train)
        return

    if ao_key not in pulser_wiring:
        raise KeyError(f"{ao_key!r} not found in config['Wiring']['PulseGen']")
    if laser_power is None:
        raise ValueError(
            "Ti:Sapph AOM is analog-modulated: pass laser_power (AOM amplitude "
            "in V) as the last arg."
        )
    amp = float(laser_power)
    if not 0.0 <= amp <= 1.0:
        raise ValueError(f"laser_power must be in [0, 1] V, got {amp}")
    analog_train = [(dur, amp if val == HIGH else 0.0) for dur, val in laser_train]
    seq.setAnalog(pulser_wiring[ao_key], analog_train)


def get_seq(pulse_streamer, config, args, num_reps=1):
    # Same argument style as resonance.py. The laser vkeys are ignored: this
    # sequence always uses the Ti:Sapph (TISAPPH_LASER_NAME).
    pol_ns, readout_ns, uwave_ind, _spin_pol_vkey, _readout_vkey, laser_power = args

    pol_ns = _as_int64("pol_ns", pol_ns)
    readout_ns = _as_int64("readout_ns", readout_ns)
    uwave_ind = int(uwave_ind)

    pulser_wiring = config["Wiring"]["PulseGen"]

    do_sample_clock = pulser_wiring["do_sample_clock"]
    do_apd_gate = pulser_wiring["do_apd_gate"]

    # MW source from virtual sig gen
    vsg = tb.get_virtual_sig_gen_dict(uwave_ind)
    uwave_ns = _as_int64("uwave_ns", vsg["pi_pulse"])
    sig_gen_name = vsg["physical_name"]
    uwave_delay = _as_int64(
        "uwave_delay",
        config["Microwaves"]["PhysicalSigGens"][sig_gen_name]["delay"],
    )
    do_sig_gen_gate = pulser_wiring[f"do_{sig_gen_name}_dm"]

    # Ti:Sapph: delay (AOM latency) comes from its PhysicalLasers entry
    tisapph_dict = _get_tisapph_dict(config)
    laser_delay = _as_int64("laser_delay", tisapph_dict["delay"])

    meas_buffer = _as_int64("meas_buffer", config["CommonDurations"]["cw_meas_buffer"])
    transient = np.int64(1000)

    front_buffer = np.int64(max(uwave_delay, laser_delay))

    period = np.int64(
        front_buffer
        + 2 * (pol_ns + transient + uwave_ns + transient + readout_ns + meas_buffer)
    )

    seq = Sequence()

    # Sample clock
    clk_train = (
        [(int(period - 200), LOW), (100, HIGH), (100, LOW)]
        if period >= 300
        else [(int(period), LOW)]
    )
    seq.setDigital(do_sample_clock, clk_train)

    # APD gate: both readouts open. The gate has no delay, so it starts at
    # front_buffer; the laser and MW trains are advanced by their own delays.
    apd_train = [
        (int(front_buffer), LOW),
        (int(pol_ns), LOW),
        (int(transient), LOW),
        (int(uwave_ns), LOW),
        (int(transient), LOW),
        (int(readout_ns), HIGH),
        (int(meas_buffer), LOW),

        # signal block
        (int(pol_ns), LOW),
        (int(transient), LOW),
        (int(uwave_ns), LOW),
        (int(transient), LOW),
        (int(readout_ns), HIGH),
        (int(meas_buffer), LOW),
    ]
    seq.setDigital(do_apd_gate, apd_train)

    # MW gate: OFF in first block, ON in second
    mw_train = [
        (int(front_buffer - uwave_delay), LOW),
        (int(pol_ns), LOW),
        (int(transient), LOW),
        (int(uwave_ns), LOW),
        (int(transient), LOW),
        (int(readout_ns), LOW),
        (int(meas_buffer), LOW),

        # signal block
        (int(pol_ns), LOW),
        (int(transient), LOW),
        (int(uwave_ns), HIGH),
        (int(transient), LOW),
        (int(readout_ns), LOW),
        (int(meas_buffer + uwave_delay), LOW),
    ]
    seq.setDigital(do_sig_gen_gate, mw_train)

    # Ti:Sapph train: same pulses as the green version, advanced by the
    # Ti:Sapph delay so the light lines up with the APD gate at the sample
    laser_train = [
        (int(front_buffer - laser_delay), LOW),
        (int(pol_ns), HIGH),
        (int(transient), LOW),
        (int(uwave_ns), LOW),
        (int(transient), LOW),
        (int(readout_ns), HIGH),
        (int(meas_buffer), LOW),

        # signal block
        (int(pol_ns), HIGH),
        (int(transient), LOW),
        (int(uwave_ns), LOW),
        (int(transient), LOW),
        (int(readout_ns), HIGH),
        (int(meas_buffer + laser_delay), LOW),
    ]
    _set_tisapph_train(seq, pulser_wiring, tisapph_dict, laser_train, laser_power)

    final = OutputState([], 0.0, 0.0)
    return seq, final, [int(period)]


if __name__ == "__main__":
    from utils import common

    cfg = common.get_config_dict()
    # vkeys are ignored (laser is always the Ti:Sapph); last arg is the AOM
    # amplitude in V, only needed if the Ti:Sapph AOM is analog-modulated
    args = [2000, 440, 0, "SPIN_POL", "SPIN_READOUT", None]

    seq, final, ret = get_seq(None, cfg, args)
    print("Period (ns):", ret[0])
    seq.plot()