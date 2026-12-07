# -*- coding: utf-8 -*-
"""
Pulse sequence for the polarization x readout spin-contrast scan
(majorroutines/confocal/confocal_tisapph_pol_readout_scan.py).

This is rabi.py at ONE fixed MW duration (normally the pi pulse), with two
changes:

1. The polarization pulse and the readout pulse can each go on any digitally
   modulated laser, given by its PHYSICAL name in the config (e.g.
   "laser_TISAPPH"). If both are the same laser, both pulses share that
   laser's pulse-gen channel. Nothing else is turned on, so the green stays
   off when the Ti:Sapph does both jobs.

2. Every channel is delay-compensated with its OWN delay. The APD gate is the
   time reference. A device that responds `delay` ns late is triggered
   `delay` ns early, so that its light / microwaves physically reach the NV
   exactly when intended:

       APD gate : leading LOW = front_buffer
       MW gate  : leading LOW = front_buffer - uwave_delay   (151 ns, SRS)
       laser    : leading LOW = front_buffer - laser_delay   (1090 ns, Ti:Sapph AOM)
       front_buffer = max(all delays)

   (rabi.py starts every channel with the same offset, which only works for
   the green because its delay is 0 and the 151 ns MW lag fits inside the
   200 ns gap. With the 1090 ns Ti:Sapph delay the light would miss the gate.)

Physical timeline of one repetition, as it happens AT THE NV (after the
front buffer). Same order as rabi.py, so gate 0 = reference, gate 1 = signal:

    reference: | pol | gap |  tau, MW OFF | gap | readout (gate 0) | buffer |
    signal   : | pol | gap |  tau, MW ON  | gap | readout (gate 1) | buffer |

    pol, readout : laser on (pol_laser / readout_laser)
    gap          : dark, fixed TRANSIENT_NS = 200 ns (same as `transient` in rabi.py)
    buffer       : config["CommonDurations"]["cw_meas_buffer"] (dark)

Args (JSON-encoded list, built by the routine):
    [tau_ns, pol_ns, readout_ns, uwave_ind, pol_laser_name, readout_laser_name]

Returns:
    seq, final (everything LOW), [period_ns]

Created on November 3rd, 2026 (adapted from rabi.py)
"""

from pulsestreamer import OutputState, Sequence

from utils import tool_belt as tb
from utils.constants import Digital, ModMode

LOW = Digital.LOW
HIGH = Digital.HIGH

# Dark gap before AND after the MW pulse. Fixed, same hard-coded value as
# `transient` in rabi.py. (The routine mirrors this number for its time
# estimate and checks it against the loaded period on the first step.)
TRANSIENT_NS = 200

POL_LABELS = ("ref_pol", "sig_pol")
READOUT_LABELS = ("ref_readout", "sig_readout")
MW_LABELS = ("sig_tau",)  # MW is ON only during tau of the signal experiment


# region Helpers


def _nonneg_int(name, value):
    """Durations are sent to the pulser as integer ns."""
    try:
        value = int(round(float(value)))
    except Exception:
        raise TypeError(f"{name} must be a number, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def get_segments(tau_ns, pol_ns, readout_ns, gap_ns, buffer_ns):
    """Physical timeline of one repetition (excluding the front buffer),
    as a list of (label, duration_ns)."""
    segments = []
    for exp in ("ref", "sig"):
        segments += [
            (f"{exp}_pol", pol_ns),
            (f"{exp}_gap1", gap_ns),
            (f"{exp}_tau", tau_ns),
            (f"{exp}_gap2", gap_ns),
            (f"{exp}_readout", readout_ns),
            (f"{exp}_buffer", buffer_ns),
        ]
    return segments


def clean_train(train):
    """Drop zero-length pieces and merge neighbours that have the same level."""
    out = []
    for dur, level in train:
        dur = int(dur)
        if dur < 0:
            raise ValueError(f"Negative duration {dur} in train {train}")
        if dur == 0:
            continue
        if out and out[-1][1] == level:
            out[-1] = (out[-1][0] + dur, level)
        else:
            out.append((dur, level))
    return out


def build_channel_train(segments, high_labels, front_buffer, delay):
    """Digital train for one channel.

    The channel is triggered `delay` ns early (leading LOW of front_buffer -
    delay), and `delay` ns of LOW is appended at the end, so every channel
    spans exactly one period: front_buffer + sum(segment durations).
    """
    train = [(front_buffer - delay, LOW)]
    train += [(dur, HIGH if label in high_labels else LOW) for label, dur in segments]
    train.append((delay, LOW))
    return clean_train(train)


def physical_high_windows(train, delay):
    """[(start_ns, stop_ns), ...] of the HIGH windows as they physically reach
    the NV (trigger time + delay). Used for the alignment check below."""
    t = 0
    windows = []
    for dur, level in train:
        if level == HIGH:
            windows.append((t + delay, t + delay + dur))
        t += dur
    return windows


# endregion
# region Sequence


def build_trains(config, args):
    """Everything get_seq needs, without touching the hardware library.

    Returns a dict with the period, front buffer, and for every channel its
    pulse-gen channel number, delay, and train.
    """
    (
        tau_ns,
        pol_ns,
        readout_ns,
        uwave_ind,
        pol_laser,
        readout_laser,
    ) = args

    tau_ns = _nonneg_int("tau_ns", tau_ns)
    pol_ns = _nonneg_int("pol_ns", pol_ns)
    readout_ns = _nonneg_int("readout_ns", readout_ns)
    uwave_ind = int(uwave_ind)
    if readout_ns == 0:
        # A zero-length gate is never counted, so the counter would wait forever
        raise ValueError("readout_ns must be > 0")

    wiring = config["Wiring"]["PulseGen"]
    buffer_ns = _nonneg_int(
        "cw_meas_buffer", config["CommonDurations"]["cw_meas_buffer"]
    )

    # name -> (pulse-gen channel, delay_ns, segment labels that are HIGH)
    channels = {"apd_gate": (wiring["do_apd_gate"], 0, set(READOUT_LABELS))}

    # Microwave gate
    sig_gen_name = tb.get_virtual_sig_gen_dict(uwave_ind)["physical_name"]
    channels[sig_gen_name] = (
        wiring[f"do_{sig_gen_name}_dm"],
        _nonneg_int(
            "uwave_delay",
            config["Microwaves"]["PhysicalSigGens"][sig_gen_name]["delay"],
        ),
        set(MW_LABELS),
    )

    # Lasers. If pol and readout use the same physical laser, its labels merge
    # into one train on one channel.
    laser_labels = {}
    laser_labels.setdefault(str(pol_laser), set()).update(POL_LABELS)
    laser_labels.setdefault(str(readout_laser), set()).update(READOUT_LABELS)
    for laser_name, labels in laser_labels.items():
        physical_lasers = config["Optics"]["PhysicalLasers"]
        if laser_name not in physical_lasers:
            raise KeyError(
                f"'{laser_name}' is not in config['Optics']['PhysicalLasers'] "
                f"(known: {list(physical_lasers)})"
            )
        laser_dict = physical_lasers[laser_name]
        if laser_dict.get("mod_mode", ModMode.DIGITAL) != ModMode.DIGITAL:
            raise ValueError(
                f"{laser_name} is not digitally modulated; this sequence only "
                "drives digital (TTL) laser channels."
            )
        dm_key = f"do_{laser_name}_dm"
        if dm_key not in wiring:
            raise KeyError(f"No '{dm_key}' in config['Wiring']['PulseGen']")
        channels[laser_name] = (
            wiring[dm_key],
            _nonneg_int(f"{laser_name} delay", laser_dict["delay"]),
            labels,
        )

    # Two things on one pulse-gen channel would silently overwrite each other
    used = {wiring["do_sample_clock"]: "sample_clock"}
    for name, (chan, _, _) in channels.items():
        if chan in used:
            raise ValueError(
                f"{name} and {used[chan]} are both on pulse-gen channel {chan}"
            )
        used[chan] = name

    segments = get_segments(tau_ns, pol_ns, readout_ns, TRANSIENT_NS, buffer_ns)
    front_buffer = max(delay for _, delay, _ in channels.values())
    period = int(front_buffer + sum(dur for _, dur in segments))

    trains = {}
    for name, (chan, delay, labels) in channels.items():
        train = build_channel_train(segments, labels, front_buffer, delay)
        assert sum(d for d, _ in train) == period, f"{name} train != period"
        trains[name] = {"channel": chan, "delay": delay, "train": train}

    # Sample clock: same as rabi.py, a 100 ns tick at the end of every period
    clock_train = (
        [(period - 200, LOW), (100, HIGH), (100, LOW)]
        if period >= 300
        else [(period, LOW)]
    )
    trains["sample_clock"] = {
        "channel": wiring["do_sample_clock"],
        "delay": 0,
        "train": clock_train,
    }

    return {
        "period": period,
        "front_buffer": int(front_buffer),
        "segments": segments,
        "trains": trains,
        "params": {
            "tau_ns": tau_ns,
            "pol_ns": pol_ns,
            "readout_ns": readout_ns,
            "transient_ns": TRANSIENT_NS,
            "buffer_ns": buffer_ns,
            "pol_laser": str(pol_laser),
            "readout_laser": str(readout_laser),
            "sig_gen": sig_gen_name,
        },
    }


def get_seq(pulse_streamer, config, args):
    info = build_trains(config, args)
    p = info["params"]
    print(
        f"[tisapph_pol_readout.py] tau={p['tau_ns']}, pol={p['pol_ns']} "
        f"({p['pol_laser']}), read={p['readout_ns']} ({p['readout_laser']}), "
        f"period={info['period']}"
    )

    seq = Sequence()
    for item in info["trains"].values():
        seq.setDigital(item["channel"], item["train"])

    final = OutputState([], 0.0, 0.0)  # everything off after the stream
    return seq, final, [info["period"]]


# endregion


def print_alignment_check(info):
    """Print when each device is ON *at the NV* (trigger time + delay).
    The readout-laser windows should coincide with the APD gate windows, and
    the MW window should sit inside the dark gap of the signal experiment."""
    print(f"period = {info['period']} ns, front_buffer = {info['front_buffer']} ns")
    for name, item in info["trains"].items():
        if name == "sample_clock":
            continue
        windows = physical_high_windows(item["train"], item["delay"])
        print(
            f"  {name:<22} ch {item['channel']}  delay {item['delay']:>5} ns  "
            f"ON at NV: {windows}"
        )


if __name__ == "__main__":
    from utils import common

    cfg = common.get_config_dict()
    # [tau, pol, readout, uwave_ind, pol_laser, readout_laser]
    args = [142, 2000, 1000, 0, "laser_TISAPPH", "laser_TISAPPH"]
    print_alignment_check(build_trains(cfg, args))
    seq, final, ret = get_seq(None, cfg, args)
    print("Period (ns):", ret[0])
    seq.plot()