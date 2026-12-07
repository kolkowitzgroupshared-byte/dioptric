# -*- coding: utf-8 -*-
"""
tisapph_ple_pd.py -- one Ti:sapph (NIR) excitation step per period, recorded
by the photodiode on the Keithley DAQ6510 in digitize mode. Sequence file for
confocal_tisapph_ple_pd_dig.py.

Layout of one period (all times from the start of the period):

          trig edge: the DAQ burst starts
    lead  |
    |-----|^--------------------------------------------------|---------|
          |<-- pre_ns -->|<-------- on_ns -------->|<- post ->|  rearm  |
            Ti:sapph OFF   Ti:sapph ON (physically)  OFF          OFF
          |<========= one DAQ burst: pre + on + post ========>|

One rising edge on do_pd_gate per period starts one contiguous burst on the
DAQ's own clock, so the PD is recorded the whole time: the dark baseline,
the moment the Ti:sapph comes on, all the time it stays on, and the dark
tail after it goes off. The routine sizes the burst to pre + on + post; this
file only places the edges.

Only two lines move: the DAQ trigger and the Ti:sapph AOM (D3). The green
laser, the MW gates and every other channel stay LOW for the whole period
and in the final state, so the NV sees only the NIR.

The AOM gate is issued tisapph_delay_ns early so the light physically
arrives pre_ns after the trigger edge. At ms sampling an AOM delay (100s of
ns) is far below one sample, so 0 is fine until you go to us windows.

Final state: all LOW. Unlike resonance_pd.py, nothing is held on between
chunks or points: the Ti:sapph is dark there, which is what the next
period's pre window assumes.
"""

from pulsestreamer import OutputState, Sequence
import numpy as np

from utils.constants import Digital

LOW = Digital.LOW
HIGH = Digital.HIGH

# As in resonance_pd.py, prefer passing these from the routine: the pulse-gen
# server caches this module with importlib, so a constant edited HERE needs a
# server restart.

# Pulse streamer digital channel of the Ti:sapph AOM, the one
# Tisapph_power_lock.TISAPPH_AOM_CHANNEL holds open.
TISAPPH_CHANNEL = 3

# Gate-to-light delay of the Ti:sapph AOM.
TISAPPH_DELAY_NS = 0

# Width of the HIGH pulse on do_pd_gate. The DAQ triggers on the rising edge
# and ignores the rest of the pulse.
TRIG_WIDTH_NS = 50_000

# LOW time after each burst before the next period's edge: the DAQ's re-arm.
REARM_NS = 10_000

# LOW time at the start of every period, before its trigger edge, so even the
# first period of a stream starts on a clean rising edge.
LEAD_NS = 1_000

# Pulse streamer D0..D7
NUM_DIGITAL = 8


def _as_int64(name, v):
    try:
        iv = int(v)
    except Exception:
        raise TypeError(f"{name} must be int-like, got {type(v).__name__}: {v!r}")
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return np.int64(iv)


def _nonzero(train):
    """Pulse streamer dislikes zero-length segments; drop them. (Segments
    over 2**32 ns are fine: the pulsestreamer library splits them.)"""
    return [(int(d), lvl) for (d, lvl) in train if int(d) > 0]


def get_seq(pulse_streamer, config, args):
    """args = [pre_ns, on_ns, post_ns, rearm_ns, tisapph_channel,
               tisapph_delay_ns, trig_width_ns]

    Everything from index 2 on is optional (None = module default; post_ns
    defaults to 0). Returns seq, final, [period_ns, pre_ns, on_ns, post_ns];
    the routine checks the last three against what it planned.
    """
    args = list(args) + [None] * (7 - len(args))
    (
        pre_arg,
        on_arg,
        post_arg,
        rearm_arg,
        chan_arg,
        delay_arg,
        trig_arg,
    ) = args[:7]

    pre = _as_int64("pre_ns", pre_arg)
    on = _as_int64("on_ns", on_arg)
    post = _as_int64("post_ns", 0 if post_arg is None else post_arg)
    rearm = _as_int64("rearm_ns", REARM_NS if rearm_arg is None else rearm_arg)
    chan = int(TISAPPH_CHANNEL if chan_arg is None else chan_arg)
    delay = _as_int64(
        "tisapph_delay_ns", TISAPPH_DELAY_NS if delay_arg is None else delay_arg
    )
    trig_width = _as_int64(
        "trig_width_ns", TRIG_WIDTH_NS if trig_arg is None else trig_arg
    )
    lead = np.int64(LEAD_NS)
    burst = np.int64(pre + on + post)

    if on == 0:
        raise ValueError("on_ns must be > 0")
    if not 0 < trig_width < burst:
        raise ValueError(
            f"trig_width_ns ({int(trig_width)}) must be > 0 and shorter than "
            f"the burst, pre + on + post ({int(burst)} ns)"
        )
    if delay > lead + pre:
        raise ValueError(
            f"tisapph_delay_ns ({int(delay)}) is longer than LEAD_NS + pre_ns "
            f"({int(lead + pre)} ns): the AOM gate would have to rise before "
            "the period starts"
        )

    pulser_wiring = config["Wiring"]["PulseGen"]
    do_sample_clock = pulser_wiring["do_sample_clock"]
    # the channel patched to DAQ6510 EXT TRIG IN, as in resonance_pd.py
    do_pd_gate = pulser_wiring["do_pd_gate"]
    if not 0 <= chan < NUM_DIGITAL:
        raise ValueError(f"tisapph_channel must be 0..{NUM_DIGITAL - 1}, got {chan}")
    if chan in (int(do_pd_gate), int(do_sample_clock)):
        raise ValueError(
            f"tisapph_channel D{chan} is wired as do_pd_gate or do_sample_clock"
        )

    period = np.int64(lead + burst + rearm)
    gate_rise = np.int64(lead + pre - delay)  # light physically on at lead + pre
    gate_fall = np.int64(gate_rise + on)

    seq = Sequence()

    # Sample clock, as in resonance_pd.py. The DAQ does not use it.
    seq.setDigital(
        do_sample_clock,
        _nonzero([(int(period - 200), LOW), (100, HIGH), (100, LOW)]),
    )

    # DAQ6510 EXT TRIG IN: one rising edge per period starts the burst.
    seq.setDigital(
        do_pd_gate,
        _nonzero(
            [
                (int(lead), LOW),
                (int(trig_width), HIGH),
                (int(period - lead - trig_width), LOW),
            ]
        ),
    )

    # Ti:sapph AOM: dark, on, dark. Never HIGH anywhere else.
    seq.setDigital(
        chan,
        _nonzero(
            [
                (int(gate_rise), LOW),
                (int(on), HIGH),
                (int(period - gate_fall), LOW),
            ]
        ),
    )

    print(
        f"  Ti:sapph step on D{chan}: {int(pre) / 1e6:.3f} ms dark, "
        f"{int(on) / 1e6:.3f} ms on, {int(post) / 1e6:.3f} ms dark; period "
        f"{int(period) / 1e6:.3f} ms (Ti:sapph duty {100 * int(on) / int(period):.1f} %)"
    )

    final = OutputState([], 0.0, 0.0)  # everything off between chunks
    return seq, final, [int(period), int(pre), int(on), int(post)]


if __name__ == "__main__":
    from utils import common

    cfg = common.get_config_dict()
    #       pre_ns  on_ns   post_ns   rearm_ns
    args = [100_000, 1_000_000,100_000, 100_000]
    seq, final, ret = get_seq(None, cfg, args)
    print("Period (ns):", ret[0])
    seq.plot()