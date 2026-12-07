# -*- coding: utf-8 -*-
"""
pd_scope_reader.py -- the Rigol DS1054Z as a photodiode readout.

Put this in utils/. It does for the scope what PDDaqDigitizer in
pd_daq_counter.py does for the Keithley: connect to the LabRAD server, set
the instrument up, arm it before the pulse streamer starts, read back.

Wiring
------
  CH1  do_pd_gate from the pulse streamer   (the trigger)
  CH2  photodiode / transimpedance amp      (the signal)

How it differs from the Keithley
--------------------------------
The DAQ6510 re-arms between edges and records one burst per edge. The scope
records ONE long acquisition per arm: it triggers on the first rising edge
on CH1, then keeps recording, straight through every later edge, until its
memory is full. So one arm covers a whole chunk of sequence periods, and the
routine cuts the bursts out of the record afterwards, at the edges
find_rising_edges() finds on CH1. That is why CH1 is read back with CH2: the
edges anchor every burst, and their count proves the chunk is complete.

Resolution
----------
The scope's ADC is 8 bits, so a division is only a few dozen ADC steps. A
few-percent ODMR dip on a DC level shown at 1 V/div is a step or two. The
level has to be zoomed into with V/div and offset: vertical_for_range()
picks the finest 1-2-5 V/div that holds a given voltage range, within the
DS1000Z's offset limits.

Typical use:
    reader = get_pd_scope_reader(pd_sign=1.0)
    reader.configure(timebase_s=0.5, mdepth=60_000)
    rec = reader.capture(lambda: pulsegen.stream_start(n))
    edges = find_rising_edges(rec["trig"])      # indices into rec["sig"]
    t_edges = rec["t0"] + edges * rec["dt"]     # s from the trigger
"""

import atexit
import time

import numpy as np

from utils import common

SCOPE_SERVER_NAME = "scope_RIGO_ds1054z"
TRIG_CHANNEL = 1
SIG_CHANNEL = 2

# DS1000Z vertical scales with the probe ratio at 1X and VERNier off.
V_PER_DIV_STEPS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05,
                   0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
SCREEN_HALF_DIV = 4.0       # the screen is 8 divisions high
H_DIVS = 12                 # and 12 wide

# A logic trace has to swing at least this much to count as having pulses.
MIN_TRIG_SWING_V = 0.5

ARM_TIMEOUT_S = 5.0
# Time to wait for a record beyond its own length (streamer start, LabRAD)
RECORD_SLACK_S = 10.0


# ---------------------------------------------------------------------------
# vertical range
# ---------------------------------------------------------------------------
def offset_limit_v(scale_v):
    """Largest |offset| the DS1000Z accepts at this V/div, probe ratio 1X."""
    return 2.0 if scale_v < 0.5 else 100.0


def screen_span_v(scale_v, offset_v, margin_div=0.0):
    """(lowest, highest) voltage on screen, margin_div in from each edge.
    The scope shows -offset_v at the centre of the screen."""
    half = (SCREEN_HALF_DIV - float(margin_div)) * float(scale_v)
    return -float(offset_v) - half, -float(offset_v) + half


def vertical_for_range(lo_v, hi_v, margin_div=0.5):
    """(V/div, offset) of the finest setting that shows lo_v .. hi_v with
    margin_div to spare at both edges of the screen.

    The offset centres the range when the offset limit allows; when it does
    not (a level beyond 2 V needs >= 500 mV/div), the range is placed off
    centre and a coarser V/div is used if that is what it takes to fit.
    """
    lo_v, hi_v = sorted((float(lo_v), float(hi_v)))
    half = SCREEN_HALF_DIV - float(margin_div)
    centre = 0.5 * (lo_v + hi_v)
    for scale in V_PER_DIV_STEPS:
        limit = offset_limit_v(scale)
        offset = min(max(-centre, -limit), limit)
        mid = -offset
        if mid - half * scale <= lo_v and hi_v <= mid + half * scale:
            return scale, offset
    raise ValueError(
        f"{lo_v:.4g} V to {hi_v:.4g} V does not fit on any V/div setting.")


def n_clipped(volts, rec):
    """Samples sitting on either ADC rail of the record they came from."""
    v = np.asarray(volts, dtype=float)
    tol = 0.5 * rec["step_v"]
    return int(np.count_nonzero(v <= rec["rail_lo"] + tol)
               + np.count_nonzero(v >= rec["rail_hi"] - tol))


# ---------------------------------------------------------------------------
# edges
# ---------------------------------------------------------------------------
def find_rising_edges(volts, min_swing_v=MIN_TRIG_SWING_V):
    """Rising edges of a logic trace, as sample indices.

    Each index is the first sample at or above the middle of the swing, i.e.
    the first sample after the edge. Returns None if the trace never swings
    by min_swing_v (no pulses in it at all).

    Low and high come from the trace itself (1st percentile and maximum),
    so the logic family does not matter. A Schmitt trigger at 30% / 70% of
    the swing keeps one noisy crossing from counting twice.
    """
    v = np.asarray(volts, dtype=float).ravel()
    if v.size < 3:
        return None
    lo = float(np.percentile(v, 1.0))
    hi = float(np.max(v))
    swing = hi - lo
    if swing < float(min_swing_v):
        return None
    mid = lo + 0.5 * swing
    state = np.full(v.size, -1, dtype=np.int8)
    state[v <= lo + 0.3 * swing] = 0
    state[v >= lo + 0.7 * swing] = 1
    # Samples between the thresholds keep the last definite state
    last = np.where(state >= 0, np.arange(v.size), 0)
    np.maximum.accumulate(last, out=last)
    filled = state[last]
    filled[filled < 0] = 0      # undetermined start counts as low
    rise = np.flatnonzero((filled[1:] == 1) & (filled[:-1] == 0)) + 1
    # A sample caught partway up the edge, but past the middle, is the first
    # one after the edge
    back = v[rise - 1] >= mid
    rise[back] -= 1
    return rise


# ---------------------------------------------------------------------------
# client
# ---------------------------------------------------------------------------
class PDScopeReader:
    """Configure / arm / capture / read client for the DS1054Z server.

    A record, as returned by read(), capture() and forced_record(), is a
    dict:
        t0, dt      time of sample 0 from the trigger point, and the sample
                    interval, in s; sample k is at t0 + k * dt
        n, t_end    number of samples, and the time of the last one
        sig         CH2 in RAW volts (offset_v and pd_sign NOT applied;
                    to_signal() does that)
        trig        CH1 in volts, or None if it was not read
        step_v      CH2 volts per ADC step
        rail_lo, rail_hi
                    the CH2 voltages of the ADC rails (see n_clipped())
    """

    def __init__(
        self,
        server_name=SCOPE_SERVER_NAME,
        trig_channel=TRIG_CHANNEL,
        sig_channel=SIG_CHANNEL,
        offset_v=0.0,
        pd_sign=1.0,
    ):
        self.server_name = server_name
        self.trig_channel = int(trig_channel)
        self.sig_channel = int(sig_channel)
        # Same convention as the Keithley clients: the offset is in RAW volts
        # and is subtracted before pd_sign is applied.
        self.offset_v = float(offset_v)
        self.pd_sign = float(pd_sign)

        self.cfg = {}                     # what the scope took (configure)
        self.last = None                  # the last record read
        self.last_read_s = float("nan")   # how long reading it took

        self._cxn = None
        self._scope = None

    # -- connection -----------------------------------------------------
    def connect(self):
        if self._scope is not None:
            return
        self._cxn = common.labrad_connect()
        self._scope = getattr(self._cxn, self.server_name)
        if not hasattr(self._scope, "read_memory"):
            raise RuntimeError(
                f"The '{self.server_name}' LabRAD server has no read_memory() "
                "setting, so it is the first version. Copy the new "
                "Scope_rigo_ds1054z.py over it and restart that server in the "
                "LabRAD node.")

    # -- setup ------------------------------------------------------------
    def configure(
        self,
        timebase_s,
        mdepth,
        trig_pos_div=0.1,
        trig_scale_v=1.0,
        trig_offset_v=-1.5,
        trig_level_v=1.5,
        sig_scale_v=1.0,
        sig_offset_v=0.0,
        acq_type="NORM",
        bw_limit=True,
    ):
        """Set the scope up for the readout. Returns (and keeps, as .cfg)
        what the scope actually took.

        CH1 and CH2 on, CH3 and CH4 off (the memory depths on offer depend
        on how many channels are on), probe 1X, DC, edge trigger on the
        rising edge of the trigger channel, single sweep, `timebase_s` s/div
        with the trigger trig_pos_div divisions from the left edge.
        """
        self.connect()
        s = self._scope
        s.setup_acquisition([self.trig_channel, self.sig_channel],
                            int(mdepth), str(acq_type))
        s.setup_timebase(float(timebase_s), float(trig_pos_div))
        tr_scale, tr_offset = s.setup_channel(
            self.trig_channel, float(trig_scale_v), float(trig_offset_v),
            "DC", bool(bw_limit), 1.0)
        sg_scale, sg_offset = s.setup_channel(
            self.sig_channel, float(sig_scale_v), float(sig_offset_v),
            "DC", bool(bw_limit), 1.0)
        level = s.setup_edge_trigger(self.trig_channel, float(trig_level_v),
                                     "POS")
        got_mdepth, srate, tb_scale, tb_offset = s.acquisition_info()
        half = H_DIVS / 2 * float(tb_scale)
        self.cfg = {
            "timebase_s": float(tb_scale),
            "timebase_offset_s": float(tb_offset),
            "mdepth": int(got_mdepth),
            "srate": float(srate),
            "acq_type": str(acq_type),
            "bw_limit": bool(bw_limit),
            # Expected record layout; the real one comes from a record
            "pre_s": max(0.0, half - float(tb_offset)),
            "post_s": half + float(tb_offset),
            "record_s": H_DIVS * float(tb_scale),
            "trig_channel": self.trig_channel,
            "trig_scale_v": float(tr_scale),
            "trig_offset_v": float(tr_offset),
            "trig_level_v": float(level),
            "sig_channel": self.sig_channel,
            "sig_scale_v": float(sg_scale),
            "sig_offset_v": float(sg_offset),
        }
        return dict(self.cfg)

    def set_sig_vertical(self, scale_v, offset_v):
        """Set the signal channel's V/div and offset. Returns what the scope
        took, which can differ (1-2-5 steps, offset limits)."""
        self.connect()
        scale, offset = self._scope.setup_channel(
            self.sig_channel, float(scale_v), float(offset_v), "DC",
            bool(self.cfg.get("bw_limit", True)), 1.0)
        self.cfg["sig_scale_v"] = float(scale)
        self.cfg["sig_offset_v"] = float(offset)
        return float(scale), float(offset)

    # -- acquisition ------------------------------------------------------
    def _record_timeout(self):
        return float(self.cfg.get("record_s", 60.0)) + RECORD_SLACK_S

    def capture(self, start=None, timeout_s=None, read_trig=True):
        """Arm, call start() (e.g. lambda: pulsegen.stream_start(n)), wait for
        the record to finish, read it. Returns a record.

        The server's arm() returns only once the scope is waiting for a
        trigger, so start() can fire the first edge straight away. Any
        failure leaves the scope stopped.
        """
        self.connect()
        timeout_s = self._record_timeout() if timeout_s is None else timeout_s
        self._scope.arm(float(ARM_TIMEOUT_S))
        try:
            if start is not None:
                start()
            self._scope.wait_for_trigger(float(timeout_s))
        except Exception:
            self.abort()
            raise
        return self.read(read_trig=read_trig)

    def forced_record(self, read_trig=False):
        """A free-running record: arm, force the trigger, read. Whatever the
        PD sees right now, e.g. the background with the laser off."""
        self.connect()
        self._scope.arm(float(ARM_TIMEOUT_S))
        try:
            self._scope.force_trigger()
            self._scope.wait_for_trigger(self._record_timeout())
        except Exception:
            self.abort()
            raise
        return self.read(read_trig=read_trig)

    def read(self, read_trig=True):
        """Read the last acquisition: CH2, and CH1 if read_trig."""
        self.connect()
        t_start = time.monotonic()
        t0, dt, step, rail_lo, rail_hi, sig = self._scope.read_memory(
            self.sig_channel)
        sig = np.asarray(sig, dtype=float)
        trig = None
        if read_trig:
            tt0, tdt, _, _, _, trig = self._scope.read_memory(
                self.trig_channel)
            trig = np.asarray(trig, dtype=float)
            # Same acquisition, so the same time axis
            if (trig.size != sig.size or abs(float(tt0) - float(t0)) > 0.5 * dt
                    or abs(float(tdt) - float(dt)) > 1e-6 * dt):
                raise RuntimeError(
                    f"CH{self.trig_channel} and CH{self.sig_channel} records "
                    "do not line up: they are not from the same acquisition.")
        self.last_read_s = time.monotonic() - t_start
        rec = {
            "t0": float(t0),
            "dt": float(dt),
            "n": int(sig.size),
            "t_end": float(t0) + (sig.size - 1) * float(dt),
            "sig": sig,
            "trig": trig,
            "step_v": float(step),
            "rail_lo": float(rail_lo),
            "rail_hi": float(rail_hi),
        }
        self.last = rec
        return rec

    def to_signal(self, volts):
        """RAW volts -> signal: offset subtracted, then pd_sign applied."""
        return (np.asarray(volts, dtype=float) - self.offset_v) * self.pd_sign

    def abort(self):
        """Stop the scope (it may be waiting for a trigger that never came)."""
        if self._scope is not None:
            try:
                self._scope.stop()
            except Exception:
                pass

    def close(self):
        if self._cxn is not None:
            try:
                self._cxn.disconnect()
            except Exception:
                pass
        self._cxn = None
        self._scope = None


# ---------------------------------------------------------------------------
# Module-level singleton, as get_pd_digitizer(): repeated calls reuse one
# LabRAD connection.
# ---------------------------------------------------------------------------
_READER = None


def get_pd_scope_reader(**kwargs):
    """Singleton scope client. kwargs: server_name, trig_channel,
    sig_channel, offset_v, pd_sign."""
    global _READER
    if _READER is None:
        _READER = PDScopeReader(**kwargs)
    else:
        for key, val in kwargs.items():
            if not hasattr(_READER, key):
                raise TypeError(
                    f"get_pd_scope_reader got unexpected kwarg: {key}")
            setattr(_READER, key, val)
    return _READER


@atexit.register
def _cleanup():
    if _READER is not None:
        _READER.close()