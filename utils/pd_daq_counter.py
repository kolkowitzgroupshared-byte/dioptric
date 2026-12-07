# -*- coding: utf-8 -*-
"""
pd_daq_counter.py -- counter-server-shaped adapter for PD + Keithley DAQ6510.

Put this in utils/.  It makes the triggered DAQ6510 answer the same four calls
the time tagger's counter server answers, so routines built on the tagger
(CW-ODMR and friends) keep their loop body exactly as-is:

    start_tag_stream()       -> connect once
    clear_buffer()           -> ARM the DAQ for 2*num_reps triggered readings
    read_counter_summed(n)   -> collect, de-interleave, return [ref, sig]
    stop_tag_stream()        -> nothing; the connection stays up

Units: [ref, sig] are MEAN VOLTS per readout window, not photon counts. The
sign and scale are whatever your PD/transimpedance amp produces. Anything
downstream that only forms the ratio sig/ref is unaffected; anything that
casts to int is not.

What changed vs the threaded version
------------------------------------
The old design handed a BLOCKING ext_triggered_voltage() to a worker thread
and then slept arm_delay_s hoping the SCPI setup had finished before the pulse
streamer started. That sleep was the one soft spot in the design and it cost
~0.4 s per frequency point.

The server now exposes arm() (returns only once the trigger model has actually
left IDLE) and fetch(). So clear_buffer() is a synchronous arm with a real
completion condition, read_counter_summed() is a fetch, and the thread, the
queues and the sleep are all gone. Everything runs on the calling thread, so
the "a LabRAD connection must not be shared across threads" constraint is
satisfied trivially.

Extras worth using
------------------
  * set .spacing_ns to the sequence's trigger spacing and the adapter will
    difference the buffer's relative timestamps to catch a DROPPED EDGE. A
    dropped edge is nastier than a short read: it misaligns every ref/sig pair
    after it, so the point looks plausible while being wrong.
  * after each read, .last_ref_std / .last_sig_std hold the per-rep scatter.
    Save them. They tell you whether you are amplifier-noise limited or drift
    limited, which is what should decide your num_reps vs num_runs split.
"""

import atexit

import numpy as np

from utils import common

DAQ_SERVER_NAME = "triggered_KEIT_daq6510"
DEFAULT_EDGE = "RIS"
DEFAULT_TIMEOUT_S = 60.0


class PDDaqCounter:
    """Counter-server stand-in backed by the triggered DAQ6510."""

    def __init__(
        self,
        num_reps,
        server_name=DAQ_SERVER_NAME,
        edge=DEFAULT_EDGE,
        timeout_s=DEFAULT_TIMEOUT_S,
        offset_v=0.0,
        pd_sign=1.0,
        nplc=1.0,
        autozero=False,
        vrange=10.0,
    ):
        self.num_reps = int(num_reps)
        self.server_name = server_name
        self.edge = edge
        self.timeout_s = float(timeout_s)

        # Common additive background on BOTH windows: PD dark current, laser
        # scatter, room light. You measure (S+B)/(R+B), which compresses the
        # dip, so leaving this at 0 quietly costs you contrast. Measure it with
        # measure_offset() below, once per alignment. Units: RAW volts, i.e.
        # before pd_sign is applied.
        self.offset_v = float(offset_v)

        # Polarity of the PD/transimpedance chain. Use -1.0 for an inverting
        # amp, so that everything downstream sees a POSITIVE number that grows
        # with fluorescence. Applied AFTER offset_v is subtracted.
        #
        # The ratio sig/ref is sign-invariant, so this does not by itself flip
        # peaks into dips -- that is offset_v's job. What it buys you is that
        # the saved ref/sig arrays are physically interpretable as brightness,
        # and that a near-zero denominator is obvious rather than disguised.
        self.pd_sign = float(pd_sign)

        # Integration time, autozero, range.
        #   aperture_s = nplc / mains_hz   (nplc 1.0 = 16.67 ms at 60 Hz)
        # Integer NPLC is what buys you mains rejection; 0.2 or 0.6 buys you
        # none. Must satisfy aperture + overhead < trigger spacing.
        self.nplc = None if nplc is None else float(nplc)
        self.autozero = bool(autozero) if autozero is not None else False
        # Pin the range. Autorange between the REF and SIG readings shows up
        # as fake contrast. <= 0 means "let the instrument autorange".
        self.vrange = float(vrange)

        # Populated after each read; handy at the bench for spotting drift or
        # a dropped trigger without re-running anything.
        self.last_volts = None
        self.last_rel = None
        self.last_ref_std = float("nan")
        self.last_sig_std = float("nan")
        self.last_n = 0
        self.last_ok = False

        # Timing instrumentation. Set both after stream_load; the adapter uses
        # spacing_ns to detect missing edges and period_ns to tell you how far
        # off the DAQ is from the sequence's own pace.
        self.period_ns = None
        self.spacing_ns = None
        self.verbose_timing = False

        self._cxn = None
        self._daq = None
        self._armed = False

    # -- connection -----------------------------------------------------
    def start_tag_stream(self, *args, **kwargs):
        """Idempotent: the main loop calls this once per run."""
        if self._daq is not None:
            return
        self._cxn = common.labrad_connect()
        self._daq = getattr(self._cxn, self.server_name)

        # There is deliberately NO fallback to the old blocking
        # ext_triggered_voltage. That call arms the trigger model inside
        # itself, so a caller that starts the pulse streamer first would lose
        # the opening edges on every point -- readings shift by one and ref/sig
        # swap. The old adapter hid that behind a worker thread and a guessed
        # sleep. Failing here, at connect time, is better than producing
        # plausible-looking inverted data.
        if not hasattr(self._daq, "arm"):
            raise RuntimeError(
                f"The '{self.server_name}' LabRAD server has no arm() setting, "
                "so it is the OLD version.\n"
                "  1. copy the new triggered_KEIT_daq6510.py over the old one\n"
                "  2. restart that server in the LabRAD node\n"
                "  3. re-run\n"
                "There is no fallback: with the old server the DAQ cannot be "
                "armed before the pulse streamer starts, which silently swaps "
                "ref and sig."
            )

    # -- counter-server interface ---------------------------------------
    def clear_buffer(self):
        """Arm the DAQ. Must be called before the streamer is started.

        Returns only once the trigger model is verifiably waiting for edges,
        so the caller may start the pulse streamer immediately after.
        """
        self.start_tag_stream()
        self._armed = True
        spacing_s = (self.spacing_ns * 1e-9) if self.spacing_ns else 0.0
        self._daq.arm(
            int(2 * self.num_reps),
            str(self.edge),
            float(self.nplc if self.nplc is not None else 1.0),
            bool(self.autozero),
            float(self.vrange),
            float(spacing_s),
        )

    def read_counter_summed(self, num_reps=None):
        """Return [ref, sig] as mean volts over the requested reps."""
        n = self.num_reps if num_reps is None else int(num_reps)
        if n != self.num_reps:
            print(
                f"PDDaqCounter: armed for {self.num_reps} reps but asked for "
                f"{n}; using {self.num_reps}"
            )
            n = self.num_reps
        if not self._armed:
            raise RuntimeError("read_counter_summed() before clear_buffer()")
        self._armed = False

        expected = 2 * n

        volts, rel = self._daq.fetch(int(expected), float(self.timeout_s))
        volts = np.asarray(volts, dtype=float).ravel()
        rel = np.asarray(rel, dtype=float).ravel()

        self.last_volts = volts
        self.last_rel = rel
        self.last_n = int(volts.size)
        self.last_ok = False
        self.last_ref_std = float("nan")
        self.last_sig_std = float("nan")

        if volts.size != expected:
            self._report_bad_count(volts.size, expected)
            return [float("nan"), float("nan")]

        # A dropped edge is worse than a short read: the DAQ still returns
        # `expected` values (it just waits longer), but every pair after the
        # gap is swapped. Catch it from the relative timestamps.
        if self.spacing_ns and rel.size == volts.size and np.any(rel != 0):
            gaps = np.diff(rel)
            nominal = float(self.spacing_ns) * 1e-9
            if gaps.size and np.nanmax(gaps) > 1.5 * nominal:
                bad = int(np.argmax(gaps))
                print(
                    f"PDDaqCounter: edge gap of {np.nanmax(gaps) * 1e3:.2f} ms "
                    f"after reading {bad} (nominal {nominal * 1e3:.2f} ms) -- "
                    "a trigger was missed, ref/sig are misaligned. Point "
                    "invalidated."
                )
                return [float("nan"), float("nan")]

        # The sequence fires REF first, then SIG, once per period.
        # Offset is in raw volts, so subtract BEFORE applying the polarity.
        ref = (volts[0:expected:2] - self.offset_v) * self.pd_sign
        sig = (volts[1:expected:2] - self.offset_v) * self.pd_sign

        self.last_ref_std = float(np.std(ref, ddof=1)) if ref.size > 1 else 0.0
        self.last_sig_std = float(np.std(sig, ddof=1)) if sig.size > 1 else 0.0
        self.last_ok = True

        ref_mean = float(np.mean(ref))
        sig_mean = float(np.mean(sig))

        # After a correct offset subtraction the reference should be a solidly
        # positive brightness number. If it is near zero the ratio explodes; if
        # it is negative, either offset_v overshoots or pd_sign is backwards.
        if ref_mean <= 0 or abs(ref_mean) < 3.0 * max(self.last_ref_std, 1e-12):
            print(
                f"PDDaqCounter: reference is {ref_mean:.6g} V after offset and "
                "sign correction -- too close to zero (or negative) for a "
                "stable ratio. Re-measure offset_v, or flip pd_sign."
            )

        if self.verbose_timing and self.period_ns and rel.size:
            elapsed = float(rel[-1] - rel[0])
            want = n * int(self.period_ns) * 1e-9
            msg = (
                f"    DAQ: {volts.size}/{expected} readings spanning "
                f"{elapsed:.3f} s; sequence needs {want:.3f} s"
            )
            if want > 0 and elapsed > 1.5 * want:
                msg += f"  <-- {elapsed / want:.1f}x SLOWER"
            print(msg)

        return [ref_mean, sig_mean]

    def read_stats(self):
        """Per-rep scatter from the last read: (ref_std, sig_std, n_readings)."""
        return self.last_ref_std, self.last_sig_std, self.last_n

    def stop_tag_stream(self):
        """No-op by design: keep the connection up between runs."""
        if self._armed and self._daq is not None:
            try:
                self._daq.abort()
            except Exception:
                pass
        self._armed = False

    # -- diagnostics ----------------------------------------------------
    def _report_bad_count(self, got, expected):
        print(
            f"PDDaqCounter: got {got}/{expected} readings -- point invalidated"
        )
        if got == 0:
            print(
                "  nothing arrived at all: do_pd_gate is probably not reaching "
                "EXT TRIG IN, or the streamer never started."
            )
        elif expected >= 4 and abs(got - expected / 2) <= 1:
            print(
                "  ~half the triggers were dropped: the DAQ is still busy when "
                "the next edge arrives. Lower NPLC, confirm autozero is OFF and "
                "the range is fixed, or lengthen the trigger spacing."
            )
        elif got > expected:
            print(
                "  MORE readings than edges expected -- check the trigger edge "
                "setting is RIS and not EITH, and look for ringing on the gate "
                "line."
            )

    def measure_offset(self, count=200, nplc=1.0, delay=0.01):
        """Instrument-paced background measurement, with the sequence stopped.

        Block the collection path (or park off the NV) with the laser running,
        call this, and feed the returned mean back in as offset_v.
        """
        self.start_tag_stream()
        volts, mean, std = self._daq.front_pannel_voltage(
            int(count), float(delay), float(nplc), False, float(self.vrange)
        )
        print(f"PD background: {mean:.6g} V (std {std:.3g} V over {count} rdgs)")
        return float(mean), float(std)

    def close(self):
        if self._cxn is not None:
            try:
                self._cxn.disconnect()
            except Exception:
                pass
        self._cxn = None
        self._daq = None


# ---------------------------------------------------------------------------
# Module-level singleton so repeated main() calls reuse one LabRAD connection
# instead of leaking one per invocation.
# ---------------------------------------------------------------------------
_INSTANCE = None

_ALLOWED_KWARGS = {
    "server_name", "edge", "timeout_s", "offset_v", "pd_sign", "nplc",
    "autozero", "vrange", "verbose_timing", "period_ns", "spacing_ns",
}


def get_pd_counter(num_reps, **kwargs):
    """Counter-server stand-in for the PD + DAQ6510 readout path."""
    global _INSTANCE
    bad = set(kwargs) - _ALLOWED_KWARGS
    if bad:
        # Silently setattr-ing a typo used to leave the real setting at its old
        # value with no complaint.
        raise TypeError(f"get_pd_counter got unexpected kwargs: {sorted(bad)}")
    if _INSTANCE is None:
        _INSTANCE = PDDaqCounter(num_reps, **kwargs)
    else:
        _INSTANCE.num_reps = int(num_reps)
        for key, val in kwargs.items():
            setattr(_INSTANCE, key, val)
    return _INSTANCE


class PDDaqDigitizer:
    """Burst-capture client for pulsed work (Rabi, T1, spin echo).

    Deliberately NOT the same shape as PDDaqCounter. That class assumes one
    trigger per readout window and returns a [ref, sig] pair, which is right
    for CW-ODMR at ~30 ms windows and completely wrong below ~1 ms: re-arming
    between triggers costs far more than the window itself, so you would drop
    nearly every edge.

    Here the model is ONE EDGE PER REPETITION, then a contiguous burst on the
    instrument's own clock. Only the first sample of each burst carries trigger
    latency; every sample after it is clock-accurate relative to that first
    one. So you place a single rising edge at a fixed point in the sequence,
    capture across polarization + signal + reference, and slice the windows out
    by array index afterwards.

    The practical benefit beyond speed: the raw traces are kept, so you can
    re-window the same data later when you discover your gate was 3 us off.
    With the CW counter that information is averaged away inside the DAQ.

    Typical use:

        dig = get_pd_digitizer(srate=1_000_000, vrange=1.0, pd_sign=-1.0)
        dig.arm(num_triggers=num_reps, samples_per_trigger=3000)
        pulsegen_server.stream_start(num_reps)
        traces = dig.read_traces()                      # (num_reps, 3000)
        sig, ref = dig.read_windows([(300, 600), (2000, 2300)])  # microseconds
    """

    def __init__(
        self,
        server_name=DAQ_SERVER_NAME,
        srate=1_000_000,
        aperture_us=0.0,      # <=0 -> AUTO, i.e. the full sample interval
        vrange=1.0,           # NO autorange in digitize mode -- get this right
        edge=DEFAULT_EDGE,
        timeout_s=DEFAULT_TIMEOUT_S,
        offset_v=0.0,
        pd_sign=1.0,
    ):
        self.server_name = server_name
        self.srate = int(srate)
        self.aperture_us = float(aperture_us)
        self.vrange = float(vrange)
        self.edge = edge
        self.timeout_s = float(timeout_s)
        # Same convention as PDDaqCounter: offset is in RAW volts and is
        # subtracted before pd_sign is applied.
        # self.offset_v = float(offset_v)
        # self.pd_sign = float(pd_sign)

        self.offset_v = float(offset_v)
        self.pd_sign = float(pd_sign)

        # Ask the server for relative timestamps? They double the transfer and
        # are only needed to verify trigger spacing, so a long scan should
        # verify once and then turn them off.
        self.want_rel = True


        self.last_traces = None      # (num_triggers, samples_per_trigger)
        self.last_rel = None
        self.last_ok = False

        self._cxn = None
        self._daq = None
        self._armed = False
        self._num_triggers = 0
        self._samples = 0

    # -- connection -----------------------------------------------------
    def connect(self):
        if self._daq is not None:
            return
        self._cxn = common.labrad_connect()
        self._daq = getattr(self._cxn, self.server_name)
        if not hasattr(self._daq, "arm_digitize"):
            raise RuntimeError(
                f"The '{self.server_name}' server has no arm_digitize() -- it "
                "predates the digitize support. Copy the new "
                "triggered_KEIT_daq6510.py over the old one and restart that "
                "server in the LabRAD node."
            )

    # -- time axis ------------------------------------------------------
    @property
    def dt_us(self):
        """Sample interval in microseconds."""
        return 1e6 / float(self.srate)

    def time_axis_us(self, samples=None):
        """Microseconds from the trigger edge, one entry per sample."""
        n = int(self._samples if samples is None else samples)
        return np.arange(n) * self.dt_us

    def _us_to_idx(self, t_us):
        return int(round(float(t_us) * self.srate * 1e-6))

    # -- acquisition ----------------------------------------------------
    def arm(self, num_triggers, samples_per_trigger):
        """Arm and return only once the trigger model is confirmed live.

        Safe to start the pulse streamer immediately after this returns.
        """
        self.connect()
        self._num_triggers = int(num_triggers)
        self._samples = int(samples_per_trigger)

        burst_us = self._samples * self.dt_us
        print(
            f"    digitize: {self._num_triggers} x {self._samples} samples @ "
            f"{self.srate} S/s -> {burst_us:.1f} us burst, "
            f"{self.dt_us:.3f} us/sample"
        )

        self._daq.arm_digitize(
            int(self._num_triggers),
            int(self._samples),
            int(self.srate),
            float(self.aperture_us),
            float(self.vrange),
            str(self.edge),
        )
        self._armed = True

    def read_traces(self):
        """Collect the burst and return raw-ish traces, offset and sign applied.

        Shape (num_triggers, samples_per_trigger). Returns None on a short or
        malformed capture rather than silently reshaping garbage -- a truncated
        buffer reshaped to the wrong row length looks like real data.
        """
        if not self._armed:
            raise RuntimeError("read_traces() before arm()")
        self._armed = False
        self.last_ok = False

        expected = self._num_triggers * self._samples
        # volts, rel = self._daq.fetch(int(expected), float(self.timeout_s))
        volts, rel = self._daq.fetch(int(expected), float(self.timeout_s),
                                     bool(self.want_rel))
        volts = np.asarray(volts, dtype=float).ravel()
        rel = np.asarray(rel, dtype=float).ravel()

        if volts.size != expected:
            print(
                f"PDDaqDigitizer: got {volts.size}/{expected} samples. "
                "Either fewer edges arrived than reps requested, or the burst "
                "outran the buffer. Traces discarded."
            )
            self.last_traces = None
            return None

        # There is no autorange in digitize mode, so clipping is silent unless
        # you look for it. A clipped trace still averages to a plausible number.
        clip = 0.98 * self.vrange
        n_clip = int(np.sum(np.abs(volts) >= clip))
        if n_clip:
            print(
                f"PDDaqDigitizer: {n_clip} samples at >= 98% of the {self.vrange} V "
                "range -- you are clipping. Raise vrange."
            )

        traces = (volts - self.offset_v) * self.pd_sign
        traces = traces.reshape(self._num_triggers, self._samples)
        self.last_traces = traces
        self.last_rel = rel
        self.last_ok = True
        return traces

    def read_windows(self, windows, traces=None):
        """Average index slices out of the traces.

        windows: list of (start_us, stop_us) measured from the TRIGGER EDGE.
        Returns an array of shape (num_triggers, len(windows)).

        Slices are half-open [start, stop), so adjacent windows do not overlap.
        """
        if traces is None:
            traces = self.last_traces if self.last_traces is not None else self.read_traces()
        if traces is None:
            return None

        out = np.full((traces.shape[0], len(windows)), np.nan)
        for j, (t0, t1) in enumerate(windows):
            i0, i1 = self._us_to_idx(t0), self._us_to_idx(t1)
            if i1 <= i0:
                raise ValueError(f"window {j}: stop_us must exceed start_us")
            if i1 > traces.shape[1]:
                raise ValueError(
                    f"window {j} ends at sample {i1} but the burst is only "
                    f"{traces.shape[1]} samples ({traces.shape[1] * self.dt_us:.1f} us). "
                    "Lengthen samples_per_trigger."
                )
            out[:, j] = traces[:, i0:i1].mean(axis=1)
        return out

    def read_sig_ref(self, sig_window_us, ref_window_us):
        """Convenience wrapper: returns [ref_mean, sig_mean] across all reps,
        matching PDDaqCounter's return shape so plotting code can be shared."""
        w = self.read_windows([sig_window_us, ref_window_us])
        if w is None:
            return [float("nan"), float("nan")]
        return [float(np.mean(w[:, 1])), float(np.mean(w[:, 0]))]

    # -- diagnostics ----------------------------------------------------
    def measure_step_response(self, num_samples=20_000, vrange=None):
        """Free-running capture with NO trigger -- run this FIRST.

        Chop the laser with the pulse streamer at a few kHz, call this, and
        look at the edge. The 10-90% rise time is your photodiode +
        transimpedance amp bandwidth, and it is the hard ceiling on your time
        resolution regardless of what the DAQ can do. A high-gain TIA built for
        NV photoluminescence is often 1-10 kHz, in which case you will get
        1 us samples of a signal already smoothed over 100 us.

        Returns (t_us, volts, rise_time_us). rise_time_us is None if no clean
        edge was found.
        """
        self.connect()
        vr = self.vrange if vrange is None else float(vrange)
        volts, rel = self._daq.digitize_burst(
            int(num_samples), int(self.srate), float(self.aperture_us),
            float(vr), float(self.timeout_s),
        )
        v = np.asarray(volts, dtype=float)
        t_us = np.asarray(rel, dtype=float) * 1e6
        if v.size == 0:
            print("PDDaqDigitizer: no samples returned")
            return t_us, v, None
        if t_us.size != v.size or np.all(t_us == 0):
            t_us = np.arange(v.size) * self.dt_us

        rise = _estimate_rise_time_us(t_us, v)
        if rise is None:
            print(
                "  no clean edge found -- is the laser actually being chopped? "
                "Check the modulation is reaching the laser and that the step "
                "is large compared to the noise."
            )
        else:
            bw_khz = 0.35 / (rise * 1e-6) / 1e3
            print(
                f"  10-90% rise {rise:.2f} us  ->  ~{bw_khz:.1f} kHz bandwidth. "
                f"Your usable time resolution is roughly {rise:.1f} us, not "
                f"{self.dt_us:.2f} us."
            )
        return t_us, v, rise

    def abort(self):
        if self._daq is not None:
            try:
                self._daq.abort()
            except Exception:
                pass
        self._armed = False

    def close(self):
        if self._cxn is not None:
            try:
                self._cxn.disconnect()
            except Exception:
                pass
        self._cxn = None
        self._daq = None


def _estimate_rise_time_us(t_us, v):
    """10-90% rise time of the largest rising edge in a trace.

    Crude on purpose: it finds the steepest rising region and measures the
    crossings around it. Good enough to answer "is my amp 1 MHz or 1 kHz",
    which is the only question being asked. Look at the plot too.
    """
    v = np.asarray(v, dtype=float)
    if v.size < 20:
        return None
    lo, hi = np.percentile(v, 5), np.percentile(v, 95)
    span = hi - lo
    if span <= 5.0 * np.std(v[:max(v.size // 50, 5)]):
        return None      # no step worth the name

    v10, v90 = lo + 0.1 * span, lo + 0.9 * span
    # steepest rising sample = middle of the fastest edge
    d = np.diff(v)
    k = int(np.argmax(d))
    try:
        i90 = k + int(np.argmax(v[k:] >= v90))
        below = np.where(v[:k + 1] <= v10)[0]
        if below.size == 0:
            return None
        i10 = int(below[-1])
    except Exception:
        return None
    if i90 <= i10:
        return None
    return float(t_us[i90] - t_us[i10])


_DIGITIZER = None


def get_pd_digitizer(**kwargs):
    """Singleton digitizer client, mirroring get_pd_counter()."""
    global _DIGITIZER
    if _DIGITIZER is None:
        _DIGITIZER = PDDaqDigitizer(**kwargs)
    else:
        for key, val in kwargs.items():
            if not hasattr(_DIGITIZER, key):
                raise TypeError(f"get_pd_digitizer got unexpected kwarg: {key}")
            setattr(_DIGITIZER, key, val)
    return _DIGITIZER


@atexit.register
def _cleanup():
    if _INSTANCE is not None:
        _INSTANCE.close()
    if _DIGITIZER is not None:
        _DIGITIZER.close()
