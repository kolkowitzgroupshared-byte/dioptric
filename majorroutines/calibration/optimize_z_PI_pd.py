# # -*- coding: utf-8 -*-
# """
# Z-axis optimization for the PI E-709 piezo with ANALOG photodiode readout via
# a Keithley DAQ6510 in DIGITIZE mode.

# PD/DAQ counterpart of optimize_z_PI.py.  Scans the piezo through a voltage
# range, measures the PD brightness at each z, fits a 1D Gaussian, and moves to
# the peak -- i.e. finds the layer of the diamond with the most NVs.

# The returned dict keeps optimize_z_PI.py's keys, so do_optimize_z_PI-style
# wrappers and any saved-file loaders carry over.  `counts` and `opti_counts`
# now hold VOLTS ABOVE DARK rather than photon counts.


# HOW THIS DIFFERS FROM THE APD VERSION
# -------------------------------------
# 1.  BRIGHTNESS IS A LEVEL, NOT A COUNT.  An APD accumulates photons, so counts
#     scale with readout_ns and the natural knob for SNR is a longer gate.  A
#     photodiode reports a voltage proportional to instantaneous photocurrent,
#     so the MEASURED NUMBER DOES NOT GROW WITH readout_ns -- only its noise
#     falls, as more samples are averaged.  Lengthening the readout still helps,
#     it just helps differently, and doubling it does not double the signal.

# 2.  EVERY POINT CARRIES ITS OWN DARK LEVEL.  The sequence pulses the laser and
#     the DAQ burst straddles the pulse, so one capture holds

#         [guard][   dark   ][settle][   lit   ][settle][  tail  ]

#     and brightness = mean(lit) - mean(dark).  A photodiode sees dark current,
#     room light and the amplifier's own offset; without subtracting them the
#     number is an unknown pedestal plus the fluorescence.

#     For a z-scan a constant pedestal is not fatal -- the Gaussian fit has a
#     free `offset` and the fitted CENTRE is unaffected -- but a pedestal that
#     DRIFTS during the scan is indistinguishable from a change in brightness,
#     and that is what the per-point baseline removes.

# 3.  THE SAMPLE RATE IS LOW.  The singlet scan runs at 1 MS/s because it must
#     resolve a 1 us flash.  Here the readout is milliseconds and only its mean
#     matters, so 20 kS/s (50 us aperture) measures the same level with 50x
#     fewer samples to transfer and less noise per sample.

# 4.  RANGE MUST BE CHOSEN, NOT AUTORANGED.  There is no autorange in digitize
#     mode: too small and you clip silently, too large and you throw away
#     resolution (the digitizer is 16-bit, so the LSB is ~3 uV on the 0.1 V
#     range and ~300 uV on the 10 V range).  vrange="auto" takes one priming
#     capture and picks the smallest range with headroom.

#     If your PD sits on a large DC pedestal -- say 2 V dark -- the range is
#     forced up by the pedestal rather than by the signal, and you measure a
#     300 mV fluorescence step with a 300 uV LSB.  Nulling that offset in the
#     transimpedance stage is worth about an order of magnitude here and no
#     amount of software can recover it.

# 5.  NO TAGGER ANYWHERE.  tb.get_server_counter() is the Swabian tagger, which
#     cannot digitize.  This uses utils.pd_daq_counter.PDDaqDigitizer, the same
#     client the singlet scan uses -- NOT PDDaqCounter, which hardcodes two
#     gates and runs in DC-volts mode at NPLC 1.

# BEFORE THE FIRST SCAN
# ---------------------
#   * check_pd_readout(nv_sig)      one capture, plots the burst with its
#                                   windows on it.  Confirms the trigger arrives
#                                   at all, which way up the diode is, and that
#                                   the lit window sits on the pulse.
#   * measure_pd_bandwidth()        the amplifier's 10-90% rise time.  settle_ns
#                                   must exceed it or the lit window starts
#                                   before the response has risen.

# @author: derived from the APD version by chemistatcode
# """

# import contextlib
# import io
# import time

# import matplotlib.pyplot as plt
# import numpy as np
# from scipy.optimize import curve_fit

# from utils import common
# from utils import data_manager as dm
# from utils import kplotlib as kpl
# from utils import positioning as pos
# from utils import tool_belt as tb
# from utils.constants import CoordsKey, NVSig, VirtualLaserKey

# SEQ_NAME = "simple_readout_pd.py"

# # Mirrors RETURN_SCALARS in simple_readout_pd.py.  Timing is READ FROM THE
# # SEQUENCE, never re-derived here: the routine and the sequence run in
# # different processes and read the config at different times, so anything
# # recomputed locally can silently disagree with what the hardware plays.
# RETURN_SCALARS = (
#     "period_ns", "front_ns", "delay_ns", "readout_ns", "pre_ns", "post_ns",
#     "settle_ns", "srate", "sample_ns", "burst_samples", "trig_guard_samples",
#     "n_pre", "n_readout", "n_post", "n_settle",
#     "trig_start_ns", "readout_start_ns",
# )

# # The DAQ6510 snaps UP to one of these; there is nothing in between.
# LEGAL_VRANGES = (0.1, 1.0, 10.0, 100.0, 1000.0)

# # E-709 travel per volt, used only to label the axis and convert the fitted
# # centre.  Measure it once and put the real number here.
# UM_PER_VOLT = 6.0
# V_AT_ZERO_UM = 1.0


# # ======================================================================
# # DAQ ADAPTER
# # ======================================================================


# def get_digitizer(vrange=1.0, srate=20_000, aperture_us=0.0, offset_v=0.0,
#                   pd_sign=1.0, timeout_s=60.0, edge="RIS"):
#     """Configure the shared PDDaqDigitizer singleton.

#     offset_v and pd_sign are left at raw-volts defaults so this routine's own
#     sign detection and in-burst baseline see unmodified data.

#     NOTE this is a SINGLETON shared with the singlet scan and every other PD
#     routine, so a call that omits vrange or srate silently reconfigures it for
#     everyone.  Pass them explicitly.
#     """
#     from utils.pd_daq_counter import get_pd_digitizer

#     return get_pd_digitizer(
#         srate=int(srate),
#         aperture_us=float(aperture_us),
#         vrange=float(vrange),
#         edge=str(edge),
#         timeout_s=float(timeout_s),
#         offset_v=float(offset_v),
#         pd_sign=float(pd_sign),
#     )


# @contextlib.contextmanager
# def _quiet(enabled=True):
#     """Swallow stdout.

#     PDDaqDigitizer.arm() prints a line per arm, which is fine for a 55-point
#     spectrum and unreadable for an 800-step z-scan.  Wraps ONLY the arm call --
#     read_traces()'s short-capture and clipping warnings must still get through.
#     """
#     if not enabled:
#         yield
#         return
#     buf = io.StringIO()
#     with contextlib.redirect_stdout(buf):
#         yield


# # ======================================================================
# # TIMING -- taken from the SEQUENCE's return
# # ======================================================================


# def build_seq_args(delay_ns, readout_ns, readout_vkey, srate=20_000,
#                    pre_ns=2_000_000, post_ns=2_000_000, settle_ns=500_000):
#     """The ONE place a sequence arg list is built.

#     The sequence reads its optional args by position, so a caller that builds
#     a short list silently gets defaults for everything past its end.  Every
#     call site goes through here, so a new arg can only be forgotten once.

#     Pass the enum NAME, not the enum object: LabRAD flattens a VirtualLaserKey
#     to its lowercase value on the way to the pulse gen server, and the
#     sequence's lookup is name-first.
#     """
#     name = readout_vkey.name if hasattr(readout_vkey, "name") else str(readout_vkey)
#     return [int(delay_ns), int(readout_ns), name,
#             int(srate), int(pre_ns), int(post_ns), int(settle_ns)]


# def plan_from_seq_ret(ret):
#     """Build the timing plan from what the sequence says it is doing."""
#     if ret is None:
#         raise RuntimeError(f"{SEQ_NAME} returned no timing breakdown")
#     vals = [int(v) for v in list(ret)]
#     if len(vals) != len(RETURN_SCALARS):
#         raise RuntimeError(
#             f"{SEQ_NAME} returned {len(vals)} values, expected "
#             f"{len(RETURN_SCALARS)}. The sequence file is a different "
#             f"revision -- copy the matching one over it.")
#     return dict(zip(RETURN_SCALARS, vals))


# def windows_from_plan(plan, window_override=None):
#     """Index bounds of the three burst windows, half-open [start, stop).

#     Unlike the singlet scan there is no search for the response here, and
#     deliberately so: that routine has to FIND a 1 us flash smeared by the
#     amplifier and shifted by an unmeasured trigger latency.  Here the readout
#     is milliseconds across hundreds of samples and the trigger latency is a
#     fraction of one sample, so the nominal indices are right and a search
#     would only let the window chase the signal.
#     """
#     burst = int(plan["burst_samples"])
#     guard = int(plan["trig_guard_samples"])
#     n_pre = int(plan["n_pre"])
#     n_read = int(plan["n_readout"])
#     n_set = int(plan["n_settle"])

#     dark = (guard, max(n_pre, guard + 1))
#     lit = (min(n_pre + n_set, burst - 1), min(n_pre + n_read, burst))
#     tail_start = min(n_pre + n_read + n_set, burst)
#     tail = (tail_start, burst)

#     out = {"dark": dark, "lit": lit, "tail": tail}
#     if window_override:
#         out.update({k: tuple(v) for k, v in window_override.items()})
#     return out


# def describe_windows(plan, windows):
#     s = plan["sample_ns"] * 1e-3      # us per sample
#     parts = []
#     for k in ("dark", "lit", "tail"):
#         a, b = windows[k]
#         parts.append(f"{k} [{a}:{b}] ({b - a} samples, {(b - a) * s:.0f} us)")
#     return (f"burst {plan['burst_samples']} samples @ {plan['sample_ns']} "
#             f"ns | " + " | ".join(parts))


# # ======================================================================
# # ACQUISITION
# # ======================================================================


# def _capture(dig, pulse_gen, plan, num_averages, retries=1, quiet=True):
#     """Arm, run the streamer, return raw traces (num_averages, burst) or None.

#     arm() returns only once the trigger model is verifiably out of IDLE, so the
#     streamer can start immediately -- no sleep, no lost opening edge.

#     stream_start is given EXACTLY num_averages periods, deliberately not
#     padded: the streamer then emits exactly that many edges, so any missed edge
#     shortens the capture and read_traces() rejects it instead of silently
#     handing back a short average.
#     """
#     burst = int(plan["burst_samples"])
#     n = int(num_averages)
#     dig.timeout_s = float(max(10.0, 4.0 * n * plan["period_ns"] * 1e-9))

#     for attempt in range(int(retries) + 1):
#         with _quiet(quiet):
#             dig.arm(num_triggers=n, samples_per_trigger=burst)
#         pulse_gen.stream_start(n)
#         traces = dig.read_traces()
#         if traces is not None and traces.shape == (n, burst):
#             return traces
#         if attempt < retries:
#             print(f"    capture failed, retrying ({attempt + 1}/{retries})")
#     return None


# def reduce_burst(traces, windows, pd_sign=1, baseline_mode="pre"):
#     """(n, burst) raw volts -> per-repetition brightness and window levels.

#     Returns a dict.  `brightness` is one number per repetition, so its scatter
#     is a real per-repetition error bar rather than an assumption.
#     """
#     t = np.asarray(traces, dtype=float) * float(pd_sign)
#     d0, d1 = windows["dark"]
#     l0, l1 = windows["lit"]
#     t0, t1 = windows["tail"]

#     dark = t[:, d0:d1].mean(axis=1)
#     lit = t[:, l0:l1].mean(axis=1)
#     tail = (t[:, t0:t1].mean(axis=1) if t1 > t0
#             else np.full(t.shape[0], np.nan))

#     if baseline_mode == "none":
#         ref = np.zeros_like(lit)
#     elif baseline_mode == "tail":
#         ref = tail
#     elif baseline_mode == "both":
#         ref = np.nanmean(np.stack([dark, tail]), axis=0)
#     else:                                   # "pre", the default
#         ref = dark

#     bright = lit - ref
#     n = bright.size
#     return {
#         "brightness": bright,
#         "mean": float(np.nanmean(bright)),
#         "std": float(np.nanstd(bright, ddof=1)) if n > 1 else 0.0,
#         "ste": (float(np.nanstd(bright, ddof=1) / np.sqrt(n))
#                 if n > 1 else np.nan),
#         "dark_v": float(np.nanmean(dark)),
#         "lit_v": float(np.nanmean(lit)),
#         "tail_v": float(np.nanmean(tail)),
#         "burst_avg": t.mean(axis=0),
#         "n": int(n),
#     }


# def _pick_vrange(max_abs_v, headroom=1.15):
#     """Smallest legal range that holds max_abs_v with headroom.

#     The asymmetry is deliberate. Under-ranging CLIPS, and a clipped burst still
#     averages to a plausible number; over-ranging only costs resolution, and
#     costs it visibly. So the headroom protects against the priming position
#     being dimmer than the brightest layer in the scan -- but it is kept modest,
#     because each step up the range ladder is a factor of ten in LSB.
#     """
#     want = float(max_abs_v) * float(headroom)
#     for r in LEGAL_VRANGES:
#         if want <= r:
#             return r
#     return LEGAL_VRANGES[-1]


# def _prime(dig, pulse_gen, plan, windows, num_averages, vrange, pd_sign,
#            baseline_mode, verbose=True):
#     """One capture to fix the range and the diode's polarity.

#     Both are then FROZEN for the whole scan.  Re-deriving the sign per point
#     would let a noisy dark point flip it; re-deriving the range would change
#     the LSB partway through and put a step in the curve.
#     """
#     auto = isinstance(vrange, str)
#     if auto:
#         # Range is set by the ABSOLUTE level, pedestal included, so probe from
#         # the top. Resolution does not matter for this measurement -- only
#         # "does it fit".
#         dig.vrange = 10.0
#         traces = _capture(dig, pulse_gen, plan, max(2, int(num_averages)))
#         if traces is None:
#             raise RuntimeError(_no_capture_message(plan))
#         peak = float(np.nanmax(np.abs(traces)))
#         span = float(np.nanmax(traces) - np.nanmin(traces))
#         vrange = _pick_vrange(peak)
#         dig.vrange = float(vrange)
#         if verbose:
#             print(f"  vrange auto: PD peaks at {peak:+.4f} V -> "
#                   f"{vrange} V range "
#                   f"(LSB ~{vrange / 32768 * 1e6:.1f} uV)")
#             # The range is set by the absolute level. If the interesting part
#             # of the trace is a small fraction of it, a DC pedestal is eating
#             # the resolution and no software can get it back -- see note 4.
#             if span > 0 and span < 0.05 * vrange:
#                 print(f"  NOTE: the whole lit-to-dark step is {span:.4f} V, "
#                       f"only {100 * span / vrange:.1f}% of the {vrange} V "
#                       f"range -- the range is being forced up by the PD's DC "
#                       f"pedestal, not by the signal. Nulling that offset in "
#                       f"the transimpedance stage would buy you roughly "
#                       f"{vrange / _pick_vrange(span):.0f}x in resolution.")
#     else:
#         dig.vrange = float(vrange)

#     traces = _capture(dig, pulse_gen, plan, max(2, int(num_averages)))
#     if traces is None:
#         raise RuntimeError(_no_capture_message(plan))

#     if pd_sign is None:
#         r = reduce_burst(traces, windows, 1, "pre")
#         pd_sign = 1 if r["mean"] >= 0 else -1
#         if verbose:
#             print(f"  PD sign detected: {pd_sign:+d}  "
#                   f"(lit {r['lit_v']:+.5f} V vs dark {r['dark_v']:+.5f} V)")

#     res = reduce_burst(traces, windows, pd_sign, baseline_mode)
#     if verbose:
#         print(f"  priming brightness {res['mean']:+.6f} V  "
#               f"(dark {res['dark_v']:+.5f}, lit {res['lit_v']:+.5f}, "
#               f"tail {res['tail_v']:+.5f} V)")
#         if res["mean"] <= 0:
#             print("  WARNING: the lit window is not brighter than the dark "
#                   "one. Either the laser is not firing, the piezo is far off "
#                   "focus, or the windows are misplaced -- run "
#                   "check_pd_readout() and look at the burst.")
#         tail_gap = abs(res["tail_v"] - res["dark_v"])
#         if res["mean"] > 0 and tail_gap > 0.25 * res["mean"]:
#             print(f"  NOTE: the tail sits {tail_gap:.5f} V away from the dark "
#                   f"window, {100 * tail_gap / res['mean']:.0f}% of the signal "
#                   f"-- the amplifier has not settled by the end of the burst. "
#                   f"Raise post_ns, or keep baseline_mode='pre'.")
#     return float(vrange), int(pd_sign), res


# def _no_capture_message(plan):
#     return (
#         "The priming capture returned nothing.\n"
#         "  * no edges at all -> the DAQ trigger line is not reaching EXT TRIG "
#         "IN. Check the sequence's do_daq_trigger wiring entry, and that the "
#         "pulse is wide enough (this sequence uses 2 us; 100 ns is swallowed "
#         "by the input filter).\n"
#         "  * short capture -> edges are being dropped. At "
#         f"{plan['period_ns'] * 1e-6:.2f} ms per period that should not "
#         "happen; check the trigger edge setting is RIS.\n"
#         "  * check the DAQ6510 FRONT/REAR button is on FRONT.")


# # ======================================================================
# # FIT
# # ======================================================================


# def gaussian_1d(x, amplitude, center, sigma, offset):
#     """1D Gaussian.  Signature unchanged from the APD version."""
#     return offset + amplitude * np.exp(-((x - center) ** 2) / (2 * sigma**2))


# def fit_gaussian(x, y, yerr=None):
#     """Fit a Gaussian and say how well it went.

#     Two changes from the APD version, both forced by volts:

#       * the offset is no longer bounded below at zero. Counts cannot be
#         negative; a baseline-subtracted voltage can be, and pinning the offset
#         at 0 pulls the whole fit and biases the centre.
#       * points are weighted by their measured per-repetition scatter when it
#         is available, so a noisy point near the edge cannot drag the peak.
#     """
#     x = np.asarray(x, dtype=float)
#     y = np.asarray(y, dtype=float)
#     good = np.isfinite(x) & np.isfinite(y)
#     if int(good.sum()) < 5:
#         return None, f"only {int(good.sum())} usable points, need 5"

#     xg, yg = x[good], y[good]
#     order = np.argsort(xg)
#     xg, yg = xg[order], yg[order]

#     sig = None
#     if yerr is not None:
#         e = np.asarray(yerr, dtype=float)[good][order]
#         if np.all(np.isfinite(e)) and np.all(e > 0):
#             sig = e

#     span = float(xg[-1] - xg[0])
#     step = span / max(xg.size - 1, 1)
#     if span <= 0:
#         return None, "all points at the same position"

#     imax = int(np.argmax(yg))
#     lowest = np.sort(yg)[: max(3, yg.size // 5)]
#     offset0 = float(np.median(lowest))
#     amp0 = float(yg[imax] - offset0)
#     if not np.isfinite(amp0) or amp0 <= 0:
#         amp0 = float(np.ptp(yg)) or 1.0

#     p0 = [amp0, float(xg[imax]), max(span / 6.0, step), offset0]
#     lo = [0.0, float(xg[0]), 0.25 * step, -np.inf]
#     hi = [np.inf, float(xg[-1]), 2.0 * span, np.inf]
#     p0 = [float(min(max(v, l), h)) for v, l, h in zip(p0, lo, hi)]

#     try:
#         popt, pcov = curve_fit(gaussian_1d, xg, yg, p0=p0, bounds=(lo, hi),
#                                sigma=sig, absolute_sigma=False, maxfev=20000)
#     except Exception as exc:
#         return None, f"{type(exc).__name__}: {exc}"

#     perr = np.sqrt(np.diag(pcov)) if pcov is not None else np.full(4, np.nan)
#     resid = yg - gaussian_1d(xg, *popt)
#     ss_tot = float(np.sum((yg - yg.mean()) ** 2))
#     r2 = float(1.0 - np.sum(resid**2) / ss_tot) if ss_tot > 0 else np.nan

#     center = float(popt[1])
#     at_edge = (center - xg[0] < step) or (xg[-1] - center < step)

#     return {
#         "amplitude": float(popt[0]), "amplitude_err": float(perr[0]),
#         "center": center, "center_err": float(perr[1]),
#         "sigma": float(abs(popt[2])), "sigma_err": float(perr[2]),
#         "offset": float(popt[3]), "offset_err": float(perr[3]),
#         "fwhm": float(2.0 * np.sqrt(2.0 * np.log(2.0)) * abs(popt[2])),
#         "r_squared": r2,
#         "center_at_edge": bool(at_edge),
#         "n_points": int(xg.size),
#         "weighted": sig is not None,
#     }, None


# # ======================================================================
# # MAIN
# # ======================================================================


# def optimize_z_PI_pd(
#     nv_sig: NVSig,
#     voltage_start: float,
#     voltage_end: float,
#     step_size: float = 0.01,
#     num_averages: int = 3,
#     move_to_optimal: bool = True,
#     save_data: bool = True,
#     use_position_feedback: bool = False,
#     # ---- PD / DAQ ----
#     readout_ns=None,
#     srate: int = 20_000,
#     vrange="auto",
#     pre_ns: int = 2_000_000,
#     post_ns: int = 2_000_000,
#     settle_ns: int = 500_000,
#     baseline_mode: str = "pre",
#     pd_sign=None,
#     digitizer=None,
#     window_override=None,
#     settle_s: float = 0.02,
#     retries: int = 1,
#     save_bursts: bool = True,
#     do_plot: bool = True,
# ) -> dict:
#     """Optimize Z for the PI E-709 piezo, reading a photodiode via the DAQ6510.

#     Same shape as optimize_z_PI(), same returned keys.  `counts` holds VOLTS
#     ABOVE DARK, not photon counts.

#     Parameters
#     ----------
#     voltage_start, voltage_end : float
#         Scan range (V), each within [1.0, 9.0].
#     step_size : float
#         Voltage step (V).  Default 0.01 V.
#     num_averages : int
#         Readouts averaged at each z.  Each one is a separate trigger edge and
#         a separate burst, so their scatter is a real error bar -- with
#         num_averages=1 there is none and the fit runs unweighted.
#     readout_ns : int, optional
#         Laser-on time per readout.  Defaults to the IMAGING pulse duration
#         from nv_sig / the virtual laser dict, as in the APD version.  With a
#         PD this sets the NOISE rather than the signal; see note 1 in the
#         module docstring.
#     srate : int
#         DAQ digitize rate, S/s.  Must divide 1e9 exactly.  20 kS/s is a
#         deliberate choice, not a leftover -- see note 3.
#     vrange : float or "auto"
#         Digitize range.  "auto" takes one priming capture and picks the
#         smallest legal range with headroom.  There is NO autorange in digitize
#         mode, so this has to be right.
#     pre_ns, post_ns : int
#         Dark capture before and after the laser pulse.  pre_ns is the baseline.
#     settle_ns : int
#         Skipped at the start of the lit window and of the tail, to step over
#         the amplifier's rise.  Must exceed the 10-90% rise time --
#         measure_pd_bandwidth() measures it.
#     baseline_mode : str
#         'pre' (default; the dark window before the pulse), 'tail' (after it,
#         valid only once the amp is confirmed to settle inside post_ns), 'both'
#         (their mean, which also cancels a linear drift across the burst), or
#         'none'.
#     pd_sign : int, optional
#         +1 or -1.  Detected once on the priming capture when left as None, and
#         then frozen.
#     settle_s : float
#         Piezo settling time after each move.  Default 0.02 s, as before.

#     Returns
#     -------
#     dict with the APD version's keys plus PD-specific ones.  See the module
#     docstring.
#     """
#     ### Validate inputs -- unchanged from the APD version
#     if not (1.0 <= voltage_start <= 9.0):
#         raise ValueError(f"voltage_start must be in range [1.0, 9.0], got {voltage_start}")
#     if not (1.0 <= voltage_end <= 9.0):
#         raise ValueError(f"voltage_end must be in range [1.0, 9.0], got {voltage_end}")
#     if voltage_start >= voltage_end:
#         raise ValueError(f"voltage_start ({voltage_start}) must be less than voltage_end ({voltage_end})")
#     if step_size <= 0:
#         raise ValueError(f"step_size must be positive, got {step_size}")
#     if baseline_mode not in ("pre", "tail", "both", "none"):
#         raise ValueError(f"baseline_mode must be pre|tail|both|none, got {baseline_mode!r}")

#     ### Setup
#     config = common.get_config_dict()

#     piezo_server = pos.get_positioner_server(CoordsKey.Z)
#     pulse_gen = tb.get_server_pulse_streamer()
#     # NOT tb.get_server_counter() -- that is the Swabian tagger, which cannot
#     # digitize. See note 5.
#     dig = digitizer or get_digitizer(
#         vrange=(1.0 if isinstance(vrange, str) else float(vrange)), srate=srate)

#     voltages = np.arange(voltage_start, voltage_end + step_size / 2, step_size)
#     num_steps = len(voltages)

#     initial_voltage = piezo_server.read_z()

#     laser_dict = tb.get_virtual_laser_dict(VirtualLaserKey.IMAGING)
#     if readout_ns is None:
#         readout_ns = int(nv_sig.pulse_durations.get(
#             VirtualLaserKey.IMAGING, int(laser_dict["duration"])))
#     readout_ns = int(readout_ns)
#     laser_name = laser_dict["physical_name"]

#     positioner_dict = config["Positioning"]["Positioners"][CoordsKey.Z]
#     delay_ns = int(positioner_dict.get("delay", 0))

#     ### Load the sequence and take the timing from what it says it is playing
#     seq_args = build_seq_args(delay_ns, readout_ns, VirtualLaserKey.IMAGING,
#                               srate, pre_ns, post_ns, settle_ns)
#     seq_args_string = tb.encode_seq_args(seq_args)

#     tb.reset_cfm()
#     ret = pulse_gen.stream_load(SEQ_NAME, seq_args_string)
#     plan = plan_from_seq_ret(ret)
#     windows = windows_from_plan(plan, window_override)

#     period_s = plan["period_ns"] * 1e-9
#     per_point_s = num_averages * period_s
#     samples_per_point = num_averages * plan["burst_samples"]

#     print(f"\nPI E-709 Z Optimization  (photodiode + DAQ6510)")
#     print(f"=" * 60)
#     print(f"Initial voltage: {initial_voltage:.3f} V")
#     print(f"Scan range: {voltage_start:.3f} V to {voltage_end:.3f} V")
#     print(f"Step size: {step_size:.4f} V ({step_size * 1000:.1f} mV)")
#     print(f"Number of steps: {num_steps}")
#     print(f"Averages per point: {num_averages}")
#     print(f"seq file  = {SEQ_NAME}")
#     print(f"seq args  = {seq_args}")
#     print(f"laser     = {laser_name}, readout {readout_ns / 1e6:.2f} ms")
#     print(f"period    = {plan['period_ns'] * 1e-6:.3f} ms, "
#           f"{srate} S/s ({plan['sample_ns']} ns/sample)")
#     print(f"windows   = {describe_windows(plan, windows)}")
#     print(f"baseline  = {baseline_mode}")
#     print(f"budget    = {per_point_s:.3f} s and {samples_per_point} samples "
#           f"per point, {num_steps * per_point_s:.1f} s of acquisition total "
#           f"(plus transfer and {settle_s * num_steps:.1f} s of settling)")
#     print(f"=" * 60 + "\n")

#     if samples_per_point > 200_000:
#         print(f"NOTE: {samples_per_point:,} samples per point. Lower srate or "
#               f"trim pre/post -- the transfer will dominate the scan.")

#     ### Figure
#     if do_plot:
#         kpl.init_kplotlib()
#         fig, (ax, ax_burst) = plt.subplots(2, 1, figsize=(10, 9))
#         ax.set_xlabel("Position (µm)" if use_position_feedback else "Voltage (V)")
#         ax.set_ylabel("PD brightness above dark (V)")
#         ax.set_title(f"PI E-709 Z Optimization (PD+DAQ) - {laser_name}, "
#                      f"{readout_ns / 1e6:.1f} ms")
#         ax.grid(True, alpha=0.3)
#         (line,) = ax.plot([], [], "b.-", markersize=8, linewidth=1)

#         # The essential diagnostic: were the right samples read?
#         ax_burst.set_xlabel(f"Sample within burst "
#                             f"({plan['sample_ns'] * 1e-3:.0f} µs each, "
#                             f"from the trigger edge)")
#         ax_burst.set_ylabel("PD (V)")
#         ax_burst.grid(True, alpha=0.3)
#         (burst_line,) = ax_burst.plot([], [], drawstyle="steps-mid", lw=1.0,
#                                       color="k")
#         for key, col, lbl in (("dark", "tab:gray", "dark (baseline)"),
#                               ("lit", "tab:green", "lit"),
#                               ("tail", "tab:orange", "tail")):
#             a, b = windows[key]
#             if b > a:
#                 ax_burst.axvspan(a - 0.5, b - 0.5, color=col, alpha=0.15,
#                                  label=lbl)
#         ax_burst.legend(fontsize=8, loc="upper right")
#         plt.ion()
#         plt.tight_layout()
#         plt.pause(0.1)
#     else:
#         fig = ax = ax_burst = line = burst_line = None

#     ### Hardware setup
#     tb.init_safe_stop()

#     # The DAQ's relative timestamps DOUBLE the transfer (fetch pulls READ,REL)
#     # and nothing here uses them -- the singlet scan needs them to verify gate
#     # phase, but this sequence has one gate. Restored in `finally`, because the
#     # digitizer is a module-level singleton and leaving it off would silently
#     # disable the dropped-edge check for anything run later in this session.
#     _rel_was = getattr(dig, "want_rel", None)
#     if _rel_was is not None:
#         dig.want_rel = False

#     positions_um = []
#     brightness = []
#     brightness_ste = []
#     brightness_std = []
#     dark_levels = []
#     lit_levels = []
#     tail_levels = []
#     burst_avgs = []
#     n_ok = 0
#     n_failed = 0

#     try:
#         # Prime where there is most likely to be signal: the current position
#         # if it is inside the scan, otherwise the middle of it.
#         prime_v = (float(initial_voltage)
#                    if voltage_start <= initial_voltage <= voltage_end
#                    else 0.5 * (voltage_start + voltage_end))
#         print(f"Priming at {prime_v:.3f} V...")
#         piezo_server.write_z(prime_v)
#         time.sleep(max(settle_s, 0.05))
#         vrange, pd_sign, prime_res = _prime(
#             dig, pulse_gen, plan, windows, num_averages, vrange, pd_sign,
#             baseline_mode)
#         pulse_gen.stream_load(SEQ_NAME, seq_args_string)

#         print(f"\nScanning {num_steps} positions...")
#         for i, voltage in enumerate(voltages):
#             if tb.safe_stop():
#                 print("\n[STOPPED] User interrupt")
#                 break

#             piezo_server.write_z(voltage)
#             time.sleep(settle_s)

#             if use_position_feedback:
#                 try:
#                     position_um = piezo_server.get_z_position()
#                 except Exception as e:
#                     position_um = (voltage - V_AT_ZERO_UM) * UM_PER_VOLT
#                     if i == 0:
#                         print(f"[Warning] qPOS() failed: {e}")
#                         print("Falling back to voltage-based position estimate")
#                         use_position_feedback = False
#             else:
#                 position_um = (voltage - V_AT_ZERO_UM) * UM_PER_VOLT
#             positions_um.append(position_um)

#             traces = _capture(dig, pulse_gen, plan, num_averages, retries)
#             if traces is None:
#                 n_failed += 1
#                 print(f"  Step {i+1}/{num_steps}: V={voltage:.3f} -- capture "
#                       f"failed, point recorded as NaN")
#                 brightness.append(np.nan)
#                 brightness_ste.append(np.nan)
#                 brightness_std.append(np.nan)
#                 dark_levels.append(np.nan)
#                 lit_levels.append(np.nan)
#                 tail_levels.append(np.nan)
#                 burst_avgs.append(np.full(plan["burst_samples"], np.nan))
#             else:
#                 r = reduce_burst(traces, windows, pd_sign, baseline_mode)
#                 n_ok += 1
#                 brightness.append(r["mean"])
#                 brightness_ste.append(r["ste"])
#                 brightness_std.append(r["std"])
#                 dark_levels.append(r["dark_v"])
#                 lit_levels.append(r["lit_v"])
#                 tail_levels.append(r["tail_v"])
#                 burst_avgs.append(r["burst_avg"])

#             if do_plot:
#                 x_live = (np.asarray(positions_um) if use_position_feedback
#                           else voltages[: len(brightness)])
#                 line.set_data(x_live, brightness)
#                 ax.relim()
#                 ax.autoscale_view()
#                 if traces is not None:
#                     burst_line.set_data(np.arange(plan["burst_samples"]),
#                                         burst_avgs[-1])
#                     ax_burst.relim()
#                     ax_burst.autoscale_view()
#                 plt.pause(0.01)

#             if (i + 1) % 5 == 0 or i == 0:
#                 print(f"  Step {i+1}/{num_steps}: V={voltage:.3f}, "
#                       f"Pos={position_um:.2f} µm, "
#                       f"brightness={brightness[-1]:+.6f} V "
#                       f"(dark {dark_levels[-1]:+.5f} V)")

#     finally:
#         try:
#             dig.abort()
#         except Exception:
#             pass
#         if _rel_was is not None:
#             dig.want_rel = _rel_was
#         tb.reset_cfm()
#         tb.reset_safe_stop()

#     print(f"\nCollected {len(brightness)} data points "
#           f"({n_ok} good, {n_failed} failed)")

#     ### Arrays
#     positions = np.array(positions_um, dtype=float)
#     counts = np.array(brightness, dtype=float)          # volts above dark
#     counts_ste = np.array(brightness_ste, dtype=float)
#     counts_std = np.array(brightness_std, dtype=float)
#     voltages_scanned = voltages[: len(counts)]          # in case of early stop
#     burst_avgs = np.array(burst_avgs, dtype=float)

#     if use_position_feedback:
#         x_data, x_label = positions, "µm"
#     else:
#         x_data, x_label = voltages_scanned, "V"

#     # A burst per point is what lets you re-window the scan offline, but at
#     # 800 steps x 280 samples it also bloats the saved file. Kept unless it
#     # gets unreasonable, in which case only the mean shape survives.
#     keep_bursts = bool(save_bursts) and burst_avgs.size <= 400_000
#     if save_bursts and not keep_bursts:
#         print(f"NOTE: {burst_avgs.size:,} burst samples would be saved; "
#               f"keeping only the mean shape. Pass save_bursts=False to "
#               f"silence this.")
#     if burst_avgs.size and np.any(np.isfinite(burst_avgs)):
#         mean_burst = np.nanmean(
#             burst_avgs[np.any(np.isfinite(burst_avgs), axis=1)], axis=0)
#     else:
#         mean_burst = np.full(plan["burst_samples"], np.nan)

#     ### Gaussian fit
#     opti_voltage = None
#     opti_position = None
#     fit_params = None
#     fit_success = False

#     fit, why = fit_gaussian(x_data, counts,
#                             counts_ste if num_averages > 1 else None)
#     if fit is not None:
#         opti_center = fit["center"]
#         fit_params = {
#             "amplitude": fit["amplitude"],
#             "center": fit["center"],
#             "sigma": fit["sigma"],
#             "offset": fit["offset"],
#         }
#         fit_params.update({k: fit[k] for k in
#                            ("amplitude_err", "center_err", "sigma_err",
#                             "offset_err", "fwhm", "r_squared",
#                             "center_at_edge", "weighted", "n_points")})
#         fit_success = True

#         if use_position_feedback:
#             opti_position = opti_center
#             opti_voltage = V_AT_ZERO_UM + (opti_position / UM_PER_VOLT)
#             opti_voltage = max(1.0, min(9.0, opti_voltage))
#         else:
#             opti_voltage = max(1.0, min(9.0, opti_center))
#             opti_position = (opti_voltage - V_AT_ZERO_UM) * UM_PER_VOLT

#         fwhm_um = (fit["fwhm"] if use_position_feedback
#                    else fit["fwhm"] * UM_PER_VOLT)

#         print(f"\nGaussian fit successful:")
#         print(f"  Optimal voltage: {opti_voltage:.4f} V "
#               f"(fit centre +/- {fit['center_err']:.4f} {x_label})")
#         if use_position_feedback:
#             print(f"  Optimal position: {opti_position:.2f} µm")
#         print(f"  Amplitude: {fit['amplitude']:.6f} V above dark")
#         print(f"  Sigma: {fit['sigma']:.4f} {x_label}   "
#               f"FWHM: {fwhm_um:.2f} µm")
#         print(f"  Offset: {fit['offset']:.6f} V")
#         print(f"  R^2: {fit['r_squared']:.4f}"
#               + ("  (weighted by per-repetition scatter)" if fit["weighted"]
#                  else "  (unweighted)"))
#         if fit["r_squared"] < 0.8:
#             print("  WARNING: poor fit. The z profile may not be Gaussian "
#                   "here, the scan may straddle two layers, or the range may "
#                   "be too wide. Look at the curve before trusting the centre.")
#         if fit["center_at_edge"]:
#             print("  WARNING: the fitted centre is within one step of the "
#                   "edge of the scan, so the real peak is probably OUTSIDE the "
#                   "range. Re-scan centred on it.")
#     else:
#         print(f"\nGaussian fit failed: {why}")
#         print("Using max brightness position")
#         if np.any(np.isfinite(counts)):
#             max_idx = int(np.nanargmax(counts))
#             opti_voltage = float(voltages_scanned[max_idx])
#             opti_position = float(positions[max_idx])
#             print(f"  Max brightness at: {opti_voltage:.4f} V")

#     ### Move to optimal
#     opti_counts = None
#     opti_res = None
#     if opti_voltage is not None and move_to_optimal:
#         print(f"\nMoving to optimal voltage: {opti_voltage:.4f} V")
#         piezo_server.write_z(opti_voltage)
#         time.sleep(max(settle_s, 0.05))
#         # reset_cfm() has run in the finally block above, so reload rather than
#         # assume the streamer still holds the sequence.
#         pulse_gen.stream_load(SEQ_NAME, seq_args_string)
#         if _rel_was is not None:
#             dig.want_rel = False
#         traces = _capture(dig, pulse_gen, plan, max(5, num_averages), retries)
#         if traces is not None:
#             opti_res = reduce_burst(traces, windows, pd_sign, baseline_mode)
#             opti_counts = opti_res["mean"]
#             print(f"  Brightness at optimal: {opti_counts:+.6f} V "
#                   f"+/- {opti_res['ste']:.6f}")
#         else:
#             print("  Verification capture failed")
#         try:
#             dig.abort()
#         except Exception:
#             pass
#         if _rel_was is not None:
#             dig.want_rel = _rel_was
#         tb.reset_cfm()

#     ### Final figure
#     if do_plot:
#         ax.clear()
#         ax.errorbar(x_data, counts, yerr=counts_ste, fmt="b.-", markersize=8,
#                     linewidth=1, capsize=3, label="measured")
#         if fit_success:
#             x_fit = np.linspace(float(np.nanmin(x_data)),
#                                 float(np.nanmax(x_data)), 400)
#             ax.plot(x_fit, gaussian_1d(x_fit, fit["amplitude"], fit["center"],
#                                        fit["sigma"], fit["offset"]),
#                     "r-", linewidth=2, label="Gaussian fit")
#             ax.axvline(fit["center"], color="g", linestyle="--", linewidth=2,
#                        label=f"Optimal: {fit['center']:.4f} {x_label}")
#         if opti_counts is not None:
#             plot_x = opti_position if use_position_feedback else opti_voltage
#             ax.plot(plot_x, opti_counts, "g*", markersize=20, zorder=10,
#                     label=f"Final: {opti_counts:+.5f} V")
#         ax.set_xlabel("Position (µm)" if use_position_feedback else "Voltage (V)")
#         ax.set_ylabel("PD brightness above dark (V)")
#         ax.set_title(f"PI E-709 Z Optimization (PD+DAQ) - {laser_name}, "
#                      f"{readout_ns / 1e6:.1f} ms")
#         ax.grid(True, alpha=0.3)
#         ax.legend(loc="upper right", fontsize=8)

#         if opti_res is not None:
#             burst_line.set_data(np.arange(plan["burst_samples"]),
#                                 opti_res["burst_avg"])
#             ax_burst.set_title("Burst at the optimum -- check the bands sit "
#                                "on the pulse", fontsize=10)
#             ax_burst.relim()
#             ax_burst.autoscale_view()
#         plt.tight_layout()
#         plt.pause(0.1)
#         plt.ioff()

#     ### Results -- APD keys preserved, PD keys added
#     results = {
#         "opti_voltage": float(opti_voltage) if opti_voltage is not None else None,
#         "opti_position_um": float(opti_position) if opti_position is not None else None,
#         "opti_counts": float(opti_counts) if opti_counts is not None else None,
#         "voltages": voltages_scanned.tolist(),
#         "positions_um": positions.tolist(),
#         "counts": counts.tolist(),
#         "fit_params": fit_params,
#         "fit_success": fit_success,
#         "initial_voltage": float(initial_voltage),
#         "use_position_feedback": use_position_feedback,
#         "scan_params": {
#             "voltage_start": voltage_start,
#             "voltage_end": voltage_end,
#             "step_size": step_size,
#             "num_steps": num_steps,
#             "num_averages": num_averages,
#         },
#         # ---- PD / DAQ additions ----
#         "readout_units": "volts_above_dark",
#         "detector": "photodiode + Keithley DAQ6510 digitize",
#         "brightness_v": counts.tolist(),
#         "brightness_ste_v": counts_ste.tolist(),
#         "brightness_std_v": counts_std.tolist(),
#         "dark_v": np.asarray(dark_levels, dtype=float).tolist(),
#         "lit_v": np.asarray(lit_levels, dtype=float).tolist(),
#         "tail_v": np.asarray(tail_levels, dtype=float).tolist(),
#         "burst_avg_v": (burst_avgs.tolist() if keep_bursts
#                         else mean_burst.tolist()),
#         "burst_avg_is_per_point": bool(keep_bursts),
#         "burst_at_optimum_v": (opti_res["burst_avg"].tolist()
#                                if opti_res is not None else None),
#         "windows": {k: list(v) for k, v in windows.items()},
#         "plan": {k: int(v) for k, v in plan.items()},
#         "baseline_mode": baseline_mode,
#         "pd_sign": int(pd_sign),
#         "vrange": float(vrange),
#         "srate": int(srate),
#         "readout_ns": int(readout_ns),
#         "n_points_ok": int(n_ok),
#         "n_points_failed": int(n_failed),
#         "um_per_volt": float(UM_PER_VOLT),
#     }
#     if fit_success:
#         results["fwhm_um"] = float(fit["fwhm"] if use_position_feedback
#                                    else fit["fwhm"] * UM_PER_VOLT)
#         results["r_squared"] = float(fit["r_squared"])

#     ### Save
#     if save_data:
#         timestamp = dm.get_time_stamp()
#         raw_data = {
#             "timestamp": timestamp,
#             "nv_sig": nv_sig,
#             "optimization_results": results,
#             "readout_units": "volts_above_dark",
#             "detector": "photodiode + Keithley DAQ6510 digitize",
#         }
#         nv_name = getattr(nv_sig, "name", "unknown")
#         file_path = dm.get_file_path(__file__, timestamp,
#                                      f"{nv_name}_z_optimize_PI_pd")
#         dm.save_raw_data(raw_data, file_path)
#         if fig is not None:
#             dm.save_figure(fig, file_path)
#         print(f"\nData saved to: {file_path}")

#     print(f"\n{'=' * 60}")
#     print("Z OPTIMIZATION COMPLETE")
#     if opti_voltage is not None:
#         print(f"  Optimal voltage: {opti_voltage:.4f} V")
#     if opti_position is not None:
#         print(f"  Optimal position: {opti_position:.2f} µm")
#     if opti_counts is not None:
#         print(f"  Brightness at optimal: {opti_counts:+.6f} V above dark")
#     if n_failed:
#         print(f"  WARNING: {n_failed} point(s) failed to capture. Run "
#               f"check_pd_readout() -- edges are being dropped.")
#     print(f"{'=' * 60}\n")

#     if do_plot:
#         kpl.show()

#     return results


# # ======================================================================
# # DIAGNOSTICS -- run these before the first scan
# # ======================================================================


# def check_pd_readout(nv_sig, readout_ns=None, srate=20_000, vrange="auto",
#                      pre_ns=2_000_000, post_ns=2_000_000, settle_ns=500_000,
#                      num_averages=8, baseline_mode="pre", pd_sign=None,
#                      digitizer=None, do_plot=True):
#     """The 30-second check to run before committing to a scan.

#     Answers, in one capture:
#       * does the trigger edge arrive at all?
#       * which way up is the photodiode?
#       * where did the laser pulse land in the burst, and do the windows sit
#         on it?
#       * how big is the brightness compared with the dark level, and with the
#         per-repetition noise?
#     """
#     kpl.init_kplotlib()
#     config = common.get_config_dict()
#     pulse_gen = tb.get_server_pulse_streamer()
#     dig = digitizer or get_digitizer(
#         vrange=(1.0 if isinstance(vrange, str) else float(vrange)), srate=srate)

#     laser_dict = tb.get_virtual_laser_dict(VirtualLaserKey.IMAGING)
#     if readout_ns is None:
#         readout_ns = int(nv_sig.pulse_durations.get(
#             VirtualLaserKey.IMAGING, int(laser_dict["duration"])))
#     delay_ns = int(
#         config["Positioning"]["Positioners"][CoordsKey.Z].get("delay", 0))

#     args = build_seq_args(delay_ns, int(readout_ns), VirtualLaserKey.IMAGING,
#                           srate, pre_ns, post_ns, settle_ns)
#     tb.reset_cfm()
#     ret = pulse_gen.stream_load(SEQ_NAME, tb.encode_seq_args(args))
#     plan = plan_from_seq_ret(ret)
#     windows = windows_from_plan(plan)

#     print(f"\nperiod {plan['period_ns'] * 1e-6:.3f} ms, "
#           f"{plan['sample_ns']} ns/sample")
#     print(f"  {describe_windows(plan, windows)}")

#     try:
#         vrange, pd_sign, res = _prime(dig, pulse_gen, plan, windows,
#                                       num_averages, vrange, pd_sign,
#                                       baseline_mode)
#         traces = _capture(dig, pulse_gen, plan, num_averages)
#     finally:
#         try:
#             dig.abort()
#         except Exception:
#             pass
#         tb.reset_cfm()

#     if traces is None:
#         raise RuntimeError(_no_capture_message(plan))
#     r = reduce_burst(traces, windows, pd_sign, baseline_mode)

#     print(f"\n  dark  {r['dark_v']:+.6f} V")
#     print(f"  lit   {r['lit_v']:+.6f} V")
#     print(f"  tail  {r['tail_v']:+.6f} V")
#     print(f"  brightness (lit - {baseline_mode})  {r['mean']:+.6f} V")
#     if r["n"] > 1:
#         snr = abs(r["mean"]) / r["std"] if r["std"] > 0 else np.inf
#         print(f"  per-repetition scatter {r['std']:.6f} V  -> SNR/rep "
#               f"{snr:.1f}")
#         print(f"  at {r['n']} averages the point error is {r['ste']:.6f} V")
#     clip = 0.98 * float(vrange)
#     if np.any(np.abs(traces) >= clip):
#         print(f"  WARNING: samples at >=98% of the {vrange} V range -- you "
#               f"are clipping. Raise vrange.")

#     if do_plot:
#         fig, ax = plt.subplots(figsize=(9, 5))
#         for k in range(traces.shape[0]):
#             ax.plot(np.arange(plan["burst_samples"]),
#                     traces[k] * pd_sign, drawstyle="steps-mid", lw=0.6,
#                     alpha=0.35, color="tab:blue")
#         ax.plot(np.arange(plan["burst_samples"]), r["burst_avg"],
#                 drawstyle="steps-mid", lw=1.8, color="k", label="average")
#         for key, col in (("dark", "tab:gray"), ("lit", "tab:green"),
#                          ("tail", "tab:orange")):
#             a, b = windows[key]
#             if b > a:
#                 ax.axvspan(a - 0.5, b - 0.5, color=col, alpha=0.15, label=key)
#         ax.set_xlabel(f"Sample within burst "
#                       f"({plan['sample_ns'] * 1e-3:.0f} µs each, from the "
#                       f"trigger edge)")
#         ax.set_ylabel("PD (V)")
#         ax.set_title("Burst shape -- check the bands sit on the laser pulse")
#         ax.legend(fontsize=8)
#         ax.grid(True, linestyle="--", alpha=0.4)
#         plt.tight_layout()
#         plt.show(block=False)
#         plt.pause(0.5)

#     return {"plan": plan, "windows": windows, "pd_sign": pd_sign,
#             "vrange": vrange, "traces": traces, "result": r}


# def measure_pd_bandwidth(srate=1_000_000, num_samples=20_000, vrange=1.0,
#                          digitizer=None, do_plot=True):
#     """10-90% rise time of the PD + transimpedance amp.  RUN THIS FIRST.

#     Free-running, no trigger and no sequence: chop the laser with the pulse
#     streamer at a few kHz and call this.  The rise time is the hard ceiling on
#     time resolution regardless of what the DAQ can do, and it is what
#     settle_ns has to exceed -- if the amp takes 350 us to rise and the lit
#     window starts 100 us after the laser turns on, every reading is taken part
#     way up the edge.
#     """
#     dig = digitizer or get_digitizer(vrange=vrange, srate=srate)
#     t_us, volts, rise_us = dig.measure_step_response(num_samples=num_samples)
#     if rise_us is None:
#         print("No clean edge found -- is the laser actually being chopped?")
#         return t_us, volts, None

#     print(f"\n10-90% rise time {rise_us:.2f} us")
#     print(f"  settle_ns should be at least {int(np.ceil(3 * rise_us)) * 1000} "
#           f"ns (3x the rise) so the lit window starts on a settled level")
#     print(f"  post_ns should be at least the same, or the tail is not a "
#           f"baseline and baseline_mode='tail' is invalid")

#     if do_plot and len(volts):
#         fig, ax = plt.subplots(figsize=(8, 4))
#         ax.plot(t_us, volts, lw=0.8)
#         ax.set_xlabel("µs")
#         ax.set_ylabel("PD (V)")
#         ax.set_title(f"PD step response -- 10-90% rise {rise_us:.2f} µs")
#         ax.grid(True, linestyle="--", alpha=0.4)
#         plt.tight_layout()
#         plt.show(block=False)
#         plt.pause(0.3)
#     return t_us, volts, rise_us


# # ======================================================================
# # OFFLINE
# # ======================================================================


# def replot_from_loaded(raw_data):
#     """Redraw the scan from a saved file."""
#     r = raw_data.get("optimization_results", raw_data)
#     use_pos = bool(r.get("use_position_feedback", False))
#     x = np.asarray(r["positions_um" if use_pos else "voltages"], dtype=float)
#     y = np.asarray(r["counts"], dtype=float)
#     e = np.asarray(r.get("brightness_ste_v", np.full(y.shape, np.nan)),
#                    dtype=float)

#     fig, ax = plt.subplots(figsize=(10, 6))
#     ax.errorbar(x, y, yerr=e, fmt="b.-", markersize=8, capsize=3,
#                 label="measured")
#     fp = r.get("fit_params")
#     if fp:
#         xf = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 400)
#         ax.plot(xf, gaussian_1d(xf, fp["amplitude"], fp["center"],
#                                 fp["sigma"], fp["offset"]),
#                 "r-", lw=2, label="Gaussian fit")
#         ax.axvline(fp["center"], color="g", ls="--", lw=2,
#                    label=f"Optimal: {fp['center']:.4f}")
#     ax.set_xlabel("Position (µm)" if use_pos else "Voltage (V)")
#     ax.set_ylabel("PD brightness above dark (V)")
#     ax.grid(True, alpha=0.3)
#     ax.legend(fontsize=8)
#     plt.tight_layout()
#     return fig


# def refit_from_loaded(raw_data, x_range=None):
#     """Re-fit a saved scan, optionally over a sub-range.

#     The usual reason: the scan straddled two layers and the Gaussian split the
#     difference. Restrict to one of them and re-fit.
#     """
#     r = raw_data.get("optimization_results", raw_data)
#     use_pos = bool(r.get("use_position_feedback", False))
#     x = np.asarray(r["positions_um" if use_pos else "voltages"], dtype=float)
#     y = np.asarray(r["counts"], dtype=float)
#     e = np.asarray(r.get("brightness_ste_v", np.full(y.shape, np.nan)),
#                    dtype=float)
#     if x_range is not None:
#         m = (x >= x_range[0]) & (x <= x_range[1])
#         x, y, e = x[m], y[m], e[m]
#     fit, why = fit_gaussian(x, y, e)
#     if fit is None:
#         print(f"fit failed: {why}")
#     return fit


# if __name__ == "__main__":
#     """Example usage for testing"""
#     from utils.constants import CoordsKey, NVSig, VirtualLaserKey

#     nv_sig = NVSig(
#         name="test_z_optimize_PI_pd",
#         coords={CoordsKey.SAMPLE: [0.0, 0.0], CoordsKey.PIXEL: [0.0, 0.0],
#                 CoordsKey.Z: 4.0},
#         pulse_durations={VirtualLaserKey.IMAGING: int(10e6)},   # 10 ms
#     )

#     # Look at one burst before scanning anything.
#     check_pd_readout(nv_sig)

#     results = optimize_z_PI_pd(
#         nv_sig,
#         voltage_start=3.90,
#         voltage_end=4.10,
#         step_size=0.01,
#         num_averages=3,
#     )













# -*- coding: utf-8 -*-
"""
Z-axis optimization for the PI E-709 piezo with ANALOG photodiode readout via
a Keithley DAQ6510 in DIGITIZE mode.

PD/DAQ counterpart of optimize_z_PI.py.  Scans the piezo through a voltage
range, measures the PD brightness at each z, finds the brightest point, and
moves there -- i.e. finds the layer of the diamond with the most NVs.

PEAK FINDING: the Gaussian fit is commented out (see the block above
find_max). The peak is now simply the largest measured point. This is the
right default when the z profile is not one clean peak -- two layers, an
asymmetric tail, or a plateau -- where a Gaussian would report a centre with
nothing at it. The cost is resolution: an argmax cannot do better than half a
scan step, and one noisy point can win, which find_max flags as `is_spike`.

The returned dict keeps optimize_z_PI.py's keys, so do_optimize_z_PI-style
wrappers and any saved-file loaders carry over.  `counts` and `opti_counts`
now hold VOLTS ABOVE DARK rather than photon counts.


HOW THIS DIFFERS FROM THE APD VERSION
-------------------------------------
1.  BRIGHTNESS IS A LEVEL, NOT A COUNT.  An APD accumulates photons, so counts
    scale with readout_ns and the natural knob for SNR is a longer gate.  A
    photodiode reports a voltage proportional to instantaneous photocurrent,
    so the MEASURED NUMBER DOES NOT GROW WITH readout_ns -- only its noise
    falls, as more samples are averaged.  Lengthening the readout still helps,
    it just helps differently, and doubling it does not double the signal.

2.  EVERY POINT CARRIES ITS OWN DARK LEVEL.  The sequence pulses the laser and
    the DAQ burst straddles the pulse, so one capture holds

        [guard][   dark   ][settle][   lit   ][settle][  tail  ]

    and brightness = mean(lit) - mean(dark).  A photodiode sees dark current,
    room light and the amplifier's own offset; without subtracting them the
    number is an unknown pedestal plus the fluorescence.

    For a z-scan a constant pedestal is not fatal -- it raises every point by
    the same amount, so it cannot change which point is largest -- but a
    pedestal that DRIFTS during the scan is indistinguishable from a change in
    brightness, and that is what the per-point baseline removes. Note the
    argmax is MORE exposed to drift than a fit was: a fit uses the whole curve
    and averages some of it away, an argmax trusts one point.

3.  THE SAMPLE RATE IS LOW.  The singlet scan runs at 1 MS/s because it must
    resolve a 1 us flash.  Here the readout is milliseconds and only its mean
    matters, so 20 kS/s (50 us aperture) measures the same level with 50x
    fewer samples to transfer and less noise per sample.

4.  RANGE MUST BE CHOSEN, NOT AUTORANGED.  There is no autorange in digitize
    mode: too small and you clip silently, too large and you throw away
    resolution (the digitizer is 16-bit, so the LSB is ~3 uV on the 0.1 V
    range and ~300 uV on the 10 V range).  vrange="auto" takes one priming
    capture and picks the smallest range with headroom.

    If your PD sits on a large DC pedestal -- say 2 V dark -- the range is
    forced up by the pedestal rather than by the signal, and you measure a
    300 mV fluorescence step with a 300 uV LSB.  Nulling that offset in the
    transimpedance stage is worth about an order of magnitude here and no
    amount of software can recover it.

5.  NO TAGGER ANYWHERE.  tb.get_server_counter() is the Swabian tagger, which
    cannot digitize.  This uses utils.pd_daq_counter.PDDaqDigitizer, the same
    client the singlet scan uses -- NOT PDDaqCounter, which hardcodes two
    gates and runs in DC-volts mode at NPLC 1.

BEFORE THE FIRST SCAN
---------------------
  * check_pd_readout(nv_sig)      one capture, plots the burst with its
                                  windows on it.  Confirms the trigger arrives
                                  at all, which way up the diode is, and that
                                  the lit window sits on the pulse.
  * measure_pd_bandwidth()        the amplifier's 10-90% rise time.  settle_ns
                                  must exceed it or the lit window starts
                                  before the response has risen.

@author: derived from the APD version by chemistatcode
"""

import contextlib
import io
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit  # noqa: F401  (used by the commented-out fit)

from utils import common
from utils import data_manager as dm
from utils import kplotlib as kpl
from utils import positioning as pos
from utils import tool_belt as tb
from utils.constants import CoordsKey, NVSig, VirtualLaserKey

SEQ_NAME = "simple_readout_pd.py"

# Mirrors RETURN_SCALARS in simple_readout_pd.py.  Timing is READ FROM THE
# SEQUENCE, never re-derived here: the routine and the sequence run in
# different processes and read the config at different times, so anything
# recomputed locally can silently disagree with what the hardware plays.
RETURN_SCALARS = (
    "period_ns", "front_ns", "delay_ns", "readout_ns", "pre_ns", "post_ns",
    "settle_ns", "srate", "sample_ns", "burst_samples", "trig_guard_samples",
    "n_pre", "n_readout", "n_post", "n_settle",
    "trig_start_ns", "readout_start_ns",
)

# The DAQ6510 snaps UP to one of these; there is nothing in between.
LEGAL_VRANGES = (0.1, 1.0, 10.0, 100.0, 1000.0)

# E-709 travel per volt, used only to label the axis and convert the fitted
# centre.  Measure it once and put the real number here.
UM_PER_VOLT = 6.0
V_AT_ZERO_UM = 1.0


# ======================================================================
# DAQ ADAPTER
# ======================================================================


def get_digitizer(vrange=1.0, srate=20_000, aperture_us=0.0, offset_v=0.0,
                  pd_sign=1.0, timeout_s=60.0, edge="RIS"):
    """Configure the shared PDDaqDigitizer singleton.

    offset_v and pd_sign are left at raw-volts defaults so this routine's own
    sign detection and in-burst baseline see unmodified data.

    NOTE this is a SINGLETON shared with the singlet scan and every other PD
    routine, so a call that omits vrange or srate silently reconfigures it for
    everyone.  Pass them explicitly.
    """
    from utils.pd_daq_counter import get_pd_digitizer

    return get_pd_digitizer(
        srate=int(srate),
        aperture_us=float(aperture_us),
        vrange=float(vrange),
        edge=str(edge),
        timeout_s=float(timeout_s),
        offset_v=float(offset_v),
        pd_sign=float(pd_sign),
    )


@contextlib.contextmanager
def _quiet(enabled=True):
    """Swallow stdout.

    PDDaqDigitizer.arm() prints a line per arm, which is fine for a 55-point
    spectrum and unreadable for an 800-step z-scan.  Wraps ONLY the arm call --
    read_traces()'s short-capture and clipping warnings must still get through.
    """
    if not enabled:
        yield
        return
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield


# ======================================================================
# TIMING -- taken from the SEQUENCE's return
# ======================================================================


def build_seq_args(delay_ns, readout_ns, readout_vkey, srate=20_000,
                   pre_ns=2_000_000, post_ns=2_000_000, settle_ns=500_000):
    """The ONE place a sequence arg list is built.

    The sequence reads its optional args by position, so a caller that builds
    a short list silently gets defaults for everything past its end.  Every
    call site goes through here, so a new arg can only be forgotten once.

    Pass the enum NAME, not the enum object: LabRAD flattens a VirtualLaserKey
    to its lowercase value on the way to the pulse gen server, and the
    sequence's lookup is name-first.
    """
    name = readout_vkey.name if hasattr(readout_vkey, "name") else str(readout_vkey)
    return [int(delay_ns), int(readout_ns), name,
            int(srate), int(pre_ns), int(post_ns), int(settle_ns)]


def plan_from_seq_ret(ret):
    """Build the timing plan from what the sequence says it is doing."""
    if ret is None:
        raise RuntimeError(f"{SEQ_NAME} returned no timing breakdown")
    vals = [int(v) for v in list(ret)]
    if len(vals) != len(RETURN_SCALARS):
        raise RuntimeError(
            f"{SEQ_NAME} returned {len(vals)} values, expected "
            f"{len(RETURN_SCALARS)}. The sequence file is a different "
            f"revision -- copy the matching one over it.")
    return dict(zip(RETURN_SCALARS, vals))


def windows_from_plan(plan, window_override=None):
    """Index bounds of the three burst windows, half-open [start, stop).

    Unlike the singlet scan there is no search for the response here, and
    deliberately so: that routine has to FIND a 1 us flash smeared by the
    amplifier and shifted by an unmeasured trigger latency.  Here the readout
    is milliseconds across hundreds of samples and the trigger latency is a
    fraction of one sample, so the nominal indices are right and a search
    would only let the window chase the signal.
    """
    burst = int(plan["burst_samples"])
    guard = int(plan["trig_guard_samples"])
    n_pre = int(plan["n_pre"])
    n_read = int(plan["n_readout"])
    n_set = int(plan["n_settle"])

    dark = (guard, max(n_pre, guard + 1))
    lit = (min(n_pre + n_set, burst - 1), min(n_pre + n_read, burst))
    tail_start = min(n_pre + n_read + n_set, burst)
    tail = (tail_start, burst)

    out = {"dark": dark, "lit": lit, "tail": tail}
    if window_override:
        out.update({k: tuple(v) for k, v in window_override.items()})
    return out


def describe_windows(plan, windows):
    s = plan["sample_ns"] * 1e-3      # us per sample
    parts = []
    for k in ("dark", "lit", "tail"):
        a, b = windows[k]
        parts.append(f"{k} [{a}:{b}] ({b - a} samples, {(b - a) * s:.0f} us)")
    return (f"burst {plan['burst_samples']} samples @ {plan['sample_ns']} "
            f"ns | " + " | ".join(parts))


# ======================================================================
# ACQUISITION
# ======================================================================


def _capture(dig, pulse_gen, plan, num_averages, retries=1, quiet=True):
    """Arm, run the streamer, return raw traces (num_averages, burst) or None.

    arm() returns only once the trigger model is verifiably out of IDLE, so the
    streamer can start immediately -- no sleep, no lost opening edge.

    stream_start is given EXACTLY num_averages periods, deliberately not
    padded: the streamer then emits exactly that many edges, so any missed edge
    shortens the capture and read_traces() rejects it instead of silently
    handing back a short average.
    """
    burst = int(plan["burst_samples"])
    n = int(num_averages)
    dig.timeout_s = float(max(10.0, 4.0 * n * plan["period_ns"] * 1e-9))

    for attempt in range(int(retries) + 1):
        with _quiet(quiet):
            dig.arm(num_triggers=n, samples_per_trigger=burst)
        pulse_gen.stream_start(n)
        traces = dig.read_traces()
        if traces is not None and traces.shape == (n, burst):
            return traces
        if attempt < retries:
            print(f"    capture failed, retrying ({attempt + 1}/{retries})")
    return None


def reduce_burst(traces, windows, pd_sign=1, baseline_mode="pre"):
    """(n, burst) raw volts -> per-repetition brightness and window levels.

    Returns a dict.  `brightness` is one number per repetition, so its scatter
    is a real per-repetition error bar rather than an assumption.
    """
    t = np.asarray(traces, dtype=float) * float(pd_sign)
    d0, d1 = windows["dark"]
    l0, l1 = windows["lit"]
    t0, t1 = windows["tail"]

    dark = t[:, d0:d1].mean(axis=1)
    lit = t[:, l0:l1].mean(axis=1)
    tail = (t[:, t0:t1].mean(axis=1) if t1 > t0
            else np.full(t.shape[0], np.nan))

    if baseline_mode == "none":
        ref = np.zeros_like(lit)
    elif baseline_mode == "tail":
        ref = tail
    elif baseline_mode == "both":
        ref = np.nanmean(np.stack([dark, tail]), axis=0)
    else:                                   # "pre", the default
        ref = dark

    bright = lit - ref
    n = bright.size
    return {
        "brightness": bright,
        "mean": float(np.nanmean(bright)),
        "std": float(np.nanstd(bright, ddof=1)) if n > 1 else 0.0,
        "ste": (float(np.nanstd(bright, ddof=1) / np.sqrt(n))
                if n > 1 else np.nan),
        "dark_v": float(np.nanmean(dark)),
        "lit_v": float(np.nanmean(lit)),
        "tail_v": float(np.nanmean(tail)),
        "burst_avg": t.mean(axis=0),
        "n": int(n),
    }


def _pick_vrange(max_abs_v, headroom=1.15):
    """Smallest legal range that holds max_abs_v with headroom.

    The asymmetry is deliberate. Under-ranging CLIPS, and a clipped burst still
    averages to a plausible number; over-ranging only costs resolution, and
    costs it visibly. So the headroom protects against the priming position
    being dimmer than the brightest layer in the scan -- but it is kept modest,
    because each step up the range ladder is a factor of ten in LSB.
    """
    want = float(max_abs_v) * float(headroom)
    for r in LEGAL_VRANGES:
        if want <= r:
            return r
    return LEGAL_VRANGES[-1]


def _prime(dig, pulse_gen, plan, windows, num_averages, vrange, pd_sign,
           baseline_mode, verbose=True):
    """One capture to fix the range and the diode's polarity.

    Both are then FROZEN for the whole scan.  Re-deriving the sign per point
    would let a noisy dark point flip it; re-deriving the range would change
    the LSB partway through and put a step in the curve.
    """
    auto = isinstance(vrange, str)
    if auto:
        # Range is set by the ABSOLUTE level, pedestal included, so probe from
        # the top. Resolution does not matter for this measurement -- only
        # "does it fit".
        dig.vrange = 10.0
        traces = _capture(dig, pulse_gen, plan, max(2, int(num_averages)))
        if traces is None:
            raise RuntimeError(_no_capture_message(plan))
        peak = float(np.nanmax(np.abs(traces)))
        span = float(np.nanmax(traces) - np.nanmin(traces))
        vrange = _pick_vrange(peak)
        dig.vrange = float(vrange)
        if verbose:
            print(f"  vrange auto: PD peaks at {peak:+.4f} V -> "
                  f"{vrange} V range "
                  f"(LSB ~{vrange / 32768 * 1e6:.1f} uV)")
            # The range is set by the absolute level. If the interesting part
            # of the trace is a small fraction of it, a DC pedestal is eating
            # the resolution and no software can get it back -- see note 4.
            if span > 0 and span < 0.05 * vrange:
                print(f"  NOTE: the whole lit-to-dark step is {span:.4f} V, "
                      f"only {100 * span / vrange:.1f}% of the {vrange} V "
                      f"range -- the range is being forced up by the PD's DC "
                      f"pedestal, not by the signal. Nulling that offset in "
                      f"the transimpedance stage would buy you roughly "
                      f"{vrange / _pick_vrange(span):.0f}x in resolution.")
    else:
        dig.vrange = float(vrange)

    traces = _capture(dig, pulse_gen, plan, max(2, int(num_averages)))
    if traces is None:
        raise RuntimeError(_no_capture_message(plan))

    if pd_sign is None:
        r = reduce_burst(traces, windows, 1, "pre")
        pd_sign = 1 if r["mean"] >= 0 else -1
        if verbose:
            print(f"  PD sign detected: {pd_sign:+d}  "
                  f"(lit {r['lit_v']:+.5f} V vs dark {r['dark_v']:+.5f} V)")

    res = reduce_burst(traces, windows, pd_sign, baseline_mode)
    if verbose:
        print(f"  priming brightness {res['mean']:+.6f} V  "
              f"(dark {res['dark_v']:+.5f}, lit {res['lit_v']:+.5f}, "
              f"tail {res['tail_v']:+.5f} V)")
        if res["mean"] <= 0:
            print("  WARNING: the lit window is not brighter than the dark "
                  "one. Either the laser is not firing, the piezo is far off "
                  "focus, or the windows are misplaced -- run "
                  "check_pd_readout() and look at the burst.")
        tail_gap = abs(res["tail_v"] - res["dark_v"])
        if res["mean"] > 0 and tail_gap > 0.25 * res["mean"]:
            print(f"  NOTE: the tail sits {tail_gap:.5f} V away from the dark "
                  f"window, {100 * tail_gap / res['mean']:.0f}% of the signal "
                  f"-- the amplifier has not settled by the end of the burst. "
                  f"Raise post_ns, or keep baseline_mode='pre'.")
    return float(vrange), int(pd_sign), res


def _no_capture_message(plan):
    return (
        "The priming capture returned nothing.\n"
        "  * no edges at all -> the DAQ trigger line is not reaching EXT TRIG "
        "IN. Check the sequence's do_daq_trigger wiring entry, and that the "
        "pulse is wide enough (this sequence uses 2 us; 100 ns is swallowed "
        "by the input filter).\n"
        "  * short capture -> edges are being dropped. At "
        f"{plan['period_ns'] * 1e-6:.2f} ms per period that should not "
        "happen; check the trigger edge setting is RIS.\n"
        "  * check the DAQ6510 FRONT/REAR button is on FRONT.")


# ======================================================================
# FIT
# ======================================================================


def gaussian_1d(x, amplitude, center, sigma, offset):
    """1D Gaussian.  Signature unchanged from the APD version."""
    return offset + amplitude * np.exp(-((x - center) ** 2) / (2 * sigma**2))


# ----------------------------------------------------------------------
# GAUSSIAN FIT -- COMMENTED OUT.
#
# Replaced by find_max() below, which just reports the largest measured
# point. Kept rather than deleted for two reasons: replot_from_loaded()
# still needs to redraw scans saved while the fit was live, and the fit is
# strictly more precise when the profile really is a single smooth peak --
# it uses every point to locate the centre instead of only the winning
# one. Uncomment this block and the call site in main() to get it back.
# ----------------------------------------------------------------------
# def fit_gaussian(x, y, yerr=None):
#     """Fit a Gaussian and say how well it went.
#
#     Two changes from the APD version, both forced by volts:
#
#       * the offset is no longer bounded below at zero. Counts cannot be
#         negative; a baseline-subtracted voltage can be, and pinning the offset
#         at 0 pulls the whole fit and biases the centre.
#       * points are weighted by their measured per-repetition scatter when it
#         is available, so a noisy point near the edge cannot drag the peak.
#     """
#     x = np.asarray(x, dtype=float)
#     y = np.asarray(y, dtype=float)
#     good = np.isfinite(x) & np.isfinite(y)
#     if int(good.sum()) < 5:
#         return None, f"only {int(good.sum())} usable points, need 5"
#
#     xg, yg = x[good], y[good]
#     order = np.argsort(xg)
#     xg, yg = xg[order], yg[order]
#
#     sig = None
#     if yerr is not None:
#         e = np.asarray(yerr, dtype=float)[good][order]
#         if np.all(np.isfinite(e)) and np.all(e > 0):
#             sig = e
#
#     span = float(xg[-1] - xg[0])
#     step = span / max(xg.size - 1, 1)
#     if span <= 0:
#         return None, "all points at the same position"
#
#     imax = int(np.argmax(yg))
#     lowest = np.sort(yg)[: max(3, yg.size // 5)]
#     offset0 = float(np.median(lowest))
#     amp0 = float(yg[imax] - offset0)
#     if not np.isfinite(amp0) or amp0 <= 0:
#         amp0 = float(np.ptp(yg)) or 1.0
#
#     p0 = [amp0, float(xg[imax]), max(span / 6.0, step), offset0]
#     lo = [0.0, float(xg[0]), 0.25 * step, -np.inf]
#     hi = [np.inf, float(xg[-1]), 2.0 * span, np.inf]
#     p0 = [float(min(max(v, l), h)) for v, l, h in zip(p0, lo, hi)]
#
#     try:
#         popt, pcov = curve_fit(gaussian_1d, xg, yg, p0=p0, bounds=(lo, hi),
#                                sigma=sig, absolute_sigma=False, maxfev=20000)
#     except Exception as exc:
#         return None, f"{type(exc).__name__}: {exc}"
#
#     perr = np.sqrt(np.diag(pcov)) if pcov is not None else np.full(4, np.nan)
#     resid = yg - gaussian_1d(xg, *popt)
#     ss_tot = float(np.sum((yg - yg.mean()) ** 2))
#     r2 = float(1.0 - np.sum(resid**2) / ss_tot) if ss_tot > 0 else np.nan
#
#     center = float(popt[1])
#     at_edge = (center - xg[0] < step) or (xg[-1] - center < step)
#
#     return {
#         "amplitude": float(popt[0]), "amplitude_err": float(perr[0]),
#         "center": center, "center_err": float(perr[1]),
#         "sigma": float(abs(popt[2])), "sigma_err": float(perr[2]),
#         "offset": float(popt[3]), "offset_err": float(perr[3]),
#         "fwhm": float(2.0 * np.sqrt(2.0 * np.log(2.0)) * abs(popt[2])),
#         "r_squared": r2,
#         "center_at_edge": bool(at_edge),
#         "n_points": int(xg.size),
#         "weighted": sig is not None,
#     }, None


def find_max(x, y, yerr=None):
    """Return the scanned position with the largest measured brightness.

    No model, no fitting -- just the winning data point. Use this when the z
    profile is not a clean single peak: two layers, an asymmetric tail, a
    plateau, or a range so wide that a Gaussian would split the difference
    between two maxima and hand back a position with nothing at it.

    The trade you are making, stated plainly: a fit uses EVERY point to locate
    the centre, so its noise averages down. An argmax uses ONE point, so it
    inherits that point's full noise and cannot resolve better than the scan
    step. Two consequences worth knowing about:

      * `center_err` is reported as half a step. That is a resolution limit,
        not a statistical error -- taking more averages per point will not
        improve it. Only a finer `step_size` will.
      * a single noisy point can win. `is_spike` flags it when the winner
        loses more than half the peak height in one step, which means the scan
        is either resolving nothing (noise) or badly under-sampling a real
        peak. Either way the reported position is not trustworthy.

    `fwhm` is measured off the data by interpolating the half-maximum
    crossings, so it is None unless the curve actually falls to half height on
    both sides of the peak.

    Returns (result_dict, None) or (None, reason) -- same shape as the fit it
    replaces, so the call site is a drop-in swap.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    if not np.any(good):
        return None, "no finite data points"

    # Sort so "neighbour" and "edge" mean what they say even if the caller
    # handed us an unsorted or partially-NaN scan.
    idx_good = np.flatnonzero(good)
    order = np.argsort(x[idx_good])
    idx_sorted = idx_good[order]
    xs, ys = x[idx_sorted], y[idx_sorted]
    n = xs.size

    k = int(np.argmax(ys))
    x_max, y_max = float(xs[k]), float(ys[k])
    index = int(idx_sorted[k])

    span = float(xs[-1] - xs[0]) if n > 1 else 0.0
    step = span / (n - 1) if n > 1 else 0.0

    y_err = np.nan
    if yerr is not None:
        e = np.asarray(yerr, dtype=float)
        if e.shape == np.asarray(y).shape and np.isfinite(e[index]):
            y_err = float(e[index])

    left = float(ys[k - 1]) if k > 0 else np.nan
    right = float(ys[k + 1]) if k < n - 1 else np.nan
    neighbour_best = np.nanmax([left, right]) if n > 1 else np.nan

    baseline = (float(np.median(np.sort(ys)[: max(3, n // 5)])) if n >= 5
                else float(np.nanmin(ys)))
    peak_height = y_max - baseline

    # Is the winner a real peak or one loud point?
    #
    # NOT a comparison against the statistical error: at a genuine, well
    # sampled peak the gap to the neighbour is set by the peak's CURVATURE,
    # which is far larger than the error on the mean, so that test flags every
    # real peak. The discriminator is what FRACTION of the peak height is lost
    # in a single step. A peak the scan resolves loses a few percent; a spike
    # loses nearly all of it. The noise check is only there so a flat, noisy
    # scan -- where the "peak" is one sigma of nothing -- is not flagged.
    if np.isfinite(y_err) and y_err > 0:
        noise = y_err
    elif n > 3:
        noise = float(np.nanstd(np.diff(ys)) / np.sqrt(2.0))
    else:
        noise = np.nan
    drop = y_max - neighbour_best
    significant = (not np.isfinite(noise)) or noise <= 0 or drop > 3.0 * noise
    is_spike = bool(
        np.isfinite(neighbour_best) and peak_height > 0
        and drop > 0.5 * peak_height and significant
    )

    at_edge = bool(k == 0 or k == n - 1)

    # Data-derived FWHM: walk out from the peak to the half-maximum crossings
    # and interpolate.
    fwhm = None
    if n >= 5 and peak_height > 0:
        half = baseline + 0.5 * peak_height

        def _cross(i0, direction):
            i = i0
            while 0 <= i + direction < n:
                j = i + direction
                if ys[j] <= half <= ys[i] and ys[i] != ys[j]:
                    f = (ys[i] - half) / (ys[i] - ys[j])
                    return float(xs[i] + f * (xs[j] - xs[i]))
                i = j
            return None

        lo = _cross(k, -1)
        hi = _cross(k, +1)
        if lo is not None and hi is not None:
            fwhm = float(abs(hi - lo))

    return {
        "center": x_max,
        "center_err": float(step / 2.0) if step else 0.0,
        "y_max": y_max,
        "y_max_err": y_err,
        "index": index,
        "baseline": baseline,
        "neighbours": (left, right),
        "is_spike": is_spike,
        "center_at_edge": at_edge,
        "fwhm": fwhm,
        "n_points": int(n),
        "method": "argmax",
    }, None


def _annotate_max(ax, x_max, y_max, lines, x_data=None, color="tab:green"):
    """Mark a peak: crosshairs, a ring, and a callout box in a top corner.

    The box is anchored to a CORNER in axes coordinates rather than offset
    from the point, because an offset box lands on the curve as soon as the
    peak is anywhere near the middle. Anchoring high also makes the leader
    line safe: the box sits above the peak, the peak is the highest point on
    the curve, so a straight line between the two stays above everything else
    and cannot cross the data.

    Returns the legend location the caller should use, so the legend and the
    callout do not fight over the same corner.
    """
    ax.axvline(x_max, color=color, linestyle="--", linewidth=1.2, alpha=0.7,
               zorder=1)
    ax.axhline(y_max, color=color, linestyle=":", linewidth=1.0, alpha=0.5,
               zorder=1)

    # Open ring around the winning point -- reads as "this one" without
    # hiding the marker underneath it.
    ax.plot([x_max], [y_max], marker="o", markersize=16,
            markerfacecolor="none", markeredgecolor=color,
            markeredgewidth=2.2, zorder=13, linestyle="none")

    # Corner away from the peak.
    peak_on_left = False
    if x_data is not None:
        xs = np.asarray(x_data, dtype=float)
        xs = xs[np.isfinite(xs)]
        if xs.size > 1:
            lo, hi = float(np.nanmin(xs)), float(np.nanmax(xs))
            if hi > lo:
                peak_on_left = ((x_max - lo) / (hi - lo)) < 0.35

    if peak_on_left:
        xytext, ha, legend_loc = (0.985, 0.97), "right", "center right"
    else:
        xytext, ha, legend_loc = (0.015, 0.97), "left", "upper right"

    ax.annotate(
        "\n".join(lines),
        xy=(x_max, y_max), xycoords="data",
        xytext=xytext, textcoords="axes fraction",
        ha=ha, va="top", fontsize=9, zorder=12,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white",
                  edgecolor=color, linewidth=1.3, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=color, linewidth=1.3,
                        shrinkA=6, shrinkB=11),
    )
    return legend_loc


# ======================================================================
# MAIN
# ======================================================================


def optimize_z_PI_pd(
    nv_sig: NVSig,
    voltage_start: float,
    voltage_end: float,
    step_size: float = 0.01,
    num_averages: int = 3,
    move_to_optimal: bool = True,
    save_data: bool = True,
    use_position_feedback: bool = False,
    # ---- PD / DAQ ----
    readout_ns=None,
    srate: int = 20_000,
    vrange="auto",
    pre_ns: int = 2_000_000,
    post_ns: int = 2_000_000,
    settle_ns: int = 500_000,
    baseline_mode: str = "pre",
    pd_sign=None,
    digitizer=None,
    window_override=None,
    settle_s: float = 0.02,
    retries: int = 1,
    save_bursts: bool = True,
    do_plot: bool = True,
) -> dict:
    """Optimize Z for the PI E-709 piezo, reading a photodiode via the DAQ6510.

    Same shape as optimize_z_PI(), same returned keys.  `counts` holds VOLTS
    ABOVE DARK, not photon counts.

    Parameters
    ----------
    voltage_start, voltage_end : float
        Scan range (V), each within [1.0, 9.0].
    step_size : float
        Voltage step (V).  Default 0.01 V.
    num_averages : int
        Readouts averaged at each z.  Each one is a separate trigger edge and
        a separate burst, so their scatter is a real error bar -- with
        num_averages=1 there is none and the fit runs unweighted.
    readout_ns : int, optional
        Laser-on time per readout.  Defaults to the IMAGING pulse duration
        from nv_sig / the virtual laser dict, as in the APD version.  With a
        PD this sets the NOISE rather than the signal; see note 1 in the
        module docstring.
    srate : int
        DAQ digitize rate, S/s.  Must divide 1e9 exactly.  20 kS/s is a
        deliberate choice, not a leftover -- see note 3.
    vrange : float or "auto"
        Digitize range.  "auto" takes one priming capture and picks the
        smallest legal range with headroom.  There is NO autorange in digitize
        mode, so this has to be right.
    pre_ns, post_ns : int
        Dark capture before and after the laser pulse.  pre_ns is the baseline.
    settle_ns : int
        Skipped at the start of the lit window and of the tail, to step over
        the amplifier's rise.  Must exceed the 10-90% rise time --
        measure_pd_bandwidth() measures it.
    baseline_mode : str
        'pre' (default; the dark window before the pulse), 'tail' (after it,
        valid only once the amp is confirmed to settle inside post_ns), 'both'
        (their mean, which also cancels a linear drift across the burst), or
        'none'.
    pd_sign : int, optional
        +1 or -1.  Detected once on the priming capture when left as None, and
        then frozen.
    settle_s : float
        Piezo settling time after each move.  Default 0.02 s, as before.

    Returns
    -------
    dict with the APD version's keys plus PD-specific ones.  See the module
    docstring.
    """
    ### Validate inputs -- unchanged from the APD version
    if not (1.0 <= voltage_start <= 9.0):
        raise ValueError(f"voltage_start must be in range [1.0, 9.0], got {voltage_start}")
    if not (1.0 <= voltage_end <= 9.0):
        raise ValueError(f"voltage_end must be in range [1.0, 9.0], got {voltage_end}")
    if voltage_start >= voltage_end:
        raise ValueError(f"voltage_start ({voltage_start}) must be less than voltage_end ({voltage_end})")
    if step_size <= 0:
        raise ValueError(f"step_size must be positive, got {step_size}")
    if baseline_mode not in ("pre", "tail", "both", "none"):
        raise ValueError(f"baseline_mode must be pre|tail|both|none, got {baseline_mode!r}")

    ### Setup
    config = common.get_config_dict()

    piezo_server = pos.get_positioner_server(CoordsKey.Z)
    pulse_gen = tb.get_server_pulse_streamer()
    # NOT tb.get_server_counter() -- that is the Swabian tagger, which cannot
    # digitize. See note 5.
    dig = digitizer or get_digitizer(
        vrange=(1.0 if isinstance(vrange, str) else float(vrange)), srate=srate)

    voltages = np.arange(voltage_start, voltage_end + step_size / 2, step_size)
    num_steps = len(voltages)

    initial_voltage = piezo_server.read_z()

    laser_dict = tb.get_virtual_laser_dict(VirtualLaserKey.IMAGING)
    if readout_ns is None:
        readout_ns = int(nv_sig.pulse_durations.get(
            VirtualLaserKey.IMAGING, int(laser_dict["duration"])))
    readout_ns = int(readout_ns)
    laser_name = laser_dict["physical_name"]

    positioner_dict = config["Positioning"]["Positioners"][CoordsKey.Z]
    delay_ns = int(positioner_dict.get("delay", 0))

    ### Load the sequence and take the timing from what it says it is playing
    seq_args = build_seq_args(delay_ns, readout_ns, VirtualLaserKey.IMAGING,
                              srate, pre_ns, post_ns, settle_ns)
    seq_args_string = tb.encode_seq_args(seq_args)

    tb.reset_cfm()
    ret = pulse_gen.stream_load(SEQ_NAME, seq_args_string)
    plan = plan_from_seq_ret(ret)
    windows = windows_from_plan(plan, window_override)

    period_s = plan["period_ns"] * 1e-9
    per_point_s = num_averages * period_s
    samples_per_point = num_averages * plan["burst_samples"]

    print(f"\nPI E-709 Z Optimization  (photodiode + DAQ6510)")
    print(f"=" * 60)
    print(f"Initial voltage: {initial_voltage:.3f} V")
    print(f"Scan range: {voltage_start:.3f} V to {voltage_end:.3f} V")
    print(f"Step size: {step_size:.4f} V ({step_size * 1000:.1f} mV)")
    print(f"Number of steps: {num_steps}")
    print(f"Averages per point: {num_averages}")
    print(f"seq file  = {SEQ_NAME}")
    print(f"seq args  = {seq_args}")
    print(f"laser     = {laser_name}, readout {readout_ns / 1e6:.2f} ms")
    print(f"period    = {plan['period_ns'] * 1e-6:.3f} ms, "
          f"{srate} S/s ({plan['sample_ns']} ns/sample)")
    print(f"windows   = {describe_windows(plan, windows)}")
    print(f"baseline  = {baseline_mode}")
    print(f"budget    = {per_point_s:.3f} s and {samples_per_point} samples "
          f"per point, {num_steps * per_point_s:.1f} s of acquisition total "
          f"(plus transfer and {settle_s * num_steps:.1f} s of settling)")
    print(f"=" * 60 + "\n")

    if samples_per_point > 200_000:
        print(f"NOTE: {samples_per_point:,} samples per point. Lower srate or "
              f"trim pre/post -- the transfer will dominate the scan.")

    ### Figure
    if do_plot:
        kpl.init_kplotlib()
        fig, (ax, ax_burst) = plt.subplots(2, 1, figsize=(10, 9))
        ax.set_xlabel("Position (µm)" if use_position_feedback else "Voltage (V)")
        ax.set_ylabel("PD brightness above dark (V)")
        ax.set_title(f"PI E-709 Z Optimization (PD+DAQ) - {laser_name}, "
                     f"{readout_ns / 1e6:.1f} ms")
        ax.grid(True, alpha=0.3)
        (line,) = ax.plot([], [], "b.-", markersize=8, linewidth=1)
        # Best-so-far ring, updated every point. Lets you see the peak being
        # found while the scan runs, and whether it is still wandering.
        (best_line,) = ax.plot([], [], marker="o", markersize=14,
                               markerfacecolor="none",
                               markeredgecolor="tab:green",
                               markeredgewidth=2.0, linestyle="none",
                               zorder=11, label="brightest so far")
        ax.legend(loc="upper right", fontsize=8)

        # The essential diagnostic: were the right samples read?
        ax_burst.set_xlabel(f"Sample within burst "
                            f"({plan['sample_ns'] * 1e-3:.0f} µs each, "
                            f"from the trigger edge)")
        ax_burst.set_ylabel("PD (V)")
        ax_burst.grid(True, alpha=0.3)
        (burst_line,) = ax_burst.plot([], [], drawstyle="steps-mid", lw=1.0,
                                      color="k")
        for key, col, lbl in (("dark", "tab:gray", "dark (baseline)"),
                              ("lit", "tab:green", "lit"),
                              ("tail", "tab:orange", "tail")):
            a, b = windows[key]
            if b > a:
                ax_burst.axvspan(a - 0.5, b - 0.5, color=col, alpha=0.15,
                                 label=lbl)
        ax_burst.legend(fontsize=8, loc="upper right")
        plt.ion()
        plt.tight_layout()
        plt.pause(0.1)
    else:
        fig = ax = ax_burst = line = burst_line = best_line = None

    ### Hardware setup
    tb.init_safe_stop()

    # The DAQ's relative timestamps DOUBLE the transfer (fetch pulls READ,REL)
    # and nothing here uses them -- the singlet scan needs them to verify gate
    # phase, but this sequence has one gate. Restored in `finally`, because the
    # digitizer is a module-level singleton and leaving it off would silently
    # disable the dropped-edge check for anything run later in this session.
    _rel_was = getattr(dig, "want_rel", None)
    if _rel_was is not None:
        dig.want_rel = False

    positions_um = []
    brightness = []
    brightness_ste = []
    brightness_std = []
    dark_levels = []
    lit_levels = []
    tail_levels = []
    burst_avgs = []
    n_ok = 0
    n_failed = 0

    try:
        # Prime where there is most likely to be signal: the current position
        # if it is inside the scan, otherwise the middle of it.
        prime_v = (float(initial_voltage)
                   if voltage_start <= initial_voltage <= voltage_end
                   else 0.5 * (voltage_start + voltage_end))
        print(f"Priming at {prime_v:.3f} V...")
        piezo_server.write_z(prime_v)
        time.sleep(max(settle_s, 0.05))
        vrange, pd_sign, prime_res = _prime(
            dig, pulse_gen, plan, windows, num_averages, vrange, pd_sign,
            baseline_mode)
        pulse_gen.stream_load(SEQ_NAME, seq_args_string)

        print(f"\nScanning {num_steps} positions...")
        for i, voltage in enumerate(voltages):
            if tb.safe_stop():
                print("\n[STOPPED] User interrupt")
                break

            piezo_server.write_z(voltage)
            time.sleep(settle_s)

            if use_position_feedback:
                try:
                    position_um = piezo_server.get_z_position()
                except Exception as e:
                    position_um = (voltage - V_AT_ZERO_UM) * UM_PER_VOLT
                    if i == 0:
                        print(f"[Warning] qPOS() failed: {e}")
                        print("Falling back to voltage-based position estimate")
                        use_position_feedback = False
            else:
                position_um = (voltage - V_AT_ZERO_UM) * UM_PER_VOLT
            positions_um.append(position_um)

            traces = _capture(dig, pulse_gen, plan, num_averages, retries)
            if traces is None:
                n_failed += 1
                print(f"  Step {i+1}/{num_steps}: V={voltage:.3f} -- capture "
                      f"failed, point recorded as NaN")
                brightness.append(np.nan)
                brightness_ste.append(np.nan)
                brightness_std.append(np.nan)
                dark_levels.append(np.nan)
                lit_levels.append(np.nan)
                tail_levels.append(np.nan)
                burst_avgs.append(np.full(plan["burst_samples"], np.nan))
            else:
                r = reduce_burst(traces, windows, pd_sign, baseline_mode)
                n_ok += 1
                brightness.append(r["mean"])
                brightness_ste.append(r["ste"])
                brightness_std.append(r["std"])
                dark_levels.append(r["dark_v"])
                lit_levels.append(r["lit_v"])
                tail_levels.append(r["tail_v"])
                burst_avgs.append(r["burst_avg"])

            if do_plot:
                x_live = (np.asarray(positions_um) if use_position_feedback
                          else voltages[: len(brightness)])
                line.set_data(x_live, brightness)
                b = np.asarray(brightness, dtype=float)
                if np.any(np.isfinite(b)):
                    j = int(np.nanargmax(b))
                    best_line.set_data([np.asarray(x_live)[j]], [b[j]])
                ax.relim()
                ax.autoscale_view()
                if traces is not None:
                    burst_line.set_data(np.arange(plan["burst_samples"]),
                                        burst_avgs[-1])
                    ax_burst.relim()
                    ax_burst.autoscale_view()
                plt.pause(0.01)

            if (i + 1) % 5 == 0 or i == 0:
                print(f"  Step {i+1}/{num_steps}: V={voltage:.3f}, "
                      f"Pos={position_um:.2f} µm, "
                      f"brightness={brightness[-1]:+.6f} V "
                      f"(dark {dark_levels[-1]:+.5f} V)")

    finally:
        try:
            dig.abort()
        except Exception:
            pass
        if _rel_was is not None:
            dig.want_rel = _rel_was
        tb.reset_cfm()
        tb.reset_safe_stop()

    print(f"\nCollected {len(brightness)} data points "
          f"({n_ok} good, {n_failed} failed)")

    ### Arrays
    positions = np.array(positions_um, dtype=float)
    counts = np.array(brightness, dtype=float)          # volts above dark
    counts_ste = np.array(brightness_ste, dtype=float)
    counts_std = np.array(brightness_std, dtype=float)
    voltages_scanned = voltages[: len(counts)]          # in case of early stop
    burst_avgs = np.array(burst_avgs, dtype=float)

    if use_position_feedback:
        x_data, x_label = positions, "µm"
    else:
        x_data, x_label = voltages_scanned, "V"

    # A burst per point is what lets you re-window the scan offline, but at
    # 800 steps x 280 samples it also bloats the saved file. Kept unless it
    # gets unreasonable, in which case only the mean shape survives.
    keep_bursts = bool(save_bursts) and burst_avgs.size <= 400_000
    if save_bursts and not keep_bursts:
        print(f"NOTE: {burst_avgs.size:,} burst samples would be saved; "
              f"keeping only the mean shape. Pass save_bursts=False to "
              f"silence this.")
    if burst_avgs.size and np.any(np.isfinite(burst_avgs)):
        mean_burst = np.nanmean(
            burst_avgs[np.any(np.isfinite(burst_avgs), axis=1)], axis=0)
    else:
        mean_burst = np.full(plan["burst_samples"], np.nan)

    ### Peak: largest measured point (Gaussian fit is commented out above)
    opti_voltage = None
    opti_position = None
    fit_params = None
    fit_success = False

    # Key names kept as fit_* so everything downstream -- the results dict, the
    # saved file, replot_from_loaded() -- keeps working unchanged.
    fit, why = find_max(x_data, counts,
                        counts_ste if num_averages > 1 else None)
    if fit is not None:
        opti_center = fit["center"]
        fit_params = {
            "center": fit["center"],
            "center_err": fit["center_err"],
            "y_max": fit["y_max"],
            "y_max_err": fit["y_max_err"],
            "baseline": fit["baseline"],
            "amplitude": fit["y_max"] - fit["baseline"],
            "fwhm": fit["fwhm"],
            "index": fit["index"],
            "is_spike": fit["is_spike"],
            "center_at_edge": fit["center_at_edge"],
            "n_points": fit["n_points"],
            "method": fit["method"],
        }
        fit_success = True

        if use_position_feedback:
            opti_position = opti_center
            opti_voltage = V_AT_ZERO_UM + (opti_position / UM_PER_VOLT)
            opti_voltage = max(1.0, min(9.0, opti_voltage))
        else:
            opti_voltage = max(1.0, min(9.0, opti_center))
            opti_position = (opti_voltage - V_AT_ZERO_UM) * UM_PER_VOLT

        fwhm_um = None
        if fit["fwhm"] is not None:
            fwhm_um = (fit["fwhm"] if use_position_feedback
                       else fit["fwhm"] * UM_PER_VOLT)

        print(f"\nBrightest point found:")
        print(f"  Optimal voltage: {opti_voltage:.4f} V "
              f"(+/- {fit['center_err']:.4f} {x_label}, half a scan step)")
        if use_position_feedback:
            print(f"  Optimal position: {opti_position:.2f} µm")
        print(f"  Brightness there: {fit['y_max']:+.6f} V above dark"
              + (f" +/- {fit['y_max_err']:.6f}"
                 if np.isfinite(fit["y_max_err"]) else ""))
        print(f"  Above scan baseline by: "
              f"{fit['y_max'] - fit['baseline']:+.6f} V")
        if fwhm_um is not None:
            print(f"  Layer FWHM (from the data): {fwhm_um:.2f} µm")
        else:
            print("  Layer FWHM: not measurable -- the curve does not fall to "
                  "half height on both sides of the peak")
        if fit["is_spike"]:
            l, r = fit["neighbours"]
            print(f"  WARNING: the winning point loses more than half its "
                  f"height in one step (neighbours {l:+.6f}, {r:+.6f} V "
                  f"against {fit['y_max']:+.6f} V). Either it is one noisy "
                  f"point, or step_size is too coarse to resolve the layer. "
                  f"Re-scan finer, or raise num_averages, before trusting it.")
        if fit["center_at_edge"]:
            print("  WARNING: the brightest point is at the edge of the scan, "
                  "so the real peak is probably OUTSIDE the range. Re-scan "
                  "centred on it.")
    else:
        print(f"\nCould not locate a maximum: {why}")

    ### Move to optimal
    opti_counts = None
    opti_res = None
    if opti_voltage is not None and move_to_optimal:
        print(f"\nMoving to optimal voltage: {opti_voltage:.4f} V")
        piezo_server.write_z(opti_voltage)
        time.sleep(max(settle_s, 0.05))
        # reset_cfm() has run in the finally block above, so reload rather than
        # assume the streamer still holds the sequence.
        pulse_gen.stream_load(SEQ_NAME, seq_args_string)
        if _rel_was is not None:
            dig.want_rel = False
        traces = _capture(dig, pulse_gen, plan, max(5, num_averages), retries)
        if traces is not None:
            opti_res = reduce_burst(traces, windows, pd_sign, baseline_mode)
            opti_counts = opti_res["mean"]
            print(f"  Brightness at optimal: {opti_counts:+.6f} V "
                  f"+/- {opti_res['ste']:.6f}")
        else:
            print("  Verification capture failed")
        try:
            dig.abort()
        except Exception:
            pass
        if _rel_was is not None:
            dig.want_rel = _rel_was
        tb.reset_cfm()

    ### Final figure
    if do_plot:
        ax.clear()
        ax.errorbar(x_data, counts, yerr=counts_ste, fmt="-", color="tab:blue",
                    marker="o", markersize=4, linewidth=1, capsize=3,
                    elinewidth=0.9, label="measured", zorder=5)
        legend_loc = "upper right"
        if fit_success:
            unit = "µm" if use_position_feedback else "V"
            callout = [f"max at {fit['center']:.4f} {unit}"]
            if not use_position_feedback:
                callout.append(f"{opti_position:.2f} µm")
            callout.append(f"{fit['y_max']:+.6f} V above dark")
            if fit["fwhm"] is not None:
                fw = (fit["fwhm"] if use_position_feedback
                      else fit["fwhm"] * UM_PER_VOLT)
                callout.append(f"FWHM {fw:.2f} µm")
            legend_loc = _annotate_max(ax, fit["center"], fit["y_max"],
                                       callout, x_data=x_data)
            # An invisible proxy so the crosshairs get a legend entry too.
            ax.plot([], [], color="tab:green", linestyle="--", linewidth=1.2,
                    label=f"brightest: {fit['center']:.4f} {unit}")
        if opti_counts is not None:
            plot_x = opti_position if use_position_feedback else opti_voltage
            ax.plot(plot_x, opti_counts, "*", color="tab:red", markersize=14,
                    zorder=10, linestyle="none",
                    label=f"re-measured here: {opti_counts:+.5f} V")
        ax.set_xlabel("Position (µm)" if use_position_feedback else "Voltage (V)")
        ax.set_ylabel("PD brightness above dark (V)")
        ax.set_title(f"PI E-709 Z Optimization (PD+DAQ) - {laser_name}, "
                     f"{readout_ns / 1e6:.1f} ms")
        ax.grid(True, alpha=0.3)
        ax.margins(y=0.20)          # headroom so the callout box has somewhere to sit
        ax.legend(loc=legend_loc, fontsize=8, framealpha=0.9)

        if opti_res is not None:
            burst_line.set_data(np.arange(plan["burst_samples"]),
                                opti_res["burst_avg"])
            ax_burst.set_title("Burst at the optimum -- check the bands sit "
                               "on the pulse", fontsize=10)
            ax_burst.relim()
            ax_burst.autoscale_view()
        plt.tight_layout()
        plt.pause(0.1)
        plt.ioff()

    ### Results -- APD keys preserved, PD keys added
    results = {
        "opti_voltage": float(opti_voltage) if opti_voltage is not None else None,
        "opti_position_um": float(opti_position) if opti_position is not None else None,
        "opti_counts": float(opti_counts) if opti_counts is not None else None,
        "voltages": voltages_scanned.tolist(),
        "positions_um": positions.tolist(),
        "counts": counts.tolist(),
        "fit_params": fit_params,
        "fit_success": fit_success,
        "initial_voltage": float(initial_voltage),
        "use_position_feedback": use_position_feedback,
        "scan_params": {
            "voltage_start": voltage_start,
            "voltage_end": voltage_end,
            "step_size": step_size,
            "num_steps": num_steps,
            "num_averages": num_averages,
        },
        # ---- PD / DAQ additions ----
        "readout_units": "volts_above_dark",
        "detector": "photodiode + Keithley DAQ6510 digitize",
        "brightness_v": counts.tolist(),
        "brightness_ste_v": counts_ste.tolist(),
        "brightness_std_v": counts_std.tolist(),
        "dark_v": np.asarray(dark_levels, dtype=float).tolist(),
        "lit_v": np.asarray(lit_levels, dtype=float).tolist(),
        "tail_v": np.asarray(tail_levels, dtype=float).tolist(),
        "burst_avg_v": (burst_avgs.tolist() if keep_bursts
                        else mean_burst.tolist()),
        "burst_avg_is_per_point": bool(keep_bursts),
        "burst_at_optimum_v": (opti_res["burst_avg"].tolist()
                               if opti_res is not None else None),
        "windows": {k: list(v) for k, v in windows.items()},
        "plan": {k: int(v) for k, v in plan.items()},
        "baseline_mode": baseline_mode,
        "pd_sign": int(pd_sign),
        "vrange": float(vrange),
        "srate": int(srate),
        "readout_ns": int(readout_ns),
        "n_points_ok": int(n_ok),
        "n_points_failed": int(n_failed),
        "um_per_volt": float(UM_PER_VOLT),
    }
    if fit_success:
        # fwhm is measured off the data now, so it is None when the curve
        # never falls to half height. There is no r_squared without a model.
        results["fwhm_um"] = (
            float(fit["fwhm"] if use_position_feedback
                  else fit["fwhm"] * UM_PER_VOLT)
            if fit["fwhm"] is not None else None)
        results["peak_method"] = fit["method"]
        results["peak_is_spike"] = bool(fit["is_spike"])
        results["peak_index"] = int(fit["index"])

    ### Save
    if save_data:
        timestamp = dm.get_time_stamp()
        raw_data = {
            "timestamp": timestamp,
            "nv_sig": nv_sig,
            "optimization_results": results,
            "readout_units": "volts_above_dark",
            "detector": "photodiode + Keithley DAQ6510 digitize",
        }
        nv_name = getattr(nv_sig, "name", "unknown")
        file_path = dm.get_file_path(__file__, timestamp,
                                     f"{nv_name}_z_optimize_PI_pd")
        dm.save_raw_data(raw_data, file_path)
        if fig is not None:
            dm.save_figure(fig, file_path)
        print(f"\nData saved to: {file_path}")

    print(f"\n{'=' * 60}")
    print("Z OPTIMIZATION COMPLETE")
    if opti_voltage is not None:
        print(f"  Optimal voltage: {opti_voltage:.4f} V")
    if opti_position is not None:
        print(f"  Optimal position: {opti_position:.2f} µm")
    if opti_counts is not None:
        print(f"  Brightness at optimal: {opti_counts:+.6f} V above dark")
    if n_failed:
        print(f"  WARNING: {n_failed} point(s) failed to capture. Run "
              f"check_pd_readout() -- edges are being dropped.")
    print(f"{'=' * 60}\n")

    if do_plot:
        kpl.show()

    return results


# ======================================================================
# DIAGNOSTICS -- run these before the first scan
# ======================================================================


def check_pd_readout(nv_sig, readout_ns=None, srate=20_000, vrange="auto",
                     pre_ns=2_000_000, post_ns=2_000_000, settle_ns=500_000,
                     num_averages=8, baseline_mode="pre", pd_sign=None,
                     digitizer=None, do_plot=True):
    """The 30-second check to run before committing to a scan.

    Answers, in one capture:
      * does the trigger edge arrive at all?
      * which way up is the photodiode?
      * where did the laser pulse land in the burst, and do the windows sit
        on it?
      * how big is the brightness compared with the dark level, and with the
        per-repetition noise?
    """
    kpl.init_kplotlib()
    config = common.get_config_dict()
    pulse_gen = tb.get_server_pulse_streamer()
    dig = digitizer or get_digitizer(
        vrange=(1.0 if isinstance(vrange, str) else float(vrange)), srate=srate)

    laser_dict = tb.get_virtual_laser_dict(VirtualLaserKey.IMAGING)
    if readout_ns is None:
        readout_ns = int(nv_sig.pulse_durations.get(
            VirtualLaserKey.IMAGING, int(laser_dict["duration"])))
    delay_ns = int(
        config["Positioning"]["Positioners"][CoordsKey.Z].get("delay", 0))

    args = build_seq_args(delay_ns, int(readout_ns), VirtualLaserKey.IMAGING,
                          srate, pre_ns, post_ns, settle_ns)
    tb.reset_cfm()
    ret = pulse_gen.stream_load(SEQ_NAME, tb.encode_seq_args(args))
    plan = plan_from_seq_ret(ret)
    windows = windows_from_plan(plan)

    print(f"\nperiod {plan['period_ns'] * 1e-6:.3f} ms, "
          f"{plan['sample_ns']} ns/sample")
    print(f"  {describe_windows(plan, windows)}")

    try:
        vrange, pd_sign, res = _prime(dig, pulse_gen, plan, windows,
                                      num_averages, vrange, pd_sign,
                                      baseline_mode)
        traces = _capture(dig, pulse_gen, plan, num_averages)
    finally:
        try:
            dig.abort()
        except Exception:
            pass
        tb.reset_cfm()

    if traces is None:
        raise RuntimeError(_no_capture_message(plan))
    r = reduce_burst(traces, windows, pd_sign, baseline_mode)

    print(f"\n  dark  {r['dark_v']:+.6f} V")
    print(f"  lit   {r['lit_v']:+.6f} V")
    print(f"  tail  {r['tail_v']:+.6f} V")
    print(f"  brightness (lit - {baseline_mode})  {r['mean']:+.6f} V")
    if r["n"] > 1:
        snr = abs(r["mean"]) / r["std"] if r["std"] > 0 else np.inf
        print(f"  per-repetition scatter {r['std']:.6f} V  -> SNR/rep "
              f"{snr:.1f}")
        print(f"  at {r['n']} averages the point error is {r['ste']:.6f} V")
    clip = 0.98 * float(vrange)
    if np.any(np.abs(traces) >= clip):
        print(f"  WARNING: samples at >=98% of the {vrange} V range -- you "
              f"are clipping. Raise vrange.")

    if do_plot:
        fig, ax = plt.subplots(figsize=(9, 5))
        for k in range(traces.shape[0]):
            ax.plot(np.arange(plan["burst_samples"]),
                    traces[k] * pd_sign, drawstyle="steps-mid", lw=0.6,
                    alpha=0.35, color="tab:blue")
        ax.plot(np.arange(plan["burst_samples"]), r["burst_avg"],
                drawstyle="steps-mid", lw=1.8, color="k", label="average")
        for key, col in (("dark", "tab:gray"), ("lit", "tab:green"),
                         ("tail", "tab:orange")):
            a, b = windows[key]
            if b > a:
                ax.axvspan(a - 0.5, b - 0.5, color=col, alpha=0.15, label=key)
        ax.set_xlabel(f"Sample within burst "
                      f"({plan['sample_ns'] * 1e-3:.0f} µs each, from the "
                      f"trigger edge)")
        ax.set_ylabel("PD (V)")
        ax.set_title("Burst shape -- check the bands sit on the laser pulse")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.5)

    return {"plan": plan, "windows": windows, "pd_sign": pd_sign,
            "vrange": vrange, "traces": traces, "result": r}


def measure_pd_bandwidth(srate=1_000_000, num_samples=20_000, vrange=1.0,
                         digitizer=None, do_plot=True):
    """10-90% rise time of the PD + transimpedance amp.  RUN THIS FIRST.

    Free-running, no trigger and no sequence: chop the laser with the pulse
    streamer at a few kHz and call this.  The rise time is the hard ceiling on
    time resolution regardless of what the DAQ can do, and it is what
    settle_ns has to exceed -- if the amp takes 350 us to rise and the lit
    window starts 100 us after the laser turns on, every reading is taken part
    way up the edge.
    """
    dig = digitizer or get_digitizer(vrange=vrange, srate=srate)
    t_us, volts, rise_us = dig.measure_step_response(num_samples=num_samples)
    if rise_us is None:
        print("No clean edge found -- is the laser actually being chopped?")
        return t_us, volts, None

    print(f"\n10-90% rise time {rise_us:.2f} us")
    print(f"  settle_ns should be at least {int(np.ceil(3 * rise_us)) * 1000} "
          f"ns (3x the rise) so the lit window starts on a settled level")
    print(f"  post_ns should be at least the same, or the tail is not a "
          f"baseline and baseline_mode='tail' is invalid")

    if do_plot and len(volts):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(t_us, volts, lw=0.8)
        ax.set_xlabel("µs")
        ax.set_ylabel("PD (V)")
        ax.set_title(f"PD step response -- 10-90% rise {rise_us:.2f} µs")
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.3)
    return t_us, volts, rise_us


# ======================================================================
# OFFLINE
# ======================================================================


def replot_from_loaded(raw_data):
    """Redraw the scan from a saved file, with the peak marked.

    Handles files saved either way: if `fit_params` carries `sigma`, it came
    from the old Gaussian fit and the curve is drawn; otherwise it is a
    find_max result and only the callout is drawn.
    """
    r = raw_data.get("optimization_results", raw_data)
    use_pos = bool(r.get("use_position_feedback", False))
    x = np.asarray(r["positions_um" if use_pos else "voltages"], dtype=float)
    y = np.asarray(r["counts"], dtype=float)
    e = np.asarray(r.get("brightness_ste_v", np.full(y.shape, np.nan)),
                   dtype=float)
    unit = "µm" if use_pos else "V"
    legend_loc = "upper right"

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(x, y, yerr=e, fmt="-", color="tab:blue", marker="o",
                markersize=4, capsize=3, elinewidth=0.9, label="measured",
                zorder=5)

    fp = r.get("fit_params")
    if fp:
        if fp.get("sigma") is not None:
            # Old Gaussian-fit file: draw the model it was fitted with.
            xf = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 400)
            ax.plot(xf, gaussian_1d(xf, fp["amplitude"], fp["center"],
                                    fp["sigma"], fp["offset"]),
                    "r-", lw=2, label="Gaussian fit (as saved)", zorder=6)
        y_at = fp.get("y_max")
        if y_at is None:
            y_at = float(np.nanmax(y))
        callout = [f"max at {fp['center']:.4f} {unit}",
                   f"{y_at:+.6f} V above dark"]
        if fp.get("fwhm") is not None:
            fw = fp["fwhm"] if use_pos else fp["fwhm"] * UM_PER_VOLT
            callout.append(f"FWHM {fw:.2f} µm")
        legend_loc = _annotate_max(ax, fp["center"], y_at, callout, x_data=x)
        ax.plot([], [], color="tab:green", linestyle="--", linewidth=1.2,
                label=f"brightest: {fp['center']:.4f} {unit}")

    ax.set_xlabel("Position (µm)" if use_pos else "Voltage (V)")
    ax.set_ylabel("PD brightness above dark (V)")
    ax.grid(True, alpha=0.3)
    ax.margins(y=0.20)
    ax.legend(loc=legend_loc, fontsize=8, framealpha=0.9)
    plt.tight_layout()
    return fig


def remax_from_loaded(raw_data, x_range=None):
    """Re-find the peak in a saved scan, optionally over a sub-range.

    The usual reason: the scan covered two layers and you want the brighter
    one on its own, or a single noisy point won and you want to exclude it.
    """
    r = raw_data.get("optimization_results", raw_data)
    use_pos = bool(r.get("use_position_feedback", False))
    x = np.asarray(r["positions_um" if use_pos else "voltages"], dtype=float)
    y = np.asarray(r["counts"], dtype=float)
    e = np.asarray(r.get("brightness_ste_v", np.full(y.shape, np.nan)),
                   dtype=float)
    if x_range is not None:
        m = (x >= x_range[0]) & (x <= x_range[1])
        x, y, e = x[m], y[m], e[m]
    res, why = find_max(x, y, e)
    if res is None:
        print(f"no maximum found: {why}")
        return None
    unit = "µm" if use_pos else "V"
    print(f"max at {res['center']:.4f} {unit} "
          f"(+/- {res['center_err']:.4f}), "
          f"{res['y_max']:+.6f} V above dark")
    if res["is_spike"]:
        print("  WARNING: single-point spike, likely noise")
    if res["center_at_edge"]:
        print("  WARNING: at the edge of this range")
    return res


# def refit_from_loaded(raw_data, x_range=None):
#     """Re-fit a saved scan with the Gaussian. Needs fit_gaussian uncommented."""
#     r = raw_data.get("optimization_results", raw_data)
#     use_pos = bool(r.get("use_position_feedback", False))
#     x = np.asarray(r["positions_um" if use_pos else "voltages"], dtype=float)
#     y = np.asarray(r["counts"], dtype=float)
#     e = np.asarray(r.get("brightness_ste_v", np.full(y.shape, np.nan)),
#                    dtype=float)
#     if x_range is not None:
#         m = (x >= x_range[0]) & (x <= x_range[1])
#         x, y, e = x[m], y[m], e[m]
#     fit, why = fit_gaussian(x, y, e)
#     if fit is None:
#         print(f"fit failed: {why}")
#     return fit


if __name__ == "__main__":
    """Example usage for testing"""
    from utils.constants import CoordsKey, NVSig, VirtualLaserKey

    nv_sig = NVSig(
        name="test_z_optimize_PI_pd",
        coords={CoordsKey.SAMPLE: [0.0, 0.0], CoordsKey.PIXEL: [0.0, 0.0],
                CoordsKey.Z: 4.0},
        pulse_durations={VirtualLaserKey.IMAGING: int(10e6)},   # 10 ms
    )

    # Look at one burst before scanning anything.
    check_pd_readout(nv_sig)

    results = optimize_z_PI_pd(
        nv_sig,
        voltage_start=3.90,
        voltage_end=4.10,
        step_size=0.01,
        num_averages=3,
    )