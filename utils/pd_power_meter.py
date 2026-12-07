# # -*- coding: utf-8 -*-
# """
# pd_power_meter.py -- the Ti:sapph power monitor: the PDA8A2 photodiode on the
# pickoff's reflection, read by the Keithley DAQ6510, dressed up as the PM100D.

# Put this in utils/, next to pd_daq_counter.py.

# THE CHAIN
# ---------
#     Ti:sapph -> half-wave plate (KDC101) -> PBS -> AOM -> PM fiber
#              -> polarizer -> pickoff (BP108 pellicle)
#                   transmitted -> dichroic -> sample
#                   reflected   -> PDA8A2 -> DAQ6510 front terminals, DC volts

# Everything that uses this works in the power the pickoff TRANSMITS toward the
# dichroic ("the power before the dichroic"). The photodiode sees a
# wavelength-dependent fraction of it. Tisapph_pd_calibration measures, at each
# wavelength, k = (V - V_dark) / P, with the PM100D in the transmitted beam
# read at the same moment as the photodiode. So k holds the pickoff's
# reflection over transmission, the photodiode's responsivity, its gain and
# anything else in front of it, and the power is P = (V - V_dark) / k.

# THE METER
# ---------
# PDPowerMeter answers what the routines ask of the PM100D -- get_power(),
# set_wavelength(nm), set_average_count(n) -- so HwpPowerLock runs on it
# unchanged. Underneath, the DAQ runs its free-running monitor
# (monitor_start/monitor_read on triggered_KEIT_daq6510): it measures back to
# back at 1 PLC, ~50 readings/s, into its own buffer, and every poll() fetches
# just the new readings with their timestamps. So:
#   * get_power() averages readings that STARTED after the call: the one in
#     progress when it's called is dropped, so nothing from before a plate move
#     leaks into the reading after it.
#   * nothing is missed between calls: every reading since start() is kept,
#     with its time, so a routine can take the photodiode's whole trace over a
#     count afterwards (readings(since)).
#   * the DAQ is on the LAN, so unlike the PM100D it can be read while the Time
#     Tagger streams.

# DARK LEVEL
# ----------
# The PDA8A2's output offset is up to +-10 mV, as large as the signal at the
# pellicle's reflection minimum (~708 nm). Measure it with no light on the
# photodiode (AOM closed) with measure_dark() at the start of every run, and
# again at the end to see whether it moved.

# SATURATION
# ----------
# The PDA8A2 tops out at 3.6 V into the DAQ's high-impedance input (~65 uW on
# the diode at 820 nm). A clipped reading says only "at least this much". The
# meter flags readings at or above SATURATION_V in last_saturated; the plate
# calibration turn, which passes through full transmission, leaves those angles
# out of its fit.
# """

# import json
# import math
# import time
# from pathlib import Path

# import numpy as np

# DAQ_SERVER = "triggered_KEIT_daq6510"

# # Readings at or above this many volts count as clipped. The PDA8A2's output
# # swing into a high-impedance load ends at 3.6 V.
# SATURATION_V = 3.3

# # A calibrated wavelength this close to the one asked for is used as is.
# EXACT_TOL_NM = 0.05

# # Interpolating between two calibrated wavelengths whose k differ by more
# # than this fraction gets a warning: the pellicle's curve is steep there, and
# # a straight line between the points can be well off.
# STEEP_WARN = 0.10

# # A reading this long overdue means the monitor has stopped.
# DEFAULT_TIMEOUT_S = 5.0


# class PDCalibration:
#     """k(lambda), the photodiode's volts above dark per W transmitted toward
#     the dichroic, from a Tisapph_pd_calibration file.

#     k_at(nm) returns k at a calibrated wavelength when there is one within
#     EXACT_TOL_NM, and otherwise interpolates log k between the neighbours,
#     with a warning when they differ by more than STEEP_WARN. Outside the
#     calibrated range it raises: extrapolating the pellicle's fringe isn't
#     safe.
#     """

#     def __init__(self, wavelengths_nm, k_v_per_w, k_err=None, source=None):
#         wl = np.asarray(wavelengths_nm, dtype=float).ravel()
#         k = np.asarray(k_v_per_w, dtype=float).ravel()
#         err = (np.full(wl.size, np.nan) if k_err is None
#                else np.asarray(k_err, dtype=float).ravel())
#         good = np.isfinite(wl) & np.isfinite(k) & (k > 0)
#         if not good.any():
#             raise ValueError("the photodiode calibration has no usable points")
#         wl, k, err = wl[good], k[good], err[good]
#         # Repeated wavelengths (a calibration run twice over the same list):
#         # average them.
#         order = np.argsort(wl, kind="stable")
#         wl, k, err = wl[order], k[order], err[order]
#         keep_wl, keep_k, keep_err = [], [], []
#         i = 0
#         while i < wl.size:
#             j = i
#             while j + 1 < wl.size and wl[j + 1] - wl[i] < 1e-3:
#                 j += 1
#             keep_wl.append(wl[i:j + 1].mean())
#             keep_k.append(np.exp(np.log(k[i:j + 1]).mean()))
#             keep_err.append(np.sqrt(np.nanmean(err[i:j + 1] ** 2))
#                             if np.isfinite(err[i:j + 1]).any() else np.nan)
#             i = j + 1
#         self.wavelength_nm = np.asarray(keep_wl)
#         self.k_v_per_w = np.asarray(keep_k)
#         self.k_err = np.asarray(keep_err)
#         self.source = None if source is None else str(source)

#     @classmethod
#     def load(cls, file):
#         """From a Tisapph_pd_calibration data file: its full path (with or
#         without .txt), or its name through the data manager."""
#         data = load_data(file)
#         if data.get("routine") not in (None, "tisapph_pd_calibration"):
#             raise ValueError(f"{file} is a {data.get('routine')!r} file, not "
#                              "a photodiode calibration")
#         ok = np.asarray(data.get("ok", [True] * len(data["wavelength_nm"])),
#                         dtype=bool)
#         wl = np.asarray(data["wavelength_nm"], dtype=float)[ok]
#         k = np.asarray(data["k_v_per_w"], dtype=float)[ok]
#         err = data.get("k_err_v_per_w")
#         err = None if err is None else np.asarray(err, dtype=float)[ok]
#         return cls(wl, k, err, source=file)

#     @property
#     def range_nm(self):
#         return float(self.wavelength_nm[0]), float(self.wavelength_nm[-1])

#     def k_at(self, wavelength_nm):
#         """(k in V/W, note). note is "" for a calibrated wavelength, else
#         says it was interpolated, and warns when that is across a steep
#         stretch."""
#         nm = float(wavelength_nm)
#         wl, k = self.wavelength_nm, self.k_v_per_w
#         if nm < wl[0] - EXACT_TOL_NM or nm > wl[-1] + EXACT_TOL_NM:
#             raise ValueError(
#                 f"{nm:.3f} nm is outside the photodiode calibration "
#                 f"({wl[0]:.2f}-{wl[-1]:.2f} nm, {self.source}). Calibrate "
#                 "there first (Tisapph_pd_calibration).")
#         i = int(np.argmin(np.abs(wl - nm)))
#         if abs(wl[i] - nm) <= EXACT_TOL_NM:
#             return float(k[i]), ""
#         j = int(np.searchsorted(wl, nm))
#         lo, hi = j - 1, j
#         value = float(np.exp(np.interp(nm, wl[lo:hi + 1],
#                                        np.log(k[lo:hi + 1]))))
#         step = max(k[lo], k[hi]) / min(k[lo], k[hi]) - 1
#         note = (f"k at {nm:.3f} nm interpolated between {wl[lo]:.2f} and "
#                 f"{wl[hi]:.2f} nm")
#         if step > STEEP_WARN:
#             note += (f"; they differ by {100 * step:.0f} %, so it may be "
#                      "well off -- calibrate at this exact wavelength")
#         return value, note

#     def record(self):
#         """For a data file: what was used."""
#         return {
#             "source": self.source,
#             "wavelength_nm": self.wavelength_nm.tolist(),
#             "k_v_per_w": self.k_v_per_w.tolist(),
#             "k_err_v_per_w": self.k_err.tolist(),
#         }


# class PDPowerMeter:
#     """PM100D-shaped power meter on the photodiode and the DAQ6510 monitor.

#     daq: the triggered_KEIT_daq6510 server (with monitor_start/read/stop).
#     calibration: a PDCalibration, or None for raw volts above dark (then
#         get_power() returns volts, for diagnostics).
#     average_count: readings averaged per get_power(); at 1 PLC (16.7 ms)
#         20 readings take ~0.4 s.

#     Call start() before anything else, measure_dark() with no light on the
#     photodiode, and set_wavelength() whenever the Ti:sapph is tuned.
#     """

#     def __init__(self, daq, calibration=None, nplc=1.0, vrange=10.0,
#                  autozero=False, average_count=20,
#                  saturation_v=SATURATION_V, buffer_points=1_000_000,
#                  timeout_s=DEFAULT_TIMEOUT_S):
#         self.daq = daq
#         self.calibration = calibration
#         self.nplc = float(nplc)
#         self.vrange = float(vrange)
#         self.autozero = bool(autozero)
#         self.average_count = max(1, int(average_count))
#         self.saturation_v = float(saturation_v)
#         self.buffer_points = int(buffer_points)
#         self.timeout_s = float(timeout_s)

#         self.dark_v = 0.0
#         self.dark_std_v = float("nan")
#         self.wavelength_nm = None
#         self.k = None            # V/W at wavelength_nm
#         self.k_note = ""

#         self.last_volts = float("nan")
#         self.last_saturated = False
#         self.last_n = 0

#         self.running = False
#         self.aperture_s = self.nplc / 60.0
#         self.capacity = 0
#         self.starts = 0          # monitor starts so far, restarts included
#         self._rel = []           # s from the monitor's first reading
#         self._v = []             # volts
#         self._t_first = math.inf  # perf_counter time of rel = 0 (estimate)
#         self._rel_ok = True

#     # ------------------------------------------------------------------
#     # the monitor
#     # ------------------------------------------------------------------

#     def start(self):
#         """(Re)start the DAQ's monitor. Clears the readings kept so far."""
#         if not hasattr(self.daq, "monitor_start"):
#             raise RuntimeError(
#                 f"The {DAQ_SERVER} server has no monitor_start setting: copy "
#                 "the updated triggered_KEIT_daq6510.py over the old one and "
#                 "restart that server in the LabRAD node.")
#         aperture, capacity = self.daq.monitor_start(
#             self.nplc, self.autozero, self.vrange, self.buffer_points)
#         self.aperture_s = float(aperture)
#         self.capacity = int(capacity)
#         self._rel, self._v = [], []
#         self._t_first = math.inf
#         self._rel_ok = True
#         self.running = True
#         self.starts += 1

#     def stop(self):
#         if self.running:
#             try:
#                 self.daq.monitor_stop()
#             finally:
#                 self.running = False

#     def ensure_capacity(self, fraction=0.8):
#         """Restart the monitor if its buffer is more than `fraction` full.
#         Call it only between measurements: a restart resets the indices
#         that readings() and mark() hand out."""
#         if self.running and self.capacity and (
#                 len(self._v) > fraction * self.capacity):
#             self.start()
#             return True
#         return False

#     def poll(self):
#         """Fetch the readings taken since the last poll. Returns how many."""
#         if not self.running:
#             raise RuntimeError("the photodiode monitor isn't running: "
#                                "call start()")
#         _first, count, volts, rel = self.daq.monitor_read(0, True)
#         t_after = time.perf_counter()
#         count = int(count)
#         if count <= 0:
#             return 0
#         volts = np.asarray(volts, dtype=float).ravel()[:count]
#         rel = np.asarray(rel, dtype=float).ravel()
#         if rel.size < count or (count > 1 and not np.any(rel[:count])):
#             # No timestamps: place the batch at its arrival, one aperture
#             # apart. Good enough for windows of tenths of a second.
#             self._rel_ok = False
#             if math.isinf(self._t_first):
#                 self._t_first = t_after
#             end = t_after - self._t_first
#             rel = end - self.aperture_s * np.arange(count)[::-1]
#         else:
#             rel = rel[:count]
#             # The newest reading was taken before this call returned, so
#             # t_after - rel[-1] is an upper bound on the time of rel = 0. The
#             # smallest bound seen so far is the best estimate.
#             self._t_first = min(self._t_first, t_after - float(rel[-1]))
#         self._v.extend(volts.tolist())
#         self._rel.extend(rel.tolist())
#         return count

#     def __len__(self):
#         return len(self._v)

#     def mark(self):
#         """Poll, and return the index the next new reading will get."""
#         self.poll()
#         return len(self._v)

#     def wait_for(self, index, timeout_s=None):
#         """Poll until there is a reading with this index (i.e. index + 1
#         readings in all)."""
#         timeout_s = self.timeout_s if timeout_s is None else timeout_s
#         deadline = time.perf_counter() + timeout_s
#         while len(self._v) <= index:
#             if time.perf_counter() > deadline:
#                 raise RuntimeError(
#                     f"The photodiode monitor delivered nothing for "
#                     f"{timeout_s:g} s. Check the DAQ6510 (monitor_status) "
#                     "and its LAN link.")
#             # Sleep about as long as the missing readings take, rather than
#             # polling the DAQ in a tight loop while it measures.
#             missing = index + 1 - len(self._v)
#             rate = self.rate()
#             per_reading = (1.0 / rate if math.isfinite(rate) and rate > 0
#                            else self.aperture_s + 0.002)
#             time.sleep(min(max(0.005, 0.9 * missing * per_reading), 0.5))
#             self.poll()

#     def readings(self, since=0, until=None):
#         """(times, volts) of the readings kept, from index `since`. Times are
#         on the time.perf_counter() clock."""
#         rel = np.asarray(self._rel[since:until], dtype=float)
#         v = np.asarray(self._v[since:until], dtype=float)
#         t0 = self._t_first if math.isfinite(self._t_first) else 0.0
#         return t0 + rel, v

#     def rate(self):
#         """Readings per second, from the last 200 timestamps kept."""
#         if len(self._rel) < 3:
#             return float("nan")
#         rel = np.asarray(self._rel[-200:])
#         return (rel.size - 1) / max(rel[-1] - rel[0], 1e-9)

#     # ------------------------------------------------------------------
#     # reading it
#     # ------------------------------------------------------------------

#     def read_volts(self, n=None):
#         """Mean of n readings that all start after this call (the reading in
#         progress when it's called is dropped). Sets last_volts, last_n and
#         last_saturated."""
#         n = self.average_count if n is None else max(1, int(n))
#         first = self.mark() + 1
#         self.wait_for(first + n - 1)
#         v = np.asarray(self._v[first:first + n])
#         self.last_volts = float(v.mean())
#         self.last_n = int(v.size)
#         self.last_saturated = bool(np.any(v >= self.saturation_v))
#         return self.last_volts

#     def to_watts(self, volts):
#         """Volts to W transmitted toward the dichroic, at the wavelength
#         set: (V - dark) / k. Without a calibration, volts above dark."""
#         volts = np.asarray(volts, dtype=float) - self.dark_v
#         if self.calibration is None:
#             return volts if volts.ndim else float(volts)
#         if self.k is None:
#             raise RuntimeError("no wavelength set: call set_wavelength() so "
#                                "the calibration can give k")
#         out = volts / self.k
#         return out if out.ndim else float(out)

#     def measure_dark(self, duration_s=1.0):
#         """The photodiode's level with no light on it -- close the AOM
#         first. Sets dark_v (and dark_std_v), returns (mean, std) in V."""
#         first = self.mark() + 1
#         time.sleep(float(duration_s))
#         self.wait_for(first + 4)
#         _t, v = self.readings(first)
#         self.dark_v = float(v.mean())
#         self.dark_std_v = float(v.std(ddof=1)) if v.size > 1 else 0.0
#         return self.dark_v, self.dark_std_v

#     def level_check(self, power_w):
#         """Volts the photodiode will read at this power, at the wavelength
#         set (including the dark level)."""
#         return float(power_w) * self.k + self.dark_v

#     # ------------------------------------------------------------------
#     # what the routines ask of a PM100D
#     # ------------------------------------------------------------------

#     def get_power(self):
#         """W transmitted toward the dichroic: the mean of average_count
#         fresh readings, converted with the calibration. A clipped reading
#         gives a power below the real one; last_saturated says so."""
#         return self.to_watts(self.read_volts())

#     def set_wavelength(self, wavelength_nm):
#         """Take k for this wavelength from the calibration. Returns the
#         wavelength, as the PM100D server does."""
#         self.wavelength_nm = float(wavelength_nm)
#         if self.calibration is not None:
#             self.k, self.k_note = self.calibration.k_at(self.wavelength_nm)
#             if self.k_note:
#                 print(f"  [photodiode] {self.k_note}")
#         return self.wavelength_nm

#     def get_wavelength(self):
#         return self.wavelength_nm

#     def set_average_count(self, count):
#         self.average_count = max(1, int(count))
#         return self.average_count

#     def settings(self):
#         """For a data file."""
#         return {
#             "daq_server": DAQ_SERVER,
#             "nplc": self.nplc,
#             "vrange_v": self.vrange,
#             "autozero": self.autozero,
#             "average_count": self.average_count,
#             "saturation_v": self.saturation_v,
#             "aperture_s": self.aperture_s,
#             "buffer_capacity": self.capacity,
#             "readings_per_s": self.rate(),
#             "timestamps_from_daq": self._rel_ok,
#         }


# def load_data(file):
#     """A saved data file, from the path to its .txt file (with or without the
#     extension), or from its name through the data manager."""
#     path = Path(str(file))
#     for candidate in (path, path.with_suffix(".txt")):
#         if candidate.is_file():
#             return json.loads(candidate.read_text(encoding="utf-8"))
#     try:
#         from utils import data_manager as dm
#         return dm.get_raw_data(str(file))
#     except Exception as err:
#         raise RuntimeError(
#             f"Couldn't load {file}: give the full path to its .txt file "
#             f"({err!r})") from err


# def binned(t, y, width_s):
#     """Means of y in consecutive time bins of width_s, and the bins' mean
#     times. For saving a long trace compactly."""
#     t = np.asarray(t, dtype=float)
#     y = np.asarray(y, dtype=float)
#     if t.size == 0:
#         return np.zeros(0), np.zeros(0)
#     idx = np.floor((t - t[0]) / float(width_s)).astype(int)
#     counts = np.bincount(idx)
#     used = counts > 0
#     tb = np.bincount(idx, weights=t)[used] / counts[used]
#     yb = np.bincount(idx, weights=y)[used] / counts[used]
#     return tb, yb









#### New version with smoothing added in
# -*- coding: utf-8 -*-
"""
pd_power_meter.py -- the Ti:sapph power monitor: the PDA8A2 photodiode on the
pickoff's reflection, read by the Keithley DAQ6510, dressed up as the PM100D.

Put this in utils/, next to pd_daq_counter.py.

THE CHAIN
---------
    Ti:sapph -> half-wave plate (KDC101) -> PBS -> AOM -> PM fiber
             -> polarizer -> pickoff (BSF10-B beam sampler; first a BP108
                                      pellicle)
                  transmitted -> dichroic -> sample
                  reflected   -> PDA8A2 -> DAQ6510 front terminals, DC volts

Everything that uses this works in the power the pickoff TRANSMITS toward the
dichroic ("the power before the dichroic"). The photodiode sees a
wavelength-dependent fraction of it. Tisapph_pd_calibration measures, at each
wavelength, k = (V - V_dark) / P, with the PM100D in the transmitted beam
read at the same moment as the photodiode. So k holds the pickoff's
reflection over transmission, the photodiode's responsivity, its gain and
anything else in front of it, and the power is P = (V - V_dark) / k.

THE METER
---------
PDPowerMeter answers what the routines ask of the PM100D -- get_power(),
set_wavelength(nm), set_average_count(n) -- so HwpPowerLock runs on it
unchanged. Underneath, the DAQ runs its free-running monitor
(monitor_start/monitor_read on triggered_KEIT_daq6510): it measures back to
back at 1 PLC, ~50 readings/s, into its own buffer, and every poll() fetches
just the new readings with their timestamps. So:
  * get_power() averages readings that STARTED after the call: the one in
    progress when it's called is dropped, so nothing from before a plate move
    leaks into the reading after it.
  * nothing is missed between calls: every reading since start() is kept,
    with its time, so a routine can take the photodiode's whole trace over a
    count afterwards (readings(since)).
  * the DAQ is on the LAN, so unlike the PM100D it can be read while the Time
    Tagger streams.

DARK LEVEL
----------
The PDA8A2's output offset is up to +-10 mV, as large as the signal at the
pellicle's reflection minimum (~708 nm). Measure it with no light on the
photodiode (AOM closed) with measure_dark() at the start of every run, and
again at the end to see whether it moved.

SATURATION
----------
The PDA8A2 tops out at 3.6 V into the DAQ's high-impedance input (~65 uW on
the diode at 820 nm). A clipped reading says only "at least this much". The
meter flags readings at or above SATURATION_V in last_saturated; the plate
calibration turn, which passes through full transmission, leaves those angles
out of its fit.

SMOOTHING
---------
k changes smoothly with wavelength. What makes the measured k wiggle from
point to point is the measurement: the PM100D applies its wavelength
correction in whole nm (a ~0.2 % staircase in k when calibrating every
0.25 nm), its noise, and the odd point where the laser changed mid-reading.
So PDCalibration.load() smooths k over CAL_SMOOTH_NM (3 nm) with a local
straight-line fit to log k (smooth_k), leaves out points with a large pair
scatter or far off their neighbours' curve (giving them the curve's value),
and prints what it did. show_smoothing(file) plots it. The measured k stays
in the calibration file and in the record every run saves.
  * CAL_SMOOTH_NM = 0, or load(file, smooth_nm=0): k as measured.
  * A curve with real structure narrower than a few nm (the pellicle's
    fringe): a smaller smooth_nm, and degree=2.
"""

import json
import math
import time
from pathlib import Path

import numpy as np

DAQ_SERVER = "triggered_KEIT_daq6510"

# Readings at or above this many volts count as clipped. The PDA8A2's output
# swing into a high-impedance load ends at 3.6 V.
SATURATION_V = 3.3

# A calibrated wavelength this close to the one asked for is used as is.
EXACT_TOL_NM = 0.05

# Interpolating between two calibrated wavelengths whose k differ by more
# than this fraction gets a warning: the pellicle's curve is steep there, and
# a straight line between the points can be well off.
STEEP_WARN = 0.10

# A reading this long overdue means the monitor has stopped.
DEFAULT_TIMEOUT_S = 5.0

# SMOOTHING THE CALIBRATION (see SMOOTHING in the module docstring).
# FWHM, in nm, of the Gaussian weights of the local fit to log k that
# PDCalibration.load() smooths k with. 0 or None: k as measured.
CAL_SMOOTH_NM = 2.0
# Degree of that local fit: 1, a straight line, keeps a gently sloped curve
# (the beam sampler's) free of wiggles; 2 follows curvature better, for a
# curve with real structure (the pellicle's fringe), with a smaller
# CAL_SMOOTH_NM.
CAL_SMOOTH_DEGREE = 1
# Left out of the fit, though still given the smoothed value: points whose
# pair scatter is over CAL_MAX_SCATTER_X times the calibration's median (the
# laser changed during them), and points more than CAL_REJECT_SIGMA robust
# sigmas off the curve their neighbours draw.
CAL_MAX_SCATTER_X = 10.0
CAL_REJECT_SIGMA = 4.0
# Points off their neighbours' curve are left out only while they are
# isolated: at most this many, or this fraction of the points if larger.
# More than that is structure in k, not spikes, and is kept.
CAL_MAX_SPIKES = 2
CAL_MAX_SPIKE_FRAC = 0.02
# If the smoothing would move any point (other than those left out) by more
# than this fraction, k has real structure narrower than the smoothing
# window: load() then uses k as measured, and says so.
CAL_SMOOTH_MAX_CHANGE = 0.01


def smooth_k(wavelength_nm, k, smooth_nm=None, degree=None, usable=None,
             pair_scatter=None):
    """k smoothed over wavelength, at each of the calibration's wavelengths.

    At each wavelength, a polynomial of the given degree is fit to log k
    over the points around it, weighted by a Gaussian of FWHM smooth_nm:
    a moving average that follows the curve's slope, so the ends of the
    range aren't pulled toward the middle. The old leak calibration's
    _smooth does the same with a local quadratic.

    Left out of the fits: points not `usable` (saturated, ...), points whose
    pair scatter is over CAL_MAX_SCATTER_X times the median, and, a few
    passes over, isolated points more than CAL_REJECT_SIGMA robust sigmas
    from what their neighbours predict (at most CAL_MAX_SPIKES, or
    CAL_MAX_SPIKE_FRAC of the points: more is structure, and is kept).
    Those still get the smoothed value. There is none outside the span of
    the points kept (no extrapolation), nor where too few of them fall
    inside the window.

    smooth_nm, degree: None means CAL_SMOOTH_NM, CAL_SMOOTH_DEGREE.

    Returns (k_smooth, info): k_smooth is NaN where there's no value; info
    lists what was left out and why, and how far the smoothing moved the
    other usable points (max_change, rms_change).
    """
    smooth_nm = float(CAL_SMOOTH_NM if smooth_nm is None else smooth_nm)
    degree = int(CAL_SMOOTH_DEGREE if degree is None else degree)
    wl = np.asarray(wavelength_nm, dtype=float).ravel()
    k = np.asarray(k, dtype=float).ravel()
    keep = np.isfinite(wl) & np.isfinite(k) & (k > 0)
    if usable is not None:
        keep &= np.asarray(usable, dtype=bool).ravel()
    measured = keep.copy()  # usable points
    why = {}
    if pair_scatter is not None:
        scatter = np.asarray(pair_scatter, dtype=float).ravel()
        typical = (float(np.nanmedian(scatter[keep])) if keep.any()
                   else float("nan"))
        if typical > 0:
            noisy = keep & (scatter > CAL_MAX_SCATTER_X * typical)
            for i in np.flatnonzero(noisy):
                why[i] = (f"pair scatter {100 * scatter[i]:.2g} %, "
                          f"{scatter[i] / typical:.0f}x the typical")
            keep &= ~noisy
    z = np.log(np.where(k > 0, k, np.nan))
    max_spikes = max(CAL_MAX_SPIKES, int(CAL_MAX_SPIKE_FRAC * measured.sum()))
    spikes = 0
    for _ in range(4):
        r = z - _local_fit(wl, z, keep, smooth_nm, degree, leave_out=True)
        rr = r[keep & np.isfinite(r)]
        if rr.size < 5:
            break
        sigma = 1.4826 * float(np.median(np.abs(rr - np.median(rr))))
        if not sigma > 0:
            break
        off = keep & np.isfinite(r) & (np.abs(r) > CAL_REJECT_SIGMA * sigma)
        if not off.any() or spikes + off.sum() > max_spikes:
            break  # none, or too many to be spikes: structure, keep them
        for i in np.flatnonzero(off):
            why[i] = f"{100 * r[i]:+.2g} % off its neighbours' curve"
        spikes += int(off.sum())
        keep &= ~off
    k_smooth = np.exp(_local_fit(wl, z, keep, smooth_nm, degree))
    change = k_smooth[keep] / k[keep] - 1
    change = change[np.isfinite(change)]
    info = {
        "smooth_nm": smooth_nm,
        "degree": degree,
        "points": int(wl.size),
        "kept": int(keep.sum()),
        "left_out": [[float(wl[i]), why.get(i, "not usable")]
                     for i in np.flatnonzero(~keep)],
        "max_change": (float(np.max(np.abs(change))) if change.size
                       else float("nan")),
        "rms_change": (float(np.sqrt(np.mean(change ** 2))) if change.size
                       else float("nan")),
    }
    return k_smooth, info


def _local_fit(wl, z, keep, smooth_nm, degree, leave_out=False):
    """The Gaussian-weighted local polynomial fit of z over the kept points,
    at every wavelength between the first and last kept one (NaN elsewhere,
    and where fewer than degree + 3 kept points carry weight). leave_out:
    each point predicted from its neighbours only."""
    out = np.full(wl.shape, np.nan)
    if not np.any(keep):
        return out
    x, y = wl[keep], z[keep]
    sigma = float(smooth_nm) / 2.3548
    need = int(degree) + 3
    for i, at in enumerate(wl):
        if not x.min() - 1e-9 <= at <= x.max() + 1e-9:
            continue
        dx = x - at
        w = np.exp(-0.5 * (dx / sigma) ** 2)
        near = w > 1e-3
        if leave_out:
            near &= np.abs(dx) > 1e-6
        if near.sum() < need:
            continue
        sw = np.sqrt(w[near])
        coef = np.linalg.lstsq(np.vander(dx[near], int(degree) + 1)
                               * sw[:, None], y[near] * sw, rcond=None)[0]
        out[i] = coef[-1]
    return out


class PDCalibration:
    """k(lambda), the photodiode's volts above dark per W transmitted toward
    the dichroic, from a Tisapph_pd_calibration file.

    k_at(nm) returns k at a calibrated wavelength when there is one within
    EXACT_TOL_NM, and otherwise interpolates log k between the neighbours,
    with a warning when they differ by more than STEEP_WARN. Outside the
    calibrated range it raises: extrapolating the pellicle's fringe isn't
    safe.

    load() smooths k over wavelength (smooth_k) unless told not to; then
    `smoothing` says how, and record() keeps the measured k too.
    """

    smoothing = None  # set by load() when it smooths

    def __init__(self, wavelengths_nm, k_v_per_w, k_err=None, source=None):
        wl = np.asarray(wavelengths_nm, dtype=float).ravel()
        k = np.asarray(k_v_per_w, dtype=float).ravel()
        err = (np.full(wl.size, np.nan) if k_err is None
               else np.asarray(k_err, dtype=float).ravel())
        good = np.isfinite(wl) & np.isfinite(k) & (k > 0)
        if not good.any():
            raise ValueError("the photodiode calibration has no usable points")
        wl, k, err = wl[good], k[good], err[good]
        # Repeated wavelengths (a calibration run twice over the same list):
        # average them.
        order = np.argsort(wl, kind="stable")
        wl, k, err = wl[order], k[order], err[order]
        keep_wl, keep_k, keep_err = [], [], []
        i = 0
        while i < wl.size:
            j = i
            while j + 1 < wl.size and wl[j + 1] - wl[i] < 1e-3:
                j += 1
            keep_wl.append(wl[i:j + 1].mean())
            keep_k.append(np.exp(np.log(k[i:j + 1]).mean()))
            keep_err.append(np.sqrt(np.nanmean(err[i:j + 1] ** 2))
                            if np.isfinite(err[i:j + 1]).any() else np.nan)
            i = j + 1
        self.wavelength_nm = np.asarray(keep_wl)
        self.k_v_per_w = np.asarray(keep_k)
        self.k_err = np.asarray(keep_err)
        self.source = None if source is None else str(source)

    @classmethod
    def load(cls, file, smooth_nm=None, degree=None, verbose=True):
        """From a Tisapph_pd_calibration data file: its full path (with or
        without .txt), or its name through the data manager.

        k is smoothed over wavelength with smooth_k: smooth_nm=None uses
        CAL_SMOOTH_NM as it is now, 0 takes k as measured. Where the
        smoothing gives no value (a point too far from its neighbours), a
        usable point keeps its measured k. verbose: print what the
        smoothing did."""
        data = load_data(file)
        if data.get("routine") not in (None, "tisapph_pd_calibration"):
            raise ValueError(f"{file} is a {data.get('routine')!r} file, not "
                             "a photodiode calibration")
        wl = np.asarray(data["wavelength_nm"], dtype=float)
        k = np.asarray(data["k_v_per_w"], dtype=float)
        ok = np.asarray(data.get("ok", [True] * wl.size), dtype=bool)
        err = data.get("k_err_v_per_w")
        err = (np.full(wl.size, np.nan) if err is None
               else np.asarray(err, dtype=float))
        smooth_nm = CAL_SMOOTH_NM if smooth_nm is None else smooth_nm
        if not smooth_nm:
            return cls(wl[ok], k[ok], err[ok], source=file)

        k_smooth, info = smooth_k(wl, k, smooth_nm, degree, usable=ok,
                                  pair_scatter=data.get("k_pair_scatter"))
        info["wavelength_nm"] = wl.tolist()
        info["k_measured_v_per_w"] = k.tolist()
        if info["max_change"] > CAL_SMOOTH_MAX_CHANGE:
            # Structure narrower than the window: smoothing would flatten
            # it, so k as measured.
            cal = cls(wl[ok], k[ok], err[ok], source=file)
            info.update(used="measured", reason="structure",
                        as_measured_nm=[], smoothed_points=0)
            cal.smoothing = info
            if verbose:
                print(f"  [photodiode] warning: {cal.smoothing_summary()}. "
                      "To smooth it anyway, try a smaller smooth_nm with "
                      "degree=2; show_smoothing() shows the fit.")
            return cal

        left_out = np.isin(wl, [w for w, _ in info["left_out"]])
        as_measured = (~np.isfinite(k_smooth) & ~left_out & np.isfinite(k)
                       & (k > 0))
        k_used = np.where(as_measured, k, k_smooth)
        has = np.isfinite(k_used)
        cal = cls(wl[has], k_used[has], err[has], source=file)
        smoothed = int(np.sum(np.isfinite(k_smooth) & ~left_out))
        info.update(used="smoothed" if smoothed else "measured",
                    reason=None if smoothed else "sparse",
                    as_measured_nm=[float(w) for w in wl[as_measured]],
                    smoothed_points=smoothed)
        cal.smoothing = info
        if verbose:
            print(f"  [photodiode] {cal.smoothing_summary()}")
        return cal

    def smoothing_summary(self):
        """One line on how k was smoothed."""
        s = self.smoothing
        if not s:
            return "k as measured (not smoothed)"
        if s.get("used") == "measured":
            if s.get("reason") == "structure":
                pct = 100 * s["max_change"]
                return (f"k used as measured: smoothing over "
                        f"{s['smooth_nm']:g} nm would move points by "
                        + (f"up to {pct:.1f} %" if pct < 1000
                           else "more than 1000 %")
                        + ", so k has structure narrower than that")
            if s["points"] == 1:
                return "k used as measured: a single point, nothing to smooth"
            return (f"k used as measured: its {s['points']} points are too "
                    f"far apart to smooth over {s['smooth_nm']:g} nm")
        fit = "straight-line" if s["degree"] == 1 else f"degree-{s['degree']}"
        text = (f"k smoothed over {s['smooth_nm']:g} nm ({fit} local fit): "
                f"the {s['kept']} points kept moved by at most "
                f"{100 * s['max_change']:.2f} % (rms "
                f"{100 * s['rms_change']:.2f} %)")
        if s["left_out"]:
            shown = ", ".join(f"{w:.2f} nm ({why})"
                              for w, why in s["left_out"][:5])
            more = len(s["left_out"]) - 5
            text += (f"; left out and given the curve's value: {shown}"
                     + (f" and {more} more" if more > 0 else ""))
        if s.get("as_measured_nm"):
            text += (f"; {len(s['as_measured_nm'])} point(s) too far from "
                     "their neighbours to smooth, used as measured")
        return text

    @property
    def range_nm(self):
        return float(self.wavelength_nm[0]), float(self.wavelength_nm[-1])

    def k_at(self, wavelength_nm):
        """(k in V/W, note). note is "" for a calibrated wavelength, else
        says it was interpolated, and warns when that is across a steep
        stretch."""
        nm = float(wavelength_nm)
        wl, k = self.wavelength_nm, self.k_v_per_w
        if nm < wl[0] - EXACT_TOL_NM or nm > wl[-1] + EXACT_TOL_NM:
            raise ValueError(
                f"{nm:.3f} nm is outside the photodiode calibration "
                f"({wl[0]:.2f}-{wl[-1]:.2f} nm, {self.source}). Calibrate "
                "there first (Tisapph_pd_calibration).")
        i = int(np.argmin(np.abs(wl - nm)))
        if abs(wl[i] - nm) <= EXACT_TOL_NM:
            return float(k[i]), ""
        j = int(np.searchsorted(wl, nm))
        lo, hi = j - 1, j
        value = float(np.exp(np.interp(nm, wl[lo:hi + 1],
                                       np.log(k[lo:hi + 1]))))
        step = max(k[lo], k[hi]) / min(k[lo], k[hi]) - 1
        note = (f"k at {nm:.3f} nm interpolated between {wl[lo]:.2f} and "
                f"{wl[hi]:.2f} nm")
        if step > STEEP_WARN:
            note += (f"; they differ by {100 * step:.0f} %, so it may be "
                     "well off -- calibrate at this exact wavelength")
        return value, note

    def record(self):
        """For a data file: what was used."""
        return {
            "source": self.source,
            "wavelength_nm": self.wavelength_nm.tolist(),
            "k_v_per_w": self.k_v_per_w.tolist(),
            "k_err_v_per_w": self.k_err.tolist(),
            "smoothing": self.smoothing,
        }


class PDPowerMeter:
    """PM100D-shaped power meter on the photodiode and the DAQ6510 monitor.

    daq: the triggered_KEIT_daq6510 server (with monitor_start/read/stop).
    calibration: a PDCalibration, or None for raw volts above dark (then
        get_power() returns volts, for diagnostics).
    average_count: readings averaged per get_power(); at 1 PLC (16.7 ms)
        20 readings take ~0.4 s.

    Call start() before anything else, measure_dark() with no light on the
    photodiode, and set_wavelength() whenever the Ti:sapph is tuned.
    """

    def __init__(self, daq, calibration=None, nplc=1.0, vrange=10.0,
                 autozero=False, average_count=20,
                 saturation_v=SATURATION_V, buffer_points=1_000_000,
                 timeout_s=DEFAULT_TIMEOUT_S):
        self.daq = daq
        self.calibration = calibration
        self.nplc = float(nplc)
        self.vrange = float(vrange)
        self.autozero = bool(autozero)
        self.average_count = max(1, int(average_count))
        self.saturation_v = float(saturation_v)
        self.buffer_points = int(buffer_points)
        self.timeout_s = float(timeout_s)

        self.dark_v = 0.0
        self.dark_std_v = float("nan")
        self.wavelength_nm = None
        self.k = None            # V/W at wavelength_nm
        self.k_note = ""

        self.last_volts = float("nan")
        self.last_saturated = False
        self.last_n = 0

        self.running = False
        self.aperture_s = self.nplc / 60.0
        self.capacity = 0
        self.starts = 0          # monitor starts so far, restarts included
        self._rel = []           # s from the monitor's first reading
        self._v = []             # volts
        self._t_first = math.inf  # perf_counter time of rel = 0 (estimate)
        self._rel_ok = True

    # ------------------------------------------------------------------
    # the monitor
    # ------------------------------------------------------------------

    def start(self):
        """(Re)start the DAQ's monitor. Clears the readings kept so far."""
        if not hasattr(self.daq, "monitor_start"):
            raise RuntimeError(
                f"The {DAQ_SERVER} server has no monitor_start setting: copy "
                "the updated triggered_KEIT_daq6510.py over the old one and "
                "restart that server in the LabRAD node.")
        aperture, capacity = self.daq.monitor_start(
            self.nplc, self.autozero, self.vrange, self.buffer_points)
        self.aperture_s = float(aperture)
        self.capacity = int(capacity)
        self._rel, self._v = [], []
        self._t_first = math.inf
        self._rel_ok = True
        self.running = True
        self.starts += 1

    def stop(self):
        if self.running:
            try:
                self.daq.monitor_stop()
            finally:
                self.running = False

    def ensure_capacity(self, fraction=0.8):
        """Restart the monitor if its buffer is more than `fraction` full.
        Call it only between measurements: a restart resets the indices
        that readings() and mark() hand out."""
        if self.running and self.capacity and (
                len(self._v) > fraction * self.capacity):
            self.start()
            return True
        return False

    def poll(self):
        """Fetch the readings taken since the last poll. Returns how many."""
        if not self.running:
            raise RuntimeError("the photodiode monitor isn't running: "
                               "call start()")
        _first, count, volts, rel = self.daq.monitor_read(0, True)
        t_after = time.perf_counter()
        count = int(count)
        if count <= 0:
            return 0
        volts = np.asarray(volts, dtype=float).ravel()[:count]
        rel = np.asarray(rel, dtype=float).ravel()
        if rel.size < count or (count > 1 and not np.any(rel[:count])):
            # No timestamps: place the batch at its arrival, one aperture
            # apart. Good enough for windows of tenths of a second.
            self._rel_ok = False
            if math.isinf(self._t_first):
                self._t_first = t_after
            end = t_after - self._t_first
            rel = end - self.aperture_s * np.arange(count)[::-1]
        else:
            rel = rel[:count]
            # The newest reading was taken before this call returned, so
            # t_after - rel[-1] is an upper bound on the time of rel = 0. The
            # smallest bound seen so far is the best estimate.
            self._t_first = min(self._t_first, t_after - float(rel[-1]))
        self._v.extend(volts.tolist())
        self._rel.extend(rel.tolist())
        return count

    def __len__(self):
        return len(self._v)

    def mark(self):
        """Poll, and return the index the next new reading will get."""
        self.poll()
        return len(self._v)

    def wait_for(self, index, timeout_s=None):
        """Poll until there is a reading with this index (i.e. index + 1
        readings in all)."""
        timeout_s = self.timeout_s if timeout_s is None else timeout_s
        deadline = time.perf_counter() + timeout_s
        while len(self._v) <= index:
            if time.perf_counter() > deadline:
                raise RuntimeError(
                    f"The photodiode monitor delivered nothing for "
                    f"{timeout_s:g} s. Check the DAQ6510 (monitor_status) "
                    "and its LAN link.")
            # Sleep about as long as the missing readings take, rather than
            # polling the DAQ in a tight loop while it measures.
            missing = index + 1 - len(self._v)
            rate = self.rate()
            per_reading = (1.0 / rate if math.isfinite(rate) and rate > 0
                           else self.aperture_s + 0.002)
            time.sleep(min(max(0.005, 0.9 * missing * per_reading), 0.5))
            self.poll()

    def readings(self, since=0, until=None):
        """(times, volts) of the readings kept, from index `since`. Times are
        on the time.perf_counter() clock."""
        rel = np.asarray(self._rel[since:until], dtype=float)
        v = np.asarray(self._v[since:until], dtype=float)
        t0 = self._t_first if math.isfinite(self._t_first) else 0.0
        return t0 + rel, v

    def rate(self):
        """Readings per second, from the last 200 timestamps kept."""
        if len(self._rel) < 3:
            return float("nan")
        rel = np.asarray(self._rel[-200:])
        return (rel.size - 1) / max(rel[-1] - rel[0], 1e-9)

    # ------------------------------------------------------------------
    # reading it
    # ------------------------------------------------------------------

    def read_volts(self, n=None):
        """Mean of n readings that all start after this call (the reading in
        progress when it's called is dropped). Sets last_volts, last_n and
        last_saturated."""
        n = self.average_count if n is None else max(1, int(n))
        first = self.mark() + 1
        self.wait_for(first + n - 1)
        v = np.asarray(self._v[first:first + n])
        self.last_volts = float(v.mean())
        self.last_n = int(v.size)
        self.last_saturated = bool(np.any(v >= self.saturation_v))
        return self.last_volts

    def to_watts(self, volts):
        """Volts to W transmitted toward the dichroic, at the wavelength
        set: (V - dark) / k. Without a calibration, volts above dark."""
        volts = np.asarray(volts, dtype=float) - self.dark_v
        if self.calibration is None:
            return volts if volts.ndim else float(volts)
        if self.k is None:
            raise RuntimeError("no wavelength set: call set_wavelength() so "
                               "the calibration can give k")
        out = volts / self.k
        return out if out.ndim else float(out)

    def measure_dark(self, duration_s=1.0):
        """The photodiode's level with no light on it -- close the AOM
        first. Sets dark_v (and dark_std_v), returns (mean, std) in V."""
        first = self.mark() + 1
        time.sleep(float(duration_s))
        self.wait_for(first + 4)
        _t, v = self.readings(first)
        self.dark_v = float(v.mean())
        self.dark_std_v = float(v.std(ddof=1)) if v.size > 1 else 0.0
        return self.dark_v, self.dark_std_v

    def level_check(self, power_w):
        """Volts the photodiode will read at this power, at the wavelength
        set (including the dark level)."""
        return float(power_w) * self.k + self.dark_v

    # ------------------------------------------------------------------
    # what the routines ask of a PM100D
    # ------------------------------------------------------------------

    def get_power(self):
        """W transmitted toward the dichroic: the mean of average_count
        fresh readings, converted with the calibration. A clipped reading
        gives a power below the real one; last_saturated says so."""
        return self.to_watts(self.read_volts())

    def set_wavelength(self, wavelength_nm):
        """Take k for this wavelength from the calibration. Returns the
        wavelength, as the PM100D server does."""
        self.wavelength_nm = float(wavelength_nm)
        if self.calibration is not None:
            self.k, self.k_note = self.calibration.k_at(self.wavelength_nm)
            if self.k_note:
                print(f"  [photodiode] {self.k_note}")
        return self.wavelength_nm

    def get_wavelength(self):
        return self.wavelength_nm

    def set_average_count(self, count):
        self.average_count = max(1, int(count))
        return self.average_count

    def settings(self):
        """For a data file."""
        return {
            "daq_server": DAQ_SERVER,
            "nplc": self.nplc,
            "vrange_v": self.vrange,
            "autozero": self.autozero,
            "average_count": self.average_count,
            "saturation_v": self.saturation_v,
            "aperture_s": self.aperture_s,
            "buffer_capacity": self.capacity,
            "readings_per_s": self.rate(),
            "timestamps_from_daq": self._rel_ok,
        }


def load_data(file):
    """A saved data file, from the path to its .txt file (with or without the
    extension), or from its name through the data manager."""
    path = Path(str(file))
    for candidate in (path, path.with_suffix(".txt")):
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    try:
        from utils import data_manager as dm
        return dm.get_raw_data(str(file))
    except Exception as err:
        raise RuntimeError(
            f"Couldn't load {file}: give the full path to its .txt file "
            f"({err!r})") from err


def binned(t, y, width_s):
    """Means of y in consecutive time bins of width_s, and the bins' mean
    times. For saving a long trace compactly."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.size == 0:
        return np.zeros(0), np.zeros(0)
    idx = np.floor((t - t[0]) / float(width_s)).astype(int)
    counts = np.bincount(idx)
    used = counts > 0
    tb = np.bincount(idx, weights=t)[used] / counts[used]
    yb = np.bincount(idx, weights=y)[used] / counts[used]
    return tb, yb


def show_smoothing(file, smooth_nm=None, degree=None):
    """Plot a calibration's measured k with the smoothed curve, and how far
    each measured point sits from it, in %: for checking the smoothing or
    choosing smooth_nm. Points left out of the smoothing are red crosses.
    Says on the plot whether the counts routine would use the smoothed k.
    Returns (the PDCalibration load() gives, the figure).

        from utils import pd_power_meter as pdm
        pdm.show_smoothing(r"G:\\...\\...-tisapph-pd-calibration.txt")
    """
    import matplotlib.pyplot as plt

    cal = PDCalibration.load(file, smooth_nm=smooth_nm, degree=degree)
    data = load_data(file)
    wl = np.asarray(data["wavelength_nm"], dtype=float)
    k = np.asarray(data["k_v_per_w"], dtype=float)
    ok = np.asarray(data.get("ok", [True] * wl.size), dtype=bool)
    s = cal.smoothing
    if s:
        curve, _info = smooth_k(wl, k, s["smooth_nm"], s["degree"], usable=ok,
                                pair_scatter=data.get("k_pair_scatter"))
        left = np.isin(wl, [w for w, _ in s["left_out"]])
        used = s.get("used") == "smoothed" and s.get("smoothed_points")
        label = (f"smoothed over {s['smooth_nm']:g} nm"
                 + (" (used)" if used else
                    " (NOT used: k taken as measured)"))
    else:
        curve, left, used = np.full(wl.size, np.nan), ~ok, False
        label = None
    off = 100 * (k / curve - 1)

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                 gridspec_kw={"height_ratios": [1.3, 1]})
    ax.plot(wl[~left], k[~left], "o", ms=3, label="measured")
    if left.any():
        ax.plot(wl[left], k[left], "x", color="red", ms=7, mew=1.5,
                label="left out of the smoothing")
    if label:
        ax.plot(wl, curve, "-" if used else "--", lw=2, label=label)
    ax.set_ylabel("k = (V - dark) / P  (V/W)")
    ax.set_title(Path(str(file)).name, fontsize=10)
    ax.legend(fontsize=8)
    bx.axhline(0, color="gray", lw=1)
    bx.plot(wl[~left], off[~left], "o", ms=3)
    if left.any():
        bx.plot(wl[left], off[left], "x", color="red", ms=7, mew=1.5)
    bx.set_ylabel("measured / smoothed - 1  (%)")
    bx.set_xlabel("wavelength (nm)")
    fig.tight_layout()
    plt.show(block=False)
    return cal, fig