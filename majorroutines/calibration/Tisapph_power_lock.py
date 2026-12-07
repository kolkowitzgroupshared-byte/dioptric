# """
# tisapph_power_lock

# Holds the Ti:sapph power at a target while the wavelength changes. The beam
# goes through a half-wave plate on the KDC101 rotation stage
# (motor_THOR_kdc101), a PBS, then a dichroic. Turning the plate sets how much
# the PBS transmits. The cryo PM100D (power_meter_THOR_pm100d_cryo) reads the
# dichroic's reflection leak, and the leak calibration (below) converts that
# reading to the power between the PBS and the dichroic. The target and every
# power reported are that power, before the dichroic.

# At each wavelength, in order:
#   1. tune the Ti:sapph, and set the meter's correction wavelength to match;
#   2. take the target power for this wavelength, and from the leak calibration
#      the reading the meter should then show;
#   3. turn the plate to the angle the plate calibration gives for that
#      reading, and read the meter there;
#   4. fine-tune: correct the angle from each reading until it is within
#      `tolerance` of the target.

# HOW THE ANGLE IS FOUND
# ----------------------
# Behind a PBS, the power through a half-wave plate at angle theta is
#     P(theta) = C + D cos(4 (theta - theta_max)),
# which repeats every 90 degrees: full transmission at theta_max, the minimum 45
# degrees later. A new wavelength scales C and D with the laser power but leaves
# theta_max in place, because the polarization coming in sets it. Where the
# plate isn't exactly half-wave, the minimum only gets shallower.

# So the run starts with a plate calibration: the plate turns through 90
# degrees and the readings are fit with that curve. After that the plate stays
# between theta_max and theta_max + 45, where each target has one angle. In
# u = cos(4 (theta - theta_max)), which runs from 1 at full transmission to -1 at
# the minimum, the curve is a straight line, P = C + D u, so the loop aims along
# straight lines in u. At each wavelength, the first move uses the last line
# found (the plate calibration's, at first) rescaled through the first reading,
# which is taken where the last wavelength ended. After that it uses a line
# through two readings: the nearest on either side of the target once there are
# both. That picks up both the new laser power and the new depth of the
# minimum, which changes with wavelength. Each reading also boxes the answer in
# from one side, and no move leaves the box, so the loop converges even where
# the curve is off, e.g. if theta_max shifts with wavelength.

# The loop stops at the first reading within `tolerance` of the target (status
# "ok"), or with one of:
#   above_max    the target needs more than full transmission gives at this
#                wavelength; the plate stays at full transmission.
#   below_min    the target is below what the PBS still passes at the minimum.
#   resolution   the readings box the angle in tighter than the stage can step;
#                the plate goes back to the best reading.
#   max_moves    out of moves; the plate goes back to the best reading.

# Two things limit how well this can work. The target has to be reachable at
# every wavelength: keep it under the lowest point of tisapph_power_vs_wavelength
# taken between the PBS and the dichroic with the plate at full transmission.
# And a target that is a small fraction of the laser power puts the plate near
# its minimum, where a tiny angle error is a large fraction of the power and
# the PBS's floor is close.

# LEAK CALIBRATION
# ----------------
# The leak is a small, wavelength-dependent fraction of the power reaching the
# dichroic: roughly 0.1 to 1.7 % over 725-950 nm in the 2026_10_13 runs. It
# comes from two tisapph_power_vs_wavelength runs over the same wavelengths:
# one with the meter between the PBS and the dichroic (LEAK_CAL_INPUT), and
# one with it on the leak, where it sits for this routine (LEAK_CAL_LEAK). The
# fraction is the leak run's power over the input run's, point by point.

# Both runs also carry the Ti:sapph's own point-to-point power pattern (about
# 8 % rms, with a period near 2 nm), which only partly repeats from one run to
# the next, so the bare ratio jumps by about 5 % between neighbouring points.
# The dichroic's own features are 5 nm wide and more, so the ratio is smoothed
# over LEAK_SMOOTH_NM: a 3-point median, then a cubic Savitzky-Golay fit,
# which keeps those features and drops most of the jumps. leak_smooth_nm=0
# uses the bare ratio instead. Expect the converted power to be good to a few
# percent, worse at the blue end, where the dichroic's ripple is sharpest.

# To redo it, take both runs back to back, with the same sweep settings and
# the plate untouched in between: the ratio assumes the same power reached the
# dichroic in both. Then put their file names in LEAK_CAL_INPUT and
# LEAK_CAL_LEAK. The leak also depends on polarization, which the PBS fixes,
# except with the plate near its minimum, where the PBS's own leak of the
# other polarization becomes a real part of what it passes. The power this
# routine reports goes through the same ratio it aims with, so it can't show
# an error in the ratio. To check the whole chain, set the power at a
# wavelength or two, then move the meter back between the PBS and the dichroic
# and compare with the target.

# LIGHT PATH
# ----------
# As in tisapph_power_vs_wavelength: if the meter sits after the Ti:sapph AOM,
# pass aom_channels=[TISAPPH_AOM_CHANNEL] to hold it open. The pulse streamer is
# reset at the end, which closes it. The plate calibration turns the plate
# through full transmission, so everything after the PBS briefly gets the
# laser's full power.

# FROM ANOTHER ROUTINE
# --------------------
#     ratio, _ = leak_ratio()             # the leak's fraction, by wavelength
#     lock = HwpPowerLock(getattr(cxn, POWER_METER), getattr(cxn, MOTOR))
#     lock.calibrate()                    # once, with the laser on
#     # then at each wavelength, after tuning the Ti:sapph, setting the meter's
#     # wavelength and waiting for both to settle:
#     result = lock.set_power(target_w * ratio(wavelength_nm))
#     # result["status"] is "ok" on target; its powers are meter readings
# """

# import json
# import time
# import traceback
# from collections import Counter
# from pathlib import Path

# import labrad
# import matplotlib.pyplot as plt
# import numpy as np
# from scipy.ndimage import median_filter
# from scipy.signal import savgol_filter

# import utils.kplotlib as kpl
# import utils.tool_belt as tb
# from utils import data_manager as dm

# POWER_METER = "power_meter_THOR_pm100d_cryo"
# MOTOR = "motor_THOR_kdc101"

# # Pulse streamer digital channel that opens the Ti:sapph AOM, the one
# # do_pulse_gen_constant opens.
# TISAPPH_AOM_CHANNEL = 3

# # Rewrite the data file every this many points, and at the end. Each save is
# # a complete file, so this only bounds what an outright crash can lose.
# SAVE_EVERY = 25

# # Readings in the calibration turn, evenly spaced over 90 degrees.
# CALIBRATION_POINTS = 18

# # Wait after each plate move before reading. Enough for a photodiode head; a
# # thermal head needs a few of its time constants, i.e. seconds.
# MOTOR_SETTLE_S = 0.3

# # The loop never aims closer than this to an angle it has already read: about
# # the stage's minimum incremental motion (see its spec sheet). If the stage
# # makes smaller moves reliably, lowering it lets the loop get closer on steep
# # parts of the curve; the angles it reached are saved under "tries".
# MIN_STEP_DEG = 0.03

# # Plate moves per wavelength before settling for the best reading.
# MAX_MOVES = 8

# # The leak calibration's two tisapph_power_vs_wavelength runs, by file name or
# # by the full path to each .txt file: the meter between the PBS and the
# # dichroic, then on the dichroic's leak. See the module docstring.
# LEAK_CAL_INPUT = r"G:\nvdata\pc_cryo\branch_master\Tisapph_power_vs_wavelength\2026_11\2026_11_18-17_37_04-tisapph-power-vs-wavelength"
# LEAK_CAL_LEAK = r"G:\nvdata\pc_cryo\branch_master\Tisapph_power_vs_wavelength\2026_11\2026_11_18-17_52_24-tisapph-power-vs-wavelength"


# # Smoothing of the leak calibration, in nm; 0 for the bare ratio. 3 nm keeps
# # the dichroic's features and drops the Ti:sapph's point-to-point pattern.
# # LEAK_SMOOTH_NM = 3.0
# LEAK_SMOOTH_NM = 2.0


# class HwpPowerLock:
#     """Sets the power after the PBS by turning the half-wave plate in front of
#     it, as the module docstring describes.

#     Args:
#         pm, motor: the power meter and motor servers.
#         tolerance: how close to the target counts as there, as a fraction of
#             the target.
#         readings_per_step: meter readings averaged at each angle tried.
#     """

#     def __init__(self, pm, motor, tolerance=0.01, readings_per_step=5):
#         self.pm = pm
#         self.motor = motor
#         self.tolerance = float(tolerance)
#         self.readings_per_step = int(readings_per_step)
#         self.fit = None    # set by calibrate()
#         self.shape = None  # (C, D) of the last line found, set by calibrate()
#         self.angle = float(motor.get_position())

#     # ------------------------------------------------------------------
#     # calibration
#     # ------------------------------------------------------------------

#     def calibrate(self, min_power_w=10e-9):
#         """Turn the plate through one 90-degree period, reading at evenly
#         spaced angles, and fit the curve from the module docstring in its
#         linear form, P = a + b cos(4 theta) + c sin(4 theta). Keeps the fit
#         for set_power and returns it, with the readings.

#         min_power_w: the light check. If no reading on the turn reaches it,
#             the light isn't getting to the meter, and this raises.
#         """
#         angles = np.empty(CALIBRATION_POINTS)
#         powers = np.empty(CALIBRATION_POINTS)
#         for i in range(CALIBRATION_POINTS):
#             self._move(i * 90.0 / CALIBRATION_POINTS)
#             angles[i] = self.angle
#             powers[i] = self._read()
#         if powers.max() < min_power_w:
#             raise RuntimeError(
#                 f"At most {powers.max():.3g} W on the meter over the "
#                 f"calibration turn, below min_power_w = {min_power_w:.3g} W: "
#                 "the Ti:sapph light isn't reaching it. Check the shutter, "
#                 "that the meter is in the beam (on the dichroic's leak), and, "
#                 "if it sits after the AOM, aom_channels."
#             )

#         x = np.deg2rad(4 * angles)
#         basis = np.column_stack([np.ones_like(x), np.cos(x), np.sin(x)])
#         coeffs = np.linalg.lstsq(basis, powers, rcond=None)[0]
#         offset, b, c = (float(v) for v in coeffs)
#         amplitude = float(np.hypot(b, c))
#         if amplitude < 0.2 * offset:
#             raise RuntimeError(
#                 "Turning the plate only moves the power between "
#                 f"{(offset - amplitude) * 1e3:.4g} and "
#                 f"{(offset + amplitude) * 1e3:.4g} mW. Check that the stage "
#                 "turns the plate, and that the meter reads what the PBS "
#                 "transmits."
#             )
#         fit = {
#             "max_angle_deg": float(np.rad2deg(np.arctan2(c, b)) / 4 % 90),
#             "offset_w": offset,
#             "amplitude_w": amplitude,
#             "full_power_w": offset + amplitude,
#             "minimum_power_w": offset - amplitude,
#             "residual_rms_w": float(
#                 np.sqrt(np.mean((powers - basis @ coeffs) ** 2))),
#             "angles_deg": angles.tolist(),
#             "powers_w": powers.tolist(),
#         }
#         self.fit = fit
#         self.shape = (offset, amplitude)  # the line set_power aims with first
#         print(f"plate calibration: full transmission at "
#               f"{fit['max_angle_deg']:.2f} deg, meter "
#               f"{_fmt_w(fit['full_power_w'])}; minimum at "
#               f"{fit['max_angle_deg'] + 45:.2f} deg, meter "
#               f"{_fmt_w(fit['minimum_power_w'])}")
#         if fit["residual_rms_w"] > 0.1 * amplitude:
#             print(f"  [warning] the readings stray "
#                   f"{100 * fit['residual_rms_w'] / amplitude:.0f} % of the "
#                   "swing from the fitted curve: check for clipping or a "
#                   "moving beam. Carrying on, since the loop corrects from "
#                   "readings, but expect more moves.")
#         return fit

#     # ------------------------------------------------------------------
#     # setting the power
#     # ------------------------------------------------------------------

#     def set_power(self, target_w):
#         """Turn the plate until the meter reads target_w (W) within the
#         tolerance. Returns the status (see the module docstring), the angle
#         the plate ended at and the reading there, the moves made, and every
#         angle tried with its reading."""
#         if self.fit is None:
#             raise RuntimeError("Run calibrate() before set_power().")
#         target_w = float(target_w)
#         tol = self.tolerance * target_w
#         # Readings as (u, power): the latest under and over the target.
#         below = above = None
#         tries = []     # (angle, power) for every angle tried
#         fitted = None  # the latest line through two readings
#         moves = 0
#         status = "max_moves"
#         while True:
#             power = self._read()
#             u = self._u(self.angle)
#             tries.append((self.angle, power))
#             error = power - target_w
#             if abs(error) <= tol:
#                 status = "ok"
#                 break
#             # Power rises with u: too much puts the answer at a smaller u, too
#             # little at a larger one. A reading that contradicts the latest
#             # one on the other side (drift, noise) replaces it.
#             if error > 0:
#                 if self._from_full(self.angle) >= 45.0 - MIN_STEP_DEG:
#                     status = "below_min"
#                     break
#                 above = (u, power)
#                 if below is not None and below[0] >= u:
#                     below = None
#             else:
#                 if self._from_full(self.angle) <= MIN_STEP_DEG:
#                     status = "above_max"
#                     break
#                 below = (u, power)
#                 if above is not None and above[0] <= u:
#                     above = None
#             if moves == MAX_MOVES:
#                 break

#             # Aim along a line through the readings on either side of the
#             # target once there are both, else through the last two if they
#             # differ by more than the tolerance; failing that, along the last
#             # line found, rescaled to pass through this reading.
#             line = None
#             if below is not None and above is not None:
#                 line = _line_through(below, above)
#             elif len(tries) >= 2 and abs(tries[-2][1] - power) > tol:
#                 line = _line_through((self._u(tries[-2][0]), tries[-2][1]),
#                                      (u, power))
#             if line is not None:
#                 fitted = line
#             else:
#                 line = self._rescaled(u, power)
#             offset, slope = line
#             u_next = float(np.clip((target_w - offset) / slope, -1.0, 1.0))
#             # Stay inside the box the readings make.
#             u_low = below[0] if below is not None else -1.0
#             u_high = above[0] if above is not None else 1.0
#             if not u_low <= u_next <= u_high:
#                 u_next = (u_low + u_high) / 2
#             # In angles the box runs from the reading over the target (smaller
#             # angle) to the one under it. A new reading closer than
#             # MIN_STEP_DEG to one already taken tells nothing new, since the
#             # stage can't place it reliably, so stay that far inside where
#             # the box has readings. No room left means the readings have
#             # pinned the angle as closely as the stage can.
#             smallest = self._angle(u_high)
#             largest = self._angle(u_low)
#             if above is not None:
#                 smallest += MIN_STEP_DEG
#             if below is not None:
#                 largest -= MIN_STEP_DEG
#             if smallest > largest:
#                 status = "resolution"
#                 break
#             angle = float(np.clip(self._angle(u_next), smallest, largest))
#             self._move(angle)
#             moves += 1

#         if fitted is not None:
#             self.shape = fitted  # aims the next wavelength's first move
#         best = len(tries) - 1
#         if status in ("resolution", "max_moves"):
#             best = int(np.argmin([abs(p - target_w) for _, p in tries]))
#             if best != len(tries) - 1:
#                 self._move(tries[best][0])
#                 moves += 1
#         return {
#             "status": status,
#             "angle_deg": self.angle,
#             "power_w": tries[best][1],
#             "moves": moves,
#             "angles_deg": [a for a, _ in tries],
#             "powers_w": [p for _, p in tries],
#         }

#     # ------------------------------------------------------------------
#     # helpers
#     # ------------------------------------------------------------------

#     def _u(self, angle_deg):
#         """u = cos(4 (theta - theta_max)): 1 at full transmission, -1 at the
#         minimum."""
#         return float(np.cos(np.deg2rad(4 * (angle_deg
#                                             - self.fit["max_angle_deg"]))))

#     def _angle(self, u):
#         """The angle with this u on the working range, theta_max to
#         theta_max + 45."""
#         return self.fit["max_angle_deg"] + float(
#             np.rad2deg(np.arccos(np.clip(u, -1.0, 1.0)))) / 4

#     def _from_full(self, angle_deg):
#         """Degrees from the nearest full-transmission angle, 0 to 45."""
#         return abs((angle_deg - self.fit["max_angle_deg"] + 45.0) % 90.0
#                    - 45.0)

#     def _rescaled(self, u, power_w):
#         """The last line found, scaled to pass through (u, power_w). A reading
#         of 0 or less gives a line that sends the plate to full transmission."""
#         offset, slope = self.shape
#         # Near the minimum the line's value is least certain: don't rescale by
#         # less than 1 % of its full-transmission power.
#         here = max(offset + slope * u, 0.01 * (offset + slope))
#         scale = max(power_w, 1e-15) / here
#         return offset * scale, slope * scale

#     def _move(self, angle_deg):
#         self.angle = float(self.motor.move_to(float(angle_deg)))
#         time.sleep(MOTOR_SETTLE_S)

#     def _read(self):
#         """Mean of readings_per_step readings, in W."""
#         return float(np.mean([self.pm.get_power()
#                               for _ in range(self.readings_per_step)]))


# def _line_through(a, b):
#     """The line P = C + D u through two (u, power) readings, as (C, D), or None
#     if it doesn't rise with u (readings too close to tell apart)."""
#     (u1, p1), (u2, p2) = a, b
#     if u1 == u2:
#         return None
#     slope = (p1 - p2) / (u1 - u2)
#     if slope <= 0:
#         return None
#     return p1 - slope * u1, slope


# def leak_ratio(input_file=LEAK_CAL_INPUT, leak_file=LEAK_CAL_LEAK,
#                smooth_nm=LEAK_SMOOTH_NM):
#     """The leak calibration: the meter's reading on the dichroic's leak as a
#     fraction of the power between the PBS and the dichroic, from the two runs
#     described in the module docstring.

#     Returns (ratio, record). ratio(wavelength_nm) gives the fraction at any
#     wavelength the runs cover, interpolated between their points, and raises
#     outside them. record holds the calibration, for the data file.
#     """
#     runs = [_load_data(f) for f in (input_file, leak_file)]
#     wavelengths = np.asarray(runs[0]["wavelength_nm"], dtype=float)
#     other = np.asarray(runs[1]["wavelength_nm"], dtype=float)
#     if other.shape != wavelengths.shape or not np.allclose(other, wavelengths):
#         raise ValueError(
#             f"The leak calibration's runs, {input_file} and {leak_file}, "
#             "must cover the same wavelengths, point for point."
#         )
#     bare = (np.asarray(runs[1]["mean_power_w"], dtype=float)
#             / np.asarray(runs[0]["mean_power_w"], dtype=float))
#     good = np.isfinite(bare) & (bare > 0)  # unfinished points are NaN
#     order = np.argsort(wavelengths[good])
#     wavelengths, bare = wavelengths[good][order], bare[good][order]

#     # Smooth in log: the ratio spans a decade, and its errors are relative.
#     log_ratio = np.log(bare)
#     if smooth_nm:
#         step = np.median(np.diff(wavelengths))
#         points = max(5, int(round(smooth_nm / step)) | 1)  # odd, >= 5
#         log_ratio = savgol_filter(
#             median_filter(log_ratio, 3, mode="nearest"), points, 3)
#     low, high = wavelengths[0], wavelengths[-1]

#     def ratio(wavelength_nm):
#         nm = np.asarray(wavelength_nm, dtype=float)
#         outside = nm[(nm < low - 1e-6) | (nm > high + 1e-6)]
#         if outside.size:
#             raise ValueError(
#                 f"{outside.flat[0]:.2f} nm is outside the leak calibration's "
#                 f"{low:.2f}-{high:.2f} nm."
#             )
#         return np.exp(np.interp(nm, wavelengths, log_ratio))

#     record = {
#         "input_file": str(input_file),
#         "leak_file": str(leak_file),
#         "smooth_nm": float(smooth_nm or 0),
#         "wavelength_nm": wavelengths.tolist(),
#         "ratio_bare": bare.tolist(),
#         "ratio": np.exp(log_ratio).tolist(),
#     }
#     return ratio, record


# def _load_data(file):
#     """A saved data file, from the path to its .txt file, or from its name
#     through the data manager."""
#     path = Path(str(file))
#     for candidate in (path, path.with_suffix(".txt")):
#         if candidate.is_file():
#             return json.loads(candidate.read_text(encoding="utf-8"))
#     try:
#         return dm.get_raw_data(str(file))
#     except Exception as err:
#         raise RuntimeError(
#             f"Couldn't load {file} through the data manager ({err!r}). Put "
#             "the full path to its .txt file in LEAK_CAL_INPUT / LEAK_CAL_LEAK "
#             "instead."
#         ) from err


# def _fmt_w(power_w):
#     """A power in W as text, in W, mW, uW or nW, whichever reads best."""
#     for scale, unit in ((1.0, "W"), (1e-3, "mW"), (1e-6, "uW")):
#         if abs(power_w) >= scale:
#             return f"{power_w / scale:#.4g}".rstrip(".") + f" {unit}"
#     return f"{power_w / 1e-9:#.4g}".rstrip(".") + " nW"


# def _curve(fit, angle_deg):
#     """The calibration curve: power, in W, at the given plate angle(s)."""
#     return fit["offset_w"] + fit["amplitude_w"] * np.cos(
#         np.deg2rad(4 * (np.asarray(angle_deg) - fit["max_angle_deg"])))


# def main(
#     wavelength_start_nm,
#     wavelength_stop_nm,
#     target_power_w,
#     num_steps=600,
#     tolerance=0.01,
#     readings_per_step=5,
#     num_readings=10,
#     average_count=20,
#     settle_s=1,
#     recalibrate_every=None,
#     aom_channels=None,
#     min_power_w=1e-9,
#     leak_calibration=(LEAK_CAL_INPUT, LEAK_CAL_LEAK),
#     leak_smooth_nm=LEAK_SMOOTH_NM,
#     do_plot=True,
#     do_save=True,
# ):
#     """Sweep the Ti:sapph, holding the power between the PBS and the dichroic
#     at the target at every wavelength.

#     Args:
#         wavelength_start_nm, wavelength_stop_nm, num_steps: the sweep, taken
#             in order, both ends included.
#         target_power_w: the power to hold between the PBS and the dichroic,
#             in W: one number for every wavelength, one per wavelength, or a
#             function of the wavelength in nm, e.g. lambda nm: 1e-3 * 800 / nm
#             for a constant photon rate.
#         tolerance: how close counts as there, as a fraction of the target.
#             Keep it above the scatter printed for each point, or the loop
#             chases noise and ends on max_moves.
#         readings_per_step: meter readings averaged at each angle the loop
#             tries.
#         num_readings: readings kept at each wavelength once the plate is set,
#             at least 2 so each point has a scatter.
#         average_count: samples the meter averages into each reading, about
#             3 ms each on the PM100D.
#         settle_s: wait after each wavelength change, for the Ti:sapph and the
#             meter.
#         recalibrate_every: repeat the calibration turn every this many points,
#             in case the curve shifts over the sweep. None calibrates once, at
#             the first wavelength.
#         aom_channels: pulse streamer digital channel(s) of the Ti:sapph AOM,
#             held high to keep it open for the scan. None leaves the AOM alone,
#             for a meter that sits before it.
#         min_power_w: the light check, on the meter: less than this on the
#             leak at full transmission stops the run.
#         leak_calibration: the leak calibration's two runs, (input, leak), by
#             file name or path; see the module docstring. None if the meter
#             reads the power directly, with no dichroic.
#         leak_smooth_nm: smoothing of the leak calibration, in nm; 0 for the
#             bare point-by-point ratio.

#     Returns the same dict that is saved.
#     """
#     wavelengths = np.linspace(float(wavelength_start_nm),
#                               float(wavelength_stop_nm), int(num_steps))
#     n_pts = int(wavelengths.size)
#     targets = _targets(target_power_w, wavelengths)
#     num_readings = int(num_readings)
#     if num_readings < 2:
#         raise ValueError("num_readings must be at least 2, for a scatter")
#     if recalibrate_every is not None and int(recalibrate_every) < 1:
#         raise ValueError("recalibrate_every must be at least 1, or None")
#     aom = ([] if aom_channels is None
#            else np.atleast_1d(aom_channels).astype(int).tolist())
#     # The meter reads the dichroic's leak, a known fraction of the power
#     # before the dichroic at each wavelength, so the loop aims the meter at
#     # target * fraction. Raises now if the sweep leaves the calibration.
#     if leak_calibration is None:
#         ratios, leak_record = np.ones(n_pts), None
#     else:
#         ratio, leak_record = leak_ratio(*leak_calibration,
#                                         smooth_nm=leak_smooth_nm)
#         ratios = np.atleast_1d(ratio(wavelengths))
#     meter_targets = targets * ratios

#     tb.reset_cfm()
#     kpl.init_kplotlib()
#     tisapph = tb.get_server_tisapph()
#     pulsegen_server = tb.get_server_pulse_streamer()
#     cxn = labrad.connect()

#     record = {
#         "meter_wavelength_nm": np.full(n_pts, np.nan),
#         "plate_angle_deg": np.full(n_pts, np.nan),
#         # the meter's own readings, on the leak
#         "meter_powers_w": np.full((n_pts, num_readings), np.nan),
#         "reading_times_s": np.full((n_pts, num_readings), np.nan),
#         "status": [None] * n_pts,
#         "moves": [None] * n_pts,
#         # every angle the loop tried at each wavelength, with its meter reading
#         "tries": [None] * n_pts,
#     }
#     calibrations = []
#     settings = {
#         "tolerance": float(tolerance),
#         "readings_per_step": int(readings_per_step),
#         "num_readings": num_readings,
#         "average_count": int(average_count),
#         "settle_s": float(settle_s),
#         "recalibrate_every": recalibrate_every,
#         "aom_channels": aom,
#         "motor_settle_s": MOTOR_SETTLE_S,
#         "min_step_deg": MIN_STEP_DEG,
#         "max_moves": MAX_MOVES,
#         "leak_smooth_nm": float(leak_smooth_nm or 0),
#     }
#     timestamp = dm.get_time_stamp()
#     out_path = dm.get_file_path(__file__, timestamp, "tisapph-power-lock")

#     print("=" * 68)
#     print(f"Ti:sapph POWER LOCK   {wavelengths[0]:.3f} -> "
#           f"{wavelengths[-1]:.3f} nm, {n_pts} points")
#     print("=" * 68)
#     if np.ptp(targets) == 0:
#         print(f"target    = {_fmt_w(targets[0])} between the PBS and the "
#               "dichroic")
#     else:
#         print(f"target    = {_fmt_w(targets.min())} to "
#               f"{_fmt_w(targets.max())} between the PBS and the dichroic")
#     if leak_record is None:
#         print("leak      = none: the meter reads that power directly")
#     else:
#         print(f"leak      = {100 * ratios.min():.3g} to "
#               f"{100 * ratios.max():.3g} % of it on the meter, smoothed over "
#               f"{leak_smooth_nm:g} nm")
#     print(f"tolerance = {100 * tolerance:.3g} % of target, "
#           f"{readings_per_step} readings per try, up to {MAX_MOVES} moves")
#     print(f"readings  = {num_readings} per point   settle = {settle_s} s")
#     print(f"AOM       = "
#           f"{'held open on channel(s) ' + str(aom) if aom else 'left alone'}")
#     if do_save:
#         print(f"saving to  {out_path}")
#     else:
#         print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

#     fig = axes = None
#     points_done = 0
#     t0 = time.time()
#     tb.init_safe_stop()
#     try:
#         pm = getattr(cxn, POWER_METER)
#         motor = getattr(cxn, MOTOR)
#         # Fail now, not at point 437, if the sensor doesn't cover the sweep.
#         pm.set_wavelength(float(wavelengths.max()))
#         pm.set_wavelength(float(wavelengths.min()))
#         settings["average_count"] = int(
#             pm.set_average_count(int(average_count)))
#         print(f"meter     = averaging {settings['average_count']} samples "
#               "per reading")
#         if aom:
#             # Digital channels high, no analog outputs, as in
#             # do_pulse_gen_constant.
#             pulsegen_server.constant(aom, [], [])
#         lock = HwpPowerLock(pm, motor, tolerance, readings_per_step)
#         if do_plot:
#             fig, axes = _build_figure()

#         t0 = time.time()
#         for i, (wavelength, target) in enumerate(zip(wavelengths, targets)):
#             if tb.safe_stop():
#                 print("\n[STOPPED] user interrupt")
#                 break
#             # 1. Tune the Ti:sapph, and the meter's correction to match.
#             tisapph.set_wavelength_nm(float(wavelength))
#             record["meter_wavelength_nm"][i] = pm.set_wavelength(
#                 float(wavelength))
#             time.sleep(settle_s)
#             if i == 0 or (recalibrate_every
#                           and i % int(recalibrate_every) == 0):
#                 print(f"\ncalibrating the plate at {wavelength:.3f} nm...")
#                 fit = lock.calibrate(min_power_w)
#                 print(f"  before the dichroic: "
#                       f"{_fmt_w(fit['full_power_w'] / ratios[i])} at full "
#                       f"transmission, "
#                       f"{_fmt_w(fit['minimum_power_w'] / ratios[i])} at the "
#                       "minimum\n")
#                 calibrations.append({"point": i,
#                                      "wavelength_nm": float(wavelength),
#                                      "leak_ratio": float(ratios[i]), **fit})

#             # 2-4. Turn the plate until the meter shows the target's share of
#             # the leak, then fine-tune.
#             result = lock.set_power(meter_targets[i])
#             if (result["status"] == "above_max"
#                     and result["power_w"] < min_power_w):
#                 raise RuntimeError(
#                     f"Only {result['power_w']:.3g} W on the meter at full "
#                     f"transmission at "
#                     f"{wavelength:.3f} nm, below min_power_w = "
#                     f"{min_power_w:.3g} W: the light is gone. Check the "
#                     "shutter and the Ti:sapph."
#                 )
#             record["plate_angle_deg"][i] = result["angle_deg"]
#             record["status"][i] = result["status"]
#             record["moves"][i] = result["moves"]
#             record["tries"][i] = {"angle_deg": result["angles_deg"],
#                                   "power_w": result["powers_w"]}
#             for k in range(num_readings):
#                 record["meter_powers_w"][i, k] = pm.get_power()
#                 record["reading_times_s"][i, k] = time.time() - t0
#             points_done = i + 1

#             meter = record["meter_powers_w"][i]
#             mean = meter.mean() / ratios[i]  # back before the dichroic
#             spread = 100 * meter.std(ddof=1) / abs(meter.mean())
#             left = (time.time() - t0) / points_done * (n_pts - points_done)
#             off = 100 * (mean - target) / target
#             print(f"  [{points_done:>4d}/{n_pts}] {wavelength:8.3f} nm  "
#                   f"{mean * 1e3:9.4f} mW ({off:+6.2f} %, +/- {spread:4.2f} %)"
#                   f"  meter {_fmt_w(meter.mean()):>10s}  plate "
#                   f"{result['angle_deg']:7.3f} deg  {result['moves']} moves  "
#                   f"{result['status']}  ~{left / 60:.0f} min left")
#             if do_plot:
#                 _update_figure(axes, calibrations[-1],
#                                wavelengths[:points_done],
#                                targets[:points_done],
#                                record["meter_powers_w"][:points_done]
#                                / ratios[:points_done, None],
#                                record["plate_angle_deg"][:points_done],
#                                record["status"][:points_done], tolerance)
#             if do_save and points_done % SAVE_EVERY == 0:
#                 _save(_package(timestamp, wavelengths, targets, ratios,
#                                leak_record, record, calibrations,
#                                points_done, settings, time.time() - t0),
#                       out_path)

#     except KeyboardInterrupt:
#         print("\ninterrupted -- saving what we have")
#     finally:
#         if aom:
#             try:
#                 pulsegen_server.reset()  # closes the AOM, as in
#             except Exception:            # do_pulse_gen_constant
#                 print(traceback.format_exc())
#         tb.reset_cfm()
#         tb.reset_safe_stop()
#         cxn.disconnect()
#         raw = _package(timestamp, wavelengths, targets, ratios, leak_record,
#                        record, calibrations, points_done, settings,
#                        time.time() - t0)
#         if points_done:
#             counts = Counter(record["status"][:points_done])
#             print("\nstatus: " + ", ".join(f"{n} {s}" for s, n in
#                                            counts.most_common()))
#         if do_save and points_done:
#             _save(raw, out_path, fig)
#             print(f"Saved {points_done}/{n_pts} points to {out_path}")

#     return raw


# def _targets(target_power_w, wavelengths):
#     """The target power, in W, at each wavelength."""
#     if callable(target_power_w):
#         targets = np.array([float(target_power_w(float(nm)))
#                             for nm in wavelengths])
#     else:
#         targets = np.asarray(target_power_w, dtype=float)
#         if targets.ndim == 0:
#             targets = np.full(wavelengths.size, float(targets))
#     if targets.shape != wavelengths.shape:
#         raise ValueError(f"target_power_w gives {targets.size} targets for "
#                          f"{wavelengths.size} wavelengths")
#     if not np.all(targets > 0):
#         raise ValueError("target_power_w must be positive, in W")
#     return targets


# def _package(timestamp, wavelengths, targets, ratios, leak_record, record,
#              calibrations, points_done, settings, elapsed_s):
#     """One flat dict with everything needed to re-analyse offline. Points not
#     measured are NaN, or None for status, moves and tries. Powers are between
#     the PBS and the dichroic, except meter_*, tries and calibrations, which
#     are the meter's readings on the leak: divide by leak_ratio to convert."""
#     meter = record["meter_powers_w"]
#     powers = meter / ratios[:, None]
#     mean = np.full(wavelengths.size, np.nan)
#     std = np.full(wavelengths.size, np.nan)
#     mean[:points_done] = powers[:points_done].mean(axis=1)
#     std[:points_done] = powers[:points_done].std(axis=1, ddof=1)
#     return {
#         "timestamp": timestamp,
#         "routine": "tisapph_power_lock",
#         "power_meter": POWER_METER,
#         "motor": MOTOR,
#         "wavelength_nm": wavelengths.tolist(),
#         "target_power_w": targets.tolist(),
#         # the meter's reading per W between the PBS and the dichroic
#         "leak_ratio": ratios.tolist(),
#         "meter_target_w": (targets * ratios).tolist(),
#         "meter_wavelength_nm": record["meter_wavelength_nm"].tolist(),
#         "plate_angle_deg": record["plate_angle_deg"].tolist(),
#         "mean_power_w": mean.tolist(),
#         "std_power_w": std.tolist(),
#         "powers_w": powers.tolist(),
#         "meter_powers_w": meter.tolist(),
#         "reading_times_s": record["reading_times_s"].tolist(),
#         "status": list(record["status"]),
#         "moves": list(record["moves"]),
#         "tries": list(record["tries"]),
#         # each plate calibration turn: its readings and the fitted curve
#         "calibrations": list(calibrations),
#         # the leak calibration used: its runs and ratio, bare and smoothed
#         "leak_calibration": leak_record,
#         "points_completed": int(points_done),
#         **settings,
#         "elapsed_s": float(elapsed_s),
#     }


# def _save(raw, out_path, fig=None):
#     """Write the data file (and the figure). A failed save is reported, not
#     fatal: the next one catches up."""
#     try:
#         dm.save_raw_data(raw, out_path)
#         if fig is not None:
#             dm.save_figure(fig, out_path)
#     except Exception:
#         print("  [save] failed -- continuing")
#         print(traceback.format_exc())


# def _build_figure():
#     fig, axes = plt.subplots(2, 2, figsize=(11, 7))
#     return fig, axes


# def _update_figure(axes, fit, wavelengths, targets, powers, angles, statuses,
#                    tolerance):
#     """Redraw from scratch: the latest calibration turn with its fit, the
#     plate angle, the power against the target, and how far off it is."""
#     mean = powers.mean(axis=1)
#     std = powers.std(axis=1, ddof=1)
#     off = 100 * (mean - targets) / targets
#     missed = np.array([s != "ok" for s in statuses])
#     for ax in axes.flat:
#         ax.cla()

#     ax = axes[0, 0]
#     start = fit["max_angle_deg"]
#     to_mw = 1e3 / fit["leak_ratio"]  # meter readings to mW before the dichroic
#     grid = np.linspace(0, max(90, start + 45), 400)
#     ax.plot(grid, to_mw * _curve(fit, grid), "-", label="fit")
#     ax.plot(fit["angles_deg"], to_mw * np.asarray(fit["powers_w"]), ".",
#             label="readings")
#     ax.axvspan(start, start + 45, alpha=0.15, label="working range")
#     ax.set_xlabel("plate angle (deg)")
#     ax.set_ylabel("before the dichroic (mW)")
#     ax.set_title(f"plate calibration at {fit['wavelength_nm']:.1f} nm")
#     ax.legend()

#     ax = axes[0, 1]
#     ax.plot(wavelengths, angles, ".")
#     ax.set_xlabel("wavelength (nm)")
#     ax.set_ylabel("plate angle (deg)")
#     ax.set_title("plate angle")

#     ax = axes[1, 0]
#     ax.errorbar(wavelengths, 1e3 * mean, yerr=1e3 * std, fmt=".", capsize=2,
#                 label="measured")
#     ax.plot(wavelengths, 1e3 * targets, "-", label="target")
#     ax.set_xlabel("wavelength (nm)")
#     ax.set_ylabel("power (mW)")
#     ax.set_title("power between the PBS and the dichroic")
#     ax.legend()

#     ax = axes[1, 1]
#     ax.axhspan(-100 * tolerance, 100 * tolerance, alpha=0.15,
#                label="tolerance")
#     ax.plot(wavelengths, off, ".")
#     if missed.any():
#         ax.plot(wavelengths[missed], off[missed], "x", color="red",
#                 label="not ok")
#     ax.set_xlabel("wavelength (nm)")
#     ax.set_ylabel("off target (%)")
#     ax.set_title("deviation from target")
#     ax.legend()
#     axes[0, 0].figure.tight_layout()  # after the labels exist
#     plt.pause(0.01)


# if __name__ == "__main__":
#     main(
#         wavelength_start_nm=720.0,
#         wavelength_stop_nm=720.0,
#         # The power between the PBS and the dichroic. One number for every
#         # wavelength; also takes one per wavelength, or a function of the
#         # wavelength in nm. The leak calibration's input run bottoms out at
#         # 1.9 mW, at 725 nm: if the plate was at full transmission for it, a
#         # constant target has to stay below that.
#         target_power_w=100e-3,
#         num_steps=1,
#         # Meter after the AOM: hold it open. Meter before it: None.
#         aom_channels=[TISAPPH_AOM_CHANNEL],
#     )
#     plt.show()



















# ##### With smoothing method added in
# """
# tisapph_power_lock

# Holds the Ti:sapph power at a target while the wavelength changes. The beam
# goes through a half-wave plate on the KDC101 rotation stage
# (motor_THOR_kdc101), a PBS, then a dichroic. Turning the plate sets how much
# the PBS transmits. The cryo PM100D (power_meter_THOR_pm100d_cryo) reads the
# dichroic's reflection leak, and the leak calibration (below) converts that
# reading to the power between the PBS and the dichroic. The target and every
# power reported are that power, before the dichroic.

# At each wavelength, in order:
#   1. tune the Ti:sapph, and set the meter's correction wavelength to match;
#   2. take the target power for this wavelength, and from the leak calibration
#      the reading the meter should then show;
#   3. turn the plate to the angle the plate calibration gives for that
#      reading, and read the meter there;
#   4. fine-tune: correct the angle from each reading until it is within
#      `tolerance` of the target.

# HOW THE ANGLE IS FOUND
# ----------------------
# Behind a PBS, the power through a half-wave plate at angle theta is
#     P(theta) = C + D cos(4 (theta - theta_max)),
# which repeats every 90 degrees: full transmission at theta_max, the minimum 45
# degrees later. A new wavelength scales C and D with the laser power but leaves
# theta_max in place, because the polarization coming in sets it. Where the
# plate isn't exactly half-wave, the minimum only gets shallower.

# So the run starts with a plate calibration: the plate turns through 90
# degrees and the readings are fit with that curve. After that the plate stays
# between theta_max and theta_max + 45, where each target has one angle. In
# u = cos(4 (theta - theta_max)), which runs from 1 at full transmission to -1 at
# the minimum, the curve is a straight line, P = C + D u, so the loop aims along
# straight lines in u. At each wavelength, the first move uses the last line
# found (the plate calibration's, at first) rescaled through the first reading,
# which is taken where the last wavelength ended. After that it uses a line
# through two readings: the nearest on either side of the target once there are
# both. That picks up both the new laser power and the new depth of the
# minimum, which changes with wavelength. Each reading also boxes the answer in
# from one side, and no move leaves the box, so the loop converges even where
# the curve is off, e.g. if theta_max shifts with wavelength.

# The loop stops at the first reading within `tolerance` of the target (status
# "ok"), or with one of:
#   above_max    the target needs more than full transmission gives at this
#                wavelength; the plate stays at full transmission.
#   below_min    the target is below what the PBS still passes at the minimum.
#   resolution   the readings box the angle in tighter than the stage can step;
#                the plate goes back to the best reading.
#   max_moves    out of moves; the plate goes back to the best reading.

# Two things limit how well this can work. The target has to be reachable at
# every wavelength: keep it under the lowest point of tisapph_power_vs_wavelength
# taken between the PBS and the dichroic with the plate at full transmission.
# And a target that is a small fraction of the laser power puts the plate near
# its minimum, where a tiny angle error is a large fraction of the power and
# the PBS's floor is close.

# LEAK CALIBRATION
# ----------------
# The leak is a small, wavelength-dependent fraction of the power reaching the
# dichroic: roughly 0.1 to 1.7 % over 725-950 nm in the 2026_10_13 runs. It
# comes from two tisapph_power_vs_wavelength runs over the same wavelengths:
# one with the meter between the PBS and the dichroic (LEAK_CAL_INPUT), and
# one with it on the leak, where it sits for this routine (LEAK_CAL_LEAK). The
# fraction is the leak run's power over the input run's, point by point.

# Both runs also carry the Ti:sapph's own point-to-point power pattern (about
# 8 % rms, with a period near 2 nm), which only partly repeats from one run to
# the next, so the bare ratio jumps by about 5 % between neighbouring points.
# The dichroic's own features are 5 nm wide and more, so the ratio is smoothed
# over LEAK_SMOOTH_NM (an FWHM) the same way plot_reflection_transmission.py
# smooths R and T, with a Gaussian-weighted local quadratic fit to its log,
# which keeps those features and drops most of the jumps. leak_smooth_nm=0
# uses the bare ratio instead. Expect the converted power to be good to a few
# percent, worse at the blue end, where the dichroic's ripple is sharpest.

# To redo it, take both runs back to back, with the same sweep settings and
# the plate untouched in between: the ratio assumes the same power reached the
# dichroic in both. Then put their file names in LEAK_CAL_INPUT and
# LEAK_CAL_LEAK. The leak also depends on polarization, which the PBS fixes,
# except with the plate near its minimum, where the PBS's own leak of the
# other polarization becomes a real part of what it passes. The power this
# routine reports goes through the same ratio it aims with, so it can't show
# an error in the ratio. To check the whole chain, set the power at a
# wavelength or two, then move the meter back between the PBS and the dichroic
# and compare with the target.

# LIGHT PATH
# ----------
# As in tisapph_power_vs_wavelength: if the meter sits after the Ti:sapph AOM,
# pass aom_channels=[TISAPPH_AOM_CHANNEL] to hold it open. The pulse streamer is
# reset at the end, which closes it. The plate calibration turns the plate
# through full transmission, so everything after the PBS briefly gets the
# laser's full power.

# FROM ANOTHER ROUTINE
# --------------------
#     ratio, _ = leak_ratio()             # the leak's fraction, by wavelength
#     lock = HwpPowerLock(getattr(cxn, POWER_METER), getattr(cxn, MOTOR))
#     lock.calibrate()                    # once, with the laser on
#     # then at each wavelength, after tuning the Ti:sapph, setting the meter's
#     # wavelength and waiting for both to settle:
#     result = lock.set_power(target_w * ratio(wavelength_nm))
#     # result["status"] is "ok" on target; its powers are meter readings
# """

# import json
# import time
# import traceback
# from collections import Counter
# from pathlib import Path

# import labrad
# import matplotlib.pyplot as plt
# import numpy as np

# import utils.kplotlib as kpl
# import utils.tool_belt as tb
# from utils import data_manager as dm

# POWER_METER = "power_meter_THOR_pm100d_cryo"
# MOTOR = "motor_THOR_kdc101"

# # Pulse streamer digital channel that opens the Ti:sapph AOM, the one
# # do_pulse_gen_constant opens.
# TISAPPH_AOM_CHANNEL = 3

# # Rewrite the data file every this many points, and at the end. Each save is
# # a complete file, so this only bounds what an outright crash can lose.
# SAVE_EVERY = 25

# # Readings in the calibration turn, evenly spaced over 90 degrees.
# CALIBRATION_POINTS = 18

# # Wait after each plate move before reading. Enough for a photodiode head; a
# # thermal head needs a few of its time constants, i.e. seconds.
# MOTOR_SETTLE_S = 0.3

# # The loop never aims closer than this to an angle it has already read: about
# # the stage's minimum incremental motion (see its spec sheet). If the stage
# # makes smaller moves reliably, lowering it lets the loop get closer on steep
# # parts of the curve; the angles it reached are saved under "tries".
# MIN_STEP_DEG = 0.03

# # Plate moves per wavelength before settling for the best reading.
# MAX_MOVES = 12

# # The leak calibration's two tisapph_power_vs_wavelength runs, by file name or
# # by the full path to each .txt file: the meter between the PBS and the
# # dichroic, then on the dichroic's leak. See the module docstring.
# LEAK_CAL_INPUT = r"G:\nvdata\pc_cryo\branch_master\Tisapph_power_vs_wavelength\2026_11\2026_11_18-17_37_04-tisapph-power-vs-wavelength"
# LEAK_CAL_LEAK = r"G:\nvdata\pc_cryo\branch_master\Tisapph_power_vs_wavelength\2026_11\2026_11_18-17_52_24-tisapph-power-vs-wavelength"


# # Smoothing of the leak calibration, in nm; 0 for the bare ratio. 3 nm keeps
# # the dichroic's features and drops the Ti:sapph's point-to-point pattern.
# LEAK_SMOOTH_NM = 3.0
# # LEAK_SMOOTH_NM = 2.0


# class HwpPowerLock:
#     """Sets the power after the PBS by turning the half-wave plate in front of
#     it, as the module docstring describes.

#     Args:
#         pm, motor: the power meter and motor servers.
#         tolerance: how close to the target counts as there, as a fraction of
#             the target.
#         readings_per_step: meter readings averaged at each angle tried.
#     """

#     def __init__(self, pm, motor, tolerance=0.01, readings_per_step=5):
#         self.pm = pm
#         self.motor = motor
#         self.tolerance = float(tolerance)
#         self.readings_per_step = int(readings_per_step)
#         self.fit = None    # set by calibrate()
#         self.shape = None  # (C, D) of the last line found, set by calibrate()
#         self.angle = float(motor.get_position())

#     # ------------------------------------------------------------------
#     # calibration
#     # ------------------------------------------------------------------

#     def calibrate(self, min_power_w=10e-9):
#         """Turn the plate through one 90-degree period, reading at evenly
#         spaced angles, and fit the curve from the module docstring in its
#         linear form, P = a + b cos(4 theta) + c sin(4 theta). Keeps the fit
#         for set_power and returns it, with the readings.

#         min_power_w: the light check. If no reading on the turn reaches it,
#             the light isn't getting to the meter, and this raises.
#         """
#         angles = np.empty(CALIBRATION_POINTS)
#         powers = np.empty(CALIBRATION_POINTS)
#         for i in range(CALIBRATION_POINTS):
#             self._move(i * 90.0 / CALIBRATION_POINTS)
#             angles[i] = self.angle
#             powers[i] = self._read()
#         if powers.max() < min_power_w:
#             raise RuntimeError(
#                 f"At most {powers.max():.3g} W on the meter over the "
#                 f"calibration turn, below min_power_w = {min_power_w:.3g} W: "
#                 "the Ti:sapph light isn't reaching it. Check the shutter, "
#                 "that the meter is in the beam (on the dichroic's leak), and, "
#                 "if it sits after the AOM, aom_channels."
#             )

#         x = np.deg2rad(4 * angles)
#         basis = np.column_stack([np.ones_like(x), np.cos(x), np.sin(x)])
#         coeffs = np.linalg.lstsq(basis, powers, rcond=None)[0]
#         offset, b, c = (float(v) for v in coeffs)
#         amplitude = float(np.hypot(b, c))
#         if amplitude < 0.2 * offset:
#             raise RuntimeError(
#                 "Turning the plate only moves the power between "
#                 f"{(offset - amplitude) * 1e3:.4g} and "
#                 f"{(offset + amplitude) * 1e3:.4g} mW. Check that the stage "
#                 "turns the plate, and that the meter reads what the PBS "
#                 "transmits."
#             )
#         fit = {
#             "max_angle_deg": float(np.rad2deg(np.arctan2(c, b)) / 4 % 90),
#             "offset_w": offset,
#             "amplitude_w": amplitude,
#             "full_power_w": offset + amplitude,
#             "minimum_power_w": offset - amplitude,
#             "residual_rms_w": float(
#                 np.sqrt(np.mean((powers - basis @ coeffs) ** 2))),
#             "angles_deg": angles.tolist(),
#             "powers_w": powers.tolist(),
#         }
#         self.fit = fit
#         self.shape = (offset, amplitude)  # the line set_power aims with first
#         print(f"plate calibration: full transmission at "
#               f"{fit['max_angle_deg']:.2f} deg, meter "
#               f"{_fmt_w(fit['full_power_w'])}; minimum at "
#               f"{fit['max_angle_deg'] + 45:.2f} deg, meter "
#               f"{_fmt_w(fit['minimum_power_w'])}")
#         if fit["residual_rms_w"] > 0.1 * amplitude:
#             print(f"  [warning] the readings stray "
#                   f"{100 * fit['residual_rms_w'] / amplitude:.0f} % of the "
#                   "swing from the fitted curve: check for clipping or a "
#                   "moving beam. Carrying on, since the loop corrects from "
#                   "readings, but expect more moves.")
#         return fit

#     # ------------------------------------------------------------------
#     # setting the power
#     # ------------------------------------------------------------------

#     def set_power(self, target_w):
#         """Turn the plate until the meter reads target_w (W) within the
#         tolerance. Returns the status (see the module docstring), the angle
#         the plate ended at and the reading there, the moves made, and every
#         angle tried with its reading."""
#         if self.fit is None:
#             raise RuntimeError("Run calibrate() before set_power().")
#         target_w = float(target_w)
#         tol = self.tolerance * target_w
#         # Readings as (u, power): the latest under and over the target.
#         below = above = None
#         tries = []     # (angle, power) for every angle tried
#         fitted = None  # the latest line through two readings
#         moves = 0
#         status = "max_moves"
#         while True:
#             power = self._read()
#             u = self._u(self.angle)
#             tries.append((self.angle, power))
#             error = power - target_w
#             if abs(error) <= tol:
#                 status = "ok"
#                 break
#             # Power rises with u: too much puts the answer at a smaller u, too
#             # little at a larger one. A reading that contradicts the latest
#             # one on the other side (drift, noise) replaces it.
#             if error > 0:
#                 if self._from_full(self.angle) >= 45.0 - MIN_STEP_DEG:
#                     status = "below_min"
#                     break
#                 above = (u, power)
#                 if below is not None and below[0] >= u:
#                     below = None
#             else:
#                 if self._from_full(self.angle) <= MIN_STEP_DEG:
#                     status = "above_max"
#                     break
#                 below = (u, power)
#                 if above is not None and above[0] <= u:
#                     above = None
#             if moves == MAX_MOVES:
#                 break

#             # Aim along a line through the readings on either side of the
#             # target once there are both, else through the last two if they
#             # differ by more than the tolerance; failing that, along the last
#             # line found, rescaled to pass through this reading.
#             line = None
#             if below is not None and above is not None:
#                 line = _line_through(below, above)
#             elif len(tries) >= 2 and abs(tries[-2][1] - power) > tol:
#                 line = _line_through((self._u(tries[-2][0]), tries[-2][1]),
#                                      (u, power))
#             if line is not None:
#                 fitted = line
#             else:
#                 line = self._rescaled(u, power)
#             offset, slope = line
#             u_next = float(np.clip((target_w - offset) / slope, -1.0, 1.0))
#             # Stay inside the box the readings make.
#             u_low = below[0] if below is not None else -1.0
#             u_high = above[0] if above is not None else 1.0
#             if not u_low <= u_next <= u_high:
#                 u_next = (u_low + u_high) / 2
#             # In angles the box runs from the reading over the target (smaller
#             # angle) to the one under it. A new reading closer than
#             # MIN_STEP_DEG to one already taken tells nothing new, since the
#             # stage can't place it reliably, so stay that far inside where
#             # the box has readings. No room left means the readings have
#             # pinned the angle as closely as the stage can.
#             smallest = self._angle(u_high)
#             largest = self._angle(u_low)
#             if above is not None:
#                 smallest += MIN_STEP_DEG
#             if below is not None:
#                 largest -= MIN_STEP_DEG
#             if smallest > largest:
#                 status = "resolution"
#                 break
#             angle = float(np.clip(self._angle(u_next), smallest, largest))
#             self._move(angle)
#             moves += 1

#         if fitted is not None:
#             self.shape = fitted  # aims the next wavelength's first move
#         best = len(tries) - 1
#         if status in ("resolution", "max_moves"):
#             best = int(np.argmin([abs(p - target_w) for _, p in tries]))
#             if best != len(tries) - 1:
#                 self._move(tries[best][0])
#                 moves += 1
#         return {
#             "status": status,
#             "angle_deg": self.angle,
#             "power_w": tries[best][1],
#             "moves": moves,
#             "angles_deg": [a for a, _ in tries],
#             "powers_w": [p for _, p in tries],
#         }

#     # ------------------------------------------------------------------
#     # helpers
#     # ------------------------------------------------------------------

#     def _u(self, angle_deg):
#         """u = cos(4 (theta - theta_max)): 1 at full transmission, -1 at the
#         minimum."""
#         return float(np.cos(np.deg2rad(4 * (angle_deg
#                                             - self.fit["max_angle_deg"]))))

#     def _angle(self, u):
#         """The angle with this u on the working range, theta_max to
#         theta_max + 45."""
#         return self.fit["max_angle_deg"] + float(
#             np.rad2deg(np.arccos(np.clip(u, -1.0, 1.0)))) / 4

#     def _from_full(self, angle_deg):
#         """Degrees from the nearest full-transmission angle, 0 to 45."""
#         return abs((angle_deg - self.fit["max_angle_deg"] + 45.0) % 90.0
#                    - 45.0)

#     def _rescaled(self, u, power_w):
#         """The last line found, scaled to pass through (u, power_w). A reading
#         of 0 or less gives a line that sends the plate to full transmission."""
#         offset, slope = self.shape
#         # Near the minimum the line's value is least certain: don't rescale by
#         # less than 1 % of its full-transmission power.
#         here = max(offset + slope * u, 0.01 * (offset + slope))
#         scale = max(power_w, 1e-15) / here
#         return offset * scale, slope * scale

#     def _move(self, angle_deg):
#         self.angle = float(self.motor.move_to(float(angle_deg)))
#         time.sleep(MOTOR_SETTLE_S)

#     def _read(self):
#         """Mean of readings_per_step readings, in W."""
#         return float(np.mean([self.pm.get_power()
#                               for _ in range(self.readings_per_step)]))


# def _line_through(a, b):
#     """The line P = C + D u through two (u, power) readings, as (C, D), or None
#     if it doesn't rise with u (readings too close to tell apart)."""
#     (u1, p1), (u2, p2) = a, b
#     if u1 == u2:
#         return None
#     slope = (p1 - p2) / (u1 - u2)
#     if slope <= 0:
#         return None
#     return p1 - slope * u1, slope


# def leak_ratio(input_file=LEAK_CAL_INPUT, leak_file=LEAK_CAL_LEAK,
#                smooth_nm=LEAK_SMOOTH_NM):
#     """The leak calibration: the meter's reading on the dichroic's leak as a
#     fraction of the power between the PBS and the dichroic, from the two runs
#     described in the module docstring.

#     Returns (ratio, record). ratio(wavelength_nm) gives the fraction at any
#     wavelength the runs cover, interpolated between their points, and raises
#     outside them. record holds the calibration, for the data file.
#     """
#     runs = [_load_data(f) for f in (input_file, leak_file)]
#     wavelengths = np.asarray(runs[0]["wavelength_nm"], dtype=float)
#     other = np.asarray(runs[1]["wavelength_nm"], dtype=float)
#     if other.shape != wavelengths.shape or not np.allclose(other, wavelengths):
#         raise ValueError(
#             f"The leak calibration's runs, {input_file} and {leak_file}, "
#             "must cover the same wavelengths, point for point."
#         )
#     bare = (np.asarray(runs[1]["mean_power_w"], dtype=float)
#             / np.asarray(runs[0]["mean_power_w"], dtype=float))
#     good = np.isfinite(bare) & (bare > 0)  # unfinished points are NaN
#     order = np.argsort(wavelengths[good])
#     wavelengths, bare = wavelengths[good][order], bare[good][order]

#     # Smooth in log: the ratio spans a decade, and its errors are relative.
#     log_ratio = np.log(bare)
#     if smooth_nm:
#         smoothed = _smooth(wavelengths, bare, np.ones(bare.size, dtype=bool),
#                            smooth_nm)
#         if not np.isfinite(smoothed).all():
#             raise ValueError(
#                 f"A {smooth_nm:g} nm smoothing is too narrow for the leak "
#                 "calibration's point spacing: the fit needs 5 of its points "
#                 f"within {1.58 * smooth_nm:.3g} nm of every wavelength. Use "
#                 "a wider leak_smooth_nm, or 0 for the bare ratio."
#             )
#         log_ratio = np.log(smoothed)
#     low, high = wavelengths[0], wavelengths[-1]

#     def ratio(wavelength_nm):
#         nm = np.asarray(wavelength_nm, dtype=float)
#         outside = nm[(nm < low - 1e-6) | (nm > high + 1e-6)]
#         if outside.size:
#             raise ValueError(
#                 f"{outside.flat[0]:.2f} nm is outside the leak calibration's "
#                 f"{low:.2f}-{high:.2f} nm."
#             )
#         return np.exp(np.interp(nm, wavelengths, log_ratio))

#     record = {
#         "input_file": str(input_file),
#         "leak_file": str(leak_file),
#         "smooth_nm": float(smooth_nm or 0),
#         "wavelength_nm": wavelengths.tolist(),
#         "ratio_bare": bare.tolist(),
#         "ratio": np.exp(log_ratio).tolist(),
#     }
#     return ratio, record


# def _load_data(file):
#     """A saved data file, from the path to its .txt file, or from its name
#     through the data manager."""
#     path = Path(str(file))
#     for candidate in (path, path.with_suffix(".txt")):
#         if candidate.is_file():
#             return json.loads(candidate.read_text(encoding="utf-8"))
#     try:
#         return dm.get_raw_data(str(file))
#     except Exception as err:
#         raise RuntimeError(
#             f"Couldn't load {file} through the data manager ({err!r}). Put "
#             "the full path to its .txt file in LEAK_CAL_INPUT / LEAK_CAL_LEAK "
#             "instead."
#         ) from err


# def _smooth(wl, y, keep, fwhm_nm, at=None, leave_out=False):
#     """Gaussian-weighted local quadratic fit to log(y) over the kept points: a
#     Savitzky-Golay-style smoother that also bridges the gaps left by removed
#     points. Evaluated where `at` is True (default: between the first and last
#     kept point, i.e. no extrapolation). With leave_out=True, the value at each
#     wavelength is predicted from its neighbours only, so a spike can't pull
#     the curve towards itself.

#     Copied from smooth() in plot_reflection_transmission.py, so the leak
#     calibration is smoothed the same way as R and T there.
#     """
#     out = np.full(wl.shape, np.nan)
#     ok = keep & np.isfinite(y) & (y > 0)
#     if not fwhm_nm or ok.sum() < 5:
#         return out
#     x, z = wl[ok], np.log(y[ok])
#     if at is None:
#         at = (wl >= x[0]) & (wl <= x[-1])
#     sigma = fwhm_nm / 2.3548
#     for i in np.where(at)[0]:
#         dx = x - wl[i]
#         w = np.exp(-0.5 * (dx / sigma) ** 2)
#         near = (w > 1e-3) & ~(leave_out & (np.abs(dx) < 1e-6))
#         if near.sum() < 5:
#             continue
#         sw = np.sqrt(w[near])
#         coef = np.linalg.lstsq(np.vander(dx[near], 3) * sw[:, None],
#                                z[near] * sw, rcond=None)[0]
#         out[i] = np.exp(coef[-1])
#     return out


# def _fmt_w(power_w):
#     """A power in W as text, in W, mW, uW or nW, whichever reads best."""
#     for scale, unit in ((1.0, "W"), (1e-3, "mW"), (1e-6, "uW")):
#         if abs(power_w) >= scale:
#             return f"{power_w / scale:#.4g}".rstrip(".") + f" {unit}"
#     return f"{power_w / 1e-9:#.4g}".rstrip(".") + " nW"


# def _curve(fit, angle_deg):
#     """The calibration curve: power, in W, at the given plate angle(s)."""
#     return fit["offset_w"] + fit["amplitude_w"] * np.cos(
#         np.deg2rad(4 * (np.asarray(angle_deg) - fit["max_angle_deg"])))


# def main(
#     wavelength_start_nm,
#     wavelength_stop_nm,
#     target_power_w,
#     num_steps=600,
#     tolerance=0.01,
#     readings_per_step=5,
#     num_readings=10,
#     average_count=20,
#     settle_s=1,
#     recalibrate_every=None,
#     aom_channels=None,
#     min_power_w=1e-9,
#     leak_calibration=(LEAK_CAL_INPUT, LEAK_CAL_LEAK),
#     leak_smooth_nm=LEAK_SMOOTH_NM,
#     do_plot=True,
#     do_save=True,
# ):
#     """Sweep the Ti:sapph, holding the power between the PBS and the dichroic
#     at the target at every wavelength.

#     Args:
#         wavelength_start_nm, wavelength_stop_nm, num_steps: the sweep, taken
#             in order, both ends included.
#         target_power_w: the power to hold between the PBS and the dichroic,
#             in W: one number for every wavelength, one per wavelength, or a
#             function of the wavelength in nm, e.g. lambda nm: 1e-3 * 800 / nm
#             for a constant photon rate.
#         tolerance: how close counts as there, as a fraction of the target.
#             Keep it above the scatter printed for each point, or the loop
#             chases noise and ends on max_moves.
#         readings_per_step: meter readings averaged at each angle the loop
#             tries.
#         num_readings: readings kept at each wavelength once the plate is set,
#             at least 2 so each point has a scatter.
#         average_count: samples the meter averages into each reading, about
#             3 ms each on the PM100D.
#         settle_s: wait after each wavelength change, for the Ti:sapph and the
#             meter.
#         recalibrate_every: repeat the calibration turn every this many points,
#             in case the curve shifts over the sweep. None calibrates once, at
#             the first wavelength.
#         aom_channels: pulse streamer digital channel(s) of the Ti:sapph AOM,
#             held high to keep it open for the scan. None leaves the AOM alone,
#             for a meter that sits before it.
#         min_power_w: the light check, on the meter: less than this on the
#             leak at full transmission stops the run.
#         leak_calibration: the leak calibration's two runs, (input, leak), by
#             file name or path; see the module docstring. None if the meter
#             reads the power directly, with no dichroic.
#         leak_smooth_nm: smoothing of the leak calibration, in nm; 0 for the
#             bare point-by-point ratio.

#     Returns the same dict that is saved.
#     """
#     wavelengths = np.linspace(float(wavelength_start_nm),
#                               float(wavelength_stop_nm), int(num_steps))
#     n_pts = int(wavelengths.size)
#     targets = _targets(target_power_w, wavelengths)
#     num_readings = int(num_readings)
#     if num_readings < 2:
#         raise ValueError("num_readings must be at least 2, for a scatter")
#     if recalibrate_every is not None and int(recalibrate_every) < 1:
#         raise ValueError("recalibrate_every must be at least 1, or None")
#     aom = ([] if aom_channels is None
#            else np.atleast_1d(aom_channels).astype(int).tolist())
#     # The meter reads the dichroic's leak, a known fraction of the power
#     # before the dichroic at each wavelength, so the loop aims the meter at
#     # target * fraction. Raises now if the sweep leaves the calibration.
#     if leak_calibration is None:
#         ratios, leak_record = np.ones(n_pts), None
#     else:
#         ratio, leak_record = leak_ratio(*leak_calibration,
#                                         smooth_nm=leak_smooth_nm)
#         ratios = np.atleast_1d(ratio(wavelengths))
#     meter_targets = targets * ratios

#     tb.reset_cfm()
#     kpl.init_kplotlib()
#     tisapph = tb.get_server_tisapph()
#     pulsegen_server = tb.get_server_pulse_streamer()
#     cxn = labrad.connect()

#     record = {
#         "meter_wavelength_nm": np.full(n_pts, np.nan),
#         "plate_angle_deg": np.full(n_pts, np.nan),
#         # the meter's own readings, on the leak
#         "meter_powers_w": np.full((n_pts, num_readings), np.nan),
#         "reading_times_s": np.full((n_pts, num_readings), np.nan),
#         "status": [None] * n_pts,
#         "moves": [None] * n_pts,
#         # every angle the loop tried at each wavelength, with its meter reading
#         "tries": [None] * n_pts,
#     }
#     calibrations = []
#     settings = {
#         "tolerance": float(tolerance),
#         "readings_per_step": int(readings_per_step),
#         "num_readings": num_readings,
#         "average_count": int(average_count),
#         "settle_s": float(settle_s),
#         "recalibrate_every": recalibrate_every,
#         "aom_channels": aom,
#         "motor_settle_s": MOTOR_SETTLE_S,
#         "min_step_deg": MIN_STEP_DEG,
#         "max_moves": MAX_MOVES,
#         "leak_smooth_nm": float(leak_smooth_nm or 0),
#     }
#     timestamp = dm.get_time_stamp()
#     out_path = dm.get_file_path(__file__, timestamp, "tisapph-power-lock")

#     print("=" * 68)
#     print(f"Ti:sapph POWER LOCK   {wavelengths[0]:.3f} -> "
#           f"{wavelengths[-1]:.3f} nm, {n_pts} points")
#     print("=" * 68)
#     if np.ptp(targets) == 0:
#         print(f"target    = {_fmt_w(targets[0])} between the PBS and the "
#               "dichroic")
#     else:
#         print(f"target    = {_fmt_w(targets.min())} to "
#               f"{_fmt_w(targets.max())} between the PBS and the dichroic")
#     if leak_record is None:
#         print("leak      = none: the meter reads that power directly")
#     else:
#         print(f"leak      = {100 * ratios.min():.3g} to "
#               f"{100 * ratios.max():.3g} % of it on the meter, smoothed over "
#               f"{leak_smooth_nm:g} nm")
#     print(f"tolerance = {100 * tolerance:.3g} % of target, "
#           f"{readings_per_step} readings per try, up to {MAX_MOVES} moves")
#     print(f"readings  = {num_readings} per point   settle = {settle_s} s")
#     print(f"AOM       = "
#           f"{'held open on channel(s) ' + str(aom) if aom else 'left alone'}")
#     if do_save:
#         print(f"saving to  {out_path}")
#     else:
#         print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

#     fig = axes = None
#     points_done = 0
#     t0 = time.time()
#     tb.init_safe_stop()
#     try:
#         pm = getattr(cxn, POWER_METER)
#         motor = getattr(cxn, MOTOR)
#         # Fail now, not at point 437, if the sensor doesn't cover the sweep.
#         pm.set_wavelength(float(wavelengths.max()))
#         pm.set_wavelength(float(wavelengths.min()))
#         settings["average_count"] = int(
#             pm.set_average_count(int(average_count)))
#         print(f"meter     = averaging {settings['average_count']} samples "
#               "per reading")
#         if aom:
#             # Digital channels high, no analog outputs, as in
#             # do_pulse_gen_constant.
#             pulsegen_server.constant(aom, [], [])
#         lock = HwpPowerLock(pm, motor, tolerance, readings_per_step)
#         if do_plot:
#             fig, axes = _build_figure()

#         t0 = time.time()
#         for i, (wavelength, target) in enumerate(zip(wavelengths, targets)):
#             if tb.safe_stop():
#                 print("\n[STOPPED] user interrupt")
#                 break
#             # 1. Tune the Ti:sapph, and the meter's correction to match.
#             tisapph.set_wavelength_nm(float(wavelength))
#             record["meter_wavelength_nm"][i] = pm.set_wavelength(
#                 float(wavelength))
#             time.sleep(settle_s)
#             if i == 0 or (recalibrate_every
#                           and i % int(recalibrate_every) == 0):
#                 print(f"\ncalibrating the plate at {wavelength:.3f} nm...")
#                 fit = lock.calibrate(min_power_w)
#                 print(f"  before the dichroic: "
#                       f"{_fmt_w(fit['full_power_w'] / ratios[i])} at full "
#                       f"transmission, "
#                       f"{_fmt_w(fit['minimum_power_w'] / ratios[i])} at the "
#                       "minimum\n")
#                 calibrations.append({"point": i,
#                                      "wavelength_nm": float(wavelength),
#                                      "leak_ratio": float(ratios[i]), **fit})

#             # 2-4. Turn the plate until the meter shows the target's share of
#             # the leak, then fine-tune.
#             result = lock.set_power(meter_targets[i])
#             if (result["status"] == "above_max"
#                     and result["power_w"] < min_power_w):
#                 raise RuntimeError(
#                     f"Only {result['power_w']:.3g} W on the meter at full "
#                     f"transmission at "
#                     f"{wavelength:.3f} nm, below min_power_w = "
#                     f"{min_power_w:.3g} W: the light is gone. Check the "
#                     "shutter and the Ti:sapph."
#                 )
#             record["plate_angle_deg"][i] = result["angle_deg"]
#             record["status"][i] = result["status"]
#             record["moves"][i] = result["moves"]
#             record["tries"][i] = {"angle_deg": result["angles_deg"],
#                                   "power_w": result["powers_w"]}
#             for k in range(num_readings):
#                 record["meter_powers_w"][i, k] = pm.get_power()
#                 record["reading_times_s"][i, k] = time.time() - t0
#             points_done = i + 1

#             meter = record["meter_powers_w"][i]
#             mean = meter.mean() / ratios[i]  # back before the dichroic
#             spread = 100 * meter.std(ddof=1) / abs(meter.mean())
#             left = (time.time() - t0) / points_done * (n_pts - points_done)
#             off = 100 * (mean - target) / target
#             print(f"  [{points_done:>4d}/{n_pts}] {wavelength:8.3f} nm  "
#                   f"{mean * 1e3:9.4f} mW ({off:+6.2f} %, +/- {spread:4.2f} %)"
#                   f"  meter {_fmt_w(meter.mean()):>10s}  plate "
#                   f"{result['angle_deg']:7.3f} deg  {result['moves']} moves  "
#                   f"{result['status']}  ~{left / 60:.0f} min left")
#             if do_plot:
#                 _update_figure(axes, calibrations[-1],
#                                wavelengths[:points_done],
#                                targets[:points_done],
#                                record["meter_powers_w"][:points_done]
#                                / ratios[:points_done, None],
#                                record["plate_angle_deg"][:points_done],
#                                record["status"][:points_done], tolerance)
#             if do_save and points_done % SAVE_EVERY == 0:
#                 _save(_package(timestamp, wavelengths, targets, ratios,
#                                leak_record, record, calibrations,
#                                points_done, settings, time.time() - t0),
#                       out_path)

#     except KeyboardInterrupt:
#         print("\ninterrupted -- saving what we have")
#     finally:
#         if aom:
#             try:
#                 pulsegen_server.reset()  # closes the AOM, as in
#             except Exception:            # do_pulse_gen_constant
#                 print(traceback.format_exc())
#         tb.reset_cfm()
#         tb.reset_safe_stop()
#         cxn.disconnect()
#         raw = _package(timestamp, wavelengths, targets, ratios, leak_record,
#                        record, calibrations, points_done, settings,
#                        time.time() - t0)
#         if points_done:
#             counts = Counter(record["status"][:points_done])
#             print("\nstatus: " + ", ".join(f"{n} {s}" for s, n in
#                                            counts.most_common()))
#         if do_save and points_done:
#             _save(raw, out_path, fig)
#             print(f"Saved {points_done}/{n_pts} points to {out_path}")

#     return raw


# def _targets(target_power_w, wavelengths):
#     """The target power, in W, at each wavelength."""
#     if callable(target_power_w):
#         targets = np.array([float(target_power_w(float(nm)))
#                             for nm in wavelengths])
#     else:
#         targets = np.asarray(target_power_w, dtype=float)
#         if targets.ndim == 0:
#             targets = np.full(wavelengths.size, float(targets))
#     if targets.shape != wavelengths.shape:
#         raise ValueError(f"target_power_w gives {targets.size} targets for "
#                          f"{wavelengths.size} wavelengths")
#     if not np.all(targets > 0):
#         raise ValueError("target_power_w must be positive, in W")
#     return targets


# def _package(timestamp, wavelengths, targets, ratios, leak_record, record,
#              calibrations, points_done, settings, elapsed_s):
#     """One flat dict with everything needed to re-analyse offline. Points not
#     measured are NaN, or None for status, moves and tries. Powers are between
#     the PBS and the dichroic, except meter_*, tries and calibrations, which
#     are the meter's readings on the leak: divide by leak_ratio to convert."""
#     meter = record["meter_powers_w"]
#     powers = meter / ratios[:, None]
#     mean = np.full(wavelengths.size, np.nan)
#     std = np.full(wavelengths.size, np.nan)
#     mean[:points_done] = powers[:points_done].mean(axis=1)
#     std[:points_done] = powers[:points_done].std(axis=1, ddof=1)
#     return {
#         "timestamp": timestamp,
#         "routine": "tisapph_power_lock",
#         "power_meter": POWER_METER,
#         "motor": MOTOR,
#         "wavelength_nm": wavelengths.tolist(),
#         "target_power_w": targets.tolist(),
#         # the meter's reading per W between the PBS and the dichroic
#         "leak_ratio": ratios.tolist(),
#         "meter_target_w": (targets * ratios).tolist(),
#         "meter_wavelength_nm": record["meter_wavelength_nm"].tolist(),
#         "plate_angle_deg": record["plate_angle_deg"].tolist(),
#         "mean_power_w": mean.tolist(),
#         "std_power_w": std.tolist(),
#         "powers_w": powers.tolist(),
#         "meter_powers_w": meter.tolist(),
#         "reading_times_s": record["reading_times_s"].tolist(),
#         "status": list(record["status"]),
#         "moves": list(record["moves"]),
#         "tries": list(record["tries"]),
#         # each plate calibration turn: its readings and the fitted curve
#         "calibrations": list(calibrations),
#         # the leak calibration used: its runs and ratio, bare and smoothed
#         "leak_calibration": leak_record,
#         "points_completed": int(points_done),
#         **settings,
#         "elapsed_s": float(elapsed_s),
#     }


# def _save(raw, out_path, fig=None):
#     """Write the data file (and the figure). A failed save is reported, not
#     fatal: the next one catches up."""
#     try:
#         dm.save_raw_data(raw, out_path)
#         if fig is not None:
#             dm.save_figure(fig, out_path)
#     except Exception:
#         print("  [save] failed -- continuing")
#         print(traceback.format_exc())


# def _build_figure():
#     fig, axes = plt.subplots(2, 2, figsize=(11, 7))
#     return fig, axes


# def _update_figure(axes, fit, wavelengths, targets, powers, angles, statuses,
#                    tolerance):
#     """Redraw from scratch: the latest calibration turn with its fit, the
#     plate angle, the power against the target, and how far off it is."""
#     mean = powers.mean(axis=1)
#     std = powers.std(axis=1, ddof=1)
#     off = 100 * (mean - targets) / targets
#     missed = np.array([s != "ok" for s in statuses])
#     for ax in axes.flat:
#         ax.cla()

#     ax = axes[0, 0]
#     start = fit["max_angle_deg"]
#     to_mw = 1e3 / fit["leak_ratio"]  # meter readings to mW before the dichroic
#     grid = np.linspace(0, max(90, start + 45), 400)
#     ax.plot(grid, to_mw * _curve(fit, grid), "-", label="fit")
#     ax.plot(fit["angles_deg"], to_mw * np.asarray(fit["powers_w"]), ".",
#             label="readings")
#     ax.axvspan(start, start + 45, alpha=0.15, label="working range")
#     ax.set_xlabel("plate angle (deg)")
#     ax.set_ylabel("before the dichroic (mW)")
#     ax.set_title(f"plate calibration at {fit['wavelength_nm']:.1f} nm")
#     ax.legend()

#     ax = axes[0, 1]
#     ax.plot(wavelengths, angles, ".")
#     ax.set_xlabel("wavelength (nm)")
#     ax.set_ylabel("plate angle (deg)")
#     ax.set_title("plate angle")

#     ax = axes[1, 0]
#     ax.errorbar(wavelengths, 1e3 * mean, yerr=1e3 * std, fmt=".", capsize=2,
#                 label="measured")
#     ax.plot(wavelengths, 1e3 * targets, "-", label="target")
#     ax.set_xlabel("wavelength (nm)")
#     ax.set_ylabel("power (mW)")
#     ax.set_title("power between the PBS and the dichroic")
#     ax.legend()

#     ax = axes[1, 1]
#     ax.axhspan(-100 * tolerance, 100 * tolerance, alpha=0.15,
#                label="tolerance")
#     ax.plot(wavelengths, off, ".")
#     if missed.any():
#         ax.plot(wavelengths[missed], off[missed], "x", color="red",
#                 label="not ok")
#     ax.set_xlabel("wavelength (nm)")
#     ax.set_ylabel("off target (%)")
#     ax.set_title("deviation from target")
#     ax.legend()
#     axes[0, 0].figure.tight_layout()  # after the labels exist
#     plt.pause(0.01)


# if __name__ == "__main__":
#     main(
#         wavelength_start_nm=720.0,
#         wavelength_stop_nm=720.0,
#         # The power between the PBS and the dichroic. One number for every
#         # wavelength; also takes one per wavelength, or a function of the
#         # wavelength in nm. The leak calibration's input run bottoms out at
#         # 1.9 mW, at 725 nm: if the plate was at full transmission for it, a
#         # constant target has to stay below that.
#         target_power_w=10e-3,
#         num_steps=1,
#         # Meter after the AOM: hold it open. Meter before it: None.
#         aom_channels=[TISAPPH_AOM_CHANNEL],
#     )
#     plt.show()












###### With AOM warmup time added in
# """
# tisapph_power_lock

# Holds the Ti:sapph power at a target while the wavelength changes. The beam
# goes through a half-wave plate on the KDC101 rotation stage
# (motor_THOR_kdc101), a PBS, then a dichroic. Turning the plate sets how much
# the PBS transmits. The cryo PM100D (power_meter_THOR_pm100d_cryo) reads the
# dichroic's reflection leak, and the leak calibration (below) converts that
# reading to the power between the PBS and the dichroic. The target and every
# power reported are that power, before the dichroic.

# At each wavelength, in order:
#   1. tune the Ti:sapph, and set the meter's correction wavelength to match;
#   2. take the target power for this wavelength, and from the leak calibration
#      the reading the meter should then show;
#   3. turn the plate to the angle the plate calibration gives for that
#      reading, and read the meter there;
#   4. fine-tune: correct the angle from each reading until it is within
#      `tolerance` of the target.

# HOW THE ANGLE IS FOUND
# ----------------------
# Behind a PBS, the power through a half-wave plate at angle theta is
#     P(theta) = C + D cos(4 (theta - theta_max)),
# which repeats every 90 degrees: full transmission at theta_max, the minimum 45
# degrees later. A new wavelength scales C and D with the laser power but leaves
# theta_max in place, because the polarization coming in sets it. Where the
# plate isn't exactly half-wave, the minimum only gets shallower.

# So the run starts with a plate calibration: the plate turns through 90
# degrees and the readings are fit with that curve. After that the plate stays
# between theta_max and theta_max + 45, where each target has one angle. In
# u = cos(4 (theta - theta_max)), which runs from 1 at full transmission to -1 at
# the minimum, the curve is a straight line, P = C + D u, so the loop aims along
# straight lines in u. At each wavelength, the first move uses the last line
# found (the plate calibration's, at first) rescaled through the first reading,
# which is taken where the last wavelength ended. After that it uses a line
# through two readings: the nearest on either side of the target once there are
# both. That picks up both the new laser power and the new depth of the
# minimum, which changes with wavelength. Each reading also boxes the answer in
# from one side, and no move leaves the box, so the loop converges even where
# the curve is off, e.g. if theta_max shifts with wavelength.

# The loop stops at the first reading within `tolerance` of the target (status
# "ok"), or with one of:
#   above_max    the target needs more than full transmission gives at this
#                wavelength; the plate stays at full transmission.
#   below_min    the target is below what the PBS still passes at the minimum.
#   resolution   the readings box the angle in tighter than the stage can step;
#                the plate goes back to the best reading.
#   max_moves    out of moves; the plate goes back to the best reading.

# Two things limit how well this can work. The target has to be reachable at
# every wavelength: keep it under the lowest point of tisapph_power_vs_wavelength
# taken between the PBS and the dichroic with the plate at full transmission.
# And a target that is a small fraction of the laser power puts the plate near
# its minimum, where a tiny angle error is a large fraction of the power and
# the PBS's floor is close.

# LEAK CALIBRATION
# ----------------
# The leak is a small, wavelength-dependent fraction of the power reaching the
# dichroic: roughly 0.1 to 1.7 % over 725-950 nm in the 2026_10_13 runs. It
# comes from two tisapph_power_vs_wavelength runs over the same wavelengths:
# one with the meter between the PBS and the dichroic (LEAK_CAL_INPUT), and
# one with it on the leak, where it sits for this routine (LEAK_CAL_LEAK). The
# fraction is the leak run's power over the input run's, point by point.

# Both runs also carry the Ti:sapph's own point-to-point power pattern (about
# 8 % rms, with a period near 2 nm), which only partly repeats from one run to
# the next, so the bare ratio jumps by about 5 % between neighbouring points.
# The dichroic's own features are 5 nm wide and more, so the ratio is smoothed
# over LEAK_SMOOTH_NM (an FWHM) the same way plot_reflection_transmission.py
# smooths R and T, with a Gaussian-weighted local quadratic fit to its log,
# which keeps those features and drops most of the jumps. leak_smooth_nm=0
# uses the bare ratio instead. Expect the converted power to be good to a few
# percent, worse at the blue end, where the dichroic's ripple is sharpest.

# To redo it, take both runs back to back, with the same sweep settings and
# the plate untouched in between: the ratio assumes the same power reached the
# dichroic in both. Then put their file names in LEAK_CAL_INPUT and
# LEAK_CAL_LEAK. The leak also depends on polarization, which the PBS fixes,
# except with the plate near its minimum, where the PBS's own leak of the
# other polarization becomes a real part of what it passes. The power this
# routine reports goes through the same ratio it aims with, so it can't show
# an error in the ratio. To check the whole chain, set the power at a
# wavelength or two, then move the meter back between the PBS and the dichroic
# and compare with the target.

# LIGHT PATH
# ----------
# As in tisapph_power_vs_wavelength: if the meter sits after the Ti:sapph AOM,
# pass aom_channels=[TISAPPH_AOM_CHANNEL] to hold it open. The pulse streamer is
# reset at the end, which closes it. The plate calibration turns the plate
# through full transmission, so everything after the PBS briefly gets the
# laser's full power.

# AOM WARM-UP
# -----------
# The AOM's transmission drifts while it comes up to its working temperature.
# So with aom_channels set, the run first holds the AOM open for aom_warmup_s
# at the first wavelength, as tisapph_power_vs_wavelength does, and only then
# calibrates the plate. The plate stays where it was left meanwhile. The meter
# is read all through the warm-up: every WARMUP_PRINT_S the power before the
# dichroic is printed with its change since the line before, the plot shows it
# until the first point replaces it, and the meter's readings are saved under
# "warmup". The AOM then stays open through every change of wavelength to the
# end of the run, so it warms up only once. With aom_channels=None the run
# doesn't touch the AOM, so there's no warm-up.

# The light check comes with the plate calibration, after the warm-up, so a
# blocked beam only stops the run then; it shows in the warm-up's printout and
# plot well before.

# FROM ANOTHER ROUTINE
# --------------------
#     ratio, _ = leak_ratio()             # the leak's fraction, by wavelength
#     lock = HwpPowerLock(getattr(cxn, POWER_METER), getattr(cxn, MOTOR))
#     lock.calibrate()                    # once, with the laser on
#     # then at each wavelength, after tuning the Ti:sapph, setting the meter's
#     # wavelength and waiting for both to settle:
#     result = lock.set_power(target_w * ratio(wavelength_nm))
#     # result["status"] is "ok" on target; its powers are meter readings
# """

# import json
# import time
# import traceback
# from collections import Counter
# from pathlib import Path

# import labrad
# import matplotlib.pyplot as plt
# import numpy as np

# import utils.kplotlib as kpl
# import utils.tool_belt as tb
# from utils import data_manager as dm

# POWER_METER = "power_meter_THOR_pm100d_cryo"
# MOTOR = "motor_THOR_kdc101"

# # Pulse streamer digital channel that opens the Ti:sapph AOM, the one
# # do_pulse_gen_constant opens.
# TISAPPH_AOM_CHANNEL = 3

# # Rewrite the data file every this many points, and at the end. Each save is
# # a complete file, so this only bounds what an outright crash can lose.
# SAVE_EVERY = 25

# # During the AOM warm-up, read the meter once every this many s; each reading
# # also redraws the plot and checks the safe-stop key. The AOM drifts over
# # minutes, so once a second shows it.
# WARMUP_READ_EVERY_S = 1.0

# # Print the power this often during the AOM warm-up, in s: the mean of the
# # readings since the line before, and its change from that line's.
# WARMUP_PRINT_S = 30.0

# # Readings in the calibration turn, evenly spaced over 90 degrees.
# CALIBRATION_POINTS = 18

# # Wait after each plate move before reading. Enough for a photodiode head; a
# # thermal head needs a few of its time constants, i.e. seconds.
# MOTOR_SETTLE_S = 0.3

# # The loop never aims closer than this to an angle it has already read: about
# # the stage's minimum incremental motion (see its spec sheet). If the stage
# # makes smaller moves reliably, lowering it lets the loop get closer on steep
# # parts of the curve; the angles it reached are saved under "tries".
# MIN_STEP_DEG = 0.01

# # Plate moves per wavelength before settling for the best reading.
# MAX_MOVES = 12

# # The leak calibration's two tisapph_power_vs_wavelength runs, by file name or
# # by the full path to each .txt file: the meter between the PBS and the
# # dichroic, then on the dichroic's leak. See the module docstring.
# LEAK_CAL_INPUT = r"G:\nvdata\pc_cryo\branch_master\Tisapph_power_vs_wavelength\2026_11\2026_11_18-17_37_04-tisapph-power-vs-wavelength"
# LEAK_CAL_LEAK = r"G:\nvdata\pc_cryo\branch_master\Tisapph_power_vs_wavelength\2026_11\2026_11_18-17_52_24-tisapph-power-vs-wavelength"


# # Smoothing of the leak calibration, in nm; 0 for the bare ratio. 3 nm keeps
# # the dichroic's features and drops the Ti:sapph's point-to-point pattern.
# LEAK_SMOOTH_NM = 3.0
# # LEAK_SMOOTH_NM = 2.0


# class HwpPowerLock:
#     """Sets the power after the PBS by turning the half-wave plate in front of
#     it, as the module docstring describes.

#     Args:
#         pm, motor: the power meter and motor servers.
#         tolerance: how close to the target counts as there, as a fraction of
#             the target.
#         readings_per_step: meter readings averaged at each angle tried.
#     """

#     def __init__(self, pm, motor, tolerance=0.01, readings_per_step=5):
#         self.pm = pm
#         self.motor = motor
#         self.tolerance = float(tolerance)
#         self.readings_per_step = int(readings_per_step)
#         self.fit = None    # set by calibrate()
#         self.shape = None  # (C, D) of the last line found, set by calibrate()
#         self.angle = float(motor.get_position())

#     # ------------------------------------------------------------------
#     # calibration
#     # ------------------------------------------------------------------

#     def calibrate(self, min_power_w=10e-9):
#         """Turn the plate through one 90-degree period, reading at evenly
#         spaced angles, and fit the curve from the module docstring in its
#         linear form, P = a + b cos(4 theta) + c sin(4 theta). Keeps the fit
#         for set_power and returns it, with the readings.

#         min_power_w: the light check. If no reading on the turn reaches it,
#             the light isn't getting to the meter, and this raises.
#         """
#         angles = np.empty(CALIBRATION_POINTS)
#         powers = np.empty(CALIBRATION_POINTS)
#         for i in range(CALIBRATION_POINTS):
#             self._move(i * 90.0 / CALIBRATION_POINTS)
#             angles[i] = self.angle
#             powers[i] = self._read()
#         if powers.max() < min_power_w:
#             raise RuntimeError(
#                 f"At most {powers.max():.3g} W on the meter over the "
#                 f"calibration turn, below min_power_w = {min_power_w:.3g} W: "
#                 "the Ti:sapph light isn't reaching it. Check the shutter, "
#                 "that the meter is in the beam (on the dichroic's leak), and, "
#                 "if it sits after the AOM, aom_channels."
#             )

#         x = np.deg2rad(4 * angles)
#         basis = np.column_stack([np.ones_like(x), np.cos(x), np.sin(x)])
#         coeffs = np.linalg.lstsq(basis, powers, rcond=None)[0]
#         offset, b, c = (float(v) for v in coeffs)
#         amplitude = float(np.hypot(b, c))
#         if amplitude < 0.2 * offset:
#             raise RuntimeError(
#                 "Turning the plate only moves the power between "
#                 f"{(offset - amplitude) * 1e3:.4g} and "
#                 f"{(offset + amplitude) * 1e3:.4g} mW. Check that the stage "
#                 "turns the plate, and that the meter reads what the PBS "
#                 "transmits."
#             )
#         fit = {
#             "max_angle_deg": float(np.rad2deg(np.arctan2(c, b)) / 4 % 90),
#             "offset_w": offset,
#             "amplitude_w": amplitude,
#             "full_power_w": offset + amplitude,
#             "minimum_power_w": offset - amplitude,
#             "residual_rms_w": float(
#                 np.sqrt(np.mean((powers - basis @ coeffs) ** 2))),
#             "angles_deg": angles.tolist(),
#             "powers_w": powers.tolist(),
#         }
#         self.fit = fit
#         self.shape = (offset, amplitude)  # the line set_power aims with first
#         print(f"plate calibration: full transmission at "
#               f"{fit['max_angle_deg']:.2f} deg, meter "
#               f"{_fmt_w(fit['full_power_w'])}; minimum at "
#               f"{fit['max_angle_deg'] + 45:.2f} deg, meter "
#               f"{_fmt_w(fit['minimum_power_w'])}")
#         if fit["residual_rms_w"] > 0.1 * amplitude:
#             print(f"  [warning] the readings stray "
#                   f"{100 * fit['residual_rms_w'] / amplitude:.0f} % of the "
#                   "swing from the fitted curve: check for clipping or a "
#                   "moving beam. Carrying on, since the loop corrects from "
#                   "readings, but expect more moves.")
#         return fit

#     # ------------------------------------------------------------------
#     # setting the power
#     # ------------------------------------------------------------------

#     def set_power(self, target_w):
#         """Turn the plate until the meter reads target_w (W) within the
#         tolerance. Returns the status (see the module docstring), the angle
#         the plate ended at and the reading there, the moves made, and every
#         angle tried with its reading."""
#         if self.fit is None:
#             raise RuntimeError("Run calibrate() before set_power().")
#         target_w = float(target_w)
#         tol = self.tolerance * target_w
#         # Readings as (u, power): the latest under and over the target.
#         below = above = None
#         tries = []     # (angle, power) for every angle tried
#         fitted = None  # the latest line through two readings
#         moves = 0
#         status = "max_moves"
#         while True:
#             power = self._read()
#             u = self._u(self.angle)
#             tries.append((self.angle, power))
#             error = power - target_w
#             if abs(error) <= tol:
#                 status = "ok"
#                 break
#             # Power rises with u: too much puts the answer at a smaller u, too
#             # little at a larger one. A reading that contradicts the latest
#             # one on the other side (drift, noise) replaces it.
#             if error > 0:
#                 if self._from_full(self.angle) >= 45.0 - MIN_STEP_DEG:
#                     status = "below_min"
#                     break
#                 above = (u, power)
#                 if below is not None and below[0] >= u:
#                     below = None
#             else:
#                 if self._from_full(self.angle) <= MIN_STEP_DEG:
#                     status = "above_max"
#                     break
#                 below = (u, power)
#                 if above is not None and above[0] <= u:
#                     above = None
#             if moves == MAX_MOVES:
#                 break

#             # Aim along a line through the readings on either side of the
#             # target once there are both, else through the last two if they
#             # differ by more than the tolerance; failing that, along the last
#             # line found, rescaled to pass through this reading.
#             line = None
#             if below is not None and above is not None:
#                 line = _line_through(below, above)
#             elif len(tries) >= 2 and abs(tries[-2][1] - power) > tol:
#                 line = _line_through((self._u(tries[-2][0]), tries[-2][1]),
#                                      (u, power))
#             if line is not None:
#                 fitted = line
#             else:
#                 line = self._rescaled(u, power)
#             offset, slope = line
#             u_next = float(np.clip((target_w - offset) / slope, -1.0, 1.0))
#             # Stay inside the box the readings make.
#             u_low = below[0] if below is not None else -1.0
#             u_high = above[0] if above is not None else 1.0
#             if not u_low <= u_next <= u_high:
#                 u_next = (u_low + u_high) / 2
#             # In angles the box runs from the reading over the target (smaller
#             # angle) to the one under it. A new reading closer than
#             # MIN_STEP_DEG to one already taken tells nothing new, since the
#             # stage can't place it reliably, so stay that far inside where
#             # the box has readings. No room left means the readings have
#             # pinned the angle as closely as the stage can.
#             smallest = self._angle(u_high)
#             largest = self._angle(u_low)
#             if above is not None:
#                 smallest += MIN_STEP_DEG
#             if below is not None:
#                 largest -= MIN_STEP_DEG
#             if smallest > largest:
#                 status = "resolution"
#                 break
#             angle = float(np.clip(self._angle(u_next), smallest, largest))
#             self._move(angle)
#             moves += 1

#         if fitted is not None:
#             self.shape = fitted  # aims the next wavelength's first move
#         best = len(tries) - 1
#         if status in ("resolution", "max_moves"):
#             best = int(np.argmin([abs(p - target_w) for _, p in tries]))
#             if best != len(tries) - 1:
#                 self._move(tries[best][0])
#                 moves += 1
#         return {
#             "status": status,
#             "angle_deg": self.angle,
#             "power_w": tries[best][1],
#             "moves": moves,
#             "angles_deg": [a for a, _ in tries],
#             "powers_w": [p for _, p in tries],
#         }

#     # ------------------------------------------------------------------
#     # helpers
#     # ------------------------------------------------------------------

#     def _u(self, angle_deg):
#         """u = cos(4 (theta - theta_max)): 1 at full transmission, -1 at the
#         minimum."""
#         return float(np.cos(np.deg2rad(4 * (angle_deg
#                                             - self.fit["max_angle_deg"]))))

#     def _angle(self, u):
#         """The angle with this u on the working range, theta_max to
#         theta_max + 45."""
#         return self.fit["max_angle_deg"] + float(
#             np.rad2deg(np.arccos(np.clip(u, -1.0, 1.0)))) / 4

#     def _from_full(self, angle_deg):
#         """Degrees from the nearest full-transmission angle, 0 to 45."""
#         return abs((angle_deg - self.fit["max_angle_deg"] + 45.0) % 90.0
#                    - 45.0)

#     def _rescaled(self, u, power_w):
#         """The last line found, scaled to pass through (u, power_w). A reading
#         of 0 or less gives a line that sends the plate to full transmission."""
#         offset, slope = self.shape
#         # Near the minimum the line's value is least certain: don't rescale by
#         # less than 1 % of its full-transmission power.
#         here = max(offset + slope * u, 0.01 * (offset + slope))
#         scale = max(power_w, 1e-15) / here
#         return offset * scale, slope * scale

#     def _move(self, angle_deg):
#         self.angle = float(self.motor.move_to(float(angle_deg)))
#         time.sleep(MOTOR_SETTLE_S)

#     def _read(self):
#         """Mean of readings_per_step readings, in W."""
#         return float(np.mean([self.pm.get_power()
#                               for _ in range(self.readings_per_step)]))


# def _line_through(a, b):
#     """The line P = C + D u through two (u, power) readings, as (C, D), or None
#     if it doesn't rise with u (readings too close to tell apart)."""
#     (u1, p1), (u2, p2) = a, b
#     if u1 == u2:
#         return None
#     slope = (p1 - p2) / (u1 - u2)
#     if slope <= 0:
#         return None
#     return p1 - slope * u1, slope


# def leak_ratio(input_file=LEAK_CAL_INPUT, leak_file=LEAK_CAL_LEAK,
#                smooth_nm=LEAK_SMOOTH_NM):
#     """The leak calibration: the meter's reading on the dichroic's leak as a
#     fraction of the power between the PBS and the dichroic, from the two runs
#     described in the module docstring.

#     Returns (ratio, record). ratio(wavelength_nm) gives the fraction at any
#     wavelength the runs cover, interpolated between their points, and raises
#     outside them. record holds the calibration, for the data file.
#     """
#     runs = [_load_data(f) for f in (input_file, leak_file)]
#     wavelengths = np.asarray(runs[0]["wavelength_nm"], dtype=float)
#     other = np.asarray(runs[1]["wavelength_nm"], dtype=float)
#     if other.shape != wavelengths.shape or not np.allclose(other, wavelengths):
#         raise ValueError(
#             f"The leak calibration's runs, {input_file} and {leak_file}, "
#             "must cover the same wavelengths, point for point."
#         )
#     bare = (np.asarray(runs[1]["mean_power_w"], dtype=float)
#             / np.asarray(runs[0]["mean_power_w"], dtype=float))
#     good = np.isfinite(bare) & (bare > 0)  # unfinished points are NaN
#     order = np.argsort(wavelengths[good])
#     wavelengths, bare = wavelengths[good][order], bare[good][order]

#     # Smooth in log: the ratio spans a decade, and its errors are relative.
#     log_ratio = np.log(bare)
#     if smooth_nm:
#         smoothed = _smooth(wavelengths, bare, np.ones(bare.size, dtype=bool),
#                            smooth_nm)
#         if not np.isfinite(smoothed).all():
#             raise ValueError(
#                 f"A {smooth_nm:g} nm smoothing is too narrow for the leak "
#                 "calibration's point spacing: the fit needs 5 of its points "
#                 f"within {1.58 * smooth_nm:.3g} nm of every wavelength. Use "
#                 "a wider leak_smooth_nm, or 0 for the bare ratio."
#             )
#         log_ratio = np.log(smoothed)
#     low, high = wavelengths[0], wavelengths[-1]

#     def ratio(wavelength_nm):
#         nm = np.asarray(wavelength_nm, dtype=float)
#         outside = nm[(nm < low - 1e-6) | (nm > high + 1e-6)]
#         if outside.size:
#             raise ValueError(
#                 f"{outside.flat[0]:.2f} nm is outside the leak calibration's "
#                 f"{low:.2f}-{high:.2f} nm."
#             )
#         return np.exp(np.interp(nm, wavelengths, log_ratio))

#     record = {
#         "input_file": str(input_file),
#         "leak_file": str(leak_file),
#         "smooth_nm": float(smooth_nm or 0),
#         "wavelength_nm": wavelengths.tolist(),
#         "ratio_bare": bare.tolist(),
#         "ratio": np.exp(log_ratio).tolist(),
#     }
#     return ratio, record


# def _load_data(file):
#     """A saved data file, from the path to its .txt file, or from its name
#     through the data manager."""
#     path = Path(str(file))
#     for candidate in (path, path.with_suffix(".txt")):
#         if candidate.is_file():
#             return json.loads(candidate.read_text(encoding="utf-8"))
#     try:
#         return dm.get_raw_data(str(file))
#     except Exception as err:
#         raise RuntimeError(
#             f"Couldn't load {file} through the data manager ({err!r}). Put "
#             "the full path to its .txt file in LEAK_CAL_INPUT / LEAK_CAL_LEAK "
#             "instead."
#         ) from err


# def _smooth(wl, y, keep, fwhm_nm, at=None, leave_out=False):
#     """Gaussian-weighted local quadratic fit to log(y) over the kept points: a
#     Savitzky-Golay-style smoother that also bridges the gaps left by removed
#     points. Evaluated where `at` is True (default: between the first and last
#     kept point, i.e. no extrapolation). With leave_out=True, the value at each
#     wavelength is predicted from its neighbours only, so a spike can't pull
#     the curve towards itself.

#     Copied from smooth() in plot_reflection_transmission.py, so the leak
#     calibration is smoothed the same way as R and T there.
#     """
#     out = np.full(wl.shape, np.nan)
#     ok = keep & np.isfinite(y) & (y > 0)
#     if not fwhm_nm or ok.sum() < 5:
#         return out
#     x, z = wl[ok], np.log(y[ok])
#     if at is None:
#         at = (wl >= x[0]) & (wl <= x[-1])
#     sigma = fwhm_nm / 2.3548
#     for i in np.where(at)[0]:
#         dx = x - wl[i]
#         w = np.exp(-0.5 * (dx / sigma) ** 2)
#         near = (w > 1e-3) & ~(leave_out & (np.abs(dx) < 1e-6))
#         if near.sum() < 5:
#             continue
#         sw = np.sqrt(w[near])
#         coef = np.linalg.lstsq(np.vander(dx[near], 3) * sw[:, None],
#                                z[near] * sw, rcond=None)[0]
#         out[i] = np.exp(coef[-1])
#     return out


# def _fmt_w(power_w):
#     """A power in W as text, in W, mW, uW or nW, whichever reads best."""
#     for scale, unit in ((1.0, "W"), (1e-3, "mW"), (1e-6, "uW")):
#         if abs(power_w) >= scale:
#             return f"{power_w / scale:#.4g}".rstrip(".") + f" {unit}"
#     return f"{power_w / 1e-9:#.4g}".rstrip(".") + " nW"


# def _curve(fit, angle_deg):
#     """The calibration curve: power, in W, at the given plate angle(s)."""
#     return fit["offset_w"] + fit["amplitude_w"] * np.cos(
#         np.deg2rad(4 * (np.asarray(angle_deg) - fit["max_angle_deg"])))


# def main(
#     wavelength_start_nm,
#     wavelength_stop_nm,
#     target_power_w,
#     num_steps=600,
#     tolerance=0.01,
#     readings_per_step=5,
#     num_readings=10,
#     average_count=20,
#     settle_s=1,
#     recalibrate_every=None,
#     aom_channels=None,
#     aom_warmup_s=300,
#     min_power_w=1e-9,
#     leak_calibration=(LEAK_CAL_INPUT, LEAK_CAL_LEAK),
#     leak_smooth_nm=LEAK_SMOOTH_NM,
#     do_plot=True,
#     do_save=True,
# ):
#     """Sweep the Ti:sapph, holding the power between the PBS and the dichroic
#     at the target at every wavelength.

#     Args:
#         wavelength_start_nm, wavelength_stop_nm, num_steps: the sweep, taken
#             in order, both ends included.
#         target_power_w: the power to hold between the PBS and the dichroic,
#             in W: one number for every wavelength, one per wavelength, or a
#             function of the wavelength in nm, e.g. lambda nm: 1e-3 * 800 / nm
#             for a constant photon rate.
#         tolerance: how close counts as there, as a fraction of the target.
#             Keep it above the scatter printed for each point, or the loop
#             chases noise and ends on max_moves.
#         readings_per_step: meter readings averaged at each angle the loop
#             tries.
#         num_readings: readings kept at each wavelength once the plate is set,
#             at least 2 so each point has a scatter.
#         average_count: samples the meter averages into each reading, about
#             3 ms each on the PM100D.
#         settle_s: wait after each wavelength change, for the Ti:sapph and the
#             meter.
#         recalibrate_every: repeat the calibration turn every this many points,
#             in case the curve shifts over the sweep. None calibrates once, at
#             the first wavelength.
#         aom_channels: pulse streamer digital channel(s) of the Ti:sapph AOM,
#             held high to keep it open for the scan. None leaves the AOM alone,
#             for a meter that sits before it.
#         aom_warmup_s: how long to hold the AOM open at the first wavelength
#             before the plate calibration, so it is at its working
#             temperature before anything is measured. Ignored with
#             aom_channels=None.
#         min_power_w: the light check, on the meter: less than this on the
#             leak at full transmission stops the run.
#         leak_calibration: the leak calibration's two runs, (input, leak), by
#             file name or path; see the module docstring. None if the meter
#             reads the power directly, with no dichroic.
#         leak_smooth_nm: smoothing of the leak calibration, in nm; 0 for the
#             bare point-by-point ratio.

#     Returns the same dict that is saved.
#     """
#     wavelengths = np.linspace(float(wavelength_start_nm),
#                               float(wavelength_stop_nm), int(num_steps))
#     n_pts = int(wavelengths.size)
#     targets = _targets(target_power_w, wavelengths)
#     num_readings = int(num_readings)
#     if num_readings < 2:
#         raise ValueError("num_readings must be at least 2, for a scatter")
#     if recalibrate_every is not None and int(recalibrate_every) < 1:
#         raise ValueError("recalibrate_every must be at least 1, or None")
#     aom = ([] if aom_channels is None
#            else np.atleast_1d(aom_channels).astype(int).tolist())
#     warmup_s = float(aom_warmup_s) if aom else 0.0
#     # The meter reads the dichroic's leak, a known fraction of the power
#     # before the dichroic at each wavelength, so the loop aims the meter at
#     # target * fraction. Raises now if the sweep leaves the calibration.
#     if leak_calibration is None:
#         ratios, leak_record = np.ones(n_pts), None
#     else:
#         ratio, leak_record = leak_ratio(*leak_calibration,
#                                         smooth_nm=leak_smooth_nm)
#         ratios = np.atleast_1d(ratio(wavelengths))
#     meter_targets = targets * ratios

#     tb.reset_cfm()
#     kpl.init_kplotlib()
#     tisapph = tb.get_server_tisapph()
#     pulsegen_server = tb.get_server_pulse_streamer()
#     cxn = labrad.connect()

#     record = {
#         "meter_wavelength_nm": np.full(n_pts, np.nan),
#         "plate_angle_deg": np.full(n_pts, np.nan),
#         # the meter's own readings, on the leak
#         "meter_powers_w": np.full((n_pts, num_readings), np.nan),
#         "reading_times_s": np.full((n_pts, num_readings), np.nan),
#         "status": [None] * n_pts,
#         "moves": [None] * n_pts,
#         # every angle the loop tried at each wavelength, with its meter reading
#         "tries": [None] * n_pts,
#     }
#     calibrations = []
#     settings = {
#         "tolerance": float(tolerance),
#         "readings_per_step": int(readings_per_step),
#         "num_readings": num_readings,
#         "average_count": int(average_count),
#         "settle_s": float(settle_s),
#         "recalibrate_every": recalibrate_every,
#         "aom_channels": aom,
#         # how long the AOM was to be held open before the run, in s: 0 with
#         # no AOM to hold
#         "aom_warmup_s": warmup_s,
#         "motor_settle_s": MOTOR_SETTLE_S,
#         "min_step_deg": MIN_STEP_DEG,
#         "max_moves": MAX_MOVES,
#         "leak_smooth_nm": float(leak_smooth_nm or 0),
#     }
#     timestamp = dm.get_time_stamp()
#     out_path = dm.get_file_path(__file__, timestamp, "tisapph-power-lock")

#     print("=" * 68)
#     print(f"Ti:sapph POWER LOCK   {wavelengths[0]:.3f} -> "
#           f"{wavelengths[-1]:.3f} nm, {n_pts} points")
#     print("=" * 68)
#     if np.ptp(targets) == 0:
#         print(f"target    = {_fmt_w(targets[0])} between the PBS and the "
#               "dichroic")
#     else:
#         print(f"target    = {_fmt_w(targets.min())} to "
#               f"{_fmt_w(targets.max())} between the PBS and the dichroic")
#     if leak_record is None:
#         print("leak      = none: the meter reads that power directly")
#     else:
#         print(f"leak      = {100 * ratios.min():.3g} to "
#               f"{100 * ratios.max():.3g} % of it on the meter, smoothed over "
#               f"{leak_smooth_nm:g} nm")
#     print(f"tolerance = {100 * tolerance:.3g} % of target, "
#           f"{readings_per_step} readings per try, up to {MAX_MOVES} moves")
#     print(f"readings  = {num_readings} per point   settle = {settle_s} s")
#     if aom:
#         print(f"AOM       = held open on channel(s) {aom}, from a "
#               f"{warmup_s:g} s warm-up to the end")
#     else:
#         print("AOM       = left alone, so no warm-up")
#     if do_save:
#         print(f"saving to  {out_path}")
#     else:
#         print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

#     fig = axes = None
#     points_done = 0
#     stopped = False  # by the safe-stop key during the warm-up
#     # The meter during the AOM warm-up, filled as the readings come.
#     warmup = {"time_s": [], "meter_power_w": []}
#     t0 = time.time()
#     tb.init_safe_stop()
#     try:
#         pm = getattr(cxn, POWER_METER)
#         motor = getattr(cxn, MOTOR)
#         # Fail now, not at point 437, if the sensor doesn't cover the sweep.
#         pm.set_wavelength(float(wavelengths.max()))
#         pm.set_wavelength(float(wavelengths.min()))
#         settings["average_count"] = int(
#             pm.set_average_count(int(average_count)))
#         print(f"meter     = averaging {settings['average_count']} samples "
#               "per reading")
#         if aom:
#             # Digital channels high, no analog outputs, as in
#             # do_pulse_gen_constant.
#             pulsegen_server.constant(aom, [], [])
#         lock = HwpPowerLock(pm, motor, tolerance, readings_per_step)
#         if do_plot:
#             fig, axes = _build_figure()
#         # The AOM's warm-up, once, at the first wavelength, before the plate
#         # calibration. It stays open from here to the end, through every
#         # change of wavelength.
#         if warmup_s > 0:
#             tisapph.set_wavelength_nm(float(wavelengths[0]))
#             pm.set_wavelength(float(wavelengths[0]))
#             time.sleep(settle_s)
#             print(f"\nwarming the AOM up: {warmup_s:g} s with it open at "
#                   f"{wavelengths[0]:.3f} nm")
#             print(f"every {WARMUP_PRINT_S:g} s, the mean power before the "
#                   "dichroic since the line before, and its change:")
#             stopped = _warm_up(pm, warmup_s, warmup, axes, ratios[0])

#         t0 = time.time()
#         for i, (wavelength, target) in enumerate(zip(wavelengths, targets)):
#             if stopped or tb.safe_stop():
#                 print("\n[STOPPED] user interrupt")
#                 break
#             # 1. Tune the Ti:sapph, and the meter's correction to match.
#             tisapph.set_wavelength_nm(float(wavelength))
#             record["meter_wavelength_nm"][i] = pm.set_wavelength(
#                 float(wavelength))
#             time.sleep(settle_s)
#             if i == 0 or (recalibrate_every
#                           and i % int(recalibrate_every) == 0):
#                 print(f"\ncalibrating the plate at {wavelength:.3f} nm...")
#                 fit = lock.calibrate(min_power_w)
#                 print(f"  before the dichroic: "
#                       f"{_fmt_w(fit['full_power_w'] / ratios[i])} at full "
#                       f"transmission, "
#                       f"{_fmt_w(fit['minimum_power_w'] / ratios[i])} at the "
#                       "minimum\n")
#                 calibrations.append({"point": i,
#                                      "wavelength_nm": float(wavelength),
#                                      "leak_ratio": float(ratios[i]), **fit})

#             # 2-4. Turn the plate until the meter shows the target's share of
#             # the leak, then fine-tune.
#             result = lock.set_power(meter_targets[i])
#             if (result["status"] == "above_max"
#                     and result["power_w"] < min_power_w):
#                 raise RuntimeError(
#                     f"Only {result['power_w']:.3g} W on the meter at full "
#                     f"transmission at "
#                     f"{wavelength:.3f} nm, below min_power_w = "
#                     f"{min_power_w:.3g} W: the light is gone. Check the "
#                     "shutter and the Ti:sapph."
#                 )
#             record["plate_angle_deg"][i] = result["angle_deg"]
#             record["status"][i] = result["status"]
#             record["moves"][i] = result["moves"]
#             record["tries"][i] = {"angle_deg": result["angles_deg"],
#                                   "power_w": result["powers_w"]}
#             for k in range(num_readings):
#                 record["meter_powers_w"][i, k] = pm.get_power()
#                 record["reading_times_s"][i, k] = time.time() - t0
#             points_done = i + 1

#             meter = record["meter_powers_w"][i]
#             mean = meter.mean() / ratios[i]  # back before the dichroic
#             spread = 100 * meter.std(ddof=1) / abs(meter.mean())
#             left = (time.time() - t0) / points_done * (n_pts - points_done)
#             off = 100 * (mean - target) / target
#             print(f"  [{points_done:>4d}/{n_pts}] {wavelength:8.3f} nm  "
#                   f"{mean * 1e3:9.4f} mW ({off:+6.2f} %, +/- {spread:4.2f} %)"
#                   f"  meter {_fmt_w(meter.mean()):>10s}  plate "
#                   f"{result['angle_deg']:7.3f} deg  {result['moves']} moves  "
#                   f"{result['status']}  ~{left / 60:.0f} min left")
#             if do_plot:
#                 _update_figure(axes, calibrations[-1],
#                                wavelengths[:points_done],
#                                targets[:points_done],
#                                record["meter_powers_w"][:points_done]
#                                / ratios[:points_done, None],
#                                record["plate_angle_deg"][:points_done],
#                                record["status"][:points_done], tolerance)
#             if do_save and points_done % SAVE_EVERY == 0:
#                 _save(_package(timestamp, wavelengths, targets, ratios,
#                                leak_record, record, calibrations, warmup,
#                                points_done, settings, time.time() - t0),
#                       out_path)

#     except KeyboardInterrupt:
#         print("\ninterrupted -- saving what we have")
#     finally:
#         if aom:
#             try:
#                 pulsegen_server.reset()  # closes the AOM, as in
#             except Exception:            # do_pulse_gen_constant
#                 print(traceback.format_exc())
#         tb.reset_cfm()
#         tb.reset_safe_stop()
#         cxn.disconnect()
#         raw = _package(timestamp, wavelengths, targets, ratios, leak_record,
#                        record, calibrations, warmup, points_done, settings,
#                        time.time() - t0)
#         if points_done:
#             counts = Counter(record["status"][:points_done])
#             print("\nstatus: " + ", ".join(f"{n} {s}" for s, n in
#                                            counts.most_common()))
#         if do_save and (points_done or warmup["time_s"]):
#             _save(raw, out_path, fig)
#             print(f"Saved {points_done}/{n_pts} points to {out_path}")

#     return raw


# def _warm_up(pm, duration_s, warmup, axes, ratio):
#     """Hold for duration_s with the AOM open: its warm-up. Reads the meter
#     once every WARMUP_READ_EVERY_S into warmup as the readings come, so an
#     interrupted warm-up still saves them, and prints the power before the
#     dichroic every WARMUP_PRINT_S with its change, which shows when the AOM
#     has settled. ratio is the leak's fraction at this wavelength. Returns
#     whether the safe-stop key cut it short."""
#     times, readings = warmup["time_s"], warmup["meter_power_w"]
#     next_print, printed, last_mean = WARMUP_PRINT_S, 0, None
#     t_start = time.perf_counter()
#     while True:
#         start = time.perf_counter()
#         readings.append(float(pm.get_power()))
#         t = time.perf_counter() - t_start
#         times.append(t)
#         done = t >= duration_s
#         if done or t >= next_print:
#             # the mean of the readings since the line before, converted
#             # to the power before the dichroic
#             mean = float(np.mean(readings[printed:])) / ratio
#             printed = len(readings)
#             next_print = (t // WARMUP_PRINT_S + 1) * WARMUP_PRINT_S
#             change = ("" if not last_mean
#                       else f"   {100 * (mean / last_mean - 1):+6.2f} %")
#             print(f"  {t:5.0f} s   {mean * 1e3:9.4f} mW{change}")
#             last_mean = mean
#         if tb.safe_stop():
#             return True
#         if axes is not None:
#             _draw_warmup(axes, times, readings, duration_s, ratio)
#         if done:
#             return False
#         time.sleep(max(0.0, start + WARMUP_READ_EVERY_S
#                        - time.perf_counter()))


# def _targets(target_power_w, wavelengths):
#     """The target power, in W, at each wavelength."""
#     if callable(target_power_w):
#         targets = np.array([float(target_power_w(float(nm)))
#                             for nm in wavelengths])
#     else:
#         targets = np.asarray(target_power_w, dtype=float)
#         if targets.ndim == 0:
#             targets = np.full(wavelengths.size, float(targets))
#     if targets.shape != wavelengths.shape:
#         raise ValueError(f"target_power_w gives {targets.size} targets for "
#                          f"{wavelengths.size} wavelengths")
#     if not np.all(targets > 0):
#         raise ValueError("target_power_w must be positive, in W")
#     return targets


# def _package(timestamp, wavelengths, targets, ratios, leak_record, record,
#              calibrations, warmup, points_done, settings, elapsed_s):
#     """One flat dict with everything needed to re-analyse offline. Points not
#     measured are NaN, or None for status, moves and tries. Powers are between
#     the PBS and the dichroic, except meter_*, tries, calibrations and warmup,
#     which are the meter's readings on the leak: divide by leak_ratio to
#     convert (the first wavelength's, for warmup)."""
#     meter = record["meter_powers_w"]
#     powers = meter / ratios[:, None]
#     mean = np.full(wavelengths.size, np.nan)
#     std = np.full(wavelengths.size, np.nan)
#     mean[:points_done] = powers[:points_done].mean(axis=1)
#     std[:points_done] = powers[:points_done].std(axis=1, ddof=1)
#     return {
#         "timestamp": timestamp,
#         "routine": "tisapph_power_lock",
#         "power_meter": POWER_METER,
#         "motor": MOTOR,
#         "wavelength_nm": wavelengths.tolist(),
#         "target_power_w": targets.tolist(),
#         # the meter's reading per W between the PBS and the dichroic
#         "leak_ratio": ratios.tolist(),
#         "meter_target_w": (targets * ratios).tolist(),
#         "meter_wavelength_nm": record["meter_wavelength_nm"].tolist(),
#         "plate_angle_deg": record["plate_angle_deg"].tolist(),
#         "mean_power_w": mean.tolist(),
#         "std_power_w": std.tolist(),
#         "powers_w": powers.tolist(),
#         "meter_powers_w": meter.tolist(),
#         "reading_times_s": record["reading_times_s"].tolist(),
#         "status": list(record["status"]),
#         "moves": list(record["moves"]),
#         "tries": list(record["tries"]),
#         # each plate calibration turn: its readings and the fitted curve
#         "calibrations": list(calibrations),
#         # the meter during the AOM warm-up, at the first wavelength: its
#         # readings in W, at their times in s from the warm-up's start
#         "warmup": warmup,
#         # the leak calibration used: its runs and ratio, bare and smoothed
#         "leak_calibration": leak_record,
#         "points_completed": int(points_done),
#         **settings,
#         "elapsed_s": float(elapsed_s),
#     }


# def _save(raw, out_path, fig=None):
#     """Write the data file (and the figure). A failed save is reported, not
#     fatal: the next one catches up."""
#     try:
#         dm.save_raw_data(raw, out_path)
#         if fig is not None:
#             dm.save_figure(fig, out_path)
#     except Exception:
#         print("  [save] failed -- continuing")
#         print(traceback.format_exc())


# def _build_figure():
#     fig, axes = plt.subplots(2, 2, figsize=(11, 7))
#     return fig, axes


# def _update_figure(axes, fit, wavelengths, targets, powers, angles, statuses,
#                    tolerance):
#     """Redraw from scratch: the latest calibration turn with its fit, the
#     plate angle, the power against the target, and how far off it is."""
#     mean = powers.mean(axis=1)
#     std = powers.std(axis=1, ddof=1)
#     off = 100 * (mean - targets) / targets
#     missed = np.array([s != "ok" for s in statuses])
#     for ax in axes.flat:
#         ax.cla()

#     ax = axes[0, 0]
#     start = fit["max_angle_deg"]
#     to_mw = 1e3 / fit["leak_ratio"]  # meter readings to mW before the dichroic
#     grid = np.linspace(0, max(90, start + 45), 400)
#     ax.plot(grid, to_mw * _curve(fit, grid), "-", label="fit")
#     ax.plot(fit["angles_deg"], to_mw * np.asarray(fit["powers_w"]), ".",
#             label="readings")
#     ax.axvspan(start, start + 45, alpha=0.15, label="working range")
#     ax.set_xlabel("plate angle (deg)")
#     ax.set_ylabel("before the dichroic (mW)")
#     ax.set_title(f"plate calibration at {fit['wavelength_nm']:.1f} nm")
#     ax.legend()

#     ax = axes[0, 1]
#     ax.plot(wavelengths, angles, ".")
#     ax.set_xlabel("wavelength (nm)")
#     ax.set_ylabel("plate angle (deg)")
#     ax.set_title("plate angle")

#     ax = axes[1, 0]
#     ax.errorbar(wavelengths, 1e3 * mean, yerr=1e3 * std, fmt=".", capsize=2,
#                 label="measured")
#     ax.plot(wavelengths, 1e3 * targets, "-", label="target")
#     ax.set_xlabel("wavelength (nm)")
#     ax.set_ylabel("power (mW)")
#     ax.set_title("power between the PBS and the dichroic")
#     ax.legend()

#     ax = axes[1, 1]
#     ax.axhspan(-100 * tolerance, 100 * tolerance, alpha=0.15,
#                label="tolerance")
#     ax.plot(wavelengths, off, ".")
#     if missed.any():
#         ax.plot(wavelengths[missed], off[missed], "x", color="red",
#                 label="not ok")
#     ax.set_xlabel("wavelength (nm)")
#     ax.set_ylabel("off target (%)")
#     ax.set_title("deviation from target")
#     ax.legend()
#     axes[0, 0].figure.tight_layout()  # after the labels exist
#     plt.pause(0.01)


# def _draw_warmup(axes, times, readings, duration_s, ratio):
#     """The meter during the AOM warm-up, until the first point replaces it:
#     the power before the dichroic against time, and each reading against the
#     mean of the last WARMUP_PRINT_S, which levels off at 0 once the AOM has
#     settled. The bottom panels stay hidden until then. ratio is the leak's
#     fraction at this wavelength."""
#     t = np.asarray(times)
#     p = np.asarray(readings) / ratio  # before the dichroic
#     latest = p[t > t[-1] - WARMUP_PRINT_S].mean()
#     for ax in axes.flat:
#         ax.cla()
#     for ax in axes[1]:
#         ax.set_axis_off()  # _update_figure's cla() turns them back on
#     ax = axes[0, 0]
#     ax.plot(t, p * 1e3, ".")
#     ax.set_ylabel("before the dichroic (mW)")
#     ax.set_title(f"AOM warm-up: {max(0.0, duration_s - t[-1]):.0f} s left")
#     ax = axes[0, 1]
#     with np.errstate(divide="ignore", invalid="ignore"):
#         ax.plot(t, 100 * (p / latest - 1), ".")
#     ax.set_ylabel(f"vs. the last {WARMUP_PRINT_S:g} s (%)")
#     ax.set_title("AOM drift")
#     for ax in axes[0]:
#         ax.set_xlabel("time into the warm-up (s)")
#         ax.set_xlim(0, duration_s)
#     axes[0, 0].figure.tight_layout()
#     plt.pause(0.01)


# if __name__ == "__main__":
#     main(
#         wavelength_start_nm=722.0,
#         wavelength_stop_nm=722.0,
#         # The power between the PBS and the dichroic. One number for every
#         # wavelength; also takes one per wavelength, or a function of the
#         # wavelength in nm. The leak calibration's input run bottoms out at
#         # 1.9 mW, at 725 nm: if the plate was at full transmission for it, a
#         # constant target has to stay below that.
#         target_power_w=400e-3,
#         num_steps=1,
#         # Meter after the AOM: hold it open. Meter before it: None.
#         aom_channels=[TISAPPH_AOM_CHANNEL],
#         # Hold the AOM open this long, in s, before the plate calibration, so
#         # it's warm when the run starts. Ignored with aom_channels=None.
#         aom_warmup_s=60,
#     )
#     plt.show()












###### Photodiode on the pickoff (PDA8A2, read by the Keithley DAQ6510) instead of the PM100D on the dichroic's leak
"""
tisapph_power_lock

Holds the Ti:sapph power at a target while the wavelength changes. The beam
goes through a half-wave plate on the KDC101 rotation stage
(motor_THOR_kdc101), a PBS, the pickoff, then the dichroic. Turning the plate
sets how much the PBS transmits. The power monitor is the PDA8A2 photodiode on
the pickoff's reflection, read by the Keithley DAQ6510
(utils/pd_power_meter.py), and the photodiode calibration
(Tisapph_pd_calibration; its file goes in PD_CAL_FILE) converts its volts to
the power the pickoff transmits toward the dichroic. The target and every
power reported are that power.

This replaces the PM100D on the dichroic's leak and its leak calibration: that
version is above, commented out. HwpPowerLock, leak_ratio and the PM100D's
constants are still here, unchanged, for routines that import them.

At each wavelength, in order:
  1. tune the Ti:sapph, and switch the photodiode's calibration to the
     wavelength;
  2. turn the plate to the angle the plate calibration gives for the target,
     and read the photodiode there;
  3. fine-tune: correct the angle from each reading until it is within
     `tolerance` of the target.

HOW THE ANGLE IS FOUND
----------------------
Behind a PBS, the power through a half-wave plate at angle theta is
    P(theta) = C + D cos(4 (theta - theta_max)),
which repeats every 90 degrees: full transmission at theta_max, the minimum 45
degrees later. A new wavelength scales C and D with the laser power but leaves
theta_max in place, because the polarization coming in sets it. Where the
plate isn't exactly half-wave, the minimum only gets shallower.

So the run starts with a plate calibration: the plate turns through 90
degrees and the readings are fit with that curve. After that the plate stays
between theta_max and theta_max + 45, where each target has one angle. In
u = cos(4 (theta - theta_max)), which runs from 1 at full transmission to -1 at
the minimum, the curve is a straight line, P = C + D u, so the loop aims along
straight lines in u. At each wavelength, the first move uses the last line
found (the plate calibration's, at first) rescaled through the first reading,
which is taken where the last wavelength ended. After that it uses a line
through two readings: the nearest on either side of the target once there are
both. That picks up both the new laser power and the new depth of the
minimum, which changes with wavelength. Each reading also boxes the answer in
from one side, and no move leaves the box, so the loop converges even where
the curve is off, e.g. if theta_max shifts with wavelength.

The loop stops at the first reading within `tolerance` of the target (status
"ok"), or with one of:
  above_max    the target needs more than full transmission gives at this
               wavelength; the plate stays at full transmission.
  below_min    the target is below what the PBS still passes at the minimum.
  resolution   the readings box the angle in tighter than the stage can step;
               the plate goes back to the best reading.
  max_moves    out of moves; the plate goes back to the best reading.

Two things limit how well this can work. The target has to be reachable at
every wavelength: keep it under the lowest point of tisapph_power_vs_wavelength
taken with the plate at full transmission. And a target that is a small
fraction of the laser power puts the plate near its minimum, where a tiny
angle error is a large fraction of the power and the PBS's floor is close.

THE PHOTODIODE
--------------
A reading is P = (V - dark) / k:
  * k, the photodiode's volts per W toward the dichroic, comes from the
    photodiode calibration at each wavelength of the sweep, interpolated
    between the wavelengths it was taken at. A sweep that leaves the
    calibration's range stops before it starts.
  * dark is read for DARK_S at the start, with the AOM still closed, and again
    at the end, to show whether it moved. At the smallest signals a drift of
    tenths of a mV is a few % of the power; the run warns when a target gets
    there.
Each reading of the lock is readings_per_step get_power() calls, one by
default: each is the mean of pd_readings readings (about 50 a second), all
started after it's called, so the wait after a move is only
PD_MOTOR_SETTLE_S, for the stage itself.

The photodiode saturates at pdm.SATURATION_V, and a target that would bring it
within PD_HEADROOM of that stops the run before it starts. Saturation along
the way is expected:
  * the plate calibration turn passes through full transmission, so it takes
    PD_CALIBRATION_POINTS angles rather than 18, and leaves the ones where the
    photodiode saturated out of the fit;
  * in the lock, a saturated reading is still more than the target, so the
    loop turns the plate the right way.
Each point says whether any of its readings saturated (pd_saturated).

BACKLASH
--------
The stage's gears have lash (PRM1Z8: +-0.3 deg). Kinesis corrects it by
making every move in the negative direction overshoot and come back, which on
the working range means a moment of MORE power. So by default
(backlash="software") the run turns Kinesis's correction off and makes every
move arrive at its angle from above instead: a move to a larger angle first
goes APPROACH_OVERSHOOT_DEG past it. The lash is then always taken up the same
way, and the overshoot is toward less power: a short dip, never a flash.
Kinesis's setting is put back at the end.
  backlash="kinesis"  leave Kinesis's correction as it is.
  backlash="off"      no correction at all.
Needs the updated Motor_thor_kdc101.py (set_backlash); with the old one the
run falls back to "kinesis" and says so.

LIGHT PATH
----------
The photodiode is after the Ti:sapph AOM, so the AOM is held open on
aom_channels from the warm-up to the end of the run, and the pulse streamer is
reset at the end, which closes it. The plate calibration turns the plate
through full transmission, so everything after the PBS briefly gets the
laser's full power.

AOM WARM-UP
-----------
The AOM's transmission drifts while it comes up to its working temperature.
So the run first holds the AOM open for aom_warmup_s at the first wavelength,
as tisapph_power_vs_wavelength does, and only then calibrates the plate. The
plate stays where it was left meanwhile. The photodiode is read all through
the warm-up: every WARMUP_PRINT_S the power is printed with its change since
the line before, the plot shows it until the first point replaces it, and the
readings are saved under "warmup". The AOM then stays open through every
change of wavelength to the end of the run, so it warms up only once.

The light check comes with the plate calibration, after the warm-up, so a
blocked beam only stops the run then; it shows in the warm-up's printout and
plot well before.

DATA
----
As with the PM100D, minus the leak calibration. powers_w (the readings kept at
each wavelength), mean_power_w and std_power_w are toward the dichroic, and so
are the powers under tries, calibrations and warmup. pd_k_v_per_w gives k at
each wavelength, and photodiode the dark levels, the calibration used and the
DAQ's settings, so a reading's volts are dark_start_v + k P.

FROM ANOTHER ROUTINE
--------------------
    from utils import pd_power_meter as pdm
    cal = pdm.PDCalibration.load(PD_CAL_FILE)
    pd = pdm.PDPowerMeter(getattr(cxn, pdm.DAQ_SERVER), cal, average_count=20)
    pd.start()
    pd.measure_dark(DARK_S)             # with the AOM closed
    lock = PdHwpPowerLock(pd, getattr(cxn, MOTOR))
    lock.calibrate()                    # once, with the AOM open
    # then at each wavelength, after tuning the Ti:sapph, calling
    # pd.set_wavelength(wavelength_nm) and waiting for it to settle:
    result = lock.set_power(target_w)
    # result["status"] is "ok" on target; its powers are toward the dichroic
"""

import json
import time
import traceback
from collections import Counter
from pathlib import Path

import labrad
import matplotlib.pyplot as plt
import numpy as np

import utils.kplotlib as kpl
import utils.tool_belt as tb
from utils import data_manager as dm

# utils/pd_power_meter.py is imported inside main(), so routines that only use
# HwpPowerLock or leak_ratio from here don't load the DAQ's module.

# The PM100D isn't used here any more; kept for routines that import it.
POWER_METER = "power_meter_THOR_pm100d_cryo"
MOTOR = "motor_THOR_kdc101"

# Pulse streamer digital channel that opens the Ti:sapph AOM, the one
# do_pulse_gen_constant opens.
TISAPPH_AOM_CHANNEL = 3

# The photodiode calibration from Tisapph_pd_calibration: the full path to its
# .txt file, or its name for the data manager. It must cover every wavelength
# of the sweep. confocal_tisapph_counts_vs_power has its own PD_CAL_FILE: keep
# the two the same.
PD_CAL_FILE = r"G:\nvdata\pc_cryo\branch_master\Tisapph_pd_leak_calibration\2026_12\2026_12_04-23_54_55-tisapph-pd-calibration.txt"

# Rewrite the data file every this many points, and at the end. Each save is
# a complete file, so this only bounds what an outright crash can lose.
SAVE_EVERY = 25

# During the AOM warm-up, read the photodiode once every this many s; each
# reading also redraws the plot and checks the safe-stop key. The AOM drifts
# over minutes, so once a second shows it.
WARMUP_READ_EVERY_S = 1.0

# Print the power this often during the AOM warm-up, in s: the mean of the
# readings since the line before, and its change from that line's.
WARMUP_PRINT_S = 30.0

# Readings in HwpPowerLock's calibration turn, evenly spaced over 90 degrees.
CALIBRATION_POINTS = 18

# HwpPowerLock's wait after each plate move before reading. Enough for a
# photodiode head; a thermal head needs a few of its time constants, i.e.
# seconds.
MOTOR_SETTLE_S = 0.3

# The photodiode lock's calibration turn takes this many angles over 90
# degrees, more than CALIBRATION_POINTS, because the angles where the
# photodiode saturates drop out of the fit; at least PD_MIN_FIT_POINTS must
# remain.
PD_CALIBRATION_POINTS = 36
PD_MIN_FIT_POINTS = 6

# The photodiode lock's wait after each plate move. The photodiode meter only
# averages readings that start after it's asked, so this only covers the
# stage's own settling.
PD_MOTOR_SETTLE_S = 0.1

# With backlash="software", a move to a larger angle first goes this far past
# it, so every angle is reached moving down. It has to be more than the
# stage's lash (PRM1Z8: +-0.3 deg); the plate itself only goes (overshoot -
# lash) past the target, so the dip is short and shallow.
APPROACH_OVERSHOOT_DEG = 0.6

# The photodiode's dark level: read this long, after this wait for its amp to
# settle once the AOM has closed.
DARK_S = 1.0
DARK_SETTLE_S = 0.3
# A dark level beyond this means light on the photodiode with the AOM closed
# (room light, or the AOM isn't closed): warn.
DARK_MAX_V = 0.02
# Warn if the dark level moved by more than this over the run.
DARK_DRIFT_WARN_V = 0.5e-3

# Targets must keep the photodiode below this fraction of its saturation, and
# below PD_LOW_SIGNAL_V a warning says the dark level's drift matters.
PD_HEADROOM = 0.9
PD_LOW_SIGNAL_V = 5e-3

# The loop never aims closer than this to an angle it has already read: about
# the stage's minimum incremental motion (see its spec sheet). If the stage
# makes smaller moves reliably, lowering it lets the loop get closer on steep
# parts of the curve; the angles it reached are saved under "tries".
MIN_STEP_DEG = 0.01

# Plate moves per wavelength before settling for the best reading.
MAX_MOVES = 12

# The leak calibration of the PM100D version, not used here any more; kept for
# routines that import it. Its two tisapph_power_vs_wavelength runs, by file
# name or by the full path to each .txt file: the meter between the PBS and
# the dichroic, then on the dichroic's leak.
LEAK_CAL_INPUT = r"G:\nvdata\pc_cryo\branch_master\Tisapph_power_vs_wavelength\2026_11\2026_11_18-17_37_04-tisapph-power-vs-wavelength"
LEAK_CAL_LEAK = r"G:\nvdata\pc_cryo\branch_master\Tisapph_power_vs_wavelength\2026_11\2026_11_18-17_52_24-tisapph-power-vs-wavelength"

# Smoothing of the leak calibration, in nm; 0 for the bare ratio. 3 nm keeps
# the dichroic's features and drops the Ti:sapph's point-to-point pattern.
LEAK_SMOOTH_NM = 2.0


class HwpPowerLock:
    """Sets the power after the PBS by turning the half-wave plate in front of
    it, as the module docstring describes. Works with any meter: it only ever
    calls pm.get_power(), in W. PdHwpPowerLock, below, is this on the
    photodiode.

    Args:
        pm, motor: the power meter and motor servers.
        tolerance: how close to the target counts as there, as a fraction of
            the target.
        readings_per_step: meter readings averaged at each angle tried.
    """

    def __init__(self, pm, motor, tolerance=0.01, readings_per_step=5):
        self.pm = pm
        self.motor = motor
        self.tolerance = float(tolerance)
        self.readings_per_step = int(readings_per_step)
        self.fit = None    # set by calibrate()
        self.shape = None  # (C, D) of the last line found, set by calibrate()
        self.angle = float(motor.get_position())

    # ------------------------------------------------------------------
    # calibration
    # ------------------------------------------------------------------

    def calibrate(self, min_power_w=10e-9):
        """Turn the plate through one 90-degree period, reading at evenly
        spaced angles, and fit the curve from the module docstring in its
        linear form, P = a + b cos(4 theta) + c sin(4 theta). Keeps the fit
        for set_power and returns it, with the readings.

        min_power_w: the light check. If no reading on the turn reaches it,
            the light isn't getting to the meter, and this raises.
        """
        angles = np.empty(CALIBRATION_POINTS)
        powers = np.empty(CALIBRATION_POINTS)
        for i in range(CALIBRATION_POINTS):
            self._move(i * 90.0 / CALIBRATION_POINTS)
            angles[i] = self.angle
            powers[i] = self._read()
        if powers.max() < min_power_w:
            raise RuntimeError(
                f"At most {powers.max():.3g} W on the meter over the "
                f"calibration turn, below min_power_w = {min_power_w:.3g} W: "
                "the Ti:sapph light isn't reaching it. Check the shutter, "
                "that the meter is in the beam (on the dichroic's leak), and, "
                "if it sits after the AOM, aom_channels."
            )

        x = np.deg2rad(4 * angles)
        basis = np.column_stack([np.ones_like(x), np.cos(x), np.sin(x)])
        coeffs = np.linalg.lstsq(basis, powers, rcond=None)[0]
        offset, b, c = (float(v) for v in coeffs)
        amplitude = float(np.hypot(b, c))
        if amplitude < 0.2 * offset:
            raise RuntimeError(
                "Turning the plate only moves the power between "
                f"{(offset - amplitude) * 1e3:.4g} and "
                f"{(offset + amplitude) * 1e3:.4g} mW. Check that the stage "
                "turns the plate, and that the meter reads what the PBS "
                "transmits."
            )
        fit = {
            "max_angle_deg": float(np.rad2deg(np.arctan2(c, b)) / 4 % 90),
            "offset_w": offset,
            "amplitude_w": amplitude,
            "full_power_w": offset + amplitude,
            "minimum_power_w": offset - amplitude,
            "residual_rms_w": float(
                np.sqrt(np.mean((powers - basis @ coeffs) ** 2))),
            "angles_deg": angles.tolist(),
            "powers_w": powers.tolist(),
        }
        self.fit = fit
        self.shape = (offset, amplitude)  # the line set_power aims with first
        print(f"plate calibration: full transmission at "
              f"{fit['max_angle_deg']:.2f} deg, meter "
              f"{_fmt_w(fit['full_power_w'])}; minimum at "
              f"{fit['max_angle_deg'] + 45:.2f} deg, meter "
              f"{_fmt_w(fit['minimum_power_w'])}")
        if fit["residual_rms_w"] > 0.1 * amplitude:
            print(f"  [warning] the readings stray "
                  f"{100 * fit['residual_rms_w'] / amplitude:.0f} % of the "
                  "swing from the fitted curve: check for clipping or a "
                  "moving beam. Carrying on, since the loop corrects from "
                  "readings, but expect more moves.")
        return fit

    # ------------------------------------------------------------------
    # setting the power
    # ------------------------------------------------------------------

    def set_power(self, target_w):
        """Turn the plate until the meter reads target_w (W) within the
        tolerance. Returns the status (see the module docstring), the angle
        the plate ended at and the reading there, the moves made, and every
        angle tried with its reading."""
        if self.fit is None:
            raise RuntimeError("Run calibrate() before set_power().")
        target_w = float(target_w)
        tol = self.tolerance * target_w
        # Readings as (u, power): the latest under and over the target.
        below = above = None
        tries = []     # (angle, power) for every angle tried
        fitted = None  # the latest line through two readings
        moves = 0
        status = "max_moves"
        while True:
            power = self._read()
            u = self._u(self.angle)
            tries.append((self.angle, power))
            error = power - target_w
            if abs(error) <= tol:
                status = "ok"
                break
            # Power rises with u: too much puts the answer at a smaller u, too
            # little at a larger one. A reading that contradicts the latest
            # one on the other side (drift, noise) replaces it.
            if error > 0:
                if self._from_full(self.angle) >= 45.0 - MIN_STEP_DEG:
                    status = "below_min"
                    break
                above = (u, power)
                if below is not None and below[0] >= u:
                    below = None
            else:
                if self._from_full(self.angle) <= MIN_STEP_DEG:
                    status = "above_max"
                    break
                below = (u, power)
                if above is not None and above[0] <= u:
                    above = None
            if moves == MAX_MOVES:
                break

            # Aim along a line through the readings on either side of the
            # target once there are both, else through the last two if they
            # differ by more than the tolerance; failing that, along the last
            # line found, rescaled to pass through this reading.
            line = None
            if below is not None and above is not None:
                line = _line_through(below, above)
            elif len(tries) >= 2 and abs(tries[-2][1] - power) > tol:
                line = _line_through((self._u(tries[-2][0]), tries[-2][1]),
                                     (u, power))
            if line is not None:
                fitted = line
            else:
                line = self._rescaled(u, power)
            offset, slope = line
            u_next = float(np.clip((target_w - offset) / slope, -1.0, 1.0))
            # Stay inside the box the readings make.
            u_low = below[0] if below is not None else -1.0
            u_high = above[0] if above is not None else 1.0
            if not u_low <= u_next <= u_high:
                u_next = (u_low + u_high) / 2
            # In angles the box runs from the reading over the target (smaller
            # angle) to the one under it. A new reading closer than
            # MIN_STEP_DEG to one already taken tells nothing new, since the
            # stage can't place it reliably, so stay that far inside where
            # the box has readings. No room left means the readings have
            # pinned the angle as closely as the stage can.
            smallest = self._angle(u_high)
            largest = self._angle(u_low)
            if above is not None:
                smallest += MIN_STEP_DEG
            if below is not None:
                largest -= MIN_STEP_DEG
            if smallest > largest:
                status = "resolution"
                break
            angle = float(np.clip(self._angle(u_next), smallest, largest))
            self._move(angle)
            moves += 1

        if fitted is not None:
            self.shape = fitted  # aims the next wavelength's first move
        best = len(tries) - 1
        if status in ("resolution", "max_moves"):
            best = int(np.argmin([abs(p - target_w) for _, p in tries]))
            if best != len(tries) - 1:
                self._move(tries[best][0])
                moves += 1
        return {
            "status": status,
            "angle_deg": self.angle,
            "power_w": tries[best][1],
            "moves": moves,
            "angles_deg": [a for a, _ in tries],
            "powers_w": [p for _, p in tries],
        }

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _u(self, angle_deg):
        """u = cos(4 (theta - theta_max)): 1 at full transmission, -1 at the
        minimum."""
        return float(np.cos(np.deg2rad(4 * (angle_deg
                                            - self.fit["max_angle_deg"]))))

    def _angle(self, u):
        """The angle with this u on the working range, theta_max to
        theta_max + 45."""
        return self.fit["max_angle_deg"] + float(
            np.rad2deg(np.arccos(np.clip(u, -1.0, 1.0)))) / 4

    def _from_full(self, angle_deg):
        """Degrees from the nearest full-transmission angle, 0 to 45."""
        return abs((angle_deg - self.fit["max_angle_deg"] + 45.0) % 90.0
                   - 45.0)

    def _rescaled(self, u, power_w):
        """The last line found, scaled to pass through (u, power_w). A reading
        of 0 or less gives a line that sends the plate to full transmission."""
        offset, slope = self.shape
        # Near the minimum the line's value is least certain: don't rescale by
        # less than 1 % of its full-transmission power.
        here = max(offset + slope * u, 0.01 * (offset + slope))
        scale = max(power_w, 1e-15) / here
        return offset * scale, slope * scale

    def _move(self, angle_deg):
        self.angle = float(self.motor.move_to(float(angle_deg)))
        time.sleep(MOTOR_SETTLE_S)

    def _read(self):
        """Mean of readings_per_step readings, in W."""
        return float(np.mean([self.pm.get_power()
                              for _ in range(self.readings_per_step)]))


class PdHwpPowerLock(HwpPowerLock):
    """HwpPowerLock on the photodiode: pm is utils/pd_power_meter.py's
    PDPowerMeter, whose get_power() is in W toward the dichroic. The search,
    set_power(), is HwpPowerLock's own. What differs:
      * _read() is readings_per_step get_power() calls, 1 by default since
        each already averages the meter's average_count readings, and notes
        in last_saturated whether any of them saturated;
      * calibrate() takes PD_CALIBRATION_POINTS angles and leaves the ones
        where the photodiode saturated out of the fit;
      * every move goes through _go(): with overshoot_deg > 0 it arrives
        from above (see BACKLASH in the module docstring);
      * _move() waits PD_MOTOR_SETTLE_S instead of MOTOR_SETTLE_S.
    A saturated reading during set_power() still means more than any target
    the run allows, so the loop turns the plate the right way.

    Args:
        pm, motor: the photodiode meter (started, with its dark level
            measured) and the motor server.
        tolerance, readings_per_step: as for HwpPowerLock.
        overshoot_deg: with backlash="software", APPROACH_OVERSHOOT_DEG;
            0 for plain moves.
    """

    overshoot_deg = 0.0

    def __init__(self, pm, motor, tolerance=0.01, readings_per_step=1,
                 overshoot_deg=0.0):
        super().__init__(pm, motor, tolerance, readings_per_step)
        self.overshoot_deg = float(overshoot_deg)
        self.last_saturated = False  # whether the last _read() saturated

    def calibrate(self, min_power_w=10e-9):
        """As HwpPowerLock.calibrate(), over PD_CALIBRATION_POINTS angles,
        with the angles where the photodiode saturated left out of the fit.
        The fit also says which angles those were (saturated) and how many
        were used (points_used)."""
        angles, powers, saturated = [], [], []
        for i in range(PD_CALIBRATION_POINTS):
            self._move(i * 90.0 / PD_CALIBRATION_POINTS)
            angles.append(self.angle)
            powers.append(self._read())
            saturated.append(bool(self.last_saturated))
        angles = np.asarray(angles)
        powers = np.asarray(powers)
        saturated = np.asarray(saturated, dtype=bool)
        if powers.max() < min_power_w and not saturated.any():
            raise RuntimeError(
                f"At most {_fmt_w(powers.max())} over the calibration turn, "
                f"below min_power_w = {_fmt_w(min_power_w)}: the Ti:sapph "
                "light isn't reaching the photodiode. Check the shutter, the "
                "AOM, and the photodiode's alignment.")
        good = ~saturated
        if good.sum() < PD_MIN_FIT_POINTS:
            raise RuntimeError(
                f"The photodiode saturated at {saturated.sum()} of "
                f"{saturated.size} calibration angles, leaving {good.sum()} "
                f"for the fit (need {PD_MIN_FIT_POINTS}). Calibrate the plate "
                "at a wavelength with less power, or attenuate the "
                "photodiode (ND filter) and recalibrate it.")

        x = np.deg2rad(4 * angles[good])
        basis = np.column_stack([np.ones_like(x), np.cos(x), np.sin(x)])
        coeffs = np.linalg.lstsq(basis, powers[good], rcond=None)[0]
        offset, b, c = (float(v) for v in coeffs)
        amplitude = float(np.hypot(b, c))
        if amplitude < 0.2 * offset:
            raise RuntimeError(
                "Turning the plate only moves the power between "
                f"{_fmt_w(offset - amplitude)} and "
                f"{_fmt_w(offset + amplitude)}. Check that the stage turns "
                "the plate and that the photodiode sees what the PBS "
                "transmits.")
        fit = {
            "max_angle_deg": float(np.rad2deg(np.arctan2(c, b)) / 4 % 90),
            "offset_w": offset,
            "amplitude_w": amplitude,
            "full_power_w": offset + amplitude,
            "minimum_power_w": offset - amplitude,
            "residual_rms_w": float(np.sqrt(np.mean(
                (powers[good] - basis @ coeffs) ** 2))),
            "angles_deg": angles.tolist(),
            "powers_w": powers.tolist(),
            "saturated": saturated.tolist(),
            "points_used": int(good.sum()),
        }
        self.fit = fit
        self.shape = (offset, amplitude)  # the line set_power aims with first
        print(f"plate calibration: full transmission at "
              f"{fit['max_angle_deg']:.2f} deg, "
              f"{_fmt_w(fit['full_power_w'])}; minimum at "
              f"{fit['max_angle_deg'] + 45:.2f} deg, "
              f"{_fmt_w(fit['minimum_power_w'])}")
        if saturated.any():
            print(f"  {saturated.sum()} of {saturated.size} angles saturated "
                  "the photodiode and were left out of the fit")
        if fit["residual_rms_w"] > 0.1 * amplitude:
            print(f"  [warning] the readings stray "
                  f"{100 * fit['residual_rms_w'] / amplitude:.0f} % of the "
                  "swing from the fitted curve: check for a moving beam. "
                  "Carrying on, since the loop corrects from readings, but "
                  "expect more moves.")
        return fit

    def _go(self, angle_deg):
        """Move to angle_deg; with overshoot_deg > 0, always arriving from
        above: a move up goes overshoot_deg past the target first."""
        angle_deg = float(angle_deg)
        if self.overshoot_deg > 0 and angle_deg > self.angle + 1e-9:
            self.motor.move_to(angle_deg + self.overshoot_deg)
        self.angle = float(self.motor.move_to(angle_deg))
        return self.angle

    def _move(self, angle_deg):
        self._go(angle_deg)
        time.sleep(PD_MOTOR_SETTLE_S)

    def _read(self):
        """Mean of readings_per_step photodiode readings, in W toward the
        dichroic; last_saturated says whether any of them saturated."""
        readings, saturated = [], False
        for _ in range(self.readings_per_step):
            readings.append(float(self.pm.get_power()))
            saturated = saturated or bool(self.pm.last_saturated)
        self.last_saturated = saturated
        return float(np.mean(readings))


def _line_through(a, b):
    """The line P = C + D u through two (u, power) readings, as (C, D), or None
    if it doesn't rise with u (readings too close to tell apart)."""
    (u1, p1), (u2, p2) = a, b
    if u1 == u2:
        return None
    slope = (p1 - p2) / (u1 - u2)
    if slope <= 0:
        return None
    return p1 - slope * u1, slope


def leak_ratio(input_file=LEAK_CAL_INPUT, leak_file=LEAK_CAL_LEAK,
               smooth_nm=LEAK_SMOOTH_NM):
    """The PM100D version's leak calibration, not used here any more: the
    meter's reading on the dichroic's leak as a fraction of the power between
    the PBS and the dichroic, from two tisapph_power_vs_wavelength runs, one
    with the meter between the PBS and the dichroic and one with it on the
    leak (see the commented-out version above).

    Returns (ratio, record). ratio(wavelength_nm) gives the fraction at any
    wavelength the runs cover, interpolated between their points, and raises
    outside them. record holds the calibration, for the data file.
    """
    runs = [_load_data(f) for f in (input_file, leak_file)]
    wavelengths = np.asarray(runs[0]["wavelength_nm"], dtype=float)
    other = np.asarray(runs[1]["wavelength_nm"], dtype=float)
    if other.shape != wavelengths.shape or not np.allclose(other, wavelengths):
        raise ValueError(
            f"The leak calibration's runs, {input_file} and {leak_file}, "
            "must cover the same wavelengths, point for point."
        )
    bare = (np.asarray(runs[1]["mean_power_w"], dtype=float)
            / np.asarray(runs[0]["mean_power_w"], dtype=float))
    good = np.isfinite(bare) & (bare > 0)  # unfinished points are NaN
    order = np.argsort(wavelengths[good])
    wavelengths, bare = wavelengths[good][order], bare[good][order]

    # Smooth in log: the ratio spans a decade, and its errors are relative.
    log_ratio = np.log(bare)
    if smooth_nm:
        smoothed = _smooth(wavelengths, bare, np.ones(bare.size, dtype=bool),
                           smooth_nm)
        if not np.isfinite(smoothed).all():
            raise ValueError(
                f"A {smooth_nm:g} nm smoothing is too narrow for the leak "
                "calibration's point spacing: the fit needs 5 of its points "
                f"within {1.58 * smooth_nm:.3g} nm of every wavelength. Use "
                "a wider leak_smooth_nm, or 0 for the bare ratio."
            )
        log_ratio = np.log(smoothed)
    low, high = wavelengths[0], wavelengths[-1]

    def ratio(wavelength_nm):
        nm = np.asarray(wavelength_nm, dtype=float)
        outside = nm[(nm < low - 1e-6) | (nm > high + 1e-6)]
        if outside.size:
            raise ValueError(
                f"{outside.flat[0]:.2f} nm is outside the leak calibration's "
                f"{low:.2f}-{high:.2f} nm."
            )
        return np.exp(np.interp(nm, wavelengths, log_ratio))

    record = {
        "input_file": str(input_file),
        "leak_file": str(leak_file),
        "smooth_nm": float(smooth_nm or 0),
        "wavelength_nm": wavelengths.tolist(),
        "ratio_bare": bare.tolist(),
        "ratio": np.exp(log_ratio).tolist(),
    }
    return ratio, record


def _load_data(file):
    """A saved data file, from the path to its .txt file, or from its name
    through the data manager."""
    path = Path(str(file))
    for candidate in (path, path.with_suffix(".txt")):
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    try:
        return dm.get_raw_data(str(file))
    except Exception as err:
        raise RuntimeError(
            f"Couldn't load {file} through the data manager ({err!r}). Put "
            "the full path to its .txt file in LEAK_CAL_INPUT / LEAK_CAL_LEAK "
            "instead."
        ) from err


def _smooth(wl, y, keep, fwhm_nm, at=None, leave_out=False):
    """Gaussian-weighted local quadratic fit to log(y) over the kept points: a
    Savitzky-Golay-style smoother that also bridges the gaps left by removed
    points. Evaluated where `at` is True (default: between the first and last
    kept point, i.e. no extrapolation). With leave_out=True, the value at each
    wavelength is predicted from its neighbours only, so a spike can't pull
    the curve towards itself.

    Copied from smooth() in plot_reflection_transmission.py, so the leak
    calibration is smoothed the same way as R and T there.
    """
    out = np.full(wl.shape, np.nan)
    ok = keep & np.isfinite(y) & (y > 0)
    if not fwhm_nm or ok.sum() < 5:
        return out
    x, z = wl[ok], np.log(y[ok])
    if at is None:
        at = (wl >= x[0]) & (wl <= x[-1])
    sigma = fwhm_nm / 2.3548
    for i in np.where(at)[0]:
        dx = x - wl[i]
        w = np.exp(-0.5 * (dx / sigma) ** 2)
        near = (w > 1e-3) & ~(leave_out & (np.abs(dx) < 1e-6))
        if near.sum() < 5:
            continue
        sw = np.sqrt(w[near])
        coef = np.linalg.lstsq(np.vander(dx[near], 3) * sw[:, None],
                               z[near] * sw, rcond=None)[0]
        out[i] = np.exp(coef[-1])
    return out


def _fmt_w(power_w):
    """A power in W as text, in W, mW, uW or nW, whichever reads best."""
    for scale, unit in ((1.0, "W"), (1e-3, "mW"), (1e-6, "uW")):
        if abs(power_w) >= scale:
            return f"{power_w / scale:#.4g}".rstrip(".") + f" {unit}"
    return f"{power_w / 1e-9:#.4g}".rstrip(".") + " nW"


def _curve(fit, angle_deg):
    """The calibration curve: power, in W, at the given plate angle(s)."""
    return fit["offset_w"] + fit["amplitude_w"] * np.cos(
        np.deg2rad(4 * (np.asarray(angle_deg) - fit["max_angle_deg"])))


def main(
    wavelength_start_nm,
    wavelength_stop_nm,
    target_power_w,
    num_steps=600,
    tolerance=0.01,
    readings_per_step=1,
    num_readings=10,
    settle_s=1,
    recalibrate_every=None,
    aom_channels=(TISAPPH_AOM_CHANNEL,),
    aom_warmup_s=300,
    min_power_w=20e-6,
    pd_calibration=PD_CAL_FILE,
    pd_readings=20,
    pd_nplc=1.0,
    pd_vrange=10.0,
    backlash="software",
    do_plot=True,
    do_save=True,
):
    """Sweep the Ti:sapph, holding the power the pickoff transmits toward the
    dichroic at the target at every wavelength, on the photodiode.

    Args:
        wavelength_start_nm, wavelength_stop_nm, num_steps: the sweep, taken
            in order, both ends included.
        target_power_w: the power to hold, transmitted by the pickoff toward
            the dichroic, in W: one number for every wavelength, one per
            wavelength, or a function of the wavelength in nm, e.g.
            lambda nm: 1e-3 * 800 / nm for a constant photon rate.
        tolerance: how close counts as there, as a fraction of the target.
            Keep it above the scatter printed for each point, or the loop
            chases noise and ends on max_moves.
        readings_per_step: photodiode readings (get_power(), each the mean of
            pd_readings) averaged at each angle the loop tries.
        num_readings: photodiode readings kept at each wavelength once the
            plate is set, at least 2 so each point has a scatter. Each takes
            pd_readings / ~50 s.
        settle_s: wait after each wavelength change, for the Ti:sapph.
        recalibrate_every: repeat the calibration turn every this many points,
            in case the curve shifts over the sweep. None calibrates once, at
            the first wavelength.
        aom_channels: pulse streamer digital channel(s) of the Ti:sapph AOM,
            held open from the warm-up to the end. Required: the photodiode
            is after the AOM.
        aom_warmup_s: how long to hold the AOM open at the first wavelength
            before the plate calibration, so it is at its working
            temperature before anything is measured. 0 for none.
        min_power_w: the light check, toward the dichroic: less than this at
            full transmission stops the run.
        pd_calibration: the photodiode calibration file; see PD_CAL_FILE.
        pd_readings: photodiode readings averaged into each get_power(),
            about 50 a second.
        pd_nplc, pd_vrange: the DAQ's aperture in power-line cycles and its
            fixed range; keep them as in the photodiode calibration.
        backlash: "software" (default), "kinesis" or "off"; see BACKLASH in
            the module docstring.

    Returns the same dict that is saved.
    """
    # Here rather than at the top: see the note under the imports.
    from utils import pd_power_meter as pdm

    wavelengths = np.linspace(float(wavelength_start_nm),
                              float(wavelength_stop_nm), int(num_steps))
    n_pts = int(wavelengths.size)
    targets = _targets(target_power_w, wavelengths)
    num_readings = int(num_readings)
    readings_per_step = int(readings_per_step)
    if num_readings < 2:
        raise ValueError("num_readings must be at least 2, for a scatter")
    if readings_per_step < 1:
        raise ValueError("readings_per_step must be at least 1")
    if recalibrate_every is not None and int(recalibrate_every) < 1:
        raise ValueError("recalibrate_every must be at least 1, or None")
    if backlash not in ("software", "kinesis", "off"):
        raise ValueError('backlash must be "software", "kinesis" or "off"')
    if aom_channels is None:
        raise ValueError("aom_channels is required: the photodiode sits after "
                         "the AOM, so the AOM has to be held open")
    aom = np.atleast_1d(aom_channels).astype(int).tolist()
    warmup_s = float(aom_warmup_s)
    # The photodiode's k at every wavelength of the sweep: raises now if the
    # sweep leaves the calibration.
    cal = pdm.PDCalibration.load(pd_calibration)
    ks, k_notes = _k_values(cal, wavelengths)

    record = {
        "plate_angle_deg": np.full(n_pts, np.nan),
        # the photodiode's readings once the plate is set, W toward the
        # dichroic
        "powers_w": np.full((n_pts, num_readings), np.nan),
        "reading_times_s": np.full((n_pts, num_readings), np.nan),
        # whether any of those readings saturated the photodiode
        "pd_saturated": [None] * n_pts,
        "status": [None] * n_pts,
        "moves": [None] * n_pts,
        # every angle the loop tried at each wavelength, with its reading
        "tries": [None] * n_pts,
    }
    calibrations = []
    settings = {
        "tolerance": float(tolerance),
        "readings_per_step": readings_per_step,
        "num_readings": num_readings,
        "pd_readings": int(pd_readings),
        "pd_nplc": float(pd_nplc),
        "pd_vrange": float(pd_vrange),
        "settle_s": float(settle_s),
        "recalibrate_every": (None if recalibrate_every is None
                              else int(recalibrate_every)),
        "aom_channels": aom,
        # how long the AOM was to be held open before the run, in s
        "aom_warmup_s": warmup_s,
        "min_power_w": float(min_power_w),
        "motor_settle_s": PD_MOTOR_SETTLE_S,
        "calibration_points": PD_CALIBRATION_POINTS,
        "min_step_deg": MIN_STEP_DEG,
        "max_moves": MAX_MOVES,
        "backlash": backlash,
        # what the run did: "kinesis" if the motor server couldn't turn
        # Kinesis's correction off
        "backlash_used": backlash,
        "approach_overshoot_deg": 0.0,
    }
    pd_record = {
        "daq_server": pdm.DAQ_SERVER,
        "calibration_file": str(pd_calibration),
        "calibration": cal.record(),
        # at each wavelength, how k was had from the calibration: "" where it
        # was taken at that wavelength
        "k_notes": k_notes,
        "dark_start_v": None,
        "dark_start_std_v": None,
        "dark_end_v": None,
        "dark_end_std_v": None,
        # Kinesis's backlash correction before the run, put back after it
        "backlash_saved_deg": None,
        # the DAQ's settings, read back at the end
        "meter": None,
    }
    timestamp = dm.get_time_stamp()
    out_path = dm.get_file_path(__file__, timestamp, "tisapph-power-lock-pd")

    print("=" * 68)
    print(f"Ti:sapph POWER LOCK (photodiode)   {wavelengths[0]:.3f} -> "
          f"{wavelengths[-1]:.3f} nm, {n_pts} points")
    print("=" * 68)
    if np.ptp(targets) == 0:
        print(f"target    = {_fmt_w(targets[0])} toward the dichroic")
    else:
        print(f"target    = {_fmt_w(targets.min())} to "
              f"{_fmt_w(targets.max())} toward the dichroic")
    # Stops here, before anything moves, if a target would saturate the
    # photodiode.
    _check_levels(wavelengths, ks, k_notes, targets, pdm.SATURATION_V,
                  dark_v=0.0, margin_v=0.01, verbose=True)
    print(f"tolerance = {100 * tolerance:.3g} % of target, "
          f"{readings_per_step} x {pd_readings} photodiode readings per try, "
          f"up to {MAX_MOVES} moves")
    print(f"readings  = {num_readings} per point   settle = {settle_s} s")
    if warmup_s > 0:
        print(f"AOM       = held open on channel(s) {aom}, from a "
              f"{warmup_s:g} s warm-up to the end")
    else:
        print(f"AOM       = held open on channel(s) {aom} to the end, no "
              "warm-up")
    if do_save:
        print(f"saving to  {out_path}")
    else:
        print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

    tb.reset_cfm()  # leaves the AOM closed, for the dark level
    kpl.init_kplotlib()
    tisapph = tb.get_server_tisapph()
    pulsegen_server = tb.get_server_pulse_streamer()
    cxn = labrad.connect()

    fig = axes = None
    pd = motor = None
    backlash_saved = None
    points_done = 0
    stopped = False  # by the safe-stop key during the warm-up
    # The photodiode during the AOM warm-up, filled as the readings come.
    warmup = {"time_s": [], "power_w": []}
    t0 = time.time()
    tb.init_safe_stop()
    try:
        motor = getattr(cxn, MOTOR)
        pd = pdm.PDPowerMeter(getattr(cxn, pdm.DAQ_SERVER), cal,
                              nplc=pd_nplc, vrange=pd_vrange,
                              average_count=pd_readings)
        pd.start()

        # The photodiode's dark level, with the AOM still closed.
        time.sleep(DARK_SETTLE_S)
        dark, dark_std = pd.measure_dark(DARK_S)
        pd_record["dark_start_v"] = float(dark)
        pd_record["dark_start_std_v"] = float(dark_std)
        print(f"\nphotodiode dark level {dark * 1e3:.3f} mV (+/- "
              f"{dark_std * 1e6:.0f} uV), {pd.rate():.0f} readings/s")
        if abs(dark) > DARK_MAX_V:
            print(f"  [warning] that's more than the PDA8A2's offset should "
                  f"be ({DARK_MAX_V * 1e3:g} mV): is light reaching the "
                  "photodiode with the AOM closed?")
        _check_levels(wavelengths, ks, k_notes, targets, pdm.SATURATION_V,
                      dark_v=dark, margin_v=0.0, verbose=False)

        # The gears' lash: Kinesis's correction off, and every move arriving
        # from above (see BACKLASH), unless asked otherwise.
        if backlash in ("software", "off"):
            if hasattr(motor, "set_backlash"):
                backlash_saved = float(motor.get_backlash())
                pd_record["backlash_saved_deg"] = backlash_saved
                motor.set_backlash(0.0)
            else:
                print("  [note] the motor server has no set_backlash, so "
                      "Kinesis's backlash correction stays on (brief moments "
                      "of more power on negative moves). Update "
                      "Motor_thor_kdc101.py to avoid them.")
                backlash = "kinesis"
        overshoot = APPROACH_OVERSHOOT_DEG if backlash == "software" else 0.0
        settings["backlash_used"] = backlash
        settings["approach_overshoot_deg"] = overshoot
        print("backlash  = " + {
            "software": f"every angle approached from above ({overshoot:g} "
                        "deg overshoot up, toward less power)",
            "kinesis": "Kinesis's correction, as set on the stage",
            "off": "no correction"}[backlash])
        lock = PdHwpPowerLock(pd, motor, tolerance, readings_per_step,
                              overshoot)

        # The AOM open, from here to the end. Digital channels high, no
        # analog outputs, as in do_pulse_gen_constant.
        pulsegen_server.constant(aom, [], [])
        if do_plot:
            fig, axes = _build_figure()
        # The AOM's warm-up, once, at the first wavelength, before the plate
        # calibration.
        if warmup_s > 0:
            tisapph.set_wavelength_nm(float(wavelengths[0]))
            pd.set_wavelength(float(wavelengths[0]))
            time.sleep(settle_s)
            print(f"\nwarming the AOM up: {warmup_s:g} s with it open at "
                  f"{wavelengths[0]:.3f} nm")
            print(f"every {WARMUP_PRINT_S:g} s, the mean power toward the "
                  "dichroic since the line before, and its change:")
            stopped = _warm_up(pd, warmup_s, warmup, axes)

        t0 = time.time()
        for i, (wavelength, target) in enumerate(zip(wavelengths, targets)):
            if stopped or tb.safe_stop():
                print("\n[STOPPED] user interrupt")
                break
            # 1. Tune the Ti:sapph, and the photodiode's k to match.
            tisapph.set_wavelength_nm(float(wavelength))
            pd.set_wavelength(float(wavelength))
            time.sleep(settle_s)
            pd.ensure_capacity()
            if i == 0 or (recalibrate_every
                          and i % int(recalibrate_every) == 0):
                print(f"\ncalibrating the plate at {wavelength:.3f} nm...")
                fit = lock.calibrate(min_power_w)
                calibrations.append({"point": i,
                                     "wavelength_nm": float(wavelength),
                                     "pd_k_v_per_w": float(ks[i]), **fit})

            # 2-3. Turn the plate until the photodiode shows the target, then
            # fine-tune.
            result = lock.set_power(target)
            if (result["status"] == "above_max"
                    and result["power_w"] < min_power_w):
                raise RuntimeError(
                    f"Only {_fmt_w(result['power_w'])} toward the dichroic at "
                    f"full transmission at {wavelength:.3f} nm, below "
                    f"min_power_w = {_fmt_w(min_power_w)}: the light is "
                    "gone. Check the shutter and the Ti:sapph."
                )
            record["plate_angle_deg"][i] = result["angle_deg"]
            record["status"][i] = result["status"]
            record["moves"][i] = result["moves"]
            record["tries"][i] = {"angle_deg": result["angles_deg"],
                                  "power_w": result["powers_w"]}
            saturated = False
            for j in range(num_readings):
                record["powers_w"][i, j] = pd.get_power()
                record["reading_times_s"][i, j] = time.time() - t0
                saturated = saturated or bool(pd.last_saturated)
            record["pd_saturated"][i] = saturated
            points_done = i + 1

            powers = record["powers_w"][i]
            mean = powers.mean()
            spread = 100 * powers.std(ddof=1) / abs(mean)
            left = (time.time() - t0) / points_done * (n_pts - points_done)
            off = 100 * (mean - target) / target
            print(f"  [{points_done:>4d}/{n_pts}] {wavelength:8.3f} nm  "
                  f"{mean * 1e3:9.4f} mW ({off:+6.2f} %, +/- {spread:4.2f} %)"
                  f"  plate {result['angle_deg']:7.3f} deg  "
                  f"{result['moves']} moves  {result['status']}"
                  f"{'  PD SATURATED' if saturated else ''}"
                  f"  ~{left / 60:.0f} min left")
            if do_plot:
                _update_figure(axes, calibrations[-1],
                               wavelengths[:points_done],
                               targets[:points_done],
                               record["powers_w"][:points_done],
                               record["plate_angle_deg"][:points_done],
                               record["status"][:points_done], tolerance)
            if do_save and points_done % SAVE_EVERY == 0:
                _save(_package(timestamp, wavelengths, targets, ks, record,
                               calibrations, warmup, pd_record, points_done,
                               settings, time.time() - t0),
                      out_path)

    except KeyboardInterrupt:
        print("\ninterrupted -- saving what we have")
    finally:
        try:
            pulsegen_server.reset()  # closes the AOM, as in
        except Exception:            # do_pulse_gen_constant
            print(traceback.format_exc())
        if pd is not None and pd.running:
            try:
                time.sleep(DARK_SETTLE_S)
                dark_end, dark_end_std = pd.measure_dark(DARK_S)
                pd_record["dark_end_v"] = float(dark_end)
                pd_record["dark_end_std_v"] = float(dark_end_std)
            except Exception:
                print(traceback.format_exc())
            try:
                pd_record["meter"] = pd.settings()
                pd.stop()
            except Exception:
                print(traceback.format_exc())
        if backlash_saved is not None:
            try:
                motor.set_backlash(backlash_saved)
            except Exception:
                print(traceback.format_exc())
        try:
            tb.reset_cfm()
        except Exception:
            print(traceback.format_exc())
        tb.reset_safe_stop()
        cxn.disconnect()
        raw = _package(timestamp, wavelengths, targets, ks, record,
                       calibrations, warmup, pd_record, points_done,
                       settings, time.time() - t0)
        if points_done:
            counts = Counter(record["status"][:points_done])
            print("\nstatus: " + ", ".join(f"{n} {s}" for s, n in
                                           counts.most_common()))
        _report_dark(pd_record)
        if do_save and (points_done or warmup["time_s"]):
            _save(raw, out_path, fig)
            print(f"Saved {points_done}/{n_pts} points to {out_path}")

    return raw


def _warm_up(pm, duration_s, warmup, axes):
    """Hold for duration_s with the AOM open: its warm-up. Reads the
    photodiode once every WARMUP_READ_EVERY_S into warmup as the readings
    come, so an interrupted warm-up still saves them, and prints the power
    toward the dichroic every WARMUP_PRINT_S with its change, which shows
    when the AOM has settled. Returns whether the safe-stop key cut it
    short."""
    times, readings = warmup["time_s"], warmup["power_w"]
    next_print, printed, last_mean = WARMUP_PRINT_S, 0, None
    t_start = time.perf_counter()
    while True:
        start = time.perf_counter()
        readings.append(float(pm.get_power()))
        t = time.perf_counter() - t_start
        times.append(t)
        done = t >= duration_s
        if done or t >= next_print:
            # the mean of the readings since the line before
            mean = float(np.mean(readings[printed:]))
            printed = len(readings)
            next_print = (t // WARMUP_PRINT_S + 1) * WARMUP_PRINT_S
            change = ("" if not last_mean
                      else f"   {100 * (mean / last_mean - 1):+6.2f} %")
            print(f"  {t:5.0f} s   {mean * 1e3:9.4f} mW{change}")
            last_mean = mean
        if tb.safe_stop():
            return True
        if axes is not None:
            _draw_warmup(axes, times, readings, duration_s)
        if done:
            return False
        time.sleep(max(0.0, start + WARMUP_READ_EVERY_S
                       - time.perf_counter()))


def _k_values(cal, wavelengths):
    """The photodiode's k, in V per W toward the dichroic, at each
    wavelength, and the calibration's note on each ("" where it was taken at
    that wavelength). Raises if a wavelength is outside the calibration."""
    ks, notes = [], []
    for nm in wavelengths:
        k, note = cal.k_at(float(nm))
        ks.append(float(k))
        notes.append(str(note) if note else "")
    return np.asarray(ks), notes


def _check_levels(wavelengths, ks, k_notes, targets, saturation_v, dark_v,
                  margin_v, verbose):
    """Stop if a target would take the photodiode within PD_HEADROOM of its
    saturation; warn if one is so small that the dark level's drift matters.
    With verbose, print k and the photodiode's signal at the targets."""
    top = PD_HEADROOM * saturation_v
    signal_v = ks * targets  # above the dark level
    high_v = signal_v + dark_v + margin_v
    if verbose:
        if ks.size == 1:
            line = (f"photodiode= k {ks[0]:.4g} V/W, "
                    f"{1e3 * signal_v[0]:.4g} mV at the target")
        else:
            line = (f"photodiode= k {ks.min():.4g} to {ks.max():.4g} V/W, "
                    f"{1e3 * signal_v.min():.4g} to "
                    f"{1e3 * signal_v.max():.4g} mV at the targets")
        interpolated = sum(1 for note in k_notes if note)
        if interpolated:
            line += (f" (k interpolated at {interpolated} of {ks.size} "
                     "wavelengths)")
        print(line)
    over = np.flatnonzero(high_v > top)
    if over.size:
        worst = over[np.argsort(high_v[over])[::-1][:5]]
        raise ValueError(
            f"At {over.size} of the {ks.size} wavelengths the target would "
            f"take the photodiode above {top:.2f} V (it saturates at "
            f"{saturation_v:g} V): "
            + ", ".join(f"{wavelengths[j]:.2f} nm ({high_v[j]:.2f} V)"
                        for j in worst)
            + (", ..." if over.size > worst.size else "")
            + ". Lower the target there, or attenuate the photodiode and "
            "recalibrate it.")
    low = np.flatnonzero(signal_v < PD_LOW_SIGNAL_V)
    if verbose and low.size:
        print(f"  [warning] at {low.size} of the {ks.size} wavelengths "
              f"({wavelengths[low].min():.2f} to "
              f"{wavelengths[low].max():.2f} nm) the target gives under "
              f"{PD_LOW_SIGNAL_V * 1e3:g} mV on the photodiode, so a drift "
              "of its dark level by tenths of a mV is several % of the "
              "power there.")


def _report_dark(pd_record):
    """The photodiode's dark level at the start and the end, and a warning
    if it moved."""
    start, end = pd_record["dark_start_v"], pd_record["dark_end_v"]
    if start is None or end is None:
        return
    print(f"photodiode dark level: {1e3 * start:.3f} mV at the start, "
          f"{1e3 * end:.3f} mV at the end")
    if abs(end - start) > DARK_DRIFT_WARN_V:
        print(f"  [warning] it moved by {1e3 * (end - start):+.3f} mV: at the "
              "smallest signals that is a few % of the power. The points can "
              "be redone with a dark level interpolated in time, from "
              "powers_w, pd_k_v_per_w and the two dark levels.")


def _targets(target_power_w, wavelengths):
    """The target power, in W, at each wavelength."""
    if callable(target_power_w):
        targets = np.array([float(target_power_w(float(nm)))
                            for nm in wavelengths])
    else:
        targets = np.asarray(target_power_w, dtype=float)
        if targets.ndim == 0:
            targets = np.full(wavelengths.size, float(targets))
    if targets.shape != wavelengths.shape:
        raise ValueError(f"target_power_w gives {targets.size} targets for "
                         f"{wavelengths.size} wavelengths")
    if not np.all(targets > 0):
        raise ValueError("target_power_w must be positive, in W")
    return targets


def _package(timestamp, wavelengths, targets, ks, record, calibrations,
             warmup, pd_record, points_done, settings, elapsed_s):
    """One flat dict with everything needed to re-analyse offline. Points not
    measured are NaN, or None for status, moves, tries and pd_saturated.
    Every power is toward the dichroic, from the photodiode."""
    powers = record["powers_w"]
    mean = np.full(wavelengths.size, np.nan)
    std = np.full(wavelengths.size, np.nan)
    mean[:points_done] = powers[:points_done].mean(axis=1)
    std[:points_done] = powers[:points_done].std(axis=1, ddof=1)
    return {
        "timestamp": timestamp,
        "routine": "tisapph_power_lock",
        "power_monitor": "PDA8A2 photodiode on the pickoff, DAQ6510",
        "motor": MOTOR,
        "wavelength_nm": wavelengths.tolist(),
        "target_power_w": targets.tolist(),
        # the photodiode's volts above dark per W toward the dichroic
        "pd_k_v_per_w": ks.tolist(),
        "plate_angle_deg": record["plate_angle_deg"].tolist(),
        "mean_power_w": mean.tolist(),
        "std_power_w": std.tolist(),
        "powers_w": powers.tolist(),
        "reading_times_s": record["reading_times_s"].tolist(),
        "pd_saturated": list(record["pd_saturated"]),
        "status": list(record["status"]),
        "moves": list(record["moves"]),
        "tries": list(record["tries"]),
        # each plate calibration turn: its readings and the fitted curve
        "calibrations": list(calibrations),
        # the photodiode during the AOM warm-up, at the first wavelength: its
        # readings in W, at their times in s from the warm-up's start
        "warmup": warmup,
        # dark levels, the calibration used, the DAQ's settings
        "photodiode": pd_record,
        "points_completed": int(points_done),
        **settings,
        "elapsed_s": float(elapsed_s),
    }


def _save(raw, out_path, fig=None):
    """Write the data file (and the figure). A failed save is reported, not
    fatal: the next one catches up."""
    try:
        dm.save_raw_data(raw, out_path)
        if fig is not None:
            dm.save_figure(fig, out_path)
    except Exception:
        print("  [save] failed -- continuing")
        print(traceback.format_exc())


def _build_figure():
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    return fig, axes


def _update_figure(axes, fit, wavelengths, targets, powers, angles, statuses,
                   tolerance):
    """Redraw from scratch: the latest calibration turn with its fit, the
    plate angle, the power against the target, and how far off it is."""
    mean = powers.mean(axis=1)
    std = powers.std(axis=1, ddof=1)
    off = 100 * (mean - targets) / targets
    missed = np.array([s != "ok" for s in statuses])
    for ax in axes.flat:
        ax.cla()

    ax = axes[0, 0]
    start = fit["max_angle_deg"]
    grid = np.linspace(0, max(90, start + 45), 400)
    ax.plot(grid, 1e3 * _curve(fit, grid), "-", label="fit")
    cal_angles = np.asarray(fit["angles_deg"])
    cal_mw = 1e3 * np.asarray(fit["powers_w"])
    clipped = np.asarray(fit.get("saturated", [False] * cal_angles.size),
                         dtype=bool)
    ax.plot(cal_angles[~clipped], cal_mw[~clipped], ".", label="readings")
    if clipped.any():
        ax.plot(cal_angles[clipped], cal_mw[clipped], "x", color="0.5",
                label="saturated, not fit")
    ax.axvspan(start, start + 45, alpha=0.15, label="working range")
    ax.set_xlabel("plate angle (deg)")
    ax.set_ylabel("toward the dichroic (mW)")
    ax.set_title(f"plate calibration at {fit['wavelength_nm']:.1f} nm")
    ax.legend()

    ax = axes[0, 1]
    ax.plot(wavelengths, angles, ".")
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("plate angle (deg)")
    ax.set_title("plate angle")

    ax = axes[1, 0]
    ax.errorbar(wavelengths, 1e3 * mean, yerr=1e3 * std, fmt=".", capsize=2,
                label="measured")
    ax.plot(wavelengths, 1e3 * targets, "-", label="target")
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("power (mW)")
    ax.set_title("power toward the dichroic")
    ax.legend()

    ax = axes[1, 1]
    ax.axhspan(-100 * tolerance, 100 * tolerance, alpha=0.15,
               label="tolerance")
    ax.plot(wavelengths, off, ".")
    if missed.any():
        ax.plot(wavelengths[missed], off[missed], "x", color="red",
                label="not ok")
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("off target (%)")
    ax.set_title("deviation from target")
    ax.legend()
    axes[0, 0].figure.tight_layout()  # after the labels exist
    plt.pause(0.01)


def _draw_warmup(axes, times, readings, duration_s):
    """The photodiode during the AOM warm-up, until the first point replaces
    it: the power toward the dichroic against time, and each reading against
    the mean of the last WARMUP_PRINT_S, which levels off at 0 once the AOM
    has settled. The bottom panels stay hidden until then."""
    t = np.asarray(times)
    p = np.asarray(readings)
    latest = p[t > t[-1] - WARMUP_PRINT_S].mean()
    for ax in axes.flat:
        ax.cla()
    for ax in axes[1]:
        ax.set_axis_off()  # _update_figure's cla() turns them back on
    ax = axes[0, 0]
    ax.plot(t, p * 1e3, ".")
    ax.set_ylabel("toward the dichroic (mW)")
    ax.set_title(f"AOM warm-up: {max(0.0, duration_s - t[-1]):.0f} s left")
    ax = axes[0, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ax.plot(t, 100 * (p / latest - 1), ".")
    ax.set_ylabel(f"vs. the last {WARMUP_PRINT_S:g} s (%)")
    ax.set_title("AOM drift")
    for ax in axes[0]:
        ax.set_xlabel("time into the warm-up (s)")
        ax.set_xlim(0, duration_s)
    axes[0, 0].figure.tight_layout()
    plt.pause(0.01)


if __name__ == "__main__":
    main(
        wavelength_start_nm=696.0,
        wavelength_stop_nm=696.0,
        # The power the pickoff transmits toward the dichroic. One number for
        # every wavelength; also takes one per wavelength, or a function of
        # the wavelength in nm. It has to be reachable at every wavelength,
        # and keep the photodiode under PD_HEADROOM of saturation, which the
        # run checks before anything moves.
        target_power_w=1.6e-3,
        num_steps=1,
        # The photodiode is after the AOM: hold it open.
        aom_channels=[TISAPPH_AOM_CHANNEL],
        # Hold the AOM open this long, in s, before the plate calibration, so
        # it's warm when the run starts.
        aom_warmup_s=60,
    )
    plt.show()