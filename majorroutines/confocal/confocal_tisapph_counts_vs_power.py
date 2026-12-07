# """
# tisapph_counts_vs_power

# The NV's count rate against Ti:sapph power, at a fixed wavelength. For each
# power in a list: set it with the half-wave plate lock of Tisapph_power_lock,
# then count for count_time_s the way confocal_stationary_count_Tisapph does,
# with the PM100D on the dichroic's leak reading the power all along. So each
# point is a count rate together with the power the NV got while it was
# counted.

# THE RUN
# -------
#   1. Tune the Ti:sapph to wavelength_nm, and the meter's correction to match.
#   2. Open the AOM and hold it open for aom_warmup_s, so it is at its working
#      temperature before anything is measured; tisapph_power_vs_time shows
#      how long that takes.
#   3. Calibrate the plate: one turn through 90 degrees, as in
#      Tisapph_power_lock.
#   4. For each target power, in the order given:
#        a. lock: turn the plate until the power between the PBS and the
#           dichroic is within `tolerance` of the target;
#        b. count for count_time_s, reading the meter alongside;
#        c. save, and plot the point.
# The usual safe-stop key ends the run early (during a count, the point keeps
# the counts so far), and the data is saved.

# THE AOM
# -------
# It stays on from the warm-up to the end of the run: held open by the pulse
# streamer while the plate turns, and driven by the readout sequence during
# the counts, which hands it straight back to the held-open state when the
# counts end. So it doesn't cool between a lock and its counts, and the power
# the lock sets is the power the counts get, as long as the readout sequence
# keeps the Ti:sapph on through its whole period, as a simple readout does. The
# power panel and the saved meter readings show whether it did. Nothing
# between points resets the whole cfm; only the start and the end of the run
# do.

# With aom_channels=None (a meter before the AOM) the AOM is closed while the
# plate turns and only the readout sequence opens it, so there is no warm-up,
# and the meter can't see the AOM.

# COUNTING
# --------
# As confocal_stationary_count_Tisapph without charge initialization or
# background subtraction: SEQUENCE with the imaging laser's readout from nv_sig
# or the config, read with read_counter_simple. Like it, this doesn't move the
# positioners or optimize, so put them on the NV first. A run of many points
# is long: list a power twice, e.g. first and last, to see whether the NV
# drifted out of focus meanwhile.

# The light reaches the NV through all of it, including the warm-up and the
# calibration turn, which passes through full transmission.

# PLOT
# ----
# Left: the count rate and the power during the count in progress (or the AOM
# warm-up), against the time since it started; the target and its tolerance
# band are dashed on the power. Right: each point's count rate against the
# power during its counts, with the power's scatter and the count rate's error
# as error bars; x marks a point whose lock didn't end "ok". The count-rate
# trace averages neighbouring readouts when there are more than
# MAX_PLOT_POINTS. Zoom and pan freely, and the axes stay where you put them;
# press a in the plot window to go back to following the data.

# DATA
# ----
# One file, rewritten after every point and at the end. power_w,
# count_rate_kcps and their errors hold one entry per point measured, for a
# quick plot; points holds everything about each: the lock's tries, the counts
# of every readout (period_ns apart), and the meter's readings during the
# counts. Powers are between the PBS and the dichroic, except meter_*, which
# are the meter's readings on the leak: divide by leak_ratio to convert.

# FROM THE CONTROL PANEL
# ----------------------
#     import Tisapph_counts_vs_power
#     Tisapph_counts_vs_power.main(
#         nv_sig, wavelength_nm=800.0,
#         target_powers_w=np.geomspace(0.5e-3, 10e-3, 8))  # 0.5 to 10 mW
# """

# import time
# import traceback

# import labrad
# import matplotlib.pyplot as plt
# import numpy as np

# import utils.kplotlib as kpl
# import utils.tool_belt as tb
# from utils import data_manager as dm
# from utils.constants import VirtualLaserKey

# # The power lock (HwpPowerLock, the leak calibration, the server names), from
# # Tisapph_power_lock.py, which has to sit next to this file.
# # try:  # imported as part of a package, e.g. from a control panel
# from majorroutines.calibration import Tisapph_power_lock as hwp
# # except ImportError:  # run, or imported, from this file's folder
# #     import Tisapph_power_lock as hwp

# # The readout sequence of confocal_stationary_count_Tisapph.
# SEQUENCE = "simple_readout_Tisapph.py"

# # Redraw, and check the safe-stop key, this often while counting or warming
# # up, in s, rather than at every pass: tb.safe_stop() may pause briefly to
# # let the key's handler run.
# REFRESH_S = 1.0

# # Print the power this often during the AOM warm-up, in s.
# WARMUP_PRINT_S = 30.0

# # The count rate's error: the scatter of the mean rates of this many equal
# # blocks of a point's counts, over sqrt(blocks). Unlike the scatter of single
# # readouts over sqrt(readouts), it takes in slow changes such as blinking or
# # drift.
# NUM_BLOCKS = 10

# # The power drift of a point compares this long at each end of its counts,
# # in s.
# DRIFT_WINDOW_S = 10.0

# # A count still short of its readouts after 1.5 x count_time_s plus this
# # long, in s, stops the run: the counter isn't getting the sequence's gates.
# COUNT_GRACE_S = 30.0

# # The count-rate trace draws at most this many points, averaging neighbouring
# # readouts; the data keeps every readout.
# MAX_PLOT_POINTS = 2000


# def main(
#     nv_sig,
#     wavelength_nm,
#     target_powers_w,
#     count_time_s=120,
#     aom_warmup_s=300,
#     tolerance=0.01,
#     readings_per_step=5,
#     average_count=20,
#     settle_s=1,
#     aom_channels=(hwp.TISAPPH_AOM_CHANNEL,),
#     min_power_w=10e-9,
#     leak_calibration=(hwp.LEAK_CAL_INPUT, hwp.LEAK_CAL_LEAK),
#     leak_smooth_nm=hwp.LEAK_SMOOTH_NM,
#     do_plot=True,
#     do_save=True,
# ):
#     """Count at each target power, with the plate lock setting the power.

#     Args:
#         nv_sig: as for confocal_stationary_count_Tisapph; sets the readout.
#         wavelength_nm: the Ti:sapph's wavelength, fixed for the run.
#         target_powers_w: the powers to count at, between the PBS and the
#             dichroic, in W, in the order to take them, e.g.
#             np.geomspace(0.5e-3, 10e-3, 8). A power listed twice is
#             measured twice.
#         count_time_s: how long to count at each power.
#         aom_warmup_s: how long to hold the AOM open before calibrating the
#             plate. Ignored with aom_channels=None.
#         tolerance: how close counts as there, as a fraction of the target.
#             Keep it above the power's scatter, or the lock chases noise.
#         readings_per_step: meter readings averaged at each angle the lock
#             tries.
#         average_count: samples the meter averages into each reading, about
#             3 ms each on the PM100D.
#         settle_s: wait after tuning the Ti:sapph.
#         aom_channels: pulse streamer digital channel(s) of the Ti:sapph AOM,
#             held open while the plate turns. None for a meter that sits
#             before the AOM.
#         min_power_w: the light check on the calibration turn: less than this
#             on the meter at full transmission stops the run.
#         leak_calibration, leak_smooth_nm: as in Tisapph_power_lock; None if
#             the meter reads the power directly, with no dichroic.

#     Returns the same dict that is saved.
#     """
#     targets = np.atleast_1d(np.asarray(target_powers_w, dtype=float)).ravel()
#     if targets.size == 0 or not np.all(targets > 0):
#         raise ValueError("target_powers_w must be one or more powers above 0, "
#                          "in W")
#     count_time_s = float(count_time_s)
#     if not count_time_s > 0:
#         raise ValueError("count_time_s must be positive")
#     wavelength_nm = float(wavelength_nm)
#     n_pts = int(targets.size)
#     aom = ([] if aom_channels is None
#            else np.atleast_1d(aom_channels).astype(int).tolist())
#     warmup_s = float(aom_warmup_s) if aom else 0.0
#     # The meter reads the dichroic's leak, a known fraction of the power
#     # before the dichroic, so the lock aims the meter at target * fraction.
#     # Raises now if the wavelength is outside the leak calibration.
#     if leak_calibration is None:
#         ratio, leak_record = 1.0, None
#     else:
#         ratio_at, leak_record = hwp.leak_ratio(*leak_calibration,
#                                                smooth_nm=leak_smooth_nm)
#         ratio = float(ratio_at(wavelength_nm))

#     tb.reset_cfm()
#     kpl.init_kplotlib()
#     tisapph = tb.get_server_tisapph()
#     pulsegen_server = tb.get_server_pulse_streamer()
#     counter_server = tb.get_server_counter()

#     # The readout of confocal_stationary_count_Tisapph, without charge
#     # initialization or background subtraction.
#     vld_img = tb.get_virtual_laser_dict(VirtualLaserKey.IMAGING)
#     readout_ns = int(nv_sig.pulse_durations.get(VirtualLaserKey.IMAGING,
#                                                 int(vld_img["duration"])))
#     readout_laser = vld_img["physical_name"]
#     tb.set_filter(nv_sig, VirtualLaserKey.IMAGING)
#     readout_power = tb.set_laser_power(nv_sig, VirtualLaserKey.IMAGING)
#     seq_args_string = tb.encode_seq_args(
#         [0, readout_ns, readout_laser, readout_power])
#     cxn = labrad.connect()

#     record = {"calibration": None, "warmup": None, "points": []}
#     settings = {
#         "wavelength_nm": wavelength_nm,
#         "meter_wavelength_nm": None,  # read back from the meter below
#         # the meter's reading per W between the PBS and the dichroic
#         "leak_ratio": ratio,
#         "count_time_s": count_time_s,
#         "readout_ns": readout_ns,
#         "period_ns": None,  # the sequence's, once loaded
#         "sequence": SEQUENCE,
#         "tolerance": float(tolerance),
#         "readings_per_step": int(readings_per_step),
#         "average_count": int(average_count),  # read back from the meter below
#         "aom_channels": aom,
#         "aom_warmup_s": warmup_s,
#         "min_power_w": float(min_power_w),
#         "nv_sig": str(nv_sig),
#     }
#     timestamp = dm.get_time_stamp()
#     out_path = dm.get_file_path(__file__, timestamp,
#                                 "tisapph-counts-vs-power")

#     print("=" * 68)
#     print(f"Ti:sapph COUNTS vs POWER   {wavelength_nm:.3f} nm, {n_pts} "
#           f"power{'s' if n_pts > 1 else ''}, {count_time_s:g} s of counts "
#           "each")
#     print("=" * 68)
#     print("targets   = " + ", ".join(hwp._fmt_w(p) for p in targets)
#           + " between the PBS and the dichroic")
#     if leak_record is None:
#         print("leak      = none: the meter reads that power directly")
#     else:
#         print(f"leak      = {100 * ratio:.3g} % of it on the meter at "
#               f"{wavelength_nm:.1f} nm")
#     print(f"lock      = tolerance {100 * tolerance:.3g} % of target, "
#           f"{readings_per_step} readings per try")
#     print(f"readout   = {readout_ns * 1e-6:g} ms windows, {SEQUENCE}")
#     if aom:
#         print(f"AOM       = channel(s) {aom}, on from a {warmup_s:g} s "
#               "warm-up to the end")
#     else:
#         print("AOM       = left to the readout sequence")
#     estimate_s = warmup_s + 30 + n_pts * (count_time_s + 20)  # ~20 s a lock
#     print(f"time      = about {estimate_s / 60:.0f} min")
#     if do_save:
#         print(f"saving to  {out_path}")
#     else:
#         print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

#     plot = None
#     stopped = False
#     t_run = time.perf_counter()
#     tb.init_safe_stop()
#     try:
#         pm = getattr(cxn, hwp.POWER_METER)
#         motor = getattr(cxn, hwp.MOTOR)

#         # 1. The wavelength, and the meter's correction to match.
#         tisapph.set_wavelength_nm(wavelength_nm)
#         settings["meter_wavelength_nm"] = float(
#             pm.set_wavelength(wavelength_nm))
#         settings["average_count"] = int(
#             pm.set_average_count(int(average_count)))
#         time.sleep(settle_s)
#         if do_plot:
#             plot = _SeriesPlot()
#         lock = hwp.HwpPowerLock(pm, motor, tolerance, readings_per_step)

#         # 2. The AOM on, and warm.
#         if aom:
#             # Digital channels high, no analog outputs, as in
#             # do_pulse_gen_constant.
#             pulsegen_server.constant(aom, [], [])
#             if warmup_s > 0:
#                 print(f"\nwarming the AOM up: {warmup_s:g} s with it open")
#                 record["warmup"], stopped = _watch_power(pm, warmup_s, ratio,
#                                                          plot)

#         # 3. The plate calibration.
#         if not stopped:
#             print("\ncalibrating the plate...")
#             record["calibration"] = lock.calibrate(min_power_w)
#             _warn_unreachable(targets, record["calibration"], ratio)

#         # 4. Each power: lock, then count.
#         for i, target in enumerate(targets):
#             if stopped or tb.safe_stop():
#                 stopped = True
#                 break
#             print(f"\n[{i + 1:>3d}/{n_pts}] target {hwp._fmt_w(target)}")
#             result = lock.set_power(target * ratio)
#             print(f"  lock    {result['status']} after {result['moves']} "
#                   f"moves: plate at {result['angle_deg']:.2f} deg, "
#                   f"{hwp._fmt_w(result['power_w'] / ratio)}")

#             if plot is not None:
#                 plot.start_window(f"{i + 1}/{n_pts}: target "
#                                   f"{hwp._fmt_w(target)}", target, tolerance)
#             start_s = time.perf_counter() - t_run
#             window = _count(pulsegen_server, counter_server, pm,
#                             seq_args_string, count_time_s, aom, readout_ns,
#                             ratio, plot)
#             settings["period_ns"] = window["period_ns"]
#             point = _point(target, result, window, ratio, readout_ns, start_s)
#             record["points"].append(point)
#             _print_point(point)
#             if plot is not None:
#                 plot.show_result(record["points"])
#             if do_save:
#                 _save(_package(timestamp, targets, record, settings,
#                                leak_record, time.perf_counter() - t_run),
#                       out_path)
#             stopped = window["stopped"]
#         if stopped:
#             print("\n[STOPPED] user interrupt")

#     except KeyboardInterrupt:
#         print("\ninterrupted -- saving what we have")
#     finally:
#         try:
#             pulsegen_server.reset()  # closes the AOM, stops the sequence
#         except Exception:
#             print(traceback.format_exc())
#         try:
#             tb.reset_cfm()  # stops the counter too
#         except Exception:
#             print(traceback.format_exc())
#         tb.reset_safe_stop()
#         cxn.disconnect()
#         raw = _package(timestamp, targets, record, settings, leak_record,
#                        time.perf_counter() - t_run)
#         points = record["points"]
#         if points:
#             _print_table(points)
#         if do_save and (points or record["calibration"]):
#             fig = plot.fig if plot is not None and plot.alive else None
#             _save(raw, out_path, fig)
#             print(f"Saved {len(points)}/{n_pts} points to {out_path}")

#     return raw


# def _watch_power(pm, duration_s, ratio, plot):
#     """Read the meter for duration_s, printing the power now and then: the
#     AOM's warm-up. Returns the readings with their times, and whether the
#     safe-stop key cut it short."""
#     if plot is not None:
#         plot.start_window("AOM warm-up")
#     times, readings = [], []
#     stopped = False
#     t0 = time.perf_counter()
#     next_refresh, next_print = REFRESH_S, WARMUP_PRINT_S
#     while time.perf_counter() - t0 < duration_s:
#         start = time.perf_counter()
#         readings.append(float(pm.get_power()))
#         stop = time.perf_counter()
#         times.append(0.5 * (start + stop) - t0)
#         t = stop - t0
#         if t >= next_refresh:
#             next_refresh = t + REFRESH_S
#             if tb.safe_stop():
#                 stopped = True
#                 break
#             if plot is not None:
#                 plot.show_window(None, None, None, times, readings, ratio)
#         if t >= next_print:
#             next_print = t + WARMUP_PRINT_S
#             recent = np.asarray(readings)[np.asarray(times)
#                                           > t - WARMUP_PRINT_S]
#             print(f"  {t:5.0f} s   {hwp._fmt_w(recent.mean() / ratio)}")
#     return {"time_s": times, "meter_power_w": readings}, stopped


# def _count(pulsegen_server, counter_server, pm, seq_args_string,
#            count_time_s, aom, readout_ns, ratio, plot):
#     """One stationary count of count_time_s, the readout sequence driving the
#     AOM, with the meter read alongside. Returns the counts of each readout,
#     the meter's readings with their times from the start of the count, the
#     sequence's period, and whether the safe-stop key cut it short."""
#     period_ns = float(pulsegen_server.stream_load(SEQUENCE,
#                                                   seq_args_string)[0])
#     num_readouts = max(1, int(round(count_time_s / (period_ns * 1e-9))))
#     chunks, collected = [], 0
#     meter_t, meter_w = [], []
#     stopped = False
#     give_up_s = 1.5 * count_time_s + COUNT_GRACE_S

#     counter_server.start_tag_stream()
#     pulsegen_server.stream_start(-1)  # runs until stopped
#     t0 = time.perf_counter()
#     next_refresh = REFRESH_S
#     while collected < num_readouts:
#         new = np.asarray(counter_server.read_counter_simple(),
#                          dtype=np.int64).ravel()
#         if new.size:
#             chunks.append(new)
#             collected += new.size
#         start = time.perf_counter()
#         meter_w.append(float(pm.get_power()))
#         stop = time.perf_counter()
#         meter_t.append(0.5 * (start + stop) - t0)
#         t = stop - t0
#         if t >= next_refresh:
#             next_refresh = t + REFRESH_S
#             if tb.safe_stop():
#                 stopped = True
#                 break
#             if plot is not None:
#                 plot.show_window(_join(chunks), period_ns, readout_ns,
#                                  meter_t, meter_w, ratio)
#         if t > give_up_s:
#             raise RuntimeError(
#                 f"Only {collected} of {num_readouts} readouts came back from "
#                 f"the counter in {t:.0f} s: is it getting the pulse "
#                 "streamer's gates?"
#             )

#     _stop_tag_stream(counter_server)
#     # Straight back to holding the AOM open for the next lock, so it never
#     # goes off (the sequence kept it on till now). With the meter before the
#     # AOM, stop the sequence instead, as there is nothing to hold.
#     if aom:
#         pulsegen_server.constant(aom, [], [])
#     else:
#         pulsegen_server.reset()
#     counts = _join(chunks)[:num_readouts]
#     if plot is not None:
#         plot.show_window(counts, period_ns, readout_ns, meter_t, meter_w,
#                          ratio)
#     return {
#         "counts": counts,
#         "period_ns": period_ns,
#         "meter_time_s": meter_t,
#         "meter_power_w": meter_w,
#         "complete": counts.size == num_readouts,
#         "stopped": stopped,
#     }


# def _stop_tag_stream(counter_server):
#     """Stop the counter's tag stream, or reset the counter if its server
#     has no stop_tag_stream setting."""
#     try:
#         stop = counter_server.stop_tag_stream
#     except AttributeError:
#         stop = counter_server.reset
#     stop()


# def _join(chunks):
#     return (np.concatenate(chunks) if chunks
#             else np.zeros(0, dtype=np.int64))


# def _point(target_w, result, window, ratio, readout_ns, start_s):
#     """Everything about one point, as saved."""
#     counts = window["counts"]
#     rate = counts / (readout_ns * 1e-9) / 1e3  # kcps, readout by readout
#     n_blocks = min(NUM_BLOCKS, rate.size)
#     blocks = (np.array([b.mean() for b in np.array_split(rate, n_blocks)])
#               if n_blocks else np.zeros(0))
#     error = (blocks.std(ddof=1) / np.sqrt(n_blocks) if n_blocks >= 2
#              else np.nan)

#     t = np.asarray(window["meter_time_s"])
#     power = np.asarray(window["meter_power_w"]) / ratio
#     drift = np.nan
#     if t.size and t[-1] >= 2 * DRIFT_WINDOW_S:  # windows that don't overlap
#         drift = (power[t > t[-1] - DRIFT_WINDOW_S].mean()
#                  / power[t < DRIFT_WINDOW_S].mean() - 1)
#     return {
#         "target_power_w": float(target_w),
#         "lock_status": result["status"],
#         "lock_moves": int(result["moves"]),
#         "plate_angle_deg": float(result["angle_deg"]),
#         "lock_power_w": float(result["power_w"]) / ratio,
#         # every angle the lock tried, with the meter's reading there
#         "lock_tries": {"angle_deg": list(result["angles_deg"]),
#                        "meter_power_w": list(result["powers_w"])},
#         # when the counts started, in s from the start of the run
#         "start_s": float(start_s),
#         "count_time_s": float(counts.size * window["period_ns"] * 1e-9),
#         "complete": bool(window["complete"]),
#         # the counts of each readout, period_ns apart
#         "counts": counts.tolist(),
#         "count_rate_kcps": float(rate.mean()) if rate.size else np.nan,
#         "count_rate_err_kcps": float(error),
#         "block_rates_kcps": blocks.tolist(),
#         # the meter on the leak during the counts, in s from their start
#         "meter_time_s": list(window["meter_time_s"]),
#         "meter_power_w": list(window["meter_power_w"]),
#         "power_w": float(power.mean()),
#         "power_std_w": (float(power.std(ddof=1)) if power.size > 1
#                         else np.nan),
#         # the power over the last DRIFT_WINDOW_S of the counts, against the
#         # first, minus 1
#         "power_drift": float(drift),
#     }


# def _print_point(point):
#     note = "" if point["complete"] else "   (cut short)"
#     print(f"  counts  {point['count_time_s']:.0f} s: "
#           f"{point['count_rate_kcps']:.4g} kcps +/- "
#           f"{point['count_rate_err_kcps']:.2g}{note}")
#     spread = 100 * point["power_std_w"] / point["power_w"]
#     line = (f"  power   {hwp._fmt_w(point['power_w'])} during the counts, "
#             f"+/- {spread:.2f} %")
#     if np.isfinite(point["power_drift"]):
#         line += (f", {100 * point['power_drift']:+.2f} % from the first "
#                  f"{DRIFT_WINDOW_S:g} s to the last")
#     print(line)


# def _print_table(points):
#     print(f"\n{'target':>12s} {'power during counts':>24s} "
#           f"{'count rate (kcps)':>22s}   lock")
#     for p in points:
#         spread = 100 * p["power_std_w"] / p["power_w"]
#         note = "" if p["complete"] else "  (cut short)"
#         print(f"{hwp._fmt_w(p['target_power_w']):>12s} "
#               f"{hwp._fmt_w(p['power_w']):>13s} +/- {spread:4.2f} % "
#               f"{p['count_rate_kcps']:>12.4g} +/- "
#               f"{p['count_rate_err_kcps']:<7.2g}  {p['lock_status']}{note}")


# def _warn_unreachable(targets, fit, ratio):
#     """Say which targets the plate can't reach, from its calibration."""
#     full = fit["full_power_w"] / ratio
#     lowest = fit["minimum_power_w"] / ratio
#     for target in np.unique(targets):
#         if target > full:
#             print(f"  [warning] {hwp._fmt_w(target)} is above what full "
#                   f"transmission gives, {hwp._fmt_w(full)}: that point will "
#                   "be counted at full transmission")
#         elif target < lowest:
#             print(f"  [warning] {hwp._fmt_w(target)} is below what the PBS "
#                   f"still passes at the minimum, {hwp._fmt_w(lowest)}")


# def _package(timestamp, targets, record, settings, leak_record, elapsed_s):
#     """One flat dict with everything needed to re-analyse offline."""
#     points = record["points"]
#     return {
#         "timestamp": timestamp,
#         "routine": "tisapph_counts_vs_power",
#         "power_meter": hwp.POWER_METER,
#         "motor": hwp.MOTOR,
#         # every power asked for, in order
#         "target_power_w": targets.tolist(),
#         "points_completed": len(points),
#         # one entry per point measured, between the PBS and the dichroic
#         "power_w": [p["power_w"] for p in points],
#         "power_std_w": [p["power_std_w"] for p in points],
#         "count_rate_kcps": [p["count_rate_kcps"] for p in points],
#         "count_rate_err_kcps": [p["count_rate_err_kcps"] for p in points],
#         "lock_status": [p["lock_status"] for p in points],
#         # everything about each point: the lock, the counts, the meter
#         "points": points,
#         # the plate calibration turn: its readings and the fitted curve
#         "calibration": record["calibration"],
#         # the meter during the AOM warm-up, in s from its start
#         "warmup": record["warmup"],
#         # the leak calibration used: its runs and ratio, bare and smoothed
#         "leak_calibration": leak_record,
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


# class _SeriesPlot:
#     """Left: the count rate and the power during the count in progress, or
#     the AOM warm-up, against time. Right: each point's count rate against the
#     power during its counts."""

#     def __init__(self):
#         self.fig = plt.figure(figsize=(12, 7), constrained_layout=True)
#         grid = self.fig.add_gridspec(2, 2)
#         self.ax_counts = self.fig.add_subplot(grid[0, 0])
#         self.ax_power = self.fig.add_subplot(grid[1, 0],
#                                              sharex=self.ax_counts)
#         self.ax_result = self.fig.add_subplot(grid[:, 1])
#         (self.counts_line,) = self.ax_counts.plot([], [], "-", lw=0.8)
#         (self.power_line,) = self.ax_power.plot([], [], "-", lw=0.8)
#         # the target, then the edges of its tolerance band
#         self.target_lines = [
#             self.ax_power.axhline(0, color="C1", lw=1, ls=ls, visible=False)
#             for ls in ("--", ":", ":")
#         ]
#         self.ax_counts.set_ylabel("count rate (kcps)")
#         self.ax_counts.tick_params(labelbottom=False)
#         self.ax_power.set_xlabel("time (s)")
#         self.ax_power.set_ylabel("power before the dichroic (mW)")
#         self._label_result()
#         self.title = ""
#         self.alive = True
#         self.fig.canvas.mpl_connect("key_press_event", self._on_key)
#         plt.show(block=False)

#     def start_window(self, title, target_w=None, tolerance=0.0):
#         """Clear the left panels for a new count (or the warm-up)."""
#         if not self.alive:
#             return
#         self.title = title
#         self.counts_line.set_data([], [])
#         self.power_line.set_data([], [])
#         self.ax_counts.set_title(title)
#         self.ax_power.set_title("")
#         for line, factor in zip(self.target_lines,
#                                 (1, 1 - tolerance, 1 + tolerance)):
#             if target_w is None:
#                 line.set_visible(False)
#             else:
#                 level = 1e3 * target_w * factor
#                 line.set_ydata([level, level])
#                 line.set_visible(True)
#         for ax in (self.ax_counts, self.ax_power):
#             ax.set_autoscale_on(True)  # a new window: follow its data
#         self._draw()

#     def show_window(self, counts, period_ns, readout_ns, meter_t, meter_w,
#                     ratio):
#         """Redraw the left panels: counts (None during the warm-up) and the
#         meter's readings so far."""
#         if not self.alive:
#             return
#         if counts is not None and counts.size:
#             rate = counts / (readout_ns * 1e-9) / 1e3
#             t = (np.arange(counts.size) + 1) * period_ns * 1e-9
#             self.counts_line.set_data(*_binned(t, rate))
#             self.ax_counts.set_title(f"{self.title}   {rate.mean():.4g} kcps "
#                                      "so far")
#         if meter_t:
#             t = np.asarray(meter_t)
#             power_mw = 1e3 * np.asarray(meter_w) / ratio
#             self.power_line.set_data(t, power_mw)
#             recent = power_mw[t > t[-1] - REFRESH_S]
#             self.ax_power.set_title(f"now {hwp._fmt_w(1e-3 * recent.mean())}")
#         for ax in (self.ax_counts, self.ax_power):
#             ax.relim(visible_only=True)
#             ax.autoscale_view()  # leaves alone axes the user zoomed or panned
#         self._draw()

#     def show_result(self, points):
#         """Redraw the right panel: count rate against power, point by
#         point."""
#         if not self.alive:
#             return
#         ax = self.ax_result
#         ax.cla()
#         ok = [p for p in points if p["lock_status"] == "ok"]
#         off = [p for p in points if p["lock_status"] != "ok"]
#         for group, fmt, label in ((ok, "o", "lock ok"),
#                                   (off, "x", "lock not ok")):
#             if group:
#                 ax.errorbar([1e3 * p["power_w"] for p in group],
#                             [p["count_rate_kcps"] for p in group],
#                             xerr=[1e3 * p["power_std_w"] for p in group],
#                             yerr=[p["count_rate_err_kcps"] for p in group],
#                             fmt=fmt, capsize=3, label=label)
#         self._label_result()
#         if off:
#             ax.legend()
#         self._draw()

#     def _label_result(self):
#         self.ax_result.set_xlabel("power before the dichroic (mW)")
#         self.ax_result.set_ylabel("count rate (kcps)")
#         self.ax_result.set_title("count rate vs. power")

#     def _on_key(self, event):
#         # a: follow the data again, after a zoom or pan fixed the axes
#         if event.key == "a":
#             for ax in (self.ax_counts, self.ax_power, self.ax_result):
#                 ax.set_autoscale_on(True)

#     def _draw(self):
#         # Draw and let the window catch up, without plt.pause, which raises
#         # the window every time and so takes the focus off the console.
#         if not plt.fignum_exists(self.fig.number):
#             self.alive = False
#             print("  plot window closed -- still measuring")
#             return
#         self.fig.canvas.draw()
#         self.fig.canvas.flush_events()


# def _binned(x, y):
#     """x, y averaged in neighbouring groups down to at most MAX_PLOT_POINTS
#     points, for drawing."""
#     k = int(np.ceil(y.size / MAX_PLOT_POINTS))
#     if k <= 1:
#         return x, y
#     n = y.size // k * k
#     return (x[:n].reshape(-1, k).mean(axis=1),
#             y[:n].reshape(-1, k).mean(axis=1))






# ### With wavelength changing capability added in
# """
# tisapph_counts_vs_power

# The NV's count rate against Ti:sapph power, at one wavelength or at each of
# a list of them (a map over wavelength and power). For each power in a list:
# set it with the half-wave plate lock of Tisapph_power_lock, then count for
# count_time_s the way confocal_stationary_count_Tisapph does, with the PM100D
# on the dichroic's leak reading the power just before and just after (or all
# through it, with METER_DURING_COUNTS on). So each point is a count rate
# together with the power the NV got while it was counted.

# THE RUN
# -------
# For each wavelength in wavelength_nm, in the order given:
#   1. Tune the Ti:sapph to it, and the meter's correction to match.
#   2. At the first wavelength only: open the AOM and hold it open for
#      aom_warmup_s, so it is at its working temperature before anything is
#      measured; tisapph_power_vs_time shows how long that takes.
#   3. At the first wavelength only: calibrate the plate, one turn through 90
#      degrees, as in Tisapph_power_lock. The turn passes through full
#      transmission, so the SPCM sees the Ti:sapph's full power there: list
#      the wavelength with the least power first. Each later wavelength
#      starts from the plate's minimum instead (see below).
#   4. For each target power, in the order given:
#        a. lock: turn the plate until the power between the PBS and the
#           dichroic is within `tolerance` of the target;
#        b. count for count_time_s, reading the meter alongside;
#        c. save, and plot the point.
# The usual safe-stop key ends the run early (during a count, the point keeps
# the counts so far), and the data is saved.

# THE AOM
# -------
# It stays on from the warm-up to the end of the run: held open by the pulse
# streamer while the plate turns, and driven by the readout sequence during
# the counts, which hands it straight back to the held-open state when the
# counts end. So it doesn't cool between a lock and its counts, and the power
# the lock sets is the power the counts get, as long as the readout sequence
# keeps the Ti:sapph on through its whole period, as a simple readout does. The
# power panel and the saved meter readings show whether it did. Nothing
# between points resets the whole cfm; only the start and the end of the run
# do.

# LATER WAVELENGTHS
# -----------------
# The plate is never turned through full transmission after the first
# wavelength. Before the Ti:sapph is tuned away, the plate turns to its
# minimum (the lock aimed at zero power, which only turns it toward less), so
# a wavelength with more power starts there rather than at the last angle.
# After tuning, the plate takes one small fixed step up from the minimum, to
# FIRST_STEP_U, about 5 % of the way to full transmission, and the readings
# at the minimum and after the step give the lock its curve at the new
# wavelength before it aims at any target, so its moves land where it aims.
# Targets out of the plate's reach show up in the lock's status (above_max,
# below_min) rather than in a warning beforehand.

# With aom_channels=None (a meter before the AOM) the AOM is closed while the
# plate turns and only the readout sequence opens it, so there is no warm-up,
# and the meter can't see the AOM.

# COUNTING
# --------
# As confocal_stationary_count_Tisapph without charge initialization or
# background subtraction: SEQUENCE with the imaging laser's readout from nv_sig
# or the config, read with read_counter_simple. Like it, this doesn't move the
# positioners or optimize, so put them on the NV first. A run of many points
# is long: list a power twice, e.g. first and last, to see whether the NV
# drifted out of focus meanwhile.

# The light reaches the NV through all of it, including the warm-up and the
# calibration turn at the first wavelength, which passes through full
# transmission.

# PLOT
# ----
# Left: the count rate and the power during the count in progress (or the AOM
# warm-up), against the time since it started; the target and its tolerance
# band are dashed on the power. Right: each point's count rate against the
# power during its counts, with the power's scatter and the count rate's error
# as error bars; x marks a point whose lock didn't end "ok". With more than
# one wavelength, the right side splits: the curves on top, and below them a
# map of the grid, a cell for each wavelength and target power coloured by its
# count rate, filling in as the points come (an x again marks a lock that
# didn't end "ok", whose power differs from the target). The count-rate
# trace averages neighbouring readouts when there are more than
# MAX_PLOT_POINTS. Zoom and pan freely, and the axes stay where you put them;
# press a in the plot window to go back to following the data.

# DATA
# ----
# One file, rewritten after every point and at the end. power_w,
# count_rate_kcps and their errors hold one entry per point measured, for a
# quick plot; points holds everything about each: the lock's tries, the counts
# of every readout (period_ns apart), and the meter's readings around the
# counts (or during them), with times from the start of the counts, negative
# before it. wavelength_nm gives each point's wavelength. Powers are between the
# PBS and the dichroic, except meter_*, which are the meter's readings on the
# leak: divide by the point's leak_ratio to convert.

# FROM THE CONTROL PANEL
# ----------------------
# With this file imported as tisapph_counts_power:
#     tisapph_counts_power.main(
#         nv_sig, wavelength_nm=800.0,
#         target_powers_w=np.geomspace(0.5e-3, 10e-3, 8))  # 0.5 to 10 mW
# or a map, every power at each wavelength:
#     tisapph_counts_power.main(
#         nv_sig, wavelength_nm=[720, 740, 760],
#         target_powers_w=np.linspace(2.5e-3, 10e-3, 10))
# """

# import time
# import traceback

# import labrad
# import matplotlib.pyplot as plt
# import numpy as np

# import utils.kplotlib as kpl
# import utils.tool_belt as tb
# from utils import data_manager as dm
# from utils.constants import VirtualLaserKey
# from majorroutines.calibration import Tisapph_power_lock as hwp

# # The readout sequence of confocal_stationary_count_Tisapph.
# SEQUENCE = "simple_readout_Tisapph.py"

# # Redraw, and check the safe-stop key, this often while counting or warming
# # up, in s, rather than at every pass: tb.safe_stop() may pause briefly to
# # let the key's handler run.
# REFRESH_S = 1.0

# # Print the power this often during the AOM warm-up, in s.
# WARMUP_PRINT_S = 30.0

# # The count rate's error: the scatter of the mean rates of this many equal
# # blocks of a point's counts, over sqrt(blocks). Unlike the scatter of single
# # readouts over sqrt(readouts), it takes in slow changes such as blinking or
# # drift.
# NUM_BLOCKS = 10

# # At each wavelength after the first, the plate steps up from its minimum to
# # this u = cos(4 (theta - theta_max)) of the lock's curve, about 5 % of the
# # way to full transmission, so that two readings give the lock its curve
# # there. Closer to -1 keeps the step smaller.
# FIRST_STEP_U = -0.9

# # The PM100D's USB link glitches now and then ("A USB control transfer
# # stalled", "I/O error"), and a long run reads the meter many thousands of
# # times. The power meter server reconnects after a failed reading; if the
# # meter can't be reopened yet (USB still resetting), the reading is retried
# # this many times, this many seconds apart, before the run stops.
# METER_RETRIES = 5
# METER_RETRY_WAIT_S = 2.0

# # When the meter is read in a row (around or during the counts, and during
# # the AOM warm-up), it's read once every this many s: 5 a second. A reading
# # takes about 60 ms, so reading back to back would keep one in progress
# # nearly all the time, and almost any glitch on the USB link would land on
# # it. The lock's readings aren't paced.
# METER_EVERY_S = 0.2

# # Whether to read the meter all through each count. Off, it's read only just
# # before and just after, METER_BURST readings each, while the Time Tagger
# # isn't streaming counts: with the meter on the same USB hub, that stream is
# # what stalls the meter's readings. Each point's power is then the mean of
# # those readings, and its drift after against before. Turn it on once the
# # meter and the Time Tagger have separate USB controllers.
# METER_DURING_COUNTS = False
# METER_BURST = 10

# # The power drift of a point compares this long at each end of its counts,
# # in s.
# DRIFT_WINDOW_S = 10.0

# # A count still short of its readouts after 1.5 x count_time_s plus this
# # long, in s, stops the run: the counter isn't getting the sequence's gates.
# COUNT_GRACE_S = 30.0

# # The count-rate trace draws at most this many points, averaging neighbouring
# # readouts; the data keeps every readout.
# MAX_PLOT_POINTS = 2000


# def main(
#     nv_sig,
#     wavelength_nm,
#     target_powers_w,
#     count_time_s=120,
#     aom_warmup_s=300,
#     tolerance=0.01,
#     readings_per_step=5,
#     average_count=20,
#     settle_s=1,
#     aom_channels=(hwp.TISAPPH_AOM_CHANNEL,),
#     min_power_w=10e-9,
#     leak_calibration=(hwp.LEAK_CAL_INPUT, hwp.LEAK_CAL_LEAK),
#     leak_smooth_nm=hwp.LEAK_SMOOTH_NM,
#     do_plot=True,
#     do_save=True,
# ):
#     """Count at each target power, with the plate lock setting the power.

#     Args:
#         nv_sig: as for confocal_stationary_count_Tisapph; sets the readout.
#         wavelength_nm: the Ti:sapph's wavelength, or a list of them, each
#             measured at every target power in turn.
#         target_powers_w: the powers to count at, between the PBS and the
#             dichroic, in W, in the order to take them, e.g.
#             np.geomspace(0.5e-3, 10e-3, 8). A power listed twice is
#             measured twice.
#         count_time_s: how long to count at each power.
#         aom_warmup_s: how long to hold the AOM open before calibrating the
#             plate. Ignored with aom_channels=None.
#         tolerance: how close counts as there, as a fraction of the target.
#             Keep it above the power's scatter, or the lock chases noise.
#         readings_per_step: meter readings averaged at each angle the lock
#             tries.
#         average_count: samples the meter averages into each reading, about
#             3 ms each on the PM100D.
#         settle_s: wait after tuning the Ti:sapph.
#         aom_channels: pulse streamer digital channel(s) of the Ti:sapph AOM,
#             held open while the plate turns. None for a meter that sits
#             before the AOM.
#         min_power_w: the light check on the calibration turn: less than this
#             on the meter at full transmission stops the run.
#         leak_calibration, leak_smooth_nm: as in Tisapph_power_lock; None if
#             the meter reads the power directly, with no dichroic.

#     Returns the same dict that is saved.
#     """
#     targets = np.atleast_1d(np.asarray(target_powers_w, dtype=float)).ravel()
#     if targets.size == 0 or not np.all(targets > 0):
#         raise ValueError("target_powers_w must be one or more powers above 0, "
#                          "in W")
#     count_time_s = float(count_time_s)
#     if not count_time_s > 0:
#         raise ValueError("count_time_s must be positive")
#     wavelengths = np.atleast_1d(np.asarray(wavelength_nm, dtype=float)).ravel()
#     n_pts = int(targets.size * wavelengths.size)  # every power at each
#     aom = ([] if aom_channels is None
#            else np.atleast_1d(aom_channels).astype(int).tolist())
#     warmup_s = float(aom_warmup_s) if aom else 0.0
#     # The meter reads the dichroic's leak, a known fraction of the power
#     # before the dichroic, so the lock aims the meter at target * fraction.
#     # Raises now if a wavelength is outside the leak calibration.
#     if leak_calibration is None:
#         ratios, leak_record = np.ones(wavelengths.size), None
#     else:
#         ratio_at, leak_record = hwp.leak_ratio(*leak_calibration,
#                                                smooth_nm=leak_smooth_nm)
#         ratios = np.atleast_1d(ratio_at(wavelengths)).astype(float)

#     tb.reset_cfm()
#     kpl.init_kplotlib()
#     tisapph = tb.get_server_tisapph()
#     pulsegen_server = tb.get_server_pulse_streamer()
#     counter_server = tb.get_server_counter()

#     # The readout of confocal_stationary_count_Tisapph, without charge
#     # initialization or background subtraction.
#     vld_img = tb.get_virtual_laser_dict(VirtualLaserKey.IMAGING)
#     readout_ns = int(nv_sig.pulse_durations.get(VirtualLaserKey.IMAGING,
#                                                 int(vld_img["duration"])))
#     readout_laser = vld_img["physical_name"]
#     tb.set_filter(nv_sig, VirtualLaserKey.IMAGING)
#     readout_power = tb.set_laser_power(nv_sig, VirtualLaserKey.IMAGING)
#     seq_args_string = tb.encode_seq_args(
#         [0, readout_ns, readout_laser, readout_power])
#     cxn = labrad.connect()

#     record = {"calibrations": [], "warmup": None, "points": []}
#     settings = {
#         "wavelengths_nm": wavelengths.tolist(),
#         "meter_wavelengths_nm": [],  # read back from the meter below
#         # at each wavelength, the meter's reading per W between the PBS and
#         # the dichroic
#         "leak_ratios": ratios.tolist(),
#         "count_time_s": count_time_s,
#         "readout_ns": readout_ns,
#         "period_ns": None,  # the sequence's, once loaded
#         "sequence": SEQUENCE,
#         "tolerance": float(tolerance),
#         "readings_per_step": int(readings_per_step),
#         "average_count": int(average_count),  # read back from the meter below
#         "aom_channels": aom,
#         "aom_warmup_s": warmup_s,
#         "min_power_w": float(min_power_w),
#         "nv_sig": str(nv_sig),
#     }
#     timestamp = dm.get_time_stamp()
#     out_path = dm.get_file_path(__file__, timestamp,
#                                 "tisapph-counts-vs-power")

#     print("=" * 68)
#     print(f"Ti:sapph COUNTS vs POWER   {wavelengths.size} wavelength"
#           f"{'s' * (wavelengths.size > 1)} x {targets.size} power"
#           f"{'s' * (targets.size > 1)}, {count_time_s:g} s of counts each")
#     print("=" * 68)
#     print("wavelength= " + ", ".join(f"{w:g}" for w in wavelengths) + " nm")
#     print("targets   = " + ", ".join(hwp._fmt_w(p) for p in targets)
#           + " between the PBS and the dichroic")
#     if leak_record is None:
#         print("leak      = none: the meter reads that power directly")
#     else:
#         print(f"leak      = {100 * ratios.min():.3g} to "
#               f"{100 * ratios.max():.3g} % of it on the meter")
#     print(f"lock      = tolerance {100 * tolerance:.3g} % of target, "
#           f"{readings_per_step} readings per try")
#     print(f"readout   = {readout_ns * 1e-6:g} ms windows, {SEQUENCE}")
#     if aom:
#         print(f"AOM       = channel(s) {aom}, on from a {warmup_s:g} s "
#               "warm-up to the end")
#     else:
#         print("AOM       = left to the readout sequence")
#     estimate_s = (warmup_s + 30 + wavelengths.size * (10 + settle_s)
#                   + n_pts * (count_time_s + 20))  # ~20 s a lock
#     print(f"time      = about {estimate_s / 60:.0f} min")
#     if do_save:
#         print(f"saving to  {out_path}")
#     else:
#         print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

#     plot = pm = None
#     stopped = False
#     t_run = time.perf_counter()
#     tb.init_safe_stop()
#     try:
#         pm = _RetryingMeter(getattr(cxn, hwp.POWER_METER))
#         motor = getattr(cxn, hwp.MOTOR)

#         settings["average_count"] = int(
#             pm.set_average_count(int(average_count)))
#         if do_plot:
#             plot = _SeriesPlot(wavelengths, targets)
#         lock = hwp.HwpPowerLock(pm, motor, tolerance, readings_per_step)

#         for j, (wavelength, ratio) in enumerate(zip(wavelengths, ratios)):
#             if stopped:
#                 break
#             # Before tuning away, the plate to its minimum: aiming at zero
#             # power only ever turns it toward less.
#             if j > 0:
#                 lock.set_power(0.0)

#             # 1. The wavelength, and the meter's correction to match.
#             print(f"\n----- {wavelength:g} nm -----")
#             tisapph.set_wavelength_nm(float(wavelength))
#             settings["meter_wavelengths_nm"].append(
#                 float(pm.set_wavelength(float(wavelength))))
#             time.sleep(settle_s)

#             # 2. The AOM on, and warm: once, at the first wavelength. It stays
#             # on from then on, through every change of wavelength.
#             if aom and j == 0:
#                 # Digital channels high, no analog outputs, as in
#                 # do_pulse_gen_constant.
#                 pulsegen_server.constant(aom, [], [])
#                 if warmup_s > 0:
#                     print(f"\nwarming the AOM up: {warmup_s:g} s with it "
#                           "open")
#                     record["warmup"], stopped = _watch_power(pm, warmup_s,
#                                                              ratio, plot)

#             # 3. The plate calibration, the full turn: at the first wavelength
#             # only. The later ones start from the minimum, with a first small
#             # lock above it to relearn the curve before the targets.
#             if not stopped and j == 0:
#                 print("\ncalibrating the plate...")
#                 fit = lock.calibrate(min_power_w)
#                 record["calibrations"].append(
#                     {"wavelength_nm": float(wavelength),
#                      "leak_ratio": float(ratio), **fit})
#                 _warn_unreachable(targets, fit, ratio)
#             elif not stopped:
#                 # The curve here, from a reading at the minimum and one a
#                 # small step up, with the lock's own helpers, as set_power
#                 # does. If they don't rise, the lock keeps its last curve.
#                 low = (lock._u(lock.angle), lock._read())
#                 lock._move(lock._angle(FIRST_STEP_U))
#                 step = (lock._u(lock.angle), lock._read())
#                 line = hwp._line_through(low, step)
#                 if line is not None:
#                     lock.shape = line
#                 print(f"  plate at its minimum: {hwp._fmt_w(low[1] / ratio)},"
#                       f" a step up: {hwp._fmt_w(step[1] / ratio)}"
#                       + ("" if line else " (no rise: last curve kept)"))

#             # 4. Each power: lock, then count.
#             for target in targets:
#                 if stopped or tb.safe_stop():
#                     stopped = True
#                     break
#                 i = len(record["points"])  # points so far, all wavelengths
#                 print(f"\n[{i + 1:>3d}/{n_pts}] {wavelength:g} nm, target "
#                       f"{hwp._fmt_w(target)}")
#                 result = lock.set_power(target * ratio)
#                 print(f"  lock    {result['status']} after {result['moves']} "
#                       f"moves: plate at {result['angle_deg']:.2f} deg, "
#                       f"{hwp._fmt_w(result['power_w'] / ratio)}")

#                 if plot is not None:
#                     plot.start_window(f"{i + 1}/{n_pts}: {wavelength:g} nm, "
#                                       f"target {hwp._fmt_w(target)}", target,
#                                       tolerance)
#                 start_s = time.perf_counter() - t_run
#                 window = _count(pulsegen_server, counter_server, pm,
#                                 seq_args_string, count_time_s, aom,
#                                 readout_ns, ratio, plot)
#                 settings["period_ns"] = window["period_ns"]
#                 point = _point(target, wavelength, result, window, ratio,
#                                readout_ns, start_s)
#                 record["points"].append(point)
#                 _print_point(point)
#                 if plot is not None:
#                     plot.show_result(record["points"])
#                 if do_save:
#                     settings["meter_retries"] = pm.failures
#                     _save(_package(timestamp, targets, record, settings,
#                                    leak_record, time.perf_counter() - t_run),
#                           out_path)
#                 stopped = window["stopped"]
#         if stopped:
#             print("\n[STOPPED] user interrupt")

#     except KeyboardInterrupt:
#         print("\ninterrupted -- saving what we have")
#     finally:
#         try:
#             pulsegen_server.reset()  # closes the AOM, stops the sequence
#         except Exception:
#             print(traceback.format_exc())
#         try:
#             tb.reset_cfm()  # stops the counter too
#         except Exception:
#             print(traceback.format_exc())
#         tb.reset_safe_stop()
#         cxn.disconnect()
#         if pm is not None:
#             settings["meter_retries"] = pm.failures
#         raw = _package(timestamp, targets, record, settings, leak_record,
#                        time.perf_counter() - t_run)
#         points = record["points"]
#         if points:
#             _print_table(points)
#         if do_save and (points or record["calibrations"]):
#             fig = plot.fig if plot is not None and plot.alive else None
#             _save(raw, out_path, fig)
#             print(f"Saved {len(points)}/{n_pts} points to {out_path}")

#     return raw


# class _RetryingMeter:
#     """The power meter server with failed readings retried, so a dropped USB
#     transfer costs a few seconds rather than the run. Everything other than
#     get_power passes straight through to the server."""

#     def __init__(self, server):
#         self._server = server
#         self.failures = 0  # readings that failed and were retried

#     def get_power(self):
#         for attempt in range(METER_RETRIES + 1):
#             try:
#                 return self._server.get_power()
#             except Exception as err:
#                 if attempt == METER_RETRIES:
#                     raise
#                 self.failures += 1
#                 # The error's last real line: LabRAD adds "[payload=None]"
#                 lines = [line.strip() for line in str(err).splitlines()
#                          if line.strip()
#                          and not line.strip().startswith("[payload")]
#                 last = lines[-1] if lines else repr(err)
#                 print(f"  [meter] reading failed, retrying in "
#                       f"{METER_RETRY_WAIT_S:g} s: {last}")
#                 time.sleep(METER_RETRY_WAIT_S)

#     def __getattr__(self, name):
#         return getattr(self._server, name)


# def _watch_power(pm, duration_s, ratio, plot):
#     """Read the meter for duration_s, printing the power now and then: the
#     AOM's warm-up. Returns the readings with their times, and whether the
#     safe-stop key cut it short."""
#     if plot is not None:
#         plot.start_window("AOM warm-up")
#     times, readings = [], []
#     stopped = False
#     t0 = time.perf_counter()
#     next_refresh, next_print = REFRESH_S, WARMUP_PRINT_S
#     while time.perf_counter() - t0 < duration_s:
#         start = time.perf_counter()
#         readings.append(float(pm.get_power()))
#         stop = time.perf_counter()
#         times.append(0.5 * (start + stop) - t0)
#         t = stop - t0
#         if t >= next_refresh:
#             next_refresh = t + REFRESH_S
#             if tb.safe_stop():
#                 stopped = True
#                 break
#             if plot is not None:
#                 plot.show_window(None, None, None, times, readings, ratio)
#         if t >= next_print:
#             next_print = t + WARMUP_PRINT_S
#             recent = np.asarray(readings)[np.asarray(times)
#                                           > t - WARMUP_PRINT_S]
#             print(f"  {t:5.0f} s   {hwp._fmt_w(recent.mean() / ratio)}")
#         time.sleep(max(0.0, start + METER_EVERY_S - time.perf_counter()))
#     return {"time_s": times, "meter_power_w": readings}, stopped


# def _count(pulsegen_server, counter_server, pm, seq_args_string,
#            count_time_s, aom, readout_ns, ratio, plot):
#     """One stationary count of count_time_s, the readout sequence driving the
#     AOM, with the meter read just before and just after, or all through it
#     with METER_DURING_COUNTS on. Returns the counts of each readout, the
#     meter's readings with their times from the start of the count (negative
#     before it), the sequence's period, and whether the safe-stop key cut it
#     short."""
#     period_ns = float(pulsegen_server.stream_load(SEQUENCE,
#                                                   seq_args_string)[0])
#     num_readouts = max(1, int(round(count_time_s / (period_ns * 1e-9))))
#     chunks, collected = [], 0
#     readings = []  # (time from perf_counter, W)
#     stopped = False
#     give_up_s = 1.5 * count_time_s + COUNT_GRACE_S

#     if not METER_DURING_COUNTS:
#         readings += _burst(pm)  # before: the Time Tagger isn't streaming
#     counter_server.start_tag_stream()
#     pulsegen_server.stream_start(-1)  # runs until stopped
#     t0 = time.perf_counter()
#     next_refresh = REFRESH_S
#     while collected < num_readouts:
#         new = np.asarray(counter_server.read_counter_simple(),
#                          dtype=np.int64).ravel()
#         if new.size:
#             chunks.append(new)
#             collected += new.size
#         start = time.perf_counter()
#         if METER_DURING_COUNTS:
#             readings.append(_reading(pm))
#         t = time.perf_counter() - t0
#         if t >= next_refresh:
#             next_refresh = t + REFRESH_S
#             if tb.safe_stop():
#                 stopped = True
#                 break
#             if plot is not None:
#                 plot.show_window(_join(chunks), period_ns, readout_ns,
#                                  *_from(readings, t0), ratio)
#         if t > give_up_s:
#             raise RuntimeError(
#                 f"Only {collected} of {num_readouts} readouts came back from "
#                 f"the counter in {t:.0f} s: is it getting the pulse "
#                 "streamer's gates?"
#             )
#         # The next reading METER_EVERY_S after this one started; the counter
#         # keeps buffering counts meanwhile.
#         time.sleep(max(0.0, start + METER_EVERY_S - time.perf_counter()))

#     _stop_tag_stream(counter_server)
#     if not METER_DURING_COUNTS:
#         readings += _burst(pm)  # after, with the stream stopped
#     meter_t, meter_w = _from(readings, t0)
#     # Straight back to holding the AOM open for the next lock, so it never
#     # goes off (the sequence kept it on till now). With the meter before the
#     # AOM, stop the sequence instead, as there is nothing to hold.
#     if aom:
#         pulsegen_server.constant(aom, [], [])
#     else:
#         pulsegen_server.reset()
#     counts = _join(chunks)[:num_readouts]
#     if plot is not None:
#         plot.show_window(counts, period_ns, readout_ns, meter_t, meter_w,
#                          ratio)
#     return {
#         "counts": counts,
#         "period_ns": period_ns,
#         "meter_time_s": meter_t,
#         "meter_power_w": meter_w,
#         "complete": counts.size == num_readouts,
#         "stopped": stopped,
#     }


# def _reading(pm):
#     """One meter reading: the time at its middle, from perf_counter, and the
#     power in W."""
#     start = time.perf_counter()
#     power = float(pm.get_power())
#     return 0.5 * (start + time.perf_counter()), power


# def _burst(pm):
#     """METER_BURST readings, METER_EVERY_S apart."""
#     readings = []
#     for _ in range(METER_BURST):
#         start = time.perf_counter()
#         readings.append(_reading(pm))
#         time.sleep(max(0.0, start + METER_EVERY_S - time.perf_counter()))
#     return readings


# def _from(readings, t0):
#     """The readings' times from t0, and their powers, as two lists."""
#     return [t - t0 for t, _ in readings], [w for _, w in readings]


# def _stop_tag_stream(counter_server):
#     """Stop the counter's tag stream, or reset the counter if its server
#     has no stop_tag_stream setting."""
#     try:
#         stop = counter_server.stop_tag_stream
#     except AttributeError:
#         stop = counter_server.reset
#     stop()


# def _join(chunks):
#     return (np.concatenate(chunks) if chunks
#             else np.zeros(0, dtype=np.int64))


# def _point(target_w, wavelength_nm, result, window, ratio, readout_ns,
#            start_s):
#     """Everything about one point, as saved."""
#     counts = window["counts"]
#     rate = counts / (readout_ns * 1e-9) / 1e3  # kcps, readout by readout
#     n_blocks = min(NUM_BLOCKS, rate.size)
#     blocks = (np.array([b.mean() for b in np.array_split(rate, n_blocks)])
#               if n_blocks else np.zeros(0))
#     error = (blocks.std(ddof=1) / np.sqrt(n_blocks) if n_blocks >= 2
#              else np.nan)

#     t = np.asarray(window["meter_time_s"])
#     power = np.asarray(window["meter_power_w"]) / ratio
#     drift = np.nan
#     if t.size and t[-1] >= 2 * DRIFT_WINDOW_S:  # windows that don't overlap
#         drift = (power[t > t[-1] - DRIFT_WINDOW_S].mean()
#                  / power[t < DRIFT_WINDOW_S].mean() - 1)
#     return {
#         "target_power_w": float(target_w),
#         "wavelength_nm": float(wavelength_nm),
#         # the meter's reading per W between the PBS and the dichroic
#         "leak_ratio": float(ratio),
#         "lock_status": result["status"],
#         "lock_moves": int(result["moves"]),
#         "plate_angle_deg": float(result["angle_deg"]),
#         "lock_power_w": float(result["power_w"]) / ratio,
#         # every angle the lock tried, with the meter's reading there
#         "lock_tries": {"angle_deg": list(result["angles_deg"]),
#                        "meter_power_w": list(result["powers_w"])},
#         # when the counts started, in s from the start of the run
#         "start_s": float(start_s),
#         "count_time_s": float(counts.size * window["period_ns"] * 1e-9),
#         "complete": bool(window["complete"]),
#         # the counts of each readout, period_ns apart
#         "counts": counts.tolist(),
#         "count_rate_kcps": float(rate.mean()) if rate.size else np.nan,
#         "count_rate_err_kcps": float(error),
#         "block_rates_kcps": blocks.tolist(),
#         # the meter on the leak during the counts, in s from their start
#         "meter_time_s": list(window["meter_time_s"]),
#         "meter_power_w": list(window["meter_power_w"]),
#         "power_w": float(power.mean()),
#         "power_std_w": (float(power.std(ddof=1)) if power.size > 1
#                         else np.nan),
#         # the power over the last DRIFT_WINDOW_S of the counts, against the
#         # first, minus 1
#         "power_drift": float(drift),
#     }


# def _print_point(point):
#     note = "" if point["complete"] else "   (cut short)"
#     print(f"  counts  {point['count_time_s']:.0f} s: "
#           f"{point['count_rate_kcps']:.4g} kcps +/- "
#           f"{point['count_rate_err_kcps']:.2g}{note}")
#     spread = 100 * point["power_std_w"] / point["power_w"]
#     where = "during" if METER_DURING_COUNTS else "just before and after"
#     line = (f"  power   {hwp._fmt_w(point['power_w'])} {where} the counts, "
#             f"+/- {spread:.2f} %")
#     if np.isfinite(point["power_drift"]):
#         line += (f", {100 * point['power_drift']:+.2f} % from the first "
#                  f"{DRIFT_WINDOW_S:g} s to the last")
#     print(line)


# def _print_table(points):
#     print(f"\n{'nm':>7s} {'target':>11s} {'power during counts':>24s} "
#           f"{'count rate (kcps)':>22s}   lock")
#     for p in points:
#         spread = 100 * p["power_std_w"] / p["power_w"]
#         note = "" if p["complete"] else "  (cut short)"
#         print(f"{p['wavelength_nm']:7g} "
#               f"{hwp._fmt_w(p['target_power_w']):>11s} "
#               f"{hwp._fmt_w(p['power_w']):>13s} +/- {spread:4.2f} % "
#               f"{p['count_rate_kcps']:>12.4g} +/- "
#               f"{p['count_rate_err_kcps']:<7.2g}  {p['lock_status']}{note}")


# def _warn_unreachable(targets, fit, ratio):
#     """Say which targets the plate can't reach, from its calibration."""
#     full = fit["full_power_w"] / ratio
#     lowest = fit["minimum_power_w"] / ratio
#     for target in np.unique(targets):
#         if target > full:
#             print(f"  [warning] {hwp._fmt_w(target)} is above what full "
#                   f"transmission gives, {hwp._fmt_w(full)}: that point will "
#                   "be counted at full transmission")
#         elif target < lowest:
#             print(f"  [warning] {hwp._fmt_w(target)} is below what the PBS "
#                   f"still passes at the minimum, {hwp._fmt_w(lowest)}")


# def _package(timestamp, targets, record, settings, leak_record, elapsed_s):
#     """One flat dict with everything needed to re-analyse offline."""
#     points = record["points"]
#     return {
#         "timestamp": timestamp,
#         "routine": "tisapph_counts_vs_power",
#         "power_meter": hwp.POWER_METER,
#         "motor": hwp.MOTOR,
#         # every power asked for, in order, at each wavelength
#         "target_power_w": targets.tolist(),
#         "points_completed": len(points),
#         # one entry per point measured; powers between the PBS and the
#         # dichroic
#         "wavelength_nm": [p["wavelength_nm"] for p in points],
#         "power_w": [p["power_w"] for p in points],
#         "power_std_w": [p["power_std_w"] for p in points],
#         "count_rate_kcps": [p["count_rate_kcps"] for p in points],
#         "count_rate_err_kcps": [p["count_rate_err_kcps"] for p in points],
#         "lock_status": [p["lock_status"] for p in points],
#         # everything about each point: the lock, the counts, the meter
#         "points": points,
#         # the plate calibration turns, one per wavelength: their readings
#         # and the fitted curves
#         "calibrations": record["calibrations"],
#         # the meter during the AOM warm-up, in s from its start
#         "warmup": record["warmup"],
#         # the leak calibration used: its runs and ratio, bare and smoothed
#         "leak_calibration": leak_record,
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


# class _SeriesPlot:
#     """Left: the count rate and the power during the count in progress, or
#     the AOM warm-up, against time. Right: each point's count rate against the
#     power during its counts, and with several wavelengths, below that, the
#     map of count rate over wavelength and target power."""

#     def __init__(self, wavelengths, targets):
#         self.fig = plt.figure(figsize=(12, 7), constrained_layout=True)
#         grid = self.fig.add_gridspec(2, 2)
#         self.ax_counts = self.fig.add_subplot(grid[0, 0])
#         self.ax_power = self.fig.add_subplot(grid[1, 0],
#                                              sharex=self.ax_counts)
#         mapped = len(wavelengths) > 1
#         self.ax_result = self.fig.add_subplot(grid[0, 1] if mapped
#                                               else grid[:, 1])
#         self.ax_map = None
#         if mapped:
#             self._start_map(self.fig.add_subplot(grid[1, 1]), wavelengths,
#                             targets)
#         (self.counts_line,) = self.ax_counts.plot([], [], "-", lw=0.8)
#         (self.power_line,) = self.ax_power.plot([], [], "-", lw=0.8)
#         # the target, then the edges of its tolerance band
#         self.target_lines = [
#             self.ax_power.axhline(0, color="C1", lw=1, ls=ls, visible=False)
#             for ls in ("--", ":", ":")
#         ]
#         self.ax_counts.set_ylabel("count rate (kcps)")
#         self.ax_counts.tick_params(labelbottom=False)
#         self.ax_power.set_xlabel("time (s)")
#         self.ax_power.set_ylabel("power before the dichroic (mW)")
#         self._label_result()
#         self.title = ""
#         self.alive = True
#         self.fig.canvas.mpl_connect("key_press_event", self._on_key)
#         plt.show(block=False)

#     def start_window(self, title, target_w=None, tolerance=0.0):
#         """Clear the left panels for a new count (or the warm-up)."""
#         if not self.alive:
#             return
#         self.title = title
#         self.counts_line.set_data([], [])
#         self.power_line.set_data([], [])
#         self.ax_counts.set_title(title)
#         self.ax_power.set_title("")
#         for line, factor in zip(self.target_lines,
#                                 (1, 1 - tolerance, 1 + tolerance)):
#             if target_w is None:
#                 line.set_visible(False)
#             else:
#                 level = 1e3 * target_w * factor
#                 line.set_ydata([level, level])
#                 line.set_visible(True)
#         for ax in (self.ax_counts, self.ax_power):
#             ax.set_autoscale_on(True)  # a new window: follow its data
#         self._draw()

#     def show_window(self, counts, period_ns, readout_ns, meter_t, meter_w,
#                     ratio):
#         """Redraw the left panels: counts (None during the warm-up) and the
#         meter's readings so far."""
#         if not self.alive:
#             return
#         if counts is not None and counts.size:
#             rate = counts / (readout_ns * 1e-9) / 1e3
#             t = (np.arange(counts.size) + 1) * period_ns * 1e-9
#             self.counts_line.set_data(*_binned(t, rate))
#             self.ax_counts.set_title(f"{self.title}   {rate.mean():.4g} kcps "
#                                      "so far")
#         if meter_t:
#             t = np.asarray(meter_t)
#             power_mw = 1e3 * np.asarray(meter_w) / ratio
#             self.power_line.set_data(t, power_mw)
#             recent = power_mw[t > t[-1] - REFRESH_S]
#             self.ax_power.set_title(f"now {hwp._fmt_w(1e-3 * recent.mean())}")
#         for ax in (self.ax_counts, self.ax_power):
#             ax.relim(visible_only=True)
#             ax.autoscale_view()  # leaves alone axes the user zoomed or panned
#         self._draw()

#     def show_result(self, points):
#         """Redraw the right panel: count rate against power, point by
#         point, a colour for each wavelength; x marks a lock that didn't end
#         "ok"."""
#         if not self.alive:
#             return
#         ax = self.ax_result
#         ax.cla()
#         wavelengths = sorted({p["wavelength_nm"] for p in points})
#         for k, wavelength in enumerate(wavelengths):
#             here = [p for p in points if p["wavelength_nm"] == wavelength]
#             ok = [p for p in here if p["lock_status"] == "ok"]
#             off = [p for p in here if p["lock_status"] != "ok"]
#             for group, fmt, label in ((ok, "o", f"{wavelength:g} nm"),
#                                       (off, "x", f"{wavelength:g} nm, lock "
#                                                  "not ok")):
#                 if group:
#                     ax.errorbar([1e3 * p["power_w"] for p in group],
#                                 [p["count_rate_kcps"] for p in group],
#                                 xerr=[1e3 * p["power_std_w"] for p in group],
#                                 yerr=[p["count_rate_err_kcps"]
#                                       for p in group],
#                                 fmt=fmt, color=f"C{k % 10}", capsize=3,
#                                 label=label)
#         self._label_result()
#         if len(wavelengths) > 1 or any(p["lock_status"] != "ok"
#                                        for p in points):
#             ax.legend(fontsize=8)
#         if self.ax_map is not None:
#             self._show_map(points)
#         self._draw()

#     def _start_map(self, ax, wavelengths, targets):
#         """The empty map: a cell for each wavelength (x) and target power
#         (y), in increasing order along each, labelled with their values."""
#         self.ax_map = ax
#         n_w, n_t = len(wavelengths), len(targets)
#         # Points come wavelength by wavelength, every target at each, so the
#         # k-th point is target k % n_t at wavelength k // n_t. These give the
#         # column and row each one is drawn in, sorted by value.
#         by_w = np.argsort(wavelengths, kind="stable")
#         by_t = np.argsort(targets, kind="stable")
#         self.map_col = np.empty(n_w, int)
#         self.map_col[by_w] = np.arange(n_w)
#         self.map_row = np.empty(n_t, int)
#         self.map_row[by_t] = np.arange(n_t)
#         self.map_image = ax.imshow(np.full((n_t, n_w), np.nan),
#                                    origin="lower", aspect="auto",
#                                    interpolation="nearest", cmap="viridis")
#         self.fig.colorbar(self.map_image, ax=ax, label="count rate (kcps)")
#         (self.map_marks,) = ax.plot([], [], "x", color="r", ms=8, mew=2)
#         for axis, values, scale in ((ax.xaxis, np.asarray(wavelengths), 1),
#                                     (ax.yaxis, np.asarray(targets), 1e3)):
#             ticks = np.arange(0, values.size,
#                               max(1, int(np.ceil(values.size / 10))))
#             axis.set_ticks(ticks)
#             axis.set_ticklabels([f"{scale * v:g}"
#                                  for v in np.sort(values)[ticks]])
#         ax.set_xlabel("wavelength (nm)")
#         ax.set_ylabel("target power (mW)")
#         ax.set_title("count rate map")

#     def _show_map(self, points):
#         """Colour in the cells measured so far."""
#         n_t = self.map_row.size
#         cells = np.full((n_t, self.map_col.size), np.nan)
#         marks = []
#         for k, point in enumerate(points):
#             row, col = self.map_row[k % n_t], self.map_col[k // n_t]
#             cells[row, col] = point["count_rate_kcps"]
#             if point["lock_status"] != "ok":
#                 marks.append((col, row))
#         self.map_image.set_data(cells)
#         if np.isfinite(cells).any():
#             self.map_image.set_clim(np.nanmin(cells), np.nanmax(cells))
#         self.map_marks.set_data(*(np.transpose(marks) if marks
#                                   else ([], [])))

#     def _label_result(self):
#         self.ax_result.set_xlabel("power before the dichroic (mW)")
#         self.ax_result.set_ylabel("count rate (kcps)")
#         self.ax_result.set_title("count rate vs. power")

#     def _on_key(self, event):
#         # a: follow the data again, after a zoom or pan fixed the axes
#         if event.key == "a":
#             for ax in (self.ax_counts, self.ax_power, self.ax_result):
#                 ax.set_autoscale_on(True)

#     def _draw(self):
#         # Draw and let the window catch up, without plt.pause, which raises
#         # the window every time and so takes the focus off the console.
#         if not plt.fignum_exists(self.fig.number):
#             self.alive = False
#             print("  plot window closed -- still measuring")
#             return
#         self.fig.canvas.draw()
#         self.fig.canvas.flush_events()


# def _binned(x, y):
#     """x, y averaged in neighbouring groups down to at most MAX_PLOT_POINTS
#     points, for drawing."""
#     k = int(np.ceil(y.size / MAX_PLOT_POINTS))
#     if k <= 1:
#         return x, y
#     n = y.size // k * k
#     return (x[:n].reshape(-1, k).mean(axis=1),
#             y[:n].reshape(-1, k).mean(axis=1))








###### Motorized plate characterized at the last wavelength instead of the first one
# """
# tisapph_counts_vs_power

# The NV's count rate against Ti:sapph power, at a fixed wavelength. For each
# power in a list: set it with the half-wave plate lock of Tisapph_power_lock,
# then count for count_time_s the way confocal_stationary_count_Tisapph does,
# with the PM100D on the dichroic's leak reading the power all along. So each
# point is a count rate together with the power the NV got while it was
# counted.

# THE RUN
# -------
#   1. Tune the Ti:sapph to wavelength_nm, and the meter's correction to match.
#   2. Open the AOM and hold it open for aom_warmup_s, so it is at its working
#      temperature before anything is measured; tisapph_power_vs_time shows
#      how long that takes.
#   3. Calibrate the plate: one turn through 90 degrees, as in
#      Tisapph_power_lock.
#   4. For each target power, in the order given:
#        a. lock: turn the plate until the power between the PBS and the
#           dichroic is within `tolerance` of the target;
#        b. count for count_time_s, reading the meter alongside;
#        c. save, and plot the point.
# The usual safe-stop key ends the run early (during a count, the point keeps
# the counts so far), and the data is saved.

# THE AOM
# -------
# It stays on from the warm-up to the end of the run: held open by the pulse
# streamer while the plate turns, and driven by the readout sequence during
# the counts, which hands it straight back to the held-open state when the
# counts end. So it doesn't cool between a lock and its counts, and the power
# the lock sets is the power the counts get, as long as the readout sequence
# keeps the Ti:sapph on through its whole period, as a simple readout does. The
# power panel and the saved meter readings show whether it did. Nothing
# between points resets the whole cfm; only the start and the end of the run
# do.

# With aom_channels=None (a meter before the AOM) the AOM is closed while the
# plate turns and only the readout sequence opens it, so there is no warm-up,
# and the meter can't see the AOM.

# COUNTING
# --------
# As confocal_stationary_count_Tisapph without charge initialization or
# background subtraction: SEQUENCE with the imaging laser's readout from nv_sig
# or the config, read with read_counter_simple. Like it, this doesn't move the
# positioners or optimize, so put them on the NV first. A run of many points
# is long: list a power twice, e.g. first and last, to see whether the NV
# drifted out of focus meanwhile.

# The light reaches the NV through all of it, including the warm-up and the
# calibration turn, which passes through full transmission.

# PLOT
# ----
# Left: the count rate and the power during the count in progress (or the AOM
# warm-up), against the time since it started; the target and its tolerance
# band are dashed on the power. Right: each point's count rate against the
# power during its counts, with the power's scatter and the count rate's error
# as error bars; x marks a point whose lock didn't end "ok". The count-rate
# trace averages neighbouring readouts when there are more than
# MAX_PLOT_POINTS. Zoom and pan freely, and the axes stay where you put them;
# press a in the plot window to go back to following the data.

# DATA
# ----
# One file, rewritten after every point and at the end. power_w,
# count_rate_kcps and their errors hold one entry per point measured, for a
# quick plot; points holds everything about each: the lock's tries, the counts
# of every readout (period_ns apart), and the meter's readings during the
# counts. Powers are between the PBS and the dichroic, except meter_*, which
# are the meter's readings on the leak: divide by leak_ratio to convert.

# FROM THE CONTROL PANEL
# ----------------------
#     import Tisapph_counts_vs_power
#     Tisapph_counts_vs_power.main(
#         nv_sig, wavelength_nm=800.0,
#         target_powers_w=np.geomspace(0.5e-3, 10e-3, 8))  # 0.5 to 10 mW
# """

# import time
# import traceback

# import labrad
# import matplotlib.pyplot as plt
# import numpy as np

# import utils.kplotlib as kpl
# import utils.tool_belt as tb
# from utils import data_manager as dm
# from utils.constants import VirtualLaserKey

# # The power lock (HwpPowerLock, the leak calibration, the server names), from
# # Tisapph_power_lock.py, which has to sit next to this file.
# # try:  # imported as part of a package, e.g. from a control panel
# from majorroutines.calibration import Tisapph_power_lock as hwp
# # except ImportError:  # run, or imported, from this file's folder
# #     import Tisapph_power_lock as hwp

# # The readout sequence of confocal_stationary_count_Tisapph.
# SEQUENCE = "simple_readout_Tisapph.py"

# # Redraw, and check the safe-stop key, this often while counting or warming
# # up, in s, rather than at every pass: tb.safe_stop() may pause briefly to
# # let the key's handler run.
# REFRESH_S = 1.0

# # Print the power this often during the AOM warm-up, in s.
# WARMUP_PRINT_S = 30.0

# # The count rate's error: the scatter of the mean rates of this many equal
# # blocks of a point's counts, over sqrt(blocks). Unlike the scatter of single
# # readouts over sqrt(readouts), it takes in slow changes such as blinking or
# # drift.
# NUM_BLOCKS = 10

# # The power drift of a point compares this long at each end of its counts,
# # in s.
# DRIFT_WINDOW_S = 10.0

# # A count still short of its readouts after 1.5 x count_time_s plus this
# # long, in s, stops the run: the counter isn't getting the sequence's gates.
# COUNT_GRACE_S = 30.0

# # The count-rate trace draws at most this many points, averaging neighbouring
# # readouts; the data keeps every readout.
# MAX_PLOT_POINTS = 2000


# def main(
#     nv_sig,
#     wavelength_nm,
#     target_powers_w,
#     count_time_s=120,
#     aom_warmup_s=300,
#     tolerance=0.01,
#     readings_per_step=5,
#     average_count=20,
#     settle_s=1,
#     aom_channels=(hwp.TISAPPH_AOM_CHANNEL,),
#     min_power_w=10e-9,
#     leak_calibration=(hwp.LEAK_CAL_INPUT, hwp.LEAK_CAL_LEAK),
#     leak_smooth_nm=hwp.LEAK_SMOOTH_NM,
#     do_plot=True,
#     do_save=True,
# ):
#     """Count at each target power, with the plate lock setting the power.

#     Args:
#         nv_sig: as for confocal_stationary_count_Tisapph; sets the readout.
#         wavelength_nm: the Ti:sapph's wavelength, fixed for the run.
#         target_powers_w: the powers to count at, between the PBS and the
#             dichroic, in W, in the order to take them, e.g.
#             np.geomspace(0.5e-3, 10e-3, 8). A power listed twice is
#             measured twice.
#         count_time_s: how long to count at each power.
#         aom_warmup_s: how long to hold the AOM open before calibrating the
#             plate. Ignored with aom_channels=None.
#         tolerance: how close counts as there, as a fraction of the target.
#             Keep it above the power's scatter, or the lock chases noise.
#         readings_per_step: meter readings averaged at each angle the lock
#             tries.
#         average_count: samples the meter averages into each reading, about
#             3 ms each on the PM100D.
#         settle_s: wait after tuning the Ti:sapph.
#         aom_channels: pulse streamer digital channel(s) of the Ti:sapph AOM,
#             held open while the plate turns. None for a meter that sits
#             before the AOM.
#         min_power_w: the light check on the calibration turn: less than this
#             on the meter at full transmission stops the run.
#         leak_calibration, leak_smooth_nm: as in Tisapph_power_lock; None if
#             the meter reads the power directly, with no dichroic.

#     Returns the same dict that is saved.
#     """
#     targets = np.atleast_1d(np.asarray(target_powers_w, dtype=float)).ravel()
#     if targets.size == 0 or not np.all(targets > 0):
#         raise ValueError("target_powers_w must be one or more powers above 0, "
#                          "in W")
#     count_time_s = float(count_time_s)
#     if not count_time_s > 0:
#         raise ValueError("count_time_s must be positive")
#     wavelength_nm = float(wavelength_nm)
#     n_pts = int(targets.size)
#     aom = ([] if aom_channels is None
#            else np.atleast_1d(aom_channels).astype(int).tolist())
#     warmup_s = float(aom_warmup_s) if aom else 0.0
#     # The meter reads the dichroic's leak, a known fraction of the power
#     # before the dichroic, so the lock aims the meter at target * fraction.
#     # Raises now if the wavelength is outside the leak calibration.
#     if leak_calibration is None:
#         ratio, leak_record = 1.0, None
#     else:
#         ratio_at, leak_record = hwp.leak_ratio(*leak_calibration,
#                                                smooth_nm=leak_smooth_nm)
#         ratio = float(ratio_at(wavelength_nm))

#     tb.reset_cfm()
#     kpl.init_kplotlib()
#     tisapph = tb.get_server_tisapph()
#     pulsegen_server = tb.get_server_pulse_streamer()
#     counter_server = tb.get_server_counter()

#     # The readout of confocal_stationary_count_Tisapph, without charge
#     # initialization or background subtraction.
#     vld_img = tb.get_virtual_laser_dict(VirtualLaserKey.IMAGING)
#     readout_ns = int(nv_sig.pulse_durations.get(VirtualLaserKey.IMAGING,
#                                                 int(vld_img["duration"])))
#     readout_laser = vld_img["physical_name"]
#     tb.set_filter(nv_sig, VirtualLaserKey.IMAGING)
#     readout_power = tb.set_laser_power(nv_sig, VirtualLaserKey.IMAGING)
#     seq_args_string = tb.encode_seq_args(
#         [0, readout_ns, readout_laser, readout_power])
#     cxn = labrad.connect()

#     record = {"calibration": None, "warmup": None, "points": []}
#     settings = {
#         "wavelength_nm": wavelength_nm,
#         "meter_wavelength_nm": None,  # read back from the meter below
#         # the meter's reading per W between the PBS and the dichroic
#         "leak_ratio": ratio,
#         "count_time_s": count_time_s,
#         "readout_ns": readout_ns,
#         "period_ns": None,  # the sequence's, once loaded
#         "sequence": SEQUENCE,
#         "tolerance": float(tolerance),
#         "readings_per_step": int(readings_per_step),
#         "average_count": int(average_count),  # read back from the meter below
#         "aom_channels": aom,
#         "aom_warmup_s": warmup_s,
#         "min_power_w": float(min_power_w),
#         "nv_sig": str(nv_sig),
#     }
#     timestamp = dm.get_time_stamp()
#     out_path = dm.get_file_path(__file__, timestamp,
#                                 "tisapph-counts-vs-power")

#     print("=" * 68)
#     print(f"Ti:sapph COUNTS vs POWER   {wavelength_nm:.3f} nm, {n_pts} "
#           f"power{'s' if n_pts > 1 else ''}, {count_time_s:g} s of counts "
#           "each")
#     print("=" * 68)
#     print("targets   = " + ", ".join(hwp._fmt_w(p) for p in targets)
#           + " between the PBS and the dichroic")
#     if leak_record is None:
#         print("leak      = none: the meter reads that power directly")
#     else:
#         print(f"leak      = {100 * ratio:.3g} % of it on the meter at "
#               f"{wavelength_nm:.1f} nm")
#     print(f"lock      = tolerance {100 * tolerance:.3g} % of target, "
#           f"{readings_per_step} readings per try")
#     print(f"readout   = {readout_ns * 1e-6:g} ms windows, {SEQUENCE}")
#     if aom:
#         print(f"AOM       = channel(s) {aom}, on from a {warmup_s:g} s "
#               "warm-up to the end")
#     else:
#         print("AOM       = left to the readout sequence")
#     estimate_s = warmup_s + 30 + n_pts * (count_time_s + 20)  # ~20 s a lock
#     print(f"time      = about {estimate_s / 60:.0f} min")
#     if do_save:
#         print(f"saving to  {out_path}")
#     else:
#         print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

#     plot = None
#     stopped = False
#     t_run = time.perf_counter()
#     tb.init_safe_stop()
#     try:
#         pm = getattr(cxn, hwp.POWER_METER)
#         motor = getattr(cxn, hwp.MOTOR)

#         # 1. The wavelength, and the meter's correction to match.
#         tisapph.set_wavelength_nm(wavelength_nm)
#         settings["meter_wavelength_nm"] = float(
#             pm.set_wavelength(wavelength_nm))
#         settings["average_count"] = int(
#             pm.set_average_count(int(average_count)))
#         time.sleep(settle_s)
#         if do_plot:
#             plot = _SeriesPlot()
#         lock = hwp.HwpPowerLock(pm, motor, tolerance, readings_per_step)

#         # 2. The AOM on, and warm.
#         if aom:
#             # Digital channels high, no analog outputs, as in
#             # do_pulse_gen_constant.
#             pulsegen_server.constant(aom, [], [])
#             if warmup_s > 0:
#                 print(f"\nwarming the AOM up: {warmup_s:g} s with it open")
#                 record["warmup"], stopped = _watch_power(pm, warmup_s, ratio,
#                                                          plot)

#         # 3. The plate calibration.
#         if not stopped:
#             print("\ncalibrating the plate...")
#             record["calibration"] = lock.calibrate(min_power_w)
#             _warn_unreachable(targets, record["calibration"], ratio)

#         # 4. Each power: lock, then count.
#         for i, target in enumerate(targets):
#             if stopped or tb.safe_stop():
#                 stopped = True
#                 break
#             print(f"\n[{i + 1:>3d}/{n_pts}] target {hwp._fmt_w(target)}")
#             result = lock.set_power(target * ratio)
#             print(f"  lock    {result['status']} after {result['moves']} "
#                   f"moves: plate at {result['angle_deg']:.2f} deg, "
#                   f"{hwp._fmt_w(result['power_w'] / ratio)}")

#             if plot is not None:
#                 plot.start_window(f"{i + 1}/{n_pts}: target "
#                                   f"{hwp._fmt_w(target)}", target, tolerance)
#             start_s = time.perf_counter() - t_run
#             window = _count(pulsegen_server, counter_server, pm,
#                             seq_args_string, count_time_s, aom, readout_ns,
#                             ratio, plot)
#             settings["period_ns"] = window["period_ns"]
#             point = _point(target, result, window, ratio, readout_ns, start_s)
#             record["points"].append(point)
#             _print_point(point)
#             if plot is not None:
#                 plot.show_result(record["points"])
#             if do_save:
#                 _save(_package(timestamp, targets, record, settings,
#                                leak_record, time.perf_counter() - t_run),
#                       out_path)
#             stopped = window["stopped"]
#         if stopped:
#             print("\n[STOPPED] user interrupt")

#     except KeyboardInterrupt:
#         print("\ninterrupted -- saving what we have")
#     finally:
#         try:
#             pulsegen_server.reset()  # closes the AOM, stops the sequence
#         except Exception:
#             print(traceback.format_exc())
#         try:
#             tb.reset_cfm()  # stops the counter too
#         except Exception:
#             print(traceback.format_exc())
#         tb.reset_safe_stop()
#         cxn.disconnect()
#         raw = _package(timestamp, targets, record, settings, leak_record,
#                        time.perf_counter() - t_run)
#         points = record["points"]
#         if points:
#             _print_table(points)
#         if do_save and (points or record["calibration"]):
#             fig = plot.fig if plot is not None and plot.alive else None
#             _save(raw, out_path, fig)
#             print(f"Saved {len(points)}/{n_pts} points to {out_path}")

#     return raw


# def _watch_power(pm, duration_s, ratio, plot):
#     """Read the meter for duration_s, printing the power now and then: the
#     AOM's warm-up. Returns the readings with their times, and whether the
#     safe-stop key cut it short."""
#     if plot is not None:
#         plot.start_window("AOM warm-up")
#     times, readings = [], []
#     stopped = False
#     t0 = time.perf_counter()
#     next_refresh, next_print = REFRESH_S, WARMUP_PRINT_S
#     while time.perf_counter() - t0 < duration_s:
#         start = time.perf_counter()
#         readings.append(float(pm.get_power()))
#         stop = time.perf_counter()
#         times.append(0.5 * (start + stop) - t0)
#         t = stop - t0
#         if t >= next_refresh:
#             next_refresh = t + REFRESH_S
#             if tb.safe_stop():
#                 stopped = True
#                 break
#             if plot is not None:
#                 plot.show_window(None, None, None, times, readings, ratio)
#         if t >= next_print:
#             next_print = t + WARMUP_PRINT_S
#             recent = np.asarray(readings)[np.asarray(times)
#                                           > t - WARMUP_PRINT_S]
#             print(f"  {t:5.0f} s   {hwp._fmt_w(recent.mean() / ratio)}")
#     return {"time_s": times, "meter_power_w": readings}, stopped


# def _count(pulsegen_server, counter_server, pm, seq_args_string,
#            count_time_s, aom, readout_ns, ratio, plot):
#     """One stationary count of count_time_s, the readout sequence driving the
#     AOM, with the meter read alongside. Returns the counts of each readout,
#     the meter's readings with their times from the start of the count, the
#     sequence's period, and whether the safe-stop key cut it short."""
#     period_ns = float(pulsegen_server.stream_load(SEQUENCE,
#                                                   seq_args_string)[0])
#     num_readouts = max(1, int(round(count_time_s / (period_ns * 1e-9))))
#     chunks, collected = [], 0
#     meter_t, meter_w = [], []
#     stopped = False
#     give_up_s = 1.5 * count_time_s + COUNT_GRACE_S

#     counter_server.start_tag_stream()
#     pulsegen_server.stream_start(-1)  # runs until stopped
#     t0 = time.perf_counter()
#     next_refresh = REFRESH_S
#     while collected < num_readouts:
#         new = np.asarray(counter_server.read_counter_simple(),
#                          dtype=np.int64).ravel()
#         if new.size:
#             chunks.append(new)
#             collected += new.size
#         start = time.perf_counter()
#         meter_w.append(float(pm.get_power()))
#         stop = time.perf_counter()
#         meter_t.append(0.5 * (start + stop) - t0)
#         t = stop - t0
#         if t >= next_refresh:
#             next_refresh = t + REFRESH_S
#             if tb.safe_stop():
#                 stopped = True
#                 break
#             if plot is not None:
#                 plot.show_window(_join(chunks), period_ns, readout_ns,
#                                  meter_t, meter_w, ratio)
#         if t > give_up_s:
#             raise RuntimeError(
#                 f"Only {collected} of {num_readouts} readouts came back from "
#                 f"the counter in {t:.0f} s: is it getting the pulse "
#                 "streamer's gates?"
#             )

#     _stop_tag_stream(counter_server)
#     # Straight back to holding the AOM open for the next lock, so it never
#     # goes off (the sequence kept it on till now). With the meter before the
#     # AOM, stop the sequence instead, as there is nothing to hold.
#     if aom:
#         pulsegen_server.constant(aom, [], [])
#     else:
#         pulsegen_server.reset()
#     counts = _join(chunks)[:num_readouts]
#     if plot is not None:
#         plot.show_window(counts, period_ns, readout_ns, meter_t, meter_w,
#                          ratio)
#     return {
#         "counts": counts,
#         "period_ns": period_ns,
#         "meter_time_s": meter_t,
#         "meter_power_w": meter_w,
#         "complete": counts.size == num_readouts,
#         "stopped": stopped,
#     }


# def _stop_tag_stream(counter_server):
#     """Stop the counter's tag stream, or reset the counter if its server
#     has no stop_tag_stream setting."""
#     try:
#         stop = counter_server.stop_tag_stream
#     except AttributeError:
#         stop = counter_server.reset
#     stop()


# def _join(chunks):
#     return (np.concatenate(chunks) if chunks
#             else np.zeros(0, dtype=np.int64))


# def _point(target_w, result, window, ratio, readout_ns, start_s):
#     """Everything about one point, as saved."""
#     counts = window["counts"]
#     rate = counts / (readout_ns * 1e-9) / 1e3  # kcps, readout by readout
#     n_blocks = min(NUM_BLOCKS, rate.size)
#     blocks = (np.array([b.mean() for b in np.array_split(rate, n_blocks)])
#               if n_blocks else np.zeros(0))
#     error = (blocks.std(ddof=1) / np.sqrt(n_blocks) if n_blocks >= 2
#              else np.nan)

#     t = np.asarray(window["meter_time_s"])
#     power = np.asarray(window["meter_power_w"]) / ratio
#     drift = np.nan
#     if t.size and t[-1] >= 2 * DRIFT_WINDOW_S:  # windows that don't overlap
#         drift = (power[t > t[-1] - DRIFT_WINDOW_S].mean()
#                  / power[t < DRIFT_WINDOW_S].mean() - 1)
#     return {
#         "target_power_w": float(target_w),
#         "lock_status": result["status"],
#         "lock_moves": int(result["moves"]),
#         "plate_angle_deg": float(result["angle_deg"]),
#         "lock_power_w": float(result["power_w"]) / ratio,
#         # every angle the lock tried, with the meter's reading there
#         "lock_tries": {"angle_deg": list(result["angles_deg"]),
#                        "meter_power_w": list(result["powers_w"])},
#         # when the counts started, in s from the start of the run
#         "start_s": float(start_s),
#         "count_time_s": float(counts.size * window["period_ns"] * 1e-9),
#         "complete": bool(window["complete"]),
#         # the counts of each readout, period_ns apart
#         "counts": counts.tolist(),
#         "count_rate_kcps": float(rate.mean()) if rate.size else np.nan,
#         "count_rate_err_kcps": float(error),
#         "block_rates_kcps": blocks.tolist(),
#         # the meter on the leak during the counts, in s from their start
#         "meter_time_s": list(window["meter_time_s"]),
#         "meter_power_w": list(window["meter_power_w"]),
#         "power_w": float(power.mean()),
#         "power_std_w": (float(power.std(ddof=1)) if power.size > 1
#                         else np.nan),
#         # the power over the last DRIFT_WINDOW_S of the counts, against the
#         # first, minus 1
#         "power_drift": float(drift),
#     }


# def _print_point(point):
#     note = "" if point["complete"] else "   (cut short)"
#     print(f"  counts  {point['count_time_s']:.0f} s: "
#           f"{point['count_rate_kcps']:.4g} kcps +/- "
#           f"{point['count_rate_err_kcps']:.2g}{note}")
#     spread = 100 * point["power_std_w"] / point["power_w"]
#     line = (f"  power   {hwp._fmt_w(point['power_w'])} during the counts, "
#             f"+/- {spread:.2f} %")
#     if np.isfinite(point["power_drift"]):
#         line += (f", {100 * point['power_drift']:+.2f} % from the first "
#                  f"{DRIFT_WINDOW_S:g} s to the last")
#     print(line)


# def _print_table(points):
#     print(f"\n{'target':>12s} {'power during counts':>24s} "
#           f"{'count rate (kcps)':>22s}   lock")
#     for p in points:
#         spread = 100 * p["power_std_w"] / p["power_w"]
#         note = "" if p["complete"] else "  (cut short)"
#         print(f"{hwp._fmt_w(p['target_power_w']):>12s} "
#               f"{hwp._fmt_w(p['power_w']):>13s} +/- {spread:4.2f} % "
#               f"{p['count_rate_kcps']:>12.4g} +/- "
#               f"{p['count_rate_err_kcps']:<7.2g}  {p['lock_status']}{note}")


# def _warn_unreachable(targets, fit, ratio):
#     """Say which targets the plate can't reach, from its calibration."""
#     full = fit["full_power_w"] / ratio
#     lowest = fit["minimum_power_w"] / ratio
#     for target in np.unique(targets):
#         if target > full:
#             print(f"  [warning] {hwp._fmt_w(target)} is above what full "
#                   f"transmission gives, {hwp._fmt_w(full)}: that point will "
#                   "be counted at full transmission")
#         elif target < lowest:
#             print(f"  [warning] {hwp._fmt_w(target)} is below what the PBS "
#                   f"still passes at the minimum, {hwp._fmt_w(lowest)}")


# def _package(timestamp, targets, record, settings, leak_record, elapsed_s):
#     """One flat dict with everything needed to re-analyse offline."""
#     points = record["points"]
#     return {
#         "timestamp": timestamp,
#         "routine": "tisapph_counts_vs_power",
#         "power_meter": hwp.POWER_METER,
#         "motor": hwp.MOTOR,
#         # every power asked for, in order
#         "target_power_w": targets.tolist(),
#         "points_completed": len(points),
#         # one entry per point measured, between the PBS and the dichroic
#         "power_w": [p["power_w"] for p in points],
#         "power_std_w": [p["power_std_w"] for p in points],
#         "count_rate_kcps": [p["count_rate_kcps"] for p in points],
#         "count_rate_err_kcps": [p["count_rate_err_kcps"] for p in points],
#         "lock_status": [p["lock_status"] for p in points],
#         # everything about each point: the lock, the counts, the meter
#         "points": points,
#         # the plate calibration turn: its readings and the fitted curve
#         "calibration": record["calibration"],
#         # the meter during the AOM warm-up, in s from its start
#         "warmup": record["warmup"],
#         # the leak calibration used: its runs and ratio, bare and smoothed
#         "leak_calibration": leak_record,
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


# class _SeriesPlot:
#     """Left: the count rate and the power during the count in progress, or
#     the AOM warm-up, against time. Right: each point's count rate against the
#     power during its counts."""

#     def __init__(self):
#         self.fig = plt.figure(figsize=(12, 7), constrained_layout=True)
#         grid = self.fig.add_gridspec(2, 2)
#         self.ax_counts = self.fig.add_subplot(grid[0, 0])
#         self.ax_power = self.fig.add_subplot(grid[1, 0],
#                                              sharex=self.ax_counts)
#         self.ax_result = self.fig.add_subplot(grid[:, 1])
#         (self.counts_line,) = self.ax_counts.plot([], [], "-", lw=0.8)
#         (self.power_line,) = self.ax_power.plot([], [], "-", lw=0.8)
#         # the target, then the edges of its tolerance band
#         self.target_lines = [
#             self.ax_power.axhline(0, color="C1", lw=1, ls=ls, visible=False)
#             for ls in ("--", ":", ":")
#         ]
#         self.ax_counts.set_ylabel("count rate (kcps)")
#         self.ax_counts.tick_params(labelbottom=False)
#         self.ax_power.set_xlabel("time (s)")
#         self.ax_power.set_ylabel("power before the dichroic (mW)")
#         self._label_result()
#         self.title = ""
#         self.alive = True
#         self.fig.canvas.mpl_connect("key_press_event", self._on_key)
#         plt.show(block=False)

#     def start_window(self, title, target_w=None, tolerance=0.0):
#         """Clear the left panels for a new count (or the warm-up)."""
#         if not self.alive:
#             return
#         self.title = title
#         self.counts_line.set_data([], [])
#         self.power_line.set_data([], [])
#         self.ax_counts.set_title(title)
#         self.ax_power.set_title("")
#         for line, factor in zip(self.target_lines,
#                                 (1, 1 - tolerance, 1 + tolerance)):
#             if target_w is None:
#                 line.set_visible(False)
#             else:
#                 level = 1e3 * target_w * factor
#                 line.set_ydata([level, level])
#                 line.set_visible(True)
#         for ax in (self.ax_counts, self.ax_power):
#             ax.set_autoscale_on(True)  # a new window: follow its data
#         self._draw()

#     def show_window(self, counts, period_ns, readout_ns, meter_t, meter_w,
#                     ratio):
#         """Redraw the left panels: counts (None during the warm-up) and the
#         meter's readings so far."""
#         if not self.alive:
#             return
#         if counts is not None and counts.size:
#             rate = counts / (readout_ns * 1e-9) / 1e3
#             t = (np.arange(counts.size) + 1) * period_ns * 1e-9
#             self.counts_line.set_data(*_binned(t, rate))
#             self.ax_counts.set_title(f"{self.title}   {rate.mean():.4g} kcps "
#                                      "so far")
#         if meter_t:
#             t = np.asarray(meter_t)
#             power_mw = 1e3 * np.asarray(meter_w) / ratio
#             self.power_line.set_data(t, power_mw)
#             recent = power_mw[t > t[-1] - REFRESH_S]
#             self.ax_power.set_title(f"now {hwp._fmt_w(1e-3 * recent.mean())}")
#         for ax in (self.ax_counts, self.ax_power):
#             ax.relim(visible_only=True)
#             ax.autoscale_view()  # leaves alone axes the user zoomed or panned
#         self._draw()

#     def show_result(self, points):
#         """Redraw the right panel: count rate against power, point by
#         point."""
#         if not self.alive:
#             return
#         ax = self.ax_result
#         ax.cla()
#         ok = [p for p in points if p["lock_status"] == "ok"]
#         off = [p for p in points if p["lock_status"] != "ok"]
#         for group, fmt, label in ((ok, "o", "lock ok"),
#                                   (off, "x", "lock not ok")):
#             if group:
#                 ax.errorbar([1e3 * p["power_w"] for p in group],
#                             [p["count_rate_kcps"] for p in group],
#                             xerr=[1e3 * p["power_std_w"] for p in group],
#                             yerr=[p["count_rate_err_kcps"] for p in group],
#                             fmt=fmt, capsize=3, label=label)
#         self._label_result()
#         if off:
#             ax.legend()
#         self._draw()

#     def _label_result(self):
#         self.ax_result.set_xlabel("power before the dichroic (mW)")
#         self.ax_result.set_ylabel("count rate (kcps)")
#         self.ax_result.set_title("count rate vs. power")

#     def _on_key(self, event):
#         # a: follow the data again, after a zoom or pan fixed the axes
#         if event.key == "a":
#             for ax in (self.ax_counts, self.ax_power, self.ax_result):
#                 ax.set_autoscale_on(True)

#     def _draw(self):
#         # Draw and let the window catch up, without plt.pause, which raises
#         # the window every time and so takes the focus off the console.
#         if not plt.fignum_exists(self.fig.number):
#             self.alive = False
#             print("  plot window closed -- still measuring")
#             return
#         self.fig.canvas.draw()
#         self.fig.canvas.flush_events()


# def _binned(x, y):
#     """x, y averaged in neighbouring groups down to at most MAX_PLOT_POINTS
#     points, for drawing."""
#     k = int(np.ceil(y.size / MAX_PLOT_POINTS))
#     if k <= 1:
#         return x, y
#     n = y.size // k * k
#     return (x[:n].reshape(-1, k).mean(axis=1),
#             y[:n].reshape(-1, k).mean(axis=1))






# ### With wavelength changing capability added in
# """
# tisapph_counts_vs_power

# The NV's count rate against Ti:sapph power, at one wavelength or at each of
# a list of them (a map over wavelength and power). For each power in a list:
# set it with the half-wave plate lock of Tisapph_power_lock, then count for
# count_time_s the way confocal_stationary_count_Tisapph does, with the PM100D
# on the dichroic's leak reading the power just before and just after (or all
# through it, with METER_DURING_COUNTS on). So each point is a count rate
# together with the power the NV got while it was counted.

# THE RUN
# -------
# First, at the LAST wavelength in wavelength_nm:
#   a. Tune the Ti:sapph to it, and the meter's correction to match.
#   b. Open the AOM and hold it open for aom_warmup_s, so it is at its working
#      temperature before anything is measured; tisapph_power_vs_time shows
#      how long that takes.
#   c. Calibrate the plate, one turn through 90 degrees, as in
#      Tisapph_power_lock. The turn passes through full transmission, so the
#      SPCM sees the Ti:sapph's full power there: list the wavelength with the
#      least power last.
# Then for each wavelength in wavelength_nm, in the order given:
#   1. Turn the plate to its minimum, tune the Ti:sapph to the wavelength, and
#      the meter's correction to match.
#   2. Relearn the plate's curve there with a small step up from the minimum
#      (see below).
#   3. For each target power, in the order given:
#        a. lock: turn the plate until the power between the PBS and the
#           dichroic is within `tolerance` of the target;
#        b. count for count_time_s, reading the meter alongside;
#        c. save, and plot the point.
# The usual safe-stop key ends the run early (during a count, the point keeps
# the counts so far), and the data is saved.

# THE AOM
# -------
# It stays on from the warm-up to the end of the run: held open by the pulse
# streamer while the plate turns, and driven by the readout sequence during
# the counts, which hands it straight back to the held-open state when the
# counts end. So it doesn't cool between a lock and its counts, and the power
# the lock sets is the power the counts get, as long as the readout sequence
# keeps the Ti:sapph on through its whole period, as a simple readout does. The
# power panel and the saved meter readings show whether it did. Nothing
# between points resets the whole cfm; only the start and the end of the run
# do.

# EACH WAVELENGTH
# ---------------
# The plate is never turned through full transmission after the
# calibration. Before the Ti:sapph is tuned away, the plate turns to its
# minimum (the lock aimed at zero power, which only turns it toward less), so
# a wavelength with more power starts there rather than at the last angle.
# After tuning, the plate takes one small fixed step up from the minimum, to
# FIRST_STEP_U, about 5 % of the way to full transmission, and the readings
# at the minimum and after the step give the lock its curve at the new
# wavelength before it aims at any target, so its moves land where it aims.
# Targets out of the plate's reach show up in the lock's status (above_max,
# below_min) rather than in a warning beforehand.

# With aom_channels=None (a meter before the AOM) the AOM is closed while the
# plate turns and only the readout sequence opens it, so there is no warm-up,
# and the meter can't see the AOM.

# COUNTING
# --------
# As confocal_stationary_count_Tisapph without charge initialization or
# background subtraction: SEQUENCE with the imaging laser's readout from nv_sig
# or the config, read with read_counter_simple. Like it, this doesn't move the
# positioners or optimize, so put them on the NV first. A run of many points
# is long: list a power twice, e.g. first and last, to see whether the NV
# drifted out of focus meanwhile.

# The light reaches the NV through all of it, including the warm-up and the
# calibration turn at the last wavelength, which passes through full
# transmission.

# PLOT
# ----
# Left: the count rate and the power during the count in progress (or the AOM
# warm-up), against the time since it started; the target and its tolerance
# band are dashed on the power. Right: each point's count rate against the
# power during its counts, with the power's scatter and the count rate's error
# as error bars; x marks a point whose lock didn't end "ok". With more than
# one wavelength, the right side splits: the curves on top, and below them a
# map of the grid, a cell for each wavelength and target power coloured by its
# count rate, filling in as the points come (an x again marks a lock that
# didn't end "ok", whose power differs from the target). The count-rate
# trace averages neighbouring readouts when there are more than
# MAX_PLOT_POINTS. Zoom and pan freely, and the axes stay where you put them;
# press a in the plot window to go back to following the data.

# DATA
# ----
# One file, rewritten after every point and at the end. power_w,
# count_rate_kcps and their errors hold one entry per point measured, for a
# quick plot; points holds everything about each: the lock's tries, the counts
# of every readout (period_ns apart), and the meter's readings around the
# counts (or during them), with times from the start of the counts, negative
# before it. wavelength_nm gives each point's wavelength. Powers are between the
# PBS and the dichroic, except meter_*, which are the meter's readings on the
# leak: divide by the point's leak_ratio to convert.

# FROM THE CONTROL PANEL
# ----------------------
# With this file imported as tisapph_counts_power:
#     tisapph_counts_power.main(
#         nv_sig, wavelength_nm=800.0,
#         target_powers_w=np.geomspace(0.5e-3, 10e-3, 8))  # 0.5 to 10 mW
# or a map, every power at each wavelength:
#     tisapph_counts_power.main(
#         nv_sig, wavelength_nm=[720, 740, 760],
#         target_powers_w=np.linspace(2.5e-3, 10e-3, 10))
# """

# import time
# import traceback

# import labrad
# import matplotlib.pyplot as plt
# import numpy as np

# import utils.kplotlib as kpl
# import utils.tool_belt as tb
# from utils import data_manager as dm
# from utils.constants import VirtualLaserKey
# from majorroutines.calibration import Tisapph_power_lock as hwp

# # The readout sequence of confocal_stationary_count_Tisapph.
# SEQUENCE = "simple_readout_Tisapph.py"

# # Redraw, and check the safe-stop key, this often while counting or warming
# # up, in s, rather than at every pass: tb.safe_stop() may pause briefly to
# # let the key's handler run.
# REFRESH_S = 1.0

# # Print the power this often during the AOM warm-up, in s.
# WARMUP_PRINT_S = 30.0

# # The count rate's error: the scatter of the mean rates of this many equal
# # blocks of a point's counts, over sqrt(blocks). Unlike the scatter of single
# # readouts over sqrt(readouts), it takes in slow changes such as blinking or
# # drift.
# NUM_BLOCKS = 10

# # At each wavelength, the plate steps up from its minimum to
# # this u = cos(4 (theta - theta_max)) of the lock's curve, about 5 % of the
# # way to full transmission, so that two readings give the lock its curve
# # there. Closer to -1 keeps the step smaller.
# FIRST_STEP_U = -0.9

# # The PM100D's USB link glitches now and then ("A USB control transfer
# # stalled", "I/O error"), and a long run reads the meter many thousands of
# # times. The power meter server reconnects after a failed reading; if the
# # meter can't be reopened yet (USB still resetting), the reading is retried
# # this many times, this many seconds apart, before the run stops.
# METER_RETRIES = 5
# METER_RETRY_WAIT_S = 2.0

# # When the meter is read in a row (around or during the counts, and during
# # the AOM warm-up), it's read once every this many s: 5 a second. A reading
# # takes about 60 ms, so reading back to back would keep one in progress
# # nearly all the time, and almost any glitch on the USB link would land on
# # it. The lock's readings aren't paced.
# METER_EVERY_S = 0.2

# # Whether to read the meter all through each count. Off, it's read only just
# # before and just after, METER_BURST readings each, while the Time Tagger
# # isn't streaming counts: with the meter on the same USB hub, that stream is
# # what stalls the meter's readings. Each point's power is then the mean of
# # those readings, and its drift after against before. Turn it on once the
# # meter and the Time Tagger have separate USB controllers.
# METER_DURING_COUNTS = False
# METER_BURST = 10

# # The power drift of a point compares this long at each end of its counts,
# # in s.
# DRIFT_WINDOW_S = 10.0

# # A count still short of its readouts after 1.5 x count_time_s plus this
# # long, in s, stops the run: the counter isn't getting the sequence's gates.
# COUNT_GRACE_S = 30.0

# # The count-rate trace draws at most this many points, averaging neighbouring
# # readouts; the data keeps every readout.
# MAX_PLOT_POINTS = 2000


# def main(
#     nv_sig,
#     wavelength_nm,
#     target_powers_w,
#     count_time_s=120,
#     aom_warmup_s=300,
#     tolerance=0.01,
#     readings_per_step=5,
#     average_count=20,
#     settle_s=20,
#     aom_channels=(hwp.TISAPPH_AOM_CHANNEL,),
#     min_power_w=500e-9,
#     leak_calibration=(hwp.LEAK_CAL_INPUT, hwp.LEAK_CAL_LEAK),
#     leak_smooth_nm=hwp.LEAK_SMOOTH_NM,
#     do_plot=True,
#     do_save=True,
# ):
#     """Count at each target power, with the plate lock setting the power.

#     Args:
#         nv_sig: as for confocal_stationary_count_Tisapph; sets the readout.
#         wavelength_nm: the Ti:sapph's wavelength, or a list of them, each
#             measured at every target power in turn.
#         target_powers_w: the powers to count at, between the PBS and the
#             dichroic, in W, in the order to take them, e.g.
#             np.geomspace(0.5e-3, 10e-3, 8). A power listed twice is
#             measured twice.
#         count_time_s: how long to count at each power.
#         aom_warmup_s: how long to hold the AOM open before calibrating the
#             plate. Ignored with aom_channels=None.
#         tolerance: how close counts as there, as a fraction of the target.
#             Keep it above the power's scatter, or the lock chases noise.
#         readings_per_step: meter readings averaged at each angle the lock
#             tries.
#         average_count: samples the meter averages into each reading, about
#             3 ms each on the PM100D.
#         settle_s: wait after tuning the Ti:sapph.
#         aom_channels: pulse streamer digital channel(s) of the Ti:sapph AOM,
#             held open while the plate turns. None for a meter that sits
#             before the AOM.
#         min_power_w: the light check on the calibration turn: less than this
#             on the meter at full transmission stops the run.
#         leak_calibration, leak_smooth_nm: as in Tisapph_power_lock; None if
#             the meter reads the power directly, with no dichroic.

#     Returns the same dict that is saved.
#     """
#     targets = np.atleast_1d(np.asarray(target_powers_w, dtype=float)).ravel()
#     if targets.size == 0 or not np.all(targets > 0):
#         raise ValueError("target_powers_w must be one or more powers above 0, "
#                          "in W")
#     count_time_s = float(count_time_s)
#     if not count_time_s > 0:
#         raise ValueError("count_time_s must be positive")
#     wavelengths = np.atleast_1d(np.asarray(wavelength_nm, dtype=float)).ravel()
#     n_pts = int(targets.size * wavelengths.size)  # every power at each
#     aom = ([] if aom_channels is None
#            else np.atleast_1d(aom_channels).astype(int).tolist())
#     warmup_s = float(aom_warmup_s) if aom else 0.0
#     # The meter reads the dichroic's leak, a known fraction of the power
#     # before the dichroic, so the lock aims the meter at target * fraction.
#     # Raises now if a wavelength is outside the leak calibration.
#     if leak_calibration is None:
#         ratios, leak_record = np.ones(wavelengths.size), None
#     else:
#         ratio_at, leak_record = hwp.leak_ratio(*leak_calibration,
#                                                smooth_nm=leak_smooth_nm)
#         ratios = np.atleast_1d(ratio_at(wavelengths)).astype(float)

#     tb.reset_cfm()
#     kpl.init_kplotlib()
#     tisapph = tb.get_server_tisapph()
#     pulsegen_server = tb.get_server_pulse_streamer()
#     counter_server = tb.get_server_counter()

#     # The readout of confocal_stationary_count_Tisapph, without charge
#     # initialization or background subtraction.
#     vld_img = tb.get_virtual_laser_dict(VirtualLaserKey.IMAGING)
#     readout_ns = int(nv_sig.pulse_durations.get(VirtualLaserKey.IMAGING,
#                                                 int(vld_img["duration"])))
#     readout_laser = vld_img["physical_name"]
#     tb.set_filter(nv_sig, VirtualLaserKey.IMAGING)
#     readout_power = tb.set_laser_power(nv_sig, VirtualLaserKey.IMAGING)
#     seq_args_string = tb.encode_seq_args(
#         [0, readout_ns, readout_laser, readout_power])
#     cxn = labrad.connect()

#     record = {"calibrations": [], "warmup": None, "points": []}
#     settings = {
#         "wavelengths_nm": wavelengths.tolist(),
#         "meter_wavelengths_nm": [],  # read back from the meter below
#         # at each wavelength, the meter's reading per W between the PBS and
#         # the dichroic
#         "leak_ratios": ratios.tolist(),
#         "count_time_s": count_time_s,
#         "readout_ns": readout_ns,
#         "period_ns": None,  # the sequence's, once loaded
#         "sequence": SEQUENCE,
#         "tolerance": float(tolerance),
#         "readings_per_step": int(readings_per_step),
#         "average_count": int(average_count),  # read back from the meter below
#         "aom_channels": aom,
#         "aom_warmup_s": warmup_s,
#         "min_power_w": float(min_power_w),
#         "nv_sig": str(nv_sig),
#     }
#     timestamp = dm.get_time_stamp()
#     out_path = dm.get_file_path(__file__, timestamp,
#                                 "tisapph-counts-vs-power")

#     print("=" * 68)
#     print(f"Ti:sapph COUNTS vs POWER   {wavelengths.size} wavelength"
#           f"{'s' * (wavelengths.size > 1)} x {targets.size} power"
#           f"{'s' * (targets.size > 1)}, {count_time_s:g} s of counts each")
#     print("=" * 68)
#     print("wavelength= " + ", ".join(f"{w:g}" for w in wavelengths) + " nm")
#     print("targets   = " + ", ".join(hwp._fmt_w(p) for p in targets)
#           + " between the PBS and the dichroic")
#     if leak_record is None:
#         print("leak      = none: the meter reads that power directly")
#     else:
#         print(f"leak      = {100 * ratios.min():.3g} to "
#               f"{100 * ratios.max():.3g} % of it on the meter")
#     print(f"lock      = tolerance {100 * tolerance:.3g} % of target, "
#           f"{readings_per_step} readings per try")
#     print(f"readout   = {readout_ns * 1e-6:g} ms windows, {SEQUENCE}")
#     if aom:
#         print(f"AOM       = channel(s) {aom}, on from a {warmup_s:g} s "
#               "warm-up to the end")
#     else:
#         print("AOM       = left to the readout sequence")
#     estimate_s = (warmup_s + 30 + (wavelengths.size + 1) * (10 + settle_s)
#                   + n_pts * (count_time_s + 20))  # ~20 s a lock
#     print(f"time      = about {estimate_s / 60:.0f} min")
#     if do_save:
#         print(f"saving to  {out_path}")
#     else:
#         print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

#     plot = pm = None
#     stopped = False
#     t_run = time.perf_counter()
#     tb.init_safe_stop()
#     try:
#         pm = _RetryingMeter(getattr(cxn, hwp.POWER_METER))
#         motor = getattr(cxn, hwp.MOTOR)

#         settings["average_count"] = int(
#             pm.set_average_count(int(average_count)))
#         if do_plot:
#             plot = _SeriesPlot(wavelengths, targets)
#         lock = hwp.HwpPowerLock(pm, motor, tolerance, readings_per_step)

#         # Before the sweep, at the LAST wavelength: the AOM on and warm, then
#         # the plate calibration, the full turn. The AOM stays on from then on,
#         # through every change of wavelength.
#         cal_nm, cal_ratio = float(wavelengths[-1]), float(ratios[-1])
#         print(f"\n----- {cal_nm:g} nm: plate calibration -----")
#         tisapph.set_wavelength_nm(cal_nm)
#         cal_meter_nm = float(pm.set_wavelength(cal_nm))
#         time.sleep(settle_s)
#         if aom:
#             # Digital channels high, no analog outputs, as in
#             # do_pulse_gen_constant.
#             pulsegen_server.constant(aom, [], [])
#             if warmup_s > 0:
#                 print(f"\nwarming the AOM up: {warmup_s:g} s with it open")
#                 record["warmup"], stopped = _watch_power(pm, warmup_s,
#                                                          cal_ratio, plot)
#         if not stopped:
#             print("\ncalibrating the plate...")
#             fit = lock.calibrate(min_power_w)
#             record["calibrations"].append(
#                 {"wavelength_nm": cal_nm, "meter_wavelength_nm": cal_meter_nm,
#                  "leak_ratio": cal_ratio, **fit})
#             _warn_unreachable(targets, fit, cal_ratio)

#         for j, (wavelength, ratio) in enumerate(zip(wavelengths, ratios)):
#             if stopped:
#                 break
#             # Before tuning away, the plate to its minimum: aiming at zero
#             # power only ever turns it toward less. Every wavelength now,
#             # the first included, since the calibration ended elsewhere.
#             lock.set_power(0.0)

#             # 1. The wavelength, and the meter's correction to match.
#             print(f"\n----- {wavelength:g} nm -----")
#             tisapph.set_wavelength_nm(float(wavelength))
#             settings["meter_wavelengths_nm"].append(
#                 float(pm.set_wavelength(float(wavelength))))
#             time.sleep(settle_s)

#             # 2. The curve here, from a reading at the minimum and one a
#             # small step up, with the lock's own helpers, as set_power
#             # does. If they don't rise, the lock keeps its last curve.
#             low = (lock._u(lock.angle), lock._read())
#             lock._move(lock._angle(FIRST_STEP_U))
#             step = (lock._u(lock.angle), lock._read())
#             line = hwp._line_through(low, step)
#             if line is not None:
#                 lock.shape = line
#             print(f"  plate at its minimum: {hwp._fmt_w(low[1] / ratio)},"
#                   f" a step up: {hwp._fmt_w(step[1] / ratio)}"
#                   + ("" if line else " (no rise: last curve kept)"))

#             # 3. Each power: lock, then count.
#             for target in targets:
#                 if stopped or tb.safe_stop():
#                     stopped = True
#                     break
#                 i = len(record["points"])  # points so far, all wavelengths
#                 print(f"\n[{i + 1:>3d}/{n_pts}] {wavelength:g} nm, target "
#                       f"{hwp._fmt_w(target)}")
#                 result = lock.set_power(target * ratio)
#                 print(f"  lock    {result['status']} after {result['moves']} "
#                       f"moves: plate at {result['angle_deg']:.2f} deg, "
#                       f"{hwp._fmt_w(result['power_w'] / ratio)}")

#                 if plot is not None:
#                     plot.start_window(f"{i + 1}/{n_pts}: {wavelength:g} nm, "
#                                       f"target {hwp._fmt_w(target)}", target,
#                                       tolerance)
#                 start_s = time.perf_counter() - t_run
#                 window = _count(pulsegen_server, counter_server, pm,
#                                 seq_args_string, count_time_s, aom,
#                                 readout_ns, ratio, plot)
#                 settings["period_ns"] = window["period_ns"]
#                 point = _point(target, wavelength, result, window, ratio,
#                                readout_ns, start_s)
#                 record["points"].append(point)
#                 _print_point(point)
#                 if plot is not None:
#                     plot.show_result(record["points"])
#                 if do_save:
#                     settings["meter_retries"] = pm.failures
#                     _save(_package(timestamp, targets, record, settings,
#                                    leak_record, time.perf_counter() - t_run),
#                           out_path)
#                 stopped = window["stopped"]
#         if stopped:
#             print("\n[STOPPED] user interrupt")

#     except KeyboardInterrupt:
#         print("\ninterrupted -- saving what we have")
#     finally:
#         try:
#             pulsegen_server.reset()  # closes the AOM, stops the sequence
#         except Exception:
#             print(traceback.format_exc())
#         try:
#             tb.reset_cfm()  # stops the counter too
#         except Exception:
#             print(traceback.format_exc())
#         tb.reset_safe_stop()
#         cxn.disconnect()
#         if pm is not None:
#             settings["meter_retries"] = pm.failures
#         raw = _package(timestamp, targets, record, settings, leak_record,
#                        time.perf_counter() - t_run)
#         points = record["points"]
#         if points:
#             _print_table(points)
#         if do_save and (points or record["calibrations"]):
#             fig = plot.fig if plot is not None and plot.alive else None
#             _save(raw, out_path, fig)
#             print(f"Saved {len(points)}/{n_pts} points to {out_path}")

#     return raw


# class _RetryingMeter:
#     """The power meter server with failed readings retried, so a dropped USB
#     transfer costs a few seconds rather than the run. Everything other than
#     get_power passes straight through to the server."""

#     def __init__(self, server):
#         self._server = server
#         self.failures = 0  # readings that failed and were retried

#     def get_power(self):
#         for attempt in range(METER_RETRIES + 1):
#             try:
#                 return self._server.get_power()
#             except Exception as err:
#                 if attempt == METER_RETRIES:
#                     raise
#                 self.failures += 1
#                 # The error's last real line: LabRAD adds "[payload=None]"
#                 lines = [line.strip() for line in str(err).splitlines()
#                          if line.strip()
#                          and not line.strip().startswith("[payload")]
#                 last = lines[-1] if lines else repr(err)
#                 print(f"  [meter] reading failed, retrying in "
#                       f"{METER_RETRY_WAIT_S:g} s: {last}")
#                 time.sleep(METER_RETRY_WAIT_S)

#     def __getattr__(self, name):
#         return getattr(self._server, name)


# def _watch_power(pm, duration_s, ratio, plot):
#     """Read the meter for duration_s, printing the power now and then: the
#     AOM's warm-up. Returns the readings with their times, and whether the
#     safe-stop key cut it short."""
#     if plot is not None:
#         plot.start_window("AOM warm-up")
#     times, readings = [], []
#     stopped = False
#     t0 = time.perf_counter()
#     next_refresh, next_print = REFRESH_S, WARMUP_PRINT_S
#     while time.perf_counter() - t0 < duration_s:
#         start = time.perf_counter()
#         readings.append(float(pm.get_power()))
#         stop = time.perf_counter()
#         times.append(0.5 * (start + stop) - t0)
#         t = stop - t0
#         if t >= next_refresh:
#             next_refresh = t + REFRESH_S
#             if tb.safe_stop():
#                 stopped = True
#                 break
#             if plot is not None:
#                 plot.show_window(None, None, None, times, readings, ratio)
#         if t >= next_print:
#             next_print = t + WARMUP_PRINT_S
#             recent = np.asarray(readings)[np.asarray(times)
#                                           > t - WARMUP_PRINT_S]
#             print(f"  {t:5.0f} s   {hwp._fmt_w(recent.mean() / ratio)}")
#         time.sleep(max(0.0, start + METER_EVERY_S - time.perf_counter()))
#     return {"time_s": times, "meter_power_w": readings}, stopped


# def _count(pulsegen_server, counter_server, pm, seq_args_string,
#            count_time_s, aom, readout_ns, ratio, plot):
#     """One stationary count of count_time_s, the readout sequence driving the
#     AOM, with the meter read just before and just after, or all through it
#     with METER_DURING_COUNTS on. Returns the counts of each readout, the
#     meter's readings with their times from the start of the count (negative
#     before it), the sequence's period, and whether the safe-stop key cut it
#     short."""
#     period_ns = float(pulsegen_server.stream_load(SEQUENCE,
#                                                   seq_args_string)[0])
#     num_readouts = max(1, int(round(count_time_s / (period_ns * 1e-9))))
#     chunks, collected = [], 0
#     readings = []  # (time from perf_counter, W)
#     stopped = False
#     give_up_s = 1.5 * count_time_s + COUNT_GRACE_S

#     if not METER_DURING_COUNTS:
#         readings += _burst(pm)  # before: the Time Tagger isn't streaming
#     counter_server.start_tag_stream()
#     pulsegen_server.stream_start(-1)  # runs until stopped
#     t0 = time.perf_counter()
#     next_refresh = REFRESH_S
#     while collected < num_readouts:
#         new = np.asarray(counter_server.read_counter_simple(),
#                          dtype=np.int64).ravel()
#         if new.size:
#             chunks.append(new)
#             collected += new.size
#         start = time.perf_counter()
#         if METER_DURING_COUNTS:
#             readings.append(_reading(pm))
#         t = time.perf_counter() - t0
#         if t >= next_refresh:
#             next_refresh = t + REFRESH_S
#             if tb.safe_stop():
#                 stopped = True
#                 break
#             if plot is not None:
#                 plot.show_window(_join(chunks), period_ns, readout_ns,
#                                  *_from(readings, t0), ratio)
#         if t > give_up_s:
#             raise RuntimeError(
#                 f"Only {collected} of {num_readouts} readouts came back from "
#                 f"the counter in {t:.0f} s: is it getting the pulse "
#                 "streamer's gates?"
#             )
#         # The next reading METER_EVERY_S after this one started; the counter
#         # keeps buffering counts meanwhile.
#         time.sleep(max(0.0, start + METER_EVERY_S - time.perf_counter()))

#     _stop_tag_stream(counter_server)
#     if not METER_DURING_COUNTS:
#         readings += _burst(pm)  # after, with the stream stopped
#     meter_t, meter_w = _from(readings, t0)
#     # Straight back to holding the AOM open for the next lock, so it never
#     # goes off (the sequence kept it on till now). With the meter before the
#     # AOM, stop the sequence instead, as there is nothing to hold.
#     if aom:
#         pulsegen_server.constant(aom, [], [])
#     else:
#         pulsegen_server.reset()
#     counts = _join(chunks)[:num_readouts]
#     if plot is not None:
#         plot.show_window(counts, period_ns, readout_ns, meter_t, meter_w,
#                          ratio)
#     return {
#         "counts": counts,
#         "period_ns": period_ns,
#         "meter_time_s": meter_t,
#         "meter_power_w": meter_w,
#         "complete": counts.size == num_readouts,
#         "stopped": stopped,
#     }


# def _reading(pm):
#     """One meter reading: the time at its middle, from perf_counter, and the
#     power in W."""
#     start = time.perf_counter()
#     power = float(pm.get_power())
#     return 0.5 * (start + time.perf_counter()), power


# def _burst(pm):
#     """METER_BURST readings, METER_EVERY_S apart."""
#     readings = []
#     for _ in range(METER_BURST):
#         start = time.perf_counter()
#         readings.append(_reading(pm))
#         time.sleep(max(0.0, start + METER_EVERY_S - time.perf_counter()))
#     return readings


# def _from(readings, t0):
#     """The readings' times from t0, and their powers, as two lists."""
#     return [t - t0 for t, _ in readings], [w for _, w in readings]


# def _stop_tag_stream(counter_server):
#     """Stop the counter's tag stream, or reset the counter if its server
#     has no stop_tag_stream setting."""
#     try:
#         stop = counter_server.stop_tag_stream
#     except AttributeError:
#         stop = counter_server.reset
#     stop()


# def _join(chunks):
#     return (np.concatenate(chunks) if chunks
#             else np.zeros(0, dtype=np.int64))


# def _point(target_w, wavelength_nm, result, window, ratio, readout_ns,
#            start_s):
#     """Everything about one point, as saved."""
#     counts = window["counts"]
#     rate = counts / (readout_ns * 1e-9) / 1e3  # kcps, readout by readout
#     n_blocks = min(NUM_BLOCKS, rate.size)
#     blocks = (np.array([b.mean() for b in np.array_split(rate, n_blocks)])
#               if n_blocks else np.zeros(0))
#     error = (blocks.std(ddof=1) / np.sqrt(n_blocks) if n_blocks >= 2
#              else np.nan)

#     t = np.asarray(window["meter_time_s"])
#     power = np.asarray(window["meter_power_w"]) / ratio
#     drift = np.nan
#     if t.size and t[-1] >= 2 * DRIFT_WINDOW_S:  # windows that don't overlap
#         drift = (power[t > t[-1] - DRIFT_WINDOW_S].mean()
#                  / power[t < DRIFT_WINDOW_S].mean() - 1)
#     return {
#         "target_power_w": float(target_w),
#         "wavelength_nm": float(wavelength_nm),
#         # the meter's reading per W between the PBS and the dichroic
#         "leak_ratio": float(ratio),
#         "lock_status": result["status"],
#         "lock_moves": int(result["moves"]),
#         "plate_angle_deg": float(result["angle_deg"]),
#         "lock_power_w": float(result["power_w"]) / ratio,
#         # every angle the lock tried, with the meter's reading there
#         "lock_tries": {"angle_deg": list(result["angles_deg"]),
#                        "meter_power_w": list(result["powers_w"])},
#         # when the counts started, in s from the start of the run
#         "start_s": float(start_s),
#         "count_time_s": float(counts.size * window["period_ns"] * 1e-9),
#         "complete": bool(window["complete"]),
#         # the counts of each readout, period_ns apart
#         "counts": counts.tolist(),
#         "count_rate_kcps": float(rate.mean()) if rate.size else np.nan,
#         "count_rate_err_kcps": float(error),
#         "block_rates_kcps": blocks.tolist(),
#         # the meter on the leak during the counts, in s from their start
#         "meter_time_s": list(window["meter_time_s"]),
#         "meter_power_w": list(window["meter_power_w"]),
#         "power_w": float(power.mean()),
#         "power_std_w": (float(power.std(ddof=1)) if power.size > 1
#                         else np.nan),
#         # the power over the last DRIFT_WINDOW_S of the counts, against the
#         # first, minus 1
#         "power_drift": float(drift),
#     }


# def _print_point(point):
#     note = "" if point["complete"] else "   (cut short)"
#     print(f"  counts  {point['count_time_s']:.0f} s: "
#           f"{point['count_rate_kcps']:.4g} kcps +/- "
#           f"{point['count_rate_err_kcps']:.2g}{note}")
#     spread = 100 * point["power_std_w"] / point["power_w"]
#     where = "during" if METER_DURING_COUNTS else "just before and after"
#     line = (f"  power   {hwp._fmt_w(point['power_w'])} {where} the counts, "
#             f"+/- {spread:.2f} %")
#     if np.isfinite(point["power_drift"]):
#         line += (f", {100 * point['power_drift']:+.2f} % from the first "
#                  f"{DRIFT_WINDOW_S:g} s to the last")
#     print(line)


# def _print_table(points):
#     print(f"\n{'nm':>7s} {'target':>11s} {'power during counts':>24s} "
#           f"{'count rate (kcps)':>22s}   lock")
#     for p in points:
#         spread = 100 * p["power_std_w"] / p["power_w"]
#         note = "" if p["complete"] else "  (cut short)"
#         print(f"{p['wavelength_nm']:7g} "
#               f"{hwp._fmt_w(p['target_power_w']):>11s} "
#               f"{hwp._fmt_w(p['power_w']):>13s} +/- {spread:4.2f} % "
#               f"{p['count_rate_kcps']:>12.4g} +/- "
#               f"{p['count_rate_err_kcps']:<7.2g}  {p['lock_status']}{note}")


# def _warn_unreachable(targets, fit, ratio):
#     """Say which targets the plate can't reach, from its calibration."""
#     full = fit["full_power_w"] / ratio
#     lowest = fit["minimum_power_w"] / ratio
#     for target in np.unique(targets):
#         if target > full:
#             print(f"  [warning] {hwp._fmt_w(target)} is above what full "
#                   f"transmission gives, {hwp._fmt_w(full)}: that point will "
#                   "be counted at full transmission")
#         elif target < lowest:
#             print(f"  [warning] {hwp._fmt_w(target)} is below what the PBS "
#                   f"still passes at the minimum, {hwp._fmt_w(lowest)}")


# def _package(timestamp, targets, record, settings, leak_record, elapsed_s):
#     """One flat dict with everything needed to re-analyse offline."""
#     points = record["points"]
#     return {
#         "timestamp": timestamp,
#         "routine": "tisapph_counts_vs_power",
#         "power_meter": hwp.POWER_METER,
#         "motor": hwp.MOTOR,
#         # every power asked for, in order, at each wavelength
#         "target_power_w": targets.tolist(),
#         "points_completed": len(points),
#         # one entry per point measured; powers between the PBS and the
#         # dichroic
#         "wavelength_nm": [p["wavelength_nm"] for p in points],
#         "power_w": [p["power_w"] for p in points],
#         "power_std_w": [p["power_std_w"] for p in points],
#         "count_rate_kcps": [p["count_rate_kcps"] for p in points],
#         "count_rate_err_kcps": [p["count_rate_err_kcps"] for p in points],
#         "lock_status": [p["lock_status"] for p in points],
#         # everything about each point: the lock, the counts, the meter
#         "points": points,
#         # the plate calibration turns, one per wavelength: their readings
#         # and the fitted curves
#         "calibrations": record["calibrations"],
#         # the meter during the AOM warm-up, in s from its start
#         "warmup": record["warmup"],
#         # the leak calibration used: its runs and ratio, bare and smoothed
#         "leak_calibration": leak_record,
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


# class _SeriesPlot:
#     """Left: the count rate and the power during the count in progress, or
#     the AOM warm-up, against time. Right: each point's count rate against the
#     power during its counts, and with several wavelengths, below that, the
#     map of count rate over wavelength and target power."""

#     def __init__(self, wavelengths, targets):
#         self.fig = plt.figure(figsize=(12, 7), constrained_layout=True)
#         grid = self.fig.add_gridspec(2, 2)
#         self.ax_counts = self.fig.add_subplot(grid[0, 0])
#         self.ax_power = self.fig.add_subplot(grid[1, 0],
#                                              sharex=self.ax_counts)
#         mapped = len(wavelengths) > 1
#         self.ax_result = self.fig.add_subplot(grid[0, 1] if mapped
#                                               else grid[:, 1])
#         self.ax_map = None
#         if mapped:
#             self._start_map(self.fig.add_subplot(grid[1, 1]), wavelengths,
#                             targets)
#         (self.counts_line,) = self.ax_counts.plot([], [], "-", lw=0.8)
#         (self.power_line,) = self.ax_power.plot([], [], "-", lw=0.8)
#         # the target, then the edges of its tolerance band
#         self.target_lines = [
#             self.ax_power.axhline(0, color="C1", lw=1, ls=ls, visible=False)
#             for ls in ("--", ":", ":")
#         ]
#         self.ax_counts.set_ylabel("count rate (kcps)")
#         self.ax_counts.tick_params(labelbottom=False)
#         self.ax_power.set_xlabel("time (s)")
#         self.ax_power.set_ylabel("power before the dichroic (mW)")
#         self._label_result()
#         self.title = ""
#         self.alive = True
#         self.fig.canvas.mpl_connect("key_press_event", self._on_key)
#         plt.show(block=False)

#     def start_window(self, title, target_w=None, tolerance=0.0):
#         """Clear the left panels for a new count (or the warm-up)."""
#         if not self.alive:
#             return
#         self.title = title
#         self.counts_line.set_data([], [])
#         self.power_line.set_data([], [])
#         self.ax_counts.set_title(title)
#         self.ax_power.set_title("")
#         for line, factor in zip(self.target_lines,
#                                 (1, 1 - tolerance, 1 + tolerance)):
#             if target_w is None:
#                 line.set_visible(False)
#             else:
#                 level = 1e3 * target_w * factor
#                 line.set_ydata([level, level])
#                 line.set_visible(True)
#         for ax in (self.ax_counts, self.ax_power):
#             ax.set_autoscale_on(True)  # a new window: follow its data
#         self._draw()

#     def show_window(self, counts, period_ns, readout_ns, meter_t, meter_w,
#                     ratio):
#         """Redraw the left panels: counts (None during the warm-up) and the
#         meter's readings so far."""
#         if not self.alive:
#             return
#         if counts is not None and counts.size:
#             rate = counts / (readout_ns * 1e-9) / 1e3
#             t = (np.arange(counts.size) + 1) * period_ns * 1e-9
#             self.counts_line.set_data(*_binned(t, rate))
#             self.ax_counts.set_title(f"{self.title}   {rate.mean():.4g} kcps "
#                                      "so far")
#         if meter_t:
#             t = np.asarray(meter_t)
#             power_mw = 1e3 * np.asarray(meter_w) / ratio
#             self.power_line.set_data(t, power_mw)
#             recent = power_mw[t > t[-1] - REFRESH_S]
#             self.ax_power.set_title(f"now {hwp._fmt_w(1e-3 * recent.mean())}")
#         for ax in (self.ax_counts, self.ax_power):
#             ax.relim(visible_only=True)
#             ax.autoscale_view()  # leaves alone axes the user zoomed or panned
#         self._draw()

#     def show_result(self, points):
#         """Redraw the right panel: count rate against power, point by
#         point, a colour for each wavelength; x marks a lock that didn't end
#         "ok"."""
#         if not self.alive:
#             return
#         ax = self.ax_result
#         ax.cla()
#         wavelengths = sorted({p["wavelength_nm"] for p in points})
#         for k, wavelength in enumerate(wavelengths):
#             here = [p for p in points if p["wavelength_nm"] == wavelength]
#             ok = [p for p in here if p["lock_status"] == "ok"]
#             off = [p for p in here if p["lock_status"] != "ok"]
#             for group, fmt, label in ((ok, "o", f"{wavelength:g} nm"),
#                                       (off, "x", f"{wavelength:g} nm, lock "
#                                                  "not ok")):
#                 if group:
#                     ax.errorbar([1e3 * p["power_w"] for p in group],
#                                 [p["count_rate_kcps"] for p in group],
#                                 xerr=[1e3 * p["power_std_w"] for p in group],
#                                 yerr=[p["count_rate_err_kcps"]
#                                       for p in group],
#                                 fmt=fmt, color=f"C{k % 10}", capsize=3,
#                                 label=label)
#         self._label_result()
#         if len(wavelengths) > 1 or any(p["lock_status"] != "ok"
#                                        for p in points):
#             ax.legend(fontsize=8)
#         if self.ax_map is not None:
#             self._show_map(points)
#         self._draw()

#     def _start_map(self, ax, wavelengths, targets):
#         """The empty map: a cell for each wavelength (x) and target power
#         (y), in increasing order along each, labelled with their values."""
#         self.ax_map = ax
#         n_w, n_t = len(wavelengths), len(targets)
#         # Points come wavelength by wavelength, every target at each, so the
#         # k-th point is target k % n_t at wavelength k // n_t. These give the
#         # column and row each one is drawn in, sorted by value.
#         by_w = np.argsort(wavelengths, kind="stable")
#         by_t = np.argsort(targets, kind="stable")
#         self.map_col = np.empty(n_w, int)
#         self.map_col[by_w] = np.arange(n_w)
#         self.map_row = np.empty(n_t, int)
#         self.map_row[by_t] = np.arange(n_t)
#         self.map_image = ax.imshow(np.full((n_t, n_w), np.nan),
#                                    origin="lower", aspect="auto",
#                                    interpolation="nearest", cmap="viridis")
#         self.fig.colorbar(self.map_image, ax=ax, label="count rate (kcps)")
#         (self.map_marks,) = ax.plot([], [], "x", color="r", ms=8, mew=2)
#         for axis, values, scale in ((ax.xaxis, np.asarray(wavelengths), 1),
#                                     (ax.yaxis, np.asarray(targets), 1e3)):
#             ticks = np.arange(0, values.size,
#                               max(1, int(np.ceil(values.size / 10))))
#             axis.set_ticks(ticks)
#             axis.set_ticklabels([f"{scale * v:g}"
#                                  for v in np.sort(values)[ticks]])
#         ax.set_xlabel("wavelength (nm)")
#         ax.set_ylabel("target power (mW)")
#         ax.set_title("count rate map")

#     def _show_map(self, points):
#         """Colour in the cells measured so far."""
#         n_t = self.map_row.size
#         cells = np.full((n_t, self.map_col.size), np.nan)
#         marks = []
#         for k, point in enumerate(points):
#             row, col = self.map_row[k % n_t], self.map_col[k // n_t]
#             cells[row, col] = point["count_rate_kcps"]
#             if point["lock_status"] != "ok":
#                 marks.append((col, row))
#         self.map_image.set_data(cells)
#         if np.isfinite(cells).any():
#             self.map_image.set_clim(np.nanmin(cells), np.nanmax(cells))
#         self.map_marks.set_data(*(np.transpose(marks) if marks
#                                   else ([], [])))

#     def _label_result(self):
#         self.ax_result.set_xlabel("power before the dichroic (mW)")
#         self.ax_result.set_ylabel("count rate (kcps)")
#         self.ax_result.set_title("count rate vs. power")

#     def _on_key(self, event):
#         # a: follow the data again, after a zoom or pan fixed the axes
#         if event.key == "a":
#             for ax in (self.ax_counts, self.ax_power, self.ax_result):
#                 ax.set_autoscale_on(True)

#     def _draw(self):
#         # Draw and let the window catch up, without plt.pause, which raises
#         # the window every time and so takes the focus off the console.
#         if not plt.fignum_exists(self.fig.number):
#             self.alive = False
#             print("  plot window closed -- still measuring")
#             return
#         self.fig.canvas.draw()
#         self.fig.canvas.flush_events()


# def _binned(x, y):
#     """x, y averaged in neighbouring groups down to at most MAX_PLOT_POINTS
#     points, for drawing."""
#     k = int(np.ceil(y.size / MAX_PLOT_POINTS))
#     if k <= 1:
#         return x, y
#     n = y.size // k * k
#     return (x[:n].reshape(-1, k).mean(axis=1),
#             y[:n].reshape(-1, k).mean(axis=1))













#### Completely new version, previous version used powerhead to monitor the dichroic leak. This version uses PD+keithley to monitor the power and setup a PID loop
#### # -*- coding: utf-8 -*-
"""
confocal_tisapph_counts_vs_power

The NV's count rate against Ti:sapph power, at one wavelength or as a map
over wavelength and power, like confocal_tisapph_counts_vs_power, with two
changes:

  * The power monitor is the PDA8A2 photodiode on the pickoff's reflection,
    read by the DAQ6510 (utils/pd_power_meter.py), not the PM100D on the
    dichroic's leak. The DAQ is on the LAN, so it is read all through every
    count, and its readings become the power the pickoff transmits toward
    the dichroic through the photodiode calibration (Tisapph_pd_calibration;
    the file goes in PD_CAL_FILE).
  * While each count runs, a feedback loop on the half-wave plate HOLDS that
    power at the target (THE HOLD, below). Before, the plate was set before
    the count and then left alone.

Every power here is the power transmitted by the pickoff toward the dichroic.

THE RUN
-------
  0. AOM still closed: the photodiode's dark level.
  Then, at the LAST wavelength in wavelength_nm (list the one with the least
  power last: the calibration turn passes through full transmission, which
  the SPCM sees, and the photodiode saturates least there):
    a. tune the Ti:sapph to it;
    b. open the AOM and hold it open for aom_warmup_s;
    c. calibrate the plate: one turn through 90 degrees. Angles where the
       photodiode saturates (near full transmission) are left out of the fit.
  Then for each wavelength, in the order given:
    1. plate to its minimum, tune the Ti:sapph, take the photodiode's k at
       this wavelength from the calibration;
    2. relearn the plate's curve with a small step up from the minimum;
    3. for each target power, in the order given:
         a. lock: turn the plate until the power is within `tolerance` of the
            target (HwpPowerLock.set_power, on the photodiode);
         b. count for count_time_s, with the hold running;
         c. save, and plot the point.
  At the end, AOM closed again: the dark level once more, to see whether it
  moved while the run went on.

THE HOLD
--------
Every hold_every_s (1 s) the hold takes the mean photodiode power since its
last step and compares it with the target. Within the deadband (half the
tolerance by default) it leaves the plate alone; otherwise it turns the plate
by a step computed from the error.

The step is worked out in u = cos(4 (theta - theta_max)), in which the power
behind the PBS is a straight line, P = C + D u: the picture Tisapph_power_lock
already uses. Dividing the error by the slope D turns it into an error in u,
the same at every angle and every wavelength, so one set of gains fits all of
them. The step is the velocity-form PID

    du = ki e[n] + kp (e[n] - e[n-1]) + kd (e[n] - 2 e[n-1] + e[n-2])

with e in units of u. The plate's angle is the integrator, so nothing winds
up. The power follows the plate at once (no dynamics between them on the
scale of a second), so the integral term does the work: ki = 1 would cancel
the whole error in one step; the default ki = 0.7 cancels 70 % of it per
step, which leaves room for the slope D to be off by a factor of ~2 without
the loop ringing. kp and kd default to 0. A steady drift of r per second
leaves an error of about r / ki behind it (0.1 %/s -> 0.15 %); faster
intensity noise isn't something a plate can follow.

Per step, the predicted power change is capped at hold_max_step (20 % of the
target), and the plate is never turned to where the lock's line predicts
more than hold_max_power x the target. A step below what the stage can make
becomes the stage's minimum step, MIN_STEP_DEG.

SAFETY
------
  * Too little light -- below HOLD_FAULT_LOW of the target: beam blocked,
    laser dropped out, photodiode unplugged -- is never answered by turning
    the power up. That goes for a step whose mean looks fine but where more
    than HOLD_DROPOUT_FRAC of the single readings are that low (light gone
    for part of the step, as when a block starts or ends inside it). The
    hold stops moving and waits; if it lasts HOLD_FAULT_TIMEOUT_S, the run
    stops, and the AOM closes on the way out.
  * A saturated photodiode reading means more light than any allowed target
    (targets are checked against saturation before the run starts), so the
    hold turns the power down by the step cap.
  * Targets whose photodiode reading would come near saturation stop the run
    before anything happens.

BACKLASH
--------
The stage's gears have lash (PRM1Z8: +-0.3 deg): after a reversal the motor
turns a little before the plate does. Near the plate's minimum, where low
targets sit, 0.3 deg is several % of the power, so a hold that reverses
direction would spend steps turning nothing. Kinesis avoids that by
correcting backlash itself: every move in the negative direction overshoots
and comes back. Here that would be a flash of MORE power on the NV, since in
the working range a smaller angle means more power.

So by default (backlash="software") the run turns Kinesis's correction off
and makes every move -- lock, calibration turn and hold alike -- arrive at
its angle from above, moving to smaller angles: a move up first goes
APPROACH_OVERSHOOT_DEG past the target. The lash is then always taken up the
same way, so nothing is lost on reversals, and the overshoot is toward LESS
power: a short dip, never a flash. Kinesis's setting is put back at the end.
  backlash="kinesis"  leave Kinesis's correction as it is (the flashes).
  backlash="off"      no correction at all; the hold, correcting on measured
                      power, then just needs a few more steps after
                      reversals.
Needs the updated Motor_thor_kdc101.py (set_backlash); with the old one the
run falls back to "kinesis" and says so.

IF THE PLATE CAN'T MOVE WHILE THE TIME TAGGER STREAMS
-----------------------------------------------------
The PM100D stalled on the USB hub the Time Tagger streams through, and the
KDC101 is on USB too. selftest() checks it. hold_mode:
  "continuous"  the plate moves while counts stream (default). If a move
                fails, the hold switches to "blocks" on its own, for the
                rest of the run.
  "blocks"      every hold_block_s (at most a quarter of the count) the
                stream pauses (the AOM stays open), the plate moves if it
                needs to, and the stream resumes. The counts leave the
                pauses out; their times are saved.
  "off"         no hold: the plate stays where the lock left it, as before.

DATA
----
As confocal_tisapph_counts_vs_power, plus, for each point: the photodiode
over the count (binned to PD_SAVE_BIN_S, raw volts and power), the hold's
log (every step: time, power, error, action, angle), the fraction of the
count's 1 s means within tolerance; and for the run: the dark levels, k at
each wavelength and the calibration it came from.

FROM THE CONTROL PANEL
----------------------
With this file imported as counts_power_pd:
    counts_power_pd.selftest(nv_sig)        # once, on the first lab day
    counts_power_pd.main(
        nv_sig, wavelength_nm=[740, 730, 720, 710, 700],
        target_powers_w=np.linspace(0.2e-3, 1e-3, 5))
"""

import math
import time
import traceback

import labrad
import matplotlib.pyplot as plt
import numpy as np

import utils.kplotlib as kpl
import utils.tool_belt as tb
from utils import data_manager as dm
from utils import pd_power_meter as pdm
from utils.constants import VirtualLaserKey
from majorroutines.calibration import Tisapph_power_lock as hwp

# The readout sequence of confocal_stationary_count_Tisapph.
SEQUENCE = "simple_readout_Tisapph.py"

# The photodiode calibration from Tisapph_pd_calibration: the full path to
# its .txt file, or its name for the data manager. It must cover every
# wavelength of the run, ideally at exactly those wavelengths.
PD_CAL_FILE = r"G:\nvdata\pc_cryo\branch_master\Tisapph_pd_leak_calibration\2026_12\2026_12_01-07_46_59-tisapph-pd-calibration.txt"

# Redraw, and check the safe-stop key, this often, in s.
REFRESH_S = 1.0

# Print the power this often during the AOM warm-up, in s.
WARMUP_PRINT_S = 30.0

# The count rate's error: the scatter of the mean rates of this many equal
# blocks of a point's counts, over sqrt(blocks).
NUM_BLOCKS = 10

# At each wavelength the plate steps up from its minimum to this u, about
# 5 % of the way to full transmission, to relearn its curve there.
FIRST_STEP_U = -0.9

# The counting loop runs this often, in s: it collects counts, fetches the
# new photodiode readings and lets the hold take its step when one is due.
LOOP_S = 0.2

# The power drift of a point compares this long at each end of its counts.
DRIFT_WINDOW_S = 10.0

# A count still short of its readouts after 1.5 x count_time_s plus this
# long (pauses not counted) stops the run: the counter isn't getting gates.
COUNT_GRACE_S = 30.0

# The count-rate trace draws at most this many points; the data keeps all.
MAX_PLOT_POINTS = 2000

# The photodiode trace is saved as means over bins this long, in s (~50
# readings/s come in, which would swell the file).
PD_SAVE_BIN_S = 0.25
WARMUP_SAVE_BIN_S = 1.0

# The plate calibration turn takes this many angles over 90 degrees, more
# than Tisapph_power_lock's 18, because the angles where the photodiode
# saturates drop out of the fit; at least PD_MIN_FIT_POINTS must remain.
PD_CALIBRATION_POINTS = 36
PD_MIN_FIT_POINTS = 6

# Wait after each plate move of the lock. The photodiode meter only averages
# readings that start after it's asked, so this only covers the servo's own
# settling, unlike the PM100D's 0.3 s.
PD_MOTOR_SETTLE_S = 0.1

# With backlash="software", a move to a larger angle first goes this far past
# it, so every angle is reached moving down. It has to be more than the
# stage's lash (PRM1Z8: +-0.3 deg); the plate itself only goes (overshoot -
# lash) past the target, so the dip is short and shallow.
APPROACH_OVERSHOOT_DEG = 0.6

# Dark level: read this long, after this wait for the amp to settle.
DARK_S = 1.0
DARK_SETTLE_S = 0.3
# A dark level beyond this means light on the photodiode with the AOM closed
# (room light, or the AOM isn't closed): warn.
DARK_MAX_V = 0.02
# Warn if the dark level moved by more than this over the run: at the
# pellicle's reflection minimum the signal is only ~10 mV.
DARK_DRIFT_WARN_V = 0.5e-3

# Targets must keep the photodiode below this fraction of SATURATION_V, and
# below PD_LOW_SIGNAL_V a warning says the dark level's drift matters.
PD_HEADROOM = 0.9
PD_LOW_SIGNAL_V = 5e-3

# The hold. See THE HOLD in the docstring.
HOLD_EVERY_S = 1.0
HOLD_KI = 0.7
HOLD_KP = 0.0
HOLD_KD = 0.0
HOLD_MAX_STEP = 0.2         # largest predicted power change per step
HOLD_MAX_POWER = 1.5        # ceiling, as a multiple of the target
HOLD_SETTLE_S = 0.1         # readings this soon after a move don't count
HOLD_MIN_READINGS = 5       # fewer readings since the last step: wait
HOLD_FAULT_LOW = 0.5        # below this x target: too little light
HOLD_DROPOUT_FRAC = 0.02    # more than this fraction of a step's readings that low:
                            # light missing for part of it -- don't step
HOLD_FAULT_TIMEOUT_S = 30.0
HOLD_BLOCK_S = 15.0         # stream length between moves in "blocks" mode


class HoldFault(RuntimeError):
    """Too little light on the photodiode for too long during a count."""


class HoldMoveError(RuntimeError):
    """The plate didn't move when the hold asked it to."""


class PdHwpPowerLock(hwp.HwpPowerLock):
    """Tisapph_power_lock's HwpPowerLock on the photodiode meter.

    Differences:
      * calibrate() takes PD_CALIBRATION_POINTS angles and leaves the ones
        where the photodiode saturated out of the fit;
      * _read() is a single get_power(), which already averages the meter's
        average_count readings;
      * every move goes through _go(): with overshoot_deg > 0 it arrives
        from above (see BACKLASH in the module docstring);
      * _move() waits PD_MOTOR_SETTLE_S instead of MOTOR_SETTLE_S.
    A saturated reading during set_power() still means more than any
    allowed target, so the lock's bracketing turns the plate the right way.
    """

    overshoot_deg = 0.0  # set by main() for backlash="software"

    def calibrate(self, min_power_w=10e-9):
        angles, powers, saturated = [], [], []
        for i in range(PD_CALIBRATION_POINTS):
            self._move(i * 90.0 / PD_CALIBRATION_POINTS)
            angles.append(self.angle)
            powers.append(self._read())
            saturated.append(bool(self.pm.last_saturated))
        angles = np.asarray(angles)
        powers = np.asarray(powers)
        saturated = np.asarray(saturated)
        if powers.max() < min_power_w and not saturated.any():
            raise RuntimeError(
                f"At most {hwp._fmt_w(powers.max())} over the calibration "
                f"turn, below min_power_w = {hwp._fmt_w(min_power_w)}: the "
                "Ti:sapph light isn't reaching the photodiode. Check the "
                "shutter, the AOM, and the photodiode's alignment.")
        good = ~saturated
        if good.sum() < PD_MIN_FIT_POINTS:
            raise RuntimeError(
                f"The photodiode saturated at {saturated.sum()} of "
                f"{saturated.size} calibration angles, leaving "
                f"{good.sum()} for the fit (need {PD_MIN_FIT_POINTS}). "
                "Calibrate the plate at a wavelength with less power (put "
                "it last in wavelength_nm), or attenuate the photodiode "
                "(ND filter) and recalibrate it.")

        x = np.deg2rad(4 * angles[good])
        basis = np.column_stack([np.ones_like(x), np.cos(x), np.sin(x)])
        coeffs = np.linalg.lstsq(basis, powers[good], rcond=None)[0]
        offset, b, c = (float(v) for v in coeffs)
        amplitude = float(np.hypot(b, c))
        if amplitude < 0.2 * offset:
            raise RuntimeError(
                "Turning the plate only moves the power between "
                f"{hwp._fmt_w(offset - amplitude)} and "
                f"{hwp._fmt_w(offset + amplitude)}. Check that the stage "
                "turns the plate and that the photodiode sees what the PBS "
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
        self.shape = (offset, amplitude)
        print(f"plate calibration: full transmission at "
              f"{fit['max_angle_deg']:.2f} deg, "
              f"{hwp._fmt_w(fit['full_power_w'])}; minimum at "
              f"{fit['max_angle_deg'] + 45:.2f} deg, "
              f"{hwp._fmt_w(fit['minimum_power_w'])}")
        if saturated.any():
            print(f"  {saturated.sum()} of {saturated.size} angles saturated "
                  "the photodiode and were left out of the fit")
        if fit["residual_rms_w"] > 0.1 * amplitude:
            print(f"  [warning] the readings stray "
                  f"{100 * fit['residual_rms_w'] / amplitude:.0f} % of the "
                  "swing from the fitted curve. Carrying on: the lock "
                  "corrects from readings.")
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
        return float(self.pm.get_power())


class PowerHold:
    """The feedback loop that holds the photodiode power at the target during
    a count, by turning the plate. See THE HOLD and SAFETY in the module
    docstring.

    lock: the PdHwpPowerLock, calibrated and freshly locked to the target
        (its angle, fit and line are used).
    pd: the PDPowerMeter, kept polled by the counting loop.
    """

    def __init__(self, lock, pd, target_w, every_s=None, ki=None, kp=None,
                 kd=None, deadband=0.005, max_step=None, max_power=None,
                 settle_s=None, fault_low=None, fault_timeout_s=None,
                 min_step_deg=None):
        # None: the module's HOLD_* constant as it is now, so a constant
        # changed from the control panel after import still applies.
        def pick(value, default):
            return float(default if value is None else value)

        self.lock = lock
        self.pd = pd
        self.target = float(target_w)
        self.every_s = pick(every_s, HOLD_EVERY_S)
        self.ki = pick(ki, HOLD_KI)
        self.kp = pick(kp, HOLD_KP)
        self.kd = pick(kd, HOLD_KD)
        self.deadband = float(deadband)
        self.max_step = pick(max_step, HOLD_MAX_STEP)
        self.max_power = pick(max_power, HOLD_MAX_POWER) * self.target
        self.settle_s = pick(settle_s, HOLD_SETTLE_S)
        self.fault_low = pick(fault_low, HOLD_FAULT_LOW)
        self.fault_timeout_s = pick(fault_timeout_s, HOLD_FAULT_TIMEOUT_S)
        self.min_step_deg = pick(min_step_deg, hwp.MIN_STEP_DEG)

        self.moves = 0
        self.log = {key: [] for key in (
            "time_s", "power_w", "readings", "error", "action", "du",
            "angle_deg", "move_s")}
        self._t0 = None
        self._next = math.inf
        self._first = 0
        self._t_quiet = -math.inf
        self._e = [None, None]
        self._fault_since = None
        self._move_times = []

    def begin(self, t0):
        """Start holding: readings before t0 don't count."""
        self._t0 = float(t0)
        self._next = self._t0 + self.every_s
        self._first = len(self.pd)
        self._t_quiet = self._t0
        self._e = [None, None]
        self._fault_since = None

    def update(self, now, force=False):
        """One step of the loop if one is due (or forced). Returns what it
        did ("wait", "hold", "move", "limit", "saturated", "fault",
        "noslope"), or None if no step was due. Raises HoldFault after
        too little light for fault_timeout_s, and HoldMoveError if the
        stage refused to move."""
        if not force and now < self._next:
            return None
        self._next = now + self.every_s
        t, v = self.pd.readings(self._first)
        keep = (t >= max(self._t_quiet, now - self.every_s)) & (t <= now)
        n = int(keep.sum())
        if n < HOLD_MIN_READINGS:
            return self._log(now, float("nan"), n, float("nan"), "wait")
        volts = v[keep]
        power = float(self.pd.to_watts(volts.mean()))
        error = (self.target - power) / self.target
        saturated = bool(np.any(volts >= self.pd.saturation_v))
        # Light missing for part of the step (a block that starts or ends
        # inside it) pulls the mean down without taking it under the fault
        # level, so look at the single readings too.
        dark = np.asarray(self.pd.to_watts(volts)) < self.fault_low * self.target
        dropout = bool(dark.mean() > HOLD_DROPOUT_FRAC)

        if not saturated and (power < self.fault_low * self.target
                              or dropout):
            # Never answer missing light by turning the power up.
            if self._fault_since is None:
                self._fault_since = now
            self._e = [None, None]
            self._log(now, power, n, error, "fault")
            if now - self._fault_since > self.fault_timeout_s:
                raise HoldFault(
                    f"The photodiode has read under {self.fault_low:g} x "
                    f"the target {hwp._fmt_w(self.target)} (now "
                    f"{hwp._fmt_w(power)}) for "
                    f"{now - self._fault_since:.0f} s: the beam may be "
                    "blocked, the Ti:sapph may have dropped out, or the "
                    "photodiode may be off.")
            return "fault"
        self._fault_since = None

        u = self.lock._u(self.lock.angle)
        offset, slope = self.lock._rescaled(u, power)
        if not slope > 0:
            return self._log(now, power, n, error, "noslope")
        e = (self.target - power) / slope      # the error, in u
        e1, e2 = self._e
        self._e = [e, e1]
        cap = self.max_step * self.target / slope
        if saturated:
            du = -cap
            action = "saturated"
        elif abs(error) <= self.deadband:
            return self._log(now, power, n, error, "hold")
        else:
            du = self.ki * e
            if e1 is not None:
                du += self.kp * (e - e1)
                if e2 is not None:
                    du += self.kd * (e - 2 * e1 + e2)
            du = float(np.clip(du, -cap, cap))
            action = "move"

        # Never past the power ceiling (but never pushed down by it either:
        # a reading over the target already steps down).
        u_ceiling = min(1.0, (self.max_power - offset) / slope)
        u_new = u + du
        if du > 0 and u_new > u_ceiling:
            u_new = max(u_ceiling, u)
            action = "limit"
        u_new = float(np.clip(u_new, -1.0, 1.0))

        theta = self.lock.angle
        theta_new = self.lock._angle(u_new)
        if du != 0 and abs(theta_new - theta) < self.min_step_deg:
            # Below what the stage can step: take its minimum step, the
            # right way (a larger angle is less power), if that stays in
            # the working range and under the ceiling.
            theta_try = theta - math.copysign(self.min_step_deg, du)
            low = self.lock.fit["max_angle_deg"]
            if du > 0:
                low = max(low, self.lock._angle(u_ceiling))
            if low <= theta_try <= self.lock.fit["max_angle_deg"] + 45.0:
                theta_new = theta_try
            else:
                return self._log(now, power, n, error, "limit", du)
        if abs(theta_new - theta) < 1e-6:
            return self._log(now, power, n, error,
                             "limit" if action == "limit" else "hold")

        t_a = time.perf_counter()
        try:
            reached = self.lock._go(theta_new)
        except Exception as err:
            raise HoldMoveError(str(err).strip().splitlines()[-1]
                                if str(err).strip() else repr(err)) from err
        t_b = time.perf_counter()
        self.moves += 1
        self._t_quiet = t_b + self.settle_s
        self._move_times.append(0.5 * (t_a + t_b))
        return self._log(now, power, n, error, action,
                         self.lock._u(reached) - u, t_b - t_a)

    def move_times(self, t0):
        """When the plate moved, in s from t0."""
        return [t - t0 for t in self._move_times]

    def record(self):
        """The hold's log and settings, for the data file."""
        return {
            **{key: list(value) for key, value in self.log.items()},
            "moves": int(self.moves),
            "target_w": self.target,
            "every_s": self.every_s,
            "ki": self.ki,
            "kp": self.kp,
            "kd": self.kd,
            "deadband": self.deadband,
            "max_step": self.max_step,
            "max_power_w": self.max_power,
        }

    def _log(self, now, power, n, error, action, du=0.0, move_s=0.0):
        self.log["time_s"].append(float(now - self._t0))
        self.log["power_w"].append(float(power))
        self.log["readings"].append(int(n))
        self.log["error"].append(float(error))
        self.log["action"].append(action)
        self.log["du"].append(float(du))
        self.log["angle_deg"].append(float(self.lock.angle))
        self.log["move_s"].append(float(move_s))
        return action


def main(
    nv_sig,
    wavelength_nm,
    target_powers_w,
    count_time_s=120,
    aom_warmup_s=300,
    tolerance=0.01,
    settle_s=20,
    aom_channels=(hwp.TISAPPH_AOM_CHANNEL,),
    min_power_w=20e-6,
    pd_calibration=PD_CAL_FILE,
    pd_readings=20,
    pd_nplc=1.0,
    pd_vrange=10.0,
    hold_mode="continuous",
    hold_every_s=HOLD_EVERY_S,
    hold_ki=HOLD_KI,
    hold_kp=HOLD_KP,
    hold_kd=HOLD_KD,
    hold_deadband=0.01,
    hold_max_step=HOLD_MAX_STEP,
    hold_max_power=HOLD_MAX_POWER,
    hold_block_s=HOLD_BLOCK_S,
    backlash="software",
    do_plot=True,
    do_save=True,
):
    """Count at each target power, with the plate setting the power and the
    hold keeping it there during the counts.

    Args:
        nv_sig: as for confocal_stationary_count_Tisapph; sets the readout.
        wavelength_nm: the Ti:sapph's wavelength, or a list, each measured at
            every target power. Calibrate the photodiode at these.
        target_powers_w: the powers to count at, transmitted toward the
            dichroic, in W, in the order to take them.
        count_time_s: how long to count at each power.
        aom_warmup_s: how long to hold the AOM open before calibrating the
            plate.
        tolerance: how close counts as there for the lock, as a fraction of
            the target. Keep it above the power's scatter.
        settle_s: wait after tuning the Ti:sapph.
        aom_channels: pulse streamer channel(s) of the Ti:sapph AOM, held
            open from the warm-up to the end. Required: the photodiode is
            after the AOM.
        min_power_w: the light check on the calibration turn.
        pd_calibration: the photodiode calibration file (PD_CAL_FILE).
        pd_readings: photodiode readings averaged per lock try (~50/s).
        pd_nplc, pd_vrange: the DAQ's aperture in power-line cycles and its
            fixed range; keep them as in the calibration.
        hold_mode: "continuous", "blocks" or "off" (see the docstring).
        hold_every_s, hold_ki, hold_kp, hold_kd: the hold's step interval
            and gains (e in units of u; see THE HOLD).
        hold_deadband: no step while the power is within this fraction of the
            target. None: tolerance / 2.
        hold_max_step: cap on the predicted power change per step, as a
            fraction of the target.
        hold_max_power: the hold never turns the plate to where the lock's
            line predicts more than this many times the target.
        hold_block_s: stream length between moves in "blocks" mode.
        backlash: "software" (default), "kinesis" or "off"; see BACKLASH.

    Returns the same dict that is saved.
    """
    targets = np.atleast_1d(np.asarray(target_powers_w, dtype=float)).ravel()
    if targets.size == 0 or not np.all(targets > 0):
        raise ValueError("target_powers_w must be one or more powers above 0, "
                         "in W")
    count_time_s = float(count_time_s)
    if not count_time_s > 0:
        raise ValueError("count_time_s must be positive")
    wavelengths = np.atleast_1d(np.asarray(wavelength_nm, dtype=float)).ravel()
    n_pts = int(targets.size * wavelengths.size)
    if hold_mode not in ("continuous", "blocks", "off"):
        raise ValueError('hold_mode must be "continuous", "blocks" or "off"')
    if backlash not in ("software", "kinesis", "off"):
        raise ValueError('backlash must be "software", "kinesis" or "off"')
    if aom_channels is None:
        raise ValueError("aom_channels is required: the photodiode sits after "
                         "the AOM, so the AOM has to be held open")
    aom = np.atleast_1d(aom_channels).astype(int).tolist()
    warmup_s = float(aom_warmup_s)
    deadband = 0.5 * float(tolerance) if hold_deadband is None else float(
        hold_deadband)

    # The photodiode calibration: raises now if a wavelength is outside it,
    # and stops now if a target would saturate the photodiode.
    if str(pd_calibration).startswith("PUT THE"):
        raise ValueError(
            "No photodiode calibration: run Tisapph_pd_calibration.main() at "
            "your wavelengths, then put the file it prints in PD_CAL_FILE "
            "(or pass it as pd_calibration).")
    cal = pdm.PDCalibration.load(pd_calibration)
    ks, notes = [], []
    for wavelength in wavelengths:
        k, note = cal.k_at(wavelength)
        ks.append(k)
        notes.append(note)
    _check_levels(wavelengths, ks, notes, targets, dark_v=0.0,
                  margin_v=0.01, verbose=True)

    tb.reset_cfm()  # leaves the AOM closed, for the dark level
    kpl.init_kplotlib()
    tisapph = tb.get_server_tisapph()
    pulsegen_server = tb.get_server_pulse_streamer()
    counter_server = tb.get_server_counter()

    # The readout of confocal_stationary_count_Tisapph, without charge
    # initialization or background subtraction.
    vld_img = tb.get_virtual_laser_dict(VirtualLaserKey.IMAGING)
    readout_ns = int(nv_sig.pulse_durations.get(VirtualLaserKey.IMAGING,
                                                int(vld_img["duration"])))
    readout_laser = vld_img["physical_name"]
    tb.set_filter(nv_sig, VirtualLaserKey.IMAGING)
    readout_power = tb.set_laser_power(nv_sig, VirtualLaserKey.IMAGING)
    seq_args_string = tb.encode_seq_args(
        [0, readout_ns, readout_laser, readout_power])
    cxn = labrad.connect()

    record = {"calibrations": [], "warmup": None, "points": []}
    settings = {
        "wavelengths_nm": wavelengths.tolist(),
        "count_time_s": count_time_s,
        "readout_ns": readout_ns,
        "period_ns": None,
        "sequence": SEQUENCE,
        "tolerance": float(tolerance),
        "aom_channels": aom,
        "aom_warmup_s": warmup_s,
        "min_power_w": float(min_power_w),
        "hold_mode": hold_mode,
        "hold_mode_used": hold_mode,
        "hold_every_s": float(hold_every_s),
        "hold_ki": float(hold_ki),
        "hold_kp": float(hold_kp),
        "hold_kd": float(hold_kd),
        "hold_deadband": deadband,
        "hold_max_step": float(hold_max_step),
        "hold_max_power": float(hold_max_power),
        "hold_block_s": float(hold_block_s),
        "backlash": backlash,
        "backlash_used": backlash,
        "approach_overshoot_deg": 0.0,
        "nv_sig": str(nv_sig),
    }
    pd_record = {
        "calibration": cal.record(),
        "k_v_per_w": [float(k) for k in ks],
        "k_notes": notes,
        "dark_start_v": None,
        "dark_start_std_v": None,
        "dark_end_v": None,
        "dark_end_std_v": None,
        "backlash_saved_deg": None,
    }
    timestamp = dm.get_time_stamp()
    out_path = dm.get_file_path(__file__, timestamp,
                                "tisapph-counts-vs-power-pd")

    print("=" * 68)
    print(f"Ti:sapph COUNTS vs POWER (photodiode)   {wavelengths.size} "
          f"wavelength{'s' * (wavelengths.size > 1)} x {targets.size} power"
          f"{'s' * (targets.size > 1)}, {count_time_s:g} s of counts each")
    print("=" * 68)
    print("wavelength= " + ", ".join(f"{w:g}" for w in wavelengths) + " nm")
    print("targets   = " + ", ".join(hwp._fmt_w(p) for p in targets)
          + " transmitted toward the dichroic")
    print(f"lock      = tolerance {100 * tolerance:.3g} % of target")
    if hold_mode == "off":
        print("hold      = off: the plate stays where the lock leaves it")
    else:
        print(f"hold      = {hold_mode}, a step every {hold_every_s:g} s, "
              f"ki {hold_ki:g} kp {hold_kp:g} kd {hold_kd:g}, deadband "
              f"{100 * deadband:.3g} %, ceiling {hold_max_power:g} x target")
    print(f"readout   = {readout_ns * 1e-6:g} ms windows, {SEQUENCE}")
    print(f"AOM       = channel(s) {aom}, on from a {warmup_s:g} s warm-up "
          "to the end")
    estimate_s = (warmup_s + 60 + (wavelengths.size + 1) * (10 + settle_s)
                  + n_pts * (count_time_s + 20))
    print(f"time      = about {estimate_s / 60:.0f} min")
    if do_save:
        print(f"saving to  {out_path}")
    else:
        print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

    plot = pd = motor = None
    stopped = False
    backlash_saved = None
    t_run = time.perf_counter()
    tb.init_safe_stop()
    try:
        motor = getattr(cxn, hwp.MOTOR)
        pd = pdm.PDPowerMeter(getattr(cxn, pdm.DAQ_SERVER), cal,
                              nplc=pd_nplc, vrange=pd_vrange,
                              average_count=pd_readings)
        pd.start()

        # 0. The dark level, AOM closed.
        time.sleep(DARK_SETTLE_S)
        dark, dark_std = pd.measure_dark(DARK_S)
        pd_record["dark_start_v"], pd_record["dark_start_std_v"] = dark, dark_std
        print(f"\nphotodiode dark level {dark * 1e3:.3f} mV (+/- "
              f"{dark_std * 1e6:.0f} uV), {pd.rate():.0f} readings/s")
        if abs(dark) > DARK_MAX_V:
            print(f"  [warning] that's more than the PDA8A2's offset should "
                  f"be ({DARK_MAX_V * 1e3:g} mV): is light reaching the "
                  "photodiode with the AOM closed?")
        _check_levels(wavelengths, ks, notes, targets, dark_v=dark,
                      margin_v=0.0, verbose=False)

        # The gears' lash: Kinesis's correction off, and every move arriving
        # from above (see BACKLASH), unless asked otherwise.
        if backlash in ("software", "off"):
            if hasattr(motor, "set_backlash"):
                backlash_saved = float(motor.get_backlash())
                pd_record["backlash_saved_deg"] = backlash_saved
                motor.set_backlash(0.0)
            else:
                print("  [note] the motor server has no set_backlash, so "
                      "Kinesis's backlash correction stays on (brief flashes "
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

        if do_plot:
            plot = _SeriesPlot(wavelengths, targets)
        lock = PdHwpPowerLock(pd, motor, tolerance, 1)
        lock.overshoot_deg = overshoot

        # Before the sweep, at the LAST wavelength: the AOM on and warm,
        # then the plate calibration turn.
        cal_nm = float(wavelengths[-1])
        print(f"\n----- {cal_nm:g} nm: plate calibration -----")
        tisapph.set_wavelength_nm(cal_nm)
        pd.set_wavelength(cal_nm)
        time.sleep(settle_s)
        pulsegen_server.constant(aom, [], [])
        if warmup_s > 0:
            print(f"\nwarming the AOM up: {warmup_s:g} s with it open")
            record["warmup"], stopped = _watch_power(pd, warmup_s, plot)
        if not stopped:
            print("\ncalibrating the plate...")
            fit = lock.calibrate(min_power_w)
            record["calibrations"].append(
                {"wavelength_nm": cal_nm, "pd_k_v_per_w": float(pd.k), **fit})
            _warn_unreachable(targets, fit)

        for wavelength, k in zip(wavelengths, ks):
            if stopped:
                break
            lock.set_power(0.0)  # minimum before tuning away

            # 1. The wavelength, and the photodiode's k there.
            print(f"\n----- {wavelength:g} nm -----")
            tisapph.set_wavelength_nm(float(wavelength))
            pd.set_wavelength(float(wavelength))
            time.sleep(settle_s)

            # 2. The plate's curve here, from its minimum and a small step.
            low = (lock._u(lock.angle), lock._read())
            lock._move(lock._angle(FIRST_STEP_U))
            step = (lock._u(lock.angle), lock._read())
            line = hwp._line_through(low, step)
            if line is not None:
                lock.shape = line
            print(f"  plate at its minimum: {hwp._fmt_w(low[1])}, a step up: "
                  f"{hwp._fmt_w(step[1])}"
                  + ("" if line else " (no rise: last curve kept)"))

            # 3. Each power: lock, then count with the hold.
            for target in targets:
                if stopped or tb.safe_stop():
                    stopped = True
                    break
                pd.ensure_capacity()
                i = len(record["points"])
                print(f"\n[{i + 1:>3d}/{n_pts}] {wavelength:g} nm, target "
                      f"{hwp._fmt_w(target)}")
                result = lock.set_power(target)
                print(f"  lock    {result['status']} after {result['moves']} "
                      f"moves: plate at {result['angle_deg']:.2f} deg, "
                      f"{hwp._fmt_w(result['power_w'])}")

                hold = None
                if hold_mode != "off":
                    if result["status"] in ("above_max", "below_min"):
                        print("  hold    off for this point: the target is "
                              "out of the plate's reach")
                    else:
                        hold = PowerHold(
                            lock, pd, target, every_s=hold_every_s,
                            ki=hold_ki, kp=hold_kp, kd=hold_kd,
                            deadband=deadband, max_step=hold_max_step,
                            max_power=hold_max_power)
                if plot is not None:
                    plot.start_window(f"{i + 1}/{n_pts}: {wavelength:g} nm, "
                                      f"target {hwp._fmt_w(target)}", target,
                                      tolerance)
                start_s = time.perf_counter() - t_run
                window = _count(pulsegen_server, counter_server, pd, hold,
                                seq_args_string, count_time_s, aom,
                                readout_ns, plot, hold_mode, hold_block_s)
                settings["period_ns"] = window["period_ns"]
                if window["hold_mode"] != hold_mode:
                    hold_mode = window["hold_mode"]  # the fallback sticks
                    settings["hold_mode_used"] = hold_mode
                point = _point(target, wavelength, k, pd.dark_v, result,
                               window, readout_ns, start_s, hold, tolerance,
                               lock.angle)
                record["points"].append(point)
                _print_point(point, tolerance)
                if plot is not None:
                    plot.show_result(record["points"])
                if do_save:
                    _save(_package(timestamp, targets, record, settings,
                                   pd_record, time.perf_counter() - t_run),
                          out_path)
                stopped = window["stopped"]
        if stopped:
            print("\n[STOPPED] user interrupt")

    except KeyboardInterrupt:
        print("\ninterrupted -- saving what we have")
    except HoldFault as err:
        print(f"\n[STOPPED] {err}")
    finally:
        try:
            pulsegen_server.reset()  # closes the AOM, stops the sequence
        except Exception:
            print(traceback.format_exc())
        if pd is not None and pd.running:
            try:
                time.sleep(DARK_SETTLE_S)
                (pd_record["dark_end_v"],
                 pd_record["dark_end_std_v"]) = pd.measure_dark(DARK_S)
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
            tb.reset_cfm()  # stops the counter too
        except Exception:
            print(traceback.format_exc())
        tb.reset_safe_stop()
        cxn.disconnect()
        raw = _package(timestamp, targets, record, settings, pd_record,
                       time.perf_counter() - t_run)
        points = record["points"]
        if points:
            _print_table(points)
        _report_dark(pd_record)
        if do_save and (points or record["calibrations"]):
            fig = plot.fig if plot is not None and plot.alive else None
            _save(raw, out_path, fig)
            print(f"Saved {len(points)}/{n_pts} points to {out_path}")

    return raw


def selftest(nv_sig=None, steps_deg=(0.02, 0.1, 1.0), repeats=3,
             stream_s=20.0, move_every_s=1.0, move_deg=0.05):
    """First-day bench test of what the hold relies on:
      1. how long the plate takes to move, idle, for each step in steps_deg;
      2. the photodiode monitor's reading rate;
      3. moves every move_every_s while the Time Tagger streams the readout
         sequence for stream_s: do they still work, how long they take, and
         whether the counter and the photodiode keep up meanwhile.
    The Ti:sapph AOM opens while the sequence streams (part 3): block the
    beam before the sample if it shouldn't see light. The plate goes back to
    where it started. Returns the numbers, and says which hold_mode to use.
    """
    tb.reset_cfm()
    pulsegen_server = tb.get_server_pulse_streamer()
    counter_server = tb.get_server_counter()
    vld_img = tb.get_virtual_laser_dict(VirtualLaserKey.IMAGING)
    if nv_sig is not None:
        readout_ns = int(nv_sig.pulse_durations.get(VirtualLaserKey.IMAGING,
                                                    int(vld_img["duration"])))
    else:
        readout_ns = int(vld_img["duration"])
    seq_args_string = tb.encode_seq_args(
        [0, readout_ns, vld_img["physical_name"], 1.0])
    cxn = labrad.connect()
    report = {}
    motor = pd = None
    start = None
    try:
        motor = getattr(cxn, hwp.MOTOR)
        pd = pdm.PDPowerMeter(getattr(cxn, pdm.DAQ_SERVER), None)
        start = float(motor.get_position())
        report["start_angle_deg"] = start
        print("=" * 68)
        print("SELF-TEST: plate, photodiode, Time Tagger")
        print("=" * 68)
        if hasattr(motor, "get_backlash"):
            report["backlash_deg"] = float(motor.get_backlash())
            print(f"stage backlash correction: {report['backlash_deg']:g} deg")
        else:
            report["backlash_deg"] = None
            print("stage backlash correction: unknown (old motor server)")

        # 1. Moves, idle.
        print("\n1. plate moves, idle")
        idle = {}
        for step in steps_deg:
            times = []
            for _ in range(int(repeats)):
                for angle in (start + step, start):
                    t = time.perf_counter()
                    motor.move_to(float(angle))
                    times.append(time.perf_counter() - t)
            idle[str(step)] = times
            print(f"   {step:g} deg: median {1e3 * np.median(times):.0f} ms, "
                  f"longest {1e3 * max(times):.0f} ms")
        report["idle_move_s"] = idle

        # 2. The photodiode monitor.
        print("\n2. photodiode monitor")
        pd.start()
        time.sleep(2.0)
        pd.poll()
        _t, volts = pd.readings()
        report["pd_rate_per_s"] = pd.rate()
        report["pd_mean_v"] = float(volts.mean()) if volts.size else None
        print(f"   {pd.rate():.1f} readings/s, {volts.size} in 2 s, mean "
              f"{1e3 * volts.mean():.3f} mV (AOM closed)")

        # 3. Moves while the Time Tagger streams.
        print(f"\n3. moves every {move_every_s:g} s while the Time Tagger "
              f"streams, {stream_s:g} s (the AOM opens)")
        period_ns = float(pulsegen_server.stream_load(SEQUENCE,
                                                      seq_args_string)[0])
        first_pd = pd.mark()
        counter_server.start_tag_stream()
        pulsegen_server.stream_start(-1)
        t0 = time.perf_counter()
        collected = 0
        streaming_moves, errors = [], []
        out = True
        next_move = t0 + move_every_s
        while time.perf_counter() - t0 < stream_s:
            new = np.asarray(counter_server.read_counter_simple()).ravel()
            collected += new.size
            pd.poll()
            if time.perf_counter() >= next_move:
                next_move += move_every_s
                angle = start + (move_deg if out else 0.0)
                out = not out
                t = time.perf_counter()
                try:
                    motor.move_to(float(angle))
                    streaming_moves.append(time.perf_counter() - t)
                except Exception as err:
                    errors.append(repr(err))
                    print(f"   move failed: {err!r}")
            time.sleep(0.1)
        elapsed = time.perf_counter() - t0
        new = np.asarray(counter_server.read_counter_simple()).ravel()
        collected += new.size
        _stop_tag_stream(counter_server)
        pulsegen_server.reset()
        pd.poll()
        t_pd, _v = pd.readings(first_pd)
        in_stream = (t_pd >= t0) & (t_pd <= t0 + elapsed)
        expected = elapsed / (period_ns * 1e-9)
        report.update({
            "streaming_move_s": streaming_moves,
            "move_errors": errors,
            "readouts": int(collected),
            "readouts_expected": float(expected),
            "pd_readings_streaming": int(in_stream.sum()),
            "stream_s": float(elapsed),
        })
        idle_all = np.concatenate([np.asarray(v) for v in idle.values()])
        print(f"   moves: {len(streaming_moves)} worked, {len(errors)} "
              f"failed; median {1e3 * np.median(streaming_moves):.0f} ms "
              f"(idle median {1e3 * np.median(idle_all):.0f} ms)"
              if streaming_moves else f"   moves: all {len(errors)} failed")
        print(f"   counter: {collected} readouts of ~{expected:.0f} expected")
        print(f"   photodiode: {in_stream.sum()} readings, "
              f"{in_stream.sum() / elapsed:.1f}/s")

        ok = (not errors and streaming_moves
              and np.median(streaming_moves) < 3 * np.median(idle_all) + 0.2
              and collected >= 0.95 * expected
              and in_stream.sum() >= 0.8 * report["pd_rate_per_s"] * elapsed)
        report["verdict"] = "continuous" if ok else "blocks"
        print("\nverdict: " + (
            'hold_mode="continuous" should work' if ok else
            'use hold_mode="blocks" (moves only while the stream is paused)'))
    finally:
        try:
            pulsegen_server.reset()
        except Exception:
            print(traceback.format_exc())
        if motor is not None and start is not None:
            try:
                motor.move_to(start)
            except Exception:
                print(traceback.format_exc())
        if pd is not None:
            try:
                pd.stop()
            except Exception:
                print(traceback.format_exc())
        tb.reset_cfm()
        cxn.disconnect()
    return report


def _watch_power(pd, duration_s, plot):
    """The AOM's warm-up: the photodiode for duration_s, printing the power
    now and then. Returns the trace (binned) and whether the safe-stop key
    cut it short."""
    if plot is not None:
        plot.start_window("AOM warm-up")
    first = pd.mark()
    t0 = time.perf_counter()
    next_print = t0 + WARMUP_PRINT_S
    stopped = False
    while time.perf_counter() - t0 < duration_s:
        time.sleep(REFRESH_S)
        pd.poll()
        if tb.safe_stop():
            stopped = True
            break
        now = time.perf_counter()
        t, v = pd.readings(first)
        power = np.atleast_1d(pd.to_watts(v))
        if plot is not None and t.size:
            plot.show_window(None, None, None, t - t0, power)
        if now >= next_print and t.size:
            next_print = now + WARMUP_PRINT_S
            recent = power[t > now - WARMUP_PRINT_S]
            print(f"  {now - t0:5.0f} s   {hwp._fmt_w(recent.mean())}")
    t, v = pd.readings(first)
    t_bins, v_bins = pdm.binned(t - t0, v, WARMUP_SAVE_BIN_S)
    return {"time_s": t_bins.tolist(), "pd_volts": v_bins.tolist(),
            "power_w": np.atleast_1d(pd.to_watts(v_bins)).tolist()}, stopped


def _count(pulsegen_server, counter_server, pd, hold, seq_args_string,
           count_time_s, aom, readout_ns, plot, hold_mode, block_s):
    """One stationary count of count_time_s with the photodiode read all
    through it and, given a hold, the hold running (continuous, or between
    blocks). Returns the counts of each readout, the photodiode's readings
    with times from the start of the counts, the sequence's period, the
    pauses, the hold mode it ended in, and whether the safe-stop key cut it
    short."""
    chunks = []
    state = {"collected": 0, "period_ns": None}
    stopped = False
    pauses = []
    mode = hold_mode if hold is not None else "off"

    def collect():
        new = np.asarray(counter_server.read_counter_simple(),
                         dtype=np.int64).ravel()
        if new.size:
            chunks.append(new)
            state["collected"] += new.size

    def start_stream():
        state["period_ns"] = float(pulsegen_server.stream_load(
            SEQUENCE, seq_args_string)[0])
        counter_server.start_tag_stream()
        pulsegen_server.stream_start(-1)  # runs until stopped

    def pause_stream():
        collect()
        _stop_tag_stream(counter_server)
        pulsegen_server.constant(aom, [], [])  # the AOM stays open

    # At least four chances to correct per count, in "blocks" mode.
    block_s = min(float(block_s), max(count_time_s / 4.0, 2.0))
    first_pd = pd.mark()
    start_stream()
    num_readouts = max(1, int(round(count_time_s
                                    / (state["period_ns"] * 1e-9))))
    t0 = time.perf_counter()
    if hold is not None:
        hold.begin(t0)
    give_up_s = 1.5 * count_time_s + COUNT_GRACE_S
    next_refresh = t0 + REFRESH_S
    next_block = t0 + block_s
    paused_s = 0.0
    while state["collected"] < num_readouts:
        loop_start = time.perf_counter()
        collect()
        pd.poll()
        now = time.perf_counter()
        if mode == "continuous":
            try:
                hold.update(now)
            except HoldMoveError as err:
                print(f"  [hold] the plate didn't move while the Time Tagger "
                      f"streamed ({err}); from here on it moves between "
                      "blocks of counts")
                mode = "blocks"
                next_block = now
        if (mode == "blocks" and now >= next_block
                and state["collected"] < num_readouts):
            t_pause = time.perf_counter()
            pause_stream()
            pd.poll()
            # With the Time Tagger idle. A failure here is a motor problem.
            # A move that failed mid-way may have left the plate elsewhere.
            hold.lock.angle = float(hold.lock.motor.get_position())
            hold.update(time.perf_counter(), force=True)
            start_stream()
            t_resume = time.perf_counter()
            pauses.append([t_pause - t0, t_resume - t0])
            paused_s += t_resume - t_pause
            next_block = t_resume + block_s
        now = time.perf_counter()
        if now >= next_refresh:
            next_refresh = now + REFRESH_S
            if tb.safe_stop():
                stopped = True
                break
            if plot is not None:
                t_pd, v_pd = pd.readings(first_pd)
                plot.show_window(_join(chunks), state["period_ns"], readout_ns,
                                 t_pd - t0, np.atleast_1d(pd.to_watts(v_pd)),
                                 None if hold is None else hold.move_times(t0))
        if now - t0 - paused_s > give_up_s:
            raise RuntimeError(
                f"Only {state['collected']} of {num_readouts} readouts came "
                f"back from the counter in {now - t0 - paused_s:.0f} s: is it "
                "getting the pulse streamer's gates?")
        time.sleep(max(0.0, loop_start + LOOP_S - time.perf_counter()))

    _stop_tag_stream(counter_server)
    t_end = time.perf_counter()
    # Straight back to holding the AOM open for the next lock, so it never
    # goes off (the sequence kept it on till now).
    pulsegen_server.constant(aom, [], [])
    pd.poll()
    counts = _join(chunks)[:num_readouts]
    t_pd, v_pd = pd.readings(first_pd)
    if plot is not None:
        plot.show_window(counts, state["period_ns"], readout_ns, t_pd - t0,
                         np.atleast_1d(pd.to_watts(v_pd)),
                         None if hold is None else hold.move_times(t0))
    return {
        "counts": counts,
        "period_ns": state["period_ns"],
        "pd_time_s": t_pd - t0,
        "pd_volts": v_pd,
        "t_end_s": t_end - t0,
        "pauses": pauses,
        "hold_mode": hold_mode if hold is None else mode,
        "complete": counts.size == num_readouts,
        "stopped": stopped,
    }


def _stop_tag_stream(counter_server):
    """Stop the counter's tag stream, or reset the counter if its server
    has no stop_tag_stream setting."""
    try:
        stop = counter_server.stop_tag_stream
    except AttributeError:
        stop = counter_server.reset
    stop()


def _join(chunks):
    return (np.concatenate(chunks) if chunks
            else np.zeros(0, dtype=np.int64))


def _point(target_w, wavelength_nm, k, dark_v, result, window, readout_ns,
           start_s, hold, tolerance, angle_end):
    """Everything about one point, as saved."""
    counts = window["counts"]
    rate = counts / (readout_ns * 1e-9) / 1e3  # kcps, readout by readout
    n_blocks = min(NUM_BLOCKS, rate.size)
    blocks = (np.array([b.mean() for b in np.array_split(rate, n_blocks)])
              if n_blocks else np.zeros(0))
    error = (blocks.std(ddof=1) / np.sqrt(n_blocks) if n_blocks >= 2
             else np.nan)

    # The photodiode during the counts: pauses ("blocks" mode) left out.
    t = np.asarray(window["pd_time_s"], dtype=float)
    v = np.asarray(window["pd_volts"], dtype=float)
    during = (t >= 0) & (t <= window["t_end_s"])
    for a, b in window["pauses"]:
        during &= ~((t >= a) & (t <= b))
    power = (v - dark_v) / k
    p_c, t_c = power[during], t[during]
    drift = np.nan
    if t_c.size and t_c[-1] - t_c[0] >= 2 * DRIFT_WINDOW_S:
        drift = (p_c[t_c > t_c[-1] - DRIFT_WINDOW_S].mean()
                 / p_c[t_c < t_c[0] + DRIFT_WINDOW_S].mean() - 1)
    # Judged on 1 s means, the hold's own averaging: single readings carry
    # the photodiode's noise, which is large at the lowest signals.
    _t_1s, p_1s = pdm.binned(t_c, p_c, 1.0)
    within = (float(np.mean(np.abs(p_1s / target_w - 1) <= tolerance))
              if p_1s.size else np.nan)
    t_bins, v_bins = pdm.binned(t, v, PD_SAVE_BIN_S)
    return {
        "target_power_w": float(target_w),
        "wavelength_nm": float(wavelength_nm),
        # the photodiode's volts above dark per W at this wavelength
        "pd_k_v_per_w": float(k),
        "pd_dark_v": float(dark_v),
        "lock_status": result["status"],
        "lock_moves": int(result["moves"]),
        "plate_angle_deg": float(result["angle_deg"]),
        "plate_angle_end_deg": float(angle_end),
        "lock_power_w": float(result["power_w"]),
        "lock_tries": {"angle_deg": list(result["angles_deg"]),
                       "power_w": list(result["powers_w"])},
        "start_s": float(start_s),
        "count_time_s": float(counts.size * window["period_ns"] * 1e-9),
        "complete": bool(window["complete"]),
        "counts": counts.tolist(),
        "count_rate_kcps": float(rate.mean()) if rate.size else np.nan,
        "count_rate_err_kcps": float(error),
        "block_rates_kcps": blocks.tolist(),
        # the photodiode over the count, in bins of PD_SAVE_BIN_S, in s from
        # the start of the counts (negative before)
        "pd_time_s": t_bins.tolist(),
        "pd_volts": v_bins.tolist(),
        "pd_power_w": ((v_bins - dark_v) / k).tolist(),
        "pd_readings": int(p_c.size),
        "pd_saturated": bool(np.any(v[during] >= pdm.SATURATION_V)),
        "power_w": float(p_c.mean()) if p_c.size else np.nan,
        "power_std_w": (float(p_c.std(ddof=1)) if p_c.size > 1 else np.nan),
        # the scatter of 1 s means: what the hold works against
        "power_std_1s_w": (float(p_1s.std(ddof=1)) if p_1s.size > 1
                           else np.nan),
        # the power over the last DRIFT_WINDOW_S of the counts against the
        # first, minus 1
        "power_drift": float(drift),
        # fraction of the count's 1 s power means within tolerance of the
        # target
        "frac_within_tolerance": within,
        "hold_mode": window["hold_mode"],
        "hold_moves": 0 if hold is None else int(hold.moves),
        "hold": None if hold is None else hold.record(),
        # stream pauses for plate moves ("blocks" mode), s from the start
        "pauses": [list(p) for p in window["pauses"]],
    }


def _print_point(point, tolerance):
    note = "" if point["complete"] else "   (cut short)"
    print(f"  counts  {point['count_time_s']:.0f} s: "
          f"{point['count_rate_kcps']:.4g} kcps +/- "
          f"{point['count_rate_err_kcps']:.2g}{note}")
    spread = 100 * point["power_std_w"] / point["power_w"]
    line = (f"  power   {hwp._fmt_w(point['power_w'])} during the counts, "
            f"+/- {spread:.2f} %, {100 * point['frac_within_tolerance']:.0f} % "
            f"of 1 s means within {100 * tolerance:g} %")
    if np.isfinite(point["power_drift"]):
        line += (f", {100 * point['power_drift']:+.2f} % from the first "
                 f"{DRIFT_WINDOW_S:g} s to the last")
    print(line)
    if point["hold"] is not None:
        actions = point["hold"]["action"]
        faults = actions.count("fault")
        print(f"  hold    {point['hold_moves']} moves ({point['hold_mode']})"
              + (f", {faults} steps with too little light" if faults else "")
              + (", photodiode SATURATED" if point["pd_saturated"] else ""))


def _print_table(points):
    print(f"\n{'nm':>7s} {'target':>11s} {'power during counts':>24s} "
          f"{'in tol':>7s} {'count rate (kcps)':>22s}   lock / hold")
    for p in points:
        spread = 100 * p["power_std_w"] / p["power_w"]
        note = "" if p["complete"] else "  (cut short)"
        print(f"{p['wavelength_nm']:7g} "
              f"{hwp._fmt_w(p['target_power_w']):>11s} "
              f"{hwp._fmt_w(p['power_w']):>13s} +/- {spread:4.2f} % "
              f"{100 * p['frac_within_tolerance']:6.0f}% "
              f"{p['count_rate_kcps']:>12.4g} +/- "
              f"{p['count_rate_err_kcps']:<7.2g}  {p['lock_status']} / "
              f"{p['hold_moves']} moves{note}")


def _report_dark(pd_record):
    start, end = pd_record["dark_start_v"], pd_record["dark_end_v"]
    if start is None or end is None:
        return
    print(f"photodiode dark level: {1e3 * start:.3f} mV at the start, "
          f"{1e3 * end:.3f} mV at the end")
    if abs(end - start) > DARK_DRIFT_WARN_V:
        print(f"  [warning] it moved by {1e3 * (end - start):+.3f} mV: at the "
              "lowest signals (pellicle's reflection minimum) that is a "
              "few % of the power. The raw volts are saved, so the points "
              "can be redone with a dark level interpolated in time.")


def _check_levels(wavelengths, ks, notes, targets, dark_v, margin_v,
                  verbose):
    """Stop if a target would take the photodiode near saturation; warn if
    one is so small that the dark level's drift matters. With verbose, print
    k and the levels at each wavelength."""
    top = PD_HEADROOM * pdm.SATURATION_V
    too_high, too_low = [], []
    if verbose:
        print(f"\n{'nm':>8s} {'k (V/W)':>11s} {'photodiode at the targets':>27s}")
    for wavelength, k, note in zip(wavelengths, ks, notes):
        v_low = k * targets.min()
        v_high = k * targets.max() + dark_v + margin_v
        if v_high > top:
            too_high.append((wavelength, v_high))
        if v_low < PD_LOW_SIGNAL_V:
            too_low.append((wavelength, v_low))
        if verbose:
            print(f"{wavelength:8.2f} {k:11.5g} {1e3 * v_low:11.2f} to "
                  f"{1e3 * k * targets.max():8.2f} mV"
                  + ("   (interpolated)" if note else ""))
    if too_high:
        raise ValueError(
            "These wavelengths would take the photodiode above "
            f"{top:.2f} V at the highest target (it saturates at "
            f"{pdm.SATURATION_V:g} V): "
            + ", ".join(f"{w:g} nm ({v:.2f} V)" for w, v in too_high)
            + ". Lower the targets there, or attenuate the photodiode and "
            "recalibrate it.")
    if too_low and verbose:
        print("  [warning] at " + ", ".join(f"{w:g} nm" for w, _ in too_low)
              + f" the lowest target gives under {PD_LOW_SIGNAL_V * 1e3:g} mV "
              "on the photodiode, so a drift of its dark level by tenths of "
              "a mV is several % of the power there.")


def _warn_unreachable(targets, fit):
    """Say which targets the plate can't reach, from its calibration."""
    full, lowest = fit["full_power_w"], fit["minimum_power_w"]
    for target in np.unique(targets):
        if target > full:
            print(f"  [warning] {hwp._fmt_w(target)} is above what full "
                  f"transmission gives, {hwp._fmt_w(full)}, at this "
                  "wavelength")
        elif target < lowest:
            print(f"  [warning] {hwp._fmt_w(target)} is below what the PBS "
                  f"still passes at the minimum, {hwp._fmt_w(lowest)}")


def _package(timestamp, targets, record, settings, pd_record, elapsed_s):
    """One flat dict with everything needed to re-analyse offline."""
    points = record["points"]
    return {
        "timestamp": timestamp,
        "routine": "tisapph_counts_vs_power_pd",
        "power_monitor": f"PDA8A2 photodiode, {pdm.DAQ_SERVER} monitor",
        "motor": hwp.MOTOR,
        # every power asked for, in order, at each wavelength
        "target_power_w": targets.tolist(),
        "points_completed": len(points),
        # one entry per point measured; powers transmitted toward the
        # dichroic
        "wavelength_nm": [p["wavelength_nm"] for p in points],
        "power_w": [p["power_w"] for p in points],
        "power_std_w": [p["power_std_w"] for p in points],
        "count_rate_kcps": [p["count_rate_kcps"] for p in points],
        "count_rate_err_kcps": [p["count_rate_err_kcps"] for p in points],
        "lock_status": [p["lock_status"] for p in points],
        "frac_within_tolerance": [p["frac_within_tolerance"] for p in points],
        "hold_moves": [p["hold_moves"] for p in points],
        # everything about each point
        "points": points,
        # the plate calibration turn: its readings and the fitted curve
        "calibrations": record["calibrations"],
        # the photodiode during the AOM warm-up, in s from its start
        "warmup": record["warmup"],
        # dark levels, k per wavelength, the calibration used, DAQ settings
        "photodiode": pd_record,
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


class _SeriesPlot:
    """Left: the count rate and the photodiode power during the count in
    progress (or the AOM warm-up), against time; triangles mark the hold's
    plate moves. Right: each point's count rate against its power, and with
    several wavelengths, below that, the map of count rate over wavelength
    and target power."""

    def __init__(self, wavelengths, targets):
        self.fig = plt.figure(figsize=(12, 7), constrained_layout=True)
        grid = self.fig.add_gridspec(2, 2)
        self.ax_counts = self.fig.add_subplot(grid[0, 0])
        self.ax_power = self.fig.add_subplot(grid[1, 0],
                                             sharex=self.ax_counts)
        mapped = len(wavelengths) > 1
        self.ax_result = self.fig.add_subplot(grid[0, 1] if mapped
                                              else grid[:, 1])
        self.ax_map = None
        if mapped:
            self._start_map(self.fig.add_subplot(grid[1, 1]), wavelengths,
                            targets)
        (self.counts_line,) = self.ax_counts.plot([], [], "-", lw=0.8)
        (self.power_line,) = self.ax_power.plot([], [], "-", lw=0.8)
        (self.move_marks,) = self.ax_power.plot([], [], "v", color="C3",
                                                ms=6, label="plate moved")
        # the target, then the edges of its tolerance band
        self.target_lines = [
            self.ax_power.axhline(0, color="C1", lw=1, ls=ls, visible=False)
            for ls in ("--", ":", ":")
        ]
        self.ax_counts.set_ylabel("count rate (kcps)")
        self.ax_counts.tick_params(labelbottom=False)
        self.ax_power.set_xlabel("time (s)")
        self.ax_power.set_ylabel("power before the dichroic (mW)")
        self._label_result()
        self.title = ""
        self.alive = True
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        plt.show(block=False)

    def start_window(self, title, target_w=None, tolerance=0.0):
        """Clear the left panels for a new count (or the warm-up)."""
        if not self.alive:
            return
        self.title = title
        self.counts_line.set_data([], [])
        self.power_line.set_data([], [])
        self.move_marks.set_data([], [])
        self.ax_counts.set_title(title)
        self.ax_power.set_title("")
        for line, factor in zip(self.target_lines,
                                (1, 1 - tolerance, 1 + tolerance)):
            if target_w is None:
                line.set_visible(False)
            else:
                level = 1e3 * target_w * factor
                line.set_ydata([level, level])
                line.set_visible(True)
        for ax in (self.ax_counts, self.ax_power):
            ax.set_autoscale_on(True)  # a new window: follow its data
        self._draw()

    def show_window(self, counts, period_ns, readout_ns, pd_t, pd_w,
                    move_t=None):
        """Redraw the left panels: counts (None during the warm-up), the
        photodiode power so far (W), and the plate moves."""
        if not self.alive:
            return
        if counts is not None and counts.size:
            rate = counts / (readout_ns * 1e-9) / 1e3
            t = (np.arange(counts.size) + 1) * period_ns * 1e-9
            self.counts_line.set_data(*_binned(t, rate))
            self.ax_counts.set_title(f"{self.title}   {rate.mean():.4g} kcps "
                                     "so far")
        pd_t = np.asarray(pd_t, dtype=float)
        if pd_t.size:
            power_mw = 1e3 * np.asarray(pd_w, dtype=float)
            self.power_line.set_data(*_binned(pd_t, power_mw))
            recent = power_mw[pd_t > pd_t[-1] - REFRESH_S]
            self.ax_power.set_title(f"now {hwp._fmt_w(1e-3 * recent.mean())}")
            if move_t:
                self.move_marks.set_data(
                    move_t, np.interp(move_t, pd_t, power_mw))
        for ax in (self.ax_counts, self.ax_power):
            ax.relim(visible_only=True)
            ax.autoscale_view()  # leaves alone axes the user zoomed or panned
        self._draw()

    def show_result(self, points):
        """Redraw the right panel: count rate against power, a colour per
        wavelength; x marks a lock that didn't end "ok"."""
        if not self.alive:
            return
        ax = self.ax_result
        ax.cla()
        wavelengths = sorted({p["wavelength_nm"] for p in points})
        for k, wavelength in enumerate(wavelengths):
            here = [p for p in points if p["wavelength_nm"] == wavelength]
            ok = [p for p in here if p["lock_status"] == "ok"]
            off = [p for p in here if p["lock_status"] != "ok"]
            for group, fmt, label in ((ok, "o", f"{wavelength:g} nm"),
                                      (off, "x", f"{wavelength:g} nm, lock "
                                                 "not ok")):
                if group:
                    ax.errorbar([1e3 * p["power_w"] for p in group],
                                [p["count_rate_kcps"] for p in group],
                                xerr=[1e3 * p["power_std_w"] for p in group],
                                yerr=[p["count_rate_err_kcps"]
                                      for p in group],
                                fmt=fmt, color=f"C{k % 10}", capsize=3,
                                label=label)
        self._label_result()
        if len(wavelengths) > 1 or any(p["lock_status"] != "ok"
                                       for p in points):
            ax.legend(fontsize=8)
        if self.ax_map is not None:
            self._show_map(points)
        self._draw()

    def _start_map(self, ax, wavelengths, targets):
        """The empty map: a cell for each wavelength (x) and target power
        (y), in increasing order along each."""
        self.ax_map = ax
        n_w, n_t = len(wavelengths), len(targets)
        by_w = np.argsort(wavelengths, kind="stable")
        by_t = np.argsort(targets, kind="stable")
        self.map_col = np.empty(n_w, int)
        self.map_col[by_w] = np.arange(n_w)
        self.map_row = np.empty(n_t, int)
        self.map_row[by_t] = np.arange(n_t)
        self.map_image = ax.imshow(np.full((n_t, n_w), np.nan),
                                   origin="lower", aspect="auto",
                                   interpolation="nearest", cmap="viridis")
        self.fig.colorbar(self.map_image, ax=ax, label="count rate (kcps)")
        (self.map_marks,) = ax.plot([], [], "x", color="r", ms=8, mew=2)
        for axis, values, scale in ((ax.xaxis, np.asarray(wavelengths), 1),
                                    (ax.yaxis, np.asarray(targets), 1e3)):
            ticks = np.arange(0, values.size,
                              max(1, int(np.ceil(values.size / 10))))
            axis.set_ticks(ticks)
            axis.set_ticklabels([f"{scale * v:g}"
                                 for v in np.sort(values)[ticks]])
        ax.set_xlabel("wavelength (nm)")
        ax.set_ylabel("target power (mW)")
        ax.set_title("count rate map")

    def _show_map(self, points):
        """Colour in the cells measured so far."""
        n_t = self.map_row.size
        cells = np.full((n_t, self.map_col.size), np.nan)
        marks = []
        for k, point in enumerate(points):
            row, col = self.map_row[k % n_t], self.map_col[k // n_t]
            cells[row, col] = point["count_rate_kcps"]
            if point["lock_status"] != "ok":
                marks.append((col, row))
        self.map_image.set_data(cells)
        if np.isfinite(cells).any():
            self.map_image.set_clim(np.nanmin(cells), np.nanmax(cells))
        self.map_marks.set_data(*(np.transpose(marks) if marks
                                  else ([], [])))

    def _label_result(self):
        self.ax_result.set_xlabel("power before the dichroic (mW)")
        self.ax_result.set_ylabel("count rate (kcps)")
        self.ax_result.set_title("count rate vs. power")

    def _on_key(self, event):
        # a: follow the data again, after a zoom or pan fixed the axes
        if event.key == "a":
            for ax in (self.ax_counts, self.ax_power, self.ax_result):
                ax.set_autoscale_on(True)

    def _draw(self):
        # Draw and let the window catch up, without plt.pause, which raises
        # the window every time and so takes the focus off the console.
        if not plt.fignum_exists(self.fig.number):
            self.alive = False
            print("  plot window closed -- still measuring")
            return
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


def _binned(x, y):
    """x, y averaged in neighbouring groups down to at most MAX_PLOT_POINTS
    points, for drawing."""
    x = np.asarray(x)
    y = np.asarray(y)
    k = int(np.ceil(y.size / MAX_PLOT_POINTS))
    if k <= 1:
        return x, y
    n = y.size // k * k
    return (x[:n].reshape(-1, k).mean(axis=1),
            y[:n].reshape(-1, k).mean(axis=1))