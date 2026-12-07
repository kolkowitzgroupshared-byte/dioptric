# """
# tisapph_power_vs_wavelength

# Ti:sapph power vs. wavelength, read with the cryo setup's PM100D through the
# power_meter_THOR_pm100d_cryo server.

# For each wavelength: tune the Ti:sapph, set the power meter's correction
# wavelength to the same value (the sensor's response depends on wavelength, so
# readings are only right when the two match), wait for both to settle, then
# take a run of readings.

# Reuses what the resonance routines already do: the Ti:sapph is tuned with
# tb.get_server_tisapph().set_wavelength_nm(), data goes through data_manager
# into this routine's folder (one file, rewritten every SAVE_EVERY points and at
# the end, so an interrupt leaves usable data), and the usual safe-stop key ends
# the scan early.

# LIGHT PATH
# ----------
# The Ti:sapph is gated by its AOM, which the pulse streamer drives on channel
# TISAPPH_AOM_CHANNEL, and the AOM stays closed unless something holds it open.
# If the meter sits after the AOM, pass aom_channels=[TISAPPH_AOM_CHANNEL]: the
# scan holds the channel high the same way do_pulse_gen_constant does, and
# resets the pulse streamer at the end, which closes it again. If the meter
# sits before the AOM, leave aom_channels as None, so the sample isn't lit for
# the whole scan. Either way the scan checks for light on the meter before it
# starts, so a closed shutter or AOM stops it at once instead of after a whole
# scan of dark readings.

# Check the sensor head's maximum power (the power meter's startup log names
# the head) against what the Ti:sapph delivers at that spot before putting the
# meter in the beam.
# """

# import time
# import traceback

# import labrad
# import matplotlib.pyplot as plt
# import numpy as np

# import utils.kplotlib as kpl
# import utils.tool_belt as tb
# from utils import data_manager as dm

# POWER_METER = "power_meter_THOR_pm100d_cryo"

# # Pulse streamer digital channel that opens the Ti:sapph AOM, the one
# # do_pulse_gen_constant opens.
# TISAPPH_AOM_CHANNEL = 3

# # Rewrite the data file every this many points, and at the end. Each save is
# # a complete file, so this only bounds what an outright crash can lose.
# SAVE_EVERY = 25


# def main(
#     wavelength_start_nm,
#     wavelength_stop_nm,
#     num_steps=600,
#     num_readings=100,
#     average_count=50,
#     power_range_w=None,
#     settle_s=2,
#     aom_channels=None,
#     min_power_w=10e-9,
#     do_plot=True,
#     do_save=True,
# ):
#     """Sweep the Ti:sapph and read its power at every wavelength.

#     Args:
#         wavelength_start_nm, wavelength_stop_nm, num_steps: the sweep, taken
#             in order, both ends included.
#         num_readings: power readings per wavelength, at least 2 so each point
#             has a scatter.
#         average_count: samples the meter averages into each reading, about
#             3 ms each on the PM100D.
#         power_range_w: fix the meter's range for the whole scan instead of
#             autoranging, so no range switch lands inside a run of readings.
#             The meter takes the smallest of its ranges that covers this power
#             (W), and goes back to autoranging at the end. None autoranges.
#             Needs the server's set_power_range, get_auto_range and
#             set_auto_range settings.
#         settle_s: wait after each wavelength change, for the Ti:sapph and the
#             meter's autoranging.
#         aom_channels: pulse streamer digital channel(s) of the Ti:sapph AOM,
#             held high to keep it open for the scan. None leaves the AOM alone,
#             for a meter that sits before it.
#         min_power_w: the light check. Less than this on the meter at the first
#             wavelength stops the run before it starts. Lower it for a strongly
#             attenuated beam.

#     Returns the same dict that is saved.
#     """
#     wavelengths = np.linspace(float(wavelength_start_nm),
#                               float(wavelength_stop_nm), int(num_steps))
#     n_pts = int(wavelengths.size)
#     num_readings = int(num_readings)
#     if num_readings < 2:
#         raise ValueError("num_readings must be at least 2, for a scatter")
#     aom = ([] if aom_channels is None
#            else np.atleast_1d(aom_channels).astype(int).tolist())

#     tb.reset_cfm()
#     kpl.init_kplotlib()
#     tisapph = tb.get_server_tisapph()
#     pulsegen_server = tb.get_server_pulse_streamer()
#     cxn = labrad.connect()

#     meter_wavelengths = np.full(n_pts, np.nan)
#     powers = np.full((n_pts, num_readings), np.nan)
#     times = np.full((n_pts, num_readings), np.nan)
#     timestamp = dm.get_time_stamp()
#     out_path = dm.get_file_path(__file__, timestamp,
#                                 "tisapph-power-vs-wavelength")

#     print("=" * 68)
#     print(f"Ti:sapph POWER vs WAVELENGTH   {wavelengths[0]:.3f} -> "
#           f"{wavelengths[-1]:.3f} nm, {n_pts} points")
#     print("=" * 68)
#     print(f"readings  = {num_readings} per point   settle = {settle_s} s")
#     print(f"AOM       = "
#           f"{'held open on channel(s) ' + str(aom) if aom else 'left alone'}")
#     if do_save:
#         print(f"saving to  {out_path}")
#     else:
#         print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

#     fig = axes = None
#     points_done = 0
#     fixed_range_w = None  # the range the meter fixed, once it has
#     t0 = time.time()
#     tb.init_safe_stop()
#     try:
#         pm = getattr(cxn, POWER_METER)
#         # Fail now, not at point 437, if the sensor doesn't cover the sweep.
#         pm.set_wavelength(float(wavelengths.max()))
#         pm.set_wavelength(float(wavelengths.min()))
#         average_count = pm.set_average_count(int(average_count))
#         print(f"meter     = averaging {average_count} samples per reading")
#         if power_range_w is not None:
#             try:
#                 set_power_range = pm.set_power_range
#             except AttributeError:
#                 raise RuntimeError(
#                     f"{POWER_METER} has no set_power_range setting: restart it "
#                     "from the updated server file, or run with "
#                     "power_range_w=None to autorange."
#                 ) from None
#             fixed_range_w = set_power_range(float(power_range_w))
#             print(f"range     = fixed at {fixed_range_w * 1e3:.4g} mW "
#                   f"(asked for {power_range_w * 1e3:.4g} mW)")
#         else:
#             print("range     = autoranging")
#         if aom:
#             # Digital channels high, no analog outputs, as in
#             # do_pulse_gen_constant.
#             pulsegen_server.constant(aom, [], [])

#         # Light check: is the Ti:sapph reaching the meter at all?
#         tisapph.set_wavelength_nm(float(wavelengths[0]))
#         pm.set_wavelength(float(wavelengths[0]))
#         time.sleep(settle_s)
#         first = pm.get_power()
#         if first < min_power_w:
#             raise RuntimeError(
#                 f"Only {first:.3g} W on the meter at {wavelengths[0]:.3f} nm, "
#                 f"below min_power_w = {min_power_w:.3g} W: the Ti:sapph light "
#                 "isn't reaching it. Check the shutter, that the meter is in "
#                 "the beam, and, if it sits after the AOM, aom_channels."
#             )
#         if fixed_range_w is not None and pm.get_auto_range():
#             raise RuntimeError(
#                 "The meter went back to autoranging after a reading, so the "
#                 "range won't stay fixed. Check how the server's get_power "
#                 "reads: MEAS:POW? may reconfigure the meter, READ? doesn't."
#             )
#         print(f"light     = {first * 1e3:.4g} mW at {wavelengths[0]:.3f} nm\n")

#         if do_plot:
#             fig, axes = _build_figure()
#         t0 = time.time()
#         for i, wavelength in enumerate(wavelengths):
#             if tb.safe_stop():
#                 print("\n[STOPPED] user interrupt")
#                 break
#             tisapph.set_wavelength_nm(float(wavelength))
#             meter_wavelengths[i] = pm.set_wavelength(float(wavelength))
#             time.sleep(settle_s)
#             for k in range(num_readings):
#                 powers[i, k] = pm.get_power()
#                 times[i, k] = time.time() - t0
#             points_done = i + 1

#             mean = powers[i].mean()
#             spread = 100 * powers[i].std(ddof=1) / abs(mean)
#             left = (time.time() - t0) / points_done * (n_pts - points_done)
#             print(f"  [{points_done:>4d}/{n_pts}] {wavelength:8.3f} nm   "
#                   f"{mean * 1e3:9.4f} mW  +/- {spread:5.2f} %   "
#                   f"~{left / 60:.0f} min left")
#             if do_plot:
#                 _update_figure(axes, wavelengths[:points_done],
#                                powers[:points_done])
#             if do_save and points_done % SAVE_EVERY == 0:
#                 _save(_package(timestamp, wavelengths, meter_wavelengths,
#                                powers, times, points_done, average_count,
#                                fixed_range_w, settle_s, aom,
#                                time.time() - t0), out_path)

#     except KeyboardInterrupt:
#         print("\ninterrupted -- saving what we have")
#     finally:
#         if aom:
#             try:
#                 pulsegen_server.reset()  # closes the AOM, as in
#             except Exception:            # do_pulse_gen_constant
#                 print(traceback.format_exc())
#         if fixed_range_w is not None:
#             try:
#                 pm.set_auto_range(True)  # leave the meter autoranging
#             except Exception:
#                 print(traceback.format_exc())
#         tb.reset_cfm()
#         tb.reset_safe_stop()
#         cxn.disconnect()
#         raw = _package(timestamp, wavelengths, meter_wavelengths, powers,
#                        times, points_done, average_count, fixed_range_w,
#                        settle_s, aom, time.time() - t0)
#         if do_save and points_done:
#             _save(raw, out_path, fig)
#             print(f"\nSaved {points_done}/{n_pts} points to {out_path}")

#     return raw


# def _package(timestamp, wavelengths, meter_wavelengths, powers, times,
#              points_done, average_count, fixed_range_w, settle_s, aom,
#              elapsed_s):
#     """One flat dict with everything needed to re-analyse offline. Points
#     not measured are NaN."""
#     mean = np.full(wavelengths.size, np.nan)
#     std = np.full(wavelengths.size, np.nan)
#     mean[:points_done] = powers[:points_done].mean(axis=1)
#     std[:points_done] = powers[:points_done].std(axis=1, ddof=1)
#     return {
#         "timestamp": timestamp,
#         "routine": "tisapph_power_vs_wavelength",
#         "power_meter": POWER_METER,
#         "wavelength_nm": wavelengths.tolist(),
#         "meter_wavelength_nm": meter_wavelengths.tolist(),
#         "mean_power_w": mean.tolist(),
#         "std_power_w": std.tolist(),
#         "powers_w": powers.tolist(),
#         "reading_times_s": times.tolist(),
#         "points_completed": int(points_done),
#         "num_readings": int(powers.shape[1]),
#         "average_count": int(average_count),
#         # the meter's fixed range in W, or None if it was autoranging
#         "power_range_w": (None if fixed_range_w is None
#                           else float(fixed_range_w)),
#         "settle_s": float(settle_s),
#         "aom_channels": list(aom),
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
#     fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
#     return fig, axes


# def _update_figure(axes, wavelengths, powers):
#     """Redraw from scratch: mean power with the readings' scatter as error
#     bars, and that scatter relative to the mean, which picks out unstable
#     spots such as mode hops."""
#     mean = powers.mean(axis=1)
#     std = powers.std(axis=1, ddof=1)
#     for ax in axes:
#         ax.cla()
#     axes[0].errorbar(wavelengths, mean * 1e3, yerr=std * 1e3, fmt=".",
#                      capsize=2)
#     axes[0].set_ylabel("Ti:sapph power (mW)")
#     axes[0].set_title("Ti:sapph power vs. wavelength")
#     axes[1].plot(wavelengths, 100 * std / np.abs(mean), ".")
#     axes[1].set_ylabel("scatter (% of mean)")
#     axes[1].set_xlabel("wavelength (nm)")
#     axes[0].figure.tight_layout()  # after the labels exist, so none is cut off
#     plt.pause(0.01)


# if __name__ == "__main__":
#     main(
#         wavelength_start_nm=695.0,
#         wavelength_stop_nm=925.0,
#         num_steps=230,
#         # Meter after the AOM: hold it open. Meter before it: None.
#         aom_channels=[TISAPPH_AOM_CHANNEL],
#         # A fixed range covering 200 mW instead of autoranging; None to
#         # autorange.
#         power_range_w=None,
#     )
#     plt.show()













#### Version with the AOM warmup time

"""
tisapph_power_vs_wavelength

Ti:sapph power vs. wavelength, read with the cryo setup's PM100D through the
power_meter_THOR_pm100d_cryo server.

For each wavelength: tune the Ti:sapph, set the power meter's correction
wavelength to the same value (the sensor's response depends on wavelength, so
readings are only right when the two match), wait for both to settle, then
take a run of readings.

Reuses what the resonance routines already do: the Ti:sapph is tuned with
tb.get_server_tisapph().set_wavelength_nm(), data goes through data_manager
into this routine's folder (one file, rewritten every SAVE_EVERY points and at
the end, so an interrupt leaves usable data), and the usual safe-stop key ends
the scan early.

LIGHT PATH
----------
The Ti:sapph is gated by its AOM, which the pulse streamer drives on channel
TISAPPH_AOM_CHANNEL, and the AOM stays closed unless something holds it open.
If the meter sits after the AOM, pass aom_channels=[TISAPPH_AOM_CHANNEL]: the
scan holds the channel high the same way do_pulse_gen_constant does, and
resets the pulse streamer at the end, which closes it again. If the meter
sits before the AOM, leave aom_channels as None, so the sample isn't lit for
the whole scan. Either way the scan checks for light on the meter before it
starts, so a closed shutter or AOM stops it at once instead of after the
warm-up and a whole scan of dark readings.

AOM WARM-UP
-----------
The AOM's transmission drifts while it comes up to its working temperature.
So with aom_channels set, after the light check and before the first point,
the scan holds the AOM open for aom_warmup_s at the first wavelength, as
confocal_tisapph_counts_vs_power does (tisapph_power_vs_time shows how long
the AOM takes). The meter is read all through the warm-up: every
WARMUP_PRINT_S the power is printed with its change since the line before,
the plot shows it until the first point replaces it, and the readings are
saved under "warmup". The AOM then stays open through every change of
wavelength to the end of the scan, so it warms up only once. With
aom_channels=None the scan doesn't touch the AOM, so there's no warm-up.

Check the sensor head's maximum power (the power meter's startup log names
the head) against what the Ti:sapph delivers at that spot before putting the
meter in the beam.
"""

import time
import traceback

import labrad
import matplotlib.pyplot as plt
import numpy as np

import utils.kplotlib as kpl
import utils.tool_belt as tb
from utils import data_manager as dm

POWER_METER = "power_meter_THOR_pm100d_cryo"

# Pulse streamer digital channel that opens the Ti:sapph AOM, the one
# do_pulse_gen_constant opens.
TISAPPH_AOM_CHANNEL = 3

# Rewrite the data file every this many points, and at the end. Each save is
# a complete file, so this only bounds what an outright crash can lose.
SAVE_EVERY = 25

# During the AOM warm-up, read the meter once every this many s; each reading
# also redraws the plot and checks the safe-stop key. The AOM drifts over
# minutes, so once a second shows it.
WARMUP_READ_EVERY_S = 1.0

# Print the power this often during the AOM warm-up, in s: the mean of the
# readings since the line before, and its change from that line's.
WARMUP_PRINT_S = 30.0


def main(
    wavelength_start_nm,
    wavelength_stop_nm,
    num_steps=600,
    num_readings=100,
    average_count=50,
    power_range_w=None,
    settle_s=2,
    aom_channels=None,
    aom_warmup_s=300,
    min_power_w=500e-9,
    do_plot=True,
    do_save=True,
):
    """Sweep the Ti:sapph and read its power at every wavelength.

    Args:
        wavelength_start_nm, wavelength_stop_nm, num_steps: the sweep, taken
            in order, both ends included.
        num_readings: power readings per wavelength, at least 2 so each point
            has a scatter.
        average_count: samples the meter averages into each reading, about
            3 ms each on the PM100D.
        power_range_w: fix the meter's range for the whole scan instead of
            autoranging, so no range switch lands inside a run of readings.
            The meter takes the smallest of its ranges that covers this power
            (W), and goes back to autoranging at the end. None autoranges.
            Needs the server's set_power_range, get_auto_range and
            set_auto_range settings.
        settle_s: wait after each wavelength change, for the Ti:sapph and the
            meter's autoranging.
        aom_channels: pulse streamer digital channel(s) of the Ti:sapph AOM,
            held high to keep it open for the scan. None leaves the AOM alone,
            for a meter that sits before it.
        aom_warmup_s: how long to hold the AOM open before the first point,
            after the light check, so it is at its working temperature
            before anything is measured. Ignored with aom_channels=None.
        min_power_w: the light check. Less than this on the meter at the first
            wavelength stops the run before it starts. Lower it for a strongly
            attenuated beam.

    Returns the same dict that is saved.
    """
    wavelengths = np.linspace(float(wavelength_start_nm),
                              float(wavelength_stop_nm), int(num_steps))
    n_pts = int(wavelengths.size)
    num_readings = int(num_readings)
    if num_readings < 2:
        raise ValueError("num_readings must be at least 2, for a scatter")
    aom = ([] if aom_channels is None
           else np.atleast_1d(aom_channels).astype(int).tolist())
    warmup_s = float(aom_warmup_s) if aom else 0.0

    tb.reset_cfm()
    kpl.init_kplotlib()
    tisapph = tb.get_server_tisapph()
    pulsegen_server = tb.get_server_pulse_streamer()
    cxn = labrad.connect()

    meter_wavelengths = np.full(n_pts, np.nan)
    powers = np.full((n_pts, num_readings), np.nan)
    times = np.full((n_pts, num_readings), np.nan)
    timestamp = dm.get_time_stamp()
    out_path = dm.get_file_path(__file__, timestamp,
                                "tisapph-power-vs-wavelength")

    print("=" * 68)
    print(f"Ti:sapph POWER vs WAVELENGTH   {wavelengths[0]:.3f} -> "
          f"{wavelengths[-1]:.3f} nm, {n_pts} points")
    print("=" * 68)
    print(f"readings  = {num_readings} per point   settle = {settle_s} s")
    if aom:
        print(f"AOM       = held open on channel(s) {aom}, from a "
              f"{warmup_s:g} s warm-up to the end")
    else:
        print("AOM       = left alone, so no warm-up")
    if do_save:
        print(f"saving to  {out_path}")
    else:
        print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

    fig = axes = None
    points_done = 0
    stopped = False  # by the safe-stop key during the warm-up
    # The meter during the AOM warm-up, filled as the readings come.
    warmup = {"time_s": [], "meter_power_w": []}
    fixed_range_w = None  # the range the meter fixed, once it has
    t0 = time.time()
    tb.init_safe_stop()
    try:
        pm = getattr(cxn, POWER_METER)
        # Fail now, not at point 437, if the sensor doesn't cover the sweep.
        pm.set_wavelength(float(wavelengths.max()))
        pm.set_wavelength(float(wavelengths.min()))
        average_count = pm.set_average_count(int(average_count))
        print(f"meter     = averaging {average_count} samples per reading")
        if power_range_w is not None:
            try:
                set_power_range = pm.set_power_range
            except AttributeError:
                raise RuntimeError(
                    f"{POWER_METER} has no set_power_range setting: restart it "
                    "from the updated server file, or run with "
                    "power_range_w=None to autorange."
                ) from None
            fixed_range_w = set_power_range(float(power_range_w))
            print(f"range     = fixed at {fixed_range_w * 1e3:.4g} mW "
                  f"(asked for {power_range_w * 1e3:.4g} mW)")
        else:
            print("range     = autoranging")
        if aom:
            # Digital channels high, no analog outputs, as in
            # do_pulse_gen_constant.
            pulsegen_server.constant(aom, [], [])

        # Light check: is the Ti:sapph reaching the meter at all?
        tisapph.set_wavelength_nm(float(wavelengths[0]))
        pm.set_wavelength(float(wavelengths[0]))
        time.sleep(settle_s)
        first = pm.get_power()
        if first < min_power_w:
            raise RuntimeError(
                f"Only {first:.3g} W on the meter at {wavelengths[0]:.3f} nm, "
                f"below min_power_w = {min_power_w:.3g} W: the Ti:sapph light "
                "isn't reaching it. Check the shutter, that the meter is in "
                "the beam, and, if it sits after the AOM, aom_channels."
            )
        if fixed_range_w is not None and pm.get_auto_range():
            raise RuntimeError(
                "The meter went back to autoranging after a reading, so the "
                "range won't stay fixed. Check how the server's get_power "
                "reads: MEAS:POW? may reconfigure the meter, READ? doesn't."
            )
        print(f"light     = {first * 1e3:.4g} mW at {wavelengths[0]:.3f} nm\n")

        if do_plot:
            fig, axes = _build_figure()
        # The AOM's warm-up, once, at the first wavelength. It stays open from
        # here to the end, through every change of wavelength.
        if warmup_s > 0:
            print(f"warming the AOM up: {warmup_s:g} s with it open at "
                  f"{wavelengths[0]:.3f} nm")
            print(f"every {WARMUP_PRINT_S:g} s, the mean power since the line "
                  "before, and its change:")
            stopped = _warm_up(pm, warmup_s, warmup, axes)
            if not stopped:
                print()
        t0 = time.time()
        for i, wavelength in enumerate(wavelengths):
            if stopped or tb.safe_stop():
                print("\n[STOPPED] user interrupt")
                break
            tisapph.set_wavelength_nm(float(wavelength))
            meter_wavelengths[i] = pm.set_wavelength(float(wavelength))
            time.sleep(settle_s)
            for k in range(num_readings):
                powers[i, k] = pm.get_power()
                times[i, k] = time.time() - t0
            points_done = i + 1

            mean = powers[i].mean()
            spread = 100 * powers[i].std(ddof=1) / abs(mean)
            left = (time.time() - t0) / points_done * (n_pts - points_done)
            print(f"  [{points_done:>4d}/{n_pts}] {wavelength:8.3f} nm   "
                  f"{mean * 1e3:9.4f} mW  +/- {spread:5.2f} %   "
                  f"~{left / 60:.0f} min left")
            if do_plot:
                _update_figure(axes, wavelengths[:points_done],
                               powers[:points_done])
            if do_save and points_done % SAVE_EVERY == 0:
                _save(_package(timestamp, wavelengths, meter_wavelengths,
                               powers, times, points_done, average_count,
                               fixed_range_w, settle_s, aom, warmup_s,
                               warmup, time.time() - t0), out_path)

    except KeyboardInterrupt:
        print("\ninterrupted -- saving what we have")
    finally:
        if aom:
            try:
                pulsegen_server.reset()  # closes the AOM, as in
            except Exception:            # do_pulse_gen_constant
                print(traceback.format_exc())
        if fixed_range_w is not None:
            try:
                pm.set_auto_range(True)  # leave the meter autoranging
            except Exception:
                print(traceback.format_exc())
        tb.reset_cfm()
        tb.reset_safe_stop()
        cxn.disconnect()
        raw = _package(timestamp, wavelengths, meter_wavelengths, powers,
                       times, points_done, average_count, fixed_range_w,
                       settle_s, aom, warmup_s, warmup, time.time() - t0)
        if do_save and (points_done or warmup["time_s"]):
            _save(raw, out_path, fig)
            print(f"\nSaved {points_done}/{n_pts} points to {out_path}")

    return raw


def _warm_up(pm, duration_s, warmup, axes):
    """Hold for duration_s with the AOM open: its warm-up. Reads the meter
    once every WARMUP_READ_EVERY_S into warmup as the readings come, so an
    interrupted warm-up still saves them, and prints the power every
    WARMUP_PRINT_S with its change, which shows when the AOM has settled.
    Returns whether the safe-stop key cut it short."""
    times, readings = warmup["time_s"], warmup["meter_power_w"]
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


def _package(timestamp, wavelengths, meter_wavelengths, powers, times,
             points_done, average_count, fixed_range_w, settle_s, aom,
             warmup_s, warmup, elapsed_s):
    """One flat dict with everything needed to re-analyse offline. Points
    not measured are NaN."""
    mean = np.full(wavelengths.size, np.nan)
    std = np.full(wavelengths.size, np.nan)
    mean[:points_done] = powers[:points_done].mean(axis=1)
    std[:points_done] = powers[:points_done].std(axis=1, ddof=1)
    return {
        "timestamp": timestamp,
        "routine": "tisapph_power_vs_wavelength",
        "power_meter": POWER_METER,
        "wavelength_nm": wavelengths.tolist(),
        "meter_wavelength_nm": meter_wavelengths.tolist(),
        "mean_power_w": mean.tolist(),
        "std_power_w": std.tolist(),
        "powers_w": powers.tolist(),
        "reading_times_s": times.tolist(),
        "points_completed": int(points_done),
        "num_readings": int(powers.shape[1]),
        "average_count": int(average_count),
        # the meter's fixed range in W, or None if it was autoranging
        "power_range_w": (None if fixed_range_w is None
                          else float(fixed_range_w)),
        "settle_s": float(settle_s),
        "aom_channels": list(aom),
        # how long the AOM was to be held open before the first point, in s:
        # 0 with no AOM to hold
        "aom_warmup_s": float(warmup_s),
        # the meter during the AOM warm-up: its readings in W, at their times
        # in s from the warm-up's start
        "warmup": warmup,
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
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    return fig, axes


def _update_figure(axes, wavelengths, powers):
    """Redraw from scratch: mean power with the readings' scatter as error
    bars, and that scatter relative to the mean, which picks out unstable
    spots such as mode hops."""
    mean = powers.mean(axis=1)
    std = powers.std(axis=1, ddof=1)
    for ax in axes:
        ax.cla()
    axes[0].errorbar(wavelengths, mean * 1e3, yerr=std * 1e3, fmt=".",
                     capsize=2)
    axes[0].set_ylabel("Ti:sapph power (mW)")
    axes[0].set_title("Ti:sapph power vs. wavelength")
    axes[1].plot(wavelengths, 100 * std / np.abs(mean), ".")
    axes[1].set_ylabel("scatter (% of mean)")
    axes[1].set_xlabel("wavelength (nm)")
    axes[0].figure.tight_layout()  # after the labels exist, so none is cut off
    plt.pause(0.01)


def _draw_warmup(axes, times, readings, duration_s):
    """The meter during the AOM warm-up, on the scan's panels until its first
    point replaces it: the power against time, and each reading against the
    mean of the last WARMUP_PRINT_S, which levels off at 0 once the AOM has
    settled."""
    t = np.asarray(times)
    p = np.asarray(readings)
    latest = p[t > t[-1] - WARMUP_PRINT_S].mean()
    for ax in axes:
        ax.cla()
    axes[0].plot(t, p * 1e3, ".")
    axes[0].set_ylabel("Ti:sapph power (mW)")
    axes[0].set_title(f"AOM warm-up: {max(0.0, duration_s - t[-1]):.0f} s "
                      "left")
    with np.errstate(divide="ignore", invalid="ignore"):
        axes[1].plot(t, 100 * (p / latest - 1), ".")
    axes[1].set_ylabel(f"vs. the last {WARMUP_PRINT_S:g} s (%)")
    axes[1].set_xlabel("time into the warm-up (s)")
    axes[1].set_xlim(0, duration_s)
    axes[0].figure.tight_layout()
    plt.pause(0.01)


if __name__ == "__main__":
    main(
        wavelength_start_nm=696.0,
        wavelength_stop_nm=780.0,
        num_steps=200,
        # Meter after the AOM: hold it open. Meter before it: None.
        aom_channels=[TISAPPH_AOM_CHANNEL],
        # Hold the AOM open this long, in s, before the first point, so it's
        # warm when the scan starts. Ignored with aom_channels=None.
        aom_warmup_s=60,
        # A fixed range covering 200 mW instead of autoranging; None to
        # autorange.
        power_range_w=None,
    )
    plt.show()