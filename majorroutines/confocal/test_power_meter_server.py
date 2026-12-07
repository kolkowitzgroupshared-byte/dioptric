# import time

# import labrad
# import matplotlib.pyplot as plt
# # numpy, not Python's statistics module: in this repo, utils/statistics.py
# # gets imported in its place.
# import numpy as np

# cxn = labrad.connect()
# pm = cxn.power_meter_THOR_pm100d_cryo
# print("Wavelength:", pm.get_wavelength(), "nm")
# print("Power:", pm.get_power(), "W")
# # print("Wavelength set to:", pm.set_wavelength(532))    # your laser's, in nm
# # print("Averaging set to:", pm.set_average_count(100))  # ~0.3 s a reading on a PM100D
# # print("Zeroed, now reads:", pm.zero(), "W")             # block the beam first

# # ---- power vs. wavelength ----------------------------------------------------
# # At each wavelength: set the meter, wait, take a run of readings. Then plot each
# # run's mean against wavelength, with its std as the error bar. Ctrl+C ends the
# # sweep early and still plots the wavelengths already done.
# WAVELENGTHS_NM = range(400, 1101, 50)  # keep these inside your sensor's range
# SETTLE_S = 1.0                         # wait after each wavelength change
# N_READINGS = 20                        # readings per wavelength

# start_wl = pm.get_wavelength()
# results = []  # one (wavelength the meter reports, its readings) per wavelength
# try:
#     for wl in WAVELENGTHS_NM:
#         pm.set_wavelength(wl)
#         actual = float(pm.get_wavelength())
#         if abs(actual - wl) > 1:
#             print(f"Skipping {wl} nm: the meter is at {actual:g} nm instead "
#                   "(outside the sensor's range?)")
#             continue
#         # if your light source is tunable, tune it to wl here as well
#         time.sleep(SETTLE_S)
#         readings = np.array([pm.get_power() for _ in range(N_READINGS)],
#                             dtype=float)
#         results.append((actual, readings))
#         print(f"{actual:7.1f} nm: mean {readings.mean():.4g} W, "
#               f"std {readings.std(ddof=1):.2g} W")
# except KeyboardInterrupt:
#     print("Sweep stopped early; plotting the wavelengths done so far.")
# finally:
#     pm.set_wavelength(start_wl)  # don't leave the meter on the sweep's last value
#     print("Wavelength restored to", pm.get_wavelength(), "nm")

# if not results:
#     raise SystemExit("No wavelength finished, so there is nothing to plot.")
# wavelengths = np.array([w for w, _ in results])
# runs = np.array([r for _, r in results])  # one row of readings per wavelength
# means = runs.mean(axis=1)
# stds = runs.std(axis=1, ddof=1)

# # Keep the numbers as well as the picture; the timestamp stops runs overwriting.
# stem = time.strftime("pm100d_wavelength_sweep_%Y%m%d_%H%M%S")
# header = "wavelength_nm,mean_W,std_W," + ",".join(
#     f"reading{i}_W" for i in range(1, N_READINGS + 1))
# np.savetxt(f"{stem}.csv", np.column_stack([wavelengths, means, stds, runs]),
#            fmt="%.10g", delimiter=",", header=header, comments="")

# fig, ax = plt.subplots()
# ax.errorbar(wavelengths, means, yerr=stds, fmt="o-", capsize=3)
# ax.set_xlabel("Meter wavelength setting (nm)")
# ax.set_ylabel("Power (W)")
# ax.set_title(f"PM100D: mean ± std of {N_READINGS} readings per wavelength")
# fig.tight_layout()
# fig.savefig(f"{stem}.png", dpi=150)
# print(f"Saved {stem}.csv and {stem}.png")

# # ---- optional: power vs. angle, with the motor server running too ------------
# # Steps the rotation stage 10 degrees at a time and reads the power at each.
# SCAN_ANGLE = False3
# if SCAN_ANGLE:
#     motor = cxn.motor_THOR_kdc101
#     for angle in range(0, 360, 10):
#         reached = motor.move_to(angle)
#         print(f"{reached:7.2f} deg   {pm.get_power():.4g} W")

# plt.show()  # last, because it waits here until the plot window is closed



"""
power_meter_vs_wavelength

tisapph_power_vs_wavelength with the Ti:sapph tuning left out. The cryo
setup's PM100D, read through the power_meter_THOR_pm100d_cryo server, goes
through exactly the same steps as in that routine, while the Ti:sapph stays at
whatever wavelength it is already at.

For each wavelength: set the power meter's correction wavelength, wait, then
take a run of readings. Since the Ti:sapph isn't tuned to match, a reading is
its true power only where the meter's wavelength equals the Ti:sapph's; away
from that, the curve shows how the meter's wavelength correction scales the
same light.

As in tisapph_power_vs_wavelength, data goes through data_manager into this
routine's folder (one file, rewritten every SAVE_EVERY points and at the end,
so an interrupt leaves usable data), and the usual safe-stop key ends the scan
early.

LIGHT PATH
----------
The Ti:sapph is gated by its AOM, which the pulse streamer drives on channel
TISAPPH_AOM_CHANNEL, and the AOM stays closed unless something holds it open.
If the meter sits after the AOM, pass aom_channels=[TISAPPH_AOM_CHANNEL]: the
scan holds the channel high the same way do_pulse_gen_constant does, and
resets the pulse streamer at the end, which closes it again. If the meter
sits before the AOM, leave aom_channels as None, so the sample isn't lit for
the whole scan. Either way the scan checks for light on the meter before it
starts, so a closed shutter or AOM stops it at once instead of after a whole
scan of dark readings.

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


def main(
    wavelength_start_nm,
    wavelength_stop_nm,
    num_steps=600,
    num_readings=20,
    average_count=10,
    settle_s=1,
    aom_channels=None,
    min_power_w=10e-6,
    do_plot=True,
    do_save=True,
):
    """Sweep the power meter's wavelength and read the power at each one,
    with the Ti:sapph left where it is.

    Args:
        wavelength_start_nm, wavelength_stop_nm, num_steps: the sweep, taken
            in order, both ends included.
        num_readings: power readings per wavelength, at least 2 so each point
            has a scatter.
        average_count: samples the meter averages into each reading, about
            3 ms each on the PM100D.
        settle_s: wait after each wavelength change. Kept so the timing
            matches tisapph_power_vs_wavelength, where it lets the Ti:sapph
            and the meter's autoranging settle.
        aom_channels: pulse streamer digital channel(s) of the Ti:sapph AOM,
            held high to keep it open for the scan. None leaves the AOM alone,
            for a meter that sits before it.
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

    tb.reset_cfm()
    kpl.init_kplotlib()
    pulsegen_server = tb.get_server_pulse_streamer()
    cxn = labrad.connect()

    meter_wavelengths = np.full(n_pts, np.nan)
    powers = np.full((n_pts, num_readings), np.nan)
    times = np.full((n_pts, num_readings), np.nan)
    timestamp = dm.get_time_stamp()
    out_path = dm.get_file_path(__file__, timestamp,
                                "power-meter-vs-wavelength")

    print("=" * 68)
    print(f"POWER METER vs WAVELENGTH   {wavelengths[0]:.3f} -> "
          f"{wavelengths[-1]:.3f} nm, {n_pts} points")
    print("=" * 68)
    print("Ti:sapph  = not tuned, stays at its current wavelength")
    print(f"readings  = {num_readings} per point   settle = {settle_s} s")
    print(f"AOM       = "
          f"{'held open on channel(s) ' + str(aom) if aom else 'left alone'}")
    if do_save:
        print(f"saving to  {out_path}")
    else:
        print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

    fig = axes = None
    points_done = 0
    t0 = time.time()
    tb.init_safe_stop()
    try:
        pm = getattr(cxn, POWER_METER)
        # Fail now, not at point 437, if the sensor doesn't cover the sweep.
        pm.set_wavelength(float(wavelengths.max()))
        pm.set_wavelength(float(wavelengths.min()))
        average_count = pm.set_average_count(int(average_count))
        print(f"meter     = averaging {average_count} samples per reading")
        if aom:
            # Digital channels high, no analog outputs, as in
            # do_pulse_gen_constant.
            pulsegen_server.constant(aom, [], [])

        # Light check: is the Ti:sapph reaching the meter at all? (Not tuned
        # to wavelengths[0] first, unlike in tisapph_power_vs_wavelength.)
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
        print(f"light     = {first * 1e3:.4g} mW at {wavelengths[0]:.3f} nm\n")

        if do_plot:
            fig, axes = _build_figure()
        t0 = time.time()
        for i, wavelength in enumerate(wavelengths):
            if tb.safe_stop():
                print("\n[STOPPED] user interrupt")
                break
            # (tisapph_power_vs_wavelength tunes the Ti:sapph here)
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
                               settle_s, aom, time.time() - t0), out_path)

    except KeyboardInterrupt:
        print("\ninterrupted -- saving what we have")
    finally:
        if aom:
            try:
                pulsegen_server.reset()  # closes the AOM, as in
            except Exception:            # do_pulse_gen_constant
                print(traceback.format_exc())
        tb.reset_cfm()
        tb.reset_safe_stop()
        cxn.disconnect()
        raw = _package(timestamp, wavelengths, meter_wavelengths, powers,
                       times, points_done, average_count, settle_s, aom,
                       time.time() - t0)
        if do_save and points_done:
            _save(raw, out_path, fig)
            print(f"\nSaved {points_done}/{n_pts} points to {out_path}")

    return raw


def _package(timestamp, wavelengths, meter_wavelengths, powers, times,
             points_done, average_count, settle_s, aom, elapsed_s):
    """One flat dict with everything needed to re-analyse offline. Points
    not measured are NaN."""
    mean = np.full(wavelengths.size, np.nan)
    std = np.full(wavelengths.size, np.nan)
    mean[:points_done] = powers[:points_done].mean(axis=1)
    std[:points_done] = powers[:points_done].std(axis=1, ddof=1)
    return {
        "timestamp": timestamp,
        "routine": "power_meter_vs_wavelength",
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
        "settle_s": float(settle_s),
        "aom_channels": list(aom),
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
    bars, and that scatter relative to the mean."""
    mean = powers.mean(axis=1)
    std = powers.std(axis=1, ddof=1)
    for ax in axes:
        ax.cla()
    axes[0].errorbar(wavelengths, mean * 1e3, yerr=std * 1e3, fmt=".",
                     capsize=2)
    axes[0].set_ylabel("meter reading (mW)")
    axes[0].set_title("Power meter reading vs. meter wavelength "
                      "(Ti:sapph not tuned)")
    axes[1].plot(wavelengths, 100 * std / np.abs(mean), ".")
    axes[1].set_ylabel("scatter (% of mean)")
    axes[1].set_xlabel("meter wavelength (nm)")
    axes[0].figure.tight_layout()  # after the labels exist, so none is cut off
    plt.pause(0.01)


if __name__ == "__main__":
    main(
        wavelength_start_nm=725.0,
        wavelength_stop_nm=950.0,
        num_steps=100,
        # Meter after the AOM: hold it open. Meter before it: None.
        aom_channels=[TISAPPH_AOM_CHANNEL],
    )
    plt.show()
