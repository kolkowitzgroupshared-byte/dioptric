"""
tisapph_power_monitor

A live plot of the Ti:sapph power against time on the cryo PM100D, with
the AOM held open so its light reaches the meter. Runs until the safe-stop
key, until its plot window is closed, or for duration_s, and saves the
readings when it stops. It never locks anything.

Give wavelength_nm and the Ti:sapph is tuned there, the meter's correction
wavelength is set to match, and the plot shows the power before the
dichroic: the meter reads the dichroic's leak, so its reading is divided by
the leak's fraction at that wavelength, from the leak calibration in
Tisapph_power_lock (its input and leak runs, interpolated in wavelength),
as the lock and counts routines do. Without it, the Ti:sapph is left where
it is and the plot shows the meter's own reading of the leak.

Give plate_angle_deg and the half-wave plate on the KDC101 turns there,
which sets how much the PBS passes; without it, the plate stays put.

The Ti:sapph is tuned and the plate turned first, and only then is the AOM
opened, so no light goes on while either moves. Once it's open, the light
reaches the sample too (and so the SPCM), at whatever power the plate gives.

HOW IT ENDS
-----------
However the watch ends (duration_s up, the safe-stop key, Ctrl+C, the plot
window closed, or an error), the AOM is closed, even with aom_channels=None,
and one more reading checks that the light is off the meter. Only if the
Python process itself is killed (the kernel restarted, the terminal closed)
can no cleanup run; the AOM then stays open until aom_off() is run.

The AOM is held open the way do_pulse_gen_constant does; with
aom_channels=None it isn't opened, for when something else already holds it
open, but it's still closed at the end. Readings come every METER_EVERY_S,
and a failed one (the meter's
USB link glitches now and then) is retried before the watch stops. The plot
redraws once a second without taking the focus off the console.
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

# The half-wave plate's rotation stage, and the wait after it moves, in s.
MOTOR = "motor_THOR_kdc101"
MOTOR_SETTLE_S = 0.3

# Pulse streamer digital channel that opens the Ti:sapph AOM, the one
# do_pulse_gen_constant opens.
TISAPPH_AOM_CHANNEL = 3

# One reading every this many s.
METER_EVERY_S = 0.2

# A failed reading is retried this many times, this many s apart.
METER_RETRIES = 5
METER_RETRY_WAIT_S = 2.0

# Redraw (and check the safe-stop key) this often, and print a status line
# this often, in s.
REFRESH_S = 1.0
PRINT_EVERY_S = 10.0


def main(duration_s=None, wavelength_nm=None, plate_angle_deg=None,
         aom_channels=(TISAPPH_AOM_CHANNEL,), settle_s=2.0, average_count=20,
         do_save=True):
    """Read the meter every METER_EVERY_S and plot the power live.

    Args:
        duration_s: how long to watch, in s; None until the safe-stop key
            or the plot window is closed.
        wavelength_nm: the wavelength to tune the Ti:sapph to, set the
            meter's correction to, and plot the power before the dichroic
            at; None leaves the Ti:sapph and the meter as they are and plots
            the meter's own reading.
        plate_angle_deg: the angle to turn the half-wave plate to, in
            degrees; None leaves it where it is.
        aom_channels: pulse streamer channel(s) of the AOM, held open for
            the watch; None doesn't open it. Either way it's closed at the
            end.
        settle_s: wait after tuning the Ti:sapph, in s.
        average_count: samples the meter averages into each reading, about
            3 ms each.
        do_save: save the readings when the watch stops.

    Returns the same dict that is saved.
    """
    aom = ([] if aom_channels is None
           else np.atleast_1d(aom_channels).astype(int).tolist())
    end_s = np.inf if duration_s is None else float(duration_s)
    # The leak's fraction of the power before the dichroic (1: the meter's
    # own reading). Raises now if the wavelength is outside the calibration.
    ratio = 1.0 if wavelength_nm is None else _leak_ratio(wavelength_nm)
    kpl.init_kplotlib()
    pulsegen_server = tb.get_server_pulse_streamer()  # to close the AOM
    cxn = labrad.connect()
    timestamp = dm.get_time_stamp()
    out_path = dm.get_file_path(__file__, timestamp, "tisapph-power-monitor")
    times, powers = [], []  # s from the start, and W
    failures = 0
    angle = None  # the plate's, as the motor reports it

    plot = pm = None
    t0 = time.perf_counter()
    tb.init_safe_stop()
    try:
        pm = getattr(cxn, POWER_METER)
        # First the Ti:sapph and the plate, with the AOM still closed.
        if wavelength_nm is not None:
            tb.get_server_tisapph().set_wavelength_nm(float(wavelength_nm))
            pm.set_wavelength(float(wavelength_nm))
            print(f"Ti:sapph tuned to {wavelength_nm:g} nm")
        if plate_angle_deg is not None:
            angle = float(getattr(cxn, MOTOR).move_to(float(plate_angle_deg)))
            time.sleep(MOTOR_SETTLE_S)
            print(f"plate turned to {angle:.2f} deg")
        else:
            try:  # just to note where it is
                angle = float(getattr(cxn, MOTOR).get_position())
            except Exception:
                pass
        if wavelength_nm is not None:
            time.sleep(settle_s)
        wavelength = float(pm.get_wavelength())
        average_count = int(pm.set_average_count(int(average_count)))
        print(f"PM100D: corrected for {wavelength:g} nm, averaging "
              f"{average_count} samples; AOM "
              + (f"held open on channel(s) {aom}" if aom else "left alone"))
        print("plotting: " + (
            "the meter's reading of the leak" if wavelength_nm is None
            else f"the power before the dichroic (the leak is "
                 f"{100 * ratio:.3g} % of it at {wavelength_nm:g} nm)"))
        if aom:
            # Digital channels high, no analog outputs, as in
            # do_pulse_gen_constant.
            pulsegen_server.constant(aom, [], [])
        plot = _Plot(converted=wavelength_nm is not None)
        print("close the plot window, or press the safe-stop key, to stop\n")

        t0 = time.perf_counter()
        next_refresh, next_print = 0.0, PRINT_EVERY_S
        while time.perf_counter() - t0 < end_s:
            start = time.perf_counter()
            power, failed = _read(pm)
            failures += failed
            stop = time.perf_counter()
            times.append(0.5 * (start + stop) - t0)
            powers.append(power)
            t = stop - t0
            if t >= next_refresh:
                next_refresh = t + REFRESH_S
                if tb.safe_stop():
                    print("[STOPPED] user interrupt")
                    break
                if not plot.update(times, powers, ratio):
                    print("[STOPPED] plot window closed")
                    break
            if t >= next_print:
                next_print = t + PRINT_EVERY_S
                print(f"  t = {t:7.0f} s   {_recent(times, powers, ratio)}")
            time.sleep(max(0.0, start + METER_EVERY_S - time.perf_counter()))

    except KeyboardInterrupt:
        print("interrupted -- saving what we have")
    finally:
        # The AOM closed first, whatever happened, and the meter checked.
        try:
            pulsegen_server.reset()
            if pm is not None:
                _check_dark(pm, powers)
        except Exception:
            print(traceback.format_exc())
            print("[warning] couldn't close the AOM: run aom_off()")
        tb.reset_safe_stop()
        cxn.disconnect()
        if plot is not None:
            plot.update(times, powers, ratio)
        raw = {
            "timestamp": timestamp,
            "routine": "tisapph_power_monitor",
            "power_meter": POWER_METER,
            # each reading's time from the start (its middle), in s, the
            # meter's reading of the leak, in W, and with a wavelength, the
            # power before the dichroic, in W
            "time_s": times,
            "meter_power_w": powers,
            "power_w": (None if wavelength_nm is None
                        else (np.asarray(powers) / ratio).tolist()),
            "wavelength_nm": wavelength_nm,
            "plate_angle_deg": angle,
            "leak_ratio": None if wavelength_nm is None else ratio,
            "meter_wavelength_nm": wavelength if times else None,
            "average_count": average_count,
            "aom_channels": aom,
            "meter_retries": failures,
            "elapsed_s": time.perf_counter() - t0,
        }
        if times:
            print(f"{len(times)} readings over {times[-1]:.0f} s")
        if do_save and times:
            try:
                dm.save_raw_data(raw, out_path)
                print(f"Saved to {out_path}")
            except Exception:
                print(traceback.format_exc())

    return raw


def aom_off():
    """Close the Ti:sapph AOM by resetting the pulse streamer: for after a
    watch whose Python process was killed, and so couldn't close it."""
    tb.get_server_pulse_streamer().reset()
    print("AOM closed")


def _check_dark(pm, powers):
    """With the AOM just closed, one reading to check the light is off the
    meter; warns if more than 2 % of the last reading remains."""
    time.sleep(0.5)
    try:
        left = float(pm.get_power())
    except Exception:
        print("AOM closed (the meter couldn't be read to check)")
        return
    if powers and abs(left) > 0.02 * abs(powers[-1]):
        print(f"[warning] AOM closed, but the meter still reads "
              f"{_fmt_w(left)}: is something else holding the AOM open?")
    else:
        print(f"AOM closed: the meter reads {_fmt_w(left)}, the Ti:sapph "
              "light is off it")


def _read(pm):
    """One reading in W, retried after a failure; and how many tries
    failed. Raises once METER_RETRIES retries have failed."""
    for attempt in range(METER_RETRIES + 1):
        try:
            return float(pm.get_power()), attempt
        except Exception as err:
            if attempt == METER_RETRIES:
                raise
            # The error's last real line: LabRAD adds "[payload=None]"
            lines = [line.strip() for line in str(err).splitlines()
                     if line.strip()
                     and not line.strip().startswith("[payload")]
            print(f"  [meter] reading failed, retrying in "
                  f"{METER_RETRY_WAIT_S:g} s: "
                  + (lines[-1] if lines else repr(err)))
            time.sleep(METER_RETRY_WAIT_S)


def _leak_ratio(wavelength_nm):
    """The leak's fraction of the power before the dichroic at
    wavelength_nm, from Tisapph_power_lock's leak calibration (its input and
    leak runs, interpolated in wavelength), as the other routines use it."""
    try:  # the lab's layout
        from majorroutines.calibration import Tisapph_power_lock as hwp
    except ImportError:  # next to this file
        import Tisapph_power_lock as hwp
    ratio_at, _ = hwp.leak_ratio(hwp.LEAK_CAL_INPUT, hwp.LEAK_CAL_LEAK,
                                 smooth_nm=hwp.LEAK_SMOOTH_NM)
    return float(ratio_at(float(wavelength_nm)))


def _recent(times, powers, ratio=1.0):
    """The mean power over the last PRINT_EVERY_S, and its scatter (with
    the meter's reading too, when converted)."""
    t, w = np.asarray(times), np.asarray(powers)
    recent = w[t > t[-1] - PRINT_EVERY_S]
    mean = recent.mean()
    spread = 100 * recent.std() / abs(mean) if mean else np.nan
    power = (_fmt_w(mean) if ratio == 1.0
             else f"{_fmt_w(mean / ratio)} (meter {_fmt_w(mean)})")
    return (f"{power}, +/- {spread:.2f} % over the last "
            f"{PRINT_EVERY_S:g} s")


def _fmt_w(power_w):
    """A power in W, in the unit that suits it."""
    for scale, unit in ((1, "W"), (1e-3, "mW"), (1e-6, "uW")):
        if abs(power_w) >= scale:
            return f"{power_w / scale:.4g} {unit}"
    return f"{power_w / 1e-9:.4g} nW"


class _Plot:
    """The power against time, every reading so far."""

    def __init__(self, converted):
        self.fig, self.ax = plt.subplots(figsize=(10, 5),
                                         constrained_layout=True)
        (self.line,) = self.ax.plot([], [], "-", lw=0.8)
        self.ax.set_xlabel("time (s)")
        self.ax.set_ylabel("power before the dichroic (mW)" if converted
                           else "PM100D reading of the leak (mW)")
        self.ax.set_title("Ti:sapph power")
        plt.show(block=False)

    def update(self, times, powers, ratio=1.0):
        """Redraw; False once the window has been closed."""
        if not plt.fignum_exists(self.fig.number):
            return False
        if not times:
            return True
        self.line.set_data(times, 1e3 * np.asarray(powers) / ratio)
        self.ax.set_title(f"Ti:sapph power   now "
                          f"{_recent(times, powers, ratio)}")
        self.ax.relim()
        self.ax.autoscale_view()
        # Draw and let the window catch up, without plt.pause, which raises
        # the window every time and so takes the focus off the console.
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        return True


if __name__ == "__main__":
    main(
        duration_s=None,          # None: until the safe stop or window closed
        # Tune the Ti:sapph and the meter here, and plot the power before
        # the dichroic. None: leave both, plot the meter's reading of the leak.
        wavelength_nm=720.0,
        plate_angle_deg=30,     # e.g. 100.0; None: leave the plate as it is
        aom_channels=[TISAPPH_AOM_CHANNEL],  # None: don't open the AOM
    )
    plt.show()