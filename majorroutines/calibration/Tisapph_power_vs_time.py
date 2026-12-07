"""
tisapph_power_vs_time

Ti:sapph power against time, read continuously with the cryo setup's PM100D
through the power_meter_THOR_pm100d_cryo server, and plotted live.

Made for watching the Ti:sapph AOM warm up: the run opens the AOM partway in,
and the power behind it shows how the diffraction settles as the crystal
heats. With aom_channels=None it is a plain monitor of whatever the meter
sees.

THE RUN
-------
With aom_channels given, the AOM is closed at the start, and then, in seconds
from the start:

    0 ........ aom_open_at_s ................ aom_close_at_s ........ duration_s
       closed:       open:                          closed again:
       the dark      the warm-up                    the dark level
       level                                        after

aom_close_at_s=None leaves it open to the end, and duration_s=None records
until the safe-stop key. The AOM is held open the way do_pulse_gen_constant
holds it, and closed by resetting the pulse streamer, which the run also does
when it ends. Only the pulse streamer is reset, never the whole cfm, so the
Ti:sapph and everything else stay as they are.

With aom_channels=None the run never touches the pulse streamer: whatever
holds the AOM open keeps holding it, and you can switch it yourself (with
do_pulse_gen_constant from another console, say) while the run records. The
switch then only shows as a step in the readings.

To catch the whole warm-up, the AOM has to start cold: keep it closed for
longer than the warm-up you expect, before the run or through a long
aom_open_at_s.

LIGHT PATH
----------
The meter has to sit after the AOM, in the beam it diffracts, to see it
switch. Check the sensor head's maximum power (the power meter's startup log
names the head) against what reaches it.

TIME RESOLUTION
---------------
Each reading averages average_count samples, about 3 ms each, plus the round
trip through the server, so average_count=10 gives a few tens of readings a
second; the run prints the rate it gets. Each reading is stamped with the
middle of its call. Every REFRESH_S the plot redraws and the safe-stop key is
checked, and every SAVE_EVERY_S the data is saved. Both pause the readings
briefly, which shows as a gap in the time stamps, and no save starts within
SAVE_QUIET_S after an AOM switch, when the power moves fastest.

The meter autoranges (the server turns that on at startup and has no setting
to fix the range), so when the AOM opens the meter climbs out of its dark
range, and the first readings after the step are the meter catching up. A
thermal sensor head also needs about a second to follow a step, where a
photodiode head follows at once. So the zoom panel and the summary start
SKIP_S after each switch; the top panel and the data keep every reading.

PLOT
----
Top: every reading against the time from the start, with the AOM switches
marked. Below, when the run switches the AOM: the readings while it is open,
against the time since it opened, on their own scale, where a drift of a
percent fills the panel. Zoom and pan freely, and the axes stay where you put
them; press a in the plot window to go back to following the data. Closing
the window doesn't stop the run.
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

# Redraw the plot and check the safe-stop key this often, in s, rather than
# after every reading: a redraw takes tens of ms, and tb.safe_stop() may pause
# to let the key's handler run, so either one per reading would slow the
# sampling down a lot.
REFRESH_S = 1.0

# Print a status line this often, in s.
PRINT_EVERY_S = 10.0

# Rewrite the data file this often, in s, and at the end. Each save is a
# complete file, so this only bounds what an outright crash can lose. A save
# pauses the readings, so none starts within SAVE_QUIET_S after an AOM switch.
SAVE_EVERY_S = 300.0
SAVE_QUIET_S = 60.0

# The zoom panel and the summary leave out this long after each AOM switch,
# in s, while the meter changes range and the sensor head catches up.
SKIP_S = 1.0

# Length of the windows the summary averages over, in s.
SUMMARY_S = 10.0

# The plot draws at most this many points per curve, evenly picked; the data
# keeps every reading.
MAX_PLOT_POINTS = 20_000


def main(
    duration_s=600,
    aom_channels=None,
    aom_open_at_s=30,
    aom_close_at_s=None,
    meter_wavelength_nm=None,
    average_count=10,
    do_plot=True,
    do_save=True,
):
    """Read the meter continuously and plot the power against time.

    Args:
        duration_s: how long to record, in s. None records until the
            safe-stop key.
        aom_channels: pulse streamer digital channel(s) of the Ti:sapph AOM,
            for the run to close it at the start, open it at aom_open_at_s
            and close it at aom_close_at_s. None leaves the AOM alone.
        aom_open_at_s: when to open the AOM, in s from the start. The
            readings before it are the dark level.
        aom_close_at_s: when to close it again, in s from the start. None
            keeps it open to the end.
        meter_wavelength_nm: the meter's correction wavelength, which should
            be the Ti:sapph's: the sensor's response depends on wavelength.
            None keeps the meter's current setting. The Ti:sapph isn't tuned.
        average_count: samples the meter averages into each reading, about
            3 ms each on the PM100D. Sets the time resolution: fewer is
            faster and noisier.

    Returns the same dict that is saved.
    """
    aom = ([] if aom_channels is None
           else np.atleast_1d(aom_channels).astype(int).tolist())
    end_s = np.inf if duration_s is None else float(duration_s)
    if not end_s > 0:
        raise ValueError("duration_s must be positive, or None to record "
                         "until stopped")
    if aom:
        if aom_open_at_s is None or not 0 <= aom_open_at_s < end_s:
            raise ValueError("aom_open_at_s must fall inside the run")
        if (aom_close_at_s is not None
                and not aom_open_at_s < aom_close_at_s < end_s):
            raise ValueError("aom_close_at_s must fall after aom_open_at_s "
                             "and inside the run, or be None to keep the AOM "
                             "open to the end")

    kpl.init_kplotlib()
    pulsegen_server = tb.get_server_pulse_streamer() if aom else None
    cxn = labrad.connect()

    times, powers = [], []  # per reading: s from the start, and W
    events = {"aom_opened_s": None, "aom_closed_s": None}
    settings = {
        "duration_s": None if duration_s is None else end_s,
        "aom_channels": aom,
        "aom_open_at_s": float(aom_open_at_s) if aom else None,
        "aom_close_at_s": (None if not aom or aom_close_at_s is None
                           else float(aom_close_at_s)),
        "meter_wavelength_nm": None,  # read back from the meter below
        "average_count": int(average_count),  # likewise
    }
    timestamp = dm.get_time_stamp()
    out_path = dm.get_file_path(__file__, timestamp, "tisapph-power-vs-time")

    print("=" * 68)
    print("Ti:sapph POWER vs TIME   "
          + ("until stopped" if duration_s is None else f"{end_s:g} s"))
    print("=" * 68)
    if aom:
        close = ("stays open to the end" if aom_close_at_s is None
                 else f"closes at {aom_close_at_s:g} s")
        print(f"AOM       = channel(s) {aom}: opens at {aom_open_at_s:g} s, "
              f"{close}")
    else:
        print("AOM       = left alone")
    if do_save:
        print(f"saving to  {out_path}")
    else:
        print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

    plot = None
    t0 = time.perf_counter()
    tb.init_safe_stop()
    try:
        pm = getattr(cxn, POWER_METER)
        if meter_wavelength_nm is None:
            wavelength = pm.get_wavelength()
            note = "  (the meter's own setting: is it the Ti:sapph's?)"
        else:
            wavelength = pm.set_wavelength(float(meter_wavelength_nm))
            note = ""
        settings["meter_wavelength_nm"] = float(wavelength)
        settings["average_count"] = int(
            pm.set_average_count(int(average_count)))
        print(f"meter     = corrected for {wavelength:g} nm{note}")
        print(f"            averaging {settings['average_count']} samples "
              "per reading, autoranging")
        if aom:
            pulsegen_server.reset()  # closed, for the dark level
        if do_plot:
            plot = _LivePlot(zoom=bool(aom))
            print("plot      = zoom and pan freely; press a in the plot "
                  "window to follow the data again")
        print()

        t0 = time.perf_counter()
        next_refresh, next_print, next_save = 0.0, PRINT_EVERY_S, SAVE_EVERY_S
        last_print, last_count = 0.0, 0  # the last status line: when, readings
        while True:
            t = time.perf_counter() - t0
            if t >= end_s:
                break

            # The AOM switches between readings, so each reading falls wholly
            # before or wholly after every switch. The next status line then
            # starts from the switch, rather than mixing dark and light.
            if aom and events["aom_opened_s"] is None and t >= aom_open_at_s:
                # Digital channels high, no analog outputs, as in
                # do_pulse_gen_constant.
                pulsegen_server.constant(aom, [], [])
                events["aom_opened_s"] = time.perf_counter() - t0
                print(f"  t = {events['aom_opened_s']:8.1f} s   AOM opened")
                last_print, last_count = events["aom_opened_s"], len(powers)
            elif (aom and aom_close_at_s is not None
                  and events["aom_opened_s"] is not None
                  and events["aom_closed_s"] is None
                  and t >= aom_close_at_s):
                pulsegen_server.reset()
                events["aom_closed_s"] = time.perf_counter() - t0
                print(f"  t = {events['aom_closed_s']:8.1f} s   AOM closed")
                last_print, last_count = events["aom_closed_s"], len(powers)

            start = time.perf_counter()
            power = float(pm.get_power())
            stop = time.perf_counter()
            times.append(0.5 * (start + stop) - t0)
            powers.append(power)
            t = stop - t0

            if t >= next_refresh:
                next_refresh = t + REFRESH_S
                if tb.safe_stop():
                    print("\n[STOPPED] user interrupt")
                    break
                if plot is not None and not plot.update(times, powers,
                                                        events):
                    print("  plot window closed -- still recording")
                    plot = None
            if t >= next_print:
                chunk = np.asarray(powers[last_count:])
                mean = chunk.mean()
                spread = 100 * chunk.std() / abs(mean) if mean else np.nan
                state = ""
                if aom:
                    is_open = (events["aom_opened_s"] is not None
                               and events["aom_closed_s"] is None)
                    state = "   AOM " + ("open" if is_open else "closed")
                print(f"  t = {t:8.1f} s   {_fmt_w(mean):>10s}  +/- "
                      f"{spread:5.2f} %   {chunk.size / (t - last_print):5.1f}"
                      f" readings/s{state}")
                next_print = t + PRINT_EVERY_S
                last_print, last_count = t, len(powers)
            if (do_save and t >= next_save
                    and not any(s is not None and t - s < SAVE_QUIET_S
                                for s in events.values())):
                _save(_package(timestamp, times, powers, events, settings, t),
                      out_path)
                next_save = time.perf_counter() - t0 + SAVE_EVERY_S

    except KeyboardInterrupt:
        print("\ninterrupted -- saving what we have")
    finally:
        elapsed_s = time.perf_counter() - t0
        if aom:
            try:
                pulsegen_server.reset()  # closes the AOM, as in
            except Exception:            # do_pulse_gen_constant
                print(traceback.format_exc())
        tb.reset_safe_stop()
        cxn.disconnect()
        raw = _package(timestamp, times, powers, events, settings, elapsed_s)
        if plot is not None:
            try:
                plot.update(times, powers, events)  # the last readings too
            except Exception:
                print(traceback.format_exc())
        if times:
            span = times[-1] - times[0]
            print(f"\n{len(times)} readings over {span:.1f} s"
                  + (f", {len(times) / span:.1f} a second" if span > 0
                     else ""))
        if do_save and times:
            _save(raw, out_path, None if plot is None else plot.fig)
            print(f"Saved to {out_path}")
        if aom and times:
            _print_summary(times, powers, events)

    return raw


def _package(timestamp, times, powers, events, settings, elapsed_s):
    """One flat dict with every reading, when the AOM switched, and the
    settings."""
    return {
        "timestamp": timestamp,
        "routine": "tisapph_power_vs_time",
        "power_meter": POWER_METER,
        # each reading's time from the start of the run (the middle of the
        # reading), in s, and its power, in W
        "time_s": list(times),
        "power_w": list(powers),
        "num_readings": len(times),
        # when the run opened and closed the AOM, in s from the start; None
        # if it didn't
        "aom_opened_s": events["aom_opened_s"],
        "aom_closed_s": events["aom_closed_s"],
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


def _print_summary(times, powers, events):
    """The dark level, and how far the power moved while the AOM was open:
    its first SUMMARY_S against its last, counted from SKIP_S after it
    opened."""
    opened, closed = events["aom_opened_s"], events["aom_closed_s"]
    if opened is None:
        return
    t, p = np.asarray(times), np.asarray(powers)
    stop = np.inf if closed is None else closed
    is_open = (t >= opened + SKIP_S) & (t < stop)
    end = t[is_open][-1] if is_open.any() else opened
    dark = p[t < opened]
    first = p[is_open & (t < opened + SKIP_S + SUMMARY_S)]
    last = p[is_open & (t > end - SUMMARY_S)]
    dark_w = dark.mean() if dark.size else 0.0

    def line(label, power_w, rest=""):
        print(f"  {label:<16s}{_fmt_w(power_w):>11s}{rest}")

    print(f"\nwhile the AOM was open (from {SKIP_S:g} s after it opened):")
    if dark.size:
        line("dark before", dark_w)
    if not first.size:
        print("  (open too briefly to compare)")
        return
    if end - (opened + SKIP_S) < 2 * SUMMARY_S:
        # The first and last windows would overlap.
        line("mean while open", p[is_open].mean(),
             f"   (open under {2 * SUMMARY_S:g} s: too short to compare its "
             "start with its end)")
    else:
        line(f"first {SUMMARY_S:g} s", first.mean())
        with np.errstate(divide="ignore", invalid="ignore"):
            change = (100 * (last.mean() - first.mean())
                      / (first.mean() - dark_w))
            scatter = 100 * last.std() / abs(last.mean() - dark_w)
        line(f"last {SUMMARY_S:g} s", last.mean(),
             f"   {change:+.2f} % from the first {SUMMARY_S:g} s, "
             f"scatter {scatter:.2f} % rms")
    if closed is not None:
        after = p[t >= closed + SKIP_S]
        if after.size:
            line("dark after", after.mean())


class _LivePlot:
    """The live figure. Top: every reading against the time from the start,
    with the AOM switches marked. Below, if zoom: the readings while the AOM
    is open, against the time since it opened, on their own scale."""

    def __init__(self, zoom):
        rows = 2 if zoom else 1
        self.fig, axes = plt.subplots(rows, 1, figsize=(9, 3.5 * rows + 1),
                                      squeeze=False, constrained_layout=True)
        self.axes = list(axes[:, 0])
        ax = self.axes[0]
        (self.full,) = ax.plot([], [], "-", lw=0.8)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("power (mW)")
        ax.set_title("Ti:sapph power")
        self.zoom = None
        if zoom:
            ax = self.axes[1]
            (self.zoom,) = ax.plot([], [], "-", lw=0.8)
            ax.set_xlabel("time since the AOM opened (s)")
            ax.set_ylabel("power (mW)")
            ax.set_title(f"while the AOM is open, from {SKIP_S:g} s after "
                         "it opens")
        self.marked = set()  # the AOM switches drawn so far
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        plt.show(block=False)

    def _on_key(self, event):
        # a: follow the data again, after a zoom or pan fixed the axes
        if event.key == "a":
            for ax in self.axes:
                ax.set_autoscale_on(True)

    def update(self, times, powers, events):
        """Redraw with the readings so far. False once the window is
        closed."""
        if not plt.fignum_exists(self.fig.number):
            return False
        if not times:
            return True
        t = np.asarray(times)
        mw = 1e3 * np.asarray(powers)

        ax = self.axes[0]
        self.full.set_data(*_thin(t, mw))
        recent = mw[np.searchsorted(t, t[-1] - REFRESH_S):]
        ax.set_title(f"Ti:sapph power   now {_fmt_w(1e-3 * recent.mean())}")
        for key, label in (("aom_opened_s", "AOM opened"),
                           ("aom_closed_s", "AOM closed")):
            if events[key] is not None and key not in self.marked:
                ax.axvline(events[key], color="C1", ls="--", lw=1)
                # Halfway up: clear of the trace, which sits at the dark or
                # the lit level on either side of a switch.
                text = ax.text(events[key], 0.5, f" {label}", color="C1",
                               ha="left", va="center", clip_on=True,
                               transform=ax.get_xaxis_transform())
                text.set_in_layout(False)
                self.marked.add(key)

        opened, closed = events["aom_opened_s"], events["aom_closed_s"]
        if self.zoom is not None and opened is not None:
            i = np.searchsorted(t, opened + SKIP_S)
            j = t.size if closed is None else np.searchsorted(t, closed)
            self.zoom.set_data(*_thin(t[i:j] - opened, mw[i:j]))

        for ax in self.axes:
            ax.relim()
            ax.autoscale_view()  # leaves alone axes the user zoomed or panned
        # Draw and let the window catch up, without plt.pause, which raises
        # the window every time and so takes the focus off the console.
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        return True


def _thin(x, y):
    """At most MAX_PLOT_POINTS of the points, evenly picked, for drawing."""
    step = max(1, int(np.ceil(x.size / MAX_PLOT_POINTS)))
    return x[::step], y[::step]


def _fmt_w(power_w):
    """A power in W, written in the unit that suits it."""
    for scale, unit in ((1, "W"), (1e-3, "mW"), (1e-6, "uW")):
        if abs(power_w) >= scale:
            return f"{power_w / scale:.4g} {unit}"
    return f"{power_w / 1e-9:.4g} nW"


if __name__ == "__main__":
    main(
        # 30 s dark, the AOM open for 15 min, then 1 min dark again.
        duration_s=3.5 * 60,
        aom_channels=[TISAPPH_AOM_CHANNEL],
        aom_open_at_s=30,
        aom_close_at_s=2.5 * 60,
        # The Ti:sapph's wavelength, e.g. 800.0. None keeps the meter's
        # setting, which the run prints.
        meter_wavelength_nm=720,
        # About 30 ms a reading: lower for faster, higher for less noise.
        average_count=20,
    )
    plt.show()