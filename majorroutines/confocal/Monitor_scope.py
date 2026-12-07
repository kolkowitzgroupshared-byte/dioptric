"""
Long-term monitor of one scope channel, e.g. the PM100D analog output.

Every SAMPLE_INTERVAL_S seconds it reads the scope screen (1200 points) and
logs the mean voltage -- the signal level -- plus its std, min and max. It
runs for DURATION_MIN minutes, shows a live plot (latest trace, and the level
over time). With SAVE_DATA = True it also writes each reading to a CSV file
as it goes, so the data is safe even if the run stops early.

Stop early by closing the plot window or pressing Ctrl+C in the terminal.
Needs the scope_RIGO_ds1054z server running in LabRAD.

Load the data later with:  pandas.read_csv(path, comment="#")
"""
import csv
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import labrad
import matplotlib.pyplot as plt
import numpy as np

# ---- settings to change -----------------------------------------------------
DURATION_MIN = 2          # e.g. 5 for five minutes, 1440 for a day
SAMPLE_INTERVAL_S = 1.0    # time between readings
CHANNEL = 1                # scope channel the detector is connected to
TIME_PER_DIV_S = 0.01      # horizontal: seconds per square (12 squares across)
VOLTS_PER_DIV = 0.02       # vertical: volts per square (8 squares tall)
W_PER_V = None             # set this to log power too; see below
SAVE_DATA = False          # True: save readings to a CSV, and a PNG at the end
SAVE_DIR = Path.home() / "scope_logs"
GIVE_UP_AFTER_S = 300      # stop if no reading succeeds for this long
# -----------------------------------------------------------------------------
#
# TIME_PER_DIV_S / VOLTS_PER_DIV: None keeps what is set on the scope. The scope
# rounds to its nearest allowed value; the values in use are printed at start.
# Each reading averages 12 x TIME_PER_DIV_S, so keep that shorter than
# SAMPLE_INTERVAL_S. Choose VOLTS_PER_DIV small enough for fine voltage steps
# (one step = VOLTS_PER_DIV / 25) but large enough to keep the trace on screen.
#
# W_PER_V: with the PM100D on a fixed range (auto-range off), note the power on
# its display and the mean voltage logged here at the same moment; then
# W_PER_V = watts / volts. It changes if you change the range or wavelength.


def si(value, unit):
    """Format e.g. 0.01, "s" as "10 ms" for printing."""
    for factor, prefix in ((1, ""), (1e-3, "m"), (1e-6, "u")):
        if abs(value) >= factor:
            return f"{value / factor:.4g} {prefix}{unit}"
    return f"{value / 1e-9:.4g} n{unit}"


def time_unit(span_s):
    """Pick s, ms, us or ns so the trace's time axis reads naturally."""
    for scale, name in ((1, "s"), (1e3, "ms"), (1e6, "us"), (1e9, "ns")):
        if span_s * scale >= 1:
            return scale, name
    return 1e9, "ns"


def main():
    cxn = labrad.connect()
    scope = cxn.scope_RIGO_ds1054z

    # Every reading must be a fresh trace of the DC level.
    scope.write(f":CHAN{CHANNEL}:COUP DC")  # AC coupling would remove the level
    if TIME_PER_DIV_S is not None:
        scope.write(f":TIM:MAIN:SCAL {TIME_PER_DIV_S:E}")
    if VOLTS_PER_DIV is not None:
        scope.write(f":CHAN{CHANNEL}:SCAL {VOLTS_PER_DIV:E}")
    scope.write(":TRIG:SWE AUTO")           # refresh even without a trigger edge
    scope.run()

    # Read back what the scope actually uses: it rounds to allowed values.
    timebase = float(scope.query(":TIM:MAIN:SCAL?"))
    v_scale = float(scope.query(f":CHAN{CHANNEL}:SCAL?"))
    print(f"Scope: {si(timebase, 's')}/div -> each reading averages "
          f"{si(12 * timebase, 's')}; {si(v_scale, 'V')}/div -> screen "
          f"{si(8 * v_scale, 'V')} tall, steps of {si(v_scale / 25, 'V')}")
    if 12 * timebase > SAMPLE_INTERVAL_S:
        print("Note: each window is longer than SAMPLE_INTERVAL_S, so "
              "consecutive readings overlap. Lower TIME_PER_DIV_S or raise "
              "SAMPLE_INTERVAL_S.")

    started = datetime.now()
    csv_path = SAVE_DIR / f"scope_ch{CHANNEL}_{started:%Y-%m-%d_%H-%M-%S}.csv"
    if SAVE_DATA:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # Elapsed time in minutes, or hours for runs over two hours.
    hist_scale, hist_unit = (3600, "h") if DURATION_MIN > 120 else (60, "min")
    if W_PER_V:
        level_scale, level_label = 1e3 * W_PER_V, "Power (mW)"
    else:
        level_scale, level_label = 1.0, "Mean voltage (V)"

    plt.ion()
    fig, (ax_trace, ax_hist) = plt.subplots(2, 1, figsize=(9, 7))
    (trace_line,) = ax_trace.plot([], [])
    (hist_line,) = ax_hist.plot([], [])
    ax_trace.set_ylabel("Voltage (V)")
    ax_hist.set_xlabel(f"Elapsed time ({hist_unit})")
    ax_hist.set_ylabel(level_label)

    elapsed, levels = [], []
    start = time.monotonic()
    end = start + DURATION_MIN * 60
    next_read = start
    last_ok = start

    where = f"into {csv_path}" if SAVE_DATA else "(not saving)"
    print(f"Monitoring channel {CHANNEL} for {DURATION_MIN} min {where}")
    with (open(csv_path, "w", newline="") if SAVE_DATA else nullcontext()) as f:
        writer = None
        if f:
            f.write(f"# started {started:%Y-%m-%d %H:%M:%S}, channel {CHANNEL}, "
                    f"{timebase:g} s/div, {v_scale:g} V/div, W_PER_V={W_PER_V}\n")
            writer = csv.writer(f)
            header = ["time", "elapsed_s", "mean_V", "std_V", "min_V", "max_V"]
            writer.writerow(header + (["power_W"] if W_PER_V else []))
        try:
            while time.monotonic() < end and plt.fignum_exists(fig.number):
                # Wait for the next reading while keeping the window responsive.
                plt.pause(max(next_read - time.monotonic(), 0.001))
                next_read = max(next_read + SAMPLE_INTERVAL_S, time.monotonic())

                try:
                    t, v = scope.read_waveform(CHANNEL)
                except Exception as exc:
                    print(f"{datetime.now():%H:%M:%S} read failed: {exc}")
                    if time.monotonic() - last_ok > GIVE_UP_AFTER_S:
                        print("No successful reading for too long; stopping.")
                        break
                    continue
                last_ok = time.monotonic()

                now_s = last_ok - start
                mean = float(np.mean(v))
                if writer:
                    row = [datetime.now().isoformat(timespec="seconds"),
                           f"{now_s:.3f}", mean, float(np.std(v)),
                           float(np.min(v)), float(np.max(v))]
                    if W_PER_V:
                        row.append(mean * W_PER_V)
                    writer.writerow(row)
                    f.flush()  # on disk now, in case the run stops early

                elapsed.append(now_s / hist_scale)
                levels.append(mean * level_scale)

                scale, unit = time_unit(t[-1] - t[0])
                trace_line.set_data(t * scale, v)
                ax_trace.set_xlabel(f"Time ({unit})")
                ax_trace.set_title(f"Latest trace, channel {CHANNEL}")
                hist_line.set_data(elapsed, levels)
                ax_hist.set_title(f"{level_label}: {levels[-1]:.4g}   "
                                  f"({now_s / 60:.1f} of {DURATION_MIN} min)")
                for ax in (ax_trace, ax_hist):
                    ax.relim()
                    ax.autoscale_view()
                fig.tight_layout()
        except KeyboardInterrupt:
            print("Stopped with Ctrl+C.")

    if SAVE_DATA:
        print(f"Saved {len(levels)} readings to {csv_path}")
        try:
            fig.savefig(csv_path.with_suffix(".png"))
        except Exception:
            pass
    if plt.fignum_exists(fig.number):
        plt.ioff()
        plt.show()  # keep the final plot open until you close it


if __name__ == "__main__":
    main()