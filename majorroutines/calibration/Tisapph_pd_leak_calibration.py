# -*- coding: utf-8 -*-
"""
Tisapph_pd_leak_calibration

Calibrates the photodiode power monitor of the Ti:sapph power lock: at each
wavelength, how many volts the PDA8A2 on the pickoff's reflection gives per
W the pickoff transmits toward the dichroic,

    k = (V - V_dark) / P          (V/W)

with P read by the PM100D in the transmitted beam AT THE SAME TIME as the
photodiode. Reading both together is the point: the Ti:sapph's own power
pattern from point to point (and any drift) is in both and cancels in the
ratio, which is what spoiled ratios from separate sweeps (the old two-run
leak calibration, and the pickoff's R/T sweeps taken 30-90 min apart).

k contains everything between the pickoff and the DAQ: the pellicle's
reflection over transmission (its thin-film fringe), the photodiode's
responsivity and gain, any ND filter. So redo the calibration after changing
anything there, and calibrate at the wavelengths you will measure: near the
pellicle's reflection zero (~708 nm) k changes by ~50 % per nm, so
interpolating between calibrated wavelengths isn't good enough there.

SETUP
-----
Put the PM100D's sensor in the TRANSMITTED beam right after the pickoff,
where the dichroic's input is. That blocks the beam to the sample, so
nothing reaches the NV or the SPCM during the calibration. Leave the
photodiode exactly as it will be used.

THE SWEEP
---------
  0. AOM closed: the dark levels of the photodiode and of the meter.
  1. AOM open (held), and warmed up for aom_warmup_s.
  2. With use_plate: the plate calibration turn at the first wavelength
     (HwpPowerLock on the meter, which reads the transmitted power
     directly).
  3. For each wavelength: plate to its minimum, tune the Ti:sapph and the
     meter, relearn the plate's curve with a small step, lock to cal_power_w
     on the meter (the photodiode then reads about what it will in the run),
     then `pairs` meter readings, each paired with the photodiode readings
     taken during it. k is the ratio of the means over that block;
     k_err is the scatter of the pairs' ratios over sqrt(pairs).
  4. AOM closed: the dark levels again.

One file, rewritten every SAVE_EVERY wavelengths and at the end. Its name is
printed at the end: put it in PD_CAL_FILE of
confocal_tisapph_counts_vs_power_pd.

ALSO HERE
---------
  log_ratio(wavelength_nm, duration_s)   park at one wavelength and log k
                                         over time: the pickoff's stability
                                         test. Try ~712 nm (steep) and
                                         ~740 nm.
  compare_calibrations(file_a, file_b)   k of two calibrations, wavelength by
                                         wavelength: how much it moved
                                         between them.

FROM THE CONTROL PANEL
----------------------
    import majorroutines.calibration.Tisapph_pd_calibration as pd_cal
    pd_cal.main(np.arange(696, 741, 1.0), cal_power_w=1e-3)
    pd_cal.log_ratio(712.0, duration_s=1800)
"""

import time
import traceback

import labrad
import matplotlib.pyplot as plt
import numpy as np

import utils.kplotlib as kpl
import utils.tool_belt as tb
from utils import data_manager as dm
from utils import pd_power_meter as pdm
from majorroutines.calibration import Tisapph_power_lock as hwp

# After tuning, the plate steps up from its minimum to this u of the lock's
# curve (about 5 % of full transmission), as in the counts routine.
FIRST_STEP_U = -0.9

# Dark levels: how long to read, after waiting this long for the photodiode
# amp to settle from whatever was on before.
DARK_S = 1.0
DARK_SETTLE_S = 0.3

# The PM100D's USB link glitches now and then; retry a failed reading.
METER_RETRIES = 5
METER_RETRY_WAIT_S = 2.0

# Rewrite the data file every this many wavelengths, and at the end.
SAVE_EVERY = 5

# During the warm-up, print the photodiode this often, in s.
WARMUP_PRINT_S = 30.0

# The photodiode reading that counts as saturated at the calibration power:
# above this, the plate turns the power down and tries again.
REDUCE_FACTOR = 4.0


def main(
    wavelength_nm,
    cal_power_w=1e-3,
    pairs=50,
    meter_average_count=20,
    settle_s=10.0,
    tolerance=0.01,
    aom_channels=(hwp.TISAPPH_AOM_CHANNEL,),
    aom_warmup_s=60,
    use_plate=True,
    min_power_w=20e-6,
    pd_nplc=1.0,
    pd_vrange=10.0,
    do_plot=True,
    do_save=True,
):
    """Calibrate the photodiode at each wavelength.

    Args:
        wavelength_nm: the wavelengths, in the order to take them. Use the
            ones the counts routine will use.
        cal_power_w: the transmitted power to calibrate at, set on the meter
            by the plate (use_plate). About what the run will use.
        pairs: meter readings per wavelength, each paired with the
            photodiode over the same time.
        meter_average_count: samples the PM100D averages per reading (~3 ms
            each); 20 gives ~60 ms readings, about 3 photodiode readings.
        settle_s: wait after tuning.
        tolerance: how close the plate gets to cal_power_w. Loose is fine:
            k doesn't depend on the power.
        aom_channels: the Ti:sapph AOM's channel(s), held open.
        use_plate: set the power with the plate. False leaves the plate
            alone and calibrates at whatever power comes through (watch for
            saturation, flagged in the output).
        min_power_w: the light check on the plate calibration turn.
        pd_nplc, pd_vrange: the DAQ's aperture (power-line cycles) and fixed
            range. Keep them the same as in the counts routine.

    Returns the same dict that is saved.
    """
    wavelengths = np.atleast_1d(np.asarray(wavelength_nm, dtype=float)).ravel()
    n = int(wavelengths.size)
    if n == 0:
        raise ValueError("no wavelengths given")
    aom = ([] if aom_channels is None
           else np.atleast_1d(aom_channels).astype(int).tolist())
    warmup_s = float(aom_warmup_s) if aom else 0.0

    tb.reset_cfm()  # leaves the AOM closed, for the dark levels
    kpl.init_kplotlib()
    tisapph = tb.get_server_tisapph()
    pulsegen_server = tb.get_server_pulse_streamer()
    cxn = labrad.connect()

    rec = {key: np.full(n, np.nan) for key in (
        "meter_wavelength_nm", "pm_power_w", "pm_std_w", "pd_volts",
        "pd_std_v", "k_v_per_w", "k_err_v_per_w", "k_pair_scatter",
        "plate_angle_deg")}
    rec["pairs_used"] = np.zeros(n, dtype=int)
    rec["pd_readings"] = np.zeros(n, dtype=int)
    rec["status"] = [None] * n
    rec["saturated"] = [False] * n
    rec["ok"] = [False] * n
    darks = {}
    plate = {"calibration": None}
    settings = {
        "cal_power_w": float(cal_power_w),
        "pairs": int(pairs),
        "meter_average_count": int(meter_average_count),
        "settle_s": float(settle_s),
        "tolerance": float(tolerance),
        "aom_channels": aom,
        "aom_warmup_s": warmup_s,
        "use_plate": bool(use_plate),
    }
    timestamp = dm.get_time_stamp()
    out_path = dm.get_file_path(__file__, timestamp, "tisapph-pd-calibration")

    print("=" * 68)
    print(f"PHOTODIODE CALIBRATION   {n} wavelength{'s' * (n > 1)}, "
          f"{wavelengths.min():.2f}-{wavelengths.max():.2f} nm")
    print("=" * 68)
    print("meter     = PM100D in the TRANSMITTED beam, before the dichroic")
    print(f"power     = {hwp._fmt_w(cal_power_w)} set by the plate"
          if use_plate else "power     = whatever comes through (no plate)")
    print(f"pairs     = {pairs} per wavelength")
    if do_save:
        print(f"saving to  {out_path}")
    else:
        print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

    fig = axes = None
    pd = None
    done = 0
    t_run = time.perf_counter()
    tb.init_safe_stop()
    try:
        pm = _RetryingMeter(getattr(cxn, hwp.POWER_METER))
        motor = getattr(cxn, hwp.MOTOR)
        pd = pdm.PDPowerMeter(getattr(cxn, pdm.DAQ_SERVER), None,
                              nplc=pd_nplc, vrange=pd_vrange)
        pd.start()
        # Fail now, not at point 37, if the sensor doesn't cover the sweep.
        pm.set_wavelength(float(wavelengths.max()))
        pm.set_wavelength(float(wavelengths.min()))
        settings["meter_average_count"] = int(
            pm.set_average_count(int(meter_average_count)))

        # 0. Dark levels, AOM closed.
        darks.update(_darks(pm, pd, float(wavelengths[0])))
        settings["pd"] = pd.settings()
        print(f"\ndark      = photodiode {darks['pd_v'] * 1e3:.3f} mV "
              f"(+/- {darks['pd_std_v'] * 1e6:.0f} uV), meter "
              f"{hwp._fmt_w(darks['pm_w'])}; {pd.rate():.0f} photodiode "
              "readings/s")

        # 1. AOM open and warm.
        if aom:
            pulsegen_server.constant(aom, [], [])
            if warmup_s > 0:
                tisapph.set_wavelength_nm(float(wavelengths[0]))
                pm.set_wavelength(float(wavelengths[0]))
                print(f"\nwarming the AOM up: {warmup_s:g} s")
                if _warm_up(pd, pm, warmup_s):
                    raise KeyboardInterrupt

        if do_plot:
            fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

        # 2. The plate, on the meter, which reads the transmitted power.
        lock = None
        if use_plate:
            lock = hwp.HwpPowerLock(pm, motor, tolerance, readings_per_step=2)
            tisapph.set_wavelength_nm(float(wavelengths[0]))
            pm.set_wavelength(float(wavelengths[0]))
            time.sleep(settle_s)
            print(f"\ncalibrating the plate at {wavelengths[0]:g} nm...")
            plate["calibration"] = {"wavelength_nm": float(wavelengths[0]),
                                    **lock.calibrate(min_power_w)}

        # 3. Each wavelength.
        print()
        for i, wavelength in enumerate(wavelengths):
            if tb.safe_stop():
                print("\n[STOPPED] user interrupt")
                break
            pd.ensure_capacity()
            if lock is not None and i > 0:
                lock.set_power(0.0)  # minimum before tuning away
            tisapph.set_wavelength_nm(float(wavelength))
            rec["meter_wavelength_nm"][i] = pm.set_wavelength(float(wavelength))
            time.sleep(settle_s)

            status = "no plate"
            if lock is not None:
                if i > 0:
                    low = (lock._u(lock.angle), lock._read())
                    lock._move(lock._angle(FIRST_STEP_U))
                    step = (lock._u(lock.angle), lock._read())
                    line = hwp._line_through(low, step)
                    if line is not None:
                        lock.shape = line
                status = lock.set_power(cal_power_w)["status"]
                pd.read_volts(10)
                if pd.last_saturated:
                    status = lock.set_power(cal_power_w / REDUCE_FACTOR)[
                        "status"] + "_reduced"
                rec["plate_angle_deg"][i] = lock.angle
            rec["status"][i] = status

            block = _measure_pairs(pm, pd, pairs, darks["pm_w"], darks["pd_v"])
            for key in ("pm_power_w", "pm_std_w", "pd_volts", "pd_std_v",
                        "k_v_per_w", "k_err_v_per_w", "k_pair_scatter"):
                rec[key][i] = block[key]
            rec["pairs_used"][i] = block["pairs_used"]
            rec["pd_readings"][i] = block["pd_readings"]
            rec["saturated"][i] = block["saturated"]
            rec["ok"][i] = bool(np.isfinite(block["k_v_per_w"])
                                and block["k_v_per_w"] > 0
                                and not block["saturated"])
            done = i + 1

            note = "" if rec["ok"][i] else "   <-- NOT USABLE"
            if block["saturated"]:
                note = "   <-- SATURATED, not usable"
            print(f"  [{done:>3d}/{n}] {wavelength:8.3f} nm  "
                  f"{hwp._fmt_w(block['pm_power_w']):>10s}  "
                  f"{block['pd_volts'] * 1e3:9.3f} mV  "
                  f"k = {block['k_v_per_w']:9.4g} V/W "
                  f"+/- {100 * block['k_pair_scatter']:.2f} %/pair  "
                  f"({status}){note}")
            if do_plot:
                _draw_calibration(axes, wavelengths[:done], rec, done)
            if do_save and done % SAVE_EVERY == 0:
                _save(_package(timestamp, wavelengths, rec, darks, plate,
                               settings, done, time.perf_counter() - t_run),
                      out_path)

    except KeyboardInterrupt:
        print("\ninterrupted -- saving what we have")
    finally:
        try:
            pulsegen_server.reset()  # closes the AOM
        except Exception:
            print(traceback.format_exc())
        if pd is not None and pd.running:
            try:
                end = _darks(pm, pd, None)
                darks.update({f"{key}_end": value for key, value in end.items()})
                print(f"\ndark at the end: photodiode "
                      f"{end['pd_v'] * 1e3:.3f} mV (start "
                      f"{darks['pd_v'] * 1e3:.3f}), meter "
                      f"{hwp._fmt_w(end['pm_w'])}")
            except Exception:
                print(traceback.format_exc())
            try:
                settings["pd"] = pd.settings()
                pd.stop()
            except Exception:
                print(traceback.format_exc())
        tb.reset_cfm()
        tb.reset_safe_stop()
        cxn.disconnect()
        raw = _package(timestamp, wavelengths, rec, darks, plate, settings,
                       done, time.perf_counter() - t_run)
        if do_save and done:
            _save(raw, out_path, fig)
            print(f"\nSaved {done}/{n} wavelengths to {out_path}")
            print("For the counts routine:")
            print(f'    PD_CAL_FILE = r"{out_path}"')
    return raw


def log_ratio(
    wavelength_nm,
    duration_s=1800.0,
    every_s=5.0,
    pairs=10,
    cal_power_w=1e-3,
    meter_average_count=20,
    settle_s=5.0,
    tolerance=0.03,
    aom_channels=(hwp.TISAPPH_AOM_CHANNEL,),
    aom_warmup_s=60,
    use_plate=True,
    min_power_w=20e-6,
    pd_nplc=1.0,
    pd_vrange=10.0,
    do_plot=True,
    do_save=True,
):
    """Park at one wavelength and log k against the meter for duration_s.

    The pickoff's stability test: k moves when the pellicle's fringes move
    (humidity, temperature, angle), most on the steep parts of its
    reflection curve. Run it at ~712 nm, where a 0.36 nm shift of the
    fringes changes k by ~18 %, and at ~740 nm for comparison. Same setup as
    main(): the PM100D in the transmitted beam.

    Every every_s: `pairs` meter readings with the photodiode over the same
    time, as in main(). The plot shows k against its first value, in %.
    The summary gives its rms, peak-to-peak and linear drift per hour.
    """
    wavelength_nm = float(wavelength_nm)
    aom = ([] if aom_channels is None
           else np.atleast_1d(aom_channels).astype(int).tolist())
    warmup_s = float(aom_warmup_s) if aom else 0.0

    tb.reset_cfm()
    kpl.init_kplotlib()
    tisapph = tb.get_server_tisapph()
    pulsegen_server = tb.get_server_pulse_streamer()
    cxn = labrad.connect()

    log = {key: [] for key in ("time_s", "pm_power_w", "pd_volts", "k_v_per_w",
                               "k_err_v_per_w", "saturated")}
    darks = {}
    settings = {
        "wavelength_nm": wavelength_nm,
        "duration_s": float(duration_s),
        "every_s": float(every_s),
        "pairs": int(pairs),
        "cal_power_w": float(cal_power_w),
        "aom_channels": aom,
        "aom_warmup_s": warmup_s,
        "use_plate": bool(use_plate),
    }
    timestamp = dm.get_time_stamp()
    out_path = dm.get_file_path(__file__, timestamp, "tisapph-pd-ratio-log")
    print("=" * 68)
    print(f"PHOTODIODE RATIO LOG   {wavelength_nm:g} nm, {duration_s / 60:g} "
          f"min, every {every_s:g} s")
    print("=" * 68)

    fig = axes = None
    pd = None
    tb.init_safe_stop()
    try:
        pm = _RetryingMeter(getattr(cxn, hwp.POWER_METER))
        motor = getattr(cxn, hwp.MOTOR)
        pd = pdm.PDPowerMeter(getattr(cxn, pdm.DAQ_SERVER), None,
                              nplc=pd_nplc, vrange=pd_vrange)
        pd.start()
        pm.set_average_count(int(meter_average_count))
        tisapph.set_wavelength_nm(wavelength_nm)
        settings["meter_wavelength_nm"] = float(pm.set_wavelength(wavelength_nm))
        darks.update(_darks(pm, pd, None))
        print(f"dark      = photodiode {darks['pd_v'] * 1e3:.3f} mV, meter "
              f"{hwp._fmt_w(darks['pm_w'])}")
        if aom:
            pulsegen_server.constant(aom, [], [])
            if warmup_s > 0:
                print(f"\nwarming the AOM up: {warmup_s:g} s")
                if _warm_up(pd, pm, warmup_s):
                    raise KeyboardInterrupt
        time.sleep(settle_s)
        if use_plate:
            lock = hwp.HwpPowerLock(pm, motor, tolerance, readings_per_step=2)
            print("\ncalibrating the plate...")
            lock.calibrate(min_power_w)
            result = lock.set_power(cal_power_w)
            print(f"  plate at {result['angle_deg']:.2f} deg, "
                  f"{hwp._fmt_w(result['power_w'])} ({result['status']})")
        if do_plot:
            fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

        print("\n   time       k (V/W)     vs first    meter       photodiode")
        t0 = time.perf_counter()
        next_print = t0
        while time.perf_counter() - t0 < duration_s:
            start = time.perf_counter()
            if tb.safe_stop():
                print("\n[STOPPED] user interrupt")
                break
            pd.ensure_capacity()
            block = _measure_pairs(pm, pd, pairs, darks["pm_w"], darks["pd_v"])
            log["time_s"].append(start - t0)
            log["pm_power_w"].append(block["pm_power_w"])
            log["pd_volts"].append(block["pd_volts"])
            log["k_v_per_w"].append(block["k_v_per_w"])
            log["k_err_v_per_w"].append(block["k_err_v_per_w"])
            log["saturated"].append(block["saturated"])
            k = np.asarray(log["k_v_per_w"])
            if time.perf_counter() >= next_print:
                next_print += 60.0
                print(f"  {(start - t0) / 60:6.1f} min  {k[-1]:10.5g}  "
                      f"{100 * (k[-1] / k[0] - 1):+8.2f} %  "
                      f"{hwp._fmt_w(block['pm_power_w']):>10s}  "
                      f"{block['pd_volts'] * 1e3:8.3f} mV")
            if do_plot:
                _draw_ratio_log(axes, log)
            time.sleep(max(0.0, start + every_s - time.perf_counter()))
    except KeyboardInterrupt:
        print("\ninterrupted -- saving what we have")
    finally:
        try:
            pulsegen_server.reset()
        except Exception:
            print(traceback.format_exc())
        if pd is not None and pd.running:
            try:
                end = _darks(pm, pd, None)
                darks.update({f"{key}_end": value for key, value in end.items()})
                settings["pd"] = pd.settings()
                pd.stop()
            except Exception:
                print(traceback.format_exc())
        tb.reset_cfm()
        tb.reset_safe_stop()
        cxn.disconnect()
        summary = _ratio_summary(log)
        if summary:
            print(f"\nk over {summary['span_min']:.1f} min: mean "
                  f"{summary['mean']:.5g} V/W, rms {summary['rms_pct']:.2f} %, "
                  f"peak-to-peak {summary['ptp_pct']:.2f} %, drift "
                  f"{summary['drift_pct_per_h']:+.2f} %/h")
        raw = {
            "timestamp": timestamp,
            "routine": "tisapph_pd_ratio_log",
            "power_meter": hwp.POWER_METER,
            **{key: list(map(_plain, value)) for key, value in log.items()},
            "summary": summary,
            "darks": darks,
            **settings,
        }
        if do_save and log["time_s"]:
            _save(raw, out_path, fig)
            print(f"Saved to {out_path}")
    return raw


def compare_calibrations(file_a, file_b, do_plot=True):
    """k of two calibrations at the wavelengths both have (within
    EXACT_TOL_NM): how much the photodiode's calibration moved between them.
    Prints the change wavelength by wavelength and returns it."""
    a = pdm.PDCalibration.load(file_a)
    b = pdm.PDCalibration.load(file_b)
    rows = []
    for wl, ka in zip(a.wavelength_nm, a.k_v_per_w):
        j = int(np.argmin(np.abs(b.wavelength_nm - wl)))
        if abs(b.wavelength_nm[j] - wl) <= pdm.EXACT_TOL_NM:
            rows.append((float(wl), float(ka), float(b.k_v_per_w[j])))
    if not rows:
        print("The two calibrations share no wavelengths.")
        return None
    wl, ka, kb = (np.array(col) for col in zip(*rows))
    change = 100 * (kb / ka - 1)
    print(f"{'nm':>8s} {'k first':>11s} {'k second':>11s} {'change':>9s}")
    for row in zip(wl, ka, kb, change):
        print(f"{row[0]:8.2f} {row[1]:11.5g} {row[2]:11.5g} {row[3]:+8.2f} %")
    print(f"rms change {np.sqrt(np.mean(change ** 2)):.2f} %, largest "
          f"{change[np.argmax(np.abs(change))]:+.2f} % at "
          f"{wl[np.argmax(np.abs(change))]:.2f} nm")
    if do_plot:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(wl, change, "o-")
        ax.axhline(0, color="gray", lw=0.7)
        ax.set_xlabel("wavelength (nm)")
        ax.set_ylabel("k change (%)")
        ax.set_title("photodiode calibration: second vs first")
        fig.tight_layout()
        plt.show(block=False)
    return {"wavelength_nm": wl.tolist(), "k_first": ka.tolist(),
            "k_second": kb.tolist(), "change_pct": change.tolist()}


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------


class _RetryingMeter:
    """The power meter server with failed readings retried, so a dropped USB
    transfer costs a few seconds rather than the run. Everything other than
    get_power passes straight through to the server."""

    def __init__(self, server):
        self._server = server
        self.failures = 0

    def get_power(self):
        for attempt in range(METER_RETRIES + 1):
            try:
                return self._server.get_power()
            except Exception as err:
                if attempt == METER_RETRIES:
                    raise
                self.failures += 1
                lines = [line.strip() for line in str(err).splitlines()
                         if line.strip()
                         and not line.strip().startswith("[payload")]
                print(f"  [meter] reading failed, retrying in "
                      f"{METER_RETRY_WAIT_S:g} s: "
                      f"{lines[-1] if lines else repr(err)}")
                time.sleep(METER_RETRY_WAIT_S)

    def __getattr__(self, name):
        return getattr(self._server, name)


def _darks(pm, pd, wavelength_nm):
    """Photodiode and meter with the AOM closed (call it closed)."""
    if wavelength_nm is not None:
        pm.set_wavelength(float(wavelength_nm))
    time.sleep(DARK_SETTLE_S)
    pd_v, pd_std = pd.measure_dark(DARK_S)
    pm_w = float(np.mean([pm.get_power() for _ in range(5)]))
    return {"pd_v": pd_v, "pd_std_v": pd_std, "pm_w": pm_w}


def _measure_pairs(pm, pd, n_pairs, pm_dark_w, pd_dark_v):
    """n_pairs meter readings, each paired with the photodiode readings
    taken during it. k is the ratio of the block's means (above dark);
    the pairs' ratios give its scatter."""
    first = pd.mark() + 1
    windows = []
    for _ in range(int(n_pairs)):
        t_a = time.perf_counter()
        power = float(pm.get_power())
        t_b = time.perf_counter()
        windows.append((t_a, t_b, power - pm_dark_w))
        pd.poll()
    # The photodiode readings that cover the last meter reading.
    time.sleep(2 * pd.aperture_s + 0.05)
    pd.poll()
    t, v = pd.readings(first)
    powers = np.array([w[2] for w in windows])
    in_block = (t >= windows[0][0]) & (t <= windows[-1][1])
    v_block = v[in_block] if in_block.any() else v
    ratios = []
    for t_a, t_b, power in windows:
        sel = (t >= t_a) & (t <= t_b)
        if sel.any() and power > 0:
            ratios.append((v[sel].mean() - pd_dark_v) / power)
    ratios = np.asarray(ratios)
    p_mean = float(powers.mean())
    k = ((float(v_block.mean()) - pd_dark_v) / p_mean if p_mean > 0
         else float("nan"))
    if ratios.size >= 2:
        scatter = float(ratios.std(ddof=1) / abs(ratios.mean()))
        k_err = abs(k) * scatter / np.sqrt(ratios.size)
    else:
        scatter = k_err = float("nan")
    return {
        "pm_power_w": p_mean,
        "pm_std_w": float(powers.std(ddof=1)) if powers.size > 1 else 0.0,
        "pd_volts": float(v_block.mean()),
        "pd_std_v": (float(v_block.std(ddof=1)) if v_block.size > 1
                     else 0.0),
        "k_v_per_w": k,
        "k_err_v_per_w": float(k_err),
        "k_pair_scatter": scatter,
        "pairs_used": int(ratios.size),
        "pd_readings": int(v_block.size),
        "saturated": bool(np.any(v_block >= pd.saturation_v)),
    }


def _warm_up(pd, pm, duration_s):
    """Hold for duration_s with the AOM open, printing the photodiode and
    the meter now and then. Returns whether the safe-stop key cut it
    short."""
    t0 = time.perf_counter()
    next_print = t0
    while time.perf_counter() - t0 < duration_s:
        if tb.safe_stop():
            return True
        if time.perf_counter() >= next_print:
            next_print += WARMUP_PRINT_S
            volts = pd.read_volts(20)
            print(f"  {time.perf_counter() - t0:5.0f} s   photodiode "
                  f"{volts * 1e3:9.3f} mV   meter "
                  f"{hwp._fmt_w(pm.get_power())}")
        time.sleep(1.0)
        pd.poll()
        pd.ensure_capacity()
    return False


def _ratio_summary(log):
    k = np.asarray(log["k_v_per_w"], dtype=float)
    t = np.asarray(log["time_s"], dtype=float)
    good = np.isfinite(k) & ~np.asarray(log["saturated"], dtype=bool)
    if good.sum() < 2:
        return None
    k, t = k[good], t[good]
    mean = float(k.mean())
    slope = np.polyfit(t / 3600.0, k / mean, 1)[0] if np.ptp(t) > 0 else 0.0
    return {
        "mean": mean,
        "rms_pct": float(100 * k.std(ddof=1) / mean),
        "ptp_pct": float(100 * np.ptp(k) / mean),
        "drift_pct_per_h": float(100 * slope),
        "span_min": float((t[-1] - t[0]) / 60),
        "points": int(k.size),
    }


def _package(timestamp, wavelengths, rec, darks, plate, settings, done,
             elapsed_s):
    """One flat dict with everything needed to re-analyse offline. Not
    measured: NaN (None for status)."""
    return {
        "timestamp": timestamp,
        "routine": "tisapph_pd_calibration",
        "power_meter": hwp.POWER_METER,
        "daq_server": pdm.DAQ_SERVER,
        # the photodiode's volts above dark per W transmitted toward the
        # dichroic: what PDCalibration reads
        "wavelength_nm": wavelengths.tolist(),
        "k_v_per_w": rec["k_v_per_w"].tolist(),
        "k_err_v_per_w": rec["k_err_v_per_w"].tolist(),
        "ok": list(rec["ok"]),
        "points_completed": int(done),
        # what went into each k
        "meter_wavelength_nm": rec["meter_wavelength_nm"].tolist(),
        "pm_power_w": rec["pm_power_w"].tolist(),
        "pm_std_w": rec["pm_std_w"].tolist(),
        "pd_volts": rec["pd_volts"].tolist(),
        "pd_std_v": rec["pd_std_v"].tolist(),
        # scatter of the pairs' k, as a fraction: how well a single pair of
        # readings agrees with the block
        "k_pair_scatter": rec["k_pair_scatter"].tolist(),
        "pairs_used": rec["pairs_used"].tolist(),
        "pd_readings": rec["pd_readings"].tolist(),
        "saturated": list(rec["saturated"]),
        "status": list(rec["status"]),
        "plate_angle_deg": rec["plate_angle_deg"].tolist(),
        # dark levels, start and (with _end) end: photodiode in V, meter in W
        "darks": darks,
        "plate": plate,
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


def _draw_calibration(axes, wavelengths, rec, done):
    k = rec["k_v_per_w"][:done]
    err = rec["k_err_v_per_w"][:done]
    ok = np.asarray(rec["ok"][:done], dtype=bool)
    for ax in axes:
        ax.cla()
    axes[0].errorbar(wavelengths[ok], k[ok], yerr=err[ok], fmt="o", ms=3,
                     capsize=2, label="k")
    if (~ok).any():
        axes[0].plot(wavelengths[~ok], k[~ok], "x", color="red",
                     label="not usable")
        axes[0].legend(fontsize=8)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("k = (V - dark) / P  (V/W)")
    axes[0].set_title("photodiode calibration")
    axes[1].plot(wavelengths, 1e3 * rec["pm_power_w"][:done], "o-", ms=3,
                 label="meter (mW)")
    axes[1].plot(wavelengths, rec["pd_volts"][:done], "s-", ms=3,
                 label="photodiode (V)")
    axes[1].set_xlabel("wavelength (nm)")
    axes[1].legend(fontsize=8)
    axes[0].figure.tight_layout()
    plt.pause(0.01)


def _draw_ratio_log(axes, log):
    t = np.asarray(log["time_s"]) / 60
    k = np.asarray(log["k_v_per_w"], dtype=float)
    for ax in axes:
        ax.cla()
    axes[0].plot(t, 100 * (k / k[0] - 1), ".-")
    axes[0].set_ylabel("k vs first (%)")
    axes[0].set_title("photodiode ratio over time")
    axes[1].plot(t, 1e3 * np.asarray(log["pm_power_w"]), ".-", label="meter (mW)")
    axes[1].plot(t, np.asarray(log["pd_volts"]), ".-", label="photodiode (V)")
    axes[1].set_xlabel("time (min)")
    axes[1].legend(fontsize=8)
    axes[0].figure.tight_layout()
    plt.pause(0.01)


def _plain(value):
    """numpy scalars to plain Python, for the data file."""
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return float(value)


if __name__ == "__main__":
    main(np.arange(696.0, 740.0, 0.3), cal_power_w=0.5e-3)
    plt.show()