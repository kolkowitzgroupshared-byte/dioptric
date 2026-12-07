# -*- coding: utf-8 -*-
"""
Ti:Sapph version of optimize_green_power.py.

Sweep Ti:Sapph power at one Ti:Sapph wavelength (and optionally the
spin-readout duration) and measure spin-readout SNR at each (power, readout)
point. Per-rep SNR is defined as

    SNR = (ref - sig) / sqrt(ref + sig)

where `ref` and `sig` are total counts summed across all runs in the MW-OFF
(ms=0) and MW-ON (ms=+/-1) gates of the `spin_contrast_simple_tisapph.py`
sequence, in which the Ti:Sapph (not the green) does the polarization and
readout pulses.

Power is set with HwpPowerLock.set_power from Tisapph_power_lock.py, following
the "FROM ANOTHER ROUTINE" notes there:
  - once, at the start: tune the Ti:Sapph and the meter to `wavelength_nm`,
    then calibrate the plate (the turn passes full transmission, so the sample
    briefly gets the laser's full power);
  - at each point: hold the AOM open so the meter sees the light, and turn the
    plate until the meter reads the target times the leak ratio.

`powers_mW` are targets for the power between the PBS and the dichroic. The
power the lock reached is saved for every point, and the plots use it (the
mean over runs). Points the lock can't reach (above_max, below_min) are
skipped; resolution and max_moves points are measured at the power reached.

Power is the outer loop: each power is set once per run, and every readout
time is measured at it before moving on. The plate stays at the last power.

@author: chemistatcode
Date: November 13th 2026 (adapted from optimize_green_power.py, April 15th 2026)
"""

import time
import traceback

import matplotlib.pyplot as plt
import numpy as np

import majorroutines.targeting as targeting
import majorroutines.calibration.Tisapph_power_lock as power_lock 
import utils.kplotlib as kpl
import utils.tool_belt as tb
from utils import common
from utils import data_manager as dm
from utils.constants import VirtualLaserKey


SEQ_NAME = "spin_contrast_simple_tisapph.py"

# Same as Tisapph_power_lock.main's defaults
LOCK_READINGS_PER_STEP = 5  # meter readings averaged at each plate angle
METER_AVERAGE_COUNT = 20  # samples the meter averages into each reading
MIN_POWER_W = 10e-9  # light check, on the meter

# Lock outcomes that leave the power away from the target: skip those points
SKIP_STATUSES = ("above_max", "below_min")


def _get_pulse_duration_ns(nv_sig, vkey, fallback_ns):
    pulse_durations = getattr(nv_sig, "pulse_durations", None)
    if pulse_durations is None:
        return int(fallback_ns)
    try:
        return int(pulse_durations.get(vkey, fallback_ns))
    except Exception:
        return int(fallback_ns)


def _mean_over_runs(values, mask):
    """Mean over runs (axis 0) where mask is True; NaN where it never is."""
    n = mask.sum(axis=0)
    total = np.where(mask, values, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, total / n, np.nan)


def main(
    nv_sig,
    wavelength_nm,
    powers_mW,
    readout_times_ns=None,
    num_reps=1000,
    num_runs=1,
    uwave_ind=0,
    uwave_freq_ghz=None,
    uwave_power_dbm=None,
    pi_pulse_ns=None,
    pol_ns=None,
    aom_channels=(power_lock.TISAPPH_AOM_CHANNEL,),
    lock_tolerance=0.01,
    wavelength_settle_s=1.0,
    optimize_between_runs=False,
    optimize_every_n_powers=None,
    randomize_power_order=False,
    do_plot=True,
):
    """
    wavelength_nm: Ti:Sapph wavelength, set once at the start.
    powers_mW: target powers between the PBS and the dichroic, in mW.
    pol_ns / readout_times_ns: default to the SPIN_POL / SPIN_READOUT durations,
        same as the green routine. Pass them to use Ti:Sapph-specific values.
    aom_channels: held open while the lock reads the meter, as in
        Tisapph_power_lock.main. Meter after the AOM: the AOM's channel.
        Meter before it: None.
    lock_tolerance: how close to the target counts as there, as a fraction
        of the target (Tisapph_power_lock.main's tolerance).
    wavelength_settle_s: wait after tuning, before the plate calibration.
    """
    cxn = common.labrad_connect()
    return main_with_cxn(
        cxn,
        nv_sig,
        wavelength_nm,
        powers_mW,
        readout_times_ns=readout_times_ns,
        num_reps=num_reps,
        num_runs=num_runs,
        uwave_ind=uwave_ind,
        uwave_freq_ghz=uwave_freq_ghz,
        uwave_power_dbm=uwave_power_dbm,
        pi_pulse_ns=pi_pulse_ns,
        pol_ns=pol_ns,
        aom_channels=aom_channels,
        lock_tolerance=lock_tolerance,
        wavelength_settle_s=wavelength_settle_s,
        optimize_between_runs=optimize_between_runs,
        optimize_every_n_powers=optimize_every_n_powers,
        randomize_power_order=randomize_power_order,
        do_plot=do_plot,
    )


def main_with_cxn(
    cxn,
    nv_sig,
    wavelength_nm,
    powers_mW,
    readout_times_ns,
    num_reps,
    num_runs,
    uwave_ind,
    uwave_freq_ghz,
    uwave_power_dbm,
    pi_pulse_ns,
    pol_ns,
    aom_channels,
    lock_tolerance,
    wavelength_settle_s,
    optimize_between_runs,
    optimize_every_n_powers,
    randomize_power_order,
    do_plot,
):
    # -------------------- Setup --------------------
    # Don't reset_cfm at entry, same as optimize_green_power.py.
    kpl.init_kplotlib()

    wavelength_nm = float(wavelength_nm)
    powers_mW = np.asarray(powers_mW, dtype=float).ravel()
    aom = (
        [] if aom_channels is None
        else np.atleast_1d(aom_channels).astype(int).tolist()
    )

    # The meter reads the dichroic's leak, this fraction of the power between
    # the PBS and the dichroic. Raises now, before anything moves, if
    # wavelength_nm is outside the leak calibration.
    ratio, leak_record = power_lock.leak_ratio()
    leak = float(ratio(wavelength_nm))

    pulsegen_server = tb.get_server_pulse_streamer()
    counter_server = tb.get_server_counter()
    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))
    tisapph = tb.get_server_tisapph()
    pm = getattr(cxn, power_lock.POWER_METER)
    motor = getattr(cxn, power_lock.MOTOR)

    # Override pi_pulse by mutating the live config dict; the sequence fetches
    # pi_pulse via get_virtual_sig_gen_dict on each stream_load, so the
    # override propagates. Restored in the finally block below.
    orig_pi_pulse = vsg["pi_pulse"]
    if pi_pulse_ns is not None:
        vsg["pi_pulse"] = int(pi_pulse_ns)

    if uwave_freq_ghz is None:
        uwave_freq_ghz = float(vsg["frequency"])
    else:
        uwave_freq_ghz = float(uwave_freq_ghz)
    if uwave_power_dbm is None:
        uwave_power_dbm = float(vsg["uwave_power"])
    else:
        uwave_power_dbm = float(uwave_power_dbm)

    # The Ti:Sapph sequence ignores the laser vkeys; they're only used here for
    # default pulse durations (the same defaults the green routine uses).
    spin_pol_vkey = VirtualLaserKey.SPIN_POL
    readout_vkey = VirtualLaserKey.SPIN_READOUT
    vld_pol = tb.get_virtual_laser_dict(spin_pol_vkey)
    vld_readout = tb.get_virtual_laser_dict(readout_vkey)
    if pol_ns is None:
        pol_ns = _get_pulse_duration_ns(nv_sig, spin_pol_vkey, vld_pol["duration"])
    pol_ns = int(pol_ns)

    # -------------------- Normalize inputs --------------------
    num_runs = int(num_runs)

    if readout_times_ns is None:
        default_readout = _get_pulse_duration_ns(
            nv_sig, readout_vkey, vld_readout["duration"]
        )
        readout_times_ns = [int(default_readout)]
    else:
        readout_times_ns = np.atleast_1d(readout_times_ns).astype(int).tolist()

    n_readouts = len(readout_times_ns)
    n_powers = powers_mW.size

    def seq_args_for(readout):
        # laser_power=None: the Ti:Sapph AOM is gated digitally by the sequence
        return [
            int(pol_ns),
            int(readout),
            int(uwave_ind),
            spin_pol_vkey,
            readout_vkey,
            None,
        ]

    # Per-run storage — shape (num_runs, n_readouts, n_powers)
    ref_counts_all = np.full((num_runs, n_readouts, n_powers), np.nan, dtype=float)
    sig_counts_all = np.full((num_runs, n_readouts, n_powers), np.nan, dtype=float)

    # What the lock did at each (run, power)
    lock_status_all = [[None] * n_powers for _ in range(num_runs)]
    reached_mW_all = np.full((num_runs, n_powers), np.nan, dtype=float)
    plate_angle_all = np.full((num_runs, n_powers), np.nan, dtype=float)
    plate_fit = None
    meter_wavelength_nm = None
    stop_reason = None

    rng = np.random.default_rng()

    # Final summary arrays
    ref_totals = np.full((n_readouts, n_powers), np.nan, dtype=float)
    sig_totals = np.full((n_readouts, n_powers), np.nan, dtype=float)
    contrasts = np.full((n_readouts, n_powers), np.nan, dtype=float)
    snr_per_rep = np.full((n_readouts, n_powers), np.nan, dtype=float)

    # -------------------- Live figure --------------------
    if do_plot and n_powers > 0:
        fig, (ax_snr, ax_contrast) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
        fig.suptitle(f"Ti:Sapph power optimization at {wavelength_nm:.2f} nm")
        ax_snr.set_ylabel("SNR")
        ax_snr.grid(True, linestyle="--", alpha=0.5)
        ax_contrast.set_xlabel("Ti:Sapph power between PBS and dichroic (mW)")
        ax_contrast.set_ylabel("Contrast (%)")
        ax_contrast.grid(True, linestyle="--", alpha=0.5)
        colors = plt.cm.viridis(np.linspace(0.15, 0.85, max(n_readouts, 1)))
        lines_snr = []
        lines_contrast = []
        for ir in range(n_readouts):
            (l_snr,) = ax_snr.plot([], [], "o-", color=colors[ir],
                                   label=f"{readout_times_ns[ir]} ns")
            (l_con,) = ax_contrast.plot([], [], "o-", color=colors[ir],
                                        label=f"{readout_times_ns[ir]} ns")
            lines_snr.append(l_snr)
            lines_contrast.append(l_con)
        ax_snr.legend(loc="best")
        ax_contrast.legend(loc="best")
        plt.tight_layout()
    else:
        fig = None

    # -------------------- Sweep --------------------
    tb.init_safe_stop()
    try:
        # Load the sequence once before anything moves, so a config problem
        # (e.g. the Ti:Sapph name in the sequence file) shows up right away.
        pulsegen_server.stream_load(
            SEQ_NAME, tb.encode_seq_args(seq_args_for(readout_times_ns[0]))
        )

        # Tune the Ti:Sapph and the meter's correction once, and leave them.
        print(f"Tuning Ti:Sapph to {wavelength_nm:.3f} nm "
              f"(meter sees {100 * leak:.3g} % of the power, via the leak)")
        tisapph.set_wavelength_nm(wavelength_nm)
        meter_wavelength_nm = float(pm.set_wavelength(wavelength_nm))
        pm.set_average_count(METER_AVERAGE_COUNT)
        time.sleep(float(wavelength_settle_s))

        # Plate calibration, once. The meter needs the AOM open if it sits
        # after it. The turn passes full transmission, so the sample briefly
        # gets the laser's full power.
        if aom:
            pulsegen_server.constant(aom, [], [])
        lock = power_lock.HwpPowerLock(
            pm, motor, lock_tolerance, LOCK_READINGS_PER_STEP
        )
        print("Calibrating the plate...")
        plate_fit = lock.calibrate(MIN_POWER_W)
        full_mW = plate_fit["full_power_w"] / leak * 1e3
        floor_mW = plate_fit["minimum_power_w"] / leak * 1e3
        print(f"  Between the PBS and the dichroic: {full_mW:.3f} mW at full "
              f"transmission, {floor_mW:.4f} mW at the minimum")
        out_of_range = powers_mW[(powers_mW > full_mW) | (powers_mW < floor_mW)]
        if out_of_range.size:
            print(f"  WARNING: {out_of_range.size} target(s) outside that range "
                  f"({', '.join(f'{p:g}' for p in out_of_range)} mW). The lock "
                  "will likely end above_max or below_min there, and those "
                  "points get skipped.")

        for run_ind in range(num_runs):
            if tb.safe_stop() or stop_reason:
                break

            print(f"\nRun {run_ind + 1}/{num_runs}")

            if randomize_power_order:
                order = rng.permutation(n_powers)
            else:
                order = np.arange(n_powers)

            for step, ip in enumerate(order):
                if tb.safe_stop():
                    break
                ip = int(ip)
                p_mW = float(powers_mW[ip])

                # Drift compensation: once per run, plus every
                # optimize_every_n_powers powers if that's set
                if optimize_between_runs and (
                    step == 0
                    or (
                        optimize_every_n_powers is not None
                        and step % int(optimize_every_n_powers) == 0
                    )
                ):
                    try:
                        targeting.compensate_for_drift(nv_sig, no_crash=True)
                    except Exception:
                        traceback.print_exc()

                # Set the power: AOM open so the meter sees the light, then
                # turn the plate until the meter reads target x leak ratio.
                if aom:
                    pulsegen_server.constant(aom, [], [])
                try:
                    result = lock.set_power(p_mW * 1e-3 * leak)
                except Exception:
                    traceback.print_exc()
                    lock_status_all[run_ind][ip] = "error"
                    print(f"  set_power failed at {p_mW:.3f} mW; skipping this point.")
                    continue
                status = result["status"]
                if status == "above_max" and result["power_w"] < MIN_POWER_W:
                    status = "no_light"
                reached_mW = result["power_w"] / leak * 1e3
                lock_status_all[run_ind][ip] = status
                reached_mW_all[run_ind, ip] = reached_mW
                plate_angle_all[run_ind, ip] = result["angle_deg"]
                print(
                    f"  Target {p_mW:.3f} mW -> {reached_mW:.3f} mW ({status}, "
                    f"{result['moves']} moves, plate at {result['angle_deg']:.2f} deg)"
                )
                if status == "no_light":
                    stop_reason = (
                        f"only {result['power_w']:.3g} W on the meter at full "
                        "transmission; check the shutter and the Ti:Sapph"
                    )
                    print(f"  Stopping: {stop_reason}.")
                    break
                if status in SKIP_STATUSES:
                    print("  Can't reach the target; skipping this point.")
                    continue

                # Measure at this power. Restore the MW each time in case drift
                # compensation changed it.
                sig_gen.set_amp(uwave_power_dbm)
                sig_gen.set_freq(uwave_freq_ghz)
                sig_gen.uwave_on()
                counter_server.start_tag_stream()
                try:
                    for ir, readout in enumerate(readout_times_ns):
                        if tb.safe_stop():
                            break

                        pulsegen_server.stream_load(
                            SEQ_NAME, tb.encode_seq_args(seq_args_for(readout))
                        )
                        counter_server.clear_buffer()
                        pulsegen_server.stream_start(int(num_reps))

                        new_counts = counter_server.read_counter_summed(int(num_reps))

                        ref_counts_all[run_ind, ir, ip] = int(new_counts[0])
                        sig_counts_all[run_ind, ir, ip] = int(new_counts[1])

                        print(
                            f"  readout={readout} ns, P={reached_mW:.3f} mW | "
                            f"ref={int(new_counts[0])}, sig={int(new_counts[1])}"
                        )
                finally:
                    try:
                        counter_server.stop_tag_stream()
                    except Exception:
                        pass

            # After each run, recompute totals and update live plot
            valid_runs = run_ind + 1
            ref_run_totals = np.nansum(ref_counts_all[:valid_runs], axis=0)
            sig_run_totals = np.nansum(sig_counts_all[:valid_runs], axis=0)
            measured = np.isfinite(ref_counts_all[:valid_runs]).any(axis=1)
            x_live = _mean_over_runs(reached_mW_all[:valid_runs], measured)

            with np.errstate(divide="ignore", invalid="ignore"):
                contrasts_live = np.where(
                    ref_run_totals > 0,
                    (ref_run_totals - sig_run_totals) / ref_run_totals,
                    np.nan,
                )
                denom_live = np.sqrt(ref_run_totals + sig_run_totals)
                snr_live = np.where(
                    denom_live > 0,
                    (ref_run_totals - sig_run_totals) / denom_live,
                    np.nan,
                )

            for ir in range(n_readouts):
                ok = np.isfinite(snr_live[ir])
                if ok.any():
                    best_idx = int(np.nanargmax(snr_live[ir]))
                    print(
                        f"  Run {valid_runs} totals (readout={readout_times_ns[ir]} ns): "
                        f"best SNR={snr_live[ir, best_idx]:.4f} at "
                        f"P={x_live[best_idx]:.3f} mW"
                    )

            if fig is not None:
                for ir in range(n_readouts):
                    lines_snr[ir].set_data(x_live, snr_live[ir])
                    lines_contrast[ir].set_data(x_live, contrasts_live[ir] * 100)
                for ax in (ax_snr, ax_contrast):
                    ax.relim()
                    ax.autoscale_view()
                plt.pause(0.01)

    finally:
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        if aom:
            try:
                pulsegen_server.reset()  # closes the AOM, as the lock routine does
            except Exception:
                traceback.print_exc()
        vsg["pi_pulse"] = orig_pi_pulse
        tb.reset_cfm()

    # -------------------- Final computation --------------------
    ref_totals = np.nansum(ref_counts_all, axis=0)
    sig_totals = np.nansum(sig_counts_all, axis=0)
    runs_per_point = np.sum(np.isfinite(ref_counts_all), axis=0)
    # Power measured at, per target: mean over the runs that measured it (the
    # plot's x), and over every lock attempt (the table's, which also shows
    # where the lock ended for skipped points).
    measured = np.isfinite(ref_counts_all).any(axis=1)
    powers_measured_mW = _mean_over_runs(reached_mW_all, measured)
    powers_reached_mW = _mean_over_runs(reached_mW_all, np.isfinite(reached_mW_all))

    with np.errstate(divide="ignore", invalid="ignore"):
        contrasts = np.where(
            ref_totals > 0,
            (ref_totals - sig_totals) / ref_totals,
            np.nan,
        )
        denom = np.sqrt(ref_totals + sig_totals)
        snr_per_rep = np.where(denom > 0, (ref_totals - sig_totals) / denom, np.nan)

    # -------------------- Per-readout argmax (optimal power) --------------------
    optimal_powers_mW = [np.nan] * n_readouts  # targets
    optimal_powers_measured_mW = [np.nan] * n_readouts
    optimal_snr = [np.nan] * n_readouts
    for ir in range(n_readouts):
        row = snr_per_rep[ir]
        ok = np.isfinite(row)
        if ok.any():
            idx = np.nanargmax(row)
            optimal_powers_mW[ir] = float(powers_mW[idx])
            optimal_powers_measured_mW[ir] = float(powers_measured_mW[idx])
            optimal_snr[ir] = float(row[idx])

    # -------------------- Save --------------------
    ts = dm.get_time_stamp()
    nv_label = getattr(nv_sig, "name", "nv")
    file_path = dm.get_file_path(__file__, ts, nv_label)

    raw_data = {
        "timestamp": ts,
        "nv_sig": nv_sig,
        "wavelength_nm": wavelength_nm,
        "meter_wavelength_nm": meter_wavelength_nm,
        # Powers are between the PBS and the dichroic. The meter reads
        # leak_ratio times that, on the dichroic's leak.
        "leak_ratio": leak,
        "leak_calibration": leak_record,
        "plate_calibration": plate_fit,
        "lock_tolerance": float(lock_tolerance),
        "aom_channels": aom,
        "lock_status_all": lock_status_all,
        "reached_powers_mW_all": reached_mW_all.tolist(),
        "plate_angle_deg_all": plate_angle_all.tolist(),
        "stop_reason": stop_reason,
        "uwave_ind": int(uwave_ind),
        "uwave_freq_ghz": uwave_freq_ghz,
        "uwave_power_dbm": uwave_power_dbm,
        "pi_pulse_ns": int(vsg["pi_pulse"]),
        "pol_ns": int(pol_ns),
        "powers_mW": powers_mW.tolist(),
        "powers_measured_mW": powers_measured_mW.tolist(),
        "readout_times_ns": [int(r) for r in readout_times_ns],
        "num_reps": int(num_reps),
        "num_runs": num_runs,
        "ref_counts_all": ref_counts_all.tolist(),
        "sig_counts_all": sig_counts_all.tolist(),
        "ref_totals": ref_totals.tolist(),
        "sig_totals": sig_totals.tolist(),
        "contrasts": contrasts.tolist(),
        "snr_per_rep": snr_per_rep.tolist(),
        "optimal_powers_mW": optimal_powers_mW,
        "optimal_powers_measured_mW": optimal_powers_measured_mW,
        "optimal_snr_per_rep": optimal_snr,
        "sequence": SEQ_NAME,
        "optimize_between_runs": bool(optimize_between_runs),
        "optimize_every_n_powers": (
            None if optimize_every_n_powers is None else int(optimize_every_n_powers)
        ),
        "randomize_power_order": bool(randomize_power_order),
    }
    dm.save_raw_data(raw_data, file_path)
    if fig is not None:
        dm.save_figure(fig, file_path)

    # -------------------- Summary table --------------------
    print("\n" + "=" * 88)
    print(f"TI:SAPPH POWER SWEEP SUMMARY (SNR-based) at {wavelength_nm:.3f} nm")
    print("Powers between the PBS and the dichroic; 'reached' is what the lock got")
    print("=" * 88)
    for ir in range(n_readouts):
        print(f"\nReadout: {readout_times_ns[ir]} ns")
        print(
            f"{'target mW':>10} {'reached mW':>11} {'lock':>14} {'SNR':>9} "
            f"{'contrast':>9} {'ref total':>10} {'sig total':>10} {'runs':>5}"
        )
        for ip in range(n_powers):
            statuses = sorted(
                {lock_status_all[r][ip] for r in range(num_runs)} - {None}
            )
            lock_str = "/".join(statuses) if statuses else "--"
            reached = powers_reached_mW[ip]
            reached_str = f"{reached:>11.3f}" if np.isfinite(reached) else f"{'--':>11}"
            s = snr_per_rep[ir, ip]
            c = contrasts[ir, ip]
            rt = ref_totals[ir, ip]
            st = sig_totals[ir, ip]
            nr = int(runs_per_point[ir, ip])
            if np.isfinite(s):
                print(
                    f"{powers_mW[ip]:>10.3f} {reached_str} {lock_str:>14} {s:>9.4f} "
                    f"{100 * c:>8.2f}% {rt:>10.0f} {st:>10.0f} {nr:>5d}"
                )
            else:
                print(
                    f"{powers_mW[ip]:>10.3f} {reached_str} {lock_str:>14} {'--':>9} "
                    f"{'--':>9} {'--':>10} {'--':>10} {nr:>5d}"
                )
        if np.isfinite(optimal_powers_mW[ir]):
            print("-" * 88)
            print(
                f"Best power: {optimal_powers_measured_mW[ir]:.3f} mW "
                f"(target {optimal_powers_mW[ir]:.3f} mW), "
                f"SNR = {optimal_snr[ir]:.4f}, "
                f"contrast = {100 * contrasts[ir, int(np.nanargmax(snr_per_rep[ir]))]:.2f}%"
            )
    if stop_reason:
        print("-" * 88)
        print(f"Stopped early: {stop_reason}.")
    print("=" * 88)

    if fig is not None:
        plt.show(block=False)
        plt.pause(0.5)

    print(f"\nSaved to {file_path}")
    return raw_data


if __name__ == "__main__":
    # Example usage: load a recent nv_sig and sweep Ti:Sapph power at one wavelength.
    recent_file = "<timestamp-nv_sig_file>"  # e.g. "2026_04_15-10_30_00-nv1"
    try:
        nv_sig = dm.get_raw_data(recent_file)["nv_sig"]
    except Exception:
        print("Update `recent_file` in __main__ to point at a saved nv_sig.")
        raise

    main(
        nv_sig,
        wavelength_nm=722.0,
        # Targets between the PBS and the dichroic. After the plate
        # calibration, the routine prints the range full transmission and the
        # minimum give at this wavelength, and flags targets outside it.
        powers_mW=np.linspace(1.0, 9.0, 9),
        readout_times_ns=[610],
        num_reps=1000,
        num_runs=3,
        uwave_ind=0,
        # Meter after the AOM: hold it open. Meter before it: None.
        aom_channels=[power_lock.TISAPPH_AOM_CHANNEL],
    )