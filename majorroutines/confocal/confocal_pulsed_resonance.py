# -*- coding: utf-8 -*-
"""
Single-NV / single-pixel pulsed ODMR (pulsed ESR) sweep.

Same workflow as confocal_resonance.py (CW) and confocal_rabi.py:
- for each run:
    - optional targeting
    - re-arm the sig gen, stream_load resonance.py once
      (the period doesn't depend on frequency, so once per run is enough)
    - for each frequency (shuffled):
        - set_freq
        - stream_start(num_reps)
        - read_counter_summed(num_reps) -> [ref_total, sig_total]

Sequence convention (resonance.py, pulsed region):
    gate 0 = reference  (pol -> wait -> no MW    -> wait -> readout)
    gate 1 = signal     (pol -> wait -> pi pulse -> wait -> readout)

The pi pulse length is "pi_pulse" of the virtual sig gen in the config
(resonance.py reads it itself), so uwave_power_dbm has to be the power that
pi pulse was calibrated at in your Rabi.

Returns:
    raw_data, proc_data
"""

import time

import matplotlib.pyplot as plt
import numpy as np

import majorroutines.targeting as targeting
from utils import data_manager as dm
from utils import kplotlib as kpl
from utils import tool_belt as tb
from utils.constants import NormMode, VirtualLaserKey

# region Helpers


def _period_ns_from_ret(ret_vals):
    """stream_load returns the sequence's ret_vals, i.e. [period_ns]."""
    try:
        return int(ret_vals[0]) if hasattr(ret_vals, "__len__") else int(ret_vals)
    except Exception:
        return None


def _norm_stats(sig_counts, ref_counts):
    """
    Mean and standard error over runs of the per-run ratio sig/ref, per step.
    Inputs are (num_runs, num_steps); NaN entries (not measured yet, or a run
    stopped early) are ignored. STE is NaN where fewer than 2 runs exist.
    """
    sig = np.asarray(sig_counts, dtype=float)
    ref = np.asarray(ref_counts, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm_runs = np.where(ref > 0, sig / ref, np.nan)

    n_valid = np.sum(np.isfinite(norm_runs), axis=0)
    norm_mean = np.full(norm_runs.shape[1], np.nan)
    norm_ste = np.full(norm_runs.shape[1], np.nan)
    has_1 = n_valid >= 1
    has_2 = n_valid >= 2
    if np.any(has_1):
        norm_mean[has_1] = np.nanmean(norm_runs[:, has_1], axis=0)
    if np.any(has_2):
        norm_ste[has_2] = np.nanstd(norm_runs[:, has_2], axis=0, ddof=1) / np.sqrt(
            n_valid[has_2]
        )
    return norm_mean, norm_ste, n_valid


def _process_counts(sig_counts, ref_counts, num_reps, readout_ns, norm_mode):
    """
    Same processing as confocal_rabi._process_rabi_counts.
    sig_counts, ref_counts shape = (num_runs, num_steps)
    Returns per-step processed arrays.
    """
    sig_counts = np.asarray(sig_counts, dtype=float)
    ref_counts = np.asarray(ref_counts, dtype=float)

    num_steps = sig_counts.shape[1]

    sig_kcps = np.full(num_steps, np.nan, dtype=float)
    ref_kcps = np.full(num_steps, np.nan, dtype=float)
    norm = np.full(num_steps, np.nan, dtype=float)
    norm_ste = np.full(num_steps, np.nan, dtype=float)
    num_valid_runs = np.zeros(num_steps, dtype=int)

    for step_ind in range(num_steps):
        valid_mask = np.isfinite(sig_counts[:, step_ind]) & np.isfinite(
            ref_counts[:, step_ind]
        )
        num_valid_runs[step_ind] = int(np.sum(valid_mask))

        if not np.any(valid_mask):
            continue

        sig_col = sig_counts[valid_mask, step_ind].reshape(-1, 1)
        ref_col = ref_counts[valid_mask, step_ind].reshape(-1, 1)

        sig_kcps_i, ref_kcps_i, norm_i, norm_ste_i = tb.process_counts(
            sig_col,
            ref_col,
            int(num_reps),
            int(readout_ns),
            norm_mode=norm_mode,
        )

        sig_kcps[step_ind] = float(sig_kcps_i[0])
        ref_kcps[step_ind] = float(ref_kcps_i[0])
        norm[step_ind] = float(norm_i[0])
        norm_ste[step_ind] = float(norm_ste_i[0])

    contrast = 1.0 - norm

    return {
        "sig_kcps": sig_kcps,
        "ref_kcps": ref_kcps,
        "norm": norm,
        "norm_ste": norm_ste,
        "contrast": contrast,
        "num_valid_runs": num_valid_runs,
    }


def _lorentzian_dip(f, f0, hwhm, contrast, baseline):
    return baseline * (1.0 - contrast * hwhm**2 / ((f - f0) ** 2 + hwhm**2))


def _fit_resonance(freqs_ghz, norm):
    """
    Fit one Lorentzian dip to the normalized signal to locate the resonance.
    If the hyperfine lines are resolved it will pick one line or the envelope,
    so narrow the span around the line you care about. Never raises: returns
    None if the fit can't run.

    Unweighted on purpose: STEs from a handful of runs are too noisy to use as
    weights (that made the center worse and its error bar overconfident).
    The parameter errors come from the fit residuals instead.
    """
    try:
        from scipy.optimize import curve_fit
    except ImportError:
        print("  [fit] scipy not available, skipping fit")
        return None

    f = np.asarray(freqs_ghz, dtype=float)
    y = np.asarray(norm, dtype=float)
    mask = np.isfinite(f) & np.isfinite(y)
    if np.sum(mask) < 5:
        print("  [fit] fewer than 5 valid points, skipping fit")
        return None
    f, y = f[mask], y[mask]

    # Fit in MHz offset from the middle of the sweep (better conditioned than GHz)
    f_mid = 0.5 * (f.min() + f.max())
    x = (f - f_mid) * 1e3
    step = float(np.min(np.diff(x)))
    span = float(x.max() - x.min())

    # Initial guesses: dip at the minimum of a 3-point moving average
    baseline0 = float(np.percentile(y, 80))
    y_smooth = np.convolve(y, np.ones(3) / 3, mode="same")
    i_min = int(np.argmin(y_smooth[1:-1])) + 1  # edges are biased by the padding
    x0_0 = float(x[i_min])
    contrast0 = float(np.clip(1.0 - y_smooth[i_min] / baseline0, 0.005, 0.9))
    n_below = int(np.sum(y < baseline0 * (1.0 - contrast0 / 2)))
    hwhm0 = float(np.clip(n_below * step / 2, step, span / 2))

    try:
        popt, pcov = curve_fit(
            _lorentzian_dip,
            x,
            y,
            p0=[x0_0, hwhm0, contrast0, baseline0],
            absolute_sigma=False,
            bounds=([x.min(), step / 10, 0.0, 0.0], [x.max(), span, 1.0, np.inf]),
            maxfev=20000,
        )
        perr = np.sqrt(np.diag(pcov))
    except Exception as exc:
        print(f"  [fit] failed: {exc}")
        return None

    x0, hwhm, contrast, baseline = (float(v) for v in popt)
    x0_err, hwhm_err, contrast_err, _ = (float(v) for v in perr)
    f0_ghz = f_mid + x0 * 1e-3
    return {
        "f0_ghz": f0_ghz,
        "f0_err_ghz": x0_err * 1e-3,
        "fwhm_mhz": 2 * hwhm,
        "fwhm_err_mhz": 2 * hwhm_err,
        "contrast": contrast,
        "contrast_err": contrast_err,
        "baseline": baseline,
        # Lorentzian params in GHz, for _lorentzian_dip(freqs_ghz, *popt_ghz)
        "popt_ghz": [f0_ghz, hwhm * 1e-3, contrast, baseline],
    }


def _plot_fit(ax, freqs_ghz, fit):
    f_fine = np.linspace(np.min(freqs_ghz), np.max(freqs_ghz), 1000)
    ax.plot(
        f_fine,
        _lorentzian_dip(f_fine, *fit["popt_ghz"]),
        color="C1",
        label=(
            f"f0 = {fit['f0_ghz']:.6f} GHz\n"
            f"FWHM = {fit['fwhm_mhz']:.2f} MHz, C = {100 * fit['contrast']:.1f}%"
        ),
    )
    ax.legend()


# endregion
# region Main


def main(
    nv_sig,
    freq_center_ghz,
    freq_span_mhz,
    num_steps,
    num_reps,
    num_runs,
    uwave_ind=0,
    uwave_power_dbm=7,
    laser_power=None,
    optimize_between_runs=False,
    do_plot=True,
    shuffle=True,
    norm_mode=NormMode.SINGLE_VALUED,
    readout_ns=None,
    do_save=True,
    do_fit=False,
):
    """
    Same arguments, in the same order, as confocal_resonance.main, plus:
        readout_ns: override the SPIN_READOUT duration (as in confocal_rabi)
        do_save:    save data and figures (as in confocal_rabi)
        do_fit:     fit a Lorentzian dip and print the resonance frequency

    uwave_power_dbm: None -> "uwave_power" of the virtual sig gen in the config.
        Must be the power your config's pi_pulse was calibrated at.
    """
    print(time.strftime("%Y-%m-%d %H:%M:%S"))
    tb.reset_cfm()
    kpl.init_kplotlib()

    num_steps = int(num_steps)
    num_reps = int(num_reps)
    num_runs = int(num_runs)
    uwave_ind = int(uwave_ind)

    counter_server = tb.get_server_counter()
    pulsegen_server = tb.get_server_pulse_streamer()

    # --- Laser durations (same lookups as confocal_resonance / confocal_rabi)
    readout_vkey = VirtualLaserKey.SPIN_READOUT
    spin_pol_vkey = VirtualLaserKey.SPIN_POL

    pol_dict = tb.get_virtual_laser_dict(spin_pol_vkey)
    pol_ns = int(nv_sig.pulse_durations.get(spin_pol_vkey, pol_dict["duration"]))

    if readout_ns is None:
        readout_dict = tb.get_virtual_laser_dict(readout_vkey)
        readout_ns = nv_sig.pulse_durations.get(readout_vkey, readout_dict["duration"])
    readout_ns = int(readout_ns)

    print(f"Polarization duration (ns): {pol_ns}")
    print(f"Readout duration (ns): {readout_ns}")

    # --- Microwaves
    sig_gen = tb.get_server_sig_gen(uwave_ind)
    vsg = tb.get_virtual_sig_gen_dict(uwave_ind)

    pi_pulse_ns = int(vsg["pi_pulse"])  # resonance.py reads this same value
    if pi_pulse_ns <= 0:
        raise ValueError(f"pi_pulse in the virtual sig gen config is {pi_pulse_ns} ns")

    if uwave_power_dbm is None:
        uwave_power_dbm = vsg.get("uwave_power", None)
    if uwave_power_dbm is None:
        raise ValueError(
            "Set uwave_power_dbm to the power your pi pulse was calibrated at "
            "(no 'uwave_power' in the virtual sig gen config)."
        )
    uwave_power_dbm = float(uwave_power_dbm)
    print(f"Pi pulse (ns): {pi_pulse_ns} at {uwave_power_dbm} dBm")

    sig_gen.set_amp(uwave_power_dbm)
    sig_gen.set_freq(float(freq_center_ghz))
    sig_gen.uwave_on()

    # --- Sequence: same order resonance.py unpacks in its pulsed region
    #     (= confocal_resonance seq_args with the "#comment for CW" lines active)
    seq_file = "resonance.py"
    seq_args = [
        int(pol_ns),
        int(readout_ns),
        int(uwave_ind),
        spin_pol_vkey,
        readout_vkey,
        laser_power,
    ]
    seq_args_string = tb.encode_seq_args(seq_args)

    span_ghz = freq_span_mhz * 1e-3
    freqs_ghz = np.linspace(
        freq_center_ghz - span_ghz / 2,
        freq_center_ghz + span_ghz / 2,
        num_steps,
    )

    sig_counts = np.full((num_runs, num_steps), np.nan, dtype=float)
    ref_counts = np.full((num_runs, num_steps), np.nan, dtype=float)
    step_wall_times = np.full((num_runs, num_steps), np.nan, dtype=float)
    run_wall_times = np.full(num_runs, np.nan, dtype=float)

    period_ns = None  # filled from stream_load's return value
    step_expected_s = float("nan")

    timestamp = dm.get_time_stamp()

    if do_plot:
        fig, ax = plt.subplots()
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("Normalized signal")
        ax.set_title(f"Pulsed ESR (pi pulse {pi_pulse_ns} ns)")
        (line_norm,) = ax.plot([], [], marker="o")
        (line_ste_hi,) = ax.plot([], [], color="gray", linewidth=0.7, alpha=0.5)
        (line_ste_lo,) = ax.plot([], [], color="gray", linewidth=0.7, alpha=0.5)

        # Live plot of unnormalized counts (signal and reference)
        fig_raw, ax_raw = plt.subplots()
        ax_raw.set_xlabel("Frequency (GHz)")
        ax_raw.set_ylabel("Counts (mean over runs)")
        ax_raw.set_title("Pulsed ESR (unnormalized)")
        (line_raw_sig,) = ax_raw.plot([], [], marker="o", label="Signal")
        (line_raw_ref,) = ax_raw.plot([], [], marker="o", label="Reference")
        ax_raw.legend()
    else:
        fig = ax = line_norm = line_ste_hi = line_ste_lo = None
        fig_raw = ax_raw = line_raw_sig = line_raw_ref = None

    tb.init_safe_stop()

    try:
        for run_ind in range(num_runs):
            print(f"Run {run_ind + 1}/{num_runs}  ({time.strftime('%H:%M:%S')})")

            if tb.safe_stop():
                break

            if optimize_between_runs:
                targeting.compensate_for_drift(nv_sig)

            # Targeting resets the servers (reset_cfm), so re-arm the sig gen and
            # reload the sequence every run
            sig_gen.set_amp(uwave_power_dbm)
            sig_gen.set_freq(float(freq_center_ghz))
            sig_gen.uwave_on()
            ret_vals = pulsegen_server.stream_load(seq_file, seq_args_string)

            if period_ns is None:
                period_ns = _period_ns_from_ret(ret_vals)
                if period_ns is not None:
                    step_expected_s = period_ns * num_reps * 1e-9
                    print(
                        f"  Sequence period: {period_ns} ns | expected "
                        f"{step_expected_s:.2f} s/step, "
                        f"{step_expected_s * num_steps:.1f} s/run (+ overhead)"
                    )
                else:
                    print(f"  stream_load returned: {ret_vals}")

            sweep_order = np.arange(num_steps)
            if shuffle:
                np.random.shuffle(sweep_order)

            # Open tag stream ONCE per run
            counter_server.start_tag_stream()
            run_t0 = time.perf_counter()
            try:
                for step_ind in sweep_order:
                    if tb.safe_stop():
                        break

                    f = float(freqs_ghz[step_ind])
                    step_t0 = time.perf_counter()
                    sig_gen.set_freq(f)

                    counter_server.clear_buffer()
                    pulsegen_server.stream_start(num_reps)

                    # read_counter_summed returns [ref_total, sig_total]
                    # (gate 0 = reference, gate 1 = signal)
                    new_counts = counter_server.read_counter_summed(num_reps)
                    step_wall = time.perf_counter() - step_t0
                    step_wall_times[run_ind, step_ind] = step_wall

                    ref_val = int(new_counts[0])
                    sig_val = int(new_counts[1])
                    ref_counts[run_ind, step_ind] = ref_val
                    sig_counts[run_ind, step_ind] = sig_val
                    norm_val = sig_val / ref_val if ref_val > 0 else float("nan")

                    print(
                        f"  f={f:.6f} GHz | ref={ref_val}, sig={sig_val}, "
                        f"norm={norm_val:.4f} | wall={step_wall:.2f}s",
                        flush=True,
                    )
            finally:
                try:
                    counter_server.stop_tag_stream()
                except Exception:
                    pass

            run_wall_times[run_ind] = time.perf_counter() - run_t0
            n_steps_run = int(np.sum(np.isfinite(step_wall_times[run_ind])))
            if n_steps_run > 0 and np.isfinite(step_expected_s):
                avg_ovhd_ms = (
                    np.nansum(step_wall_times[run_ind]) / n_steps_run - step_expected_s
                ) * 1e3
                print(
                    f"  Run {run_ind + 1} done | wall={run_wall_times[run_ind]:.1f}s | "
                    f"avg overhead/step={avg_ovhd_ms:+.0f}ms"
                )

            # Update plots once per run, not per step
            if do_plot:
                norm_mean, norm_ste, _ = _norm_stats(sig_counts, ref_counts)
                ste_band = np.nan_to_num(norm_ste)
                line_norm.set_data(freqs_ghz, norm_mean)
                line_ste_hi.set_data(freqs_ghz, norm_mean + ste_band)
                line_ste_lo.set_data(freqs_ghz, norm_mean - ste_band)
                ax.relim()
                ax.autoscale_view()

                # Unnormalized counts, averaged over the runs completed so far
                n_done = np.sum(np.isfinite(sig_counts), axis=0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    raw_sig_mean = np.nansum(sig_counts, axis=0) / n_done
                    raw_ref_mean = np.nansum(ref_counts, axis=0) / n_done
                line_raw_sig.set_data(freqs_ghz, raw_sig_mean)
                line_raw_ref.set_data(freqs_ghz, raw_ref_mean)
                ax_raw.relim()
                ax_raw.autoscale_view()

                # plt.pause() only redraws the active figure, so ask both
                # live windows to redraw (skipping any that were closed)
                for fig_live in (fig, fig_raw):
                    if plt.fignum_exists(fig_live.number):
                        fig_live.canvas.draw_idle()
                plt.pause(0.01)

    except BaseException:
        # Crash or Ctrl+C: don't leave the MW and lasers running
        tb.reset_cfm()
        raise

    # --- Processing
    norm_mean, norm_ste, _ = _norm_stats(sig_counts, ref_counts)
    proc_arrays = _process_counts(
        sig_counts, ref_counts, num_reps, readout_ns, norm_mode
    )
    n_runs_with_data = int(np.sum(np.any(np.isfinite(sig_counts), axis=1)))

    if np.any(np.isfinite(norm_mean)):
        print(
            f"Final: norm_mean min={np.nanmin(norm_mean):.6f} "
            f"max={np.nanmax(norm_mean):.6f}, runs averaged={n_runs_with_data}"
        )

    fit = None
    if do_fit:
        fit = _fit_resonance(freqs_ghz, norm_mean)
        if fit is not None:
            print(
                f"Fit: f0 = {fit['f0_ghz']:.6f} GHz "
                f"± {fit['f0_err_ghz'] * 1e6:.1f} kHz | "
                f"FWHM = {fit['fwhm_mhz']:.3f} MHz | "
                f"contrast = {100 * fit['contrast']:.1f}%"
            )
            if ax is not None:
                _plot_fit(ax, freqs_ghz, fit)

    # --- Timing summary
    n_steps_total = int(np.sum(np.isfinite(step_wall_times)))
    total_wall_s = float(np.nansum(run_wall_times))
    if n_steps_total > 0 and np.isfinite(step_expected_s) and total_wall_s > 0:
        total_expected_s = step_expected_s * n_steps_total
        print(
            f"Timing: wall {total_wall_s / 60:.2f} min | hardware "
            f"{total_expected_s / 60:.2f} min | "
            f"efficiency {100 * total_expected_s / total_wall_s:.1f}%"
        )

    raw_data = {
        "timestamp": timestamp,
        "nv_sig": nv_sig,
        "freqs_ghz": freqs_ghz.tolist(),
        "freq_center_ghz": float(freq_center_ghz),
        "freq_span_mhz": float(freq_span_mhz),
        "num_reps": num_reps,
        "num_runs": num_runs,
        "uwave_ind": uwave_ind,
        "uwave_power_dbm": uwave_power_dbm,
        "pi_pulse_ns": pi_pulse_ns,
        "polarization_ns": int(pol_ns),
        "readout_ns": int(readout_ns),
        "period_ns": period_ns,
        "shuffle": bool(shuffle),
        "sig_counts": sig_counts.tolist(),
        "ref_counts": ref_counts.tolist(),
        "norm_mean": norm_mean.tolist(),
        "norm_ste": norm_ste.tolist(),
        "fit": fit,
        "step_wall_times_s": step_wall_times.tolist(),
        "run_wall_times_s": run_wall_times.tolist(),
    }

    proc_data = {
        "freqs_ghz": freqs_ghz.tolist(),
        "sig_kcps": proc_arrays["sig_kcps"].tolist(),
        "ref_kcps": proc_arrays["ref_kcps"].tolist(),
        "norm": proc_arrays["norm"].tolist(),
        "norm_ste": proc_arrays["norm_ste"].tolist(),
        "contrast": proc_arrays["contrast"].tolist(),
        "num_valid_runs": proc_arrays["num_valid_runs"].tolist(),
        "fit": fit,
    }

    if do_save:
        save_timestamp = dm.get_time_stamp()
        nv_name = getattr(nv_sig, "name", "nv")
        file_path = dm.get_file_path(__file__, save_timestamp, nv_name)
        dm.save_raw_data(raw_data, file_path)
        if fig is not None:
            dm.save_figure(fig, file_path)
        if fig_raw is not None:
            # Save the unnormalized plot as its own file, same timestamp as the data
            raw_fig_path = dm.get_file_path(
                __file__, save_timestamp, f"{nv_name}-unnormalized"
            )
            dm.save_figure(fig_raw, raw_fig_path)
        print(f"Saved data to {file_path}")

    tb.reset_cfm()
    return raw_data, proc_data


# endregion
# region file input
if __name__ == "__main__":
    # Replot (and refit) a saved pulsed ESR file: put your file stem here
    kpl.init_kplotlib()
    data = dm.get_raw_data(file_stem="YYYY_MM_DD-HH_MM_SS-(nv)", load_npz=True)
    freqs_ghz = np.asarray(data["freqs_ghz"])
    sig_counts = np.asarray(data["sig_counts"], dtype=float)
    ref_counts = np.asarray(data["ref_counts"], dtype=float)
    norm_mean, norm_ste, _ = _norm_stats(sig_counts, ref_counts)

    fig, ax = plt.subplots()
    ax.errorbar(freqs_ghz, norm_mean, yerr=norm_ste, fmt="o")
    fit = _fit_resonance(freqs_ghz, norm_mean)
    if fit is not None:
        _plot_fit(ax, freqs_ghz, fit)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Normalized signal")
    ax.set_title(f"Pulsed ESR (pi pulse {data.get('pi_pulse_ns')} ns)")
    kpl.show(block=True)