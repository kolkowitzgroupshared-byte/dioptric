# # -*- coding: utf-8 -*-
# """
# cwodmr_pd.py -- CW-ODMR with a PD + Keithley DAQ6510 readout (or APD + tagger).

# Changes from the previous version, and why
# ------------------------------------------
# * Timing is derived, not hand-set. You give NPLC and a minimum buffer; the
#   routine computes the DAQ aperture from NPLC, picks a meas_buffer that makes
#   the REF->SIG trigger spacing an INTEGER number of mains cycles, and passes
#   both the buffer and the aperture down to the sequence so its constraint
#   checks are real. Line-synchronous spacing matters because any residual hum
#   that survives integration then lands at the same phase in REF and SIG and
#   largely cancels in the ratio.

# * NPLC defaults to 1.0, not 0.6. Mains rejection in a DMM comes from
#   integrating over an integer number of line cycles; 0.6 NPLC gives you none.

# * The whole acquisition is wrapped in try/finally, so an exception mid-sweep
#   no longer leaves the microwaves and laser on.

# * Data is saved after every run, not only at the end. A 20-minute sweep that
#   dies at minute 19 used to lose everything.

# * Per-rep scatter (ref_std / sig_std) is recorded. It was already being
#   computed and thrown away. It tells you whether you are amplifier-noise
#   limited or drift limited, which is what should decide num_reps vs num_runs.

# * norm_ste falls back to propagated per-rep scatter when num_runs is small
#   (with ddof=1 and num_runs=1 the old run-to-run STE was all NaN).

# Units: with use_pd=True, sig_counts / ref_counts hold VOLTS.
# """

# import time

# import matplotlib.pyplot as plt
# import numpy as np

# # --- adjust these to match your repo layout ------------------------------
# from utils import tool_belt as tb
# from utils import data_manager as dm
# from utils import kplotlib as kpl
# from utils import pd_daq_counter as pdc
# from utils import positioning as targeting  # or wherever compensate_for_drift lives
# from utils.constants import NormMode, VirtualLaserKey
# # -------------------------------------------------------------------------

# # 14N hyperfine splitting, used by the optional fit.
# N14_SPLITTING_MHZ = 2.158


# def plan_timing(readout_ns, mw_settle_ns, nplc, mains_hz, min_meas_buffer_ns,
#                 align_to_mains=True, overhead_ns=1_500_000):
#     """Work out the DAQ aperture and a meas_buffer that everything fits in.

#     Returns (meas_buffer_ns, aperture_ns, spacing_ns).

#     Constraints, in order of severity:
#       1. readout + meas_buffer >= aperture
#          -- otherwise the MW toggles while a reading is still integrating.
#       2. aperture + overhead <= spacing
#          -- otherwise the DAQ is still busy when the next edge arrives and you
#             drop roughly every other trigger.
#       3. spacing = integer number of mains cycles (optional but free).
#     """
#     aperture_ns = int(round(float(nplc) / float(mains_hz) * 1e9))
#     cycle_ns = 1e9 / float(mains_hz)

#     spacing_min = max(
#         int(mw_settle_ns) + int(readout_ns) + int(min_meas_buffer_ns),
#         aperture_ns + int(overhead_ns),
#         int(mw_settle_ns) + aperture_ns,   # forces constraint 1
#     )

#     if align_to_mains:
#         k = int(np.ceil(spacing_min / cycle_ns))
#         spacing_ns = int(round(k * cycle_ns))
#     else:
#         spacing_ns = int(spacing_min)

#     meas_buffer_ns = spacing_ns - int(mw_settle_ns) - int(readout_ns)
#     return meas_buffer_ns, aperture_ns, spacing_ns


# def main(
#     nv_sig,
#     freq_center_ghz,
#     freq_span_mhz,
#     num_steps,
#     num_reps,
#     num_runs,
#     uwave_ind,
#     uwave_power_dbm=7,
#     laser_power=None,
#     optimize_between_runs=False,
#     do_plot=True,
#     shuffle=True,
#     norm_mode=NormMode.SINGLE_VALUED,
#     # --- readout path: True = PD + Keithley DAQ6510, False = APD + time tagger
#     use_pd=True,
#     # PD background (dark + laser scatter + room light) subtracted from BOTH
#     # windows. Leaving this at 0 compresses the dip: you measure (S+B)/(R+B).
#     # Measure it once per alignment with measure_pd_background() below.
#     pd_offset_v=-0.105,
#     # Integration time in mains cycles. INTEGER values give mains rejection;
#     # fractional ones do not. 1.0 = 16.67 ms at 60 Hz.
#     nplc=0.6,
#     autozero=False,
#     # Pin the DC range. Autorange between REF and SIG shows up as fake
#     # contrast. Set to the smallest range that comfortably holds your PD
#     # signal; <= 0 means let the instrument autorange (not recommended).
#     vrange=1.0,
#     mains_hz=60.0,
#     # Dead time after the MW toggles, before the trigger edge.
#     # mw_settle_ns=200_000,
#     mw_settle_ns=0,
#     # Floor for the gap between gates; the real value is computed by
#     # plan_timing() and is usually larger.
#     min_meas_buffer_ns=5_000,
#     align_to_mains=False,
#     do_fit=False,
# ):
#     tb.reset_cfm()
#     kpl.init_kplotlib()

#     readout_vkey = VirtualLaserKey.SPIN_READOUT
#     vld = tb.get_virtual_laser_dict(readout_vkey)
#     polarization_ns = int(nv_sig.pulse_durations.get(readout_vkey, int(vld["duration"])))
#     readout_ns = int(polarization_ns)
#     print(f"Readout window (ns): {readout_ns}")

#     # ---- timing plan -----------------------------------------------------
#     if use_pd:
#         meas_buffer_ns, aperture_ns, spacing_ns = plan_timing(
#             readout_ns, mw_settle_ns, nplc, mains_hz, min_meas_buffer_ns,
#             align_to_mains=align_to_mains,
#         )
#         print(
#             f"Timing: aperture {aperture_ns / 1e6:.3f} ms (NPLC {nplc} @ "
#             f"{mains_hz:.0f} Hz), meas_buffer {meas_buffer_ns / 1e6:.3f} ms, "
#             f"trigger spacing {spacing_ns / 1e6:.3f} ms "
#             f"({spacing_ns / (1e9 / mains_hz):.2f} mains cycles)"
#         )
#         est_s = num_runs * num_steps * num_reps * 2 * spacing_ns * 1e-9
#         print(f"Estimated acquisition time: {est_s / 60:.1f} min (excl. overhead)")
#     else:
#         meas_buffer_ns = aperture_ns = spacing_ns = None

#     # ---- servers ---------------------------------------------------------
#     # The PD adapter answers the same four calls the tagger's counter server
#     # does, so the acquisition loop below is identical either way; only the
#     # units differ (mean VOLTS vs summed counts).
#     if use_pd:
#         counter_server = pdc.get_pd_counter(
#             int(num_reps),
#             offset_v=pd_offset_v,
#             nplc=nplc,
#             autozero=autozero,
#             vrange=vrange,
#         )
#         counter_server.spacing_ns = spacing_ns
#     else:
#         counter_server = tb.get_server_counter()
#     pulsegen_server = tb.get_server_pulse_streamer()

#     sig_gen = tb.get_server_sig_gen(int(uwave_ind))
#     vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))
#     if uwave_power_dbm is None:
#         uwave_power_dbm = vsg.get("uwave_power", None)

#     seq_file = "resonance_pd.py" if use_pd else "resonance.py"
#     seq_args = [
#         int(readout_ns),
#         int(uwave_ind),
#         readout_vkey,
#         laser_power,
#     ]
#     if use_pd:
#         # Passed as args rather than edited into the sequence module's
#         # constants: the pulse-gen server caches the module with importlib, so
#         # a constant edited there needs a server restart, an arg does not.
#         seq_args += [
#             int(mw_settle_ns),
#             int(meas_buffer_ns),
#             int(aperture_ns),
#             None,   # trig_width_ns -> module default
#         ]
#     seq_args_string = tb.encode_seq_args(seq_args)

#     span_ghz = freq_span_mhz * 1e-3
#     freqs_ghz = np.linspace(
#         freq_center_ghz - span_ghz / 2,
#         freq_center_ghz + span_ghz / 2,
#         num_steps,
#     )

#     sig_counts = np.full((num_runs, num_steps), np.nan, dtype=float)
#     ref_counts = np.full((num_runs, num_steps), np.nan, dtype=float)
#     sig_std = np.full((num_runs, num_steps), np.nan, dtype=float)
#     ref_std = np.full((num_runs, num_steps), np.nan, dtype=float)

#     timestamp = dm.get_time_stamp()
#     file_path = dm.get_file_path(__file__, timestamp, getattr(nv_sig, "name", "nv"))

#     fig = ax = line = None
#     if do_plot:
#         fig, ax = plt.subplots()
#         ax.set_xlabel("Frequency (GHz)")
#         ax.set_ylabel("Normalized signal")
#         ax.set_title("Confocal ESR")
#         (line,) = ax.plot([], [], "o-")

#     tb.init_safe_stop()
#     runs_completed = 0
#     t_start = time.monotonic()

#     # Everything below is inside try/finally so a mid-sweep exception still
#     # leaves the hardware in a safe state and still saves what was collected.
#     try:
#         period_ns = None
#         for run_ind in range(num_runs):
#             if tb.safe_stop():
#                 break
#             print(f"Run {run_ind + 1}/{num_runs}")

#             sweep_order = np.arange(num_steps)
#             if shuffle:
#                 np.random.shuffle(sweep_order)

#             # Reload each run: optimization resets servers between runs.
#             ret = pulsegen_server.stream_load(seq_file, seq_args_string)
#             try:
#                 period_ns = int(np.atleast_1d(ret)[0])
#                 if use_pd:
#                     counter_server.period_ns = period_ns
#             except Exception:
#                 pass

#             if uwave_power_dbm is not None:
#                 sig_gen.set_amp(float(uwave_power_dbm))
#             sig_gen.set_freq(float(freq_center_ghz))
#             sig_gen.uwave_on()

#             counter_server.start_tag_stream()
#             try:
#                 for step_ind in sweep_order:
#                     if tb.safe_stop():
#                         break

#                     f = float(freqs_ghz[step_ind])
#                     sig_gen.set_freq(f)

#                     # clear_buffer() ARMS the DAQ and now returns only once the
#                     # trigger model is verifiably waiting, so it is safe to
#                     # start the streamer immediately after.
#                     counter_server.clear_buffer()
#                     pulsegen_server.stream_start(int(num_reps))

#                     new_counts = counter_server.read_counter_summed(int(num_reps))
#                     ref_val = float(new_counts[0])
#                     sig_val = float(new_counts[1])
#                     ref_counts[run_ind, step_ind] = ref_val
#                     sig_counts[run_ind, step_ind] = sig_val

#                     if use_pd:
#                         r_sd, s_sd, _n = counter_server.read_stats()
#                         ref_std[run_ind, step_ind] = r_sd
#                         sig_std[run_ind, step_ind] = s_sd

#                     norm_val = sig_val / ref_val if ref_val != 0 else float("nan")
#                     unit = " V" if use_pd else ""
#                     print(
#                         f"  f={f:.6f} GHz | "
#                         f"ref={ref_val:.6g}{unit}, sig={sig_val:.6g}{unit}, "
#                         f"norm={norm_val:.6f}"
#                     )
#             finally:
#                 try:
#                     counter_server.stop_tag_stream()
#                 except Exception:
#                     pass

#             runs_completed = run_ind + 1

#             if do_plot:
#                 with np.errstate(divide="ignore", invalid="ignore"):
#                     norm_runs = sig_counts[:runs_completed] / ref_counts[:runs_completed]
#                 if np.any(np.isfinite(norm_runs)):
#                     norm_mean_live = np.nanmean(norm_runs, axis=0)
#                     line.set_data(freqs_ghz, norm_mean_live)
#                     ax.relim()
#                     ax.autoscale_view()
#                     plt.pause(0.01)

#             # Incremental save: a crash on run 9 of 10 should not cost runs 1-8.
#             _save(
#                 file_path, timestamp, nv_sig, freqs_ghz, num_reps, num_runs,
#                 uwave_ind, uwave_power_dbm, readout_ns, use_pd, sig_counts,
#                 ref_counts, sig_std, ref_std, runs_completed, period_ns,
#                 spacing_ns, aperture_ns, nplc, pd_offset_v, vrange,
#                 mw_settle_ns, meas_buffer_ns, fig=None,
#             )

#             if optimize_between_runs:
#                 targeting.compensate_for_drift(nv_sig)

#     finally:
#         try:
#             sig_gen.uwave_off()
#         except Exception:
#             pass
#         tb.reset_cfm()

#     # ---- analysis --------------------------------------------------------
#     with np.errstate(divide="ignore", invalid="ignore"):
#         norm_runs = sig_counts / ref_counts
#     n_finite = np.sum(np.isfinite(norm_runs), axis=0)
#     norm_mean = np.full(num_steps, np.nan)
#     if np.any(n_finite > 0):
#         norm_mean = np.nanmean(norm_runs, axis=0)

#     # Run-to-run STE needs >= 2 runs. With fewer, propagate the per-rep
#     # scatter instead of returning a column of NaN.
#     if np.max(n_finite, initial=0) >= 2:
#         with np.errstate(invalid="ignore"):
#             norm_ste = np.nanstd(norm_runs, axis=0, ddof=1) / np.sqrt(
#                 np.maximum(n_finite, 1)
#             )
#     else:
#         with np.errstate(divide="ignore", invalid="ignore"):
#             r = np.nanmean(ref_counts, axis=0)
#             s = np.nanmean(sig_counts, axis=0)
#             rs = np.nanmean(ref_std, axis=0) / np.sqrt(max(num_reps, 1))
#             ss = np.nanmean(sig_std, axis=0) / np.sqrt(max(num_reps, 1))
#             norm_ste = np.abs(s / r) * np.sqrt((ss / s) ** 2 + (rs / r) ** 2)

#     if np.any(np.isfinite(norm_mean)):
#         print(
#             f"Final: norm_mean min={np.nanmin(norm_mean):.6f} "
#             f"max={np.nanmax(norm_mean):.6f}, runs averaged={runs_completed}, "
#             f"elapsed={(time.monotonic() - t_start) / 60:.1f} min"
#         )
#     else:
#         print("Final: no valid points collected.")

#     fit_result = None
#     if do_fit and np.sum(np.isfinite(norm_mean)) >= 6:
#         fit_result = fit_odmr(freqs_ghz, norm_mean, norm_ste)
#         if fit_result is not None:
#             print(
#                 f"Fit: center {fit_result['center_ghz']:.6f} GHz, "
#                 f"FWHM {fit_result['fwhm_mhz']:.3f} MHz, "
#                 f"contrast {fit_result['contrast'] * 100:.2f}%"
#             )
#             if do_plot and ax is not None:
#                 dense = np.linspace(freqs_ghz[0], freqs_ghz[-1], 500)
#                 ax.plot(dense, fit_result["model"](dense), "-", lw=1.5)
#                 plt.pause(0.01)

#     raw_data = _save(
#         file_path, timestamp, nv_sig, freqs_ghz, num_reps, num_runs, uwave_ind,
#         uwave_power_dbm, readout_ns, use_pd, sig_counts, ref_counts, sig_std,
#         ref_std, runs_completed, period_ns, spacing_ns, aperture_ns, nplc,
#         pd_offset_v, vrange, mw_settle_ns, meas_buffer_ns, fig=fig,
#         norm_mean=norm_mean, norm_ste=norm_ste, fit_result=fit_result,
#     )
#     print(f"Saved data to {file_path}")
#     return raw_data


# def _save(file_path, timestamp, nv_sig, freqs_ghz, num_reps, num_runs,
#           uwave_ind, uwave_power_dbm, readout_ns, use_pd, sig_counts,
#           ref_counts, sig_std, ref_std, runs_completed, period_ns, spacing_ns,
#           aperture_ns, nplc, pd_offset_v, vrange, mw_settle_ns, meas_buffer_ns,
#           fig=None, norm_mean=None, norm_ste=None, fit_result=None):
#     if norm_mean is None:
#         with np.errstate(divide="ignore", invalid="ignore"):
#             nr = sig_counts / ref_counts
#         norm_mean = (
#             np.nanmean(nr, axis=0) if np.any(np.isfinite(nr))
#             else np.full(freqs_ghz.size, np.nan)
#         )
#     if norm_ste is None:
#         norm_ste = np.full(freqs_ghz.size, np.nan)

#     raw_data = {
#         "timestamp": timestamp,
#         "nv_sig": nv_sig,
#         "freqs_ghz": np.asarray(freqs_ghz).tolist(),
#         "num_reps": int(num_reps),
#         "num_runs": int(num_runs),
#         "runs_completed": int(runs_completed),
#         "uwave_ind": int(uwave_ind),
#         "uwave_power_dbm": uwave_power_dbm,
#         "readout_ns": int(readout_ns),
#         # with use_pd, sig/ref_counts hold VOLTS, not counts
#         "readout_type": "pd_daq6510" if use_pd else "apd_tagger",
#         "sig_counts": np.asarray(sig_counts).tolist(),
#         "ref_counts": np.asarray(ref_counts).tolist(),
#         "sig_std_per_rep": np.asarray(sig_std).tolist(),
#         "ref_std_per_rep": np.asarray(ref_std).tolist(),
#         "norm_mean": np.asarray(norm_mean).tolist(),
#         "norm_ste": np.asarray(norm_ste).tolist(),
#         "timing": {
#             "period_ns": period_ns,
#             "spacing_ns": spacing_ns,
#             "aperture_ns": aperture_ns,
#             "mw_settle_ns": int(mw_settle_ns),
#             "meas_buffer_ns": meas_buffer_ns,
#         },
#         "daq": {"nplc": nplc, "offset_v": pd_offset_v, "vrange": vrange},
#     }
#     if fit_result is not None:
#         raw_data["fit"] = {
#             k: v for k, v in fit_result.items() if k != "model"
#         }
#     dm.save_raw_data(raw_data, file_path)
#     if fig is not None:
#         dm.save_figure(fig, file_path)
#     return raw_data


# # ---------------------------------------------------------------------------
# # Analysis helpers
# # ---------------------------------------------------------------------------
# def _triple_lorentzian(f_ghz, baseline, contrast, center_ghz, fwhm_ghz):
#     """Three equal-weight Lorentzians at the 14N hyperfine positions."""
#     split = N14_SPLITTING_MHZ * 1e-3
#     hwhm = fwhm_ghz / 2.0
#     out = np.zeros_like(np.asarray(f_ghz, dtype=float))
#     for offset in (-split, 0.0, split):
#         out = out + 1.0 / (1.0 + ((f_ghz - (center_ghz + offset)) / hwhm) ** 2)
#     return baseline * (1.0 - contrast * out / 3.0)


# def fit_odmr(freqs_ghz, norm_mean, norm_ste=None):
#     """Fit a 14N hyperfine triplet. Returns a dict, or None if the fit fails.

#     Getting center and linewidth per dataset beats eyeballing the plot, and
#     the linewidth is the fastest way to see whether you are power broadening.
#     """
#     try:
#         from scipy.optimize import curve_fit
#     except Exception:
#         print("scipy not available; skipping fit")
#         return None

#     f = np.asarray(freqs_ghz, dtype=float)
#     y = np.asarray(norm_mean, dtype=float)
#     ok = np.isfinite(f) & np.isfinite(y)
#     if ok.sum() < 6:
#         return None
#     f, y = f[ok], y[ok]

#     sigma = None
#     if norm_ste is not None:
#         s = np.asarray(norm_ste, dtype=float)[ok]
#         if np.all(np.isfinite(s)) and np.all(s > 0):
#             sigma = s

#     baseline0 = float(np.nanmedian(y))
#     depth0 = baseline0 - float(np.nanmin(y))
#     p0 = [
#         baseline0,
#         max(depth0 / max(baseline0, 1e-12), 1e-3),
#         float(f[np.nanargmin(y)]),
#         5e-3,   # 5 MHz
#     ]
#     bounds = (
#         [-np.inf, 0.0, f.min(), 1e-4],
#         [np.inf, 1.0, f.max(), max(0.5 * (f.max() - f.min()), 2e-3)],
#     )
#     try:
#         popt, pcov = curve_fit(
#             _triple_lorentzian, f, y, p0=p0, sigma=sigma,
#             absolute_sigma=sigma is not None, bounds=bounds, maxfev=20000,
#         )
#     except Exception as exc:
#         print(f"fit failed: {exc}")
#         return None

#     perr = np.sqrt(np.diag(pcov))
#     baseline, contrast, center, fwhm = popt
#     return {
#         "baseline": float(baseline),
#         "contrast": float(contrast),
#         "center_ghz": float(center),
#         "center_err_ghz": float(perr[2]),
#         "fwhm_mhz": float(fwhm * 1e3),
#         "fwhm_err_mhz": float(perr[3] * 1e3),
#         "model": lambda x: _triple_lorentzian(x, *popt),
#     }


# def allan_deviation(series, max_m=None):
#     """Overlapping Allan deviation of a fixed-frequency time series.

#     Take a dataset with num_steps=1 and many runs, feed in the normalized
#     values, and plot the result on log-log. Where it stops falling as
#     1/sqrt(tau) is where averaging stops helping -- that is your optimal
#     num_reps, and it is usually a surprise. Beyond that point you want more
#     runs (with drift compensation), not longer points.

#     Returns (m, adev) where m is the averaging factor in samples.
#     """
#     x = np.asarray(series, dtype=float)
#     x = x[np.isfinite(x)]
#     n = x.size
#     if n < 8:
#         return np.array([]), np.array([])
#     if max_m is None:
#         max_m = n // 4
#     ms = np.unique(np.logspace(0, np.log10(max(max_m, 2)), 25).astype(int))
#     out = []
#     for m in ms:
#         k = n // m
#         if k < 3:
#             out.append(np.nan)
#             continue
#         blocks = x[: k * m].reshape(k, m).mean(axis=1)
#         d = np.diff(blocks)
#         out.append(np.sqrt(0.5 * np.mean(d**2)))
#     return ms, np.asarray(out)


# def measure_pd_background(count=200, nplc=1.0, vrange=10.0):
#     """Measure the PD background with the sequence stopped.

#     Block the collection path (or park off the NV) with the laser RUNNING --
#     laser scatter is usually a bigger part of the background than dark
#     current. Feed the returned mean back in as pd_offset_v.
#     """
#     counter = pdc.get_pd_counter(1, nplc=nplc, vrange=vrange)
#     return counter.measure_offset(count=count, nplc=nplc)


# # region file input
# if __name__ == "__main__":
#     kpl.init_kplotlib()
#     data = dm.get_raw_data(file_stem="2026_04_22-15_00_43-(Wu)", load_npz=True)

#     freqs_ghz = np.asarray(data["freqs_ghz"])
#     norm_mean = np.asarray(data["norm_mean"])
#     norm_ste = np.asarray(data["norm_ste"])

#     plt.figure()
#     plt.errorbar(freqs_ghz, norm_mean, yerr=norm_ste, fmt="o-", label="data")

#     fit = fit_odmr(freqs_ghz, norm_mean, norm_ste)
#     if fit is not None:
#         dense = np.linspace(freqs_ghz[0], freqs_ghz[-1], 500)
#         plt.plot(dense, fit["model"](dense), "-", lw=1.5, label="triplet fit")
#         print(
#             f"center {fit['center_ghz']:.6f} +/- {fit['center_err_ghz'] * 1e3:.3f} MHz, "
#             f"FWHM {fit['fwhm_mhz']:.3f} +/- {fit['fwhm_err_mhz']:.3f} MHz, "
#             f"contrast {fit['contrast'] * 100:.2f}%"
#         )
#         plt.legend()

#     plt.xlabel("Frequency (GHz)")
#     plt.ylabel("Normalized signal")
#     plt.title("Confocal ESR")
#     plt.grid(True)
#     kpl.show(block=True)







##### below is the version with raw counts plotted as well


# -*- coding: utf-8 -*-
"""
cwodmr_pd.py -- CW-ODMR with a PD + Keithley DAQ6510 readout (or APD + tagger).

Changes from the previous version, and why
------------------------------------------
* Timing is derived, not hand-set. You give NPLC and a minimum buffer; the
  routine computes the DAQ aperture from NPLC, picks a meas_buffer that makes
  the REF->SIG trigger spacing an INTEGER number of mains cycles, and passes
  both the buffer and the aperture down to the sequence so its constraint
  checks are real. Line-synchronous spacing matters because any residual hum
  that survives integration then lands at the same phase in REF and SIG and
  largely cancels in the ratio.

* NPLC defaults to 1.0, not 0.6. Mains rejection in a DMM comes from
  integrating over an integer number of line cycles; 0.6 NPLC gives you none.

* The whole acquisition is wrapped in try/finally, so an exception mid-sweep
  no longer leaves the microwaves and laser on.

* Data is saved after every run, not only at the end. A 20-minute sweep that
  dies at minute 19 used to lose everything.

* Per-rep scatter (ref_std / sig_std) is recorded. It was already being
  computed and thrown away. It tells you whether you are amplifier-noise
  limited or drift limited, which is what should decide num_reps vs num_runs.

* norm_ste falls back to propagated per-rep scatter when num_runs is small
  (with ddof=1 and num_runs=1 the old run-to-run STE was all NaN).

Units: with use_pd=True, sig_counts / ref_counts hold VOLTS.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

# --- adjust these to match your repo layout ------------------------------
from utils import tool_belt as tb
from utils import data_manager as dm
from utils import kplotlib as kpl
from utils import pd_daq_counter as pdc
from utils import positioning as targeting  # or wherever compensate_for_drift lives
from utils.constants import NormMode, VirtualLaserKey
# -------------------------------------------------------------------------

# 14N hyperfine splitting, used by the optional fit.
N14_SPLITTING_MHZ = 2.158


def plan_timing(readout_ns, mw_settle_ns, nplc, mains_hz, min_meas_buffer_ns,
                align_to_mains=True, overhead_ns=1_500_000):
    """Work out the DAQ aperture and a meas_buffer that everything fits in.

    Returns (meas_buffer_ns, aperture_ns, spacing_ns).

    Constraints, in order of severity:
      1. readout + meas_buffer >= aperture
         -- otherwise the MW toggles while a reading is still integrating.
      2. aperture + overhead <= spacing
         -- otherwise the DAQ is still busy when the next edge arrives and you
            drop roughly every other trigger.
      3. spacing = integer number of mains cycles (optional but free).
    """
    aperture_ns = int(round(float(nplc) / float(mains_hz) * 1e9))
    cycle_ns = 1e9 / float(mains_hz)

    spacing_min = max(
        int(mw_settle_ns) + int(readout_ns) + int(min_meas_buffer_ns),
        aperture_ns + int(overhead_ns),
        int(mw_settle_ns) + aperture_ns,   # forces constraint 1
    )

    if align_to_mains:
        k = int(np.ceil(spacing_min / cycle_ns))
        spacing_ns = int(round(k * cycle_ns))
    else:
        spacing_ns = int(spacing_min)

    meas_buffer_ns = spacing_ns - int(mw_settle_ns) - int(readout_ns)
    return meas_buffer_ns, aperture_ns, spacing_ns


def main(
    nv_sig,
    freq_center_ghz,
    freq_span_mhz,
    num_steps,
    num_reps,
    num_runs,
    uwave_ind,
    uwave_power_dbm=7,
    laser_power=None,
    optimize_between_runs=False,
    do_plot=True,
    shuffle=True,
    norm_mode=NormMode.SINGLE_VALUED,
    # --- readout path: True = PD + Keithley DAQ6510, False = APD + time tagger
    use_pd=True,
    # PD background (dark + laser scatter + room light) subtracted from BOTH
    # windows. Leaving this at 0 compresses the dip: you measure (S+B)/(R+B).
    # Measure it once per alignment with measure_pd_background() below.
    pd_offset_v=-0.105,
    # Integration time in mains cycles. INTEGER values give mains rejection;
    # fractional ones do not. 1.0 = 16.67 ms at 60 Hz.
    nplc=0.6,
    autozero=False,
    # Pin the DC range. Autorange between REF and SIG shows up as fake
    # contrast. Set to the smallest range that comfortably holds your PD
    # signal; <= 0 means let the instrument autorange (not recommended).
    vrange=1.0,
    mains_hz=60.0,
    # Dead time after the MW toggles, before the trigger edge.
    # mw_settle_ns=200_000,
    mw_settle_ns=0,
    # Floor for the gap between gates; the real value is computed by
    # plan_timing() and is usually larger.
    min_meas_buffer_ns=5_000,
    align_to_mains=False,
    do_fit=False,
):
    tb.reset_cfm()
    kpl.init_kplotlib()

    readout_vkey = VirtualLaserKey.SPIN_READOUT
    vld = tb.get_virtual_laser_dict(readout_vkey)
    polarization_ns = int(nv_sig.pulse_durations.get(readout_vkey, int(vld["duration"])))
    readout_ns = int(polarization_ns)
    print(f"Readout window (ns): {readout_ns}")

    # ---- timing plan -----------------------------------------------------
    if use_pd:
        meas_buffer_ns, aperture_ns, spacing_ns = plan_timing(
            readout_ns, mw_settle_ns, nplc, mains_hz, min_meas_buffer_ns,
            align_to_mains=align_to_mains,
        )
        print(
            f"Timing: aperture {aperture_ns / 1e6:.3f} ms (NPLC {nplc} @ "
            f"{mains_hz:.0f} Hz), meas_buffer {meas_buffer_ns / 1e6:.3f} ms, "
            f"trigger spacing {spacing_ns / 1e6:.3f} ms "
            f"({spacing_ns / (1e9 / mains_hz):.2f} mains cycles)"
        )
        est_s = num_runs * num_steps * num_reps * 2 * spacing_ns * 1e-9
        print(f"Estimated acquisition time: {est_s / 60:.1f} min (excl. overhead)")
    else:
        meas_buffer_ns = aperture_ns = spacing_ns = None

    # ---- servers ---------------------------------------------------------
    # The PD adapter answers the same four calls the tagger's counter server
    # does, so the acquisition loop below is identical either way; only the
    # units differ (mean VOLTS vs summed counts).
    if use_pd:
        counter_server = pdc.get_pd_counter(
            int(num_reps),
            offset_v=pd_offset_v,
            nplc=nplc,
            autozero=autozero,
            vrange=vrange,
        )
        counter_server.spacing_ns = spacing_ns
    else:
        counter_server = tb.get_server_counter()
    pulsegen_server = tb.get_server_pulse_streamer()

    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))
    if uwave_power_dbm is None:
        uwave_power_dbm = vsg.get("uwave_power", None)

    seq_file = "resonance_pd.py" if use_pd else "resonance.py"
    seq_args = [
        int(readout_ns),
        int(uwave_ind),
        readout_vkey,
        laser_power,
    ]
    if use_pd:
        # Passed as args rather than edited into the sequence module's
        # constants: the pulse-gen server caches the module with importlib, so
        # a constant edited there needs a server restart, an arg does not.
        seq_args += [
            int(mw_settle_ns),
            int(meas_buffer_ns),
            int(aperture_ns),
            None,   # trig_width_ns -> module default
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
    sig_std = np.full((num_runs, num_steps), np.nan, dtype=float)
    ref_std = np.full((num_runs, num_steps), np.nan, dtype=float)

    timestamp = dm.get_time_stamp()
    file_path = dm.get_file_path(__file__, timestamp, getattr(nv_sig, "name", "nv"))

    fig = ax = ax_raw = line = line_ref = line_sig = None
    if do_plot:
        # Raw REF and SIG on the left, SIG/REF on the right. ax stays the
        # normalized panel, which is where the fit is drawn.
        fig_w, fig_h = plt.rcParams["figure.figsize"]
        fig, (ax_raw, ax) = plt.subplots(1, 2, figsize=(2 * fig_w, fig_h))
        fig.suptitle("Confocal ESR")
        ax_raw.set_xlabel("Frequency (GHz)")
        ax_raw.set_ylabel("Photodiode (V)" if use_pd else "Counts")
        (line_ref,) = ax_raw.plot([], [], "o-", label="REF (MW off)")
        (line_sig,) = ax_raw.plot([], [], "o-", label="SIG (MW on)")
        ax_raw.legend()
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("Normalized signal")
        (line,) = ax.plot([], [], "o-")

    tb.init_safe_stop()
    runs_completed = 0
    t_start = time.monotonic()

    # Everything below is inside try/finally so a mid-sweep exception still
    # leaves the hardware in a safe state and still saves what was collected.
    try:
        period_ns = None
        for run_ind in range(num_runs):
            if tb.safe_stop():
                break
            print(f"Run {run_ind + 1}/{num_runs}")

            sweep_order = np.arange(num_steps)
            if shuffle:
                np.random.shuffle(sweep_order)

            # Reload each run: optimization resets servers between runs.
            ret = pulsegen_server.stream_load(seq_file, seq_args_string)
            try:
                period_ns = int(np.atleast_1d(ret)[0])
                if use_pd:
                    counter_server.period_ns = period_ns
            except Exception:
                pass

            if uwave_power_dbm is not None:
                sig_gen.set_amp(float(uwave_power_dbm))
            sig_gen.set_freq(float(freq_center_ghz))
            sig_gen.uwave_on()

            counter_server.start_tag_stream()
            try:
                for step_ind in sweep_order:
                    if tb.safe_stop():
                        break

                    f = float(freqs_ghz[step_ind])
                    sig_gen.set_freq(f)

                    # clear_buffer() ARMS the DAQ and now returns only once the
                    # trigger model is verifiably waiting, so it is safe to
                    # start the streamer immediately after.
                    counter_server.clear_buffer()
                    pulsegen_server.stream_start(int(num_reps))

                    new_counts = counter_server.read_counter_summed(int(num_reps))
                    ref_val = float(new_counts[0])
                    sig_val = float(new_counts[1])
                    ref_counts[run_ind, step_ind] = ref_val
                    sig_counts[run_ind, step_ind] = sig_val

                    if use_pd:
                        r_sd, s_sd, _n = counter_server.read_stats()
                        ref_std[run_ind, step_ind] = r_sd
                        sig_std[run_ind, step_ind] = s_sd

                    norm_val = sig_val / ref_val if ref_val != 0 else float("nan")
                    unit = " V" if use_pd else ""
                    print(
                        f"  f={f:.6f} GHz | "
                        f"ref={ref_val:.6g}{unit}, sig={sig_val:.6g}{unit}, "
                        f"norm={norm_val:.6f}"
                    )
            finally:
                try:
                    counter_server.stop_tag_stream()
                except Exception:
                    pass

            runs_completed = run_ind + 1

            if do_plot:
                # Raw REF and SIG, averaged over the runs completed so far
                ref_done = ref_counts[:runs_completed]
                sig_done = sig_counts[:runs_completed]
                if np.any(np.isfinite(ref_done)):
                    line_ref.set_data(freqs_ghz, np.nanmean(ref_done, axis=0))
                    line_sig.set_data(freqs_ghz, np.nanmean(sig_done, axis=0))
                    ax_raw.relim()
                    ax_raw.autoscale_view()

                with np.errstate(divide="ignore", invalid="ignore"):
                    norm_runs = sig_counts[:runs_completed] / ref_counts[:runs_completed]
                if np.any(np.isfinite(norm_runs)):
                    norm_mean_live = np.nanmean(norm_runs, axis=0)
                    line.set_data(freqs_ghz, norm_mean_live)
                    ax.relim()
                    ax.autoscale_view()
                plt.pause(0.01)

            # Incremental save: a crash on run 9 of 10 should not cost runs 1-8.
            _save(
                file_path, timestamp, nv_sig, freqs_ghz, num_reps, num_runs,
                uwave_ind, uwave_power_dbm, readout_ns, use_pd, sig_counts,
                ref_counts, sig_std, ref_std, runs_completed, period_ns,
                spacing_ns, aperture_ns, nplc, pd_offset_v, vrange,
                mw_settle_ns, meas_buffer_ns, fig=None,
            )

            if optimize_between_runs:
                targeting.compensate_for_drift(nv_sig)

    finally:
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        tb.reset_cfm()

    # ---- analysis --------------------------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        norm_runs = sig_counts / ref_counts
    n_finite = np.sum(np.isfinite(norm_runs), axis=0)
    norm_mean = np.full(num_steps, np.nan)
    if np.any(n_finite > 0):
        norm_mean = np.nanmean(norm_runs, axis=0)

    # Run-to-run STE needs >= 2 runs. With fewer, propagate the per-rep
    # scatter instead of returning a column of NaN.
    if np.max(n_finite, initial=0) >= 2:
        with np.errstate(invalid="ignore"):
            norm_ste = np.nanstd(norm_runs, axis=0, ddof=1) / np.sqrt(
                np.maximum(n_finite, 1)
            )
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.nanmean(ref_counts, axis=0)
            s = np.nanmean(sig_counts, axis=0)
            rs = np.nanmean(ref_std, axis=0) / np.sqrt(max(num_reps, 1))
            ss = np.nanmean(sig_std, axis=0) / np.sqrt(max(num_reps, 1))
            norm_ste = np.abs(s / r) * np.sqrt((ss / s) ** 2 + (rs / r) ** 2)

    if np.any(np.isfinite(norm_mean)):
        print(
            f"Final: norm_mean min={np.nanmin(norm_mean):.6f} "
            f"max={np.nanmax(norm_mean):.6f}, runs averaged={runs_completed}, "
            f"elapsed={(time.monotonic() - t_start) / 60:.1f} min"
        )
    else:
        print("Final: no valid points collected.")

    fit_result = None
    if do_fit and np.sum(np.isfinite(norm_mean)) >= 6:
        fit_result = fit_odmr(freqs_ghz, norm_mean, norm_ste)
        if fit_result is not None:
            print(
                f"Fit: center {fit_result['center_ghz']:.6f} GHz, "
                f"FWHM {fit_result['fwhm_mhz']:.3f} MHz, "
                f"contrast {fit_result['contrast'] * 100:.2f}%"
            )
            if do_plot and ax is not None:
                dense = np.linspace(freqs_ghz[0], freqs_ghz[-1], 500)
                ax.plot(dense, fit_result["model"](dense), "-", lw=1.5)
                plt.pause(0.01)

    raw_data = _save(
        file_path, timestamp, nv_sig, freqs_ghz, num_reps, num_runs, uwave_ind,
        uwave_power_dbm, readout_ns, use_pd, sig_counts, ref_counts, sig_std,
        ref_std, runs_completed, period_ns, spacing_ns, aperture_ns, nplc,
        pd_offset_v, vrange, mw_settle_ns, meas_buffer_ns, fig=fig,
        norm_mean=norm_mean, norm_ste=norm_ste, fit_result=fit_result,
    )
    print(f"Saved data to {file_path}")
    return raw_data


def _save(file_path, timestamp, nv_sig, freqs_ghz, num_reps, num_runs,
          uwave_ind, uwave_power_dbm, readout_ns, use_pd, sig_counts,
          ref_counts, sig_std, ref_std, runs_completed, period_ns, spacing_ns,
          aperture_ns, nplc, pd_offset_v, vrange, mw_settle_ns, meas_buffer_ns,
          fig=None, norm_mean=None, norm_ste=None, fit_result=None):
    if norm_mean is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            nr = sig_counts / ref_counts
        norm_mean = (
            np.nanmean(nr, axis=0) if np.any(np.isfinite(nr))
            else np.full(freqs_ghz.size, np.nan)
        )
    if norm_ste is None:
        norm_ste = np.full(freqs_ghz.size, np.nan)

    raw_data = {
        "timestamp": timestamp,
        "nv_sig": nv_sig,
        "freqs_ghz": np.asarray(freqs_ghz).tolist(),
        "num_reps": int(num_reps),
        "num_runs": int(num_runs),
        "runs_completed": int(runs_completed),
        "uwave_ind": int(uwave_ind),
        "uwave_power_dbm": uwave_power_dbm,
        "readout_ns": int(readout_ns),
        # with use_pd, sig/ref_counts hold VOLTS, not counts
        "readout_type": "pd_daq6510" if use_pd else "apd_tagger",
        "sig_counts": np.asarray(sig_counts).tolist(),
        "ref_counts": np.asarray(ref_counts).tolist(),
        "sig_std_per_rep": np.asarray(sig_std).tolist(),
        "ref_std_per_rep": np.asarray(ref_std).tolist(),
        "norm_mean": np.asarray(norm_mean).tolist(),
        "norm_ste": np.asarray(norm_ste).tolist(),
        "timing": {
            "period_ns": period_ns,
            "spacing_ns": spacing_ns,
            "aperture_ns": aperture_ns,
            "mw_settle_ns": int(mw_settle_ns),
            "meas_buffer_ns": meas_buffer_ns,
        },
        "daq": {"nplc": nplc, "offset_v": pd_offset_v, "vrange": vrange},
    }
    if fit_result is not None:
        raw_data["fit"] = {
            k: v for k, v in fit_result.items() if k != "model"
        }
    dm.save_raw_data(raw_data, file_path)
    if fig is not None:
        dm.save_figure(fig, file_path)
    return raw_data


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------
def _triple_lorentzian(f_ghz, baseline, contrast, center_ghz, fwhm_ghz):
    """Three equal-weight Lorentzians at the 14N hyperfine positions."""
    split = N14_SPLITTING_MHZ * 1e-3
    hwhm = fwhm_ghz / 2.0
    out = np.zeros_like(np.asarray(f_ghz, dtype=float))
    for offset in (-split, 0.0, split):
        out = out + 1.0 / (1.0 + ((f_ghz - (center_ghz + offset)) / hwhm) ** 2)
    return baseline * (1.0 - contrast * out / 3.0)


def fit_odmr(freqs_ghz, norm_mean, norm_ste=None):
    """Fit a 14N hyperfine triplet. Returns a dict, or None if the fit fails.

    Getting center and linewidth per dataset beats eyeballing the plot, and
    the linewidth is the fastest way to see whether you are power broadening.
    """
    try:
        from scipy.optimize import curve_fit
    except Exception:
        print("scipy not available; skipping fit")
        return None

    f = np.asarray(freqs_ghz, dtype=float)
    y = np.asarray(norm_mean, dtype=float)
    ok = np.isfinite(f) & np.isfinite(y)
    if ok.sum() < 6:
        return None
    f, y = f[ok], y[ok]

    sigma = None
    if norm_ste is not None:
        s = np.asarray(norm_ste, dtype=float)[ok]
        if np.all(np.isfinite(s)) and np.all(s > 0):
            sigma = s

    baseline0 = float(np.nanmedian(y))
    depth0 = baseline0 - float(np.nanmin(y))
    p0 = [
        baseline0,
        max(depth0 / max(baseline0, 1e-12), 1e-3),
        float(f[np.nanargmin(y)]),
        5e-3,   # 5 MHz
    ]
    bounds = (
        [-np.inf, 0.0, f.min(), 1e-4],
        [np.inf, 1.0, f.max(), max(0.5 * (f.max() - f.min()), 2e-3)],
    )
    try:
        popt, pcov = curve_fit(
            _triple_lorentzian, f, y, p0=p0, sigma=sigma,
            absolute_sigma=sigma is not None, bounds=bounds, maxfev=20000,
        )
    except Exception as exc:
        print(f"fit failed: {exc}")
        return None

    perr = np.sqrt(np.diag(pcov))
    baseline, contrast, center, fwhm = popt
    return {
        "baseline": float(baseline),
        "contrast": float(contrast),
        "center_ghz": float(center),
        "center_err_ghz": float(perr[2]),
        "fwhm_mhz": float(fwhm * 1e3),
        "fwhm_err_mhz": float(perr[3] * 1e3),
        "model": lambda x: _triple_lorentzian(x, *popt),
    }


def allan_deviation(series, max_m=None):
    """Overlapping Allan deviation of a fixed-frequency time series.

    Take a dataset with num_steps=1 and many runs, feed in the normalized
    values, and plot the result on log-log. Where it stops falling as
    1/sqrt(tau) is where averaging stops helping -- that is your optimal
    num_reps, and it is usually a surprise. Beyond that point you want more
    runs (with drift compensation), not longer points.

    Returns (m, adev) where m is the averaging factor in samples.
    """
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 8:
        return np.array([]), np.array([])
    if max_m is None:
        max_m = n // 4
    ms = np.unique(np.logspace(0, np.log10(max(max_m, 2)), 25).astype(int))
    out = []
    for m in ms:
        k = n // m
        if k < 3:
            out.append(np.nan)
            continue
        blocks = x[: k * m].reshape(k, m).mean(axis=1)
        d = np.diff(blocks)
        out.append(np.sqrt(0.5 * np.mean(d**2)))
    return ms, np.asarray(out)


def measure_pd_background(count=200, nplc=1.0, vrange=10.0):
    """Measure the PD background with the sequence stopped.

    Block the collection path (or park off the NV) with the laser RUNNING --
    laser scatter is usually a bigger part of the background than dark
    current. Feed the returned mean back in as pd_offset_v.
    """
    counter = pdc.get_pd_counter(1, nplc=nplc, vrange=vrange)
    return counter.measure_offset(count=count, nplc=nplc)


# region file input
if __name__ == "__main__":
    kpl.init_kplotlib()
    data = dm.get_raw_data(file_stem="2026_04_22-15_00_43-(Wu)", load_npz=True)

    freqs_ghz = np.asarray(data["freqs_ghz"])
    norm_mean = np.asarray(data["norm_mean"])
    norm_ste = np.asarray(data["norm_ste"])

    plt.figure()
    plt.errorbar(freqs_ghz, norm_mean, yerr=norm_ste, fmt="o-", label="data")

    fit = fit_odmr(freqs_ghz, norm_mean, norm_ste)
    if fit is not None:
        dense = np.linspace(freqs_ghz[0], freqs_ghz[-1], 500)
        plt.plot(dense, fit["model"](dense), "-", lw=1.5, label="triplet fit")
        print(
            f"center {fit['center_ghz']:.6f} +/- {fit['center_err_ghz'] * 1e3:.3f} MHz, "
            f"FWHM {fit['fwhm_mhz']:.3f} +/- {fit['fwhm_err_mhz']:.3f} MHz, "
            f"contrast {fit['contrast'] * 100:.2f}%"
        )
        plt.legend()

    plt.xlabel("Frequency (GHz)")
    plt.ylabel("Normalized signal")
    plt.title("Confocal ESR")
    plt.grid(True)
    kpl.show(block=True)