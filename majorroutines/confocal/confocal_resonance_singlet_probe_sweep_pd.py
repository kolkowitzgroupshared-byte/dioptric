# # -*- coding: utf-8 -*-
# """
# confocal_resonance_singlet_probe_sweep_pd

# Physics-grade probe-duration sweep at a single wavelength, built on
# confocal_resonance_singlet_scan_pd.

# Relationship to calibrate_probe_ns()
# ------------------------------------
# calibrate_probe_ns() already sweeps probe_ns and is correct for what it is for:
# finding how short the probe can be before the response dies, so the wavelength
# scan runs faster. This routine answers a different question -- does the
# Ti:sapph-induced contrast gain build up during the dark probe interval, and on
# what timescale -- and that needs three things the calibration version does not do:

#   1. FROZEN WINDOWS across every probe point. calibrate_probe_ns() calls main()
#      once per probe, and each call re-primes and derives its own bump/base
#      windows. _prime()'s own docstring explains why that biases ratios: the
#      window follows the signal. Harmless when you only want "is the response
#      still there", fatal when the shape of response-vs-probe IS the measurement.

#   2. INTERLEAVING. calibrate_probe_ns() takes all num_runs at one probe before
#      moving on, with shuffle=False and a descending probe list. Run-to-run
#      scatter dominates shot noise by 150-500x in this apparatus, so that aliases
#      slow drift directly onto the probe axis -- monotonic drift would appear as
#      a clean monotonic probe dependence. Here the probe list is shuffled and
#      cycled, so drift lands as noise.

#   3. Error bars from CYCLE-to-CYCLE scatter, with enough cycles to mean
#      something. num_runs=3 understates the spread badly; the wavelength scan's
#      5-run STE was low by ~1.7x.

# What actually limits the short end
# -----------------------------------
# NOT probe_ns. The 1 us floor in this experiment is on the READOUT: SAMPLE_NS is
# 1000, so a readout shorter than one DAQ sample cannot be resolved. The Ti:sapph
# is gated by the pulse streamer on its 8 ns grid and is never digitized, so the
# probe is free to be short, including zero.

# "Gate spacing is ~probe_ns" holds at 1 ms, where the probe is 99.4% of a block.
# As the probe shrinks, block_ns is floored by everything else -- pol, two
# transients, the pi pulse, gap, readout, tail, rep_pad -- at roughly 16-20 us.
# Gate spacing therefore bottoms out rather than following probe_ns down. Whether
# the trigger model re-arms at that floor is one fixed property of the block:
# test it ONCE with check_gate_timing() at probe_ns = 0, not per probe point.

# So probe_ns = 0 IS measurable, and it is the null point: the Ti:sapph AOM never
# opens, so dC must be zero. Keep it in every sweep.

# One caveat at short probe. The pre-window spans
# [readout_start - pre_ns, readout_start], i.e. the last (pre_ns - gap_ns) of the
# probe plus the gap. With the defaults that is 4 us of probe. Once
# probe_ns < pre_ns - gap_ns the window reaches back past the probe into the
# transient, so leakage_probe_v stops meaning "leakage during the probe". The
# contrast measurement is unaffected -- it comes from the bump and base windows --
# and pre_ns is deliberately NOT reduced for short probes, because changing it
# would change burst_samples and break window freezing. The routine just flags
# which points have a degraded leakage diagnostic.

# @author: yael
# """

# import time
# import traceback

# import matplotlib.pyplot as plt
# import numpy as np

# from utils import data_manager as dm

# from majorroutines.confocal.confocal_resonance_singlet_scan_pd import (
#     main,
#     _prime,
#     _nanmean_ste,
#     get_digitizer,
#     plan_from_seq_ret,
#     N_GATES,
# )

# # Approximate block_ns with probe_ns = 0: pol + 2 transients + pi + gap +
# # readout + tail + rep_pad. Gate spacing cannot go below this no matter how
# # short the probe. Verify once with check_gate_timing(probe_ns=0).
# # Measured, not guessed: your 880-917 nm scan reports block_ns = 1_018_159 at
# # probe_ns = 1_000_000, so the non-probe remainder is 18_159 ns.
# BLOCK_FLOOR_NS = 18_159


# def _mean_ste_n(arr):
#     """3-tuple wrapper: confocal_resonance_singlet_scan_pd._nanmean_ste returns
#     (mean, ste) only, and we also want the per-point cycle count for the saved
#     record and for spotting points that lost cycles to failed calls."""
#     arr = np.asarray(arr, dtype=float)
#     mean, ste = _nanmean_ste(arr)
#     n = np.sum(np.isfinite(arr), axis=0)
#     return mean, ste, n


# def build_probe_list_ns(probe_ns_list=None, probe_min_ns=1_000,
#                         probe_max_ns=5_000_000, num_steps=10,
#                         log_spacing=True, include_zero=True,
#                         pre_ns=5000, gap_ns=1000, extra=()):
#     """Probe durations to sweep.

#     Pass probe_ns_list to give the points explicitly -- preferred once T1 is
#     known, so points can be placed where the hypotheses actually differ rather
#     than spread evenly over decades. Otherwise the list is built from
#     probe_min_ns / probe_max_ns / num_steps.

#     include_zero adds probe_ns = 0, the null point. Keep it.
#     """
#     if probe_ns_list is not None:
#         p = np.asarray(probe_ns_list, dtype=np.int64).ravel()
#     elif log_spacing:
#         p = np.logspace(np.log10(float(probe_min_ns)),
#                         np.log10(float(probe_max_ns)), int(num_steps))
#     else:
#         p = np.linspace(float(probe_min_ns), float(probe_max_ns), int(num_steps))
#     p = np.rint(np.asarray(p, dtype=float)).astype(np.int64)
#     if extra:
#         p = np.concatenate([p, np.asarray(extra, dtype=np.int64)])
#     p = (p // 8) * 8                      # pulse streamer 8 ns grid
#     p = p[p > 0]
#     if include_zero:
#         p = np.concatenate([[0], p])
#     p = np.unique(p)

#     degraded = p[(p > 0) & (p < pre_ns - gap_ns)]
#     if degraded.size:
#         print(f"NOTE: {degraded.size} point(s) below {pre_ns - gap_ns} ns "
#               f"({degraded.tolist()}) have a pre-window reaching past the "
#               f"probe into the transient, so leakage_probe_v is not a probe "
#               f"leakage number there. Contrast is unaffected.")
#     print(f"NOTE: gate spacing bottoms out near {BLOCK_FLOOR_NS} ns once the "
#           f"probe is short. Run check_gate_timing(probe_ns=0) ONCE to confirm "
#           f"the trigger model re-arms at that floor.")
#     return p


# def estimate_hours(probes_ns, num_reps, num_cycles, per_call_overhead_s=25.0,
#                    block_floor_ns=BLOCK_FLOOR_NS):
#     """Wall-clock estimate.

#     period = 4 * block_ns, and block_ns = probe_ns + a floor. At 1 ms the probe
#     dominates; at the short end the floor does, so short points are cheap but
#     not free.
#     """
#     block = np.asarray(probes_ns, dtype=float) + float(block_floor_ns)
#     per_call_s = 4.0 * block * 1e-9 * num_reps + per_call_overhead_s
#     return float(np.sum(per_call_s) * num_cycles / 3600.0)


# # ----------------------------------------------------------------------
# # window freezing
# # ----------------------------------------------------------------------
# def freeze_windows(nv_sig, wavelength_nm, probe_ns, uwave_ind=0,
#                    readout_ns=1000, pol_ns=None, pre_ns=5000, post_ns=10000,
#                    gap_ns=1000, trig_trim_ns=0, vrange=1.0, srate=1_000_000,
#                    pd_sign=None, digitizer=None, prime_reps=64,
#                    baseline_mode="tail"):
#     """Prime once, at the LONGEST probe, and return windows + pd_sign to reuse.

#     Burst extent is set by pre_ns / readout_ns / gap_ns / post_ns and is
#     independent of probe_ns, so one window set is valid for every probe point.
#     Prime at the longest probe because that is where the trigger model has the
#     most slack -- if priming works there and fails at the short end, the short
#     end is genuinely out of reach rather than a priming fluke.
#     """
#     print(f"Priming windows at probe_ns = {probe_ns} "
#           f"({probe_ns * 1e-6:.3f} ms) ...")
#     data = main(
#         nv_sig,
#         wavelength_start_nm=wavelength_nm, wavelength_stop_nm=wavelength_nm,
#         num_steps=1, num_reps=max(prime_reps * 4, 256), num_runs=1,
#         uwave_ind=uwave_ind, probe_ns=int(probe_ns), readout_ns=readout_ns,
#         pol_ns=pol_ns, pre_ns=pre_ns, post_ns=post_ns, gap_ns=gap_ns,
#         trig_trim_ns=trig_trim_ns, vrange=vrange, srate=srate,
#         pd_sign=pd_sign, digitizer=digitizer, prime_reps=prime_reps,
#         baseline_mode=baseline_mode, shuffle=False, do_plot=False,
#     )
#     windows = {
#         "bump": tuple(data["burst_window_bump"]),
#         "base": tuple(data["burst_window_base"]),
#         "pre": tuple(data["burst_window_pre"]),
#     }
#     frozen = {"window_override": windows, "pd_sign": int(data["pd_sign"])}
#     print(f"  frozen windows: bump={windows['bump']} base={windows['base']} "
#           f"pre={windows['pre']}  pd_sign={frozen['pd_sign']:+d}")
#     return frozen


# # ----------------------------------------------------------------------
# # the sweep
# # ----------------------------------------------------------------------
# def sweep_probe_ns(
#     nv_sig,
#     wavelength_nm,
#     probe_list_ns=None,
#     num_reps=4096,
#     num_cycles=12,
#     uwave_ind=0,
#     uwave_freq_ghz=None,
#     uwave_power_dbm=None,
#     readout_ns=1000,
#     pol_ns=None,
#     pre_ns=5000,
#     post_ns=10000,
#     gap_ns=1000,
#     trig_trim_ns=0,
#     vrange=1.0,
#     srate=1_000_000,
#     pd_sign=None,
#     digitizer=None,
#     baseline_mode="tail",
#     frozen=None,
#     settle_s=0.3,
#     do_plot=True,
#     do_save=True,
#     metric_mode="per_run",
# ):
#     """Interleaved, window-frozen probe sweep at one wavelength.

#     num_cycles is the statistics knob, not num_reps. Each cycle visits every
#     probe point once, in a fresh random order, with num_runs=1. Error bars come
#     from scatter across cycles, which is the noise that actually limits you.

#     Suggested starting point at 896 nm:
#         probe_list_ns = build_probe_list_ns(1_000, 5_000_000, num_steps=10)
#         num_reps=4096, num_cycles=12
#     """
#     if probe_list_ns is None:
#         probe_list_ns = build_probe_list_ns()
#     probes = np.asarray(probe_list_ns, dtype=np.int64)
#     n_pts = probes.size

#     if frozen is None:
#         frozen = freeze_windows(
#             nv_sig, wavelength_nm, int(probes.max()), uwave_ind=uwave_ind,
#             readout_ns=readout_ns, pol_ns=pol_ns, pre_ns=pre_ns,
#             post_ns=post_ns, gap_ns=gap_ns, trig_trim_ns=trig_trim_ns,
#             vrange=vrange, srate=srate, pd_sign=pd_sign, digitizer=digitizer,
#             baseline_mode=baseline_mode,
#         )

#     est = estimate_hours(probes, num_reps, num_cycles)
#     print("=" * 68)
#     print(f"probe sweep @ {wavelength_nm:.3f} nm")
#     print(f"  points  : {n_pts}  {probes.tolist()}")
#     print(f"  us      : {(probes / 1e3).round(1).tolist()}")
#     print(f"  reps={num_reps}  cycles={num_cycles}   est {est:.2f} h")
#     print("=" * 68)

#     keys = ("ms0_off", "ms0_on", "ms1_off", "ms1_on")
#     store = {k: np.full((num_cycles, n_pts), np.nan) for k in keys}
#     store.update({k: np.full((num_cycles, n_pts), np.nan) for k in
#                   ("resp_ms0", "resp_ms1", "delta_resp",
#                    "spin_off", "spin_on", "delta_spin",
#                    "differential", "common", "brightness",
#                    "snr_per_rep", "bad_arms", "leakage_probe_v")})
#     order_log = np.full((num_cycles, n_pts), -1, dtype=int)

#     timestamp = dm.get_time_stamp()
#     nv_name = getattr(nv_sig, "name", "nv")
#     out_path = dm.get_file_path(__file__, timestamp, f"{nv_name}-probesweep")

#     fig = axes = None
#     if do_plot:
#         fig, axes = _build_fig(probes)

#     t0 = time.time()
#     try:
#         for cyc in range(int(num_cycles)):
#             order = np.random.permutation(n_pts)
#             order_log[cyc] = order
#             print(f"\n===== cycle {cyc + 1}/{num_cycles} =====")

#             for slot, pt in enumerate(order):
#                 probe = int(probes[pt])
#                 try:
#                     d = main(
#                         nv_sig,
#                         wavelength_start_nm=wavelength_nm,
#                         wavelength_stop_nm=wavelength_nm, num_steps=1,
#                         num_reps=int(num_reps), num_runs=1,
#                         uwave_ind=uwave_ind, uwave_freq_ghz=uwave_freq_ghz,
#                         uwave_power_dbm=uwave_power_dbm,
#                         probe_ns=probe, readout_ns=readout_ns, pol_ns=pol_ns,
#                         pre_ns=pre_ns, post_ns=post_ns, gap_ns=gap_ns,
#                         trig_trim_ns=trig_trim_ns,
#                         vrange=vrange, srate=srate, digitizer=digitizer,
#                         pd_sign=frozen["pd_sign"],
#                         window_override=frozen["window_override"],
#                         baseline_mode=baseline_mode, settle_s=settle_s,
#                         shuffle=False, do_plot=False,
#                         metric_mode=metric_mode,
#                     )
#                 except Exception:
#                     print(f"  probe={probe} FAILED, skipping")
#                     print(traceback.format_exc())
#                     continue

#                 g = {k: float(np.asarray(d[f"{k}_mean"])[0]) for k in keys}
#                 for k in keys:
#                     store[k][cyc, pt] = g[k]

#                 r0 = (g["ms0_on"] - g["ms0_off"]) / g["ms0_off"]
#                 r1 = (g["ms1_on"] - g["ms1_off"]) / g["ms1_off"]
#                 so = (g["ms0_off"] - g["ms1_off"]) / g["ms0_off"]
#                 sn = (g["ms0_on"] - g["ms1_on"]) / g["ms0_on"]
#                 tot_off = g["ms0_off"] + g["ms1_off"]
#                 tot_on = g["ms0_on"] + g["ms1_on"]

#                 store["resp_ms0"][cyc, pt] = r0
#                 store["resp_ms1"][cyc, pt] = r1
#                 store["delta_resp"][cyc, pt] = r1 - r0
#                 store["spin_off"][cyc, pt] = so
#                 store["spin_on"][cyc, pt] = sn
#                 store["delta_spin"][cyc, pt] = sn - so
#                 store["differential"][cyc, pt] = (r0 - r1) / 2.0
#                 store["common"][cyc, pt] = (r0 + r1) / 2.0
#                 store["brightness"][cyc, pt] = (tot_on - tot_off) / tot_off
#                 store["snr_per_rep"][cyc, pt] = float(
#                     np.nanmedian(d.get("snr_per_rep", np.nan)))
#                 store["bad_arms"][cyc, pt] = float(d.get("bad_arms", 0))
#                 lk = d.get("leakage_probe_v")
#                 if lk is not None:
#                     store["leakage_probe_v"][cyc, pt] = float(
#                         np.nanmean(np.asarray(lk, dtype=float)))

#                 print(f"  [{slot + 1}/{n_pts}] probe={probe:>9d} ns  "
#                       f"dC={(sn - so) * 100:+.4f} pp  "
#                       f"bad_arms={int(d.get('bad_arms', 0))}")

#             if do_plot:
#                 _update_fig(fig, axes, probes, store)

#             if do_save:
#                 try:
#                     dm.save_raw_data(
#                         _package(store, probes, order_log, timestamp,
#                                  wavelength_nm, nv_sig, num_reps, num_cycles,
#                                  cyc, uwave_ind, uwave_freq_ghz,
#                                  uwave_power_dbm, readout_ns, pol_ns, pre_ns,
#                                  post_ns, gap_ns, trig_trim_ns, frozen,
#                                  baseline_mode, time.time() - t0),
#                         out_path)
#                 except Exception:
#                     print("  [save] FAILED -- continuing")
#                     print(traceback.format_exc())

#             m, e, _ = _mean_ste_n(store["delta_spin"])
#             with np.errstate(invalid="ignore", divide="ignore"):
#                 sig = np.abs(m) / e
#             print(f"  cycle summary  dC at {probes.max()} ns: "
#                   f"{m[-1] * 100:+.4f} +/- {e[-1] * 100:.4f} pp "
#                   f"({sig[-1]:.1f} sigma)")

#     except KeyboardInterrupt:
#         print("\ninterrupted -- saving what we have")
#     except Exception:
#         print(traceback.format_exc())
#         raise

#     raw = _package(store, probes, order_log, timestamp, wavelength_nm, nv_sig,
#                    num_reps, num_cycles, num_cycles - 1, uwave_ind,
#                    uwave_freq_ghz, uwave_power_dbm, readout_ns, pol_ns, pre_ns,
#                    post_ns, gap_ns, trig_trim_ns, frozen, baseline_mode,
#                    time.time() - t0)
#     if do_save:
#         dm.save_raw_data(raw, out_path)
#         if fig is not None:
#             dm.save_figure(fig, out_path)
#         print(f"\nSaved to {out_path}")

#     fit_probe_sweep(raw)
#     return raw


# def _package(store, probes, order_log, timestamp, wavelength_nm, nv_sig,
#              num_reps, num_cycles, cyc_done, uwave_ind, uwave_freq_ghz,
#              uwave_power_dbm, readout_ns, pol_ns, pre_ns, post_ns, gap_ns,
#              trig_trim_ns, frozen, baseline_mode, elapsed_s):
#     out = {
#         "timestamp": timestamp,
#         "sweep_type": "probe_duration",
#         "wavelength_nm": float(wavelength_nm),
#         "probe_ns_list": np.asarray(probes).tolist(),
#         "nv_sig": nv_sig,
#         "num_reps": int(num_reps),
#         "num_cycles": int(num_cycles),
#         "cycles_completed": int(cyc_done + 1),
#         "cycle_order": np.asarray(order_log).tolist(),
#         "uwave_ind": int(uwave_ind),
#         "uwave_freq_ghz": uwave_freq_ghz,
#         "uwave_power_dbm": uwave_power_dbm,
#         "readout_ns": int(readout_ns),
#         "pol_ns": pol_ns,
#         "pre_ns": int(pre_ns), "post_ns": int(post_ns), "gap_ns": int(gap_ns),
#         "trig_trim_ns": int(trig_trim_ns),
#         "baseline_mode": baseline_mode,
#         "burst_window_bump": list(frozen["window_override"]["bump"]),
#         "burst_window_base": list(frozen["window_override"]["base"]),
#         "burst_window_pre": list(frozen["window_override"]["pre"]),
#         "pd_sign": int(frozen["pd_sign"]),
#         "windows_frozen": True,
#         "elapsed_s": float(elapsed_s),
#         "readout_units": "V",
#         "detector": "PD + DAQ6510",
#     }
#     for k, v in store.items():
#         out[f"{k}_per_cycle"] = np.asarray(v).tolist()
#         m, e, n = _mean_ste_n(v)
#         out[f"{k}_mean"] = np.asarray(m).tolist()
#         out[f"{k}_ste"] = np.asarray(e).tolist()
#         out[f"{k}_n"] = np.asarray(n).tolist()
#     return out


# # ----------------------------------------------------------------------
# # plotting
# # ----------------------------------------------------------------------
# def _build_fig(probes):
#     fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
#     axes[0].set_ylabel("spin contrast [%]")
#     axes[0].set_title("Ti:sapph probe-duration sweep")
#     axes[1].set_ylabel(r"$\Delta$C [pp]")
#     axes[2].set_ylabel(r"brightness $\Delta$T/T [$\times10^{-3}$]")
#     axes[2].set_xlabel("probe duration [us]")
#     # symlog, NOT log: a plain log axis silently DROPS probe_ns = 0, which is
#     # the null point and the most important measurement in the sweep.
#     pos = probes[probes > 0]
#     linthresh = float(pos.min()) / 1e3 if pos.size else 1.0
#     for ax in axes:
#         ax.grid(True, ls="--", alpha=0.4)
#         ax.set_xscale("symlog", linthresh=linthresh)
#     for ax in axes[1:]:
#         ax.axhline(0, color="k", ls=":", lw=0.8)
#     axes[0].axvline(0, color="#27ae60", ls="-", lw=1.2, alpha=0.6)
#     for ax in axes[1:]:
#         ax.axvline(0, color="#27ae60", ls="-", lw=1.2, alpha=0.6)
#     return fig, axes


# def _update_fig(fig, axes, probes, store):
#     x = probes / 1e3
#     for ax in axes:
#         for ln in list(ax.lines):
#             if ln.get_linestyle() != ":":
#                 ln.remove()
#         for coll in list(ax.collections):
#             coll.remove()
#     off_m, off_e, _ = _mean_ste_n(store["spin_off"])
#     on_m, on_e, _ = _mean_ste_n(store["spin_on"])
#     d_m, d_e, _ = _mean_ste_n(store["delta_spin"])
#     b_m, b_e, _ = _mean_ste_n(store["brightness"])
#     axes[0].errorbar(x, off_m * 100, yerr=off_e * 100, fmt="o--",
#                      color="0.5", mfc="white", capsize=3, label="Ti:sapph OFF")
#     axes[0].errorbar(x, on_m * 100, yerr=on_e * 100, fmt="o-",
#                      color="#c0392b", capsize=3, label="Ti:sapph ON")
#     if axes[0].get_legend() is None:
#         axes[0].legend(fontsize=8)
#     axes[1].errorbar(x, d_m * 100, yerr=d_e * 100, fmt="o-",
#                      color="#2980b9", capsize=3)
#     axes[2].errorbar(x, b_m * 1e3, yerr=b_e * 1e3, fmt="o-",
#                      color="#7f8c8d", capsize=3)
#     for ax in axes:
#         ax.relim()
#         ax.autoscale_view()
#     plt.pause(0.01)


# # ----------------------------------------------------------------------
# # analysis
# # ----------------------------------------------------------------------
# def fit_probe_sweep(raw_data, verbose=True):
#     """Fit C(t) = A exp(-t/T1) + C_inf to the OFF and ON contrast curves.

#     The number that matters is T1_on / T1_off. Also reports whether dC is
#     consistent with a constant, which is the "not a probe-interval effect"
#     hypothesis and the one worth ruling out first.
#     """
#     try:
#         from scipy.optimize import curve_fit
#     except ImportError:
#         print("scipy unavailable")
#         return None

#     t = np.asarray(raw_data["probe_ns_list"], dtype=float) * 1e-9
#     d = np.asarray(raw_data["delta_spin_mean"], dtype=float)
#     de = np.asarray(raw_data["delta_spin_ste"], dtype=float)

#     def model(tt, A, T1, C_inf):
#         return A * np.exp(-tt / T1) + C_inf

#     fits = {}
#     for lab in ("off", "on"):
#         y = np.asarray(raw_data[f"spin_{lab}_mean"], dtype=float)
#         ye = np.asarray(raw_data[f"spin_{lab}_ste"], dtype=float)
#         ok = np.isfinite(y) & np.isfinite(ye) & (ye > 0)
#         if ok.sum() < 4:
#             continue
#         try:
#             p, cov = curve_fit(model, t[ok], y[ok],
#                                p0=[float(np.ptp(y[ok])) or 1e-3, 1e-3,
#                                    float(np.min(y[ok]))],
#                                sigma=ye[ok], absolute_sigma=True, maxfev=40000)
#             fits[lab] = {"A": p[0], "T1": p[1], "C_inf": p[2],
#                          "T1_err": float(np.sqrt(cov[1, 1]))}
#         except Exception:
#             print(f"  fit failed: {lab}")

#     # is dC flat?
#     ok = np.isfinite(d) & np.isfinite(de) & (de > 0)
#     flat = None
#     if ok.sum() > 2:
#         w = 1.0 / de[ok] ** 2
#         const = float(np.sum(w * d[ok]) / np.sum(w))
#         chi2 = float(np.sum(w * (d[ok] - const) ** 2))
#         flat = {"const_pp": const * 100, "chi2": chi2, "dof": int(ok.sum() - 1)}

#     if verbose:
#         print("\n" + "=" * 68)
#         print(f"PROBE SWEEP FIT   lambda = {raw_data['wavelength_nm']:.2f} nm  "
#               f"cycles = {raw_data.get('cycles_completed')}")
#         print("=" * 68)
#         for lab in ("off", "on"):
#             if lab in fits:
#                 f = fits[lab]
#                 print(f"  Ti:sapph {lab.upper():3s}: T1 = {f['T1'] * 1e3:.3f} "
#                       f"+/- {f['T1_err'] * 1e3:.3f} ms   A = {f['A'] * 100:.3f} pp"
#                       f"   C_inf = {f['C_inf'] * 100:.3f} pp")
#         if "off" in fits and "on" in fits:
#             ratio = fits["on"]["T1"] / fits["off"]["T1"]
#             rerr = ratio * np.hypot(fits["on"]["T1_err"] / fits["on"]["T1"],
#                                     fits["off"]["T1_err"] / fits["off"]["T1"])
#             print(f"\n  T1(on)/T1(off) = {ratio:.4f} +/- {rerr:.4f}"
#                   f"   ({abs(ratio - 1) / rerr:.1f} sigma from unity)")
#         if flat:
#             print(f"\n  constant-dC hypothesis: dC = {flat['const_pp']:+.4f} pp, "
#                   f"chi2/dof = {flat['chi2'] / max(flat['dof'], 1):.2f}")
#             if flat["chi2"] / max(flat["dof"], 1) < 1.5:
#                 print("    -> dC is CONSISTENT WITH CONSTANT. The effect does "
#                       "not build up during the probe, so it is not a "
#                       "probe-interval mechanism. Check leakage and thermal "
#                       "before interpreting anything else.")
#             else:
#                 print("    -> dC varies with probe duration. Good: the effect "
#                       "accumulates during the dark interval.")
#         print("=" * 68 + "\n")

#     return {"fits": fits, "flat": flat}


# def null_test_options():
#     """Null tests, best first. (1) is in the sweep already."""
#     print("""
# 1. probe_ns = 0  -- IN THE SWEEP BY DEFAULT.
#    The AOM never opens, so there is no probe light and dC must be zero. This is
#    the strongest test and it costs one of the cheapest points in the sweep,
#    because block_ns is at its floor there. If dC is nonzero at probe_ns = 0 you
#    have AOM electrical pickup into the PD, a baseline/normalization error, or
#    gate-assignment rotation -- fix that before interpreting anything else.

# 2. TI:SAPPH SHUTTER CLOSED at a long probe.
#    Distinguishes optical from electrical: (1) leaves the AOM drive off entirely,
#    this leaves it switching with no light reaching the sample. If (1) passes and
#    this fails, the AOM is putting light on the sample when it should not.

# 3. MW OFF IN BOTH ARMS (block_use_mw = [False]*4).
#    Both arms prepared ms=0, so there is no spin contrast to modify and dC must
#    vanish. Tests that the effect is genuinely spin-dependent rather than a
#    two-arm normalization artifact. Needs a sequence edit.

# 4. FAR-DETUNED WAVELENGTH, same power.
#    Weak here: the response was FLAT over 800-917 nm, so "far detuned" may not be
#    far enough to be a null.
# """)


# if __name__ == "__main__":
#     p = build_probe_list_ns(1_000, 5_000_000, num_steps=10)
#     print("probe ns:", p.tolist())
#     print("probe us:", (p / 1e3).round(1).tolist())
#     print(f"est: {estimate_hours(p, 4096, 12):.2f} h")
#     print(f"  (probe=0 point costs "
#           f"{4 * BLOCK_FLOOR_NS * 1e-9 * 4096:.1f} s of acquisition)")
#     null_test_options()

























#### Jordan's version starts here below


# # -*- coding: utf-8 -*-
# """
# confocal_resonance_singlet_probe_sweep_pd

# Ti:sapph probe-duration sweep at a single wavelength, PD + DAQ6510 readout.

# Drives resonance_tisapph_singlet_scan_pd.py DIRECTLY. It shares the sequence
# file and the acquisition primitives with confocal_resonance_singlet_scan_pd,
# but it does not call that module's main().


# WHY THIS IS A SEPARATE ROUTINE INSTEAD OF A WRAPPER
# ---------------------------------------------------
# The previous version called main() once per probe point per cycle. With 11
# points and 12 cycles that is 132 complete wavelength scans, and every one of
# them:

#   * ran dm.get_file_path(__file__, ...) with __file__ bound to the SCAN
#     module, so the data landed in the scan routine's folder rather than this
#     one's;
#   * wrote its own per-run files, which is what filled per_run with 132+
#     unrecognisable single-point scans;
#   * re-opened every server, re-primed, re-derived arm sizing, re-set the
#     Ti:sapph and the signal generator, and re-printed a full scan banner --
#     per point.

# None of that is a bug in main(). main() is a wavelength scan and it saves like
# one. The bug was asking it to be a subroutine. So this file owns its own
# acquisition loop and writes exactly ONE data file, rewritten in place after
# each cycle so an interrupt still leaves usable data.


# WHAT IS MEASURED
# ----------------
# Inside a block the probe interval is a DARK WAIT between spin preparation and
# readout -- the Ti:sapph is on during it only for the ON gates. So sweeping
# probe_ns sweeps that wait, and:

#     spin_contrast_off(t)  decays with the INTRINSIC T1
#     spin_contrast_on(t)   decays with T1 under Ti:sapph illumination

# and the ratio T1(on)/T1(off) is the physics. delta_spin_contrast(t) is how
# much the Ti:sapph changed the contrast after waiting t.


# WINDOW FREEZING, AND WHY IT IS SOUND HERE
# ------------------------------------------
# From plan_timing():

#     burst_samples = pre_ns//SAMPLE_NS + ceil(readout_ns/SAMPLE_NS)
#                     + post_ns//SAMPLE_NS

# probe_ns does not appear. The burst is anchored to the trigger edge, which
# sits pre_ns before the readout, so every probe value produces an identically
# shaped burst. That makes ONE set of windows valid across the whole sweep,
# which matters because _prime()'s own docstring explains that re-deriving
# windows per point lets the window follow the signal and biases every ratio --
# tolerable when you only ask "is the response still there", fatal when the
# SHAPE of response-vs-probe is the measurement.

# This routine primes once, at the longest probe, then asserts on every
# subsequent load that burst_samples has not moved. If it ever does, the frozen
# windows would be silently wrong, so that is an error rather than a warning.


# THE REAL RISK: GATE SPACING, NOT PROBE LENGTH
# ----------------------------------------------
# gate_spacing_ns == block_ns == probe_ns + (everything else in a block). At the
# 1 ms default the probe is ~98% of the block, so "gate spacing is ~probe_ns" is
# true there. As the probe shrinks the block is floored by pol + two transients
# + the pi pulse + gap + readout + tail, and spacing bottoms out.

# confocal_resonance_singlet_scan_pd sets MIN_SAFE_GATE_SPACING_NS = 100_000,
# below which the DAQ trigger model may not re-arm between gates. Most short
# probe points sit below that. This routine therefore:

#   * computes gate spacing for EVERY point up front from the sequence's own
#     returned plan -- measured, not a hardcoded floor constant;
#   * runs a re-arm preflight at the SHORTEST probe before committing hours;
#   * counts discarded arms per point and refuses to average a point that lost
#     too many.

# probe_ns = 0 is legal and is the null point: the AOM never opens, so the
# Ti:sapph cannot do anything and delta_spin_contrast must be zero. It is also
# one of the cheapest points in the sweep. Keep it in.


# ONE DEGRADED DIAGNOSTIC AT SHORT PROBE
# ---------------------------------------
# The pre-window spans [readout_start - pre_ns, readout_start], of which the
# first (pre_ns - gap_ns) is meant to sit inside the probe. Once
# probe_ns < pre_ns - gap_ns it reaches back past the probe into the transient,
# so leakage_probe_v stops meaning "leakage during the probe" at those points.
# The CONTRAST is unaffected -- that comes from the bump and base windows -- and
# pre_ns is deliberately NOT shortened for short probes, because changing it
# would change burst_samples and break window freezing. Affected points are
# flagged in the printout and in the saved file.

# @author: rewritten from the wrapper version
# """

# import time
# import traceback

# import matplotlib.pyplot as plt
# import numpy as np

# import utils.kplotlib as kpl
# import utils.tool_belt as tb
# from utils import data_manager as dm
# from utils.constants import VirtualLaserKey

# # Primitives only -- deliberately NOT main(). The leading-underscore names are
# # private to the scan module; they are imported here because this routine is a
# # sibling that shares its acquisition stack, and duplicating them would be far
# # worse than coupling to them.
# from majorroutines.confocal.confocal_resonance_singlet_scan_pd import (
#     ALT_FIXED_A,
#     ALT_FIXED_B,
#     ALT_PER_REP,
#     CANON_LABELS,
#     GATE_LABELS,
#     N_GATES,
#     OFF_GATES,
#     ON_GATES,
#     PATTERN_LABELS,
#     SAMPLE_NS,
#     SEQ_NAME,
#     _arm_sizing,
#     _compute_all_metrics,
#     _describe_windows,
#     _get_pulse_duration_ns,
#     _nanmean_ste,
#     _prime,
#     acquire_point,
#     build_seq_args,
#     get_digitizer,
#     plan_from_seq_ret,
# )

# # Mirrors the scan module's constant. Below this the DAQ trigger model may not
# # return to WAIT between gates.
# MIN_SAFE_GATE_SPACING_NS = 100_000

# # A point that lost more than this fraction of its arms is not averaged -- a
# # partially-dropped point is biased, not merely noisy, because the arms that
# # survive are the ones that happened to re-arm in time.
# MAX_BAD_ARM_FRACTION = 0.25

# # Metrics derived per cycle from that cycle's four gate levels.
# METRIC_KEYS = (
#     "ms0_response", "ms1_response", "delta_response",
#     "spin_contrast_off", "spin_contrast_on", "delta_spin_contrast",
# )
# EXTRA_KEYS = (
#     "differential", "common", "brightness", "snr_per_rep",
#     "bad_arms", "n_reps_used",
#     "leakage_probe_v", "leakage_gap_v", "leakage_tail_v",
# )


# # ======================================================================
# # PROBE LIST
# # ======================================================================


# def build_probe_list_ns(probe_ns_list=None, probe_min_ns=1_000,
#                         probe_max_ns=5_000_000, num_steps=10,
#                         log_spacing=True, include_zero=True, extra=()):
#     """The probe durations to sweep, on the pulse streamer's 8 ns grid.

#     Pass probe_ns_list explicitly once T1 is roughly known, so points land
#     where the hypotheses actually differ rather than spread evenly over
#     decades. Otherwise a log-spaced list is built, which is the right default
#     for a decay you have not measured yet.

#     include_zero prepends the null point. Keep it: it costs the least of any
#     point in the sweep and it is the measurement that tells you whether the
#     whole effect is real.
#     """
#     if probe_ns_list is not None:
#         p = np.asarray(probe_ns_list, dtype=float).ravel()
#     elif log_spacing:
#         p = np.logspace(np.log10(float(probe_min_ns)),
#                         np.log10(float(probe_max_ns)), int(num_steps))
#     else:
#         p = np.linspace(float(probe_min_ns), float(probe_max_ns),
#                         int(num_steps))
#     if extra:
#         p = np.concatenate([p, np.asarray(extra, dtype=float).ravel()])

#     p = np.rint(p).astype(np.int64)
#     p = (p // 8) * 8                       # pulse streamer 8 ns grid
#     p = p[p > 0]
#     if include_zero:
#         p = np.concatenate([np.array([0], dtype=np.int64), p])
#     return np.unique(p)


# # ======================================================================
# # SETUP -- one stream_load per probe, up front
# # ======================================================================


# def survey_probe_points(pulsegen_server, probes_ns, seq_arg_builder):
#     """Load the sequence at every probe value and collect the real plans.

#     Done BEFORE any data is taken so the whole sweep can be costed and
#     sanity-checked in one printout. It also removes the need for a hardcoded
#     block-floor constant: the floor is simply block_ns at the shortest probe,
#     read back from the sequence rather than guessed.
#     """
#     plans = []
#     for probe in probes_ns:
#         args = seq_arg_builder(int(probe))
#         ret = pulsegen_server.stream_load(SEQ_NAME, tb.encode_seq_args(args))
#         plan = plan_from_seq_ret(ret)
#         if plan is None:
#             raise RuntimeError(f"{SEQ_NAME} returned no timing breakdown "
#                                f"at probe_ns={probe}")
#         plans.append(plan)
#     return plans


# def _check_plans_consistent(plans, probes_ns):
#     """Every plan must agree on burst geometry, or freezing is invalid."""
#     ref = plans[0]
#     for probe, plan in zip(probes_ns, plans):
#         for key in ("burst_samples", "pre_ns", "post_ns", "gap_ns",
#                     "readout_ns", "n_blocks", "alt_mode",
#                     "trig_guard_samples", "probe_window_samples"):
#             if int(plan[key]) != int(ref[key]):
#                 raise RuntimeError(
#                     f"{key} changed with probe_ns ({ref[key]} at "
#                     f"probe={probes_ns[0]} vs {plan[key]} at probe={probe}). "
#                     f"Frozen windows would be wrong for part of the sweep. "
#                     f"This routine's core assumption is that burst geometry "
#                     f"is independent of probe_ns -- if the sequence changed, "
#                     f"re-check plan_timing() before running.")


# def _report_points(probes_ns, plans, num_reps, num_cycles, rpp):
#     """The table worth reading before committing hours to a sweep."""
#     block0 = int(plans[0]["block_ns"]) - int(probes_ns[0])
#     pre_ns = int(plans[0]["pre_ns"])
#     gap_ns = int(plans[0]["gap_ns"])
#     probe_win_ns = pre_ns - gap_ns

#     print(f"\nblock floor (everything except the probe) = {block0} ns "
#           f"= {block0 * 1e-3:.1f} us  [measured from the sequence, not assumed]")
#     print(f"gate spacing cannot go below that however short the probe is.\n")
#     print(f"{'probe_ns':>10} {'probe_us':>9} {'spacing_us':>11} "
#           f"{'period_ms':>10} {'point_s':>8}  flags")
#     print("-" * 68)

#     point_s = []
#     risky = []
#     degraded = []
#     for probe, plan in zip(probes_ns, plans):
#         spacing = int(plan["gate_spacing_ns"])
#         period = int(plan["period_ns"])
#         t = (int(num_reps) / rpp) * period * 1e-9
#         point_s.append(t)
#         flags = []
#         if spacing < MIN_SAFE_GATE_SPACING_NS:
#             flags.append("RE-ARM?")
#             risky.append(int(probe))
#         if 0 < int(probe) < probe_win_ns:
#             flags.append("leak-diag")
#             degraded.append(int(probe))
#         if int(probe) == 0:
#             flags.append("null point")
#         print(f"{int(probe):>10} {probe * 1e-3:>9.2f} {spacing * 1e-3:>11.2f} "
#               f"{period * 1e-6:>10.4f} {t:>8.2f}  {' '.join(flags)}")

#     total_s = float(np.sum(point_s)) * int(num_cycles)
#     print("-" * 68)
#     print(f"{len(probes_ns)} points x {num_cycles} cycles x {num_reps} reps "
#           f"= {total_s / 3600:.2f} h of acquisition "
#           f"(plus transfer and overhead)")

#     if risky:
#         print(f"\n*** {len(risky)} point(s) have gate spacing below the "
#               f"{MIN_SAFE_GATE_SPACING_NS * 1e-3:.0f} us the scan module "
#               f"considers safe: {risky}")
#         print(f"    The re-arm preflight below tests the shortest of them. If "
#               f"it fails, drop those points or move to the free-running + "
#               f"fold scheme in spin_contrast_simple_pd.py.")
#     if degraded:
#         print(f"\nNOTE: at {degraded} the pre-window reaches back past the "
#               f"{probe_win_ns} ns probe window into the transient, so "
#               f"leakage_probe_v is not a probe-leakage number there. Contrast "
#               f"is unaffected.")
#     return point_s, risky, degraded


# def check_rearm(dig, pulsegen_server, plan, seq_args_string, num_reps=64,
#                 verbose=True):
#     """Does the trigger model keep up at this gate spacing?

#     Run at the SHORTEST probe before committing to the sweep. A short capture
#     is enough: if edges are being dropped, they are dropped immediately.
#     Cheap insurance against discovering it six hours in.
#     """
#     burst = int(plan["burst_samples"])
#     n_blocks = int(plan["n_blocks"])
#     rpp = int(plan["reps_per_period"])
#     n_periods = max(1, int(num_reps) // rpp)
#     expected = n_blocks * n_periods

#     pulsegen_server.stream_load(SEQ_NAME, seq_args_string)
#     dig.timeout_s = float(max(10.0, 4.0 * n_periods * plan["period_ns"] * 1e-9))
#     dig.arm(num_triggers=expected, samples_per_trigger=burst)
#     pulsegen_server.stream_start(int(n_periods))
#     traces = dig.read_traces()

#     got = 0 if traces is None else int(traces.shape[0])
#     ok = (got == expected)
#     if verbose:
#         print(f"\nre-arm preflight at gate spacing "
#               f"{plan['gate_spacing_ns'] * 1e-3:.1f} us "
#               f"(probe_ns={plan['probe_ns']}):")
#         print(f"  expected {expected} bursts, got {got}  -> "
#               f"{'OK' if ok else 'EDGES DROPPED'}")
#         if not ok:
#             print(f"  The trigger model cannot return to WAIT within "
#                   f"{plan['gate_spacing_ns'] * 1e-3:.1f} us. Every point at or "
#                   f"below this spacing will lose arms. Raise the shortest "
#                   f"probe, or switch to free-running + fold.")
#     return ok, got, expected


# # ======================================================================
# # ONE POINT
# # ======================================================================


# def _levels_from_result(res):
#     """acquire_point result -> four canonical gate levels plus diagnostics.

#     res["vals"] is already in CANON_LABELS order; acquire_point permutes each
#     repetition by its own Ti:sapph pattern, so nothing here needs to know the
#     wiring.
#     """
#     v = res["vals"]
#     means = np.nanmean(v, axis=0)
#     out = {CANON_LABELS[i]: float(means[i]) for i in range(N_GATES)}

#     # Paired per-repetition differencing: all four gates of one repetition sit
#     # inside the same block, so common-mode drift cancels here rather than
#     # averaging in.
#     with np.errstate(divide="ignore", invalid="ignore"):
#         d0 = (v[:, 1] - v[:, 0]) / v[:, 0]
#         d1 = (v[:, 3] - v[:, 2]) / v[:, 2]
#     raw_d0 = v[:, 1] - v[:, 0]
#     snr = np.nan
#     if raw_d0.size > 1 and np.nanstd(raw_d0, ddof=1) > 0:
#         snr = float(np.nanmean(raw_d0) / np.nanstd(raw_d0, ddof=1))

#     pre_lv = np.nanmean(res["pre"], axis=0)
#     base_lv = np.nanmean(res["base"], axis=0)
#     gap_lv = np.nanmean(res["gap"], axis=0)

#     out.update({
#         "n_reps_used": int(v.shape[0]),
#         "snr_per_rep": snr,
#         "paired_delta": float(np.nanmean(d1 - d0)),
#         "leakage_probe_v": float(np.mean(pre_lv[ON_GATES])
#                                  - np.mean(pre_lv[OFF_GATES])),
#         "leakage_gap_v": float(np.mean(gap_lv[ON_GATES])
#                                - np.mean(gap_lv[OFF_GATES])),
#         "leakage_tail_v": float(np.mean(base_lv[ON_GATES])
#                                 - np.mean(base_lv[OFF_GATES])),
#         "gate_std": np.nanstd(v, axis=0, ddof=1) if v.shape[0] > 1
#         else np.zeros(N_GATES),
#         "burst_avg": res["burst_avg"],
#         "pattern_levels": _pattern_levels(res, v),
#     })
#     return out


# def _pattern_levels(res, v):
#     """Gate levels split by Ti:sapph pattern -- the point of alternating.

#     resp(A) = true + leakage + drift,  resp(B) = true + leakage - drift
#     so the half-difference IS the drift. Kept per point so a probe-dependent
#     trend can be checked against it.
#     """
#     pat = res.get("pattern")
#     out = np.full((len(PATTERN_LABELS), N_GATES), np.nan)
#     if pat is None:
#         return out
#     pat = np.asarray(pat)
#     for g in range(len(PATTERN_LABELS)):
#         sel = pat == g
#         if sel.any():
#             out[g] = np.nanmean(v[sel], axis=0)
#     return out


# def _metrics_from_levels(lv):
#     m = _compute_all_metrics(lv["ms0_off"], lv["ms0_on"],
#                              lv["ms1_off"], lv["ms1_on"])
#     r0 = float(m["ms0_response"])
#     r1 = float(m["ms1_response"])
#     tot_off = lv["ms0_off"] + lv["ms1_off"]
#     tot_on = lv["ms0_on"] + lv["ms1_on"]
#     out = {k: float(m[k]) for k in METRIC_KEYS}
#     out["differential"] = 0.5 * (r0 - r1)
#     out["common"] = 0.5 * (r0 + r1)
#     out["brightness"] = ((tot_on - tot_off) / tot_off
#                          if tot_off else np.nan)
#     return out


# # ======================================================================
# # THE SWEEP
# # ======================================================================


# def main(
#     nv_sig,
#     wavelength_nm,
#     probe_list_ns=None,
#     num_reps=4096,
#     num_cycles=12,
#     uwave_ind=0,
#     uwave_freq_ghz=None,
#     uwave_power_dbm=None,
#     readout_ns=1000,
#     pol_ns=None,
#     pre_ns=5000,
#     post_ns=10000,
#     gap_ns=1000,
#     trig_trim_ns=0,
#     alt_mode=ALT_PER_REP,
#     # ---- PD / DAQ ----
#     vrange=1.0,
#     srate=1_000_000,
#     offset_v=0.0,
#     pd_sign=None,
#     digitizer=None,
#     reps_per_arm=None,
#     max_samples_per_arm=12_000,
#     baseline_mode="tail",
#     window_override=None,
#     prime_reps=64,
#     check_edges="first",
#     # ---- run control ----
#     settle_s=0.0,
#     skip_unsafe_spacing=False,
#     do_rearm_check=True,
#     do_plot=True,
#     do_save=True,
#     do_fit=True,
# ):
#     """Interleaved, window-frozen Ti:sapph probe-duration sweep.

#     num_cycles is the statistics knob, not num_reps. Each cycle visits every
#     probe point once in a fresh random order, so slow drift lands on the probe
#     axis as noise rather than as a trend. Error bars come from scatter ACROSS
#     cycles, which is the noise that actually limits this apparatus -- in the
#     wavelength scans run-to-run scatter exceeded shot noise by a large factor,
#     so within-point error bars alone understate the spread.

#     Args:
#         wavelength_nm: fixed for the whole sweep. Run at the wavelength where
#             the wavelength scan showed the largest delta_response.
#         probe_list_ns: from build_probe_list_ns(). Include 0, the null point.
#         num_reps: repetitions per probe point per cycle.
#         num_cycles: how many interleaved passes. Below ~6 the cycle-to-cycle
#             error bars are themselves poorly determined.
#         skip_unsafe_spacing: drop points whose gate spacing is below
#             MIN_SAFE_GATE_SPACING_NS instead of measuring them. Off by
#             default, because the preflight tests whether they actually fail
#             rather than assuming it.
#         settle_s: the Ti:sapph does not move during this sweep, so there is
#             nothing to settle. Default 0.

#     Returns the same dict that is saved.
#     """
#     tb.reset_cfm()
#     kpl.init_kplotlib()

#     # -------------------- servers --------------------
#     pulsegen_server = tb.get_server_pulse_streamer()
#     dig = digitizer or get_digitizer(vrange=vrange, srate=srate,
#                                      offset_v=offset_v)
#     tisapph = tb.get_server_tisapph()
#     sig_gen = tb.get_server_sig_gen(int(uwave_ind))
#     vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))

#     if uwave_freq_ghz is None:
#         uwave_freq_ghz = float(vsg["frequency"])
#     if uwave_power_dbm is None:
#         uwave_power_dbm = float(vsg["uwave_power"])

#     readout_vkey = VirtualLaserKey.SPIN_READOUT
#     spin_pol_vkey = VirtualLaserKey.SPIN_POL
#     if pol_ns is None:
#         pol_ns = _get_pulse_duration_ns(
#             nv_sig, spin_pol_vkey,
#             tb.get_virtual_laser_dict(spin_pol_vkey)["duration"])
#     pol_ns, readout_ns = int(pol_ns), int(readout_ns)

#     def seq_args_for(probe_ns):
#         return build_seq_args(pol_ns, int(probe_ns), readout_ns, uwave_ind,
#                               spin_pol_vkey, readout_vkey, pre_ns, post_ns,
#                               trig_trim_ns=trig_trim_ns, gap_ns=gap_ns,
#                               alt_mode=alt_mode)

#     # -------------------- probe points --------------------
#     if probe_list_ns is None:
#         probe_list_ns = build_probe_list_ns()
#     probes = np.asarray(probe_list_ns, dtype=np.int64).ravel()
#     probes = np.unique(probes)
#     if probes.size == 0:
#         raise ValueError("probe_list_ns is empty")

#     print("=" * 68)
#     print(f"Ti:sapph PROBE-DURATION SWEEP at {wavelength_nm:.3f} nm")
#     print("=" * 68)
#     print(f"seq file  = {SEQ_NAME}")
#     print(f"freq      = {uwave_freq_ghz} GHz   power = {uwave_power_dbm} dBm")
#     print(f"pol       = {pol_ns} ns   read = {readout_ns} ns   "
#           f"gap = {gap_ns} ns")

#     plans = survey_probe_points(pulsegen_server, probes, seq_args_for)
#     _check_plans_consistent(plans, probes)

#     ref_plan = plans[0]
#     burst = int(ref_plan["burst_samples"])
#     rpp = int(ref_plan["reps_per_period"])
#     if int(num_reps) % rpp:
#         num_reps = max(rpp, (int(num_reps) // rpp) * rpp)
#         print(f"num_reps rounded to {num_reps} so each Ti:sapph pattern gets "
#               f"the same count ({rpp} repetitions per streamer period)")

#     # Same burst at every point, so arm sizing is computed ONCE and is
#     # identical across the sweep -- one less thing that can differ between
#     # points being compared.
#     reps_per_arm, samples_per_arm = _arm_sizing(
#         num_reps, burst, reps_per_arm, max_samples_per_arm, rpp)
#     arms_per_point = int(np.ceil(int(num_reps) / reps_per_arm))
#     print(f"burst     = {burst} samples/gate, {N_GATES * burst} samples/rep "
#           f"(identical at every probe -- this is what lets windows freeze)")
#     print(f"arms      = {reps_per_arm} reps/arm ({samples_per_arm} samples), "
#           f"{arms_per_point} arm(s)/point")

#     point_s, risky, degraded = _report_points(
#         probes, plans, num_reps, num_cycles, rpp)

#     if skip_unsafe_spacing and risky:
#         keep = np.array([int(p["gate_spacing_ns"]) >= MIN_SAFE_GATE_SPACING_NS
#                          for p in plans])
#         print(f"\nskip_unsafe_spacing=True -> dropping {int((~keep).sum())} "
#               f"point(s)")
#         probes = probes[keep]
#         plans = [p for p, k in zip(plans, keep) if k]
#         if probes.size == 0:
#             raise RuntimeError("every probe point was below the safe gate "
#                                "spacing; nothing left to measure")

#     n_pts = int(probes.size)
#     plan_by_probe = {int(p): pl for p, pl in zip(probes, plans)}
#     args_by_probe = {int(p): tb.encode_seq_args(seq_args_for(int(p)))
#                      for p in probes}
#     probe_window_ns = int(ref_plan["pre_ns"]) - int(ref_plan["gap_ns"])
#     degraded_mask = np.array([0 < int(p) < probe_window_ns for p in probes])

#     # -------------------- microwaves, Ti:sapph --------------------
#     tisapph.set_wavelength_nm(float(wavelength_nm))
#     sig_gen.set_amp(float(uwave_power_dbm))
#     sig_gen.set_freq(float(uwave_freq_ghz))
#     sig_gen.uwave_on()

#     # -------------------- preflight + priming --------------------
#     order_by_probe = np.argsort(probes)
#     shortest = int(probes[order_by_probe[0]])
#     longest = int(probes[order_by_probe[-1]])
#     rearm_ok = None

#     try:
#         if do_rearm_check:
#             rearm_ok, _, _ = check_rearm(
#                 dig, pulsegen_server, plan_by_probe[shortest],
#                 args_by_probe[shortest])
#             if not rearm_ok:
#                 print("  continuing anyway -- per-point bad-arm counts will "
#                       "show exactly which points are affected, and points "
#                       "that lose too many are not averaged.")

#         # Prime at the LONGEST probe: the trigger model has the most slack
#         # there, so a priming failure means something is genuinely wrong
#         # rather than that the short end is out of reach.
#         print(f"\npriming windows at probe_ns = {longest} "
#               f"({longest * 1e-6:.4f} ms)")
#         pulsegen_server.stream_load(SEQ_NAME, args_by_probe[longest])
#         pd_sign, windows, _burst0 = _prime(
#             dig, pulsegen_server, plan_by_probe[longest], pd_sign, prime_reps,
#             baseline_mode, window_override)
#         print(f"  {_describe_windows(windows, plan_by_probe[longest])}")
#         for w in windows.get("warnings", []):
#             print(f"  WARNING: {w}")
#         print(f"  pd_sign = {pd_sign:+d}   windows FROZEN for the whole sweep")
#     except Exception:
#         try:
#             sig_gen.uwave_off()
#         except Exception:
#             pass
#         tb.reset_cfm()
#         raise

#     # Timestamps double every transfer and are only needed to verify gate
#     # phase, which cannot change mid-sweep. On for the first point, then off.
#     _rel_capable = hasattr(dig, "want_rel")
#     if _rel_capable:
#         dig.want_rel = (check_edges is not False)

#     # -------------------- storage --------------------
#     shape = (int(num_cycles), n_pts)
#     gates = {k: np.full(shape, np.nan) for k in CANON_LABELS}
#     metrics = {k: np.full(shape, np.nan) for k in METRIC_KEYS}
#     extras = {k: np.full(shape, np.nan) for k in EXTRA_KEYS}
#     paired_delta = np.full(shape, np.nan)
#     gate_std = np.full(shape + (N_GATES,), np.nan)
#     pattern_levels = np.full(
#         (int(num_cycles), n_pts, len(PATTERN_LABELS), N_GATES), np.nan)
#     burst_shapes = np.full((n_pts, N_GATES, burst), np.nan)
#     burst_n = np.zeros(n_pts, dtype=int)
#     order_log = np.full(shape, -1, dtype=int)

#     timestamp = dm.get_time_stamp()
#     nv_name = getattr(nv_sig, "name", "nv")
#     # __file__ is THIS module, so the data lands in this routine's folder.
#     out_path = dm.get_file_path(__file__, timestamp, f"{nv_name}-probesweep")

#     # Every other routine in the control panel saves unconditionally, so a
#     # silent no-save is a real way to lose a long run. Say so before the run
#     # starts and again at the end -- twice, so it cannot be missed once.
#     if do_save:
#         print(f"\nsaving to  {out_path}")
#         print("           (one file, rewritten after every cycle)")
#     else:
#         print("\n" + "*" * 68)
#         print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")
#         print("*** Fine for a smoke test. If this is a real run, stop now. ***")
#         print("*" * 68)

#     fig = axes = None
#     if do_plot:
#         fig, axes = _build_figure(probes, wavelength_nm)

#     def _snapshot(elapsed_s, cycles_done):
#         return _package(
#             probes=probes, plans=plans, gates=gates, metrics=metrics,
#             extras=extras, paired_delta=paired_delta, gate_std=gate_std,
#             pattern_levels=pattern_levels, burst_shapes=burst_shapes,
#             order_log=order_log, degraded_mask=degraded_mask,
#             timestamp=timestamp, wavelength_nm=wavelength_nm, nv_sig=nv_sig,
#             num_reps=num_reps, num_cycles=num_cycles,
#             cycles_completed=cycles_done, uwave_ind=uwave_ind,
#             uwave_freq_ghz=uwave_freq_ghz, uwave_power_dbm=uwave_power_dbm,
#             pol_ns=pol_ns, readout_ns=readout_ns, pre_ns=pre_ns,
#             post_ns=post_ns, gap_ns=gap_ns, trig_trim_ns=trig_trim_ns,
#             alt_mode=alt_mode, windows=windows, pd_sign=pd_sign,
#             baseline_mode=baseline_mode, reps_per_arm=reps_per_arm,
#             rearm_ok=rearm_ok, elapsed_s=elapsed_s)

#     # -------------------- the sweep --------------------
#     tb.init_safe_stop()
#     t0 = time.time()
#     cycles_done = 0
#     first_point_done = False

#     try:
#         for cyc in range(int(num_cycles)):
#             if tb.safe_stop():
#                 print("\n[STOPPED] user interrupt")
#                 break
#             order = np.random.permutation(n_pts)
#             order_log[cyc] = order
#             print(f"\n===== cycle {cyc + 1}/{num_cycles} =====")

#             for slot, pt in enumerate(order):
#                 if tb.safe_stop():
#                     break
#                 probe = int(probes[pt])
#                 plan = plan_by_probe[probe]

#                 pulsegen_server.stream_load(SEQ_NAME, args_by_probe[probe])
#                 if settle_s:
#                     time.sleep(settle_s)

#                 res = acquire_point(dig, pulsegen_server, plan, num_reps,
#                                     reps_per_arm, pd_sign, windows,
#                                     baseline_mode)
#                 if res is None:
#                     print(f"  [{slot + 1}/{n_pts}] probe={probe:>9d} ns  "
#                           f"NO USABLE DATA -- every arm discarded")
#                     extras["bad_arms"][cyc, pt] = arms_per_point
#                     continue
#                 for msg in res["messages"]:
#                     print(f"    {msg}")

#                 n_bad = int(res["n_bad_arms"])
#                 lv = _levels_from_result(res)
#                 extras["bad_arms"][cyc, pt] = n_bad

#                 if n_bad > MAX_BAD_ARM_FRACTION * arms_per_point:
#                     # Biased, not just noisy: the arms that survived are the
#                     # ones that happened to re-arm in time.
#                     print(f"  [{slot + 1}/{n_pts}] probe={probe:>9d} ns  "
#                           f"DISCARDED -- {n_bad}/{arms_per_point} arms bad "
#                           f"(spacing {plan['gate_spacing_ns'] * 1e-3:.1f} us)")
#                     continue

#                 for i, k in enumerate(CANON_LABELS):
#                     gates[k][cyc, pt] = lv[k]
#                 m = _metrics_from_levels(lv)
#                 for k in METRIC_KEYS:
#                     metrics[k][cyc, pt] = m[k]
#                 for k in ("differential", "common", "brightness"):
#                     extras[k][cyc, pt] = m[k]
#                 for k in ("snr_per_rep", "n_reps_used", "leakage_probe_v",
#                           "leakage_gap_v", "leakage_tail_v"):
#                     extras[k][cyc, pt] = lv[k]
#                 paired_delta[cyc, pt] = lv["paired_delta"]
#                 gate_std[cyc, pt] = lv["gate_std"]
#                 pattern_levels[cyc, pt] = lv["pattern_levels"]

#                 # Running mean burst shape per probe point, for re-windowing
#                 # offline and for confirming the frozen windows still sit on
#                 # the response at every probe.
#                 if burst_n[pt] == 0:
#                     burst_shapes[pt] = lv["burst_avg"]
#                 else:
#                     burst_shapes[pt] = (
#                         (burst_shapes[pt] * burst_n[pt] + lv["burst_avg"])
#                         / (burst_n[pt] + 1))
#                 burst_n[pt] += 1

#                 if (not first_point_done) and _rel_capable \
#                         and check_edges == "first":
#                     dig.want_rel = False
#                     first_point_done = True

#                 print(f"  [{slot + 1}/{n_pts}] probe={probe:>9d} ns  "
#                       f"dC={m['delta_spin_contrast'] * 100:+.4f} pp  "
#                       f"dResp={m['delta_response']:+.4e}  "
#                       f"SNR/rep={lv['snr_per_rep']:.4f}  "
#                       f"bad={n_bad}")

#             cycles_done = cyc + 1
#             if do_plot:
#                 _update_figure(axes, probes, gates, metrics, extras)
#             if do_save:
#                 try:
#                     dm.save_raw_data(_snapshot(time.time() - t0, cycles_done),
#                                      out_path)
#                     if cycles_done == 1:
#                         # Confirm once that checkpointing works, so a crash on
#                         # cycle 9 is known to have left 8 cycles on disk.
#                         print(f"  [checkpoint written] {out_path}")
#                 except Exception:
#                     print("  [save] failed this cycle -- continuing")
#                     print(traceback.format_exc())
#             _cycle_summary(probes, metrics, cycles_done)

#     except KeyboardInterrupt:
#         print("\ninterrupted -- saving what we have")
#     finally:
#         try:
#             sig_gen.uwave_off()
#         except Exception:
#             pass
#         if _rel_capable:
#             dig.want_rel = True
#         tb.reset_cfm()
#         tb.reset_safe_stop()

#     raw = _snapshot(time.time() - t0, cycles_done)
#     if do_save:
#         dm.save_raw_data(raw, out_path)
#         if fig is not None:
#             dm.save_figure(fig, out_path)
#         print(f"\nSaved to {out_path}")
#     else:
#         print("\n" + "*" * 68)
#         print("*** NOT SAVED -- do_save=False. The returned dict is the only ***")
#         print("*** copy of this run. Assign it to a variable or it is gone.  ***")
#         print("*" * 68)

#     if do_fit:
#         try:
#             fit_probe_sweep(raw)
#         except Exception:
#             print(traceback.format_exc())

#     return raw


# # Back-compat with the wrapper version's entry point.
# sweep_probe_ns = main


# def _cycle_summary(probes, metrics, cycles_done):
#     m, e = _nanmean_ste(metrics["delta_spin_contrast"])
#     m = np.asarray(m, dtype=float)
#     e = np.asarray(e, dtype=float)
#     with np.errstate(invalid="ignore", divide="ignore"):
#         sig = np.abs(m) / e
#     best = int(np.nanargmax(np.where(np.isfinite(sig), sig, -np.inf))) \
#         if np.any(np.isfinite(sig)) else None
#     print(f"  --- after {cycles_done} cycle(s) ---")
#     if 0 in probes:
#         z = int(np.flatnonzero(probes == 0)[0])
#         if np.isfinite(m[z]):
#             print(f"    NULL (probe=0): dC = {m[z] * 100:+.4f} +/- "
#                   f"{e[z] * 100:.4f} pp  ({sig[z]:.1f} sigma from zero)"
#                   + ("   <-- should be consistent with 0"
#                      if sig[z] > 3 else ""))
#     if best is not None and np.isfinite(sig[best]):
#         print(f"    strongest: probe={int(probes[best])} ns, dC = "
#               f"{m[best] * 100:+.4f} +/- {e[best] * 100:.4f} pp "
#               f"({sig[best]:.1f} sigma)")


# # ======================================================================
# # PACKAGING
# # ======================================================================


# def _package(probes, plans, gates, metrics, extras, paired_delta, gate_std,
#              pattern_levels, burst_shapes, order_log, degraded_mask,
#              timestamp, wavelength_nm, nv_sig, num_reps, num_cycles,
#              cycles_completed, uwave_ind, uwave_freq_ghz, uwave_power_dbm,
#              pol_ns, readout_ns, pre_ns, post_ns, gap_ns, trig_trim_ns,
#              alt_mode, windows, pd_sign, baseline_mode, reps_per_arm,
#              rearm_ok, elapsed_s):
#     """One flat dict. One file. Everything needed to re-analyse offline."""
#     out = {
#         "timestamp": timestamp,
#         "sweep_type": "probe_duration",
#         "routine": "confocal_resonance_singlet_probe_sweep_pd",
#         "seq_file": SEQ_NAME,
#         "nv_sig": nv_sig,
#         "wavelength_nm": float(wavelength_nm),
#         "probe_ns_list": np.asarray(probes).tolist(),
#         "num_reps": int(num_reps),
#         "num_cycles": int(num_cycles),
#         "cycles_completed": int(cycles_completed),
#         "cycle_order": np.asarray(order_log).tolist(),
#         "uwave_ind": int(uwave_ind),
#         "uwave_freq_ghz": float(uwave_freq_ghz),
#         "uwave_power_dbm": float(uwave_power_dbm),
#         "pol_ns": int(pol_ns),
#         "readout_ns": int(readout_ns),
#         "pre_ns": int(pre_ns),
#         "post_ns": int(post_ns),
#         "gap_ns": int(gap_ns),
#         "trig_trim_ns": int(trig_trim_ns),
#         "alt_mode": int(alt_mode),
#         "baseline_mode": str(baseline_mode),
#         "reps_per_arm": int(reps_per_arm),
#         "rearm_preflight_ok": rearm_ok,
#         "elapsed_s": float(elapsed_s),
#         # ---- frozen analysis geometry ----
#         "windows_frozen": True,
#         "burst_window_bump": list(windows["bump"]),
#         "burst_window_base": list(windows["base"]),
#         "burst_window_pre": list(windows["pre"]),
#         "burst_window_gap": list(windows.get("gap", (0, 0))),
#         "pd_sign": int(pd_sign),
#         # ---- per-probe timing, straight from the sequence ----
#         "period_ns": [int(p["period_ns"]) for p in plans],
#         "block_ns": [int(p["block_ns"]) for p in plans],
#         "gate_spacing_ns": [int(p["gate_spacing_ns"]) for p in plans],
#         "burst_samples": int(plans[0]["burst_samples"]),
#         "leak_diag_degraded": np.asarray(degraded_mask).tolist(),
#         # ---- shapes ----
#         "burst_shapes": np.asarray(burst_shapes).tolist(),
#         "gate_labels": list(CANON_LABELS),
#         "pattern_levels": np.asarray(pattern_levels).tolist(),
#         "gate_std": np.asarray(gate_std).tolist(),
#         "paired_delta_per_cycle": np.asarray(paired_delta).tolist(),
#         "readout_units": "volts_above_baseline",
#         "detector": "photodiode + Keithley DAQ6510 digitize",
#     }

#     def _add(name, arr):
#         arr = np.asarray(arr, dtype=float)
#         mean, ste = _nanmean_ste(arr)
#         out[f"{name}_per_cycle"] = arr.tolist()
#         out[f"{name}_mean"] = np.asarray(mean, dtype=float).tolist()
#         out[f"{name}_ste"] = np.asarray(ste, dtype=float).tolist()
#         out[f"{name}_n"] = np.sum(np.isfinite(arr), axis=0).tolist()

#     for k, v in gates.items():
#         _add(k, v)
#     for k, v in metrics.items():
#         _add(k, v)
#     for k, v in extras.items():
#         _add(k, v)
#     return out


# # ======================================================================
# # FIGURE
# # ======================================================================


# def _symlog_threshold(probes):
#     pos = np.asarray(probes)[np.asarray(probes) > 0]
#     return (float(pos.min()) / 1e3) if pos.size else 1.0


# def _build_figure(probes, wavelength_nm):
#     fig, axes = plt.subplots(4, 1, figsize=(8, 11), sharex=True)
#     axes[0].set_ylabel("spin contrast [%]")
#     axes[0].set_title(f"Ti:sapph probe-duration sweep @ {wavelength_nm:.2f} nm")
#     axes[1].set_ylabel(r"$\Delta$C  [pp]")
#     axes[2].set_ylabel(r"$\Delta$ response")
#     axes[3].set_ylabel("leakage [V]")
#     axes[3].set_xlabel("probe duration [µs]")

#     # symlog, NOT log: a log axis silently drops probe_ns = 0, which is the
#     # null point and the most important measurement in the sweep.
#     lt = _symlog_threshold(probes)
#     for ax in axes:
#         ax.grid(True, ls="--", alpha=0.4)
#         ax.set_xscale("symlog", linthresh=lt)
#         ax.axvline(0, color="#27ae60", ls="-", lw=1.0, alpha=0.5)
#     for ax in axes[1:]:
#         ax.axhline(0, color="k", ls=":", lw=0.8)
#     # Remember the guide artists explicitly. _update_figure() clears the axis
#     # every cycle, and identifying guides by linestyle is fragile -- an
#     # errorbar's caps are Line2D too, and axvline's get_xdata() is a plain
#     # list, not an array.
#     for ax in axes:
#         ax._guide_artists = set(ax.lines)
#     plt.tight_layout()
#     return fig, axes


# def _update_figure(axes, probes, gates, metrics, extras):
#     x = np.asarray(probes, dtype=float) / 1e3

#     for ax in axes:
#         keep = getattr(ax, "_guide_artists", set())
#         for container in list(ax.containers):
#             container.remove()
#         for ln in list(ax.lines):
#             if ln not in keep:
#                 ln.remove()
#         for coll in list(ax.collections):
#             coll.remove()

#     def eb(ax, name, src, scale, **kw):
#         m, e = _nanmean_ste(src[name])
#         ax.errorbar(x, np.asarray(m, float) * scale,
#                     yerr=np.asarray(e, float) * scale, capsize=3, **kw)

#     eb(axes[0], "spin_contrast_off", metrics, 100, fmt="o--", color="0.45",
#        mfc="white", label="Ti:sapph OFF")
#     eb(axes[0], "spin_contrast_on", metrics, 100, fmt="o-", color="#c0392b",
#        label="Ti:sapph ON")
#     if axes[0].get_legend() is None:
#         axes[0].legend(fontsize=8)

#     eb(axes[1], "delta_spin_contrast", metrics, 100, fmt="o-",
#        color="#2980b9")
#     eb(axes[2], "delta_response", metrics, 1.0, fmt="o-", color="#8e44ad")
#     eb(axes[3], "leakage_probe_v", extras, 1.0, fmt="o-", color="#d35400",
#        label="probe")
#     eb(axes[3], "leakage_tail_v", extras, 1.0, fmt="s--", color="#16a085",
#        label="tail")
#     if axes[3].get_legend() is None:
#         axes[3].legend(fontsize=8)

#     for ax in axes:
#         ax.relim()
#         ax.autoscale_view()
#     plt.pause(0.01)


# # ======================================================================
# # ANALYSIS
# # ======================================================================


# def fit_probe_sweep(raw_data, verbose=True):
#     """Fit C(t) = A exp(-t/T1) + C_inf to the OFF and ON contrast curves.

#     The probe interval is a dark wait between spin preparation and readout, so
#     the OFF curve decays with the intrinsic T1 and the ON curve with T1 under
#     Ti:sapph illumination. T1(on)/T1(off) is the number the experiment exists
#     to produce.

#     Also tests whether delta_spin_contrast is consistent with a CONSTANT. That
#     is the "not a probe-interval mechanism" hypothesis and the one worth ruling
#     out first: a constant offset that does not build up during the dark wait is
#     far more likely to be leakage, a normalisation error, or a thermal effect
#     than a spin process.
#     """
#     try:
#         from scipy.optimize import curve_fit
#     except ImportError:
#         print("scipy unavailable -- skipping fit")
#         return None

#     t = np.asarray(raw_data["probe_ns_list"], dtype=float) * 1e-9
#     out = {"fits": {}, "flat": None, "null": None}

#     def model(tt, A, T1, C_inf):
#         return A * np.exp(-tt / T1) + C_inf

#     for lab in ("off", "on"):
#         y = np.asarray(raw_data[f"spin_contrast_{lab}_mean"], dtype=float)
#         ye = np.asarray(raw_data[f"spin_contrast_{lab}_ste"], dtype=float)
#         ok = np.isfinite(y) & np.isfinite(ye) & (ye > 0) & np.isfinite(t)
#         if int(ok.sum()) < 4:
#             continue
#         span = float(np.ptp(y[ok])) or 1e-3
#         t_mid = float(np.median(t[ok][t[ok] > 0])) if np.any(t[ok] > 0) else 1e-3
#         try:
#             p, cov = curve_fit(
#                 model, t[ok], y[ok],
#                 p0=[span, t_mid, float(np.min(y[ok]))],
#                 sigma=ye[ok], absolute_sigma=True,
#                 bounds=([-np.inf, 1e-9, -np.inf], [np.inf, 1.0, np.inf]),
#                 maxfev=40000)
#             err = np.sqrt(np.diag(cov))
#             resid = y[ok] - model(t[ok], *p)
#             chi2 = float(np.sum((resid / ye[ok]) ** 2))
#             out["fits"][lab] = {
#                 "A": float(p[0]), "A_err": float(err[0]),
#                 "T1": float(p[1]), "T1_err": float(err[1]),
#                 "C_inf": float(p[2]), "C_inf_err": float(err[2]),
#                 "chi2": chi2, "dof": int(ok.sum() - 3),
#                 "n_points": int(ok.sum()),
#             }
#         except Exception:
#             print(f"  fit failed: spin_contrast_{lab}")

#     d = np.asarray(raw_data["delta_spin_contrast_mean"], dtype=float)
#     de = np.asarray(raw_data["delta_spin_contrast_ste"], dtype=float)
#     ok = np.isfinite(d) & np.isfinite(de) & (de > 0)
#     if int(ok.sum()) > 2:
#         w = 1.0 / de[ok] ** 2
#         const = float(np.sum(w * d[ok]) / np.sum(w))
#         chi2 = float(np.sum(w * (d[ok] - const) ** 2))
#         dof = int(ok.sum() - 1)
#         out["flat"] = {"const": const, "chi2": chi2, "dof": dof,
#                        "red_chi2": chi2 / max(dof, 1)}

#     probes = np.asarray(raw_data["probe_ns_list"], dtype=float)
#     if np.any(probes == 0):
#         z = int(np.flatnonzero(probes == 0)[0])
#         if np.isfinite(d[z]) and np.isfinite(de[z]) and de[z] > 0:
#             out["null"] = {"dC": float(d[z]), "dC_ste": float(de[z]),
#                            "sigma": float(abs(d[z]) / de[z])}

#     if verbose:
#         _print_fit(raw_data, out)
#     return out


# def _print_fit(raw_data, out):
#     print("\n" + "=" * 68)
#     print(f"PROBE SWEEP FIT   lambda = {raw_data['wavelength_nm']:.2f} nm   "
#           f"cycles = {raw_data.get('cycles_completed')}/"
#           f"{raw_data.get('num_cycles')}")
#     print("=" * 68)

#     if out["null"] is not None:
#         n = out["null"]
#         verdict = ("consistent with zero" if n["sigma"] < 3
#                    else "NOT consistent with zero")
#         print(f"  NULL POINT (probe_ns = 0): dC = {n['dC'] * 100:+.4f} +/- "
#               f"{n['dC_ste'] * 100:.4f} pp  ({n['sigma']:.1f} sigma) "
#               f"-- {verdict}")
#         if n["sigma"] >= 3:
#             print("    The Ti:sapph AOM never opens at probe_ns = 0, so a "
#                   "nonzero dC here is instrumental: AOM electrical pickup "
#                   "into the PD, a baseline/normalisation error, or a "
#                   "gate-assignment rotation. Fix this before interpreting "
#                   "anything else in the sweep.")
#         print()

#     for lab in ("off", "on"):
#         f = out["fits"].get(lab)
#         if not f:
#             continue
#         red = f["chi2"] / max(f["dof"], 1)
#         print(f"  Ti:sapph {lab.upper():3s}  T1 = {f['T1'] * 1e3:.4f} +/- "
#               f"{f['T1_err'] * 1e3:.4f} ms   A = {f['A'] * 100:+.4f} pp   "
#               f"C_inf = {f['C_inf'] * 100:+.4f} pp   chi2/dof = {red:.2f}")

#     fo, fn = out["fits"].get("off"), out["fits"].get("on")
#     if fo and fn and fo["T1"] > 0 and fn["T1"] > 0:
#         ratio = fn["T1"] / fo["T1"]
#         rerr = ratio * float(np.hypot(fn["T1_err"] / fn["T1"],
#                                       fo["T1_err"] / fo["T1"]))
#         sig = abs(ratio - 1.0) / rerr if rerr > 0 else np.inf
#         print(f"\n  T1(on)/T1(off) = {ratio:.4f} +/- {rerr:.4f}   "
#               f"({sig:.1f} sigma from unity)")

#     if out["flat"]:
#         fl = out["flat"]
#         print(f"\n  constant-dC hypothesis: dC = {fl['const'] * 100:+.4f} pp, "
#               f"chi2/dof = {fl['red_chi2']:.2f} ({fl['dof']} dof)")
#         if fl["red_chi2"] < 1.5:
#             print("    -> dC is CONSISTENT WITH CONSTANT. It does not build "
#                   "up during the probe, so this is not a probe-interval "
#                   "mechanism. Check leakage and thermal before going further.")
#         else:
#             print("    -> dC VARIES with probe duration, i.e. the effect "
#                   "accumulates during the dark interval. Compare the two T1s "
#                   "above.")
#     print("=" * 68 + "\n")


# def replot_from_loaded(raw_data):
#     """Redraw a saved sweep."""
#     probes = np.asarray(raw_data["probe_ns_list"], dtype=np.int64)
#     fig, axes = _build_figure(probes, float(raw_data["wavelength_nm"]))
#     metrics = {k: np.asarray(raw_data[f"{k}_per_cycle"], dtype=float)
#                for k in METRIC_KEYS}
#     extras = {k: np.asarray(raw_data[f"{k}_per_cycle"], dtype=float)
#               for k in ("leakage_probe_v", "leakage_tail_v")}
#     gates = {k: np.asarray(raw_data[f"{k}_per_cycle"], dtype=float)
#              for k in CANON_LABELS}
#     _update_figure(axes, probes, gates, metrics, extras)
#     return fig


# def plot_burst_shapes(raw_data, probe_ns=None):
#     """The frozen windows drawn on the mean burst, per probe point.

#     Worth one look before trusting a sweep: it confirms the windows primed at
#     the longest probe still sit on the response at the shortest.
#     """
#     probes = np.asarray(raw_data["probe_ns_list"], dtype=np.int64)
#     shapes = np.asarray(raw_data["burst_shapes"], dtype=float)
#     idx = (list(range(probes.size)) if probe_ns is None
#            else [int(np.flatnonzero(probes == int(p))[0]) for p in
#                  np.atleast_1d(probe_ns)])

#     b0, b1 = raw_data["burst_window_bump"]
#     s0, s1 = raw_data["burst_window_base"]
#     p0, p1 = raw_data["burst_window_pre"]

#     fig, axs = plt.subplots(len(idx), 1, figsize=(8, 2.4 * len(idx)),
#                             sharex=True, squeeze=False)
#     for ax, i in zip(axs[:, 0], idx):
#         for g in range(N_GATES):
#             ax.plot(np.arange(shapes.shape[-1]), shapes[i, g],
#                     drawstyle="steps-mid", lw=1.0, label=GATE_LABELS[g])
#         ax.axvspan(b0 - 0.5, b1 - 0.5, color="tab:green", alpha=0.15)
#         ax.axvspan(s0 - 0.5, s1 - 0.5, color="tab:gray", alpha=0.15)
#         ax.axvspan(p0 - 0.5, p1 - 0.5, color="tab:purple", alpha=0.12)
#         ax.set_ylabel(f"{probes[i]} ns", fontsize=8)
#         ax.grid(True, ls="--", alpha=0.4)
#     axs[0, 0].legend(fontsize=7, ncol=4)
#     axs[-1, 0].set_xlabel("sample within burst (µs from trigger edge)")
#     plt.tight_layout()
#     return fig


# def null_test_options():
#     """Null tests, strongest first. (1) runs as part of every sweep."""
#     print("""
# 1. probe_ns = 0  -- INCLUDED IN THE SWEEP BY DEFAULT.
#    The Ti:sapph AOM never opens, so dC must be zero. Strongest test available
#    and it is the cheapest point in the sweep, because block_ns is at its floor
#    there. A nonzero dC here means AOM electrical pickup into the PD, a
#    baseline/normalisation error, or a gate-assignment rotation.

# 2. TI:SAPPH SHUTTER CLOSED at a long probe.
#    Separates optical from electrical. Test (1) leaves the AOM drive off
#    entirely; this leaves it switching with no light reaching the sample. If
#    (1) passes and this fails, the AOM is putting light on the sample when it
#    should not.

# 3. MW OFF IN BOTH ARMS.
#    Both arms prepared in ms=0, so there is no spin contrast to modify and dC
#    must vanish. Tests that the effect is genuinely spin-dependent rather than
#    a two-arm normalisation artifact. Needs a sequence edit.

# 4. ALT_FULL_CYCLE (alt_mode=5) instead of ALT_PER_REP.
#    Alternates the microwave as well as the Ti:sapph, so a gate-assignment or
#    MW-arm asymmetry shows up as a difference between the A/B and C/D pattern
#    groups. Costs nothing but a longer period.

# 5. FAR-DETUNED WAVELENGTH at the same power.
#    Weak here -- the response was flat across 800-917 nm, so "far detuned" may
#    not be far enough to act as a null.
# """)


# if __name__ == "__main__":
#     p = build_probe_list_ns(probe_min_ns=1_000, probe_max_ns=5_000_000,
#                             num_steps=10)
#     print("probe ns:", p.tolist())
#     print("probe us:", (p / 1e3).round(2).tolist())
#     print("\n(gate spacing, period and the time estimate all come from the "
#           "sequence itself at run time -- there is no hardcoded block floor "
#           "in this file.)")
#     null_test_options()






















####lets see who is smarter, claude or gpt

# -*- coding: utf-8 -*-
"""
confocal_resonance_singlet_probe_sweep_pd

Ti:sapph probe-duration sweep at a single wavelength, PD + DAQ6510 readout.

Drives resonance_tisapph_singlet_scan_pd.py DIRECTLY. It shares the sequence
file and the acquisition primitives with confocal_resonance_singlet_scan_pd,
but it does not call that module's main().


WHY THIS IS A SEPARATE ROUTINE INSTEAD OF A WRAPPER
---------------------------------------------------
The previous version called main() once per probe point per cycle. With 11
points and 12 cycles that is 132 complete wavelength scans, and every one of
them:

  * ran dm.get_file_path(__file__, ...) with __file__ bound to the SCAN
    module, so the data landed in the scan routine's folder rather than this
    one's;
  * wrote its own per-run files, which is what filled per_run with 132+
    unrecognisable single-point scans;
  * re-opened every server, re-primed, re-derived arm sizing, re-set the
    Ti:sapph and the signal generator, and re-printed a full scan banner --
    per point.

None of that is a bug in main(). main() is a wavelength scan and it saves like
one. The bug was asking it to be a subroutine. So this file owns its own
acquisition loop and writes exactly ONE data file, rewritten in place after
each cycle so an interrupt still leaves usable data.


WHAT IS MEASURED
----------------
Inside a block the probe interval is a DARK WAIT between spin preparation and
readout -- the Ti:sapph is on during it only for the ON gates. So sweeping
probe_ns sweeps that wait, and:

    spin_contrast_off(t)  decays with the INTRINSIC T1
    spin_contrast_on(t)   decays with T1 under Ti:sapph illumination

and the ratio T1(on)/T1(off) is the physics. delta_spin_contrast(t) is how
much the Ti:sapph changed the contrast after waiting t.


WINDOW FREEZING, AND WHY IT IS SOUND HERE
------------------------------------------
From plan_timing():

    burst_samples = pre_ns//SAMPLE_NS + ceil(readout_ns/SAMPLE_NS)
                    + post_ns//SAMPLE_NS

probe_ns does not appear. The burst is anchored to the trigger edge, which
sits pre_ns before the readout, so every probe value produces an identically
shaped burst. That makes ONE set of windows valid across the whole sweep,
which matters because _prime()'s own docstring explains that re-deriving
windows per point lets the window follow the signal and biases every ratio --
tolerable when you only ask "is the response still there", fatal when the
SHAPE of response-vs-probe is the measurement.

This routine primes once, at the longest probe, then asserts on every
subsequent load that burst_samples has not moved. If it ever does, the frozen
windows would be silently wrong, so that is an error rather than a warning.


THE REAL RISK: GATE SPACING, NOT PROBE LENGTH
----------------------------------------------
gate_spacing_ns == block_ns == probe_ns + (everything else in a block). At the
1 ms default the probe is ~98% of the block, so "gate spacing is ~probe_ns" is
true there. As the probe shrinks the block is floored by pol + two transients
+ the pi pulse + gap + readout + tail, and spacing bottoms out.

confocal_resonance_singlet_scan_pd sets MIN_SAFE_GATE_SPACING_NS = 100_000,
below which the DAQ trigger model may not re-arm between gates. Most short
probe points sit below that. This routine therefore:

  * computes gate spacing for EVERY point up front from the sequence's own
    returned plan -- measured, not a hardcoded floor constant;
  * runs a re-arm preflight at the SHORTEST probe before committing hours;
  * counts discarded arms per point and refuses to average a point that lost
    too many.

probe_ns = 0 is legal and is the null point: the AOM never opens, so the
Ti:sapph cannot do anything and delta_spin_contrast must be zero. It is also
one of the cheapest points in the sweep. Keep it in.


ONE DEGRADED DIAGNOSTIC AT SHORT PROBE
---------------------------------------
The pre-window spans [readout_start - pre_ns, readout_start], of which the
first (pre_ns - gap_ns) is meant to sit inside the probe. Once
probe_ns < pre_ns - gap_ns it reaches back past the probe into the transient,
so leakage_probe_v stops meaning "leakage during the probe" at those points.
The CONTRAST is unaffected -- that comes from the bump and base windows -- and
pre_ns is deliberately NOT shortened for short probes, because changing it
would change burst_samples and break window freezing. Affected points are
flagged in the printout and in the saved file.

@author: rewritten from the wrapper version
"""

import time
import traceback

import matplotlib.pyplot as plt
import numpy as np

import utils.kplotlib as kpl
import utils.tool_belt as tb
from utils import data_manager as dm
from utils.constants import VirtualLaserKey

# Primitives only -- deliberately NOT main(). The leading-underscore names are
# private to the scan module; they are imported here because this routine is a
# sibling that shares its acquisition stack, and duplicating them would be far
# worse than coupling to them.
from majorroutines.confocal.confocal_resonance_singlet_scan_pd import (
    ALT_FIXED_A,
    ALT_FIXED_B,
    ALT_PER_REP,
    CANON_LABELS,
    GATE_LABELS,
    N_GATES,
    OFF_GATES,
    ON_GATES,
    PATTERN_LABELS,
    SAMPLE_NS,
    SEQ_NAME,
    _arm_sizing,
    _compute_all_metrics,
    _describe_windows,
    _get_pulse_duration_ns,
    _nanmean_ste,
    _prime,
    acquire_point,
    build_seq_args,
    get_digitizer,
    plan_from_seq_ret,
)

# Mirrors the scan module's constant. Below this the DAQ trigger model may not
# return to WAIT between gates.
MIN_SAFE_GATE_SPACING_NS = 100_000

# A point that lost more than this fraction of its arms is not averaged -- a
# partially-dropped point is biased, not merely noisy, because the arms that
# survive are the ones that happened to re-arm in time.
MAX_BAD_ARM_FRACTION = 0.25

# Metrics derived per cycle from that cycle's four gate levels.
METRIC_KEYS = (
    "ms0_response", "ms1_response", "delta_response",
    "spin_contrast_off", "spin_contrast_on", "delta_spin_contrast",
)
EXTRA_KEYS = (
    "differential", "common", "brightness", "snr_per_rep",
    "bad_arms", "n_reps_used",
    "leakage_probe_v", "leakage_gap_v", "leakage_tail_v",
)


# ======================================================================
# PROBE LIST
# ======================================================================


def build_probe_list_ns(probe_ns_list=None, probe_min_ns=1_000,
                        probe_max_ns=5_000_000, num_steps=10,
                        log_spacing=True, include_zero=True, extra=()):
    """The probe durations to sweep, on the pulse streamer's 8 ns grid.

    Pass probe_ns_list explicitly once T1 is roughly known, so points land
    where the hypotheses actually differ rather than spread evenly over
    decades. Otherwise a log-spaced list is built, which is the right default
    for a decay you have not measured yet.

    include_zero prepends the null point. Keep it: it costs the least of any
    point in the sweep and it is the measurement that tells you whether the
    whole effect is real.
    """
    if probe_ns_list is not None:
        p = np.asarray(probe_ns_list, dtype=float).ravel()
    elif log_spacing:
        p = np.logspace(np.log10(float(probe_min_ns)),
                        np.log10(float(probe_max_ns)), int(num_steps))
    else:
        p = np.linspace(float(probe_min_ns), float(probe_max_ns),
                        int(num_steps))
    if extra:
        p = np.concatenate([p, np.asarray(extra, dtype=float).ravel()])

    p = np.rint(p).astype(np.int64)
    p = (p // 8) * 8                       # pulse streamer 8 ns grid
    p = p[p > 0]
    if include_zero:
        p = np.concatenate([np.array([0], dtype=np.int64), p])
    return np.unique(p)


# ======================================================================
# SETUP -- one stream_load per probe, up front
# ======================================================================


def survey_probe_points(pulsegen_server, probes_ns, seq_arg_builder):
    """Load the sequence at every probe value and collect the real plans.

    Done BEFORE any data is taken so the whole sweep can be costed and
    sanity-checked in one printout. It also removes the need for a hardcoded
    block-floor constant: the floor is simply block_ns at the shortest probe,
    read back from the sequence rather than guessed.
    """
    plans = []
    for probe in probes_ns:
        args = seq_arg_builder(int(probe))
        ret = pulsegen_server.stream_load(SEQ_NAME, tb.encode_seq_args(args))
        plan = plan_from_seq_ret(ret)
        if plan is None:
            raise RuntimeError(f"{SEQ_NAME} returned no timing breakdown "
                               f"at probe_ns={probe}")
        plans.append(plan)
    return plans


def _check_plans_consistent(plans, probes_ns):
    """Every plan must agree on burst geometry, or freezing is invalid."""
    ref = plans[0]
    for probe, plan in zip(probes_ns, plans):
        for key in ("burst_samples", "pre_ns", "post_ns", "gap_ns",
                    "readout_ns", "n_blocks", "alt_mode",
                    "trig_guard_samples", "probe_window_samples"):
            if int(plan[key]) != int(ref[key]):
                raise RuntimeError(
                    f"{key} changed with probe_ns ({ref[key]} at "
                    f"probe={probes_ns[0]} vs {plan[key]} at probe={probe}). "
                    f"Frozen windows would be wrong for part of the sweep. "
                    f"This routine's core assumption is that burst geometry "
                    f"is independent of probe_ns -- if the sequence changed, "
                    f"re-check plan_timing() before running.")


def _report_points(probes_ns, plans, num_reps, num_cycles, rpp):
    """The table worth reading before committing hours to a sweep."""
    block0 = int(plans[0]["block_ns"]) - int(probes_ns[0])
    pre_ns = int(plans[0]["pre_ns"])
    gap_ns = int(plans[0]["gap_ns"])
    probe_win_ns = pre_ns - gap_ns

    print(f"\nblock floor (everything except the probe) = {block0} ns "
          f"= {block0 * 1e-3:.1f} us  [measured from the sequence, not assumed]")
    print(f"gate spacing cannot go below that however short the probe is.\n")
    print(f"{'probe_ns':>10} {'probe_us':>9} {'spacing_us':>11} "
          f"{'period_ms':>10} {'point_s':>8}  flags")
    print("-" * 68)

    point_s = []
    risky = []
    degraded = []
    for probe, plan in zip(probes_ns, plans):
        spacing = int(plan["gate_spacing_ns"])
        period = int(plan["period_ns"])
        t = (int(num_reps) / rpp) * period * 1e-9
        point_s.append(t)
        flags = []
        if spacing < MIN_SAFE_GATE_SPACING_NS:
            flags.append("RE-ARM?")
            risky.append(int(probe))
        if 0 < int(probe) < probe_win_ns:
            flags.append("leak-diag")
            degraded.append(int(probe))
        if int(probe) == 0:
            flags.append("null point")
        print(f"{int(probe):>10} {probe * 1e-3:>9.2f} {spacing * 1e-3:>11.2f} "
              f"{period * 1e-6:>10.4f} {t:>8.2f}  {' '.join(flags)}")

    total_s = float(np.sum(point_s)) * int(num_cycles)
    print("-" * 68)
    print(f"{len(probes_ns)} points x {num_cycles} cycles x {num_reps} reps "
          f"= {total_s / 3600:.2f} h of acquisition "
          f"(plus transfer and overhead)")

    if risky:
        print(f"\n*** {len(risky)} point(s) have gate spacing below the "
              f"{MIN_SAFE_GATE_SPACING_NS * 1e-3:.0f} us the scan module "
              f"considers safe: {risky}")
        print(f"    The re-arm preflight below tests the shortest of them. If "
              f"it fails, drop those points or move to the free-running + "
              f"fold scheme in spin_contrast_simple_pd.py.")
    if degraded:
        print(f"\nNOTE: at {degraded} the pre-window reaches back past the "
              f"{probe_win_ns} ns probe window into the transient, so "
              f"leakage_probe_v is not a probe-leakage number there. Contrast "
              f"is unaffected.")
    return point_s, risky, degraded


def check_rearm(dig, pulsegen_server, plan, seq_args_string, num_reps=64,
                verbose=True):
    """Does the trigger model keep up at this gate spacing?

    Run at the SHORTEST probe before committing to the sweep. A short capture
    is enough: if edges are being dropped, they are dropped immediately.
    Cheap insurance against discovering it six hours in.
    """
    burst = int(plan["burst_samples"])
    n_blocks = int(plan["n_blocks"])
    rpp = int(plan["reps_per_period"])
    n_periods = max(1, int(num_reps) // rpp)
    expected = n_blocks * n_periods

    pulsegen_server.stream_load(SEQ_NAME, seq_args_string)
    dig.timeout_s = float(max(10.0, 4.0 * n_periods * plan["period_ns"] * 1e-9))
    dig.arm(num_triggers=expected, samples_per_trigger=burst)
    pulsegen_server.stream_start(int(n_periods))
    traces = dig.read_traces()

    got = 0 if traces is None else int(traces.shape[0])
    ok = (got == expected)
    if verbose:
        print(f"\nre-arm preflight at gate spacing "
              f"{plan['gate_spacing_ns'] * 1e-3:.1f} us "
              f"(probe_ns={plan['probe_ns']}):")
        print(f"  expected {expected} bursts, got {got}  -> "
              f"{'OK' if ok else 'EDGES DROPPED'}")
        if not ok:
            print(f"  The trigger model cannot return to WAIT within "
                  f"{plan['gate_spacing_ns'] * 1e-3:.1f} us. Every point at or "
                  f"below this spacing will lose arms. Raise the shortest "
                  f"probe, or switch to free-running + fold.")
    return ok, got, expected


# ======================================================================
# ONE POINT
# ======================================================================


def _levels_from_result(res):
    """acquire_point result -> four canonical gate levels plus diagnostics.

    res["vals"] is already in CANON_LABELS order; acquire_point permutes each
    repetition by its own Ti:sapph pattern, so nothing here needs to know the
    wiring.
    """
    v = res["vals"]
    means = np.nanmean(v, axis=0)
    out = {CANON_LABELS[i]: float(means[i]) for i in range(N_GATES)}

    # Paired per-repetition differencing: all four gates of one repetition sit
    # inside the same block, so common-mode drift cancels here rather than
    # averaging in.
    with np.errstate(divide="ignore", invalid="ignore"):
        d0 = (v[:, 1] - v[:, 0]) / v[:, 0]
        d1 = (v[:, 3] - v[:, 2]) / v[:, 2]
    raw_d0 = v[:, 1] - v[:, 0]
    snr = np.nan
    if raw_d0.size > 1 and np.nanstd(raw_d0, ddof=1) > 0:
        snr = float(np.nanmean(raw_d0) / np.nanstd(raw_d0, ddof=1))

    pre_lv = np.nanmean(res["pre"], axis=0)
    base_lv = np.nanmean(res["base"], axis=0)
    gap_lv = np.nanmean(res["gap"], axis=0)

    out.update({
        "n_reps_used": int(v.shape[0]),
        "snr_per_rep": snr,
        "paired_delta": float(np.nanmean(d1 - d0)),
        "leakage_probe_v": float(np.mean(pre_lv[ON_GATES])
                                 - np.mean(pre_lv[OFF_GATES])),
        "leakage_gap_v": float(np.mean(gap_lv[ON_GATES])
                               - np.mean(gap_lv[OFF_GATES])),
        "leakage_tail_v": float(np.mean(base_lv[ON_GATES])
                                - np.mean(base_lv[OFF_GATES])),
        "gate_std": np.nanstd(v, axis=0, ddof=1) if v.shape[0] > 1
        else np.zeros(N_GATES),
        "burst_avg": res["burst_avg"],
        "pattern_levels": _pattern_levels(res, v),
    })
    return out


def _pattern_levels(res, v):
    """Gate levels split by Ti:sapph pattern -- the point of alternating.

    resp(A) = true + leakage + drift,  resp(B) = true + leakage - drift
    so the half-difference IS the drift. Kept per point so a probe-dependent
    trend can be checked against it.
    """
    pat = res.get("pattern")
    out = np.full((len(PATTERN_LABELS), N_GATES), np.nan)
    if pat is None:
        return out
    pat = np.asarray(pat)
    for g in range(len(PATTERN_LABELS)):
        sel = pat == g
        if sel.any():
            out[g] = np.nanmean(v[sel], axis=0)
    return out


def _metrics_from_levels(lv):
    m = _compute_all_metrics(lv["ms0_off"], lv["ms0_on"],
                             lv["ms1_off"], lv["ms1_on"])
    r0 = float(m["ms0_response"])
    r1 = float(m["ms1_response"])
    tot_off = lv["ms0_off"] + lv["ms1_off"]
    tot_on = lv["ms0_on"] + lv["ms1_on"]
    out = {k: float(m[k]) for k in METRIC_KEYS}
    out["differential"] = 0.5 * (r0 - r1)
    out["common"] = 0.5 * (r0 + r1)
    out["brightness"] = ((tot_on - tot_off) / tot_off
                         if tot_off else np.nan)
    return out


# ======================================================================
# THE SWEEP
# ======================================================================


def main(
    nv_sig,
    wavelength_nm,
    probe_list_ns=None,
    num_reps=4096,
    num_cycles=12,
    uwave_ind=0,
    uwave_freq_ghz=None,
    uwave_power_dbm=None,
    readout_ns=1000,
    pol_ns=None,
    pre_ns=5000,
    post_ns=10000,
    gap_ns=0,
    trig_trim_ns=0,
    alt_mode=ALT_PER_REP,
    # ---- PD / DAQ ----
    vrange=0.1,
    srate=1_000_000,
    offset_v=0.0,
    pd_sign=None,
    digitizer=None,
    reps_per_arm=None,
    max_samples_per_arm=12_000,
    baseline_mode="tail",
    window_override=None,
    prime_reps=64,
    check_edges="first",
    # ---- run control ----
    settle_s=0.0,
    skip_unsafe_spacing=False,
    do_rearm_check=True,
    do_plot=True,
    do_save=True,
    do_fit=True,
):
    """Interleaved, window-frozen Ti:sapph probe-duration sweep.

    num_cycles is the statistics knob, not num_reps. Each cycle visits every
    probe point once in a fresh random order, so slow drift lands on the probe
    axis as noise rather than as a trend. Error bars come from scatter ACROSS
    cycles, which is the noise that actually limits this apparatus -- in the
    wavelength scans run-to-run scatter exceeded shot noise by a large factor,
    so within-point error bars alone understate the spread.

    Args:
        wavelength_nm: fixed for the whole sweep. Run at the wavelength where
            the wavelength scan showed the largest delta_response.
        probe_list_ns: from build_probe_list_ns(). Include 0, the null point.
        num_reps: repetitions per probe point per cycle.
        num_cycles: how many interleaved passes. Below ~6 the cycle-to-cycle
            error bars are themselves poorly determined.
        skip_unsafe_spacing: drop points whose gate spacing is below
            MIN_SAFE_GATE_SPACING_NS instead of measuring them. Off by
            default, because the preflight tests whether they actually fail
            rather than assuming it.
        settle_s: the Ti:sapph does not move during this sweep, so there is
            nothing to settle. Default 0.

    Returns the same dict that is saved.
    """
    tb.reset_cfm()
    kpl.init_kplotlib()

    # -------------------- servers --------------------
    pulsegen_server = tb.get_server_pulse_streamer()
    dig = digitizer or get_digitizer(vrange=vrange, srate=srate,
                                     offset_v=offset_v)
    tisapph = tb.get_server_tisapph()
    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))

    if uwave_freq_ghz is None:
        uwave_freq_ghz = float(vsg["frequency"])
    if uwave_power_dbm is None:
        uwave_power_dbm = float(vsg["uwave_power"])

    readout_vkey = VirtualLaserKey.SPIN_READOUT
    spin_pol_vkey = VirtualLaserKey.SPIN_POL
    if pol_ns is None:
        pol_ns = _get_pulse_duration_ns(
            nv_sig, spin_pol_vkey,
            tb.get_virtual_laser_dict(spin_pol_vkey)["duration"])
    pol_ns, readout_ns = int(pol_ns), int(readout_ns)

    def seq_args_for(probe_ns):
        return build_seq_args(pol_ns, int(probe_ns), readout_ns, uwave_ind,
                              spin_pol_vkey, readout_vkey, pre_ns, post_ns,
                              trig_trim_ns=trig_trim_ns, gap_ns=gap_ns,
                              alt_mode=alt_mode)

    # -------------------- probe points --------------------
    if probe_list_ns is None:
        probe_list_ns = build_probe_list_ns()
    probes = np.asarray(probe_list_ns, dtype=np.int64).ravel()
    probes = np.unique(probes)
    if probes.size == 0:
        raise ValueError("probe_list_ns is empty")

    print("=" * 68)
    print(f"Ti:sapph PROBE-DURATION SWEEP at {wavelength_nm:.3f} nm")
    print("=" * 68)
    print(f"seq file  = {SEQ_NAME}")
    print(f"freq      = {uwave_freq_ghz} GHz   power = {uwave_power_dbm} dBm")
    print(f"pol       = {pol_ns} ns   read = {readout_ns} ns   "
          f"gap = {gap_ns} ns")

    plans = survey_probe_points(pulsegen_server, probes, seq_args_for)
    _check_plans_consistent(plans, probes)

    ref_plan = plans[0]
    burst = int(ref_plan["burst_samples"])
    rpp = int(ref_plan["reps_per_period"])
    if int(num_reps) % rpp:
        num_reps = max(rpp, (int(num_reps) // rpp) * rpp)
        print(f"num_reps rounded to {num_reps} so each Ti:sapph pattern gets "
              f"the same count ({rpp} repetitions per streamer period)")

    # Same burst at every point, so arm sizing is computed ONCE and is
    # identical across the sweep -- one less thing that can differ between
    # points being compared.
    reps_per_arm, samples_per_arm = _arm_sizing(
        num_reps, burst, reps_per_arm, max_samples_per_arm, rpp)
    arms_per_point = int(np.ceil(int(num_reps) / reps_per_arm))
    print(f"burst     = {burst} samples/gate, {N_GATES * burst} samples/rep "
          f"(identical at every probe -- this is what lets windows freeze)")
    print(f"arms      = {reps_per_arm} reps/arm ({samples_per_arm} samples), "
          f"{arms_per_point} arm(s)/point")

    point_s, risky, degraded = _report_points(
        probes, plans, num_reps, num_cycles, rpp)

    if skip_unsafe_spacing and risky:
        keep = np.array([int(p["gate_spacing_ns"]) >= MIN_SAFE_GATE_SPACING_NS
                         for p in plans])
        print(f"\nskip_unsafe_spacing=True -> dropping {int((~keep).sum())} "
              f"point(s)")
        probes = probes[keep]
        plans = [p for p, k in zip(plans, keep) if k]
        if probes.size == 0:
            raise RuntimeError("every probe point was below the safe gate "
                               "spacing; nothing left to measure")

    n_pts = int(probes.size)
    plan_by_probe = {int(p): pl for p, pl in zip(probes, plans)}
    args_by_probe = {int(p): tb.encode_seq_args(seq_args_for(int(p)))
                     for p in probes}
    probe_window_ns = int(ref_plan["pre_ns"]) - int(ref_plan["gap_ns"])
    degraded_mask = np.array([0 < int(p) < probe_window_ns for p in probes])

    # -------------------- microwaves, Ti:sapph --------------------
    tisapph.set_wavelength_nm(float(wavelength_nm))
    sig_gen.set_amp(float(uwave_power_dbm))
    sig_gen.set_freq(float(uwave_freq_ghz))
    sig_gen.uwave_on()

    # -------------------- preflight + priming --------------------
    order_by_probe = np.argsort(probes)
    shortest = int(probes[order_by_probe[0]])
    longest = int(probes[order_by_probe[-1]])
    rearm_ok = None

    try:
        if do_rearm_check:
            rearm_ok, _, _ = check_rearm(
                dig, pulsegen_server, plan_by_probe[shortest],
                args_by_probe[shortest])
            if not rearm_ok:
                print("  continuing anyway -- per-point bad-arm counts will "
                      "show exactly which points are affected, and points "
                      "that lose too many are not averaged.")

        # Prime at the LONGEST probe: the trigger model has the most slack
        # there, so a priming failure means something is genuinely wrong
        # rather than that the short end is out of reach.
        print(f"\npriming windows at probe_ns = {longest} "
              f"({longest * 1e-6:.4f} ms)")
        pulsegen_server.stream_load(SEQ_NAME, args_by_probe[longest])
        pd_sign, windows, _burst0 = _prime(
            dig, pulsegen_server, plan_by_probe[longest], pd_sign, prime_reps,
            baseline_mode, window_override)
        print(f"  {_describe_windows(windows, plan_by_probe[longest])}")
        for w in windows.get("warnings", []):
            print(f"  WARNING: {w}")
        print(f"  pd_sign = {pd_sign:+d}   windows FROZEN for the whole sweep")
    except Exception:
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        tb.reset_cfm()
        raise

    # Timestamps double every transfer and are only needed to verify gate
    # phase, which cannot change mid-sweep. On for the first point, then off.
    _rel_capable = hasattr(dig, "want_rel")
    if _rel_capable:
        dig.want_rel = (check_edges is not False)

    # -------------------- storage --------------------
    shape = (int(num_cycles), n_pts)
    gates = {k: np.full(shape, np.nan) for k in CANON_LABELS}
    metrics = {k: np.full(shape, np.nan) for k in METRIC_KEYS}
    extras = {k: np.full(shape, np.nan) for k in EXTRA_KEYS}
    paired_delta = np.full(shape, np.nan)
    gate_std = np.full(shape + (N_GATES,), np.nan)
    pattern_levels = np.full(
        (int(num_cycles), n_pts, len(PATTERN_LABELS), N_GATES), np.nan)
    burst_shapes = np.full((n_pts, N_GATES, burst), np.nan)
    burst_n = np.zeros(n_pts, dtype=int)
    order_log = np.full(shape, -1, dtype=int)

    timestamp = dm.get_time_stamp()
    nv_name = getattr(nv_sig, "name", "nv")
    # __file__ is THIS module, so the data lands in this routine's folder.
    out_path = dm.get_file_path(__file__, timestamp, f"{nv_name}-probesweep")

    # Every other routine in the control panel saves unconditionally, so a
    # silent no-save is a real way to lose a long run. Say so before the run
    # starts and again at the end -- twice, so it cannot be missed once.
    if do_save:
        print(f"\nsaving to  {out_path}")
        print("           (one file, rewritten after every cycle)")
    else:
        print("\n" + "*" * 68)
        print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")
        print("*** Fine for a smoke test. If this is a real run, stop now. ***")
        print("*" * 68)

    fig = axes = None
    if do_plot:
        fig, axes = _build_figure(probes, wavelength_nm)

    def _snapshot(elapsed_s, cycles_done):
        return _package(
            probes=probes, plans=plans, gates=gates, metrics=metrics,
            extras=extras, paired_delta=paired_delta, gate_std=gate_std,
            pattern_levels=pattern_levels, burst_shapes=burst_shapes,
            order_log=order_log, degraded_mask=degraded_mask,
            timestamp=timestamp, wavelength_nm=wavelength_nm, nv_sig=nv_sig,
            num_reps=num_reps, num_cycles=num_cycles,
            cycles_completed=cycles_done, uwave_ind=uwave_ind,
            uwave_freq_ghz=uwave_freq_ghz, uwave_power_dbm=uwave_power_dbm,
            pol_ns=pol_ns, readout_ns=readout_ns, pre_ns=pre_ns,
            post_ns=post_ns, gap_ns=gap_ns, trig_trim_ns=trig_trim_ns,
            alt_mode=alt_mode, windows=windows, pd_sign=pd_sign,
            baseline_mode=baseline_mode, reps_per_arm=reps_per_arm,
            rearm_ok=rearm_ok, elapsed_s=elapsed_s)

    # -------------------- the sweep --------------------
    tb.init_safe_stop()
    t0 = time.time()
    cycles_done = 0
    first_point_done = False

    try:
        for cyc in range(int(num_cycles)):
            if tb.safe_stop():
                print("\n[STOPPED] user interrupt")
                break
            order = np.random.permutation(n_pts)
            order_log[cyc] = order
            print(f"\n===== cycle {cyc + 1}/{num_cycles} =====")

            for slot, pt in enumerate(order):
                if tb.safe_stop():
                    break
                probe = int(probes[pt])
                plan = plan_by_probe[probe]

                pulsegen_server.stream_load(SEQ_NAME, args_by_probe[probe])
                if settle_s:
                    time.sleep(settle_s)

                res = acquire_point(dig, pulsegen_server, plan, num_reps,
                                    reps_per_arm, pd_sign, windows,
                                    baseline_mode)
                if res is None:
                    print(f"  [{slot + 1}/{n_pts}] probe={probe:>9d} ns  "
                          f"NO USABLE DATA -- every arm discarded")
                    extras["bad_arms"][cyc, pt] = arms_per_point
                    continue
                for msg in res["messages"]:
                    print(f"    {msg}")

                n_bad = int(res["n_bad_arms"])
                lv = _levels_from_result(res)
                extras["bad_arms"][cyc, pt] = n_bad

                if n_bad > MAX_BAD_ARM_FRACTION * arms_per_point:
                    # Biased, not just noisy: the arms that survived are the
                    # ones that happened to re-arm in time.
                    print(f"  [{slot + 1}/{n_pts}] probe={probe:>9d} ns  "
                          f"DISCARDED -- {n_bad}/{arms_per_point} arms bad "
                          f"(spacing {plan['gate_spacing_ns'] * 1e-3:.1f} us)")
                    continue

                for i, k in enumerate(CANON_LABELS):
                    gates[k][cyc, pt] = lv[k]
                m = _metrics_from_levels(lv)
                for k in METRIC_KEYS:
                    metrics[k][cyc, pt] = m[k]
                for k in ("differential", "common", "brightness"):
                    extras[k][cyc, pt] = m[k]
                for k in ("snr_per_rep", "n_reps_used", "leakage_probe_v",
                          "leakage_gap_v", "leakage_tail_v"):
                    extras[k][cyc, pt] = lv[k]
                paired_delta[cyc, pt] = lv["paired_delta"]
                gate_std[cyc, pt] = lv["gate_std"]
                pattern_levels[cyc, pt] = lv["pattern_levels"]

                # Running mean burst shape per probe point, for re-windowing
                # offline and for confirming the frozen windows still sit on
                # the response at every probe.
                if burst_n[pt] == 0:
                    burst_shapes[pt] = lv["burst_avg"]
                else:
                    burst_shapes[pt] = (
                        (burst_shapes[pt] * burst_n[pt] + lv["burst_avg"])
                        / (burst_n[pt] + 1))
                burst_n[pt] += 1

                if (not first_point_done) and _rel_capable \
                        and check_edges == "first":
                    dig.want_rel = False
                    first_point_done = True

                print(f"  [{slot + 1}/{n_pts}] probe={probe:>9d} ns  "
                      f"dC={m['delta_spin_contrast'] * 100:+.4f} pp  "
                      f"dResp={m['delta_response']:+.4e}  "
                      f"SNR/rep={lv['snr_per_rep']:.4f}  "
                      f"bad={n_bad}")

            cycles_done = cyc + 1
            if do_plot:
                _update_figure(axes, probes, gates, metrics, extras)
            if do_save:
                try:
                    dm.save_raw_data(_snapshot(time.time() - t0, cycles_done),
                                     out_path)
                    if cycles_done == 1:
                        # Confirm once that checkpointing works, so a crash on
                        # cycle 9 is known to have left 8 cycles on disk.
                        print(f"  [checkpoint written] {out_path}")
                except Exception:
                    print("  [save] failed this cycle -- continuing")
                    print(traceback.format_exc())
            _cycle_summary(probes, metrics, cycles_done)

    except KeyboardInterrupt:
        print("\ninterrupted -- saving what we have")
    finally:
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        if _rel_capable:
            dig.want_rel = True
        tb.reset_cfm()
        tb.reset_safe_stop()

    raw = _snapshot(time.time() - t0, cycles_done)
    if do_save:
        dm.save_raw_data(raw, out_path)
        if fig is not None:
            dm.save_figure(fig, out_path)
        print(f"\nSaved to {out_path}")
    else:
        print("\n" + "*" * 68)
        print("*** NOT SAVED -- do_save=False. The returned dict is the only ***")
        print("*** copy of this run. Assign it to a variable or it is gone.  ***")
        print("*" * 68)

    if do_fit:
        try:
            fit_probe_sweep(raw)
        except Exception:
            print(traceback.format_exc())

    return raw


# Back-compat with the wrapper version's entry point.
sweep_probe_ns = main


def _cycle_summary(probes, metrics, cycles_done):
    m, e = _nanmean_ste(metrics["delta_spin_contrast"])
    m = np.asarray(m, dtype=float)
    e = np.asarray(e, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        sig = np.abs(m) / e
    best = int(np.nanargmax(np.where(np.isfinite(sig), sig, -np.inf))) \
        if np.any(np.isfinite(sig)) else None
    print(f"  --- after {cycles_done} cycle(s) ---")
    if 0 in probes:
        z = int(np.flatnonzero(probes == 0)[0])
        if np.isfinite(m[z]):
            print(f"    NULL (probe=0): dC = {m[z] * 100:+.4f} +/- "
                  f"{e[z] * 100:.4f} pp  ({sig[z]:.1f} sigma from zero)"
                  + ("   <-- should be consistent with 0"
                     if sig[z] > 3 else ""))
    if best is not None and np.isfinite(sig[best]):
        print(f"    strongest: probe={int(probes[best])} ns, dC = "
              f"{m[best] * 100:+.4f} +/- {e[best] * 100:.4f} pp "
              f"({sig[best]:.1f} sigma)")


# ======================================================================
# PACKAGING
# ======================================================================


def _package(probes, plans, gates, metrics, extras, paired_delta, gate_std,
             pattern_levels, burst_shapes, order_log, degraded_mask,
             timestamp, wavelength_nm, nv_sig, num_reps, num_cycles,
             cycles_completed, uwave_ind, uwave_freq_ghz, uwave_power_dbm,
             pol_ns, readout_ns, pre_ns, post_ns, gap_ns, trig_trim_ns,
             alt_mode, windows, pd_sign, baseline_mode, reps_per_arm,
             rearm_ok, elapsed_s):
    """One flat dict. One file. Everything needed to re-analyse offline."""
    out = {
        "timestamp": timestamp,
        "sweep_type": "probe_duration",
        "routine": "confocal_resonance_singlet_probe_sweep_pd",
        "seq_file": SEQ_NAME,
        "nv_sig": nv_sig,
        "wavelength_nm": float(wavelength_nm),
        "probe_ns_list": np.asarray(probes).tolist(),
        "num_reps": int(num_reps),
        "num_cycles": int(num_cycles),
        "cycles_completed": int(cycles_completed),
        "cycle_order": np.asarray(order_log).tolist(),
        "uwave_ind": int(uwave_ind),
        "uwave_freq_ghz": float(uwave_freq_ghz),
        "uwave_power_dbm": float(uwave_power_dbm),
        "pol_ns": int(pol_ns),
        "readout_ns": int(readout_ns),
        "pre_ns": int(pre_ns),
        "post_ns": int(post_ns),
        "gap_ns": int(gap_ns),
        "trig_trim_ns": int(trig_trim_ns),
        "alt_mode": int(alt_mode),
        "baseline_mode": str(baseline_mode),
        "reps_per_arm": int(reps_per_arm),
        "rearm_preflight_ok": rearm_ok,
        "elapsed_s": float(elapsed_s),
        # ---- frozen analysis geometry ----
        "windows_frozen": True,
        "burst_window_bump": list(windows["bump"]),
        "burst_window_base": list(windows["base"]),
        "burst_window_pre": list(windows["pre"]),
        "burst_window_gap": list(windows.get("gap", (0, 0))),
        "pd_sign": int(pd_sign),
        # ---- per-probe timing, straight from the sequence ----
        "period_ns": [int(p["period_ns"]) for p in plans],
        "block_ns": [int(p["block_ns"]) for p in plans],
        "gate_spacing_ns": [int(p["gate_spacing_ns"]) for p in plans],
        "burst_samples": int(plans[0]["burst_samples"]),
        "leak_diag_degraded": np.asarray(degraded_mask).tolist(),
        # ---- shapes ----
        "burst_shapes": np.asarray(burst_shapes).tolist(),
        "gate_labels": list(CANON_LABELS),
        "pattern_levels": np.asarray(pattern_levels).tolist(),
        "gate_std": np.asarray(gate_std).tolist(),
        "paired_delta_per_cycle": np.asarray(paired_delta).tolist(),
        "readout_units": "volts_above_baseline",
        "detector": "photodiode + Keithley DAQ6510 digitize",
    }

    def _add(name, arr):
        arr = np.asarray(arr, dtype=float)
        mean, ste = _nanmean_ste(arr)
        out[f"{name}_per_cycle"] = arr.tolist()
        out[f"{name}_mean"] = np.asarray(mean, dtype=float).tolist()
        out[f"{name}_ste"] = np.asarray(ste, dtype=float).tolist()
        out[f"{name}_n"] = np.sum(np.isfinite(arr), axis=0).tolist()

    for k, v in gates.items():
        _add(k, v)
    for k, v in metrics.items():
        _add(k, v)
    for k, v in extras.items():
        _add(k, v)
    return out


# ======================================================================
# FIGURE
# ======================================================================


def _symlog_threshold(probes):
    pos = np.asarray(probes)[np.asarray(probes) > 0]
    return (float(pos.min()) / 1e3) if pos.size else 1.0


def _build_figure(probes, wavelength_nm):
    fig, axes = plt.subplots(4, 1, figsize=(8, 11), sharex=True)
    axes[0].set_ylabel("spin contrast [%]")
    axes[0].set_title(f"Ti:sapph probe-duration sweep @ {wavelength_nm:.2f} nm")
    axes[1].set_ylabel(r"$\Delta$C  [pp]")
    axes[2].set_ylabel("brightness change [%]")
    axes[3].set_ylabel("leakage [V]")
    axes[3].set_xlabel("probe duration [µs]")

    # symlog, NOT log: a log axis silently drops probe_ns = 0, which is the
    # null point and the most important measurement in the sweep.
    lt = _symlog_threshold(probes)
    for ax in axes:
        ax.grid(True, ls="--", alpha=0.4)
        ax.set_xscale("symlog", linthresh=lt)
        ax.axvline(0, color="#27ae60", ls="-", lw=1.0, alpha=0.5)
    for ax in axes[1:]:
        ax.axhline(0, color="k", ls=":", lw=0.8)
    # Remember the guide artists explicitly. _update_figure() clears the axis
    # every cycle, and identifying guides by linestyle is fragile -- an
    # errorbar's caps are Line2D too, and axvline's get_xdata() is a plain
    # list, not an array.
    for ax in axes:
        ax._guide_artists = set(ax.lines)
    plt.tight_layout()
    return fig, axes


def _update_figure(axes, probes, gates, metrics, extras):
    x = np.asarray(probes, dtype=float) / 1e3

    # Clear and redraw each axis instead of manually removing ErrorbarContainer
    # children.  Matplotlib errorbars own lines/caps/collections internally, and
    # removing those objects separately can leave a stale container that later
    # raises: ValueError: list.remove(x): x not in list.
    title = axes[0].get_title()

    for ax in axes:
        ax.cla()

    # Restore the static formatting removed by cla().
    axes[0].set_ylabel("spin contrast [%]")
    axes[0].set_title(title)
    axes[1].set_ylabel(r"$\Delta$C  [pp]")
    axes[2].set_ylabel("brightness change [%]")
    axes[3].set_ylabel("leakage [V]")
    axes[3].set_xlabel("probe duration [µs]")

    lt = _symlog_threshold(probes)
    for ax in axes:
        ax.grid(True, ls="--", alpha=0.4)
        ax.set_xscale("symlog", linthresh=lt)
        ax.axvline(0, color="#27ae60", ls="-", lw=1.0, alpha=0.5)
    for ax in axes[1:]:
        ax.axhline(0, color="k", ls=":", lw=0.8)

    def eb(ax, name, src, scale, **kw):
        m, e = _nanmean_ste(src[name])
        ax.errorbar(x, np.asarray(m, float) * scale,
                    yerr=np.asarray(e, float) * scale, capsize=3, **kw)

    eb(axes[0], "spin_contrast_off", metrics, 100, fmt="o--", color="0.45",
       mfc="white", label="Ti:sapph OFF")
    eb(axes[0], "spin_contrast_on", metrics, 100, fmt="o-", color="#c0392b",
       label="Ti:sapph ON")
    axes[0].legend(fontsize=8)

    eb(axes[1], "delta_spin_contrast", metrics, 100, fmt="o-",
       color="#2980b9")
    eb(axes[2], "brightness", extras, 100, fmt="o-", color="#8e44ad")
    eb(axes[3], "leakage_probe_v", extras, 1.0, fmt="o-", color="#d35400",
       label="probe")
    eb(axes[3], "leakage_tail_v", extras, 1.0, fmt="s--", color="#16a085",
       label="tail")
    axes[3].legend(fontsize=8)

    for ax in axes:
        ax.relim()
        ax.autoscale_view()
    plt.pause(0.01)

# ======================================================================
# ANALYSIS
# ======================================================================


def fit_probe_sweep(raw_data, verbose=True):
    """Fit C(t) = A exp(-t/T1) + C_inf to the OFF and ON contrast curves.

    The probe interval is a dark wait between spin preparation and readout, so
    the OFF curve decays with the intrinsic T1 and the ON curve with T1 under
    Ti:sapph illumination. T1(on)/T1(off) is the number the experiment exists
    to produce.

    Also tests whether delta_spin_contrast is consistent with a CONSTANT. That
    is the "not a probe-interval mechanism" hypothesis and the one worth ruling
    out first: a constant offset that does not build up during the dark wait is
    far more likely to be leakage, a normalisation error, or a thermal effect
    than a spin process.
    """
    try:
        from scipy.optimize import curve_fit
    except ImportError:
        print("scipy unavailable -- skipping fit")
        return None

    t = np.asarray(raw_data["probe_ns_list"], dtype=float) * 1e-9
    out = {"fits": {}, "flat": None, "null": None}

    def model(tt, A, T1, C_inf):
        return A * np.exp(-tt / T1) + C_inf

    for lab in ("off", "on"):
        y = np.asarray(raw_data[f"spin_contrast_{lab}_mean"], dtype=float)
        ye = np.asarray(raw_data[f"spin_contrast_{lab}_ste"], dtype=float)
        ok = np.isfinite(y) & np.isfinite(ye) & (ye > 0) & np.isfinite(t)
        if int(ok.sum()) < 4:
            continue
        span = float(np.ptp(y[ok])) or 1e-3
        t_mid = float(np.median(t[ok][t[ok] > 0])) if np.any(t[ok] > 0) else 1e-3
        try:
            p, cov = curve_fit(
                model, t[ok], y[ok],
                p0=[span, t_mid, float(np.min(y[ok]))],
                sigma=ye[ok], absolute_sigma=True,
                bounds=([-np.inf, 1e-9, -np.inf], [np.inf, 1.0, np.inf]),
                maxfev=40000)
            err = np.sqrt(np.diag(cov))
            resid = y[ok] - model(t[ok], *p)
            chi2 = float(np.sum((resid / ye[ok]) ** 2))
            out["fits"][lab] = {
                "A": float(p[0]), "A_err": float(err[0]),
                "T1": float(p[1]), "T1_err": float(err[1]),
                "C_inf": float(p[2]), "C_inf_err": float(err[2]),
                "chi2": chi2, "dof": int(ok.sum() - 3),
                "n_points": int(ok.sum()),
            }
        except Exception:
            print(f"  fit failed: spin_contrast_{lab}")

    d = np.asarray(raw_data["delta_spin_contrast_mean"], dtype=float)
    de = np.asarray(raw_data["delta_spin_contrast_ste"], dtype=float)
    ok = np.isfinite(d) & np.isfinite(de) & (de > 0)
    if int(ok.sum()) > 2:
        w = 1.0 / de[ok] ** 2
        const = float(np.sum(w * d[ok]) / np.sum(w))
        chi2 = float(np.sum(w * (d[ok] - const) ** 2))
        dof = int(ok.sum() - 1)
        out["flat"] = {"const": const, "chi2": chi2, "dof": dof,
                       "red_chi2": chi2 / max(dof, 1)}

    probes = np.asarray(raw_data["probe_ns_list"], dtype=float)
    if np.any(probes == 0):
        z = int(np.flatnonzero(probes == 0)[0])
        if np.isfinite(d[z]) and np.isfinite(de[z]) and de[z] > 0:
            out["null"] = {"dC": float(d[z]), "dC_ste": float(de[z]),
                           "sigma": float(abs(d[z]) / de[z])}

    if verbose:
        _print_fit(raw_data, out)
    return out


def _print_fit(raw_data, out):
    print("\n" + "=" * 68)
    print(f"PROBE SWEEP FIT   lambda = {raw_data['wavelength_nm']:.2f} nm   "
          f"cycles = {raw_data.get('cycles_completed')}/"
          f"{raw_data.get('num_cycles')}")
    print("=" * 68)

    if out["null"] is not None:
        n = out["null"]
        verdict = ("consistent with zero" if n["sigma"] < 3
                   else "NOT consistent with zero")
        print(f"  NULL POINT (probe_ns = 0): dC = {n['dC'] * 100:+.4f} +/- "
              f"{n['dC_ste'] * 100:.4f} pp  ({n['sigma']:.1f} sigma) "
              f"-- {verdict}")
        if n["sigma"] >= 3:
            print("    The Ti:sapph AOM never opens at probe_ns = 0, so a "
                  "nonzero dC here is instrumental: AOM electrical pickup "
                  "into the PD, a baseline/normalisation error, or a "
                  "gate-assignment rotation. Fix this before interpreting "
                  "anything else in the sweep.")
        print()

    for lab in ("off", "on"):
        f = out["fits"].get(lab)
        if not f:
            continue
        red = f["chi2"] / max(f["dof"], 1)
        print(f"  Ti:sapph {lab.upper():3s}  T1 = {f['T1'] * 1e3:.4f} +/- "
              f"{f['T1_err'] * 1e3:.4f} ms   A = {f['A'] * 100:+.4f} pp   "
              f"C_inf = {f['C_inf'] * 100:+.4f} pp   chi2/dof = {red:.2f}")

    fo, fn = out["fits"].get("off"), out["fits"].get("on")
    if fo and fn and fo["T1"] > 0 and fn["T1"] > 0:
        ratio = fn["T1"] / fo["T1"]
        rerr = ratio * float(np.hypot(fn["T1_err"] / fn["T1"],
                                      fo["T1_err"] / fo["T1"]))
        sig = abs(ratio - 1.0) / rerr if rerr > 0 else np.inf
        print(f"\n  T1(on)/T1(off) = {ratio:.4f} +/- {rerr:.4f}   "
              f"({sig:.1f} sigma from unity)")

    if out["flat"]:
        fl = out["flat"]
        print(f"\n  constant-dC hypothesis: dC = {fl['const'] * 100:+.4f} pp, "
              f"chi2/dof = {fl['red_chi2']:.2f} ({fl['dof']} dof)")
        if fl["red_chi2"] < 1.5:
            print("    -> dC is CONSISTENT WITH CONSTANT. It does not build "
                  "up during the probe, so this is not a probe-interval "
                  "mechanism. Check leakage and thermal before going further.")
        else:
            print("    -> dC VARIES with probe duration, i.e. the effect "
                  "accumulates during the dark interval. Compare the two T1s "
                  "above.")
    print("=" * 68 + "\n")


def replot_from_loaded(raw_data):
    """Redraw a saved sweep."""
    probes = np.asarray(raw_data["probe_ns_list"], dtype=np.int64)
    fig, axes = _build_figure(probes, float(raw_data["wavelength_nm"]))
    metrics = {k: np.asarray(raw_data[f"{k}_per_cycle"], dtype=float)
               for k in METRIC_KEYS}
    extras = {k: np.asarray(raw_data[f"{k}_per_cycle"], dtype=float)
              for k in ("leakage_probe_v", "leakage_tail_v")}
    gates = {k: np.asarray(raw_data[f"{k}_per_cycle"], dtype=float)
             for k in CANON_LABELS}
    _update_figure(axes, probes, gates, metrics, extras)
    return fig


def plot_burst_shapes(raw_data, probe_ns=None):
    """The frozen windows drawn on the mean burst, per probe point.

    Worth one look before trusting a sweep: it confirms the windows primed at
    the longest probe still sit on the response at the shortest.
    """
    probes = np.asarray(raw_data["probe_ns_list"], dtype=np.int64)
    shapes = np.asarray(raw_data["burst_shapes"], dtype=float)
    idx = (list(range(probes.size)) if probe_ns is None
           else [int(np.flatnonzero(probes == int(p))[0]) for p in
                 np.atleast_1d(probe_ns)])

    b0, b1 = raw_data["burst_window_bump"]
    s0, s1 = raw_data["burst_window_base"]
    p0, p1 = raw_data["burst_window_pre"]

    fig, axs = plt.subplots(len(idx), 1, figsize=(8, 2.4 * len(idx)),
                            sharex=True, squeeze=False)
    for ax, i in zip(axs[:, 0], idx):
        for g in range(N_GATES):
            ax.plot(np.arange(shapes.shape[-1]), shapes[i, g],
                    drawstyle="steps-mid", lw=1.0, label=GATE_LABELS[g])
        ax.axvspan(b0 - 0.5, b1 - 0.5, color="tab:green", alpha=0.15)
        ax.axvspan(s0 - 0.5, s1 - 0.5, color="tab:gray", alpha=0.15)
        ax.axvspan(p0 - 0.5, p1 - 0.5, color="tab:purple", alpha=0.12)
        ax.set_ylabel(f"{probes[i]} ns", fontsize=8)
        ax.grid(True, ls="--", alpha=0.4)
    axs[0, 0].legend(fontsize=7, ncol=4)
    axs[-1, 0].set_xlabel("sample within burst (µs from trigger edge)")
    plt.tight_layout()
    return fig


def null_test_options():
    """Null tests, strongest first. (1) runs as part of every sweep."""
    print("""
1. probe_ns = 0  -- INCLUDED IN THE SWEEP BY DEFAULT.
   The Ti:sapph AOM never opens, so dC must be zero. Strongest test available
   and it is the cheapest point in the sweep, because block_ns is at its floor
   there. A nonzero dC here means AOM electrical pickup into the PD, a
   baseline/normalisation error, or a gate-assignment rotation.

2. TI:SAPPH SHUTTER CLOSED at a long probe.
   Separates optical from electrical. Test (1) leaves the AOM drive off
   entirely; this leaves it switching with no light reaching the sample. If
   (1) passes and this fails, the AOM is putting light on the sample when it
   should not.

3. MW OFF IN BOTH ARMS.
   Both arms prepared in ms=0, so there is no spin contrast to modify and dC
   must vanish. Tests that the effect is genuinely spin-dependent rather than
   a two-arm normalisation artifact. Needs a sequence edit.

4. ALT_FULL_CYCLE (alt_mode=5) instead of ALT_PER_REP.
   Alternates the microwave as well as the Ti:sapph, so a gate-assignment or
   MW-arm asymmetry shows up as a difference between the A/B and C/D pattern
   groups. Costs nothing but a longer period.

5. FAR-DETUNED WAVELENGTH at the same power.
   Weak here -- the response was flat across 800-917 nm, so "far detuned" may
   not be far enough to act as a null.
""")


if __name__ == "__main__":
    p = build_probe_list_ns(probe_min_ns=1_000, probe_max_ns=5_000_000,
                            num_steps=10)
    print("probe ns:", p.tolist())
    print("probe us:", (p / 1e3).round(2).tolist())
    print("\n(gate spacing, period and the time estimate all come from the "
          "sequence itself at run time -- there is no hardcoded block floor "
          "in this file.)")
    null_test_options()







# ####lets see who is smarter, claude or gpt

# # -*- coding: utf-8 -*-
# """
# confocal_resonance_singlet_probe_sweep_pd

# Ti:sapph probe-duration sweep at a single wavelength, PD + DAQ6510 readout.

# Drives resonance_tisapph_singlet_scan_pd.py DIRECTLY. It shares the sequence
# file and the acquisition primitives with confocal_resonance_singlet_scan_pd,
# but it does not call that module's main().


# WHY THIS IS A SEPARATE ROUTINE INSTEAD OF A WRAPPER
# ---------------------------------------------------
# The previous version called main() once per probe point per cycle. With 11
# points and 12 cycles that is 132 complete wavelength scans, and every one of
# them:

#   * ran dm.get_file_path(__file__, ...) with __file__ bound to the SCAN
#     module, so the data landed in the scan routine's folder rather than this
#     one's;
#   * wrote its own per-run files, which is what filled per_run with 132+
#     unrecognisable single-point scans;
#   * re-opened every server, re-primed, re-derived arm sizing, re-set the
#     Ti:sapph and the signal generator, and re-printed a full scan banner --
#     per point.

# None of that is a bug in main(). main() is a wavelength scan and it saves like
# one. The bug was asking it to be a subroutine. So this file owns its own
# acquisition loop and writes exactly ONE data file, rewritten in place after
# each cycle so an interrupt still leaves usable data.


# WHAT IS MEASURED
# ----------------
# Inside a block the probe interval is a DARK WAIT between spin preparation and
# readout -- the Ti:sapph is on during it only for the ON gates. So sweeping
# probe_ns sweeps that wait, and:

#     spin_contrast_off(t)  decays with the INTRINSIC T1
#     spin_contrast_on(t)   decays with T1 under Ti:sapph illumination

# and the ratio T1(on)/T1(off) is the physics. delta_spin_contrast(t) is how
# much the Ti:sapph changed the contrast after waiting t.


# WINDOW FREEZING, AND WHY IT IS SOUND HERE
# ------------------------------------------
# From plan_timing():

#     burst_samples = pre_ns//SAMPLE_NS + ceil(readout_ns/SAMPLE_NS)
#                     + post_ns//SAMPLE_NS

# probe_ns does not appear. The burst is anchored to the trigger edge, which
# sits pre_ns before the readout, so every probe value produces an identically
# shaped burst. That makes ONE set of windows valid across the whole sweep,
# which matters because _prime()'s own docstring explains that re-deriving
# windows per point lets the window follow the signal and biases every ratio --
# tolerable when you only ask "is the response still there", fatal when the
# SHAPE of response-vs-probe is the measurement.

# This routine primes once, at the longest probe, then asserts on every
# subsequent load that burst_samples has not moved. If it ever does, the frozen
# windows would be silently wrong, so that is an error rather than a warning.


# THE REAL RISK: GATE SPACING, NOT PROBE LENGTH
# ----------------------------------------------
# gate_spacing_ns == block_ns == probe_ns + (everything else in a block). At the
# 1 ms default the probe is ~98% of the block, so "gate spacing is ~probe_ns" is
# true there. As the probe shrinks the block is floored by pol + two transients
# + the pi pulse + gap + readout + tail, and spacing bottoms out.

# confocal_resonance_singlet_scan_pd sets MIN_SAFE_GATE_SPACING_NS = 100_000,
# below which the DAQ trigger model may not re-arm between gates. Most short
# probe points sit below that. This routine therefore:

#   * computes gate spacing for EVERY point up front from the sequence's own
#     returned plan -- measured, not a hardcoded floor constant;
#   * runs a re-arm preflight at the SHORTEST probe before committing hours;
#   * counts discarded arms per point and refuses to average a point that lost
#     too many.

# probe_ns = 0 is legal and is the null point: the AOM never opens, so the
# Ti:sapph cannot do anything and delta_spin_contrast must be zero. It is also
# one of the cheapest points in the sweep. Keep it in.


# ONE DEGRADED DIAGNOSTIC AT SHORT PROBE
# ---------------------------------------
# The pre-window spans [readout_start - pre_ns, readout_start], of which the
# first (pre_ns - gap_ns) is meant to sit inside the probe. Once
# probe_ns < pre_ns - gap_ns it reaches back past the probe into the transient,
# so leakage_probe_v stops meaning "leakage during the probe" at those points.
# The CONTRAST is unaffected -- that comes from the bump and base windows -- and
# pre_ns is deliberately NOT shortened for short probes, because changing it
# would change burst_samples and break window freezing. Affected points are
# flagged in the printout and in the saved file.


# RUN-TIME PATCH NOTES (changes marked [PATCH] in the code)
# ---------------------------------------------------------
# The printed time estimate is pulse-streamer time only. Real wall time per
# point per cycle is roughly

#     streamer time + (arms per point) x (fixed cost per DAQ arm)

# and the second term does not shrink with the probe, so a sweep of short
# probes is almost entirely overhead. At the short end it can be far worse: a
# point whose gate spacing is too short for the trigger model to re-arm drops
# edges, and every one of its arms then sits until the read timeout -- on
# every cycle -- before being thrown away.

#   * per-point and per-cycle timing printout, cost per arm, real ETA
#     (profile=True)
#   * re-arm preflight at EVERY point below MIN_SAFE_GATE_SPACING_NS, at the
#     size of a production arm; failures are dropped (drop_failed_rearm=True)
#     instead of being measured anyway
#   * check_rearm() no longer leaks its 10 s timeout into the sweep; the read
#     timeout is now sized per point from the arm duration, so larger arms
#     (fewer DAQ round trips) are safe
#   * the timestamp/edge check runs at the shortest probe, not at whichever
#     point the random order happened to put first
#   * cycles_completed no longer counts a cycle interrupted part-way
#   * replot_from_loaded() no longer raises KeyError: 'brightness'

# max_samples_per_arm is capped at 12,000 by the hardware, so the remaining
# levers are the fixed cost per arm (inside the DAQ driver / acquire_point)
# and fewer samples per rep (e.g. a shorter post_ns), which fits more reps
# into each 12,000-sample arm.

# @author: rewritten from the wrapper version
# """

# import time
# import traceback

# import matplotlib.pyplot as plt
# import numpy as np

# import utils.kplotlib as kpl
# import utils.tool_belt as tb
# from utils import data_manager as dm
# from utils.constants import VirtualLaserKey

# # Primitives only -- deliberately NOT main(). The leading-underscore names are
# # private to the scan module; they are imported here because this routine is a
# # sibling that shares its acquisition stack, and duplicating them would be far
# # worse than coupling to them.
# from majorroutines.confocal.confocal_resonance_singlet_scan_pd import (
#     ALT_FIXED_A,
#     ALT_FIXED_B,
#     ALT_PER_REP,
#     CANON_LABELS,
#     GATE_LABELS,
#     N_GATES,
#     OFF_GATES,
#     ON_GATES,
#     PATTERN_LABELS,
#     SAMPLE_NS,
#     SEQ_NAME,
#     _arm_sizing,
#     _compute_all_metrics,
#     _describe_windows,
#     _get_pulse_duration_ns,
#     _nanmean_ste,
#     _prime,
#     acquire_point,
#     build_seq_args,
#     get_digitizer,
#     plan_from_seq_ret,
# )

# # Mirrors the scan module's constant. Below this the DAQ trigger model may not
# # return to WAIT between gates.
# MIN_SAFE_GATE_SPACING_NS = 100_000

# # A point that lost more than this fraction of its arms is not averaged -- a
# # partially-dropped point is biased, not merely noisy, because the arms that
# # survive are the ones that happened to re-arm in time.
# MAX_BAD_ARM_FRACTION = 0.25

# # Metrics derived per cycle from that cycle's four gate levels.
# METRIC_KEYS = (
#     "ms0_response", "ms1_response", "delta_response",
#     "spin_contrast_off", "spin_contrast_on", "delta_spin_contrast",
# )
# EXTRA_KEYS = (
#     "differential", "common", "brightness", "snr_per_rep",
#     "bad_arms", "n_reps_used",
#     "leakage_probe_v", "leakage_gap_v", "leakage_tail_v",
# )


# # ======================================================================
# # PROBE LIST
# # ======================================================================


# def build_probe_list_ns(probe_ns_list=None, probe_min_ns=1_000,
#                         probe_max_ns=5_000_000, num_steps=10,
#                         log_spacing=True, include_zero=True, extra=()):
#     """The probe durations to sweep, on the pulse streamer's 8 ns grid.

#     Pass probe_ns_list explicitly once T1 is roughly known, so points land
#     where the hypotheses actually differ rather than spread evenly over
#     decades. Otherwise a log-spaced list is built, which is the right default
#     for a decay you have not measured yet.

#     include_zero prepends the null point. Keep it: it costs the least of any
#     point in the sweep and it is the measurement that tells you whether the
#     whole effect is real.
#     """
#     if probe_ns_list is not None:
#         p = np.asarray(probe_ns_list, dtype=float).ravel()
#     elif log_spacing:
#         p = np.logspace(np.log10(float(probe_min_ns)),
#                         np.log10(float(probe_max_ns)), int(num_steps))
#     else:
#         p = np.linspace(float(probe_min_ns), float(probe_max_ns),
#                         int(num_steps))
#     if extra:
#         p = np.concatenate([p, np.asarray(extra, dtype=float).ravel()])

#     p = np.rint(p).astype(np.int64)
#     p = (p // 8) * 8                       # pulse streamer 8 ns grid
#     p = p[p > 0]
#     if include_zero:
#         p = np.concatenate([np.array([0], dtype=np.int64), p])
#     return np.unique(p)


# # ======================================================================
# # SETUP -- one stream_load per probe, up front
# # ======================================================================


# def survey_probe_points(pulsegen_server, probes_ns, seq_arg_builder):
#     """Load the sequence at every probe value and collect the real plans.

#     Done BEFORE any data is taken so the whole sweep can be costed and
#     sanity-checked in one printout. It also removes the need for a hardcoded
#     block-floor constant: the floor is simply block_ns at the shortest probe,
#     read back from the sequence rather than guessed.
#     """
#     plans = []
#     for probe in probes_ns:
#         args = seq_arg_builder(int(probe))
#         ret = pulsegen_server.stream_load(SEQ_NAME, tb.encode_seq_args(args))
#         plan = plan_from_seq_ret(ret)
#         if plan is None:
#             raise RuntimeError(f"{SEQ_NAME} returned no timing breakdown "
#                                f"at probe_ns={probe}")
#         plans.append(plan)
#     return plans


# def _check_plans_consistent(plans, probes_ns):
#     """Every plan must agree on burst geometry, or freezing is invalid."""
#     ref = plans[0]
#     for probe, plan in zip(probes_ns, plans):
#         for key in ("burst_samples", "pre_ns", "post_ns", "gap_ns",
#                     "readout_ns", "n_blocks", "alt_mode",
#                     "trig_guard_samples", "probe_window_samples"):
#             if int(plan[key]) != int(ref[key]):
#                 raise RuntimeError(
#                     f"{key} changed with probe_ns ({ref[key]} at "
#                     f"probe={probes_ns[0]} vs {plan[key]} at probe={probe}). "
#                     f"Frozen windows would be wrong for part of the sweep. "
#                     f"This routine's core assumption is that burst geometry "
#                     f"is independent of probe_ns -- if the sequence changed, "
#                     f"re-check plan_timing() before running.")


# def _report_points(probes_ns, plans, num_reps, num_cycles, rpp,
#                    arms_per_point=None):
#     """The table worth reading before committing hours to a sweep."""
#     block0 = int(plans[0]["block_ns"]) - int(probes_ns[0])
#     pre_ns = int(plans[0]["pre_ns"])
#     gap_ns = int(plans[0]["gap_ns"])
#     probe_win_ns = pre_ns - gap_ns

#     print(f"\nblock floor (everything except the probe) = {block0} ns "
#           f"= {block0 * 1e-3:.1f} us  [measured from the sequence, not assumed]")
#     print(f"gate spacing cannot go below that however short the probe is.\n")
#     print(f"{'probe_ns':>10} {'probe_us':>9} {'spacing_us':>11} "
#           f"{'period_ms':>10} {'point_s':>8}  flags")
#     print("-" * 68)

#     point_s = []
#     risky = []
#     degraded = []
#     for probe, plan in zip(probes_ns, plans):
#         spacing = int(plan["gate_spacing_ns"])
#         period = int(plan["period_ns"])
#         t = (int(num_reps) / rpp) * period * 1e-9
#         point_s.append(t)
#         flags = []
#         if spacing < MIN_SAFE_GATE_SPACING_NS:
#             flags.append("RE-ARM?")
#             risky.append(int(probe))
#         if 0 < int(probe) < probe_win_ns:
#             flags.append("leak-diag")
#             degraded.append(int(probe))
#         if int(probe) == 0:
#             flags.append("null point")
#         print(f"{int(probe):>10} {probe * 1e-3:>9.2f} {spacing * 1e-3:>11.2f} "
#               f"{period * 1e-6:>10.4f} {t:>8.2f}  {' '.join(flags)}")

#     total_s = float(np.sum(point_s)) * int(num_cycles)
#     print("-" * 68)
#     # [PATCH] Say plainly what this number is. It is the time the pulse
#     # streamer spends running and nothing else -- no DAQ arming, waiting,
#     # transfer or sequence loads -- and at short probe those dominate.
#     print(f"{len(probes_ns)} points x {num_cycles} cycles x {num_reps} reps "
#           f"= {total_s / 3600:.2f} h of PULSE-STREAMER time")
#     if arms_per_point:
#         n_arms = len(probes_ns) * int(arms_per_point) * int(num_cycles)
#         print(f"  + {n_arms} DAQ arm/readout round trips "
#               f"({arms_per_point}/point), NOT included above. Their fixed "
#               f"cost does not shrink with the probe, so at short probe it, "
#               f"not the probe, sets the run time. The measured cost per arm "
#               f"is printed after cycle 1.")

#     if risky:
#         print(f"\n*** {len(risky)} point(s) have gate spacing below the "
#               f"{MIN_SAFE_GATE_SPACING_NS * 1e-3:.0f} us the scan module "
#               f"considers safe: {risky}")
#         print(f"    The re-arm preflight below tests each of them with one "
#               f"production-sized arm. Points that fail are dropped "
#               f"(drop_failed_rearm=True); measured anyway, every arm there "
#               f"would sit until the read timeout, every cycle. Alternatives: "
#               f"lengthen the block, or the free-running + fold scheme in "
#               f"spin_contrast_simple_pd.py.")
#     if degraded:
#         print(f"\nNOTE: at {degraded} the pre-window reaches back past the "
#               f"{probe_win_ns} ns probe window into the transient, so "
#               f"leakage_probe_v is not a probe-leakage number there. Contrast "
#               f"is unaffected.")
#     return point_s, risky, degraded


# def check_rearm(dig, pulsegen_server, plan, seq_args_string, num_reps=64,
#                 verbose=True):
#     """Does the trigger model keep up at this gate spacing?

#     Run before committing to the sweep. A short capture is enough: if edges
#     are being dropped, they are dropped immediately. Cheap insurance against
#     discovering it six hours in.

#     [PATCH] dig.timeout_s is restored afterwards -- it used to stay at the
#     value set here for the rest of the sweep. A read that RAISES (rather than
#     returning short) counts as a failed check instead of aborting the run.
#     One line per call, so it can be run at every risky point.
#     """
#     burst = int(plan["burst_samples"])
#     n_blocks = int(plan["n_blocks"])
#     rpp = int(plan["reps_per_period"])
#     n_periods = max(1, int(num_reps) // rpp)
#     expected = n_blocks * n_periods

#     old_timeout = getattr(dig, "timeout_s", None)
#     traces, err = None, None
#     try:
#         pulsegen_server.stream_load(SEQ_NAME, seq_args_string)
#         dig.timeout_s = float(max(10.0, 4.0 * n_periods * plan["period_ns"]
#                                   * 1e-9))
#         dig.arm(num_triggers=expected, samples_per_trigger=burst)
#         pulsegen_server.stream_start(int(n_periods))
#         try:
#             traces = dig.read_traces()
#         except Exception as exc:              # a raising timeout = a failure
#             err = exc
#     finally:
#         if old_timeout is not None:
#             dig.timeout_s = old_timeout

#     got = 0 if traces is None else int(traces.shape[0])
#     ok = (got == expected)
#     if verbose:
#         verdict = "OK" if ok else "EDGES DROPPED"
#         if err is not None:
#             verdict += f"  ({type(err).__name__}: {err})"
#         print(f"  probe_ns={int(plan['probe_ns']):>9d}  spacing "
#               f"{plan['gate_spacing_ns'] * 1e-3:8.1f} us  expected {expected} "
#               f"bursts, got {got}  -> {verdict}")
#     return ok, got, expected


# # ======================================================================
# # PROFILING  [PATCH]
# # ======================================================================


# class _TimedProxy:
#     """Transparent wrapper that times selected method calls.

#     Wraps the digitizer and the pulse-streamer server so every point can
#     report where its wall-clock time went -- sequence load, DAQ arming, and
#     waiting + transfer inside read_traces -- without touching the scan
#     module. Every other attribute read or write (want_rel, timeout_s, ...)
#     passes straight through to the wrapped object. main(profile=False)
#     turns it off.
#     """

#     def __init__(self, obj, methods):
#         object.__setattr__(self, "_tp_obj", obj)
#         object.__setattr__(self, "_tp_methods", frozenset(methods))
#         object.__setattr__(self, "_tp_t", {m: 0.0 for m in methods})
#         object.__setattr__(self, "_tp_n", {m: 0 for m in methods})

#     def __getattr__(self, name):
#         attr = getattr(self._tp_obj, name)
#         if name not in self._tp_methods or not callable(attr):
#             return attr

#         def timed(*args, **kwargs):
#             t_start = time.perf_counter()
#             try:
#                 return attr(*args, **kwargs)
#             finally:
#                 self._tp_t[name] += time.perf_counter() - t_start
#                 self._tp_n[name] += 1
#         return timed

#     def __setattr__(self, name, value):
#         setattr(self._tp_obj, name, value)

#     def _tp_reset(self):
#         for m in self._tp_methods:
#             self._tp_t[m] = 0.0
#             self._tp_n[m] = 0


# def _timing_line(wall_s, streamer_s, dig=None, pg=None):
#     """One line per point: wall time against the time the streamer ran.

#     read_traces includes the streamer's own run time (data cannot arrive
#     before the sequence has played), so read minus streamer is the waiting,
#     polling and transfer cost.
#     """
#     s = f"      time {wall_s:7.2f} s  vs  {streamer_s:6.3f} s of streamer"
#     if streamer_s > 0:
#         s += f"  (x{wall_s / streamer_s:.0f})"
#     if dig is not None and pg is not None:
#         load, start = pg._tp_t["stream_load"], pg._tp_t["stream_start"]
#         arm, read = dig._tp_t["arm"], dig._tp_t["read_traces"]
#         other = wall_s - load - start - arm - read
#         s += (f"  | load {load:.2f}  arm {arm:.2f} ({dig._tp_n['arm']}x)  "
#               f"read {read:.2f} ({dig._tp_n['read_traces']}x)  "
#               f"start {start:.2f}  other {other:.2f}")
#     return s


# def _print_cycle_timing(cyc, acq_s, cycle_walls, streamer_s, load_s, n_arms,
#                         num_cycles, partial=False):
#     """Where one cycle's time went, and an ETA based on it."""
#     overhead = acq_s - streamer_s - load_s
#     per_arm = overhead / n_arms if n_arms else float("nan")
#     frac = 100.0 * streamer_s / acq_s if acq_s > 0 else float("nan")
#     tag = " (partial)" if partial else ""
#     print(f"  --- cycle {cyc + 1} timing{tag}: {acq_s:.1f} s acquiring, of "
#           f"which {streamer_s:.1f} s ({frac:.0f}%) is the pulse streamer "
#           f"running")
#     print(f"      sequence loads {load_s:.1f} s | {n_arms} DAQ arms -> "
#           f"{per_arm:.2f} s of fixed cost per arm | plot+save "
#           f"{cycle_walls[-1] - acq_s:.1f} s")
#     remaining = int(num_cycles) - (cyc + 1)
#     if remaining > 0 and not partial:
#         eta = remaining * float(np.mean(cycle_walls))
#         print(f"      ETA {eta / 3600:.2f} h for the remaining {remaining} "
#               f"cycle(s)")


# # ======================================================================
# # ONE POINT
# # ======================================================================


# def _levels_from_result(res):
#     """acquire_point result -> four canonical gate levels plus diagnostics.

#     res["vals"] is already in CANON_LABELS order; acquire_point permutes each
#     repetition by its own Ti:sapph pattern, so nothing here needs to know the
#     wiring.
#     """
#     v = res["vals"]
#     means = np.nanmean(v, axis=0)
#     out = {CANON_LABELS[i]: float(means[i]) for i in range(N_GATES)}

#     # Paired per-repetition differencing: all four gates of one repetition sit
#     # inside the same block, so common-mode drift cancels here rather than
#     # averaging in.
#     with np.errstate(divide="ignore", invalid="ignore"):
#         d0 = (v[:, 1] - v[:, 0]) / v[:, 0]
#         d1 = (v[:, 3] - v[:, 2]) / v[:, 2]
#     raw_d0 = v[:, 1] - v[:, 0]
#     snr = np.nan
#     if raw_d0.size > 1 and np.nanstd(raw_d0, ddof=1) > 0:
#         snr = float(np.nanmean(raw_d0) / np.nanstd(raw_d0, ddof=1))

#     pre_lv = np.nanmean(res["pre"], axis=0)
#     base_lv = np.nanmean(res["base"], axis=0)
#     gap_lv = np.nanmean(res["gap"], axis=0)

#     out.update({
#         "n_reps_used": int(v.shape[0]),
#         "snr_per_rep": snr,
#         "paired_delta": float(np.nanmean(d1 - d0)),
#         "leakage_probe_v": float(np.mean(pre_lv[ON_GATES])
#                                  - np.mean(pre_lv[OFF_GATES])),
#         "leakage_gap_v": float(np.mean(gap_lv[ON_GATES])
#                                - np.mean(gap_lv[OFF_GATES])),
#         "leakage_tail_v": float(np.mean(base_lv[ON_GATES])
#                                 - np.mean(base_lv[OFF_GATES])),
#         "gate_std": np.nanstd(v, axis=0, ddof=1) if v.shape[0] > 1
#         else np.zeros(N_GATES),
#         "burst_avg": res["burst_avg"],
#         "pattern_levels": _pattern_levels(res, v),
#     })
#     return out


# def _pattern_levels(res, v):
#     """Gate levels split by Ti:sapph pattern -- the point of alternating.

#     resp(A) = true + leakage + drift,  resp(B) = true + leakage - drift
#     so the half-difference IS the drift. Kept per point so a probe-dependent
#     trend can be checked against it.
#     """
#     pat = res.get("pattern")
#     out = np.full((len(PATTERN_LABELS), N_GATES), np.nan)
#     if pat is None:
#         return out
#     pat = np.asarray(pat)
#     for g in range(len(PATTERN_LABELS)):
#         sel = pat == g
#         if sel.any():
#             out[g] = np.nanmean(v[sel], axis=0)
#     return out


# def _metrics_from_levels(lv):
#     m = _compute_all_metrics(lv["ms0_off"], lv["ms0_on"],
#                              lv["ms1_off"], lv["ms1_on"])
#     r0 = float(m["ms0_response"])
#     r1 = float(m["ms1_response"])
#     tot_off = lv["ms0_off"] + lv["ms1_off"]
#     tot_on = lv["ms0_on"] + lv["ms1_on"]
#     out = {k: float(m[k]) for k in METRIC_KEYS}
#     out["differential"] = 0.5 * (r0 - r1)
#     out["common"] = 0.5 * (r0 + r1)
#     out["brightness"] = ((tot_on - tot_off) / tot_off
#                          if tot_off else np.nan)
#     return out


# # ======================================================================
# # THE SWEEP
# # ======================================================================


# def main(
#     nv_sig,
#     wavelength_nm,
#     probe_list_ns=None,
#     num_reps=4096,
#     num_cycles=12,
#     uwave_ind=0,
#     uwave_freq_ghz=None,
#     uwave_power_dbm=None,
#     readout_ns=1000,
#     pol_ns=None,
#     pre_ns=5000,
#     post_ns=10000,
#     gap_ns=1000,
#     trig_trim_ns=0,
#     alt_mode=ALT_PER_REP,
#     # ---- PD / DAQ ----
#     vrange=1.0,
#     srate=1_000_000,
#     offset_v=0.0,
#     pd_sign=None,
#     digitizer=None,
#     reps_per_arm=None,
#     max_samples_per_arm=12_000,
#     baseline_mode="tail",
#     window_override=None,
#     prime_reps=64,
#     check_edges="first",
#     # ---- run control ----
#     settle_s=0.0,
#     skip_unsafe_spacing=False,
#     do_rearm_check=True,
#     drop_failed_rearm=True,
#     profile=True,
#     do_plot=True,
#     do_save=True,
#     do_fit=True,
# ):
#     """Interleaved, window-frozen Ti:sapph probe-duration sweep.

#     num_cycles is the statistics knob, not num_reps. Each cycle visits every
#     probe point once in a fresh random order, so slow drift lands on the probe
#     axis as noise rather than as a trend. Error bars come from scatter ACROSS
#     cycles, which is the noise that actually limits this apparatus -- in the
#     wavelength scans run-to-run scatter exceeded shot noise by a large factor,
#     so within-point error bars alone understate the spread.

#     Args:
#         wavelength_nm: fixed for the whole sweep. Run at the wavelength where
#             the wavelength scan showed the largest delta_response.
#         probe_list_ns: from build_probe_list_ns(). Include 0, the null point.
#         num_reps: repetitions per probe point per cycle.
#         num_cycles: how many interleaved passes. Below ~6 the cycle-to-cycle
#             error bars are themselves poorly determined.
#         skip_unsafe_spacing: drop points whose gate spacing is below
#             MIN_SAFE_GATE_SPACING_NS instead of measuring them. Off by
#             default, because the preflight tests whether they actually fail
#             rather than assuming it.
#         drop_failed_rearm: [PATCH] the preflight now runs at EVERY point
#             below MIN_SAFE_GATE_SPACING_NS, with one production-sized arm,
#             and points that drop edges are removed. Measured anyway, such a
#             point costs (arms/point x read timeout) per cycle -- e.g.
#             23 x 10 s ~ 4 min, ~46 min over 12 cycles -- and yields little
#             or nothing that survives MAX_BAD_ARM_FRACTION.
#         profile: [PATCH] print per-point and per-cycle timing: wall time vs.
#             streamer time, the sequence-load / DAQ-arm / DAQ-read split,
#             fixed cost per arm, and an ETA.
#         settle_s: the Ti:sapph does not move during this sweep, so there is
#             nothing to settle. Default 0.

#     Returns the same dict that is saved.
#     """
#     tb.reset_cfm()
#     kpl.init_kplotlib()

#     # -------------------- servers --------------------
#     pulsegen_server = tb.get_server_pulse_streamer()
#     dig = digitizer or get_digitizer(vrange=vrange, srate=srate,
#                                      offset_v=offset_v)
#     tisapph = tb.get_server_tisapph()
#     sig_gen = tb.get_server_sig_gen(int(uwave_ind))
#     vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))
#     # [PATCH] The digitizer's own read timeout, captured before anything here
#     # changes it, so it is restored at the end and never shortened.
#     base_timeout_s = getattr(dig, "timeout_s", None)

#     if uwave_freq_ghz is None:
#         uwave_freq_ghz = float(vsg["frequency"])
#     if uwave_power_dbm is None:
#         uwave_power_dbm = float(vsg["uwave_power"])

#     readout_vkey = VirtualLaserKey.SPIN_READOUT
#     spin_pol_vkey = VirtualLaserKey.SPIN_POL
#     if pol_ns is None:
#         pol_ns = _get_pulse_duration_ns(
#             nv_sig, spin_pol_vkey,
#             tb.get_virtual_laser_dict(spin_pol_vkey)["duration"])
#     pol_ns, readout_ns = int(pol_ns), int(readout_ns)

#     def seq_args_for(probe_ns):
#         return build_seq_args(pol_ns, int(probe_ns), readout_ns, uwave_ind,
#                               spin_pol_vkey, readout_vkey, pre_ns, post_ns,
#                               trig_trim_ns=trig_trim_ns, gap_ns=gap_ns,
#                               alt_mode=alt_mode)

#     # -------------------- probe points --------------------
#     if probe_list_ns is None:
#         probe_list_ns = build_probe_list_ns()
#     probes = np.asarray(probe_list_ns, dtype=np.int64).ravel()
#     probes = np.unique(probes)
#     if probes.size == 0:
#         raise ValueError("probe_list_ns is empty")

#     print("=" * 68)
#     print(f"Ti:sapph PROBE-DURATION SWEEP at {wavelength_nm:.3f} nm")
#     print("=" * 68)
#     print(f"seq file  = {SEQ_NAME}")
#     print(f"freq      = {uwave_freq_ghz} GHz   power = {uwave_power_dbm} dBm")
#     print(f"pol       = {pol_ns} ns   read = {readout_ns} ns   "
#           f"gap = {gap_ns} ns")

#     plans = survey_probe_points(pulsegen_server, probes, seq_args_for)
#     _check_plans_consistent(plans, probes)

#     ref_plan = plans[0]
#     burst = int(ref_plan["burst_samples"])
#     rpp = int(ref_plan["reps_per_period"])
#     if int(num_reps) % rpp:
#         num_reps = max(rpp, (int(num_reps) // rpp) * rpp)
#         print(f"num_reps rounded to {num_reps} so each Ti:sapph pattern gets "
#               f"the same count ({rpp} repetitions per streamer period)")

#     # Same burst at every point, so arm sizing is computed ONCE and is
#     # identical across the sweep -- one less thing that can differ between
#     # points being compared.
#     reps_per_arm, samples_per_arm = _arm_sizing(
#         num_reps, burst, reps_per_arm, max_samples_per_arm, rpp)
#     arms_per_point = int(np.ceil(int(num_reps) / reps_per_arm))
#     print(f"burst     = {burst} samples/gate, {N_GATES * burst} samples/rep "
#           f"(identical at every probe -- this is what lets windows freeze)")
#     print(f"arms      = {reps_per_arm} reps/arm ({samples_per_arm} samples), "
#           f"{arms_per_point} arm(s)/point")

#     point_s, risky, degraded = _report_points(
#         probes, plans, num_reps, num_cycles, rpp,
#         arms_per_point=arms_per_point)

#     if skip_unsafe_spacing and risky:
#         keep = np.array([int(p["gate_spacing_ns"]) >= MIN_SAFE_GATE_SPACING_NS
#                          for p in plans])
#         print(f"\nskip_unsafe_spacing=True -> dropping {int((~keep).sum())} "
#               f"point(s)")
#         probes = probes[keep]
#         plans = [p for p, k in zip(plans, keep) if k]
#         if probes.size == 0:
#             raise RuntimeError("every probe point was below the safe gate "
#                                "spacing; nothing left to measure")

#     plan_by_probe = {int(p): pl for p, pl in zip(probes, plans)}
#     args_by_probe = {int(p): tb.encode_seq_args(seq_args_for(int(p)))
#                      for p in probes}
#     probe_window_ns = int(ref_plan["pre_ns"]) - int(ref_plan["gap_ns"])
#     # [PATCH] n_pts and degraded_mask are set after the preflight, which can
#     # now drop points.

#     # -------------------- microwaves, Ti:sapph --------------------
#     tisapph.set_wavelength_nm(float(wavelength_nm))
#     sig_gen.set_amp(float(uwave_power_dbm))
#     sig_gen.set_freq(float(uwave_freq_ghz))
#     sig_gen.uwave_on()

#     # -------------------- preflight + priming --------------------
#     rearm_ok = None
#     rearm_results = []          # [probe_ns, ok, got, expected] per tested point
#     dropped_probes = []

#     try:
#         if do_rearm_check:
#             # [PATCH] Test EVERY point below the safe spacing (just the
#             # shortest if none is), each with one production-sized arm. The
#             # old preflight tested only the shortest, with 64 reps, and then
#             # carried on regardless -- so a point that cannot re-arm was still
#             # measured, and every one of its arms sat until the read timeout,
#             # on every cycle, before being discarded.
#             by_spacing = sorted(
#                 (int(p) for p in probes),
#                 key=lambda q: int(plan_by_probe[q]["gate_spacing_ns"]))
#             to_test = [q for q in by_spacing
#                        if int(plan_by_probe[q]["gate_spacing_ns"])
#                        < MIN_SAFE_GATE_SPACING_NS] or by_spacing[:1]
#             print(f"\nre-arm preflight: {len(to_test)} point(s), "
#                   f"{reps_per_arm} reps each (= one production arm)")
#             for q in to_test:
#                 ok, got, exp = check_rearm(
#                     dig, pulsegen_server, plan_by_probe[q], args_by_probe[q],
#                     num_reps=reps_per_arm)
#                 rearm_results.append([int(q), bool(ok), int(got), int(exp)])
#             failed = [r[0] for r in rearm_results if not r[1]]
#             rearm_ok = not failed
#             if failed:
#                 print(f"  The trigger model cannot return to WAIT at the gate "
#                       f"spacing of probe_ns = {failed}.")
#                 if drop_failed_rearm:
#                     keep = ~np.isin(probes, failed)
#                     probes = probes[keep]
#                     plans = [pl for pl, k in zip(plans, keep) if k]
#                     dropped_probes = [int(q) for q in failed]
#                     print(f"  drop_failed_rearm=True -> dropped "
#                           f"{dropped_probes}. To measure them, lengthen the "
#                           f"block with idle time AFTER the burst tail (burst "
#                           f"geometry, and so the frozen windows, unchanged) "
#                           f"until the spacing passes this test.")
#                     if 0 in dropped_probes:
#                         print("  " + "!" * 66)
#                         print("  !!! the NULL POINT (probe_ns = 0) was "
#                               "dropped -- this sweep has no null test.")
#                         print("  " + "!" * 66)
#                     if probes.size == 0:
#                         raise RuntimeError(
#                             "every probe point failed the re-arm preflight; "
#                             "nothing left to measure")
#                 else:
#                     print("  drop_failed_rearm=False -> measuring them anyway."
#                           " Expect (arms/point x read timeout) of dead time "
#                           "per such point per cycle.")

#         order_by_probe = np.argsort(probes)
#         shortest = int(probes[order_by_probe[0]])
#         longest = int(probes[order_by_probe[-1]])

#         # Prime at the LONGEST probe: the trigger model has the most slack
#         # there, so a priming failure means something is genuinely wrong
#         # rather than that the short end is out of reach.
#         print(f"\npriming windows at probe_ns = {longest} "
#               f"({longest * 1e-6:.4f} ms)")
#         pulsegen_server.stream_load(SEQ_NAME, args_by_probe[longest])
#         pd_sign, windows, _burst0 = _prime(
#             dig, pulsegen_server, plan_by_probe[longest], pd_sign, prime_reps,
#             baseline_mode, window_override)
#         print(f"  {_describe_windows(windows, plan_by_probe[longest])}")
#         for w in windows.get("warnings", []):
#             print(f"  WARNING: {w}")
#         print(f"  pd_sign = {pd_sign:+d}   windows FROZEN for the whole sweep")
#     except Exception:
#         try:
#             sig_gen.uwave_off()
#         except Exception:
#             pass
#         tb.reset_cfm()
#         raise

#     n_pts = int(probes.size)
#     degraded_mask = np.array([0 < int(p) < probe_window_ns for p in probes])

#     # Timestamps double every transfer and are only needed to verify gate
#     # phase. [PATCH] Gate phase is not probe-independent, though: re-arm
#     # latency only bites at short gate spacing. With check_edges="first" the
#     # timestamps now stay on until the SHORTEST probe has been measured once
#     # (or cycle 1 ends), instead of going off after whichever point the
#     # random order happened to put first.
#     _rel_capable = hasattr(dig, "want_rel")
#     if _rel_capable:
#         dig.want_rel = (check_edges is not False)
#     edge_probe = shortest

#     # -------------------- storage --------------------
#     shape = (int(num_cycles), n_pts)
#     gates = {k: np.full(shape, np.nan) for k in CANON_LABELS}
#     metrics = {k: np.full(shape, np.nan) for k in METRIC_KEYS}
#     extras = {k: np.full(shape, np.nan) for k in EXTRA_KEYS}
#     paired_delta = np.full(shape, np.nan)
#     gate_std = np.full(shape + (N_GATES,), np.nan)
#     pattern_levels = np.full(
#         (int(num_cycles), n_pts, len(PATTERN_LABELS), N_GATES), np.nan)
#     burst_shapes = np.full((n_pts, N_GATES, burst), np.nan)
#     burst_n = np.zeros(n_pts, dtype=int)
#     order_log = np.full(shape, -1, dtype=int)
#     # [PATCH] What each point costs in wall-clock time, and what it would
#     # cost if only the pulse streamer took time.
#     point_wall = np.full(shape, np.nan)
#     streamer_s_by_probe = {
#         int(p): (int(num_reps) / rpp) * int(pl["period_ns"]) * 1e-9
#         for p, pl in zip(probes, plans)}
#     arm_s_by_probe = {
#         int(p): (int(reps_per_arm) / rpp) * int(pl["period_ns"]) * 1e-9
#         for p, pl in zip(probes, plans)}

#     timestamp = dm.get_time_stamp()
#     nv_name = getattr(nv_sig, "name", "nv")
#     # __file__ is THIS module, so the data lands in this routine's folder.
#     out_path = dm.get_file_path(__file__, timestamp, f"{nv_name}-probesweep")

#     # Every other routine in the control panel saves unconditionally, so a
#     # silent no-save is a real way to lose a long run. Say so before the run
#     # starts and again at the end -- twice, so it cannot be missed once.
#     if do_save:
#         print(f"\nsaving to  {out_path}")
#         print("           (one file, rewritten after every cycle)")
#     else:
#         print("\n" + "*" * 68)
#         print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")
#         print("*** Fine for a smoke test. If this is a real run, stop now. ***")
#         print("*" * 68)

#     fig = axes = None
#     if do_plot:
#         fig, axes = _build_figure(probes, wavelength_nm)

#     def _snapshot(elapsed_s, cycles_done):
#         return _package(
#             probes=probes, plans=plans, gates=gates, metrics=metrics,
#             extras=extras, paired_delta=paired_delta, gate_std=gate_std,
#             pattern_levels=pattern_levels, burst_shapes=burst_shapes,
#             order_log=order_log, degraded_mask=degraded_mask,
#             timestamp=timestamp, wavelength_nm=wavelength_nm, nv_sig=nv_sig,
#             num_reps=num_reps, num_cycles=num_cycles,
#             cycles_completed=cycles_done, uwave_ind=uwave_ind,
#             uwave_freq_ghz=uwave_freq_ghz, uwave_power_dbm=uwave_power_dbm,
#             pol_ns=pol_ns, readout_ns=readout_ns, pre_ns=pre_ns,
#             post_ns=post_ns, gap_ns=gap_ns, trig_trim_ns=trig_trim_ns,
#             alt_mode=alt_mode, windows=windows, pd_sign=pd_sign,
#             baseline_mode=baseline_mode, reps_per_arm=reps_per_arm,
#             rearm_ok=rearm_ok, elapsed_s=elapsed_s,
#             rearm_results=rearm_results, dropped_probe_ns=dropped_probes,
#             point_wall_s=point_wall,
#             point_streamer_s=[streamer_s_by_probe[int(p)] for p in probes])

#     # -------------------- the sweep --------------------
#     # [PATCH] Profile every point. The estimate printed above leaves out
#     # everything that is not the pulse streamer running -- DAQ arming,
#     # waiting, transfer, sequence loads -- and at short probe that is nearly
#     # all of the run.
#     if profile:
#         dig = _TimedProxy(dig, ("arm", "read_traces"))
#         pulsegen_server = _TimedProxy(pulsegen_server,
#                                       ("stream_load", "stream_start"))

#     tb.init_safe_stop()
#     t0 = time.time()
#     cycles_done = 0
#     edge_check_done = False
#     cycle_walls = []

#     try:
#         for cyc in range(int(num_cycles)):
#             if tb.safe_stop():
#                 print("\n[STOPPED] user interrupt")
#                 break
#             order = np.random.permutation(n_pts)
#             order_log[cyc] = order
#             print(f"\n===== cycle {cyc + 1}/{num_cycles} =====")
#             t_cyc = time.perf_counter()
#             cyc_streamer_s = cyc_load_s = 0.0
#             cyc_arms = 0
#             stopped = False

#             for slot, pt in enumerate(order):
#                 if tb.safe_stop():
#                     stopped = True
#                     break
#                 probe = int(probes[pt])
#                 plan = plan_by_probe[probe]

#                 if profile:
#                     dig._tp_reset()
#                     pulsegen_server._tp_reset()
#                 t_pt = time.perf_counter()

#                 pulsegen_server.stream_load(SEQ_NAME, args_by_probe[probe])
#                 if settle_s:
#                     time.sleep(settle_s)

#                 # [PATCH] The read timeout has to cover one arm at THIS probe
#                 # (it starts to matter once arms are made larger). It is never
#                 # set below what the digitizer had, nor below the 10 s that
#                 # check_rearm used to leave behind.
#                 if base_timeout_s is not None:
#                     dig.timeout_s = max(float(base_timeout_s),
#                                         4.0 * arm_s_by_probe[probe] + 10.0)

#                 res = acquire_point(dig, pulsegen_server, plan, num_reps,
#                                     reps_per_arm, pd_sign, windows,
#                                     baseline_mode)

#                 wall = time.perf_counter() - t_pt
#                 point_wall[cyc, pt] = wall
#                 cyc_streamer_s += streamer_s_by_probe[probe]
#                 n_arm_calls = arms_per_point
#                 if profile:
#                     cyc_load_s += pulsegen_server._tp_t["stream_load"]
#                     n_arm_calls = dig._tp_n["arm"] or arms_per_point
#                 cyc_arms += n_arm_calls
#                 tline = _timing_line(
#                     wall, streamer_s_by_probe[probe],
#                     dig if profile else None,
#                     pulsegen_server if profile else None)

#                 if res is None:
#                     print(f"  [{slot + 1}/{n_pts}] probe={probe:>9d} ns  "
#                           f"NO USABLE DATA -- every arm discarded")
#                     print(tline)
#                     extras["bad_arms"][cyc, pt] = arms_per_point
#                     continue
#                 for msg in res["messages"]:
#                     print(f"    {msg}")

#                 n_bad = int(res["n_bad_arms"])
#                 lv = _levels_from_result(res)
#                 extras["bad_arms"][cyc, pt] = n_bad

#                 if n_bad > MAX_BAD_ARM_FRACTION * arms_per_point:
#                     # Biased, not just noisy: the arms that survived are the
#                     # ones that happened to re-arm in time.
#                     print(f"  [{slot + 1}/{n_pts}] probe={probe:>9d} ns  "
#                           f"DISCARDED -- {n_bad}/{arms_per_point} arms bad "
#                           f"(spacing {plan['gate_spacing_ns'] * 1e-3:.1f} us)")
#                     print(tline)
#                     continue

#                 for i, k in enumerate(CANON_LABELS):
#                     gates[k][cyc, pt] = lv[k]
#                 m = _metrics_from_levels(lv)
#                 for k in METRIC_KEYS:
#                     metrics[k][cyc, pt] = m[k]
#                 for k in ("differential", "common", "brightness"):
#                     extras[k][cyc, pt] = m[k]
#                 for k in ("snr_per_rep", "n_reps_used", "leakage_probe_v",
#                           "leakage_gap_v", "leakage_tail_v"):
#                     extras[k][cyc, pt] = lv[k]
#                 paired_delta[cyc, pt] = lv["paired_delta"]
#                 gate_std[cyc, pt] = lv["gate_std"]
#                 pattern_levels[cyc, pt] = lv["pattern_levels"]

#                 # Running mean burst shape per probe point, for re-windowing
#                 # offline and for confirming the frozen windows still sit on
#                 # the response at every probe.
#                 if burst_n[pt] == 0:
#                     burst_shapes[pt] = lv["burst_avg"]
#                 else:
#                     burst_shapes[pt] = (
#                         (burst_shapes[pt] * burst_n[pt] + lv["burst_avg"])
#                         / (burst_n[pt] + 1))
#                 burst_n[pt] += 1

#                 if (not edge_check_done) and _rel_capable \
#                         and check_edges == "first" and probe == edge_probe:
#                     dig.want_rel = False
#                     edge_check_done = True

#                 print(f"  [{slot + 1}/{n_pts}] probe={probe:>9d} ns  "
#                       f"dC={m['delta_spin_contrast'] * 100:+.4f} pp  "
#                       f"dResp={m['delta_response']:+.4e}  "
#                       f"SNR/rep={lv['snr_per_rep']:.4f}  "
#                       f"bad={n_bad}")
#                 print(tline)

#             acq_s = time.perf_counter() - t_cyc
#             if (not edge_check_done) and _rel_capable \
#                     and check_edges == "first":
#                 # the shortest probe gave no usable point in cycle 1
#                 dig.want_rel = False
#                 edge_check_done = True

#             if not stopped:
#                 cycles_done = cyc + 1        # [PATCH] full cycles only
#             if do_plot:
#                 _update_figure(axes, probes, gates, metrics, extras)
#             if do_save:
#                 try:
#                     dm.save_raw_data(_snapshot(time.time() - t0, cycles_done),
#                                      out_path)
#                     if cyc == 0:
#                         # Confirm once that checkpointing works, so a crash on
#                         # cycle 9 is known to have left 8 cycles on disk.
#                         print(f"  [checkpoint written] {out_path}")
#                 except Exception:
#                     print("  [save] failed this cycle -- continuing")
#                     print(traceback.format_exc())
#             _cycle_summary(probes, metrics, cycles_done)
#             cycle_walls.append(time.perf_counter() - t_cyc)
#             _print_cycle_timing(cyc, acq_s, cycle_walls, cyc_streamer_s,
#                                 cyc_load_s, cyc_arms, num_cycles,
#                                 partial=stopped)
#             if stopped:
#                 print("\n[STOPPED] user interrupt mid-cycle -- points already "
#                       "measured in this cycle are kept, but cycles_completed "
#                       "counts full cycles only")
#                 break

#     except KeyboardInterrupt:
#         print("\ninterrupted -- saving what we have")
#     finally:
#         try:
#             sig_gen.uwave_off()
#         except Exception:
#             pass
#         if _rel_capable:
#             dig.want_rel = True
#         if base_timeout_s is not None:       # [PATCH]
#             dig.timeout_s = base_timeout_s
#         tb.reset_cfm()
#         tb.reset_safe_stop()

#     raw = _snapshot(time.time() - t0, cycles_done)
#     if do_save:
#         dm.save_raw_data(raw, out_path)
#         if fig is not None:
#             dm.save_figure(fig, out_path)
#         print(f"\nSaved to {out_path}")
#     else:
#         print("\n" + "*" * 68)
#         print("*** NOT SAVED -- do_save=False. The returned dict is the only ***")
#         print("*** copy of this run. Assign it to a variable or it is gone.  ***")
#         print("*" * 68)

#     if do_fit:
#         try:
#             fit_probe_sweep(raw)
#         except Exception:
#             print(traceback.format_exc())

#     return raw


# # Back-compat with the wrapper version's entry point.
# sweep_probe_ns = main


# def _cycle_summary(probes, metrics, cycles_done):
#     m, e = _nanmean_ste(metrics["delta_spin_contrast"])
#     m = np.asarray(m, dtype=float)
#     e = np.asarray(e, dtype=float)
#     with np.errstate(invalid="ignore", divide="ignore"):
#         sig = np.abs(m) / e
#     best = int(np.nanargmax(np.where(np.isfinite(sig), sig, -np.inf))) \
#         if np.any(np.isfinite(sig)) else None
#     print(f"  --- after {cycles_done} cycle(s) ---")
#     if 0 in probes:
#         z = int(np.flatnonzero(probes == 0)[0])
#         if np.isfinite(m[z]):
#             print(f"    NULL (probe=0): dC = {m[z] * 100:+.4f} +/- "
#                   f"{e[z] * 100:.4f} pp  ({sig[z]:.1f} sigma from zero)"
#                   + ("   <-- should be consistent with 0"
#                      if sig[z] > 3 else ""))
#     if best is not None and np.isfinite(sig[best]):
#         print(f"    strongest: probe={int(probes[best])} ns, dC = "
#               f"{m[best] * 100:+.4f} +/- {e[best] * 100:.4f} pp "
#               f"({sig[best]:.1f} sigma)")


# # ======================================================================
# # PACKAGING
# # ======================================================================


# def _package(probes, plans, gates, metrics, extras, paired_delta, gate_std,
#              pattern_levels, burst_shapes, order_log, degraded_mask,
#              timestamp, wavelength_nm, nv_sig, num_reps, num_cycles,
#              cycles_completed, uwave_ind, uwave_freq_ghz, uwave_power_dbm,
#              pol_ns, readout_ns, pre_ns, post_ns, gap_ns, trig_trim_ns,
#              alt_mode, windows, pd_sign, baseline_mode, reps_per_arm,
#              rearm_ok, elapsed_s, rearm_results=None, dropped_probe_ns=None,
#              point_wall_s=None, point_streamer_s=None):
#     """One flat dict. One file. Everything needed to re-analyse offline."""
#     out = {
#         "timestamp": timestamp,
#         "sweep_type": "probe_duration",
#         "routine": "confocal_resonance_singlet_probe_sweep_pd",
#         "seq_file": SEQ_NAME,
#         "nv_sig": nv_sig,
#         "wavelength_nm": float(wavelength_nm),
#         "probe_ns_list": np.asarray(probes).tolist(),
#         "num_reps": int(num_reps),
#         "num_cycles": int(num_cycles),
#         "cycles_completed": int(cycles_completed),
#         "cycle_order": np.asarray(order_log).tolist(),
#         "uwave_ind": int(uwave_ind),
#         "uwave_freq_ghz": float(uwave_freq_ghz),
#         "uwave_power_dbm": float(uwave_power_dbm),
#         "pol_ns": int(pol_ns),
#         "readout_ns": int(readout_ns),
#         "pre_ns": int(pre_ns),
#         "post_ns": int(post_ns),
#         "gap_ns": int(gap_ns),
#         "trig_trim_ns": int(trig_trim_ns),
#         "alt_mode": int(alt_mode),
#         "baseline_mode": str(baseline_mode),
#         "reps_per_arm": int(reps_per_arm),
#         "rearm_preflight_ok": rearm_ok,
#         "rearm_preflight": list(rearm_results or []),     # [PATCH]
#         "dropped_probe_ns": list(dropped_probe_ns or []),  # [PATCH]
#         "elapsed_s": float(elapsed_s),
#         # ---- frozen analysis geometry ----
#         "windows_frozen": True,
#         "burst_window_bump": list(windows["bump"]),
#         "burst_window_base": list(windows["base"]),
#         "burst_window_pre": list(windows["pre"]),
#         "burst_window_gap": list(windows.get("gap", (0, 0))),
#         "pd_sign": int(pd_sign),
#         # ---- per-probe timing, straight from the sequence ----
#         "period_ns": [int(p["period_ns"]) for p in plans],
#         "block_ns": [int(p["block_ns"]) for p in plans],
#         "gate_spacing_ns": [int(p["gate_spacing_ns"]) for p in plans],
#         "burst_samples": int(plans[0]["burst_samples"]),
#         "leak_diag_degraded": np.asarray(degraded_mask).tolist(),
#         # ---- shapes ----
#         "burst_shapes": np.asarray(burst_shapes).tolist(),
#         "gate_labels": list(CANON_LABELS),
#         "pattern_levels": np.asarray(pattern_levels).tolist(),
#         "gate_std": np.asarray(gate_std).tolist(),
#         "paired_delta_per_cycle": np.asarray(paired_delta).tolist(),
#         "readout_units": "volts_above_baseline",
#         "detector": "photodiode + Keithley DAQ6510 digitize",
#     }

#     # [PATCH] timing, so a slow run can be diagnosed after the fact
#     if point_wall_s is not None:
#         out["point_wall_s_per_cycle"] = np.asarray(point_wall_s,
#                                                    dtype=float).tolist()
#     if point_streamer_s is not None:
#         out["point_streamer_s"] = [float(s) for s in point_streamer_s]

#     def _add(name, arr):
#         arr = np.asarray(arr, dtype=float)
#         mean, ste = _nanmean_ste(arr)
#         out[f"{name}_per_cycle"] = arr.tolist()
#         out[f"{name}_mean"] = np.asarray(mean, dtype=float).tolist()
#         out[f"{name}_ste"] = np.asarray(ste, dtype=float).tolist()
#         out[f"{name}_n"] = np.sum(np.isfinite(arr), axis=0).tolist()

#     for k, v in gates.items():
#         _add(k, v)
#     for k, v in metrics.items():
#         _add(k, v)
#     for k, v in extras.items():
#         _add(k, v)
#     return out


# # ======================================================================
# # FIGURE
# # ======================================================================


# def _symlog_threshold(probes):
#     pos = np.asarray(probes)[np.asarray(probes) > 0]
#     return (float(pos.min()) / 1e3) if pos.size else 1.0


# def _build_figure(probes, wavelength_nm):
#     fig, axes = plt.subplots(4, 1, figsize=(8, 11), sharex=True)
#     axes[0].set_ylabel("spin contrast [%]")
#     axes[0].set_title(f"Ti:sapph probe-duration sweep @ {wavelength_nm:.2f} nm")
#     axes[1].set_ylabel(r"$\Delta$C  [pp]")
#     axes[2].set_ylabel("brightness change [%]")
#     axes[3].set_ylabel("leakage [V]")
#     axes[3].set_xlabel("probe duration [µs]")

#     # symlog, NOT log: a log axis silently drops probe_ns = 0, which is the
#     # null point and the most important measurement in the sweep.
#     lt = _symlog_threshold(probes)
#     for ax in axes:
#         ax.grid(True, ls="--", alpha=0.4)
#         ax.set_xscale("symlog", linthresh=lt)
#         ax.axvline(0, color="#27ae60", ls="-", lw=1.0, alpha=0.5)
#     for ax in axes[1:]:
#         ax.axhline(0, color="k", ls=":", lw=0.8)
#     # Remember the guide artists explicitly. _update_figure() clears the axis
#     # every cycle, and identifying guides by linestyle is fragile -- an
#     # errorbar's caps are Line2D too, and axvline's get_xdata() is a plain
#     # list, not an array.
#     for ax in axes:
#         ax._guide_artists = set(ax.lines)
#     plt.tight_layout()
#     return fig, axes


# def _update_figure(axes, probes, gates, metrics, extras):
#     x = np.asarray(probes, dtype=float) / 1e3

#     # Clear and redraw each axis instead of manually removing ErrorbarContainer
#     # children.  Matplotlib errorbars own lines/caps/collections internally, and
#     # removing those objects separately can leave a stale container that later
#     # raises: ValueError: list.remove(x): x not in list.
#     title = axes[0].get_title()

#     for ax in axes:
#         ax.cla()

#     # Restore the static formatting removed by cla().
#     axes[0].set_ylabel("spin contrast [%]")
#     axes[0].set_title(title)
#     axes[1].set_ylabel(r"$\Delta$C  [pp]")
#     axes[2].set_ylabel("brightness change [%]")
#     axes[3].set_ylabel("leakage [V]")
#     axes[3].set_xlabel("probe duration [µs]")

#     lt = _symlog_threshold(probes)
#     for ax in axes:
#         ax.grid(True, ls="--", alpha=0.4)
#         ax.set_xscale("symlog", linthresh=lt)
#         ax.axvline(0, color="#27ae60", ls="-", lw=1.0, alpha=0.5)
#     for ax in axes[1:]:
#         ax.axhline(0, color="k", ls=":", lw=0.8)

#     def eb(ax, name, src, scale, **kw):
#         m, e = _nanmean_ste(src[name])
#         ax.errorbar(x, np.asarray(m, float) * scale,
#                     yerr=np.asarray(e, float) * scale, capsize=3, **kw)

#     eb(axes[0], "spin_contrast_off", metrics, 100, fmt="o--", color="0.45",
#        mfc="white", label="Ti:sapph OFF")
#     eb(axes[0], "spin_contrast_on", metrics, 100, fmt="o-", color="#c0392b",
#        label="Ti:sapph ON")
#     axes[0].legend(fontsize=8)

#     eb(axes[1], "delta_spin_contrast", metrics, 100, fmt="o-",
#        color="#2980b9")
#     eb(axes[2], "brightness", extras, 100, fmt="o-", color="#8e44ad")
#     eb(axes[3], "leakage_probe_v", extras, 1.0, fmt="o-", color="#d35400",
#        label="probe")
#     eb(axes[3], "leakage_tail_v", extras, 1.0, fmt="s--", color="#16a085",
#        label="tail")
#     axes[3].legend(fontsize=8)

#     for ax in axes:
#         ax.relim()
#         ax.autoscale_view()
#     plt.pause(0.01)

# # ======================================================================
# # ANALYSIS
# # ======================================================================


# def fit_probe_sweep(raw_data, verbose=True):
#     """Fit C(t) = A exp(-t/T1) + C_inf to the OFF and ON contrast curves.

#     The probe interval is a dark wait between spin preparation and readout, so
#     the OFF curve decays with the intrinsic T1 and the ON curve with T1 under
#     Ti:sapph illumination. T1(on)/T1(off) is the number the experiment exists
#     to produce.

#     Also tests whether delta_spin_contrast is consistent with a CONSTANT. That
#     is the "not a probe-interval mechanism" hypothesis and the one worth ruling
#     out first: a constant offset that does not build up during the dark wait is
#     far more likely to be leakage, a normalisation error, or a thermal effect
#     than a spin process.
#     """
#     try:
#         from scipy.optimize import curve_fit
#     except ImportError:
#         print("scipy unavailable -- skipping fit")
#         return None

#     t = np.asarray(raw_data["probe_ns_list"], dtype=float) * 1e-9
#     out = {"fits": {}, "flat": None, "null": None}

#     def model(tt, A, T1, C_inf):
#         return A * np.exp(-tt / T1) + C_inf

#     for lab in ("off", "on"):
#         y = np.asarray(raw_data[f"spin_contrast_{lab}_mean"], dtype=float)
#         ye = np.asarray(raw_data[f"spin_contrast_{lab}_ste"], dtype=float)
#         ok = np.isfinite(y) & np.isfinite(ye) & (ye > 0) & np.isfinite(t)
#         if int(ok.sum()) < 4:
#             continue
#         span = float(np.ptp(y[ok])) or 1e-3
#         t_mid = float(np.median(t[ok][t[ok] > 0])) if np.any(t[ok] > 0) else 1e-3
#         try:
#             p, cov = curve_fit(
#                 model, t[ok], y[ok],
#                 p0=[span, t_mid, float(np.min(y[ok]))],
#                 sigma=ye[ok], absolute_sigma=True,
#                 bounds=([-np.inf, 1e-9, -np.inf], [np.inf, 1.0, np.inf]),
#                 maxfev=40000)
#             err = np.sqrt(np.diag(cov))
#             resid = y[ok] - model(t[ok], *p)
#             chi2 = float(np.sum((resid / ye[ok]) ** 2))
#             out["fits"][lab] = {
#                 "A": float(p[0]), "A_err": float(err[0]),
#                 "T1": float(p[1]), "T1_err": float(err[1]),
#                 "C_inf": float(p[2]), "C_inf_err": float(err[2]),
#                 "chi2": chi2, "dof": int(ok.sum() - 3),
#                 "n_points": int(ok.sum()),
#             }
#         except Exception:
#             print(f"  fit failed: spin_contrast_{lab}")

#     d = np.asarray(raw_data["delta_spin_contrast_mean"], dtype=float)
#     de = np.asarray(raw_data["delta_spin_contrast_ste"], dtype=float)
#     ok = np.isfinite(d) & np.isfinite(de) & (de > 0)
#     if int(ok.sum()) > 2:
#         w = 1.0 / de[ok] ** 2
#         const = float(np.sum(w * d[ok]) / np.sum(w))
#         chi2 = float(np.sum(w * (d[ok] - const) ** 2))
#         dof = int(ok.sum() - 1)
#         out["flat"] = {"const": const, "chi2": chi2, "dof": dof,
#                        "red_chi2": chi2 / max(dof, 1)}

#     probes = np.asarray(raw_data["probe_ns_list"], dtype=float)
#     if np.any(probes == 0):
#         z = int(np.flatnonzero(probes == 0)[0])
#         if np.isfinite(d[z]) and np.isfinite(de[z]) and de[z] > 0:
#             out["null"] = {"dC": float(d[z]), "dC_ste": float(de[z]),
#                            "sigma": float(abs(d[z]) / de[z])}

#     if verbose:
#         _print_fit(raw_data, out)
#     return out


# def _print_fit(raw_data, out):
#     print("\n" + "=" * 68)
#     print(f"PROBE SWEEP FIT   lambda = {raw_data['wavelength_nm']:.2f} nm   "
#           f"cycles = {raw_data.get('cycles_completed')}/"
#           f"{raw_data.get('num_cycles')}")
#     print("=" * 68)

#     if out["null"] is not None:
#         n = out["null"]
#         verdict = ("consistent with zero" if n["sigma"] < 3
#                    else "NOT consistent with zero")
#         print(f"  NULL POINT (probe_ns = 0): dC = {n['dC'] * 100:+.4f} +/- "
#               f"{n['dC_ste'] * 100:.4f} pp  ({n['sigma']:.1f} sigma) "
#               f"-- {verdict}")
#         if n["sigma"] >= 3:
#             print("    The Ti:sapph AOM never opens at probe_ns = 0, so a "
#                   "nonzero dC here is instrumental: AOM electrical pickup "
#                   "into the PD, a baseline/normalisation error, or a "
#                   "gate-assignment rotation. Fix this before interpreting "
#                   "anything else in the sweep.")
#         print()

#     for lab in ("off", "on"):
#         f = out["fits"].get(lab)
#         if not f:
#             continue
#         red = f["chi2"] / max(f["dof"], 1)
#         print(f"  Ti:sapph {lab.upper():3s}  T1 = {f['T1'] * 1e3:.4f} +/- "
#               f"{f['T1_err'] * 1e3:.4f} ms   A = {f['A'] * 100:+.4f} pp   "
#               f"C_inf = {f['C_inf'] * 100:+.4f} pp   chi2/dof = {red:.2f}")

#     fo, fn = out["fits"].get("off"), out["fits"].get("on")
#     if fo and fn and fo["T1"] > 0 and fn["T1"] > 0:
#         ratio = fn["T1"] / fo["T1"]
#         rerr = ratio * float(np.hypot(fn["T1_err"] / fn["T1"],
#                                       fo["T1_err"] / fo["T1"]))
#         sig = abs(ratio - 1.0) / rerr if rerr > 0 else np.inf
#         print(f"\n  T1(on)/T1(off) = {ratio:.4f} +/- {rerr:.4f}   "
#               f"({sig:.1f} sigma from unity)")

#     if out["flat"]:
#         fl = out["flat"]
#         print(f"\n  constant-dC hypothesis: dC = {fl['const'] * 100:+.4f} pp, "
#               f"chi2/dof = {fl['red_chi2']:.2f} ({fl['dof']} dof)")
#         if fl["red_chi2"] < 1.5:
#             print("    -> dC is CONSISTENT WITH CONSTANT. It does not build "
#                   "up during the probe, so this is not a probe-interval "
#                   "mechanism. Check leakage and thermal before going further.")
#         else:
#             print("    -> dC VARIES with probe duration, i.e. the effect "
#                   "accumulates during the dark interval. Compare the two T1s "
#                   "above.")
#     print("=" * 68 + "\n")


# def replot_from_loaded(raw_data):
#     """Redraw a saved sweep."""
#     probes = np.asarray(raw_data["probe_ns_list"], dtype=np.int64)
#     fig, axes = _build_figure(probes, float(raw_data["wavelength_nm"]))
#     metrics = {k: np.asarray(raw_data[f"{k}_per_cycle"], dtype=float)
#                for k in METRIC_KEYS}
#     # [PATCH] _update_figure also plots "brightness"; the old two-key subset
#     # made this raise KeyError: 'brightness'.
#     extras = {k: np.asarray(raw_data[f"{k}_per_cycle"], dtype=float)
#               for k in EXTRA_KEYS if f"{k}_per_cycle" in raw_data}
#     gates = {k: np.asarray(raw_data[f"{k}_per_cycle"], dtype=float)
#              for k in CANON_LABELS}
#     _update_figure(axes, probes, gates, metrics, extras)
#     return fig


# def plot_burst_shapes(raw_data, probe_ns=None):
#     """The frozen windows drawn on the mean burst, per probe point.

#     Worth one look before trusting a sweep: it confirms the windows primed at
#     the longest probe still sit on the response at the shortest.
#     """
#     probes = np.asarray(raw_data["probe_ns_list"], dtype=np.int64)
#     shapes = np.asarray(raw_data["burst_shapes"], dtype=float)
#     idx = (list(range(probes.size)) if probe_ns is None
#            else [int(np.flatnonzero(probes == int(p))[0]) for p in
#                  np.atleast_1d(probe_ns)])

#     b0, b1 = raw_data["burst_window_bump"]
#     s0, s1 = raw_data["burst_window_base"]
#     p0, p1 = raw_data["burst_window_pre"]

#     fig, axs = plt.subplots(len(idx), 1, figsize=(8, 2.4 * len(idx)),
#                             sharex=True, squeeze=False)
#     for ax, i in zip(axs[:, 0], idx):
#         for g in range(N_GATES):
#             ax.plot(np.arange(shapes.shape[-1]), shapes[i, g],
#                     drawstyle="steps-mid", lw=1.0, label=GATE_LABELS[g])
#         ax.axvspan(b0 - 0.5, b1 - 0.5, color="tab:green", alpha=0.15)
#         ax.axvspan(s0 - 0.5, s1 - 0.5, color="tab:gray", alpha=0.15)
#         ax.axvspan(p0 - 0.5, p1 - 0.5, color="tab:purple", alpha=0.12)
#         ax.set_ylabel(f"{probes[i]} ns", fontsize=8)
#         ax.grid(True, ls="--", alpha=0.4)
#     axs[0, 0].legend(fontsize=7, ncol=4)
#     axs[-1, 0].set_xlabel("sample within burst (µs from trigger edge)")
#     plt.tight_layout()
#     return fig


# def null_test_options():
#     """Null tests, strongest first. (1) runs as part of every sweep."""
#     print("""
# 1. probe_ns = 0  -- INCLUDED IN THE SWEEP BY DEFAULT.
#    The Ti:sapph AOM never opens, so dC must be zero. Strongest test available
#    and it is the cheapest point in the sweep, because block_ns is at its floor
#    there. A nonzero dC here means AOM electrical pickup into the PD, a
#    baseline/normalisation error, or a gate-assignment rotation.

# 2. TI:SAPPH SHUTTER CLOSED at a long probe.
#    Separates optical from electrical. Test (1) leaves the AOM drive off
#    entirely; this leaves it switching with no light reaching the sample. If
#    (1) passes and this fails, the AOM is putting light on the sample when it
#    should not.

# 3. MW OFF IN BOTH ARMS.
#    Both arms prepared in ms=0, so there is no spin contrast to modify and dC
#    must vanish. Tests that the effect is genuinely spin-dependent rather than
#    a two-arm normalisation artifact. Needs a sequence edit.

# 4. ALT_FULL_CYCLE (alt_mode=5) instead of ALT_PER_REP.
#    Alternates the microwave as well as the Ti:sapph, so a gate-assignment or
#    MW-arm asymmetry shows up as a difference between the A/B and C/D pattern
#    groups. Costs nothing but a longer period.

# 5. FAR-DETUNED WAVELENGTH at the same power.
#    Weak here -- the response was flat across 800-917 nm, so "far detuned" may
#    not be far enough to act as a null.
# """)


# if __name__ == "__main__":
#     p = build_probe_list_ns(probe_min_ns=1_000, probe_max_ns=5_000_000,
#                             num_steps=10)
#     print("probe ns:", p.tolist())
#     print("probe us:", (p / 1e3).round(2).tolist())
#     print("\n(gate spacing, period and the time estimate all come from the "
#           "sequence itself at run time -- there is no hardcoded block floor "
#           "in this file.)")
#     null_test_options()