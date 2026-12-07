# # -*- coding: utf-8 -*-
# """
# Rabi on an NV ensemble read out with a photodiode + Keithley DAQ6510 in
# digitize mode.  Companion to the sequence file rabi_daq.py.

# HOW THE READOUT WORKS
# ---------------------
# The DAQ cannot be gated at 1 us and cannot re-arm between repetitions, so
# we do not try.  Instead:

#   * The sequence emits one trigger edge per period and has a fixed period
#     that is a whole number of microseconds.
#   * The DAQ is armed for ONE edge and a burst of (reps * samples_per_period)
#     samples, so it digitizes straight through a whole chunk of repetitions.
#   * The flat capture is reshaped to (reps, samples_per_period) and averaged
#     down the repetition axis.  That is a periodic fold: it builds one
#     high-SNR average waveform of a single period.
#   * The reference and signal readout pulses are integrated out of that
#     average by sample index, with a dark baseline subtracted.

# Normalization is therefore ACROSS the two halves of the period (MW off vs
# MW on), not early-vs-late inside one readout pulse.  At 1 us/sample the
# whole spin-contrast window fits inside a single sample, so intra-pulse
# gating gives you nothing.

# The trigger latency shifts the whole fold by an unknown constant.  Rather
# than trusting a latency spec, the fold is cross-correlated against a
# template of the laser pattern and the shift is measured from the data.
# This is why the sequence has an asymmetric pad at the end of the period --
# without it the two halves are degenerate and ref/sig could swap.

# RUN check_readout_windows() FIRST.  It shows you the folded trace with the
# windows drawn on it.  If that plot does not look like two bright
# polarization blocks and two short readout spikes, nothing below is valid.

# Chunk length is limited by CLOCK SLIP: the pulse streamer and the DAQ run
# on independent oscillators, so at ~10 ppm a 100 ms burst smears by a full
# sample.  Chunks default to ~30 ms and the routine re-triggers between them.
# """

# import time

# import matplotlib.pyplot as plt
# import numpy as np

# from utils import tool_belt as tb
# from utils import kplotlib as kpl
# from utils import data_manager as dm
# from utils.constants import VirtualLaserKey
# import majorroutines.targeting as targeting

# # EDIT THIS IMPORT to wherever PDDaqDigitizer / get_pd_digitizer actually live.
# from utils.pd_daq_counter import get_pd_digitizer

# SAMPLE_NS = 1000
# SRATE = 1_000_000
# MIN_END_PAD_NS = 4000
# CHUNK_TARGET_S = 0.030      # keep clock slip well under one sample
# MAX_CHUNK_SAMPLES = 200_000


# # ----------------------------------------------------------------------
# # timing -- must mirror plan_timing() in rabi_daq.py exactly
# # ----------------------------------------------------------------------
# def plan_timing(polarization_ns, readout_ns, max_tau_ns, gap_ns, tail_ns,
#                 uwave_delay_ns, laser_delay_ns, align_ns=0):
#     front = max(int(uwave_delay_ns), int(laser_delay_ns)) + int(align_ns)
#     exp_ns = (int(polarization_ns) + int(gap_ns) + int(max_tau_ns)
#               + int(gap_ns) + int(readout_ns) + int(tail_ns))
#     exp_pad = (-exp_ns) % SAMPLE_NS
#     tail_ns = int(tail_ns) + exp_pad
#     exp_ns += exp_pad
#     core = front + 2 * exp_ns
#     end_pad = MIN_END_PAD_NS + (-(core + MIN_END_PAD_NS)) % SAMPLE_NS
#     period_ns = core + end_pad

#     ref_readout_ns = (front + int(polarization_ns) + int(gap_ns)
#                       + int(max_tau_ns) + int(gap_ns))
#     sig_readout_ns = ref_readout_ns + exp_ns

#     return {
#         "front_ns": front,
#         "exp_ns": exp_ns,
#         "core_ns": core,
#         "period_ns": period_ns,
#         "samples_per_period": period_ns // SAMPLE_NS,
#         "readout_ns": int(readout_ns),
#         "ref_readout_ns": ref_readout_ns,
#         "sig_readout_ns": sig_readout_ns,
#         "laser_pulses": [
#             (front, front + int(polarization_ns)),
#             (ref_readout_ns, ref_readout_ns + int(readout_ns)),
#             (front + exp_ns, front + exp_ns + int(polarization_ns)),
#             (sig_readout_ns, sig_readout_ns + int(readout_ns)),
#         ],
#         "base_start_ns": core + 1000,
#         "base_end_ns": period_ns - 1000,
#     }


# # ----------------------------------------------------------------------
# # fold analysis
# # ----------------------------------------------------------------------
# def _laser_template(plan):
#     """Fractional laser-on coverage of each 1 us sample, one period long.

#     Fractional, not binary, because a 1 us readout pulse generally straddles
#     a sample boundary and the DAQ's aperture integrates over the sample.
#     """
#     n = plan["samples_per_period"]
#     tpl = np.zeros(n)
#     for t0, t1 in plan["laser_pulses"]:
#         i0 = int(t0 // SAMPLE_NS)
#         i1 = int(min((t1 - 1) // SAMPLE_NS, n - 1))
#         for i in range(i0, i1 + 1):
#             lo, hi = max(t0, i * SAMPLE_NS), min(t1, (i + 1) * SAMPLE_NS)
#             if hi > lo:
#                 tpl[i] += (hi - lo) / SAMPLE_NS
#     return tpl


# def find_shift(fold_avg, plan):
#     """Circular cross-correlation of the fold against the laser template.

#     Returns the integer sample offset between the nominal (trigger-frame)
#     time axis and the recorded one.  This absorbs DAQ trigger latency and
#     any cable delay, so you never have to know either.
#     """
#     tpl = _laser_template(plan)
#     a = fold_avg - fold_avg.mean()
#     t = tpl - tpl.mean()
#     xc = np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(t)), n=a.size)
#     return int(np.argmax(xc))


# def window_idx(t0_ns, t1_ns, shift, n_samples, pad=0):
#     """Sample indices covering [t0_ns, t1_ns), widened by `pad` either side.

#     The padding is not optional.  A short readout pulse lands at an
#     arbitrary phase relative to the sample clock, so its charge can split
#     across two samples; taking only the nominal sample throws away a random
#     fraction of the signal, which reads as excess noise.
#     """
#     i0 = int(np.floor(t0_ns / SAMPLE_NS)) - pad + shift
#     i1 = int(np.ceil(t1_ns / SAMPLE_NS)) + pad + shift
#     return np.arange(i0, i1) % n_samples


# def integrate_windows(fold_avg, plan, shift):
#     """Return (ref, sig, baseline_level) as baseline-subtracted sums."""
#     n = plan["samples_per_period"]
#     # ref_i = window_idx(plan["ref_readout_ns"],
#     #                    plan["ref_readout_ns"] + plan["readout_ns"], shift, n)
#     # sig_i = window_idx(plan["sig_readout_ns"],
#     #                    plan["sig_readout_ns"] + plan["readout_ns"], shift, n)
#     # ref_i = np.array([(int(plan["ref_readout_ns"] // SAMPLE_NS) + shift) % n])
#     # sig_i = np.array([(int(plan["sig_readout_ns"] // SAMPLE_NS) + shift) % n])
    
#     c_ref = plan["ref_readout_ns"] + plan["readout_ns"] // 2
#     c_sig = plan["sig_readout_ns"] + plan["readout_ns"] // 2
#     ref_i = np.array([(int(c_ref // SAMPLE_NS) + shift) % n])
#     sig_i = np.array([(int(c_sig // SAMPLE_NS) + shift) % n])
#     base_i = window_idx(plan["base_start_ns"], plan["base_end_ns"],
#                         shift, n, pad=0)

#     base = float(fold_avg[base_i].mean())
#     ref = float(fold_avg[ref_i].sum() - base * ref_i.size)
#     sig = float(fold_avg[sig_i].sum() - base * sig_i.size)
#     return ref, sig, base, ref_i, sig_i, base_i


# # ----------------------------------------------------------------------
# # acquisition
# # ----------------------------------------------------------------------
# def _chunk_reps(plan, num_reps):
#     per_rep_s = plan["period_ns"] * 1e-9
#     by_time = max(1, int(CHUNK_TARGET_S / per_rep_s))
#     by_buffer = max(1, MAX_CHUNK_SAMPLES // plan["samples_per_period"])
#     return int(min(num_reps, by_time, by_buffer))


# def acquire_fold(dig, pulsegen, plan, num_reps, reps_per_chunk=None):
#     """Average one period's waveform over num_reps repetitions.

#     Returns (fold_avg, reps_used) or (None, 0).
#     """
#     n_s = plan["samples_per_period"]
#     if reps_per_chunk is None:
#         reps_per_chunk = _chunk_reps(plan, num_reps)

#     acc = np.zeros(n_s)
#     done = 0
#     while done < num_reps:
#         n = int(min(reps_per_chunk, num_reps - done))
#         total = n * n_s

#         dig.arm(num_triggers=1, samples_per_trigger=total)
#         # Two spare periods: the capture starts a little after the first
#         # trigger (latency), so the streamer must outlast the burst.
#         pulsegen.stream_start(int(n + 2))
#         traces = dig.read_traces()

#         if traces is None:
#             dig.abort()
#             print(f"  chunk failed at rep {done}/{num_reps} -- skipping step")
#             return (acc / done, done) if done else (None, 0)

#         flat = np.asarray(traces).ravel()[:total]
#         acc += flat.reshape(n, n_s).sum(axis=0)
#         done += n

#     return acc / done, done


# # ----------------------------------------------------------------------
# # calibration -- RUN THIS FIRST
# # ----------------------------------------------------------------------
# def check_readout_windows(
#     nv_sig=None,
#     tau_ns=0,
#     max_tau_ns=500,
#     num_reps=2000,
#     polarization_ns=None,
#     readout_ns=1000,
#     gap_ns=2000,
#     tail_ns=2000,
#     uwave_ind=0,
#     uwave_freq_ghz=2.8322,
#     uwave_power_dbm=10,
#     vrange=1.0,
#     pd_sign=1.0,
#     offset_v=0.0,
#     uwave_delay_ns=151,
#     laser_delay_ns=0,
#     align_ns=0,
#     do_plot=True,
# ):
#     """Capture one fold and plot it with the windows drawn on.

#     What you want to see: two wide bright blocks (the polarization pulses)
#     and two narrow spikes (the readouts), with the shaded windows sitting on
#     the spikes.  If the readout spikes are not separated from the
#     polarization blocks, increase gap_ns.  If the shading is off the spikes,
#     the cross-correlation failed -- check that end_pad asymmetry survived.
#     """
#     tb.reset_cfm()
#     kpl.init_kplotlib()

#     pulsegen = tb.get_server_pulse_streamer()

#     readout_vkey = VirtualLaserKey.SPIN_READOUT
#     if polarization_ns is None:
#         pol_dict = tb.get_virtual_laser_dict(VirtualLaserKey.SPIN_POL)
#         polarization_ns = int(nv_sig.pulse_durations.get(
#             VirtualLaserKey.SPIN_POL, pol_dict["duration"]))

#     plan = plan_timing(polarization_ns, readout_ns, max_tau_ns, gap_ns,
#                        tail_ns, uwave_delay_ns, laser_delay_ns, align_ns)

#     sig_gen = tb.get_server_sig_gen(int(uwave_ind))
#     if uwave_power_dbm is not None:
#         sig_gen.set_amp(float(uwave_power_dbm))
#     sig_gen.set_freq(float(uwave_freq_ghz))
#     sig_gen.uwave_on()

#     dig = get_pd_digitizer(srate=SRATE, vrange=vrange, pd_sign=pd_sign,
#                            offset_v=offset_v, aperture_us=0.0, timeout_s=30.0)

#     # seq_args = [int(tau_ns), int(max_tau_ns), int(polarization_ns),
#     #             int(readout_ns), int(gap_ns), int(tail_ns), int(uwave_ind),
#     #             readout_vkey.name, None]
#     seq_args = [int(tau_ns), int(max_tau_ns), int(polarization_ns),
#                 int(readout_ns), int(gap_ns), int(tail_ns), int(uwave_ind),
#                 readout_vkey.name, None, int(align_ns)]

    
#     ret = pulsegen.stream_load("rabi_pd.py", tb.encode_seq_args(seq_args))
#     _check_period(ret, plan)

#     fold, used = acquire_fold(dig, pulsegen, plan, int(num_reps))
#     tb.reset_cfm()
#     if fold is None:
#         print("No data captured.")
#         return None

#     shift = find_shift(fold, plan)
#     ref, sig, base, ref_i, sig_i, base_i = integrate_windows(fold, plan, shift)

#     print(f"\n  period          : {plan['period_ns']} ns "
#           f"({plan['samples_per_period']} samples)")
#     print(f"  reps averaged   : {used}")
#     print(f"  measured shift  : {shift} samples "
#           f"({shift * SAMPLE_NS / 1000:.1f} us of trigger latency)")
#     print(f"  baseline        : {base * 1e3:+.3f} mV")
#     print(f"  peak - baseline : {(fold.max() - base) * 1e3:.2f} mV "
#           f"({(fold.max() - base) / vrange * 100:.0f}% of range)")
#     print(f"  ref window sum  : {ref * 1e3:+.4f} mV*sample "
#           f"({ref_i.size} samples)")
#     print(f"  sig window sum  : {sig * 1e3:+.4f} mV*sample")
#     if ref != 0:
#         print(f"  contrast        : {(1 - sig / ref) * 100:+.3f} %")
#     if do_plot:
#         fig, ax = plt.subplots(figsize=(9, 4))
#         ax.plot(np.arange(fold.size), fold * 1e3, marker=".", lw=1)
#         ax.axhline(base * 1e3, color="gray", lw=0.7, ls="--")
#         for idx, color, label in ((ref_i, "tab:blue", "ref window"),
#                               (sig_i, "tab:red", "sig window"),
#                               (base_i, "tab:green", "baseline")):
#             for k, i in enumerate(np.unique(idx)):
#                 ax.axvspan(i - 0.5, i + 0.5, color=color, alpha=0.18,
#                        label=label if k == 0 else None)
#         ax.set_xlabel("sample index within one period (1 us each)")
#         ax.set_ylabel("photodiode (mV)")
#         ax.set_title(f"Folded period, {used} reps, shift = {shift}")
#         ax.legend(fontsize=8)
#         plt.tight_layout()
#         plt.show(block=True)

#     return {"fold": fold, "shift": shift, "plan": plan}


# def _check_period(ret, plan):
#     """Cross-check the sequence's arithmetic against ours."""
#     try:
#         ret = list(ret)
#         got = int(ret[0])
#     except Exception:
#         return
#     if got != plan["period_ns"]:
#         raise RuntimeError(
#             f"period mismatch: rabi_pd.py says {got} ns, routine computed "
#             f"{plan['period_ns']} ns. plan_timing() has drifted between the "
#             "two files -- fix before trusting any window index."
#         )


# # ----------------------------------------------------------------------
# # main sweep
# # ----------------------------------------------------------------------
# def main(
#    nv_sig,
#     num_reps=500,
#     num_runs=1,
#     min_tau=0,
#     max_tau=500,
#     num_steps=26,
#     uwave_ind=0,
#     uwave_freq_ghz=2.8312,
#     uwave_power_dbm=7,
#     polarization_ns=None,
#     readout_ns=1000,
#     #   readout_ns=300,
#     gap_ns=2000,
#     tail_ns=2000,
#     vrange=0.1,
#     pd_sign=1.0,
#     offset_v=-0.001025,
#     uwave_delay_ns=151,
#     laser_delay_ns=0,
#     optimize_between_runs=False,
#     do_plot=True,
#     do_save=True,
#     align_ns=340,
# ):
#     """num_reps is per (run, tau).  Total averaging is num_reps * num_runs."""
#     print(time.strftime("%Y-%m-%d %H:%M:%S"))
#     tb.reset_cfm()
#     kpl.init_kplotlib()

#     pulsegen = tb.get_server_pulse_streamer()

#     tau_ns_list = np.unique(
#         np.rint(np.linspace(min_tau, max_tau, num_steps)).astype(int))
#     max_tau_ns = int(tau_ns_list.max())

#     readout_vkey = VirtualLaserKey.SPIN_READOUT
#     if polarization_ns is None:
#         if nv_sig is None:
#             raise ValueError(
#                 "pass polarization_ns explicitly when nv_sig is None")
#         pol_dict = tb.get_virtual_laser_dict(VirtualLaserKey.SPIN_POL)
#         polarization_ns = int(nv_sig.pulse_durations.get(
#             VirtualLaserKey.SPIN_POL, pol_dict["duration"]))

#     plan = plan_timing(polarization_ns, readout_ns, max_tau_ns, gap_ns,
#                        tail_ns, uwave_delay_ns, laser_delay_ns, align_ns)
#     ph_ref = plan["ref_readout_ns"] % SAMPLE_NS
#     ph_sig = plan["sig_readout_ns"] % SAMPLE_NS
#     print(f"  exp_ns            : {plan['exp_ns']} ns "
#           f"({plan['exp_ns'] // SAMPLE_NS} samples)")
#     print(f"  readout phase     : ref {ph_ref} ns, sig {ph_sig} ns")
#     if ph_ref != ph_sig:
#         raise RuntimeError(
#             f"ref and sig readouts sit at different sub-sample phases "
#             f"({ph_ref} vs {ph_sig} ns). exp_ns must be a whole number of "
#             f"samples -- the exp_pad correction in plan_timing is missing "
#             f"or the two copies have drifted apart."
#         )


#     n_s = plan["samples_per_period"]
#     reps_per_chunk = _chunk_reps(plan, num_reps)

#     print(f"  period            : {plan['period_ns']} ns ({n_s} samples)")
#     print(f"  reps per chunk    : {reps_per_chunk} "
#           f"({reps_per_chunk * plan['period_ns'] * 1e-6:.1f} ms, "
#           f"{reps_per_chunk * n_s} samples)")
#     print(f"  chunks per step   : {int(np.ceil(num_reps / reps_per_chunk))}")
#     print(f"  hardware time/step: "
#           f"{num_reps * plan['period_ns'] * 1e-9:.3f} s")

#     sig_gen = tb.get_server_sig_gen(int(uwave_ind))
#     if uwave_power_dbm is not None:
#         sig_gen.set_amp(float(uwave_power_dbm))
#     sig_gen.set_freq(float(uwave_freq_ghz))
#     sig_gen.uwave_on()

#     dig = get_pd_digitizer(srate=SRATE, vrange=vrange, pd_sign=pd_sign,
#                            offset_v=offset_v, aperture_us=0.0, timeout_s=30.0)

#     n_tau = len(tau_ns_list)
#     ref_v = np.full((num_runs, n_tau), np.nan)
#     sig_v = np.full((num_runs, n_tau), np.nan)
#     shifts = np.full((num_runs, n_tau), np.nan)
#     # Every fold is kept.  This is the whole point of using a digitizer:
#     # if the window turns out to be wrong you re-cut it offline instead of
#     # re-running the experiment.
#     folds = np.full((num_runs, n_tau, n_s), np.nan)

#     timestamp = dm.get_time_stamp()

#     if do_plot:
#         fig, ax = plt.subplots()
#         ax.set_xlabel("MW pulse duration tau (ns)")
#         ax.set_ylabel("sig / ref")
#         ax.set_title("Rabi (DAQ6510 digitize)")
#         (line_norm,) = ax.plot([], [], marker="o")
#     else:
#         fig = ax = line_norm = None

#     tb.init_safe_stop()
#     for run_ind in range(num_runs):
#         if tb.safe_stop():
#             break
#         print(f"\nRun {run_ind + 1}/{num_runs}  "
#               f"{time.strftime('%H:%M:%S')}")

#         if optimize_between_runs:
#             targeting.compensate_for_drift(nv_sig)
#             if uwave_power_dbm is not None:
#                 sig_gen.set_amp(float(uwave_power_dbm))
#             sig_gen.set_freq(float(uwave_freq_ghz))
#             sig_gen.uwave_on()

#         run_t0 = time.perf_counter()
#         for step_ind, tau_ns in enumerate(tau_ns_list):
#             if tb.safe_stop():
#                 break

#             # seq_args = [int(tau_ns), int(max_tau_ns), int(polarization_ns),
#             #             int(readout_ns), int(gap_ns), int(tail_ns),
#             #             int(uwave_ind), readout_vkey.name, None]
#             seq_args = [int(tau_ns), int(max_tau_ns), int(polarization_ns),
#                         int(readout_ns), int(gap_ns), int(tail_ns), int(uwave_ind),
#                 readout_vkey.name, None, int(align_ns)]


            
#             ret = pulsegen.stream_load("rabi_pd.py",
#                                        tb.encode_seq_args(seq_args))
#             if run_ind == 0 and step_ind == 0:
#                 _check_period(ret, plan)

#             t0 = time.perf_counter()
#             fold, used = acquire_fold(dig, pulsegen, plan, int(num_reps),
#                                       reps_per_chunk)
#             wall = time.perf_counter() - t0
#             if fold is None:
#                 continue

#             shift = find_shift(fold, plan)
#             ref, sig, base, *_ = integrate_windows(fold, plan, shift)

#             ref_v[run_ind, step_ind] = ref
#             sig_v[run_ind, step_ind] = sig
#             shifts[run_ind, step_ind] = shift
#             folds[run_ind, step_ind] = fold

#             norm = sig / ref if ref != 0 else np.nan
#             print(f"  tau={int(tau_ns):>4d} ns | ref={ref * 1e3:+8.4f} "
#                   f"sig={sig * 1e3:+8.4f} mV | norm={norm:.5f} | "
#                   f"shift={shift} | {wall:.2f}s ({used} reps)", flush=True)

#         print(f"  run wall = {time.perf_counter() - run_t0:.1f} s")

#         # A shift that wanders between steps means the trigger latency is
#         # not stable, and every window is then suspect.
#         finite = shifts[np.isfinite(shifts)]
#         if finite.size and np.unique(finite).size > 1:
#             print(f"  WARNING: fold shift is not constant "
#                   f"({sorted(set(finite.astype(int)))}). Trigger latency is "
#                   "drifting; windows may be misplaced.")

#         if do_plot:
#             with np.errstate(invalid="ignore", divide="ignore"):
#                 norm_runs = sig_v / ref_v
#             norm_mean = np.nanmean(norm_runs, axis=0)
#             line_norm.set_data(tau_ns_list, norm_mean)
#             ax.relim()
#             ax.autoscale_view()
#             plt.pause(0.01)

#     with np.errstate(invalid="ignore", divide="ignore"):
#         norm_runs = sig_v / ref_v
#     norm = np.nanmean(norm_runs, axis=0)
#     n_valid = np.sum(np.isfinite(norm_runs), axis=0)
#     norm_ste = np.where(n_valid > 1,
#                         np.nanstd(norm_runs, axis=0) / np.sqrt(np.maximum(n_valid, 1)),
#                         np.nan)

#     raw_data = {
#         "timestamp": timestamp,
#         "nv_sig": nv_sig,
#         "readout": "DAQ6510 digitize, periodic fold",
#         "srate": SRATE,
#         "num_reps": int(num_reps),
#         "num_runs": int(num_runs),
#         "uwave_ind": int(uwave_ind),
#         "uwave_freq_ghz": float(uwave_freq_ghz),
#         "uwave_power_dbm": uwave_power_dbm,
#         "polarization_ns": int(polarization_ns),
#         "readout_ns": int(readout_ns),
#         "gap_ns": int(gap_ns),
#         "tail_ns": int(tail_ns),
#         "period_ns": int(plan["period_ns"]),
#         "samples_per_period": int(n_s),
#         "vrange": float(vrange),
#         "pd_sign": float(pd_sign),
#         "tau_ns_list": tau_ns_list.tolist(),
#         "ref_v": ref_v.tolist(),
#         "sig_v": sig_v.tolist(),
#         "fold_shift": shifts.tolist(),
#         "folds": folds.tolist(),
#         "folds-units": "volts, period-averaged, one row per (run, tau)",
#     }
#     proc_data = {
#         "tau_ns_list": tau_ns_list.tolist(),
#         "norm": norm.tolist(),
#         "norm_ste": norm_ste.tolist(),
#         "contrast": (1.0 - norm).tolist(),
#     }

#     if do_save:
#         path = dm.get_file_path(__file__, dm.get_time_stamp(),
#                                 getattr(nv_sig, "name", "nv"))
#         dm.save_raw_data(raw_data, path)
#         if fig is not None:
#             dm.save_figure(fig, path)
#         print(f"\nSaved to {path}")

#     tb.reset_cfm()
#     return raw_data, proc_data


# def rewindow(raw_data, readout_ns=None, pad=1):
#     """Re-cut the saved folds with a different window, no re-measurement.

#     Pass a different readout_ns or a different pad and get a new Rabi curve
#     out of data you already took.
#     """
#     plan = plan_timing(raw_data["polarization_ns"],
#                        readout_ns or raw_data["readout_ns"],
#                        max(raw_data["tau_ns_list"]),
#                        raw_data["gap_ns"], raw_data["tail_ns"], 151, 0)
#     folds = np.asarray(raw_data["folds"], dtype=float)
#     n_runs, n_tau, n_s = folds.shape
#     norm = np.full((n_runs, n_tau), np.nan)
#     for r in range(n_runs):
#         for s in range(n_tau):
#             f = folds[r, s]
#             if not np.all(np.isfinite(f)):
#                 continue
#             sh = find_shift(f, plan)
#             ref, sig, *_ = integrate_windows(f, plan, sh)
#             norm[r, s] = sig / ref if ref != 0 else np.nan
#     return np.asarray(raw_data["tau_ns_list"]), np.nanmean(norm, axis=0)


# if __name__ == "__main__":
#     pass






###### below is the version with raw counts being plotted

# -*- coding: utf-8 -*-
"""
Rabi on an NV ensemble read out with a photodiode + Keithley DAQ6510 in
digitize mode.  Companion to the sequence file rabi_daq.py.

HOW THE READOUT WORKS
---------------------
The DAQ cannot be gated at 1 us and cannot re-arm between repetitions, so
we do not try.  Instead:

  * The sequence emits one trigger edge per period and has a fixed period
    that is a whole number of microseconds.
  * The DAQ is armed for ONE edge and a burst of (reps * samples_per_period)
    samples, so it digitizes straight through a whole chunk of repetitions.
  * The flat capture is reshaped to (reps, samples_per_period) and averaged
    down the repetition axis.  That is a periodic fold: it builds one
    high-SNR average waveform of a single period.
  * The reference and signal readout pulses are integrated out of that
    average by sample index, with a dark baseline subtracted.

Normalization is therefore ACROSS the two halves of the period (MW off vs
MW on), not early-vs-late inside one readout pulse.  At 1 us/sample the
whole spin-contrast window fits inside a single sample, so intra-pulse
gating gives you nothing.

The trigger latency shifts the whole fold by an unknown constant.  Rather
than trusting a latency spec, the fold is cross-correlated against a
template of the laser pattern and the shift is measured from the data.
This is why the sequence has an asymmetric pad at the end of the period --
without it the two halves are degenerate and ref/sig could swap.

RUN check_readout_windows() FIRST.  It shows you the folded trace with the
windows drawn on it.  If that plot does not look like two bright
polarization blocks and two short readout spikes, nothing below is valid.

Chunk length is limited by CLOCK SLIP: the pulse streamer and the DAQ run
on independent oscillators, so at ~10 ppm a 100 ms burst smears by a full
sample.  Chunks default to ~30 ms and the routine re-triggers between them.
"""

import time
import warnings

import matplotlib.pyplot as plt
import numpy as np

from utils import tool_belt as tb
from utils import kplotlib as kpl
from utils import data_manager as dm
from utils.constants import VirtualLaserKey
import majorroutines.targeting as targeting

# EDIT THIS IMPORT to wherever PDDaqDigitizer / get_pd_digitizer actually live.
from utils.pd_daq_counter import get_pd_digitizer

SAMPLE_NS = 1000
SRATE = 1_000_000
MIN_END_PAD_NS = 4000
# CHUNK_TARGET_S = 0.030      # keep clock slip well under one sample
CHUNK_TARGET_S = 0.010      # keep clock slip well under one sample
MAX_CHUNK_SAMPLES = 200_000


# ----------------------------------------------------------------------
# timing -- must mirror plan_timing() in rabi_daq.py exactly
# ----------------------------------------------------------------------
def plan_timing(polarization_ns, readout_ns, max_tau_ns, gap_ns, tail_ns,
                uwave_delay_ns, laser_delay_ns, align_ns=0):
    front = max(int(uwave_delay_ns), int(laser_delay_ns)) + int(align_ns)
    exp_ns = (int(polarization_ns) + int(gap_ns) + int(max_tau_ns)
              + int(gap_ns) + int(readout_ns) + int(tail_ns))
    exp_pad = (-exp_ns) % SAMPLE_NS
    tail_ns = int(tail_ns) + exp_pad
    exp_ns += exp_pad
    core = front + 2 * exp_ns
    end_pad = MIN_END_PAD_NS + (-(core + MIN_END_PAD_NS)) % SAMPLE_NS
    period_ns = core + end_pad

    ref_readout_ns = (front + int(polarization_ns) + int(gap_ns)
                      + int(max_tau_ns) + int(gap_ns))
    sig_readout_ns = ref_readout_ns + exp_ns

    return {
        "front_ns": front,
        "exp_ns": exp_ns,
        "core_ns": core,
        "period_ns": period_ns,
        "samples_per_period": period_ns // SAMPLE_NS,
        "readout_ns": int(readout_ns),
        "ref_readout_ns": ref_readout_ns,
        "sig_readout_ns": sig_readout_ns,
        "laser_pulses": [
            (front, front + int(polarization_ns)),
            (ref_readout_ns, ref_readout_ns + int(readout_ns)),
            (front + exp_ns, front + exp_ns + int(polarization_ns)),
            (sig_readout_ns, sig_readout_ns + int(readout_ns)),
        ],
        "base_start_ns": core + 1000,
        "base_end_ns": period_ns - 1000,
    }


# ----------------------------------------------------------------------
# fold analysis
# ----------------------------------------------------------------------
def _laser_template(plan):
    """Fractional laser-on coverage of each 1 us sample, one period long.

    Fractional, not binary, because a 1 us readout pulse generally straddles
    a sample boundary and the DAQ's aperture integrates over the sample.
    """
    n = plan["samples_per_period"]
    tpl = np.zeros(n)
    for t0, t1 in plan["laser_pulses"]:
        i0 = int(t0 // SAMPLE_NS)
        i1 = int(min((t1 - 1) // SAMPLE_NS, n - 1))
        for i in range(i0, i1 + 1):
            lo, hi = max(t0, i * SAMPLE_NS), min(t1, (i + 1) * SAMPLE_NS)
            if hi > lo:
                tpl[i] += (hi - lo) / SAMPLE_NS
    return tpl


def find_shift(fold_avg, plan):
    """Circular cross-correlation of the fold against the laser template.

    Returns the integer sample offset between the nominal (trigger-frame)
    time axis and the recorded one.  This absorbs DAQ trigger latency and
    any cable delay, so you never have to know either.
    """
    tpl = _laser_template(plan)
    a = fold_avg - fold_avg.mean()
    t = tpl - tpl.mean()
    xc = np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(t)), n=a.size)
    return int(np.argmax(xc))


def window_idx(t0_ns, t1_ns, shift, n_samples, pad=0):
    """Sample indices covering [t0_ns, t1_ns), widened by `pad` either side.

    The padding is not optional.  A short readout pulse lands at an
    arbitrary phase relative to the sample clock, so its charge can split
    across two samples; taking only the nominal sample throws away a random
    fraction of the signal, which reads as excess noise.
    """
    i0 = int(np.floor(t0_ns / SAMPLE_NS)) - pad + shift
    i1 = int(np.ceil(t1_ns / SAMPLE_NS)) + pad + shift
    return np.arange(i0, i1) % n_samples


def integrate_windows(fold_avg, plan, shift):
    """Return (ref, sig, baseline_level) as baseline-subtracted sums."""
    n = plan["samples_per_period"]
    # ref_i = window_idx(plan["ref_readout_ns"],
    #                    plan["ref_readout_ns"] + plan["readout_ns"], shift, n)
    # sig_i = window_idx(plan["sig_readout_ns"],
    #                    plan["sig_readout_ns"] + plan["readout_ns"], shift, n)
    # ref_i = np.array([(int(plan["ref_readout_ns"] // SAMPLE_NS) + shift) % n])
    # sig_i = np.array([(int(plan["sig_readout_ns"] // SAMPLE_NS) + shift) % n])
    
    c_ref = plan["ref_readout_ns"] + plan["readout_ns"] // 2
    c_sig = plan["sig_readout_ns"] + plan["readout_ns"] // 2
    ref_i = np.array([(int(c_ref // SAMPLE_NS) + shift) % n])
    sig_i = np.array([(int(c_sig // SAMPLE_NS) + shift) % n])
    base_i = window_idx(plan["base_start_ns"], plan["base_end_ns"],
                        shift, n, pad=0)

    base = float(fold_avg[base_i].mean())
    ref = float(fold_avg[ref_i].sum() - base * ref_i.size)
    sig = float(fold_avg[sig_i].sum() - base * sig_i.size)
    return ref, sig, base, ref_i, sig_i, base_i


def _nanmean0(a):
    """nanmean over axis 0 that stays quiet about all-NaN columns."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(a, axis=0)


# ----------------------------------------------------------------------
# acquisition
# ----------------------------------------------------------------------
def _chunk_reps(plan, num_reps):
    per_rep_s = plan["period_ns"] * 1e-9
    by_time = max(1, int(CHUNK_TARGET_S / per_rep_s))
    by_buffer = max(1, MAX_CHUNK_SAMPLES // plan["samples_per_period"])
    return int(min(num_reps, by_time, by_buffer))


def acquire_fold(dig, pulsegen, plan, num_reps, reps_per_chunk=None):
    """Average one period's waveform over num_reps repetitions.

    Returns (fold_avg, reps_used) or (None, 0).
    """
    n_s = plan["samples_per_period"]
    if reps_per_chunk is None:
        reps_per_chunk = _chunk_reps(plan, num_reps)

    acc = np.zeros(n_s)
    done = 0
    while done < num_reps:
        n = int(min(reps_per_chunk, num_reps - done))
        total = n * n_s

        dig.arm(num_triggers=1, samples_per_trigger=total)
        # Two spare periods: the capture starts a little after the first
        # trigger (latency), so the streamer must outlast the burst.
        pulsegen.stream_start(int(n + 2))
        traces = dig.read_traces()

        if traces is None:
            dig.abort()
            print(f"  chunk failed at rep {done}/{num_reps} -- skipping step")
            return (acc / done, done) if done else (None, 0)

        flat = np.asarray(traces).ravel()[:total]
        acc += flat.reshape(n, n_s).sum(axis=0)
        done += n

    return acc / done, done


# ----------------------------------------------------------------------
# calibration -- RUN THIS FIRST
# ----------------------------------------------------------------------
def check_readout_windows(
    nv_sig=None,
    tau_ns=0,
    max_tau_ns=500,
    num_reps=2000,
    polarization_ns=None,
    readout_ns=1000,
    gap_ns=2000,
    tail_ns=2000,
    uwave_ind=0,
    uwave_freq_ghz=2.8322,
    uwave_power_dbm=10,
    vrange=1.0,
    pd_sign=1.0,
    offset_v=0.0,
    uwave_delay_ns=151,
    laser_delay_ns=0,
    align_ns=0,
    do_plot=True,
):
    """Capture one fold and plot it with the windows drawn on.

    What you want to see: two wide bright blocks (the polarization pulses)
    and two narrow spikes (the readouts), with the shaded windows sitting on
    the spikes.  If the readout spikes are not separated from the
    polarization blocks, increase gap_ns.  If the shading is off the spikes,
    the cross-correlation failed -- check that end_pad asymmetry survived.
    """
    tb.reset_cfm()
    kpl.init_kplotlib()

    pulsegen = tb.get_server_pulse_streamer()

    readout_vkey = VirtualLaserKey.SPIN_READOUT
    if polarization_ns is None:
        pol_dict = tb.get_virtual_laser_dict(VirtualLaserKey.SPIN_POL)
        polarization_ns = int(nv_sig.pulse_durations.get(
            VirtualLaserKey.SPIN_POL, pol_dict["duration"]))

    plan = plan_timing(polarization_ns, readout_ns, max_tau_ns, gap_ns,
                       tail_ns, uwave_delay_ns, laser_delay_ns, align_ns)

    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    if uwave_power_dbm is not None:
        sig_gen.set_amp(float(uwave_power_dbm))
    sig_gen.set_freq(float(uwave_freq_ghz))
    sig_gen.uwave_on()

    dig = get_pd_digitizer(srate=SRATE, vrange=vrange, pd_sign=pd_sign,
                           offset_v=offset_v, aperture_us=0.0, timeout_s=30.0)

    # seq_args = [int(tau_ns), int(max_tau_ns), int(polarization_ns),
    #             int(readout_ns), int(gap_ns), int(tail_ns), int(uwave_ind),
    #             readout_vkey.name, None]
    seq_args = [int(tau_ns), int(max_tau_ns), int(polarization_ns),
                int(readout_ns), int(gap_ns), int(tail_ns), int(uwave_ind),
                readout_vkey.name, None, int(align_ns)]

    
    ret = pulsegen.stream_load("rabi_pd.py", tb.encode_seq_args(seq_args))
    _check_period(ret, plan)

    fold, used = acquire_fold(dig, pulsegen, plan, int(num_reps))
    tb.reset_cfm()
    if fold is None:
        print("No data captured.")
        return None

    shift = find_shift(fold, plan)
    ref, sig, base, ref_i, sig_i, base_i = integrate_windows(fold, plan, shift)

    print(f"\n  period          : {plan['period_ns']} ns "
          f"({plan['samples_per_period']} samples)")
    print(f"  reps averaged   : {used}")
    print(f"  measured shift  : {shift} samples "
          f"({shift * SAMPLE_NS / 1000:.1f} us of trigger latency)")
    print(f"  baseline        : {base * 1e3:+.3f} mV")
    print(f"  peak - baseline : {(fold.max() - base) * 1e3:.2f} mV "
          f"({(fold.max() - base) / vrange * 100:.0f}% of range)")
    print(f"  ref window sum  : {ref * 1e3:+.4f} mV*sample "
          f"({ref_i.size} samples)")
    print(f"  sig window sum  : {sig * 1e3:+.4f} mV*sample")
    if ref != 0:
        print(f"  contrast        : {(1 - sig / ref) * 100:+.3f} %")
    if do_plot:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(np.arange(fold.size), fold * 1e3, marker=".", lw=1)
        ax.axhline(base * 1e3, color="gray", lw=0.7, ls="--")
        for idx, color, label in ((ref_i, "tab:blue", "ref window"),
                              (sig_i, "tab:red", "sig window"),
                              (base_i, "tab:green", "baseline")):
            for k, i in enumerate(np.unique(idx)):
                ax.axvspan(i - 0.5, i + 0.5, color=color, alpha=0.18,
                       label=label if k == 0 else None)
        ax.set_xlabel("sample index within one period (1 us each)")
        ax.set_ylabel("photodiode (mV)")
        ax.set_title(f"Folded period, {used} reps, shift = {shift}")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.show(block=True)

    return {"fold": fold, "shift": shift, "plan": plan}


def _check_period(ret, plan):
    """Cross-check the sequence's arithmetic against ours."""
    try:
        ret = list(ret)
        got = int(ret[0])
    except Exception:
        return
    if got != plan["period_ns"]:
        raise RuntimeError(
            f"period mismatch: rabi_pd.py says {got} ns, routine computed "
            f"{plan['period_ns']} ns. plan_timing() has drifted between the "
            "two files -- fix before trusting any window index."
        )


# ----------------------------------------------------------------------
# main sweep
# ----------------------------------------------------------------------
def main(
   nv_sig,
    num_reps=500,
    num_runs=1,
    min_tau=0,
    max_tau=500,
    num_steps=26,
    uwave_ind=0,
    uwave_freq_ghz=2.8312,
    uwave_power_dbm=7,
    polarization_ns=None,
    readout_ns=1000,
    #   readout_ns=300,
    gap_ns=2000,
    tail_ns=2000,
    vrange=0.1,
    pd_sign=1.0,
    offset_v=-0.001025,
    uwave_delay_ns=151,
    laser_delay_ns=0,
    optimize_between_runs=False,
    do_plot=True,
    do_save=True,
    align_ns=340,
):
    """num_reps is per (run, tau).  Total averaging is num_reps * num_runs."""
    print(time.strftime("%Y-%m-%d %H:%M:%S"))
    tb.reset_cfm()
    kpl.init_kplotlib()

    pulsegen = tb.get_server_pulse_streamer()

    tau_ns_list = np.unique(
        np.rint(np.linspace(min_tau, max_tau, num_steps)).astype(int))
    max_tau_ns = int(tau_ns_list.max())

    readout_vkey = VirtualLaserKey.SPIN_READOUT
    if polarization_ns is None:
        if nv_sig is None:
            raise ValueError(
                "pass polarization_ns explicitly when nv_sig is None")
        pol_dict = tb.get_virtual_laser_dict(VirtualLaserKey.SPIN_POL)
        polarization_ns = int(nv_sig.pulse_durations.get(
            VirtualLaserKey.SPIN_POL, pol_dict["duration"]))

    plan = plan_timing(polarization_ns, readout_ns, max_tau_ns, gap_ns,
                       tail_ns, uwave_delay_ns, laser_delay_ns, align_ns)
    ph_ref = plan["ref_readout_ns"] % SAMPLE_NS
    ph_sig = plan["sig_readout_ns"] % SAMPLE_NS
    print(f"  exp_ns            : {plan['exp_ns']} ns "
          f"({plan['exp_ns'] // SAMPLE_NS} samples)")
    print(f"  readout phase     : ref {ph_ref} ns, sig {ph_sig} ns")
    if ph_ref != ph_sig:
        raise RuntimeError(
            f"ref and sig readouts sit at different sub-sample phases "
            f"({ph_ref} vs {ph_sig} ns). exp_ns must be a whole number of "
            f"samples -- the exp_pad correction in plan_timing is missing "
            f"or the two copies have drifted apart."
        )


    n_s = plan["samples_per_period"]
    reps_per_chunk = _chunk_reps(plan, num_reps)

    print(f"  period            : {plan['period_ns']} ns ({n_s} samples)")
    print(f"  reps per chunk    : {reps_per_chunk} "
          f"({reps_per_chunk * plan['period_ns'] * 1e-6:.1f} ms, "
          f"{reps_per_chunk * n_s} samples)")
    print(f"  chunks per step   : {int(np.ceil(num_reps / reps_per_chunk))}")
    print(f"  hardware time/step: "
          f"{num_reps * plan['period_ns'] * 1e-9:.3f} s")

    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    if uwave_power_dbm is not None:
        sig_gen.set_amp(float(uwave_power_dbm))
    sig_gen.set_freq(float(uwave_freq_ghz))
    sig_gen.uwave_on()

    dig = get_pd_digitizer(srate=SRATE, vrange=vrange, pd_sign=pd_sign,
                           offset_v=offset_v, aperture_us=0.0, timeout_s=30.0)

    n_tau = len(tau_ns_list)
    ref_v = np.full((num_runs, n_tau), np.nan)
    sig_v = np.full((num_runs, n_tau), np.nan)
    shifts = np.full((num_runs, n_tau), np.nan)
    # Every fold is kept.  This is the whole point of using a digitizer:
    # if the window turns out to be wrong you re-cut it offline instead of
    # re-running the experiment.
    folds = np.full((num_runs, n_tau, n_s), np.nan)

    timestamp = dm.get_time_stamp()

    fig = ax = ax_raw = line_norm = line_ref = line_sig = None
    if do_plot:
        # Raw REF and SIG on the left, SIG/REF on the right (same layout
        # as confocal_resonance_pd_dig).  REF/SIG here are the baseline-
        # subtracted window sums from integrate_windows(), shown in mV to
        # match the per-step printout.
        fig_w, fig_h = plt.rcParams["figure.figsize"]
        fig, (ax_raw, ax) = plt.subplots(1, 2, figsize=(2 * fig_w, fig_h))
        fig.suptitle("Rabi (DAQ6510 digitize)")
        ax_raw.set_xlabel("MW pulse duration tau (ns)")
        ax_raw.set_ylabel("Photodiode - baseline (mV)")
        (line_ref,) = ax_raw.plot([], [], marker="o", label="REF (MW off)")
        (line_sig,) = ax_raw.plot([], [], marker="o", label="SIG (MW on)")
        ax_raw.legend()
        ax.set_xlabel("MW pulse duration tau (ns)")
        ax.set_ylabel("sig / ref")
        (line_norm,) = ax.plot([], [], marker="o")

    tb.init_safe_stop()
    for run_ind in range(num_runs):
        if tb.safe_stop():
            break
        print(f"\nRun {run_ind + 1}/{num_runs}  "
              f"{time.strftime('%H:%M:%S')}")

        if optimize_between_runs:
            targeting.compensate_for_drift(nv_sig)
            if uwave_power_dbm is not None:
                sig_gen.set_amp(float(uwave_power_dbm))
            sig_gen.set_freq(float(uwave_freq_ghz))
            sig_gen.uwave_on()

        run_t0 = time.perf_counter()
        for step_ind, tau_ns in enumerate(tau_ns_list):
            if tb.safe_stop():
                break

            # seq_args = [int(tau_ns), int(max_tau_ns), int(polarization_ns),
            #             int(readout_ns), int(gap_ns), int(tail_ns),
            #             int(uwave_ind), readout_vkey.name, None]
            seq_args = [int(tau_ns), int(max_tau_ns), int(polarization_ns),
                        int(readout_ns), int(gap_ns), int(tail_ns), int(uwave_ind),
                readout_vkey.name, None, int(align_ns)]


            
            ret = pulsegen.stream_load("rabi_pd.py",
                                       tb.encode_seq_args(seq_args))
            if run_ind == 0 and step_ind == 0:
                _check_period(ret, plan)

            t0 = time.perf_counter()
            fold, used = acquire_fold(dig, pulsegen, plan, int(num_reps),
                                      reps_per_chunk)
            wall = time.perf_counter() - t0
            if fold is None:
                continue

            shift = find_shift(fold, plan)
            ref, sig, base, *_ = integrate_windows(fold, plan, shift)

            ref_v[run_ind, step_ind] = ref
            sig_v[run_ind, step_ind] = sig
            shifts[run_ind, step_ind] = shift
            folds[run_ind, step_ind] = fold

            norm = sig / ref if ref != 0 else np.nan
            print(f"  tau={int(tau_ns):>4d} ns | ref={ref * 1e3:+8.4f} "
                  f"sig={sig * 1e3:+8.4f} mV | norm={norm:.5f} | "
                  f"shift={shift} | {wall:.2f}s ({used} reps)", flush=True)

            if do_plot:
                # Raw REF and SIG, averaged over the runs so far
                line_ref.set_data(tau_ns_list, _nanmean0(ref_v) * 1e3)
                line_sig.set_data(tau_ns_list, _nanmean0(sig_v) * 1e3)
                ax_raw.relim()
                ax_raw.autoscale_view()

                with np.errstate(invalid="ignore", divide="ignore"):
                    norm_live = _nanmean0(sig_v / ref_v)
                line_norm.set_data(tau_ns_list, norm_live)
                ax.relim()
                ax.autoscale_view()
                plt.pause(0.01)

        print(f"  run wall = {time.perf_counter() - run_t0:.1f} s")

        # A shift that wanders between steps means the trigger latency is
        # not stable, and every window is then suspect.
        finite = shifts[np.isfinite(shifts)]
        if finite.size and np.unique(finite).size > 1:
            print(f"  WARNING: fold shift is not constant "
                  f"({sorted(set(finite.astype(int)))}). Trigger latency is "
                  "drifting; windows may be misplaced.")

    with np.errstate(invalid="ignore", divide="ignore"):
        norm_runs = sig_v / ref_v
    norm = np.nanmean(norm_runs, axis=0)
    n_valid = np.sum(np.isfinite(norm_runs), axis=0)
    norm_ste = np.where(n_valid > 1,
                        np.nanstd(norm_runs, axis=0) / np.sqrt(np.maximum(n_valid, 1)),
                        np.nan)

    raw_data = {
        "timestamp": timestamp,
        "nv_sig": nv_sig,
        "readout": "DAQ6510 digitize, periodic fold",
        "srate": SRATE,
        "num_reps": int(num_reps),
        "num_runs": int(num_runs),
        "uwave_ind": int(uwave_ind),
        "uwave_freq_ghz": float(uwave_freq_ghz),
        "uwave_power_dbm": uwave_power_dbm,
        "polarization_ns": int(polarization_ns),
        "readout_ns": int(readout_ns),
        "gap_ns": int(gap_ns),
        "tail_ns": int(tail_ns),
        "period_ns": int(plan["period_ns"]),
        "samples_per_period": int(n_s),
        "vrange": float(vrange),
        "pd_sign": float(pd_sign),
        "tau_ns_list": tau_ns_list.tolist(),
        "ref_v": ref_v.tolist(),
        "sig_v": sig_v.tolist(),
        "fold_shift": shifts.tolist(),
        "folds": folds.tolist(),
        "folds-units": "volts, period-averaged, one row per (run, tau)",
    }
    proc_data = {
        "tau_ns_list": tau_ns_list.tolist(),
        "norm": norm.tolist(),
        "norm_ste": norm_ste.tolist(),
        "contrast": (1.0 - norm).tolist(),
    }

    if do_save:
        path = dm.get_file_path(__file__, dm.get_time_stamp(),
                                getattr(nv_sig, "name", "nv"))
        dm.save_raw_data(raw_data, path)
        if fig is not None:
            dm.save_figure(fig, path)
        print(f"\nSaved to {path}")

    tb.reset_cfm()
    return raw_data, proc_data


def rewindow(raw_data, readout_ns=None, pad=1):
    """Re-cut the saved folds with a different window, no re-measurement.

    Pass a different readout_ns or a different pad and get a new Rabi curve
    out of data you already took.
    """
    plan = plan_timing(raw_data["polarization_ns"],
                       readout_ns or raw_data["readout_ns"],
                       max(raw_data["tau_ns_list"]),
                       raw_data["gap_ns"], raw_data["tail_ns"], 151, 0)
    folds = np.asarray(raw_data["folds"], dtype=float)
    n_runs, n_tau, n_s = folds.shape
    norm = np.full((n_runs, n_tau), np.nan)
    for r in range(n_runs):
        for s in range(n_tau):
            f = folds[r, s]
            if not np.all(np.isfinite(f)):
                continue
            sh = find_shift(f, plan)
            ref, sig, *_ = integrate_windows(f, plan, sh)
            norm[r, s] = sig / ref if ref != 0 else np.nan
    return np.asarray(raw_data["tau_ns_list"]), np.nanmean(norm, axis=0)


if __name__ == "__main__":
    pass