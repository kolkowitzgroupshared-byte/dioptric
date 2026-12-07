# # -*- coding: utf-8 -*-
# """
# confocal_resonance_singlet_scan_pd_powerlock

# The Ti:sapph singlet wavelength scan of confocal_resonance_singlet_scan_pd,
# with the Ti:sapph power held at a target at every wavelength. The half-wave
# plate on the KDC101 in front of the PBS sets the power, and the PM100D on the
# dichroic's leak measures it, exactly as in tisapph_power_lock.

# The measurement itself is the scan's, unchanged: sequence, DAQ capture, window
# freezing, metrics, saved keys, plots. main() below is a copy of the scan's
# main() with the power lock added (every addition is marked POWER LOCK), and
# everything else comes from confocal_resonance_singlet_scan_pd by import, the
# same way confocal_resonance_singlet_probe_sweep_pd uses it. The lock comes
# from tisapph_power_lock by import too, so each piece of code exists once.
# Neither original file is changed.

# WHAT HAPPENS, IN ORDER
# ----------------------
# Once, before run 1:
#   * the leak calibration gives the meter reading that corresponds to the
#     target at every wavelength of the scan (the target is the power between
#     the PBS and the dichroic);
#   * the Ti:sapph goes to the first wavelength, and the plate calibration turns
#     the plate through 90 degrees (about a minute);
#   * the plate is set for the target there, so the priming capture at the
#     start of run 1 sees the target power too.

# At every wavelength point, in every run:
#   1. tune the Ti:sapph and wait settle_s;
#   2. hold the Ti:sapph AOM open (pulse streamer constant()), set the meter's
#      correction wavelength, and set the plate: usually 1-2 moves;
#   3. close the AOM (pulse streamer reset()) and reload the singlet sequence,
#      since constant() took the streamer away from it;
#   4. acquire the point exactly as the scan does. The plate does not move;
#   5. with check_power_after, hold the AOM open once more for one reading of
#      the power, to show whether it held through the acquisition.

# WHY THE LOCK IS HERE AND NOT IN THE SEQUENCE FILE
# -------------------------------------------------
# resonance_tisapph_singlet_scan_pd.py only builds the pulse pattern, and it
# runs inside the pulse streamer's server, which can neither move the motor nor
# read the meter. And while the sequence runs it pulses the Ti:sapph AOM, so
# the meter would read an average over the pattern rather than the power. So
# the plate is set between acquisitions, with the AOM held open.

# TIME
# ----
# Before every point the lock adds settle_s plus a few seconds of plate moves
# and meter readings, and check_power_after about one more second, on top of
# the scan's ~17 s acquisition.

# SAMPLE EXPOSURE
# ---------------
# While the plate is being set, the AOM is open, so the sample sees the
# Ti:sapph continuously for a few seconds before each point, at about the
# target power. During the plate calibration it sees up to the laser's full
# power.

# SAVED, ON TOP OF THE SCAN'S KEYS
# --------------------------------
# Per wavelength: target_power_w, leak_ratio, meter_target_w.
# Per run and wavelength: lock_status, lock_plate_angle_deg, lock_moves,
# lock_power_w (before the dichroic, when the lock finished), power_after_w
# (before the dichroic, after the acquisition), lock_meter_w and lock_tries
# (the meter's own readings). Plus plate_calibration, leak_calibration and
# lock_settings.
# """

# import time
# import traceback
# from collections import Counter

# import labrad
# import matplotlib.pyplot as plt
# import numpy as np

# import utils.kplotlib as kpl
# import utils.tool_belt as tb
# from utils import common
# from utils import data_manager as dm
# from utils.constants import VirtualLaserKey

# # The scan's acquisition stack -- deliberately not its main(). The same
# # coupling confocal_resonance_singlet_probe_sweep_pd uses.
# from majorroutines.confocal.confocal_resonance_singlet_scan_pd import (
#     ALT_FIXED_A,
#     ALT_FIXED_B,
#     ALT_NAMES,
#     ALT_PER_REP,
#     GATE_LABELS,
#     N_GATES,
#     OFF_GATES,
#     ON_GATES,
#     PATTERN_LABELS,
#     SEQ_NAME,
#     _arm_sizing,
#     _build_live_figure,
#     _compute_all_metrics,
#     _describe_windows,
#     _get_pulse_duration_ns,
#     _nanmean_ste,
#     _prime,
#     _report_drift,
#     _update_live_figure,
#     acquire_point,
#     build_seq_args,
#     get_digitizer,
#     plan_from_seq_ret,
#     pooled_metrics,
# )

# # The power lock. EDIT THIS LINE if tisapph_power_lock.py is somewhere else in
# # your repo.
# from majorroutines.calibration.Tisapph_power_lock import (
#     LEAK_CAL_INPUT,
#     LEAK_CAL_LEAK,
#     LEAK_SMOOTH_NM,
#     MOTOR,
#     POWER_METER,
#     HwpPowerLock,
#     _fmt_w,
#     _targets,
#     leak_ratio,
# )


# # ======================================================================
# # MAIN -- the scan's main(), with the power lock added (marked POWER LOCK)
# # ======================================================================


# def main(
#     nv_sig,
#     wavelength_start_nm=840,
#     wavelength_stop_nm=850,
#     num_steps=11,
#     num_reps=4096,
#     num_runs=5,
#     uwave_ind=0,
#     uwave_freq_ghz=None,
#     uwave_power_dbm=None,
#     probe_ns=1_000_000,
#     readout_ns=1000,
#     pol_ns=None,
#     pre_ns=5000,
#     post_ns=10000,
#     trig_trim_ns=0,
#     gap_ns=1000,
#     alt_mode=ALT_PER_REP,
#     do_plot=True,
#     shuffle=True,
#     settle_s=1.0,
#     # ---- PD / DAQ ----
#     vrange=0.1,
#     srate=1_000_000,
#     offset_v=0.0,
#     pd_sign=None,
#     digitizer=None,
#     reps_per_arm=None,
#     max_samples_per_arm=12_000,
#     baseline_mode="tail",
#     window_override=None,
#     prime_reps=32,
#     check_edges="first",
#     metric_mode="per_run",
#     # ---- POWER LOCK ----
#     target_power_w=None,
#     lock_tolerance=0.01,
#     lock_readings=5,
#     pm_average_count=50,
#     leak_calibration=(LEAK_CAL_INPUT, LEAK_CAL_LEAK),
#     leak_smooth_nm=LEAK_SMOOTH_NM,
#     min_power_w=10e-9,
#     check_power_after=True,
# ):
#     """Ti:sapph wavelength sweep with PD + DAQ6510 readout, with the Ti:sapph
#     power held at target_power_w at every point by the half-wave plate. See
#     the module docstring for what happens when.

#     Power-lock args (everything after them is the scan's, unchanged):
#         target_power_w: the power between the PBS and the dichroic, in W.
#             Required. One number for every wavelength, one per wavelength, or
#             a function of the wavelength in nm.
#         lock_tolerance: how close the plate has to get, as a fraction of the
#             target (0.01 = 1 %).
#         lock_readings: meter readings averaged at each plate angle tried, and
#             for the check after each acquisition.
#         pm_average_count: samples the PM100D averages into each reading, about
#             3 ms each.
#         leak_calibration, leak_smooth_nm: as in tisapph_power_lock.main(). None
#             if the meter reads the power directly, with no dichroic.
#         min_power_w: the light check, on the meter: less than this at full
#             transmission stops the scan.
#         check_power_after: read the power again right after each acquisition,
#             about a second per point, to see whether it held.
#         settle_s: the wait after each wavelength change. Now also the wait
#             before the lock reads the power, so it defaults to 1 s here
#             instead of the scan's 0.3 s; your power-vs-wavelength runs used
#             1 s.

#     Args:
#         num_reps: repetitions per wavelength per run. The default of 4096 is
#             the equal-SNR figure derived from your spin-contrast comparison
#             (SNR/rep 0.178 on the ensemble vs 0.0208 on a single NV, i.e. 73x
#             fewer repetitions for the same total SNR). CAVEAT: that ratio was
#             measured on the spin-contrast sequence, not this one. Carrying it
#             over is an assumption -- the printed SNR/rep here is what actually
#             tests it, so check it on the first run.
#         probe_ns: the period is 4 x this and essentially nothing else (99.4%
#             of a block at 1 ms). It is the ONLY parameter that meaningfully
#             changes scan time. Use calibrate_probe_ns() to find how short it
#             can be rather than guessing.
#         readout_ns: 1000 by default, matching the spin-contrast measurements
#             so their SNR figure carries over. The routine integrates the
#             amplifier's whole response bump, so a 1 us pulse does not mean a
#             single sample of signal.
#         gap_ns: dark gap between the Ti:sapph switching off and the green
#             readout starting. The APD sequence had none; a photodiode needs
#             one, because without it the only thing separating probe light
#             from signal is the amplifier's decay time. 1 us costs 0.1% of the
#             period. It also splits the pre-capture into a probe window and a
#             gap window, which together measure how fast any leakage decays --
#             see the leakage report printed each run.
#         trig_trim_ns: SUB-microsecond shift of the trigger, signed, within
#             +/-1000 ns. pre_ns moves the trigger only in whole 1 us samples;
#             this moves it inside one. Use it to stop a 1 us optical pulse
#             straddling two samples -- the DAQ's own trigger latency is an
#             unmeasured constant, so the right value is whatever
#             calibrate_trigger_trim() measures, not zero by assumption.
#             NOTE it cannot close the gap between the green pulse and the PD
#             response: that gap is the amplifier's response time, and moving
#             the trigger shifts the pulse and the response together.
#         pre_ns / post_ns: burst extent before and after the readout. post_ns
#             must be long enough for the response to settle or there is no
#             baseline -- check_bandwidth() tells you how much you need.
#         baseline_mode: 'tail' (default; the settled part of each burst),
#             'pre' (the pre-readout window, only valid once leakage is
#             confirmed absent), or 'none'.
#         NOTE there is no drift compensation and no tracking in this routine.
#             Both were removed: a point takes ~17 s now, not ~20 min, so an
#             optimize cycle costs more than the measurement it guards. Use
#             shuffle=True (the default) so any drift lands as noise across the
#             spectrum rather than as a slope, and watch the run-to-run scatter
#             against the within-run error bars to tell whether drift matters.

#         vrange: 0.1 V. There is no autorange in digitize mode and the
#             instrument snaps UP to the next legal range, so 1.0 costs real
#             SNR at these signal levels.
#         metric_mode: which estimator the PLOT uses -- "per_run" (default;
#             form the ratio inside each run, then average, with the error bar
#             from the run-to-run spread) or "pooled" (average the gate levels
#             over runs first, then form the ratio once, with a jackknife error
#             bar). "pooled" avoids the ratio bias that comes from dividing by a
#             noisy denominator; "per_run" gives the more direct error bar. BOTH
#             are always computed and saved regardless of this setting, under
#             plain and `pooled_` keys, so the two can be compared afterwards.
#             On this experiment they agree to ~3% of one error bar.
#         check_edges: whether to ask the DAQ for relative timestamps.
#             They are used only to verify the gate phase -- and they DOUBLE
#             the transfer, because fetch() pulls READ,REL. Since transfer
#             dominates a long scan, the default "first" verifies on the
#             opening arm and then asks for READ alone, halving every transfer
#             after it. True keeps them for every arm; False never asks.
#             Requires the want_rel patch in pd_daq_counter.py /
#             triggered_KEIT_daq6510.py; without it this is silently ignored
#             and you simply keep paying for the timestamps.
#         window_override: dict to force the burst windows, e.g.
#             {"bump": (5, 9), "base": (14, 16)}. Left alone, they are found
#             once from a priming capture and then frozen for the whole scan.
#     """
#     tb.reset_cfm()
#     kpl.init_kplotlib()

#     pulsegen_server = tb.get_server_pulse_streamer()
#     # NOT tb.get_server_counter() -- that is the tagger, which cannot digitize.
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
#     pol_ns, readout_ns, probe_ns = int(pol_ns), int(readout_ns), int(probe_ns)

#     # Pass the enum NAMES, not the enum objects: LabRAD flattens a
#     # VirtualLaserKey to its lowercase value on the way to the pulse gen
#     # server, and the sequence's lookup is name-first.
#     seq_args = build_seq_args(pol_ns, probe_ns, readout_ns, uwave_ind,
#                               spin_pol_vkey, readout_vkey, pre_ns, post_ns,
#                               trig_trim_ns=trig_trim_ns, gap_ns=gap_ns,
#                               alt_mode=alt_mode)
#     seq_args_string = tb.encode_seq_args(seq_args)

#     ret = pulsegen_server.stream_load(SEQ_NAME, seq_args_string)
#     plan = plan_from_seq_ret(ret)
#     if plan is None:
#         raise RuntimeError(f"{SEQ_NAME} returned no timing breakdown")

#     burst = plan["burst_samples"]
#     reps_per_arm, samples_per_arm = _arm_sizing(
#         num_reps, burst, reps_per_arm, max_samples_per_arm,
#         plan["reps_per_period"])
#     # num_reps must be a whole number of streamer periods too, or the last
#     # arm would deliver an unequal number of A and B repetitions and the
#     # alternation would no longer cancel.
#     rpp = int(plan["reps_per_period"])
#     if int(num_reps) % rpp:
#         num_reps = max(rpp, (int(num_reps) // rpp) * rpp)
#         print(f"num_reps rounded to {num_reps} so each pattern gets the same "
#               f"count ({rpp} repetitions per streamer period)")
#     arms_per_point = int(np.ceil(int(num_reps) / reps_per_arm))

#     wavelengths_nm = np.linspace(wavelength_start_nm, wavelength_stop_nm,
#                                  num_steps)
#     point_s = (int(num_reps) / rpp) * plan["period_ns"] * 1e-9
#     total_s = point_s * num_steps * num_runs

#     print(f"seq file  = {SEQ_NAME}")
#     print(f"seq args  = {seq_args}")
#     print(f"freq      = {uwave_freq_ghz} GHz   power = {uwave_power_dbm} dBm")
#     print(f"pol       = {pol_ns} ns   probe = {probe_ns} ns   "
#           f"read = {readout_ns} ns")
#     print(f"period    = {plan['period_ns']} ns "
#           f"({plan['period_ns'] * 1e-6:.4f} ms), gates "
#           f"{plan['gate_spacing_ns'] * 1e-3:.1f} us apart")
#     print(f"probe is {100 * probe_ns / plan['block_ns']:.1f}% of a block -- "
#           f"it is the only lever on scan time")
#     print(f"burst     = {burst} samples/gate, "
#           f"{N_GATES * burst} samples/rep")
#     print(f"reps      = {num_reps} x {num_runs} runs x {num_steps} steps")
#     print(f"arms      = {reps_per_arm} reps/arm ({samples_per_arm} samples), "
#           f"{arms_per_point} arm(s)/point")
#     print(f"acquisition {point_s:.1f} s/point, {total_s / 60:.1f} min total "
#           f"(plus transfer, settle and tracking)")

#     total_samples = int(num_reps) * N_GATES * burst * num_steps * num_runs
#     if samples_per_arm > 20_000:
#         print(f"NOTE: {total_samples:,} samples will be transferred over the "
#               f"whole scan. triggered_KEIT_daq6510.py currently has "
#               f"USE_BINARY_TRANSFER = False, so these come back as ASCII -- "
#               f"and fetch() pulls READ,REL, so twice that many numbers. On a "
#               f"scan this size the transfer can rival the acquisition; "
#               f"setting USE_BINARY_TRANSFER = True is the single biggest "
#               f"speedup available.")
#     if int(num_runs) < 3:
#         print("NOTE: num_runs<3 gives poor run-to-run scatter, so those error "
#               "bars will be unreliable. The within-run per-repetition error "
#               "bars are unaffected.")

#     # -------------------- POWER LOCK: setup --------------------
#     if target_power_w is None:
#         raise ValueError("Set target_power_w: the power between the PBS and "
#                          "the dichroic to hold, in W.")
#     targets = _targets(target_power_w, wavelengths_nm)
#     # The meter reads the dichroic's leak, a known fraction of the power
#     # before the dichroic at each wavelength, so the lock aims the meter at
#     # target * fraction. Raises now if the scan leaves the calibration.
#     if leak_calibration is None:
#         leak_ratios, leak_record = np.ones(wavelengths_nm.size), None
#     else:
#         ratio_fn, leak_record = leak_ratio(*leak_calibration,
#                                            smooth_nm=leak_smooth_nm)
#         leak_ratios = np.atleast_1d(ratio_fn(wavelengths_nm))
#     meter_targets = targets * leak_ratios
#     # The Ti:sapph AOM channel, from the same wiring entry the sequence gates.
#     # It is held open whenever the lock reads the meter.
#     aom_channel = int(common.get_config_dict()["Wiring"]["PulseGen"][
#         "do_laser_TISAPPH_dm"])
#     if np.ptp(targets) == 0:
#         target_txt = _fmt_w(targets[0])
#     else:
#         target_txt = f"{_fmt_w(targets.min())} to {_fmt_w(targets.max())}"
#     print(f"power     = {target_txt} between the PBS and the dichroic, set by "
#           f"the plate before every point")
#     print(f"            ({settle_s} s settle, then usually 1-2 plate moves, "
#           f"with AOM channel {aom_channel} held open)")

#     cxn = labrad.connect()
#     try:
#         pm = getattr(cxn, POWER_METER)
#         motor = getattr(cxn, MOTOR)
#         # Fail now, not mid-scan, if the sensor doesn't cover the scan.
#         pm.set_wavelength(float(wavelengths_nm.max()))
#         pm.set_wavelength(float(wavelengths_nm.min()))
#         pm_average_count = int(pm.set_average_count(int(pm_average_count)))
#         lock = HwpPowerLock(pm, motor, lock_tolerance, lock_readings)
#     except BaseException:
#         cxn.disconnect()
#         raise

#     # -------------------- Storage --------------------
#     shape = (num_runs, num_steps)
#     ms0_off_counts = np.full(shape, np.nan)
#     ms0_on_counts = np.full(shape, np.nan)
#     ms1_off_counts = np.full(shape, np.nan)
#     ms1_on_counts = np.full(shape, np.nan)
#     gate_std = np.full((num_runs, num_steps, N_GATES), np.nan)
#     gate_n = np.zeros((num_runs, num_steps), dtype=int)
#     paired_delta = np.full(shape, np.nan)      # per-rep (on-off) differencing
#     paired_delta_ste = np.full(shape, np.nan)
#     leakage_v = np.full(shape, np.nan)
#     leakage_tail_v = np.full(shape, np.nan)
#     leakage_gap_v = np.full(shape, np.nan)
#     burst_shapes = np.full((num_runs, num_steps, N_GATES, burst), np.nan)
#     snr_per_rep = np.full(shape, np.nan)

#     # ---- per-pattern gate levels, the point of alternating ----
#     # (runs, steps, pattern, gate) in CANONICAL gate order, pattern 0 = A
#     # (Ti:sapph on the late gate of each pair), 1 = B (on the early gate).
#     #
#     #   resp(A) = true + leakage + drift        resp(B) = true + leakage - drift
#     #
#     # so the half-sum is the drift-free answer and the half-difference IS the
#     # drift -- which is what separates a real Ti:sapph effect from a
#     # millisecond-scale baseline slope, because leakage swaps with the pattern
#     # and drift does not. In the fixed modes only one slice is filled.
#     n_pat = len(PATTERN_LABELS)
#     pattern_levels = np.full((num_runs, num_steps, n_pat, N_GATES), np.nan)
#     pattern_n = np.zeros((num_runs, num_steps, n_pat), dtype=int)

#     # ---- POWER LOCK, per run and wavelength ----
#     lock_status = [[None] * int(num_steps) for _ in range(int(num_runs))]
#     lock_tries = [[None] * int(num_steps) for _ in range(int(num_runs))]
#     lock_angle = np.full(shape, np.nan)
#     lock_moves = np.full(shape, np.nan)
#     lock_meter = np.full(shape, np.nan)   # W on the meter when the lock ended
#     lock_power = np.full(shape, np.nan)   # the same, as W before the dichroic
#     power_after = np.full(shape, np.nan)  # the same, after acquiring
#     plate_fit = None

#     timestamp = dm.get_time_stamp()
#     windows = None
#     bad_arm_total = 0

#     fig = axes = handles = None
#     power_fig = power_ax = None
#     if do_plot:
#         # Built first, so the scan's figure stays the current one for the
#         # plt.tight_layout() inside _update_live_figure().
#         power_fig, power_ax = plt.subplots(figsize=(7, 3.6))
#         fig, axes, handles = _build_live_figure()

#     def _build_raw_data_dict(elapsed_s_local):
#         metrics_local = _compute_all_metrics(
#             ms0_off_counts, ms0_on_counts, ms1_off_counts, ms1_on_counts)
#         # The other estimator: average the levels over runs, then divide.
#         # Saved alongside so the ratio-bias question is answerable from the
#         # file rather than by re-deriving it. See pooled_metrics().
#         pooled_m, pooled_e = pooled_metrics(
#             ms0_off_counts, ms0_on_counts, ms1_off_counts, ms1_on_counts)
#         ms0_off_m, ms0_off_s = _nanmean_ste(ms0_off_counts)
#         ms1_off_m, ms1_off_s = _nanmean_ste(ms1_off_counts)
#         ms0_on_m, ms0_on_s = _nanmean_ste(ms0_on_counts)
#         ms1_on_m, ms1_on_s = _nanmean_ste(ms1_on_counts)
#         resp_ms0_m, resp_ms0_s = _nanmean_ste(metrics_local["ms0_response"])
#         resp_ms1_m, resp_ms1_s = _nanmean_ste(metrics_local["ms1_response"])
#         delta_resp_m, delta_resp_s = _nanmean_ste(metrics_local["delta_response"])
#         spin_off_m, spin_off_s = _nanmean_ste(metrics_local["spin_contrast_off"])
#         spin_on_m, spin_on_s = _nanmean_ste(metrics_local["spin_contrast_on"])
#         delta_spin_m, delta_spin_s = _nanmean_ste(
#             metrics_local["delta_spin_contrast"])
#         return {
#             # ---- keys identical to the APD version, so every existing
#             # ---- plot_*_from_loaded() helper works on this data unchanged.
#             # ---- The *_counts arrays hold VOLTS above baseline, not counts.
#             "timestamp": timestamp,
#             "elapsed_s": elapsed_s_local,
#             "nv_sig": nv_sig,
#             "wavelengths_nm": wavelengths_nm.tolist(),
#             "num_reps": int(num_reps),
#             "num_runs": int(num_runs),
#             "uwave_ind": int(uwave_ind),
#             "uwave_freq_ghz": float(uwave_freq_ghz),
#             "uwave_power_dbm": float(uwave_power_dbm),
#             "pol_ns": int(pol_ns),
#             "probe_ns": int(probe_ns),
#             "readout_ns": int(readout_ns),
#             "laser_power": None,
#             "ms0_off_counts": ms0_off_counts.tolist(),
#             "ms0_on_counts": ms0_on_counts.tolist(),
#             "ms1_off_counts": ms1_off_counts.tolist(),
#             "ms1_on_counts": ms1_on_counts.tolist(),
#             "ms0_off_mean": ms0_off_m.tolist(), "ms0_off_ste": ms0_off_s.tolist(),
#             "ms1_off_mean": ms1_off_m.tolist(), "ms1_off_ste": ms1_off_s.tolist(),
#             "ms0_on_mean": ms0_on_m.tolist(), "ms0_on_ste": ms0_on_s.tolist(),
#             "ms1_on_mean": ms1_on_m.tolist(), "ms1_on_ste": ms1_on_s.tolist(),
#             "contrast_ms0_mean": resp_ms0_m.tolist(),
#             "contrast_ms0_ste": resp_ms0_s.tolist(),
#             "contrast_ms1_mean": resp_ms1_m.tolist(),
#             "contrast_ms1_ste": resp_ms1_s.tolist(),
#             "delta_contrast_mean": delta_resp_m.tolist(),
#             "delta_contrast_ste": delta_resp_s.tolist(),
#             "spin_contrast_off_mean": spin_off_m.tolist(),
#             "spin_contrast_off_ste": spin_off_s.tolist(),
#             "spin_contrast_on_mean": spin_on_m.tolist(),
#             "spin_contrast_on_ste": spin_on_s.tolist(),
#             "delta_spin_contrast_mean": delta_spin_m.tolist(),
#             "delta_spin_contrast_ste": delta_spin_s.tolist(),
#             # ---- PD/DAQ additions ----
#             "readout_units": "volts_above_baseline",
#             "detector": "photodiode + Keithley DAQ6510 digitize",
#             "gate_labels": list(GATE_LABELS),
#             "gate_std_v": gate_std.tolist(),
#             "gate_n": gate_n.tolist(),
#             "paired_delta_response": paired_delta.tolist(),
#             "paired_delta_response_ste": paired_delta_ste.tolist(),
#             "snr_per_rep": snr_per_rep.tolist(),
#             "leakage_probe_v": leakage_v.tolist(),
#             "leakage_tail_v": leakage_tail_v.tolist(),
#             "burst_avg_v": burst_shapes.tolist(),
#             # Gate levels split by Ti:sapph pattern: (runs, steps, 2, 4) in
#             # CANONICAL gate order. Half-sum = drift-free, half-difference =
#             # the drift itself. Only meaningful when alt_mode == 2.
#             "pattern_levels_v": pattern_levels.tolist(),
#             "pattern_n": pattern_n.tolist(),
#             "pattern_labels": {str(k): list(v)
#                                for k, v in PATTERN_LABELS.items()},
#             "alt_mode": int(plan["alt_mode"]),
#             "alt_mode_name": ALT_NAMES[int(plan["alt_mode"])],
#             "n_blocks": int(plan["n_blocks"]),
#             "reps_per_period": int(plan["reps_per_period"]),
#             # Canonical from here on: raw captures are permuted at acquisition
#             # so every saved array is already in CANON_LABELS order.
#             "gate_order_canonical": True,
#             "burst_samples": int(burst),
#             "burst_window_bump": list(windows["bump"]) if windows else None,
#             "burst_window_base": list(windows["base"]) if windows else None,
#             "burst_window_pre": list(windows["pre"]) if windows else None,
#             "baseline_mode": baseline_mode,
#             "pd_sign": int(pd_sign) if pd_sign is not None else None,
#             "vrange": float(vrange),
#             "srate": int(srate),
#             "pre_ns": int(plan["pre_ns"]),
#             "post_ns": int(plan["post_ns"]),
#             "gap_ns": int(plan.get("gap_ns", 0)),
#             "leakage_gap_v": leakage_gap_v.tolist(),
#             "trig_trim_ns": int(plan["trig_trim_ns"]),
#             "period_ns": int(plan["period_ns"]),
#             "block_ns": int(plan["block_ns"]),
#             "rep_pad_ns": int(plan["rep_pad_ns"]),
#             "reps_per_arm": int(reps_per_arm),
#             "bad_arms": int(bad_arm_total),
#             "check_edges": str(check_edges),
#             "shuffle": bool(shuffle),
#             "settle_s": float(settle_s),
#             # ---- POWER LOCK. Powers are between the PBS and the dichroic,
#             # ---- except lock_meter_w and lock_tries, which are the meter's
#             # ---- readings on the leak: divide by leak_ratio to convert.
#             "power_lock": True,
#             "target_power_w": targets.tolist(),
#             "leak_ratio": leak_ratios.tolist(),
#             "meter_target_w": meter_targets.tolist(),
#             "lock_status": lock_status,
#             "lock_plate_angle_deg": lock_angle.tolist(),
#             "lock_moves": lock_moves.tolist(),
#             "lock_power_w": lock_power.tolist(),
#             "lock_meter_w": lock_meter.tolist(),
#             "power_after_w": power_after.tolist(),
#             "lock_tries": lock_tries,
#             "plate_calibration": plate_fit,
#             "leak_calibration": leak_record,
#             "lock_settings": {
#                 "tolerance": float(lock_tolerance),
#                 "readings": int(lock_readings),
#                 "pm_average_count": int(pm_average_count),
#                 "min_power_w": float(min_power_w),
#                 "check_power_after": bool(check_power_after),
#                 "aom_channel": int(aom_channel),
#                 "power_meter": POWER_METER,
#                 "motor": MOTOR,
#             },
#         }

#     # Timestamps double the transfer; see check_edges in the docstring.
#     _rel_capable = hasattr(dig, "want_rel")
#     if _rel_capable:
#         dig.want_rel = (check_edges is not False)
#         if check_edges == "first":
#             print("edge check: timestamps on for the first arm, then off "
#                   "(halves every transfer after it)")
#         elif check_edges is False:
#             print("edge check: OFF for the whole scan -- transfers are halved, "
#                   "but a dropped trigger edge will not be caught")
#     elif check_edges != "first":
#         print("NOTE: this pd_daq_counter.py has no want_rel support, so "
#               "timestamps are always fetched and check_edges is ignored. "
#               "Patching it halves every transfer.")

#     # -------------------- POWER LOCK: plate calibration, once ----------------
#     try:
#         wl0 = float(wavelengths_nm[0])
#         print(f"\ncalibrating the plate at {wl0:.3f} nm (about a minute; "
#               f"everything after the PBS briefly gets full power)...")
#         tisapph.set_wavelength_nm(wl0)
#         time.sleep(settle_s)
#         plate_fit = _calibrate_plate(lock, pm, pulsegen_server, aom_channel,
#                                      wl0, min_power_w)
#         print(f"  before the dichroic: "
#               f"{_fmt_w(plate_fit['full_power_w'] / leak_ratios[0])} at full "
#               f"transmission, "
#               f"{_fmt_w(plate_fit['minimum_power_w'] / leak_ratios[0])} at "
#               f"the minimum")
#         # Set the plate for the first wavelength too, so the priming capture
#         # at the start of run 1 already sees the target power.
#         first = _lock_at(lock, pm, pulsegen_server, aom_channel, wl0,
#                          meter_targets[0])
#         print(f"  set for {_fmt_w(targets[0])}: "
#               f"{_fmt_w(first['power_w'] / leak_ratios[0])}, "
#               f"{first['status']}")
#     except BaseException:
#         cxn.disconnect()
#         tb.reset_cfm()
#         raise

#     tb.init_safe_stop()
#     start_time = time.time()
#     _first_point_done = False

#     try:
#         for run_ind in range(int(num_runs)):
#             if tb.safe_stop():
#                 break
#             print(f"\nRun {run_ind + 1}/{num_runs}")

#             # NO drift compensation anywhere in this routine, deliberately.
#             # Every wavelength point is now ~17 s rather than ~20 min, so an
#             # optimize cycle costs more than the measurement it protects. With
#             # shuffle=True the sweep order is randomised, so any drift that
#             # does occur spreads across the spectrum as noise instead of
#             # piling up as a slope -- which is the failure that tracking
#             # existed to prevent. Run-to-run scatter is the check: if it
#             # exceeds the within-run error bars, drift is real and worth
#             # revisiting.
#             pulsegen_server.stream_load(SEQ_NAME, seq_args_string)
#             sig_gen.set_amp(float(uwave_power_dbm))
#             sig_gen.set_freq(float(uwave_freq_ghz))
#             sig_gen.uwave_on()

#             # Sign and windows are fixed ONCE, on the first run, and frozen
#             # for the whole scan. Re-deriving them per wavelength would let
#             # the window follow the signal and bias every ratio.
#             if windows is None:
#                 pd_sign, windows, _shape0 = _prime(
#                     dig, pulsegen_server, plan, pd_sign, prime_reps,
#                     baseline_mode, window_override)
#                 print(f"  {_describe_windows(windows, plan)}")
#                 for w in windows["warnings"]:
#                     print(f"  WARNING: {w}")
#                 pulsegen_server.stream_load(SEQ_NAME, seq_args_string)

#             sweep_order = np.arange(num_steps)
#             if shuffle:
#                 np.random.shuffle(sweep_order)

#             for step_ind in sweep_order:
#                 if tb.safe_stop():
#                     break

#                 wl_nm = float(wavelengths_nm[step_ind])
#                 tisapph.set_wavelength_nm(wl_nm)
#                 time.sleep(settle_s)

#                 # ---- POWER LOCK: set the plate for this wavelength ----
#                 ratio_here = float(leak_ratios[step_ind])
#                 lk = _lock_at(lock, pm, pulsegen_server, aom_channel, wl_nm,
#                               meter_targets[step_ind])
#                 p_lock = lk["power_w"] / ratio_here
#                 lock_status[run_ind][step_ind] = lk["status"]
#                 lock_angle[run_ind, step_ind] = lk["angle_deg"]
#                 lock_moves[run_ind, step_ind] = lk["moves"]
#                 lock_meter[run_ind, step_ind] = lk["power_w"]
#                 lock_power[run_ind, step_ind] = p_lock
#                 lock_tries[run_ind][step_ind] = {
#                     "angle_deg": lk["angles_deg"], "meter_w": lk["powers_w"]}
#                 if (lk["status"] == "above_max"
#                         and lk["power_w"] < min_power_w):
#                     raise RuntimeError(
#                         f"Only {lk['power_w']:.3g} W on the meter at full "
#                         f"transmission at {wl_nm:.3f} nm, below min_power_w "
#                         f"= {min_power_w:.3g} W: the light is gone. Check "
#                         "the shutter and the Ti:sapph.")
#                 print(f"  wl={wl_nm:.3f} nm | power {_fmt_w(p_lock)} "
#                       f"({100 * (p_lock / targets[step_ind] - 1):+.2f} %), "
#                       f"plate {lk['angle_deg']:.3f} deg, {lk['moves']} "
#                       f"move(s), {lk['status']}")
#                 # The lock opened the AOM with constant() and closed it with
#                 # reset(), which leaves the streamer without the sequence.
#                 # Reload it, as the scan does after priming.
#                 pulsegen_server.stream_load(SEQ_NAME, seq_args_string)

#                 res = acquire_point(dig, pulsegen_server, plan, num_reps,
#                                     reps_per_arm, pd_sign, windows,
#                                     baseline_mode)
#                 if res is None:
#                     print(f"  wl={wl_nm:.3f} nm | no usable data")
#                     continue
#                 # ---- POWER LOCK: did the power hold through acquisition? ----
#                 p_after = np.nan
#                 if check_power_after:
#                     p_after = _read_power(pm, pulsegen_server, aom_channel,
#                                           lock_readings) / ratio_here
#                     power_after[run_ind, step_ind] = p_after
#                 for msg in res["messages"]:
#                     print(f"    {msg}")
#                 bad_arm_total += res["n_bad_arms"]

#                 # Already in CANON_LABELS order -- acquire_point permutes
#                 # each repetition by its own pattern, so from here down the
#                 # wiring is invisible and every formula below is the original.
#                 v = res["vals"]                      # (n_rep, 4), canonical
#                 means = np.nanmean(v, axis=0)
#                 stds = np.nanstd(v, axis=0, ddof=1) if v.shape[0] > 1 else np.zeros(4)

#                 ms0_off_counts[run_ind, step_ind] = means[0]
#                 ms0_on_counts[run_ind, step_ind] = means[1]
#                 ms1_off_counts[run_ind, step_ind] = means[2]
#                 ms1_on_counts[run_ind, step_ind] = means[3]
#                 gate_std[run_ind, step_ind] = stds
#                 gate_n[run_ind, step_ind] = v.shape[0]
#                 burst_shapes[run_ind, step_ind] = res["burst_avg"]

#                 # Split the same repetitions by Ti:sapph pattern. Nothing
#                 # above is affected -- this is a second view of identical data.
#                 pat = res.get("pattern")
#                 if pat is not None:
#                     for g in range(n_pat):
#                         sel = (np.asarray(pat) == g)
#                         if sel.any():
#                             pattern_levels[run_ind, step_ind, g] = np.nanmean(
#                                 v[sel], axis=0)
#                             pattern_n[run_ind, step_ind, g] = int(sel.sum())

#                 # Paired differencing: all four gates of one repetition sit
#                 # inside the same ~4 ms, so common-mode laser drift cancels
#                 # here instead of averaging in.
#                 with np.errstate(divide="ignore", invalid="ignore"):
#                     d0 = (v[:, 1] - v[:, 0]) / v[:, 0]
#                     d1 = (v[:, 3] - v[:, 2]) / v[:, 2]
#                     dd = d1 - d0
#                 dd = dd[np.isfinite(dd)]
#                 if dd.size > 1:
#                     paired_delta[run_ind, step_ind] = float(np.mean(dd))
#                     paired_delta_ste[run_ind, step_ind] = float(
#                         np.std(dd, ddof=1) / np.sqrt(dd.size))

#                 # SNR per repetition of the ms0 Ti:sapph response -- the
#                 # number that tests whether the 73x reps assumption holds.
#                 raw_d0 = v[:, 1] - v[:, 0]
#                 if raw_d0.size > 1 and np.std(raw_d0, ddof=1) > 0:
#                     snr_per_rep[run_ind, step_ind] = float(
#                         np.mean(raw_d0) / np.std(raw_d0, ddof=1))

#                 pre_lv = np.nanmean(res["pre"], axis=0)
#                 base_lv = np.nanmean(res["base"], axis=0)
#                 leakage_v[run_ind, step_ind] = float(
#                     np.mean(pre_lv[ON_GATES]) - np.mean(pre_lv[OFF_GATES]))
#                 leakage_tail_v[run_ind, step_ind] = float(
#                     np.mean(base_lv[ON_GATES]) - np.mean(base_lv[OFF_GATES]))
#                 gap_lv = np.nanmean(res["gap"], axis=0)
#                 leakage_gap_v[run_ind, step_ind] = float(
#                     np.mean(gap_lv[ON_GATES]) - np.mean(gap_lv[OFF_GATES]))

#                 if (not _first_point_done) and _rel_capable \
#                         and check_edges == "first":
#                     dig.want_rel = False
#                     _first_point_done = True

#                 m = _compute_all_metrics(means[0], means[1], means[2], means[3])
#                 pl = pattern_levels[run_ind, step_ind]
#                 drift = np.nan
#                 if np.all(np.isfinite(pl)):
#                     ma = _compute_all_metrics(*pl[ALT_FIXED_A])
#                     mb = _compute_all_metrics(*pl[ALT_FIXED_B])
#                     drift = 0.5 * (ma["ms0_response"] - mb["ms0_response"])
#                 print(f"  wl={wl_nm:.3f} nm | "
#                       f"ms0_off={means[0]:.6g} ms0_on={means[1]:.6g} "
#                       f"ms1_off={means[2]:.6g} ms1_on={means[3]:.6g} V | "
#                       f"resp0={m['ms0_response']:.4e} "
#                       f"resp1={m['ms1_response']:.4e} "
#                       f"delta={m['delta_response']:.4e} | "
#                       f"SNR/rep={snr_per_rep[run_ind, step_ind]:.4f}"
#                       + ("" if not np.isfinite(drift)
#                          else f" | drift={drift:+.4e}")
#                       + ("" if not np.isfinite(p_after)
#                          else f" | power after {_fmt_w(p_after)}"))


#             # ---- end of run ----
#             leak = np.nanmean(leakage_v[run_ind])
#             leak_gap = np.nanmean(leakage_gap_v[run_ind])
#             leak_tail = np.nanmean(leakage_tail_v[run_ind])
#             sig_level = np.nanmean(
#                 [ms0_off_counts[run_ind], ms0_on_counts[run_ind]])
#             # Three points on the same decay: probe (Ti:sapph on), gap
#             # (gap_ns after it switched off), tail (much later). The ratio
#             # between them is what says whether any of it survives to the
#             # readout window, which sits between the gap and the tail.
#             print(f"  Ti:sapph leakage this run  "
#                   f"probe {leak:+.6f} | gap {leak_gap:+.6f} | "
#                   f"tail {leak_tail:+.6f} V   (signal {sig_level:.6f} V)")
#             if np.isfinite(leak) and np.isfinite(leak_gap) and abs(leak) > 0:
#                 print(f"    decayed to {100 * abs(leak_gap / leak):.1f}% of "
#                       f"its probe value in the {int(plan.get('gap_ns', 0))} ns "
#                       f"gap")
#             if np.isfinite(leak_tail) and np.isfinite(sig_level) and sig_level:
#                 if abs(leak_tail) > 0.05 * abs(sig_level):
#                     print("  WARNING: the probe has not settled by readout "
#                           "time. It inflates BOTH response curves and cancels "
#                           "in delta_response -- the delta will look clean "
#                           "while the single-state curves are wrong.")

#             # ---- what the alternation bought, this run ----
#             _report_drift(pattern_levels[run_ind])
#             # ---- what the power lock did, this run ----
#             _report_lock(lock_status[run_ind], lock_power[run_ind],
#                          power_after[run_ind], targets)

#             if do_plot:
#                 _update_power_figure(power_fig, power_ax, wavelengths_nm,
#                                      targets, lock_power[:run_ind + 1],
#                                      power_after[:run_ind + 1])
#                 sl = slice(None, run_ind + 1)
#                 ms0_off_m, ms0_off_s = _nanmean_ste(ms0_off_counts[sl])
#                 ms1_off_m, ms1_off_s = _nanmean_ste(ms1_off_counts[sl])
#                 ms0_on_m, ms0_on_s = _nanmean_ste(ms0_on_counts[sl])
#                 ms1_on_m, ms1_on_s = _nanmean_ste(ms1_on_counts[sl])
#                 if metric_mode == "pooled":
#                     # Average the gate levels over runs, THEN divide. Avoids
#                     # the bias from dividing by a noisy per-run denominator;
#                     # error bars come from leave-one-run-out. See
#                     # pooled_metrics().
#                     pm, pe = pooled_metrics(
#                         ms0_off_counts[sl], ms0_on_counts[sl],
#                         ms1_off_counts[sl], ms1_on_counts[sl])
#                     resp0_m, resp0_s = pm["ms0_response"], pe["ms0_response"]
#                     resp1_m, resp1_s = pm["ms1_response"], pe["ms1_response"]
#                     dresp_m, dresp_s = pm["delta_response"], pe["delta_response"]
#                 else:
#                     mr = _compute_all_metrics(
#                         ms0_off_counts[sl], ms0_on_counts[sl],
#                         ms1_off_counts[sl], ms1_on_counts[sl])
#                     resp0_m, resp0_s = _nanmean_ste(mr["ms0_response"])
#                     resp1_m, resp1_s = _nanmean_ste(mr["ms1_response"])
#                     dresp_m, dresp_s = _nanmean_ste(mr["delta_response"])
#                 _update_live_figure(
#                     wavelengths_nm, axes, handles,
#                     ms0_off_m, ms1_off_m, ms0_on_m, ms1_on_m,
#                     ms0_off_ste=ms0_off_s, ms1_off_ste=ms1_off_s,
#                     ms0_on_ste=ms0_on_s, ms1_on_ste=ms1_on_s,
#                     resp_ms0_mean=resp0_m, resp_ms1_mean=resp1_m,
#                     resp_ms0_ste=resp0_s, resp_ms1_ste=resp1_s,
#                     delta_resp_mean=dresp_m, delta_resp_ste=dresp_s,
#                     burst_by_gate=np.nanmean(burst_shapes[run_ind], axis=0),
#                     windows=windows)

#             # Per-run incremental save -- wrapped so save failures never abort
#             # the routine. Each file is a self-contained snapshot through
#             # `run_ind`; remaining runs stay NaN.
#             try:
#                 nv_name = getattr(nv_sig, "name", "nv")
#                 per_run_path = dm.get_file_path(
#                     __file__, dm.get_time_stamp(),
#                     f"{nv_name}-run{run_ind + 1:03d}",
#                     subfolder=f"per_run/{timestamp}-{nv_name}")
#                 dm.save_raw_data(
#                     _build_raw_data_dict(time.time() - start_time),
#                     per_run_path)
#                 print(f"  [per-run save] {per_run_path}")
#             except Exception:
#                 print("  [per-run save] FAILED -- continuing")
#                 print(traceback.format_exc())

#     except Exception:
#         print(traceback.format_exc())
#         raise
#     finally:
#         try:
#             sig_gen.uwave_off()
#         except Exception:
#             pass
#         # PDDaqDigitizer is a module-level singleton, so leaving want_rel off
#         # would silently disable the dropped-edge check for anything run later
#         # in this session. Put it back.
#         if _rel_capable:
#             dig.want_rel = True
#         tb.reset_cfm()
#         try:
#             cxn.disconnect()
#         except Exception:
#             pass

#     elapsed_s = time.time() - start_time
#     raw_data = _build_raw_data_dict(elapsed_s)

#     ts = dm.get_time_stamp()
#     file_path = dm.get_file_path(__file__, ts, getattr(nv_sig, "name", "nv"))
#     dm.save_raw_data(raw_data, file_path)
#     if fig is not None:
#         dm.save_figure(fig, file_path)
#     if power_fig is not None:
#         dm.save_figure(power_fig, dm.get_file_path(
#             __file__, ts, f"{getattr(nv_sig, 'name', 'nv')}-power"))

#     print(f"\nSaved data to {file_path}")
#     _report_lock([s for row in lock_status for s in row], lock_power.ravel(),
#                  power_after.ravel(), np.tile(targets, int(num_runs)),
#                  label="power lock, whole scan", indent="")
#     print(f"Elapsed time = {elapsed_s:.1f} s "
#           f"({elapsed_s / max(total_s, 1e-9):.2f}x the bare acquisition time)")
#     if bad_arm_total:
#         print(f"WARNING: {bad_arm_total} arm(s) were discarded. Run "
#               f"check_gate_timing() -- the trigger model may not be keeping "
#               f"up with the gate spacing.")
#     med_snr = np.nanmedian(snr_per_rep)
#     if np.isfinite(med_snr):
#         print(f"median SNR per repetition = {med_snr:.4f} "
#               f"-> {med_snr * np.sqrt(int(num_reps)):.1f} per point per run")

#     if do_plot and fig is not None:
#         plt.show(block=False)
#         plt.pause(0.5)

#     return raw_data


# # ======================================================================
# # POWER LOCK HELPERS
# # ======================================================================


# def _lock_at(lock, pm, pulsegen_server, aom_channel, wavelength_nm,
#              meter_target_w):
#     """Set the plate so the meter reads meter_target_w at this wavelength.

#     Holds the Ti:sapph AOM open for the readings, since the sequence would
#     only pulse it, then closes it with reset(). The caller reloads the
#     sequence afterwards: constant() and reset() take the streamer away from
#     it.
#     """
#     pulsegen_server.constant([aom_channel], [], [])
#     try:
#         pm.set_wavelength(float(wavelength_nm))
#         return lock.set_power(float(meter_target_w))
#     finally:
#         pulsegen_server.reset()


# def _calibrate_plate(lock, pm, pulsegen_server, aom_channel, wavelength_nm,
#                      min_power_w):
#     """The plate calibration turn (HwpPowerLock.calibrate) with the AOM held
#     open, at the wavelength the Ti:sapph is already tuned to."""
#     pulsegen_server.constant([aom_channel], [], [])
#     try:
#         pm.set_wavelength(float(wavelength_nm))
#         return lock.calibrate(min_power_w)
#     finally:
#         pulsegen_server.reset()


# def _read_power(pm, pulsegen_server, aom_channel, n):
#     """Mean of n meter readings with the AOM held open, in W on the meter."""
#     pulsegen_server.constant([aom_channel], [], [])
#     try:
#         return float(np.mean([pm.get_power() for _ in range(int(n))]))
#     finally:
#         pulsegen_server.reset()


# def _report_lock(statuses, powers, after, targets,
#                  label="power lock this run", indent="  "):
#     """One line: how the lock ended at each point, how far the power was from
#     the target, and how far it moved during the acquisitions."""
#     done = np.array([s is not None for s in statuses])
#     if not done.any():
#         return
#     counts = Counter(s for s in statuses if s is not None)
#     powers = np.asarray(powers, dtype=float)[done]
#     after = np.asarray(after, dtype=float)[done]
#     targets = np.asarray(targets, dtype=float)[done]
#     off = 100 * (powers / targets - 1)
#     line = (f"{indent}{label}: "
#             + ", ".join(f"{n} {s}" for s, n in counts.most_common())
#             + f" | {np.nanmin(off):+.2f} to {np.nanmax(off):+.2f} % from "
#               f"target")
#     moved = 100 * (after / powers - 1)
#     if np.isfinite(moved).any():
#         line += (f" | after acquiring {np.nanmin(moved):+.2f} to "
#                  f"{np.nanmax(moved):+.2f} % from the set power")
#     print(line)


# def _update_power_figure(fig, ax, wavelengths_nm, targets, lock_power,
#                          power_after):
#     """Redraw the power figure: the target, the power the plate set before
#     each point, and the power read again after acquiring, for every run so
#     far. Drawn on screen by the plt.pause() in _update_live_figure()."""
#     wl = np.tile(wavelengths_nm, len(lock_power))
#     ax.cla()
#     ax.plot(wavelengths_nm, 1e3 * np.asarray(targets), "-", color="k", lw=1,
#             label="target")
#     ax.plot(wl, 1e3 * np.ravel(lock_power), "o", ms=4, alpha=0.6,
#             label="set by the plate")
#     if np.isfinite(power_after).any():
#         ax.plot(wl, 1e3 * np.ravel(power_after), "x", ms=5, alpha=0.6,
#                 label="after acquiring")
#     ax.set_xlabel("Ti:sapph wavelength (nm)")
#     ax.set_ylabel("before the dichroic (mW)")
#     ax.set_title("Ti:sapph power, held by the plate")
#     ax.grid(True, linestyle="--", alpha=0.5)
#     ax.legend(fontsize=8)
#     fig.tight_layout()



















### New version
# -*- coding: utf-8 -*-
"""
confocal_resonance_singlet_scan_pd_powerlock

The Ti:sapph singlet wavelength scan of confocal_resonance_singlet_scan_pd,
with the Ti:sapph power held at a target at every wavelength. The half-wave
plate on the KDC101 in front of the PBS sets the power, and the PM100D on the
dichroic's leak measures it, exactly as in tisapph_power_lock.

The measurement itself is the scan's, unchanged: sequence, DAQ capture, window
freezing, metrics, saved keys, plots. main() below is a copy of the scan's
main() with the power lock added (every addition is marked POWER LOCK), and
everything else comes from confocal_resonance_singlet_scan_pd by import, the
same way confocal_resonance_singlet_probe_sweep_pd uses it. The lock comes
from tisapph_power_lock by import too, so each piece of code exists once.
Neither original file is changed.

WHAT HAPPENS, IN ORDER
----------------------
Once, before run 1:
  * the leak calibration gives the meter reading that corresponds to the
    target at every wavelength of the scan (the target is the power between
    the PBS and the dichroic);
  * the Ti:sapph goes to the first wavelength, and the plate calibration turns
    the plate through 90 degrees (about a minute);
  * the plate is set for the target there, so the priming capture at the
    start of run 1 sees the target power too.

At every wavelength point, in every run:
  1. tune the Ti:sapph and wait settle_s;
  2. hold the Ti:sapph AOM open (pulse streamer constant()), set the meter's
     correction wavelength, and set the plate: usually 1-2 moves;
  3. close the AOM (pulse streamer reset()) and reload the singlet sequence,
     since constant() took the streamer away from it;
  4. acquire the point exactly as the scan does. The plate does not move;
  5. with check_power_after, hold the AOM open once more for one reading of
     the power, to show whether it held through the acquisition.

WHY THE LOCK IS HERE AND NOT IN THE SEQUENCE FILE
-------------------------------------------------
resonance_tisapph_singlet_scan_pd.py only builds the pulse pattern, and it
runs inside the pulse streamer's server, which can neither move the motor nor
read the meter. And while the sequence runs it pulses the Ti:sapph AOM, so
the meter would read an average over the pattern rather than the power. So
the plate is set between acquisitions, with the AOM held open.

TIME
----
Before every point the lock adds settle_s plus a few seconds of plate moves
and meter readings, and check_power_after about one more second, on top of
the scan's ~17 s acquisition.

SAMPLE EXPOSURE
---------------
While the plate is being set, the AOM is open, so the sample sees the
Ti:sapph continuously for a few seconds before each point, at about the
target power. During the plate calibration it sees up to the laser's full
power.

SAVED, ON TOP OF THE SCAN'S KEYS
--------------------------------
Per wavelength: target_power_w, leak_ratio, meter_target_w.
Per run and wavelength: lock_status, lock_plate_angle_deg, lock_moves,
lock_power_w (before the dichroic, when the lock finished), power_after_w
(before the dichroic, after the acquisition), lock_meter_w and lock_tries
(the meter's own readings). Plus plate_calibration, leak_calibration and
lock_settings.
"""

import time
import traceback
from collections import Counter

import labrad
import matplotlib.pyplot as plt
import numpy as np

import utils.kplotlib as kpl
import utils.tool_belt as tb
from utils import common
from utils import data_manager as dm
from utils.constants import VirtualLaserKey

# The scan's acquisition stack -- deliberately not its main(). The same
# coupling confocal_resonance_singlet_probe_sweep_pd uses.
from majorroutines.confocal.confocal_resonance_singlet_scan_pd import (
    ALT_FIXED_A,
    ALT_FIXED_B,
    ALT_NAMES,
    ALT_PER_REP,
    GATE_LABELS,
    N_GATES,
    OFF_GATES,
    ON_GATES,
    PATTERN_LABELS,
    SEQ_NAME,
    _arm_sizing,
    _build_live_figure,
    _compute_all_metrics,
    _describe_windows,
    _get_pulse_duration_ns,
    _nanmean_ste,
    _prime,
    _report_drift,
    _update_live_figure,
    acquire_point,
    build_seq_args,
    get_digitizer,
    plan_from_seq_ret,
    pooled_metrics,
)

# The power lock. EDIT THIS LINE if Tisapph_power_lock.py is somewhere else in
# your repo.
from majorroutines.calibration.Tisapph_power_lock import (
    LEAK_CAL_INPUT,
    LEAK_CAL_LEAK,
    LEAK_SMOOTH_NM,
    MOTOR,
    POWER_METER,
    HwpPowerLock,
    _fmt_w,
    _targets,
    leak_ratio,
)


# ======================================================================
# MAIN -- the scan's main(), with the power lock added (marked POWER LOCK)
# ======================================================================


def main(
    nv_sig,
    wavelength_start_nm=840,
    wavelength_stop_nm=850,
    num_steps=11,
    num_reps=4096,
    num_runs=5,
    uwave_ind=0,
    uwave_freq_ghz=None,
    uwave_power_dbm=None,
    probe_ns=1_000_000,
    readout_ns=1000,
    pol_ns=None,
    pre_ns=5000,
    post_ns=10000,
    trig_trim_ns=0,
    gap_ns=1000,
    alt_mode=ALT_PER_REP,
    do_plot=True,
    shuffle=True,
    settle_s=1.0,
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
    prime_reps=32,
    check_edges="first",
    metric_mode="per_run",
    # ---- POWER LOCK ----
    target_power_w=None,
    lock_tolerance=0.01,
    lock_readings=5,
    pm_average_count=50,
    leak_calibration=(LEAK_CAL_INPUT, LEAK_CAL_LEAK),
    leak_smooth_nm=LEAK_SMOOTH_NM,
    min_power_w=10e-9,
    check_power_after=True,
):
    """Ti:sapph wavelength sweep with PD + DAQ6510 readout, with the Ti:sapph
    power held at target_power_w at every point by the half-wave plate. See
    the module docstring for what happens when.

    Power-lock args (everything after them is the scan's, unchanged):
        target_power_w: the power between the PBS and the dichroic, in W.
            Required. One number for every wavelength, one per wavelength, or
            a function of the wavelength in nm.
        lock_tolerance: how close the plate has to get, as a fraction of the
            target (0.01 = 1 %).
        lock_readings: meter readings averaged at each plate angle tried, and
            for the check after each acquisition.
        pm_average_count: samples the PM100D averages into each reading, about
            3 ms each.
        leak_calibration, leak_smooth_nm: as in tisapph_power_lock.main(). None
            if the meter reads the power directly, with no dichroic.
        min_power_w: the light check, on the meter: less than this at full
            transmission stops the scan.
        check_power_after: read the power again right after each acquisition,
            about a second per point, to see whether it held.
        settle_s: the wait after each wavelength change. Now also the wait
            before the lock reads the power, so it defaults to 1 s here
            instead of the scan's 0.3 s; your power-vs-wavelength runs used
            1 s.

    Args:
        num_reps: repetitions per wavelength per run. The default of 4096 is
            the equal-SNR figure derived from your spin-contrast comparison
            (SNR/rep 0.178 on the ensemble vs 0.0208 on a single NV, i.e. 73x
            fewer repetitions for the same total SNR). CAVEAT: that ratio was
            measured on the spin-contrast sequence, not this one. Carrying it
            over is an assumption -- the printed SNR/rep here is what actually
            tests it, so check it on the first run.
        probe_ns: the period is 4 x this and essentially nothing else (99.4%
            of a block at 1 ms). It is the ONLY parameter that meaningfully
            changes scan time. Use calibrate_probe_ns() to find how short it
            can be rather than guessing.
        readout_ns: 1000 by default, matching the spin-contrast measurements
            so their SNR figure carries over. The routine integrates the
            amplifier's whole response bump, so a 1 us pulse does not mean a
            single sample of signal.
        gap_ns: dark gap between the Ti:sapph switching off and the green
            readout starting. The APD sequence had none; a photodiode needs
            one, because without it the only thing separating probe light
            from signal is the amplifier's decay time. 1 us costs 0.1% of the
            period. It also splits the pre-capture into a probe window and a
            gap window, which together measure how fast any leakage decays --
            see the leakage report printed each run.
        trig_trim_ns: SUB-microsecond shift of the trigger, signed, within
            +/-1000 ns. pre_ns moves the trigger only in whole 1 us samples;
            this moves it inside one. Use it to stop a 1 us optical pulse
            straddling two samples -- the DAQ's own trigger latency is an
            unmeasured constant, so the right value is whatever
            calibrate_trigger_trim() measures, not zero by assumption.
            NOTE it cannot close the gap between the green pulse and the PD
            response: that gap is the amplifier's response time, and moving
            the trigger shifts the pulse and the response together.
        pre_ns / post_ns: burst extent before and after the readout. post_ns
            must be long enough for the response to settle or there is no
            baseline -- check_bandwidth() tells you how much you need.
        baseline_mode: 'tail' (default; the settled part of each burst),
            'pre' (the pre-readout window, only valid once leakage is
            confirmed absent), or 'none'.
        NOTE there is no drift compensation and no tracking in this routine.
            Both were removed: a point takes ~17 s now, not ~20 min, so an
            optimize cycle costs more than the measurement it guards. Use
            shuffle=True (the default) so any drift lands as noise across the
            spectrum rather than as a slope, and watch the run-to-run scatter
            against the within-run error bars to tell whether drift matters.

        vrange: 0.1 V. There is no autorange in digitize mode and the
            instrument snaps UP to the next legal range, so 1.0 costs real
            SNR at these signal levels.
        metric_mode: which estimator the PLOT uses -- "per_run" (default;
            form the ratio inside each run, then average, with the error bar
            from the run-to-run spread) or "pooled" (average the gate levels
            over runs first, then form the ratio once, with a jackknife error
            bar). "pooled" avoids the ratio bias that comes from dividing by a
            noisy denominator; "per_run" gives the more direct error bar. BOTH
            are always computed and saved regardless of this setting, under
            plain and `pooled_` keys, so the two can be compared afterwards.
            On this experiment they agree to ~3% of one error bar.
        check_edges: whether to ask the DAQ for relative timestamps.
            They are used only to verify the gate phase -- and they DOUBLE
            the transfer, because fetch() pulls READ,REL. Since transfer
            dominates a long scan, the default "first" verifies on the
            opening arm and then asks for READ alone, halving every transfer
            after it. True keeps them for every arm; False never asks.
            Requires the want_rel patch in pd_daq_counter.py /
            triggered_KEIT_daq6510.py; without it this is silently ignored
            and you simply keep paying for the timestamps.
        window_override: dict to force the burst windows, e.g.
            {"bump": (5, 9), "base": (14, 16)}. Left alone, they are found
            once from a priming capture and then frozen for the whole scan.
    """
    tb.reset_cfm()
    kpl.init_kplotlib()

    pulsegen_server = tb.get_server_pulse_streamer()
    # NOT tb.get_server_counter() -- that is the tagger, which cannot digitize.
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
    pol_ns, readout_ns, probe_ns = int(pol_ns), int(readout_ns), int(probe_ns)

    # Pass the enum NAMES, not the enum objects: LabRAD flattens a
    # VirtualLaserKey to its lowercase value on the way to the pulse gen
    # server, and the sequence's lookup is name-first.
    seq_args = build_seq_args(pol_ns, probe_ns, readout_ns, uwave_ind,
                              spin_pol_vkey, readout_vkey, pre_ns, post_ns,
                              trig_trim_ns=trig_trim_ns, gap_ns=gap_ns,
                              alt_mode=alt_mode)
    seq_args_string = tb.encode_seq_args(seq_args)

    ret = pulsegen_server.stream_load(SEQ_NAME, seq_args_string)
    plan = plan_from_seq_ret(ret)
    if plan is None:
        raise RuntimeError(f"{SEQ_NAME} returned no timing breakdown")

    burst = plan["burst_samples"]
    reps_per_arm, samples_per_arm = _arm_sizing(
        num_reps, burst, reps_per_arm, max_samples_per_arm,
        plan["reps_per_period"])
    # num_reps must be a whole number of streamer periods too, or the last
    # arm would deliver an unequal number of A and B repetitions and the
    # alternation would no longer cancel.
    rpp = int(plan["reps_per_period"])
    if int(num_reps) % rpp:
        num_reps = max(rpp, (int(num_reps) // rpp) * rpp)
        print(f"num_reps rounded to {num_reps} so each pattern gets the same "
              f"count ({rpp} repetitions per streamer period)")
    arms_per_point = int(np.ceil(int(num_reps) / reps_per_arm))

    wavelengths_nm = np.linspace(wavelength_start_nm, wavelength_stop_nm,
                                 num_steps)
    point_s = (int(num_reps) / rpp) * plan["period_ns"] * 1e-9
    total_s = point_s * num_steps * num_runs

    print(f"seq file  = {SEQ_NAME}")
    print(f"seq args  = {seq_args}")
    print(f"freq      = {uwave_freq_ghz} GHz   power = {uwave_power_dbm} dBm")
    print(f"pol       = {pol_ns} ns   probe = {probe_ns} ns   "
          f"read = {readout_ns} ns")
    print(f"period    = {plan['period_ns']} ns "
          f"({plan['period_ns'] * 1e-6:.4f} ms), gates "
          f"{plan['gate_spacing_ns'] * 1e-3:.1f} us apart")
    print(f"probe is {100 * probe_ns / plan['block_ns']:.1f}% of a block -- "
          f"it is the only lever on scan time")
    print(f"burst     = {burst} samples/gate, "
          f"{N_GATES * burst} samples/rep")
    print(f"reps      = {num_reps} x {num_runs} runs x {num_steps} steps")
    print(f"arms      = {reps_per_arm} reps/arm ({samples_per_arm} samples), "
          f"{arms_per_point} arm(s)/point")
    print(f"acquisition {point_s:.1f} s/point, {total_s / 60:.1f} min total "
          f"(plus transfer, settle and tracking)")

    total_samples = int(num_reps) * N_GATES * burst * num_steps * num_runs
    if samples_per_arm > 20_000:
        print(f"NOTE: {total_samples:,} samples will be transferred over the "
              f"whole scan. triggered_KEIT_daq6510.py currently has "
              f"USE_BINARY_TRANSFER = False, so these come back as ASCII -- "
              f"and fetch() pulls READ,REL, so twice that many numbers. On a "
              f"scan this size the transfer can rival the acquisition; "
              f"setting USE_BINARY_TRANSFER = True is the single biggest "
              f"speedup available.")
    if int(num_runs) < 3:
        print("NOTE: num_runs<3 gives poor run-to-run scatter, so those error "
              "bars will be unreliable. The within-run per-repetition error "
              "bars are unaffected.")

    # -------------------- POWER LOCK: setup --------------------
    if target_power_w is None:
        raise ValueError("Set target_power_w: the power between the PBS and "
                         "the dichroic to hold, in W.")
    targets = _targets(target_power_w, wavelengths_nm)
    # The meter reads the dichroic's leak, a known fraction of the power
    # before the dichroic at each wavelength, so the lock aims the meter at
    # target * fraction. Raises now if the scan leaves the calibration.
    if leak_calibration is None:
        leak_ratios, leak_record = np.ones(wavelengths_nm.size), None
    else:
        ratio_fn, leak_record = leak_ratio(*leak_calibration,
                                           smooth_nm=leak_smooth_nm)
        leak_ratios = np.atleast_1d(ratio_fn(wavelengths_nm))
    meter_targets = targets * leak_ratios
    # The Ti:sapph AOM channel, from the same wiring entry the sequence gates.
    # It is held open whenever the lock reads the meter.
    aom_channel = int(common.get_config_dict()["Wiring"]["PulseGen"][
        "do_laser_TISAPPH_dm"])
    if np.ptp(targets) == 0:
        target_txt = _fmt_w(targets[0])
    else:
        target_txt = f"{_fmt_w(targets.min())} to {_fmt_w(targets.max())}"
    print(f"power     = {target_txt} between the PBS and the dichroic, set by "
          f"the plate before every point")
    print(f"            ({settle_s} s settle, then usually 1-2 plate moves, "
          f"with AOM channel {aom_channel} held open)")

    cxn = labrad.connect()
    try:
        # NOT `pm`: the scan's own plotting code further down assigns
        # pm, pe = pooled_metrics(...) when metric_mode="pooled", which would
        # overwrite the meter after the first run.
        power_meter = getattr(cxn, POWER_METER)
        motor = getattr(cxn, MOTOR)
        # Fail now, not mid-scan, if the sensor doesn't cover the scan.
        power_meter.set_wavelength(float(wavelengths_nm.max()))
        power_meter.set_wavelength(float(wavelengths_nm.min()))
        pm_average_count = int(
            power_meter.set_average_count(int(pm_average_count)))
        lock = HwpPowerLock(power_meter, motor, lock_tolerance,
                            lock_readings)
    except BaseException:
        cxn.disconnect()
        raise

    # -------------------- Storage --------------------
    shape = (num_runs, num_steps)
    ms0_off_counts = np.full(shape, np.nan)
    ms0_on_counts = np.full(shape, np.nan)
    ms1_off_counts = np.full(shape, np.nan)
    ms1_on_counts = np.full(shape, np.nan)
    gate_std = np.full((num_runs, num_steps, N_GATES), np.nan)
    gate_n = np.zeros((num_runs, num_steps), dtype=int)
    paired_delta = np.full(shape, np.nan)      # per-rep (on-off) differencing
    paired_delta_ste = np.full(shape, np.nan)
    leakage_v = np.full(shape, np.nan)
    leakage_tail_v = np.full(shape, np.nan)
    leakage_gap_v = np.full(shape, np.nan)
    burst_shapes = np.full((num_runs, num_steps, N_GATES, burst), np.nan)
    snr_per_rep = np.full(shape, np.nan)

    # ---- per-pattern gate levels, the point of alternating ----
    # (runs, steps, pattern, gate) in CANONICAL gate order, pattern 0 = A
    # (Ti:sapph on the late gate of each pair), 1 = B (on the early gate).
    #
    #   resp(A) = true + leakage + drift        resp(B) = true + leakage - drift
    #
    # so the half-sum is the drift-free answer and the half-difference IS the
    # drift -- which is what separates a real Ti:sapph effect from a
    # millisecond-scale baseline slope, because leakage swaps with the pattern
    # and drift does not. In the fixed modes only one slice is filled.
    n_pat = len(PATTERN_LABELS)
    pattern_levels = np.full((num_runs, num_steps, n_pat, N_GATES), np.nan)
    pattern_n = np.zeros((num_runs, num_steps, n_pat), dtype=int)

    # ---- POWER LOCK, per run and wavelength ----
    lock_status = [[None] * int(num_steps) for _ in range(int(num_runs))]
    lock_tries = [[None] * int(num_steps) for _ in range(int(num_runs))]
    lock_angle = np.full(shape, np.nan)
    lock_moves = np.full(shape, np.nan)
    lock_meter = np.full(shape, np.nan)   # W on the meter when the lock ended
    lock_power = np.full(shape, np.nan)   # the same, as W before the dichroic
    power_after = np.full(shape, np.nan)  # the same, after acquiring
    plate_fit = None

    timestamp = dm.get_time_stamp()
    windows = None
    bad_arm_total = 0

    fig = axes = handles = None
    power_fig = power_ax = None
    if do_plot:
        # Built first, so the scan's figure stays the current one for the
        # plt.tight_layout() inside _update_live_figure().
        power_fig, power_ax = plt.subplots(figsize=(7, 3.6))
        fig, axes, handles = _build_live_figure()

    def _build_raw_data_dict(elapsed_s_local):
        metrics_local = _compute_all_metrics(
            ms0_off_counts, ms0_on_counts, ms1_off_counts, ms1_on_counts)
        # The other estimator: average the levels over runs, then divide.
        # Saved alongside so the ratio-bias question is answerable from the
        # file rather than by re-deriving it. See pooled_metrics().
        pooled_m, pooled_e = pooled_metrics(
            ms0_off_counts, ms0_on_counts, ms1_off_counts, ms1_on_counts)
        ms0_off_m, ms0_off_s = _nanmean_ste(ms0_off_counts)
        ms1_off_m, ms1_off_s = _nanmean_ste(ms1_off_counts)
        ms0_on_m, ms0_on_s = _nanmean_ste(ms0_on_counts)
        ms1_on_m, ms1_on_s = _nanmean_ste(ms1_on_counts)
        resp_ms0_m, resp_ms0_s = _nanmean_ste(metrics_local["ms0_response"])
        resp_ms1_m, resp_ms1_s = _nanmean_ste(metrics_local["ms1_response"])
        delta_resp_m, delta_resp_s = _nanmean_ste(metrics_local["delta_response"])
        spin_off_m, spin_off_s = _nanmean_ste(metrics_local["spin_contrast_off"])
        spin_on_m, spin_on_s = _nanmean_ste(metrics_local["spin_contrast_on"])
        delta_spin_m, delta_spin_s = _nanmean_ste(
            metrics_local["delta_spin_contrast"])
        return {
            # ---- keys identical to the APD version, so every existing
            # ---- plot_*_from_loaded() helper works on this data unchanged.
            # ---- The *_counts arrays hold VOLTS above baseline, not counts.
            "timestamp": timestamp,
            "elapsed_s": elapsed_s_local,
            "nv_sig": nv_sig,
            "wavelengths_nm": wavelengths_nm.tolist(),
            "num_reps": int(num_reps),
            "num_runs": int(num_runs),
            "uwave_ind": int(uwave_ind),
            "uwave_freq_ghz": float(uwave_freq_ghz),
            "uwave_power_dbm": float(uwave_power_dbm),
            "pol_ns": int(pol_ns),
            "probe_ns": int(probe_ns),
            "readout_ns": int(readout_ns),
            "laser_power": None,
            "ms0_off_counts": ms0_off_counts.tolist(),
            "ms0_on_counts": ms0_on_counts.tolist(),
            "ms1_off_counts": ms1_off_counts.tolist(),
            "ms1_on_counts": ms1_on_counts.tolist(),
            "ms0_off_mean": ms0_off_m.tolist(), "ms0_off_ste": ms0_off_s.tolist(),
            "ms1_off_mean": ms1_off_m.tolist(), "ms1_off_ste": ms1_off_s.tolist(),
            "ms0_on_mean": ms0_on_m.tolist(), "ms0_on_ste": ms0_on_s.tolist(),
            "ms1_on_mean": ms1_on_m.tolist(), "ms1_on_ste": ms1_on_s.tolist(),
            "contrast_ms0_mean": resp_ms0_m.tolist(),
            "contrast_ms0_ste": resp_ms0_s.tolist(),
            "contrast_ms1_mean": resp_ms1_m.tolist(),
            "contrast_ms1_ste": resp_ms1_s.tolist(),
            "delta_contrast_mean": delta_resp_m.tolist(),
            "delta_contrast_ste": delta_resp_s.tolist(),
            "spin_contrast_off_mean": spin_off_m.tolist(),
            "spin_contrast_off_ste": spin_off_s.tolist(),
            "spin_contrast_on_mean": spin_on_m.tolist(),
            "spin_contrast_on_ste": spin_on_s.tolist(),
            "delta_spin_contrast_mean": delta_spin_m.tolist(),
            "delta_spin_contrast_ste": delta_spin_s.tolist(),
            # ---- PD/DAQ additions ----
            "readout_units": "volts_above_baseline",
            "detector": "photodiode + Keithley DAQ6510 digitize",
            "gate_labels": list(GATE_LABELS),
            "gate_std_v": gate_std.tolist(),
            "gate_n": gate_n.tolist(),
            "paired_delta_response": paired_delta.tolist(),
            "paired_delta_response_ste": paired_delta_ste.tolist(),
            "snr_per_rep": snr_per_rep.tolist(),
            "leakage_probe_v": leakage_v.tolist(),
            "leakage_tail_v": leakage_tail_v.tolist(),
            "burst_avg_v": burst_shapes.tolist(),
            # Gate levels split by Ti:sapph pattern: (runs, steps, 2, 4) in
            # CANONICAL gate order. Half-sum = drift-free, half-difference =
            # the drift itself. Only meaningful when alt_mode == 2.
            "pattern_levels_v": pattern_levels.tolist(),
            "pattern_n": pattern_n.tolist(),
            "pattern_labels": {str(k): list(v)
                               for k, v in PATTERN_LABELS.items()},
            "alt_mode": int(plan["alt_mode"]),
            "alt_mode_name": ALT_NAMES[int(plan["alt_mode"])],
            "n_blocks": int(plan["n_blocks"]),
            "reps_per_period": int(plan["reps_per_period"]),
            # Canonical from here on: raw captures are permuted at acquisition
            # so every saved array is already in CANON_LABELS order.
            "gate_order_canonical": True,
            "burst_samples": int(burst),
            "burst_window_bump": list(windows["bump"]) if windows else None,
            "burst_window_base": list(windows["base"]) if windows else None,
            "burst_window_pre": list(windows["pre"]) if windows else None,
            # POWER LOCK file only: the gap window too, so a redraw of the
            # burst plot can show it.
            "burst_window_gap": (list(windows["gap"])
                                 if windows and "gap" in windows else None),
            "baseline_mode": baseline_mode,
            "pd_sign": int(pd_sign) if pd_sign is not None else None,
            "vrange": float(vrange),
            "srate": int(srate),
            "pre_ns": int(plan["pre_ns"]),
            "post_ns": int(plan["post_ns"]),
            "gap_ns": int(plan.get("gap_ns", 0)),
            "leakage_gap_v": leakage_gap_v.tolist(),
            "trig_trim_ns": int(plan["trig_trim_ns"]),
            "period_ns": int(plan["period_ns"]),
            "block_ns": int(plan["block_ns"]),
            "rep_pad_ns": int(plan["rep_pad_ns"]),
            "reps_per_arm": int(reps_per_arm),
            "bad_arms": int(bad_arm_total),
            "check_edges": str(check_edges),
            "shuffle": bool(shuffle),
            "settle_s": float(settle_s),
            # ---- POWER LOCK. Powers are between the PBS and the dichroic,
            # ---- except lock_meter_w and lock_tries, which are the meter's
            # ---- readings on the leak: divide by leak_ratio to convert.
            "power_lock": True,
            "target_power_w": targets.tolist(),
            "leak_ratio": leak_ratios.tolist(),
            "meter_target_w": meter_targets.tolist(),
            "lock_status": lock_status,
            "lock_plate_angle_deg": lock_angle.tolist(),
            "lock_moves": lock_moves.tolist(),
            "lock_power_w": lock_power.tolist(),
            "lock_meter_w": lock_meter.tolist(),
            "power_after_w": power_after.tolist(),
            "lock_tries": lock_tries,
            "plate_calibration": plate_fit,
            "leak_calibration": leak_record,
            "lock_settings": {
                "tolerance": float(lock_tolerance),
                "readings": int(lock_readings),
                "pm_average_count": int(pm_average_count),
                "min_power_w": float(min_power_w),
                "check_power_after": bool(check_power_after),
                "aom_channel": int(aom_channel),
                "power_meter": POWER_METER,
                "motor": MOTOR,
            },
        }

    # Timestamps double the transfer; see check_edges in the docstring.
    _rel_capable = hasattr(dig, "want_rel")
    if _rel_capable:
        dig.want_rel = (check_edges is not False)
        if check_edges == "first":
            print("edge check: timestamps on for the first arm, then off "
                  "(halves every transfer after it)")
        elif check_edges is False:
            print("edge check: OFF for the whole scan -- transfers are halved, "
                  "but a dropped trigger edge will not be caught")
    elif check_edges != "first":
        print("NOTE: this pd_daq_counter.py has no want_rel support, so "
              "timestamps are always fetched and check_edges is ignored. "
              "Patching it halves every transfer.")

    # -------------------- POWER LOCK: plate calibration, once ----------------
    try:
        wl0 = float(wavelengths_nm[0])
        print(f"\ncalibrating the plate at {wl0:.3f} nm (about a minute; "
              f"everything after the PBS briefly gets full power)...")
        tisapph.set_wavelength_nm(wl0)
        time.sleep(settle_s)
        plate_fit = _calibrate_plate(lock, power_meter, pulsegen_server,
                                     aom_channel, wl0, min_power_w)
        print(f"  before the dichroic: "
              f"{_fmt_w(plate_fit['full_power_w'] / leak_ratios[0])} at full "
              f"transmission, "
              f"{_fmt_w(plate_fit['minimum_power_w'] / leak_ratios[0])} at "
              f"the minimum")
        # Set the plate for the first wavelength too, so the priming capture
        # at the start of run 1 already sees the target power.
        first = _lock_at(lock, power_meter, pulsegen_server, aom_channel,
                         wl0, meter_targets[0])
        print(f"  set for {_fmt_w(targets[0])}: "
              f"{_fmt_w(first['power_w'] / leak_ratios[0])}, "
              f"{first['status']}")
    except BaseException:
        cxn.disconnect()
        tb.reset_cfm()
        raise

    tb.init_safe_stop()
    start_time = time.time()
    _first_point_done = False

    try:
        for run_ind in range(int(num_runs)):
            if tb.safe_stop():
                break
            print(f"\nRun {run_ind + 1}/{num_runs}")

            # NO drift compensation anywhere in this routine, deliberately.
            # Every wavelength point is now ~17 s rather than ~20 min, so an
            # optimize cycle costs more than the measurement it protects. With
            # shuffle=True the sweep order is randomised, so any drift that
            # does occur spreads across the spectrum as noise instead of
            # piling up as a slope -- which is the failure that tracking
            # existed to prevent. Run-to-run scatter is the check: if it
            # exceeds the within-run error bars, drift is real and worth
            # revisiting.
            pulsegen_server.stream_load(SEQ_NAME, seq_args_string)
            sig_gen.set_amp(float(uwave_power_dbm))
            sig_gen.set_freq(float(uwave_freq_ghz))
            sig_gen.uwave_on()

            # Sign and windows are fixed ONCE, on the first run, and frozen
            # for the whole scan. Re-deriving them per wavelength would let
            # the window follow the signal and bias every ratio.
            if windows is None:
                pd_sign, windows, _shape0 = _prime(
                    dig, pulsegen_server, plan, pd_sign, prime_reps,
                    baseline_mode, window_override)
                print(f"  {_describe_windows(windows, plan)}")
                for w in windows["warnings"]:
                    print(f"  WARNING: {w}")
                pulsegen_server.stream_load(SEQ_NAME, seq_args_string)

            sweep_order = np.arange(num_steps)
            if shuffle:
                np.random.shuffle(sweep_order)

            for step_ind in sweep_order:
                if tb.safe_stop():
                    break

                wl_nm = float(wavelengths_nm[step_ind])
                tisapph.set_wavelength_nm(wl_nm)
                time.sleep(settle_s)

                # ---- POWER LOCK: set the plate for this wavelength ----
                ratio_here = float(leak_ratios[step_ind])
                lk = _lock_at(lock, power_meter, pulsegen_server, aom_channel,
                              wl_nm, meter_targets[step_ind])
                p_lock = lk["power_w"] / ratio_here
                lock_status[run_ind][step_ind] = lk["status"]
                lock_angle[run_ind, step_ind] = lk["angle_deg"]
                lock_moves[run_ind, step_ind] = lk["moves"]
                lock_meter[run_ind, step_ind] = lk["power_w"]
                lock_power[run_ind, step_ind] = p_lock
                lock_tries[run_ind][step_ind] = {
                    "angle_deg": lk["angles_deg"], "meter_w": lk["powers_w"]}
                if (lk["status"] == "above_max"
                        and lk["power_w"] < min_power_w):
                    raise RuntimeError(
                        f"Only {lk['power_w']:.3g} W on the meter at full "
                        f"transmission at {wl_nm:.3f} nm, below min_power_w "
                        f"= {min_power_w:.3g} W: the light is gone. Check "
                        "the shutter and the Ti:sapph.")
                print(f"  wl={wl_nm:.3f} nm | power {_fmt_w(p_lock)} "
                      f"({100 * (p_lock / targets[step_ind] - 1):+.2f} %), "
                      f"plate {lk['angle_deg']:.3f} deg, {lk['moves']} "
                      f"move(s), {lk['status']}")
                # The lock opened the AOM with constant() and closed it with
                # reset(), which leaves the streamer without the sequence.
                # Reload it, as the scan does after priming.
                pulsegen_server.stream_load(SEQ_NAME, seq_args_string)

                res = acquire_point(dig, pulsegen_server, plan, num_reps,
                                    reps_per_arm, pd_sign, windows,
                                    baseline_mode)
                if res is None:
                    print(f"  wl={wl_nm:.3f} nm | no usable data")
                    continue
                # ---- POWER LOCK: did the power hold through acquisition? ----
                p_after = np.nan
                if check_power_after:
                    p_after = _read_power(power_meter, pulsegen_server,
                                          aom_channel, lock_readings)
                    p_after /= ratio_here
                    power_after[run_ind, step_ind] = p_after
                for msg in res["messages"]:
                    print(f"    {msg}")
                bad_arm_total += res["n_bad_arms"]

                # Already in CANON_LABELS order -- acquire_point permutes
                # each repetition by its own pattern, so from here down the
                # wiring is invisible and every formula below is the original.
                v = res["vals"]                      # (n_rep, 4), canonical
                means = np.nanmean(v, axis=0)
                stds = np.nanstd(v, axis=0, ddof=1) if v.shape[0] > 1 else np.zeros(4)

                ms0_off_counts[run_ind, step_ind] = means[0]
                ms0_on_counts[run_ind, step_ind] = means[1]
                ms1_off_counts[run_ind, step_ind] = means[2]
                ms1_on_counts[run_ind, step_ind] = means[3]
                gate_std[run_ind, step_ind] = stds
                gate_n[run_ind, step_ind] = v.shape[0]
                burst_shapes[run_ind, step_ind] = res["burst_avg"]

                # Split the same repetitions by Ti:sapph pattern. Nothing
                # above is affected -- this is a second view of identical data.
                pat = res.get("pattern")
                if pat is not None:
                    for g in range(n_pat):
                        sel = (np.asarray(pat) == g)
                        if sel.any():
                            pattern_levels[run_ind, step_ind, g] = np.nanmean(
                                v[sel], axis=0)
                            pattern_n[run_ind, step_ind, g] = int(sel.sum())

                # Paired differencing: all four gates of one repetition sit
                # inside the same ~4 ms, so common-mode laser drift cancels
                # here instead of averaging in.
                with np.errstate(divide="ignore", invalid="ignore"):
                    d0 = (v[:, 1] - v[:, 0]) / v[:, 0]
                    d1 = (v[:, 3] - v[:, 2]) / v[:, 2]
                    dd = d1 - d0
                dd = dd[np.isfinite(dd)]
                if dd.size > 1:
                    paired_delta[run_ind, step_ind] = float(np.mean(dd))
                    paired_delta_ste[run_ind, step_ind] = float(
                        np.std(dd, ddof=1) / np.sqrt(dd.size))

                # SNR per repetition of the ms0 Ti:sapph response -- the
                # number that tests whether the 73x reps assumption holds.
                raw_d0 = v[:, 1] - v[:, 0]
                if raw_d0.size > 1 and np.std(raw_d0, ddof=1) > 0:
                    snr_per_rep[run_ind, step_ind] = float(
                        np.mean(raw_d0) / np.std(raw_d0, ddof=1))

                pre_lv = np.nanmean(res["pre"], axis=0)
                base_lv = np.nanmean(res["base"], axis=0)
                leakage_v[run_ind, step_ind] = float(
                    np.mean(pre_lv[ON_GATES]) - np.mean(pre_lv[OFF_GATES]))
                leakage_tail_v[run_ind, step_ind] = float(
                    np.mean(base_lv[ON_GATES]) - np.mean(base_lv[OFF_GATES]))
                gap_lv = np.nanmean(res["gap"], axis=0)
                leakage_gap_v[run_ind, step_ind] = float(
                    np.mean(gap_lv[ON_GATES]) - np.mean(gap_lv[OFF_GATES]))

                if (not _first_point_done) and _rel_capable \
                        and check_edges == "first":
                    dig.want_rel = False
                    _first_point_done = True

                m = _compute_all_metrics(means[0], means[1], means[2], means[3])
                pl = pattern_levels[run_ind, step_ind]
                drift = np.nan
                if np.all(np.isfinite(pl)):
                    ma = _compute_all_metrics(*pl[ALT_FIXED_A])
                    mb = _compute_all_metrics(*pl[ALT_FIXED_B])
                    drift = 0.5 * (ma["ms0_response"] - mb["ms0_response"])
                print(f"  wl={wl_nm:.3f} nm | "
                      f"ms0_off={means[0]:.6g} ms0_on={means[1]:.6g} "
                      f"ms1_off={means[2]:.6g} ms1_on={means[3]:.6g} V | "
                      f"resp0={m['ms0_response']:.4e} "
                      f"resp1={m['ms1_response']:.4e} "
                      f"delta={m['delta_response']:.4e} | "
                      f"SNR/rep={snr_per_rep[run_ind, step_ind]:.4f}"
                      + ("" if not np.isfinite(drift)
                         else f" | drift={drift:+.4e}")
                      + ("" if not np.isfinite(p_after)
                         else f" | power after {_fmt_w(p_after)}"))


            # ---- end of run ----
            leak = np.nanmean(leakage_v[run_ind])
            leak_gap = np.nanmean(leakage_gap_v[run_ind])
            leak_tail = np.nanmean(leakage_tail_v[run_ind])
            sig_level = np.nanmean(
                [ms0_off_counts[run_ind], ms0_on_counts[run_ind]])
            # Three points on the same decay: probe (Ti:sapph on), gap
            # (gap_ns after it switched off), tail (much later). The ratio
            # between them is what says whether any of it survives to the
            # readout window, which sits between the gap and the tail.
            print(f"  Ti:sapph leakage this run  "
                  f"probe {leak:+.6f} | gap {leak_gap:+.6f} | "
                  f"tail {leak_tail:+.6f} V   (signal {sig_level:.6f} V)")
            if np.isfinite(leak) and np.isfinite(leak_gap) and abs(leak) > 0:
                print(f"    decayed to {100 * abs(leak_gap / leak):.1f}% of "
                      f"its probe value in the {int(plan.get('gap_ns', 0))} ns "
                      f"gap")
            if np.isfinite(leak_tail) and np.isfinite(sig_level) and sig_level:
                if abs(leak_tail) > 0.05 * abs(sig_level):
                    print("  WARNING: the probe has not settled by readout "
                          "time. It inflates BOTH response curves and cancels "
                          "in delta_response -- the delta will look clean "
                          "while the single-state curves are wrong.")

            # ---- what the alternation bought, this run ----
            _report_drift(pattern_levels[run_ind])
            # ---- what the power lock did, this run ----
            _report_lock(lock_status[run_ind], lock_power[run_ind],
                         power_after[run_ind], targets)

            if do_plot:
                _update_power_figure(power_fig, power_ax, wavelengths_nm,
                                     targets, lock_power[:run_ind + 1],
                                     power_after[:run_ind + 1])
                sl = slice(None, run_ind + 1)
                ms0_off_m, ms0_off_s = _nanmean_ste(ms0_off_counts[sl])
                ms1_off_m, ms1_off_s = _nanmean_ste(ms1_off_counts[sl])
                ms0_on_m, ms0_on_s = _nanmean_ste(ms0_on_counts[sl])
                ms1_on_m, ms1_on_s = _nanmean_ste(ms1_on_counts[sl])
                if metric_mode == "pooled":
                    # Average the gate levels over runs, THEN divide. Avoids
                    # the bias from dividing by a noisy per-run denominator;
                    # error bars come from leave-one-run-out. See
                    # pooled_metrics().
                    pm, pe = pooled_metrics(
                        ms0_off_counts[sl], ms0_on_counts[sl],
                        ms1_off_counts[sl], ms1_on_counts[sl])
                    resp0_m, resp0_s = pm["ms0_response"], pe["ms0_response"]
                    resp1_m, resp1_s = pm["ms1_response"], pe["ms1_response"]
                    dresp_m, dresp_s = pm["delta_response"], pe["delta_response"]
                else:
                    mr = _compute_all_metrics(
                        ms0_off_counts[sl], ms0_on_counts[sl],
                        ms1_off_counts[sl], ms1_on_counts[sl])
                    resp0_m, resp0_s = _nanmean_ste(mr["ms0_response"])
                    resp1_m, resp1_s = _nanmean_ste(mr["ms1_response"])
                    dresp_m, dresp_s = _nanmean_ste(mr["delta_response"])
                _update_live_figure(
                    wavelengths_nm, axes, handles,
                    ms0_off_m, ms1_off_m, ms0_on_m, ms1_on_m,
                    ms0_off_ste=ms0_off_s, ms1_off_ste=ms1_off_s,
                    ms0_on_ste=ms0_on_s, ms1_on_ste=ms1_on_s,
                    resp_ms0_mean=resp0_m, resp_ms1_mean=resp1_m,
                    resp_ms0_ste=resp0_s, resp_ms1_ste=resp1_s,
                    delta_resp_mean=dresp_m, delta_resp_ste=dresp_s,
                    burst_by_gate=np.nanmean(burst_shapes[run_ind], axis=0),
                    windows=windows)

            # Per-run incremental save -- wrapped so save failures never abort
            # the routine. Each file is a self-contained snapshot through
            # `run_ind`; remaining runs stay NaN.
            try:
                nv_name = getattr(nv_sig, "name", "nv")
                per_run_path = dm.get_file_path(
                    __file__, dm.get_time_stamp(),
                    f"{nv_name}-run{run_ind + 1:03d}",
                    subfolder=f"per_run/{timestamp}-{nv_name}")
                dm.save_raw_data(
                    _build_raw_data_dict(time.time() - start_time),
                    per_run_path)
                print(f"  [per-run save] {per_run_path}")
            except Exception:
                print("  [per-run save] FAILED -- continuing")
                print(traceback.format_exc())

    except Exception:
        print(traceback.format_exc())
        raise
    finally:
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        # PDDaqDigitizer is a module-level singleton, so leaving want_rel off
        # would silently disable the dropped-edge check for anything run later
        # in this session. Put it back.
        if _rel_capable:
            dig.want_rel = True
        tb.reset_cfm()
        try:
            cxn.disconnect()
        except Exception:
            pass

    elapsed_s = time.time() - start_time
    raw_data = _build_raw_data_dict(elapsed_s)

    ts = dm.get_time_stamp()
    file_path = dm.get_file_path(__file__, ts, getattr(nv_sig, "name", "nv"))
    dm.save_raw_data(raw_data, file_path)
    if fig is not None:
        dm.save_figure(fig, file_path)
    if power_fig is not None:
        dm.save_figure(power_fig, dm.get_file_path(
            __file__, ts, f"{getattr(nv_sig, 'name', 'nv')}-power"))

    print(f"\nSaved data to {file_path}")
    _report_lock([s for row in lock_status for s in row], lock_power.ravel(),
                 power_after.ravel(), np.tile(targets, int(num_runs)),
                 label="power lock, whole scan", indent="")
    print(f"Elapsed time = {elapsed_s:.1f} s "
          f"({elapsed_s / max(total_s, 1e-9):.2f}x the bare acquisition time)")
    if bad_arm_total:
        print(f"WARNING: {bad_arm_total} arm(s) were discarded. Run "
              f"check_gate_timing() -- the trigger model may not be keeping "
              f"up with the gate spacing.")
    med_snr = np.nanmedian(snr_per_rep)
    if np.isfinite(med_snr):
        print(f"median SNR per repetition = {med_snr:.4f} "
              f"-> {med_snr * np.sqrt(int(num_reps)):.1f} per point per run")

    if do_plot and fig is not None:
        plt.show(block=False)
        plt.pause(0.5)

    return raw_data


# ======================================================================
# POWER LOCK HELPERS
# ======================================================================


def _lock_at(lock, pm, pulsegen_server, aom_channel, wavelength_nm,
             meter_target_w):
    """Set the plate so the meter reads meter_target_w at this wavelength.

    Holds the Ti:sapph AOM open for the readings, since the sequence would
    only pulse it, then closes it with reset(). The caller reloads the
    sequence afterwards: constant() and reset() take the streamer away from
    it.
    """
    pulsegen_server.constant([aom_channel], [], [])
    try:
        pm.set_wavelength(float(wavelength_nm))
        return lock.set_power(float(meter_target_w))
    finally:
        pulsegen_server.reset()


def _calibrate_plate(lock, pm, pulsegen_server, aom_channel, wavelength_nm,
                     min_power_w):
    """The plate calibration turn (HwpPowerLock.calibrate) with the AOM held
    open, at the wavelength the Ti:sapph is already tuned to."""
    pulsegen_server.constant([aom_channel], [], [])
    try:
        pm.set_wavelength(float(wavelength_nm))
        return lock.calibrate(min_power_w)
    finally:
        pulsegen_server.reset()


def _read_power(pm, pulsegen_server, aom_channel, n):
    """Mean of n meter readings with the AOM held open, in W on the meter."""
    pulsegen_server.constant([aom_channel], [], [])
    try:
        return float(np.mean([pm.get_power() for _ in range(int(n))]))
    finally:
        pulsegen_server.reset()


def _report_lock(statuses, powers, after, targets,
                 label="power lock this run", indent="  "):
    """One line: how the lock ended at each point, how far the power was from
    the target, and how far it moved during the acquisitions."""
    done = np.array([s is not None for s in statuses])
    if not done.any():
        return
    counts = Counter(s for s in statuses if s is not None)
    powers = np.asarray(powers, dtype=float)[done]
    after = np.asarray(after, dtype=float)[done]
    targets = np.asarray(targets, dtype=float)[done]
    off = 100 * (powers / targets - 1)
    line = (f"{indent}{label}: "
            + ", ".join(f"{n} {s}" for s, n in counts.most_common())
            + f" | {np.nanmin(off):+.2f} to {np.nanmax(off):+.2f} % from "
              f"target")
    moved = 100 * (after / powers - 1)
    if np.isfinite(moved).any():
        line += (f" | after acquiring {np.nanmin(moved):+.2f} to "
                 f"{np.nanmax(moved):+.2f} % from the set power")
    print(line)


def _update_power_figure(fig, ax, wavelengths_nm, targets, lock_power,
                         power_after):
    """Redraw the power figure: the target, the power the plate set before
    each point, and the power read again after acquiring, for every run so
    far. Drawn on screen by the plt.pause() in _update_live_figure()."""
    wl = np.tile(wavelengths_nm, len(lock_power))
    ax.cla()
    ax.plot(wavelengths_nm, 1e3 * np.asarray(targets), "-", color="k", lw=1,
            label="target")
    ax.plot(wl, 1e3 * np.ravel(lock_power), "o", ms=4, alpha=0.6,
            label="set by the plate")
    if np.isfinite(power_after).any():
        ax.plot(wl, 1e3 * np.ravel(power_after), "x", ms=5, alpha=0.6,
                label="after acquiring")
    ax.set_xlabel("Ti:sapph wavelength (nm)")
    ax.set_ylabel("before the dichroic (mW)")
    ax.set_title("Ti:sapph power, held by the plate")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()



