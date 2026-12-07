# # -*- coding: utf-8 -*-
# """
# confocal_resonance_pd_dig.py -- CW-ODMR with a photodiode read out by the
# Keithley DAQ6510 in DIGITIZE mode, on the sequence file resonance_pd.py.

# HOW THE READOUT WORKS
# ---------------------
# Each period of resonance_pd.py has two windows, REF (MW off) then SIG
# (MW on), with a rising edge on do_pd_gate at the start of each. Every edge
# starts a contiguous burst of samples on the DAQ's own clock -- the
# one-burst-per-gate pattern of confocal_pulsed_odmr_pd.py:

#   * The DAQ is armed for 2*n bursts and the streamer plays EXACTLY n
#     periods, so burst k belongs to gate k % 2 (0 = REF, 1 = SIG).
#   * A short capture (missed edge), or burst start times that do not match
#     the sequence's edge spacing (extra edge), discards the chunk, so REF and
#     SIG cannot be silently swapped.
#   * Every burst re-anchors to its own edge: no clock slip, no fold.

# Each burst is skip_ns + window_ns long. REF and SIG are the means over the
# window, after the first skip_ns, which keeps the MW switching transient and
# the PD amp's settling out of the average. The full bursts are saved, so
# rewindow() can re-cut them offline with any skip and window.

# TIMING
# ------
# window_ns and skip_ns are the only timing inputs. The window defaults to
# one mains cycle (16.67 ms at 60 Hz), so every window integrates hum and its
# harmonics to zero, in REF and SIG alike. The sequence is built around the
# burst: the gate window IS the burst, MW settle is 0 (skip_ns does that job,
# and can be changed afterwards), and each edge comes REARM_GAP_NS after the
# previous burst ends. The readout duration in the config is not used: in
# this sequence it never changed what was measured, only stretched the period.

# To reproduce the timing of confocal_resonance_pd.py (NPLC 0.6, settle 0),
# pass window_ns=10_000_000, skip_ns=0. Compare the two modes on sig - ref
# (diff_v), which does not depend on pd_offset_v.

# RUN check_readout_windows() FIRST.

# BACKGROUND
# ----------
# Measured automatically. tb.reset_cfm() at the start leaves the pulse
# streamer's outputs low, so the laser is off; the routine digitizes the PD
# for a moment then, at the sweep's range and rate, and subtracts that level
# from every REF and SIG value. That removes the amp offset, PD dark current
# and room light. Laser scatter and non-NV fluorescence cannot be separated
# from the NV signal automatically; they scale the contrast but do not move
# or reshape the lines. pd_offset_v overrides the measurement if you want to
# subtract a background you measured yourself.

# Units: ref/sig are VOLTS above that background, with pd_sign applied.
# """

# import time
# import warnings

# import matplotlib.pyplot as plt
# import numpy as np

# from utils import tool_belt as tb
# from utils import data_manager as dm
# from utils import kplotlib as kpl
# from utils.constants import VirtualLaserKey
# import majorroutines.targeting as targeting

# # EDIT THIS IMPORT to wherever get_pd_digitizer actually lives.
# from utils.pd_daq_counter import get_pd_digitizer

# SEQ_FILE = "resonance_pd.py"

# # 50 kS/s = 20 us per sample: ample for ms-long CW windows, and 20x less data
# # than the 1 MS/s the pulsed routines use. The aperture is AUTO (= 1/srate),
# # so the samples tile the window without gaps and the window mean is a full
# # integral at any rate.
# DEFAULT_SRATE = 50_000

# # Default skip: past the MW switching transient and the settling of a PD amp
# # down to ~1 kHz bandwidth. check_readout_windows() shows what yours needs.
# DEFAULT_SKIP_NS = 1_000_000

# # Gap between the end of a burst and the next edge, which is also when the MW
# # toggles. Covers the DAQ's re-arm and trigger latency with lots of room; the
# # DCV routine needed this much for its per-reading overhead.
# REARM_GAP_NS = 1_500_000

# # The sequence's trigger pulse is 50 us; a burst must be longer than that.
# MIN_BURST_NS = 100_000

# # Chunks bound the DAQ buffer, the time lost to a failed capture, and how
# # long safe_stop() takes to respond. No clock-slip limit: bursts re-anchor.
# CHUNK_TARGET_S = 5.0
# MAX_CHUNK_SAMPLES = 200_000     # the ceiling the other DIG routines use
# MAX_FAILED_CHUNKS = 3           # per point, before the point is skipped
# FREQ_SETTLE_S = 0.01

# # Automatic background: laser-off data taken at the start, after a short
# # wait for the PD amp to settle from whatever was on before.
# DARK_S = 0.2
# DARK_SETTLE_S = 0.1

# # Burst start times must match the sequence's edge spacing to within this.
# EDGE_TOL_NS = 200_000

# # 14N hyperfine splitting, used by the optional fit.
# N14_SPLITTING_MHZ = 2.158

# _rel_note_shown = False


# # ---------------------------------------------------------------------------
# # timing
# # ---------------------------------------------------------------------------
# def _window_samples(skip_ns, window_ns, srate):
#     """(n_skip, n_window) in samples. The window is rounded DOWN so it never
#     reaches past the span that was asked for."""
#     n_skip = int(round(float(skip_ns) * srate * 1e-9))
#     n_win = (int(window_ns) * int(srate)) // 1_000_000_000
#     if n_skip < 0:
#         raise ValueError("skip_ns must be >= 0")
#     if n_win < 2:
#         raise ValueError(
#             f"a {window_ns} ns window at {srate} S/s is {n_win} sample(s)")
#     return n_skip, n_win


# def _plan(uwave_ind, laser_power, window_ns, skip_ns, mains_hz, srate):
#     """Everything fixed for the whole sweep, including the seq args."""
#     srate = int(srate)
#     if not 1_000 <= srate <= 1_000_000:
#         raise ValueError(f"srate must be 1e3 .. 1e6 S/s, got {srate}")
#     line_cycle = window_ns is None
#     if line_cycle:
#         window_ns = int(round(1e9 / float(mains_hz)))
#     n_skip, n_win = _window_samples(skip_ns, window_ns, srate)
#     n_samp = n_skip + n_win
#     if 2 * n_samp > MAX_CHUNK_SAMPLES:
#         raise ValueError(
#             f"one period needs {2 * n_samp} samples, more than "
#             f"MAX_CHUNK_SAMPLES ({MAX_CHUNK_SAMPLES}); lower srate")

#     # Burst length in ns, rounded up so the recorded samples fit inside it
#     burst_ns = -(-n_samp * 1_000_000_000 // srate)
#     if burst_ns <= MIN_BURST_NS:
#         raise ValueError(
#             f"skip + window is {burst_ns} ns; it must exceed {MIN_BURST_NS} "
#             "ns (the sequence's trigger pulse is 50 us)")

#     # resonance_pd.py arguments: the gate window is the burst, MW settle is 0
#     # (skip_ns does that job), meas_buffer is the re-arm gap, and the
#     # "aperture" -- what occupies the DAQ after each edge -- is the burst.
#     seq_args = [
#         int(burst_ns),
#         int(uwave_ind),
#         VirtualLaserKey.SPIN_READOUT,
#         laser_power,
#         0,
#         int(REARM_GAP_NS),
#         int(burst_ns),
#         None,           # trig_width_ns -> module default
#     ]
#     return {
#         "srate": srate,
#         "window_ns": int(window_ns),
#         "skip_ns": int(skip_ns),
#         "line_cycle_window": line_cycle,
#         "mains_hz": float(mains_hz),
#         "n_skip": n_skip,
#         "n_win": n_win,
#         "n_samp": n_samp,
#         "burst_ns": int(burst_ns),
#         "spacing_ns": int(burst_ns + REARM_GAP_NS),
#         "seq_args": seq_args,
#     }


# def _load_sequence(pulsegen, plan):
#     """Load resonance_pd.py and return the timing it actually plays."""
#     ret = pulsegen.stream_load(SEQ_FILE, tb.encode_seq_args(plan["seq_args"]))
#     vals = [int(v) for v in np.atleast_1d(ret)]
#     if len(vals) < 4:
#         raise RuntimeError(
#             f"{SEQ_FILE} returned {vals}; expected [period, spacing, "
#             "ref_trig, sig_trig]. Restart the pulse streamer server if the "
#             "file was edited.")
#     timing = {
#         "period_ns": vals[0],
#         "spacing_ns": vals[1],
#         "ref_trig_ns": vals[2],
#         "sig_trig_ns": vals[3],
#     }
#     if timing["spacing_ns"] != plan["spacing_ns"]:
#         raise RuntimeError(
#             f"{SEQ_FILE} is playing a trigger spacing of "
#             f"{timing['spacing_ns']} ns but the routine planned "
#             f"{plan['spacing_ns']} ns. Restart the pulse streamer server if "
#             "the file was edited.")
#     return timing


# def _chunk_reps(timing, n_samp, num_reps):
#     by_time = max(1, int(CHUNK_TARGET_S / (timing["period_ns"] * 1e-9)))
#     by_buffer = max(1, MAX_CHUNK_SAMPLES // (2 * n_samp))
#     return int(min(num_reps, by_time, by_buffer))


# def _print_plan(plan, timing, reps_per_chunk):
#     ms = 1e-6
#     src = (f" (1 mains cycle at {plan['mains_hz']:.0f} Hz)"
#            if plan["line_cycle_window"] else "")
#     dt_ms = 1e3 / plan["srate"]
#     print(f"Window: {plan['n_win'] * dt_ms:.3f} ms averaged{src}, after a "
#           f"{plan['n_skip'] * dt_ms:.3f} ms skip")
#     print(f"Timing: burst {plan['burst_ns'] * ms:.3f} ms, trigger spacing "
#           f"{timing['spacing_ns'] * ms:.3f} ms, period "
#           f"{timing['period_ns'] * ms:.3f} ms")
#     print(f"Digitize: {plan['srate']} S/s, {plan['n_samp']} samples per "
#           f"burst; {reps_per_chunk} reps ({2 * reps_per_chunk} bursts) per arm")


# def _measure_dark(dig, srate, vrange, duration_s=DARK_S):
#     """(mean, per-sample std) of the PD in raw volts, free-running, at the
#     sweep's range and rate. Measures whatever the PD sees right now."""
#     dig.connect()
#     n = max(1_000, int(float(duration_s) * int(srate)))
#     # PDDaqDigitizer has no public free-running read, so call the server
#     volts, _rel = dig._daq.digitize_burst(n, int(srate), 0.0, float(vrange),
#                                           30.0)
#     v = np.asarray(volts, dtype=float)
#     if v.size < 10:
#         raise RuntimeError("background measurement returned no data")
#     return float(v.mean()), float(v.std(ddof=1))


# def _background(dig, plan, vrange, pd_offset_v):
#     """(offset_v, dark_std_v, source).

#     Unless pd_offset_v is given, measures the PD with the laser off. Call it
#     after tb.reset_cfm() and before anything is streamed, while the laser is
#     still off.
#     """
#     if pd_offset_v is not None:
#         print(f"Background: {float(pd_offset_v):.6g} V (given)")
#         return float(pd_offset_v), float("nan"), "given"
#     time.sleep(DARK_SETTLE_S)
#     mean, std = _measure_dark(dig, plan["srate"], vrange)
#     print(f"Background: {mean:.6g} V, measured with the laser off "
#           f"({std * 1e3:.3f} mV rms per sample)")
#     return mean, std, "auto_dark"


# def _check_light(ref_v, dark_std_v):
#     """Say so if REF is not clearly above the laser-off level."""
#     if not np.isfinite(dark_std_v):
#         return
#     tol = 3.0 * dark_std_v
#     if ref_v < -tol:
#         print(f"note: REF is {-ref_v * 1e3:.3f} mV BELOW the laser-off "
#               "level, so pd_sign is probably backwards for your amp: flip "
#               "it.")
#     elif ref_v < tol:
#         print(f"note: REF is within {tol * 1e3:.3f} mV of the laser-off "
#               "level, i.e. hardly any light reaches the PD. Expected if the "
#               "collection path is blocked: read sig - ref then, not sig/ref. "
#               "Otherwise the laser was probably not off at the start: pass "
#               "pd_offset_v.")


# # ---------------------------------------------------------------------------
# # acquisition
# # ---------------------------------------------------------------------------
# def _as_bursts(traces, n_trig, n_samp):
#     """read_traces() output -> (n_trig, n_samp), or None if short."""
#     if traces is None:
#         return None
#     arr = np.asarray(traces, dtype=float).ravel()
#     if arr.size < n_trig * n_samp:
#         return None
#     return arr[: n_trig * n_samp].reshape(n_trig, n_samp)


# def _check_burst_starts(rel, n_trig, n_samp, timing):
#     """None if the bursts started where the sequence put the edges, else why.

#     Burst k starts `spacing` after burst k-1 when k is odd (REF -> SIG) and
#     `period - spacing` after it when k is even (SIG -> next REF). A gap of
#     about twice that means a missed edge; a short one means an extra edge
#     (ringing on the gate line) started a burst. Either way the REF/SIG
#     assignment of everything after it is wrong.
#     """
#     global _rel_note_shown
#     rel = np.asarray(rel, dtype=float).ravel()
#     usable = rel.size == n_trig * n_samp and n_trig >= 2
#     if usable:
#         gaps_ns = np.diff(rel[::n_samp]) * 1e9
#         usable = bool(np.all(np.isfinite(gaps_ns)) and np.all(gaps_ns > 0))
#     if not usable:
#         if not _rel_note_shown:
#             print("    note: no usable per-sample timestamps, so burst start "
#                   "times are not being checked")
#             _rel_note_shown = True
#         return None

#     want = np.where(np.arange(gaps_ns.size) % 2 == 0,
#                     timing["spacing_ns"],
#                     timing["period_ns"] - timing["spacing_ns"])
#     bad = np.flatnonzero(np.abs(gaps_ns - want) > EDGE_TOL_NS)
#     if bad.size:
#         k = int(bad[0])
#         return (f"bursts {k} and {k + 1} started {gaps_ns[k] / 1e6:.3f} ms "
#                 f"apart, expected {want[k] / 1e6:.3f} ms (missed or extra "
#                 "edge)")
#     return None


# def acquire_point(dig, pulsegen, plan, timing, num_reps, reps_per_chunk,
#                   i0, i1, verify_triggers=True):
#     """Average the REF and SIG bursts over num_reps periods.

#     Returns (avg, per_rep, reps_used, chunks_failed):
#       avg      (2, n_samp) rep-averaged bursts; row 0 REF, row 1 SIG
#       per_rep  (reps_used, 2) window mean of every REF and SIG burst
#     avg and per_rep are None if no chunk succeeded.
#     """
#     n_samp = plan["n_samp"]
#     period_s = timing["period_ns"] * 1e-9
#     acc = np.zeros((2, n_samp))
#     per_rep = []
#     done = failed = 0
#     while done < num_reps:
#         n = int(min(reps_per_chunk, num_reps - done))
#         n_trig = 2 * n
#         # One chunk of sequence plus the transfer, with room to spare
#         dig.timeout_s = 1.5 * n * period_s + 5.0
#         dig.arm(num_triggers=n_trig, samples_per_trigger=n_samp)
#         # EXACTLY n periods, no spares: a missed edge then comes back as a
#         # short capture instead of a later period's edge making up the
#         # count with REF and SIG swapped
#         pulsegen.stream_start(n)
#         bursts = _as_bursts(dig.read_traces(), n_trig, n_samp)

#         if bursts is None:
#             problem = "short capture (an edge was missed)"
#         elif verify_triggers:
#             problem = _check_burst_starts(dig.last_rel, n_trig, n_samp, timing)
#         else:
#             problem = None
#         if problem:
#             dig.abort()
#             failed += 1
#             print(f"    {problem} at rep {done}/{num_reps}; chunk discarded")
#             if failed >= MAX_FAILED_CHUNKS:
#                 if bursts is not None:
#                     print("    every chunk had a full count but odd burst "
#                           "start times. If the gate line is clean (scope "
#                           "it), the DAQ's timestamps may not be reliable on "
#                           "this firmware: rerun with verify_triggers=False.")
#                 break
#             continue

#         b = bursts.reshape(n, 2, n_samp)
#         acc += b.sum(axis=0)
#         per_rep.append(b[:, :, i0:i1].mean(axis=2))
#         done += n

#     if done == 0:
#         return None, None, 0, failed
#     return acc / done, np.concatenate(per_rep, axis=0), done, failed


# def _point_stats(per_rep):
#     """Means, per-rep scatter and standard errors from (reps, 2) means."""
#     ref_k, sig_k = per_rep[:, 0], per_rep[:, 1]
#     n = per_rep.shape[0]
#     ddof = 1 if n > 1 else 0
#     ref, sig = float(ref_k.mean()), float(sig_k.mean())
#     # Per-rep ratios keep the REF/SIG correlation (laser noise common to
#     # both windows cancels), which propagating two separate stds would not
#     with np.errstate(divide="ignore", invalid="ignore"):
#         ratio_k = sig_k / ref_k
#     norm_sem = (float(np.std(ratio_k, ddof=ddof) / np.sqrt(n))
#                 if np.all(np.isfinite(ratio_k)) else float("nan"))
#     return {
#         "ref": ref,
#         "sig": sig,
#         "ref_std": float(ref_k.std(ddof=ddof)),
#         "sig_std": float(sig_k.std(ddof=ddof)),
#         "diff": sig - ref,
#         "diff_sem": float((sig_k - ref_k).std(ddof=ddof) / np.sqrt(n)),
#         "norm": sig / ref if ref != 0 else float("nan"),
#         "norm_sem": norm_sem,
#     }


# def _nanmean0(a):
#     """nanmean over axis 0 that stays quiet about all-NaN columns."""
#     with warnings.catch_warnings():
#         warnings.simplefilter("ignore", category=RuntimeWarning)
#         return np.nanmean(a, axis=0)


# # ---------------------------------------------------------------------------
# # calibration -- RUN THIS FIRST
# # ---------------------------------------------------------------------------
# def check_readout_windows(
#     freq_ghz,
#     num_reps=200,
#     uwave_ind=0,
#     *,
#     uwave_power_dbm=7,
#     laser_power=None,
#     rf_on=True,
#     pd_offset_v=None,
#     pd_sign=1.0,
#     vrange=1.0,
#     window_ns=None,
#     skip_ns=DEFAULT_SKIP_NS,
#     mains_hz=60.0,
#     srate=DEFAULT_SRATE,
#     verify_triggers=True,
#     do_plot=True,
# ):
#     """Capture at one frequency and plot the rep-averaged REF and SIG bursts,
#     and SIG - REF, against time from the edge, skip and window shaded.

#     On resonance with light you want two flat traces with SIG below REF.
#     With the collection path blocked, look at SIG - REF: it does not depend on
#     pd_offset_v, and its shape tells a switching transient (a spike that dies
#     away inside the skip) from a steady offset (flat from the first sample).
#     Set skip_ns just past whatever transient you see.

#     rf_on=False leaves the sig gen's RF off while the sequence still toggles
#     the MW gate line, separating coupling from the gate signal itself from
#     coupling from the microwaves.

#     The background is measured automatically, as in main().
#     """
#     tb.reset_cfm()
#     kpl.init_kplotlib()
#     if float(vrange) <= 0:
#         raise ValueError("digitize mode has no autorange; give vrange > 0")
#     plan = _plan(uwave_ind, laser_power, window_ns, skip_ns, mains_hz, srate)
#     i0, i1 = plan["n_skip"], plan["n_samp"]

#     pulsegen = tb.get_server_pulse_streamer()
#     sig_gen = tb.get_server_sig_gen(int(uwave_ind))
#     dig = get_pd_digitizer(srate=plan["srate"], vrange=float(vrange),
#                            pd_sign=float(pd_sign), offset_v=0.0,
#                            aperture_us=0.0, timeout_s=30.0)
#     # Laser still off here: nothing has been streamed since reset_cfm()
#     offset, dark_std, offset_src = _background(dig, plan, vrange, pd_offset_v)
#     dig.offset_v = offset
#     saved = (dig.want_rel, dig.timeout_s)
#     dig.want_rel = bool(verify_triggers)

#     try:
#         timing = _load_sequence(pulsegen, plan)
#         reps_per_chunk = _chunk_reps(timing, plan["n_samp"], int(num_reps))
#         _print_plan(plan, timing, reps_per_chunk)

#         if uwave_power_dbm is not None:
#             sig_gen.set_amp(float(uwave_power_dbm))
#         sig_gen.set_freq(float(freq_ghz))
#         if rf_on:
#             sig_gen.uwave_on()
#         else:
#             sig_gen.uwave_off()
#             print("RF output OFF: the MW gate line still toggles")
#         time.sleep(FREQ_SETTLE_S)

#         avg, per_rep, used, failed = acquire_point(
#             dig, pulsegen, plan, timing, int(num_reps), reps_per_chunk,
#             i0, i1, verify_triggers)
#     finally:
#         try:
#             dig.abort()
#         except Exception:
#             pass
#         dig.want_rel, dig.timeout_s = saved
#         try:
#             sig_gen.uwave_off()
#         except Exception:
#             pass
#         tb.reset_cfm()

#     if avg is None:
#         print(f"No data captured ({failed} chunk(s) failed). If every chunk "
#               "came back short, check that do_pd_gate reaches EXT TRIG IN.")
#         return None

#     st = _point_stats(per_rep)
#     _check_light(st["ref"], dark_std)
#     d = avg[1] - avg[0]
#     n_early = max(1, (i1 - i0) // 10)
#     n_late = max(1, (i1 - i0) // 2)
#     dt_ms = 1e3 / plan["srate"]

#     print(f"\n  reps averaged : {used} ({failed} chunk(s) discarded)")
#     print(f"  REF           : {st['ref']:.6g} V  (per-rep std "
#           f"{st['ref_std'] * 1e6:.1f} uV)")
#     print(f"  SIG           : {st['sig']:.6g} V  (per-rep std "
#           f"{st['sig_std'] * 1e6:.1f} uV)")
#     print(f"  SIG - REF     : {st['diff'] * 1e6:+.2f} +/- "
#           f"{st['diff_sem'] * 1e6:.2f} uV over the window")
#     print(f"    in the skip : {d[:i0].mean() * 1e6:+.2f} uV" if i0 else
#           "    (no skip)")
#     print(f"    first {n_early * dt_ms:.3f} ms of window: "
#           f"{d[i0:i0 + n_early].mean() * 1e6:+.2f} uV; last "
#           f"{n_late * dt_ms:.3f} ms: {d[i1 - n_late:i1].mean() * 1e6:+.2f} uV")
#     if st["ref"] != 0:
#         print(f"  sig/ref       : {st['norm']:.6f} +/- {st['norm_sem']:.6f} "
#               f"(contrast {(1 - st['norm']) * 100:+.3f} %)")

#     if do_plot:
#         t_ms = np.arange(plan["n_samp"]) * dt_ms
#         fig, (ax0, ax1) = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
#         ax0.plot(t_ms, avg[0] * 1e3, lw=1, label="REF (MW off)")
#         ax0.plot(t_ms, avg[1] * 1e3, lw=1, label="SIG (MW on)")
#         ax0.set_ylabel("photodiode (mV)")
#         ax1.plot(t_ms, d * 1e6, lw=1, color="k")
#         ax1.axhline(0.0, color="gray", lw=0.7, ls="--")
#         ax1.set_ylabel("SIG - REF (uV)")
#         ax1.set_xlabel("time after trigger edge (ms)")
#         for ax in (ax0, ax1):
#             if i0:
#                 ax.axvspan(0, i0 * dt_ms, color="gray", alpha=0.12,
#                            label="skip" if ax is ax0 else None)
#             ax.axvspan(i0 * dt_ms, i1 * dt_ms, color="tab:green", alpha=0.08,
#                        label="averaging window" if ax is ax0 else None)
#         ax0.legend(fontsize=8)
#         title = f"{freq_ghz:.4f} GHz, {used} reps"
#         if not rf_on:
#             title += ", RF OFF"
#         if st["ref"] != 0:
#             title += f", contrast {(1 - st['norm']) * 100:.3f} %"
#         ax0.set_title(title)
#         plt.tight_layout()
#         plt.show(block=True)

#     return {"avg": avg, "per_rep": per_rep, "plan": plan, "timing": timing,
#             **st}


# # ---------------------------------------------------------------------------
# # main sweep
# # ---------------------------------------------------------------------------
# def main(
#     nv_sig,
#     freq_center_ghz,
#     freq_span_mhz,
#     num_steps,
#     num_reps,              # periods per point per run; 1 period = REF + SIG
#     num_runs,
#     uwave_ind,
#     *,                     # everything below is keyword-only
#     uwave_power_dbm=7,     # None = the sig gen's power from the config
#     laser_power=None,      # analog-modulated laser only; None = digital
#     pd_offset_v=None,      # None = measured with the laser off at start
#     pd_sign=1.0,           # -1 for an inverting PD amp
#     vrange=10.0,            # 0.1 | 1 | 10 | 100 | 1000 V; NO autorange
#     window_ns=None,        # averaged span per window; None = 1 mains cycle
#     skip_ns=DEFAULT_SKIP_NS,  # recorded but not averaged, after each edge
#     mains_hz=60.0,         # only used for the default window
#     optimize_between_runs=False,
#     shuffle=True,
#     do_plot=True,
#     do_fit=False,
#     srate=DEFAULT_SRATE,   # digitizer samples/s, 1e3 .. 1e6
#     verify_triggers=True,  # check burst start times (sends timestamps too)
#     save_bursts=True,      # keep averaged traces for rewindow()
# ):
#     """CW-ODMR sweep. num_reps is periods per (run, frequency).

#     For the timing of confocal_resonance_pd.py (NPLC 0.6, settle 0) pass
#     window_ns=10_000_000, skip_ns=0.
#     """
#     tb.reset_cfm()
#     kpl.init_kplotlib()

#     if int(num_reps) < 1:
#         raise ValueError("num_reps must be >= 1")
#     if float(vrange) <= 0:
#         raise ValueError("digitize mode has no autorange; give vrange > 0")
#     plan = _plan(uwave_ind, laser_power, window_ns, skip_ns, mains_hz, srate)
#     n_samp, i0, i1 = plan["n_samp"], plan["n_skip"], plan["n_samp"]

#     pulsegen = tb.get_server_pulse_streamer()
#     sig_gen = tb.get_server_sig_gen(int(uwave_ind))
#     if uwave_power_dbm is None:
#         uwave_power_dbm = tb.get_virtual_sig_gen_dict(
#             int(uwave_ind)).get("uwave_power", None)

#     dig = get_pd_digitizer(srate=plan["srate"], vrange=float(vrange),
#                            pd_sign=float(pd_sign), offset_v=0.0,
#                            aperture_us=0.0, timeout_s=30.0)
#     # Laser still off here: nothing has been streamed since reset_cfm()
#     offset, dark_std, offset_src = _background(dig, plan, vrange, pd_offset_v)
#     dig.offset_v = offset

#     # First load up front so a bad argument fails before anything is on
#     timing = _load_sequence(pulsegen, plan)
#     reps_per_chunk = _chunk_reps(timing, n_samp, int(num_reps))
#     _print_plan(plan, timing, reps_per_chunk)
#     est_s = num_runs * num_steps * num_reps * timing["period_ns"] * 1e-9
#     print(f"Estimated acquisition time: {est_s / 60:.1f} min (excl. overhead)")

#     span_ghz = freq_span_mhz * 1e-3
#     freqs_ghz = np.linspace(freq_center_ghz - span_ghz / 2,
#                             freq_center_ghz + span_ghz / 2, num_steps)

#     shape = (num_runs, num_steps)
#     arrays = {k: np.full(shape, np.nan) for k in (
#         "ref", "sig", "ref_std", "sig_std", "diff_sem", "norm_sem")}
#     reps_used = np.zeros(shape, dtype=int)
#     chunks_failed = np.zeros(shape, dtype=int)
#     freq_order = np.tile(np.arange(num_steps), (num_runs, 1))
#     bursts = (np.full((num_runs, num_steps, 2, n_samp), np.nan)
#               if save_bursts else None)

#     timestamp = dm.get_time_stamp()
#     file_path = dm.get_file_path(__file__, timestamp,
#                                  getattr(nv_sig, "name", "nv"))

#     fig = ax = line_norm = None
#     if do_plot:
#         fig, ax = plt.subplots()
#         ax.set_xlabel("Frequency (GHz)")
#         ax.set_ylabel("Normalized signal")
#         ax.set_title("Confocal ESR")
#         (line_norm,) = ax.plot([], [], "o-")

#     save_args = dict(
#         file_path=file_path, timestamp=timestamp, nv_sig=nv_sig,
#         freqs_ghz=freqs_ghz, num_reps=num_reps, num_runs=num_runs,
#         uwave_ind=uwave_ind, uwave_power_dbm=uwave_power_dbm,
#         laser_power=laser_power, plan=plan, timing=timing, arrays=arrays,
#         reps_used=reps_used, chunks_failed=chunks_failed,
#         freq_order=freq_order, bursts=bursts, offset=offset,
#         offset_src=offset_src, dark_std=dark_std, pd_sign=pd_sign,
#         vrange=vrange,
#     )

#     tb.init_safe_stop()
#     runs_completed = 0
#     light_checked = False
#     t_start = time.monotonic()
#     # Restored in the finally below; the digitizer is shared with the other
#     # DIG routines
#     saved = (dig.want_rel, dig.timeout_s)
#     dig.want_rel = bool(verify_triggers)

#     # Everything below is inside try/finally so a mid-sweep exception still
#     # leaves the hardware safe, and what was collected is still saved.
#     try:
#         for run_ind in range(num_runs):
#             if tb.safe_stop():
#                 break
#             print(f"Run {run_ind + 1}/{num_runs}")

#             # Before each run, so every run (the first too) starts on the NV
#             if optimize_between_runs:
#                 targeting.compensate_for_drift(nv_sig)
#             # Reload every run: drift compensation loads its own sequence
#             if _load_sequence(pulsegen, plan) != timing:
#                 raise RuntimeError("sequence timing changed between runs")

#             if uwave_power_dbm is not None:
#                 sig_gen.set_amp(float(uwave_power_dbm))
#             sig_gen.set_freq(float(freq_center_ghz))
#             sig_gen.uwave_on()

#             order = np.arange(num_steps)
#             if shuffle:
#                 np.random.shuffle(order)
#             freq_order[run_ind] = order

#             for step_ind in order:
#                 if tb.safe_stop():
#                     break
#                 f = float(freqs_ghz[step_ind])
#                 sig_gen.set_freq(f)
#                 time.sleep(FREQ_SETTLE_S)

#                 t0 = time.perf_counter()
#                 avg, per_rep, used, failed = acquire_point(
#                     dig, pulsegen, plan, timing, int(num_reps),
#                     reps_per_chunk, i0, i1, verify_triggers)
#                 wall = time.perf_counter() - t0
#                 chunks_failed[run_ind, step_ind] = failed
#                 if avg is None:
#                     print(f"  f={f:.6f} GHz | no data ({failed} chunk(s) "
#                           "failed)")
#                     continue

#                 st = _point_stats(per_rep)
#                 if not light_checked:
#                     light_checked = True
#                     _check_light(st["ref"], dark_std)
#                 for key in arrays:
#                     arrays[key][run_ind, step_ind] = st[key]
#                 reps_used[run_ind, step_ind] = used
#                 if bursts is not None:
#                     bursts[run_ind, step_ind] = avg

#                 note = f", {failed} chunk(s) dropped" if failed else ""
#                 print(f"  f={f:.6f} GHz | ref={st['ref']:.6g} V, "
#                       f"sig={st['sig']:.6g} V, sig-ref="
#                       f"{st['diff'] * 1e6:+.1f} +/- {st['diff_sem'] * 1e6:.1f}"
#                       f" uV, norm={st['norm']:.6f} | {wall:.2f} s, "
#                       f"{used} reps{note}", flush=True)

#                 if do_plot:
#                     with np.errstate(divide="ignore", invalid="ignore"):
#                         norm_live = _nanmean0(arrays["sig"] / arrays["ref"])
#                     line_norm.set_data(freqs_ghz, norm_live)
#                     ax.relim()
#                     ax.autoscale_view()
#                     plt.pause(0.01)

#             runs_completed = run_ind + 1
#             # Incremental save: a crash on run 9 of 10 should not cost 1-8.
#             _save(runs_completed=runs_completed, **save_args)

#     finally:
#         try:
#             dig.abort()
#         except Exception:
#             pass
#         dig.want_rel, dig.timeout_s = saved
#         try:
#             sig_gen.uwave_off()
#         except Exception:
#             pass
#         tb.reset_cfm()

#     # ---- analysis ---------------------------------------------------------
#     with np.errstate(divide="ignore", invalid="ignore"):
#         norm_runs = arrays["sig"] / arrays["ref"]
#     n_finite = np.sum(np.isfinite(norm_runs), axis=0)
#     norm_mean = _nanmean0(norm_runs)
#     if np.max(n_finite, initial=0) >= 2:
#         with warnings.catch_warnings():
#             warnings.simplefilter("ignore", category=RuntimeWarning)
#             norm_ste = (np.nanstd(norm_runs, axis=0, ddof=1)
#                         / np.sqrt(np.maximum(n_finite, 1)))
#     else:
#         # Run-to-run STE needs >= 2 runs; fall back on the per-rep scatter
#         norm_ste = _nanmean0(arrays["norm_sem"])

#     if np.any(np.isfinite(norm_mean)):
#         print(f"Final: norm_mean min={np.nanmin(norm_mean):.6f} "
#               f"max={np.nanmax(norm_mean):.6f}, runs averaged="
#               f"{runs_completed}, elapsed="
#               f"{(time.monotonic() - t_start) / 60:.1f} min")
#     else:
#         print("Final: no valid points collected.")

#     fit_result = None
#     if do_fit and np.sum(np.isfinite(norm_mean)) >= 6:
#         fit_result = fit_odmr(freqs_ghz, norm_mean, norm_ste)
#         if fit_result is not None:
#             print(f"Fit: center {fit_result['center_ghz']:.6f} GHz, "
#                   f"FWHM {fit_result['fwhm_mhz']:.3f} MHz, "
#                   f"contrast {fit_result['contrast'] * 100:.2f}%")
#             if do_plot:
#                 dense = np.linspace(freqs_ghz[0], freqs_ghz[-1], 500)
#                 ax.plot(dense, fit_result["model"](dense), "-", lw=1.5)
#                 plt.pause(0.01)

#     raw_data = _save(runs_completed=runs_completed, fig=fig,
#                      norm_mean=norm_mean, norm_ste=norm_ste,
#                      fit_result=fit_result, **save_args)
#     print(f"Saved data to {file_path}")
#     return raw_data


# def _save(file_path, timestamp, nv_sig, freqs_ghz, num_reps, num_runs,
#           uwave_ind, uwave_power_dbm, laser_power, plan, timing, arrays,
#           reps_used, chunks_failed, freq_order, bursts, offset, offset_src,
#           dark_std, pd_sign, vrange, runs_completed, fig=None, norm_mean=None,
#           norm_ste=None, fit_result=None):
#     with np.errstate(divide="ignore", invalid="ignore"):
#         norm_runs = arrays["sig"] / arrays["ref"]
#     if norm_mean is None:
#         norm_mean = _nanmean0(norm_runs)
#     if norm_ste is None:
#         norm_ste = np.full(np.asarray(freqs_ghz).size, np.nan)

#     raw_data = {
#         "timestamp": timestamp,
#         "nv_sig": nv_sig,
#         "freqs_ghz": np.asarray(freqs_ghz).tolist(),
#         "num_reps": int(num_reps),
#         "num_runs": int(num_runs),
#         "runs_completed": int(runs_completed),
#         "uwave_ind": int(uwave_ind),
#         "uwave_power_dbm": uwave_power_dbm,
#         "laser_power": laser_power,
#         "readout_type": "pd_daq6510_digitize",
#         "seq_file": SEQ_FILE,
#         # Same key names as the DCV routine. VOLTS, not counts.
#         "sig_counts": arrays["sig"].tolist(),
#         "ref_counts": arrays["ref"].tolist(),
#         "sig_std_per_rep": arrays["sig_std"].tolist(),
#         "ref_std_per_rep": arrays["ref_std"].tolist(),
#         # sig - ref does not depend on the background
#         "diff_v": (arrays["sig"] - arrays["ref"]).tolist(),
#         "diff_sem_v": arrays["diff_sem"].tolist(),
#         "norm_sem_per_point": arrays["norm_sem"].tolist(),
#         "reps_used": reps_used.tolist(),
#         "chunks_failed": chunks_failed.tolist(),
#         "freq_order": freq_order.tolist(),
#         "norm_mean": np.asarray(norm_mean).tolist(),
#         "norm_ste": np.asarray(norm_ste).tolist(),
#         "diff_mean_v": _nanmean0(arrays["sig"] - arrays["ref"]).tolist(),
#         "timing": {
#             **{k: int(v) for k, v in timing.items()},
#             "burst_ns": int(plan["burst_ns"]),
#             "rearm_gap_ns": int(REARM_GAP_NS),
#         },
#         "daq": {
#             "mode": "digitize",
#             "srate": int(plan["srate"]),
#             "window_ns": int(plan["window_ns"]),
#             "skip_ns": int(plan["skip_ns"]),
#             "line_cycle_window": bool(plan["line_cycle_window"]),
#             "mains_hz": plan["mains_hz"],
#             "samples_per_burst": int(plan["n_samp"]),
#             "window_idx": [int(plan["n_skip"]), int(plan["n_samp"])],
#             "offset_v": float(offset),
#             "offset_source": offset_src,
#             "dark_std_v": float(dark_std),
#             "pd_sign": float(pd_sign),
#             "vrange": float(vrange),
#         },
#     }
#     if bursts is not None:
#         raw_data["bursts"] = bursts.tolist()
#         raw_data["bursts-units"] = (
#             "volts after offset and sign, rep-averaged, "
#             "[run][freq][gate: 0=REF 1=SIG][sample]")
#     if fit_result is not None:
#         raw_data["fit"] = {k: v for k, v in fit_result.items()
#                            if k != "model"}
#     dm.save_raw_data(raw_data, file_path)
#     if fig is not None:
#         dm.save_figure(fig, file_path)
#     return raw_data


# # ---------------------------------------------------------------------------
# # offline / helpers
# # ---------------------------------------------------------------------------
# def rewindow(raw_data, skip_ns=None, window_ns=None):
#     """Re-cut the saved bursts with a different skip and/or window.

#     None keeps the value the sweep used, so rewindow(raw_data) reproduces
#     the saved result. Returns (freqs_ghz, norm_mean, diff_mean_v).
#     """
#     daq = raw_data["daq"]
#     bursts = np.asarray(raw_data["bursts"], dtype=float)
#     skip = daq["skip_ns"] if skip_ns is None else skip_ns
#     if window_ns is not None:
#         window = window_ns
#     elif skip_ns is None:
#         window = daq["window_ns"]
#     else:
#         # a new skip with the old window would run off the end; keep the
#         # window ending where the burst ends
#         window = (bursts.shape[-1] * 1e9 / daq["srate"]) - float(skip)
#     n_skip, n_win = _window_samples(skip, window, daq["srate"])
#     if n_skip + n_win > bursts.shape[-1]:
#         raise ValueError(
#             f"skip + window = {n_skip + n_win} samples, but the saved bursts "
#             f"are {bursts.shape[-1]} samples long")
#     w = bursts[..., n_skip:n_skip + n_win].mean(axis=-1)   # (run, step, gate)
#     with np.errstate(divide="ignore", invalid="ignore"):
#         norm = w[..., 1] / w[..., 0]
#     return (np.asarray(raw_data["freqs_ghz"]), _nanmean0(norm),
#             _nanmean0(w[..., 1] - w[..., 0]))


# def measure_pd_background(duration_s=1.0, srate=DEFAULT_SRATE, vrange=1.0):
#     """Measure a PD background by hand. Returns (mean_v, std_v), raw volts.

#     Not needed for a sweep: main() and check_readout_windows() measure the
#     laser-off background themselves. Use this when you also want to
#     subtract laser scatter and non-NV fluorescence: park off the NV with the
#     laser on, call this, and pass the mean as pd_offset_v.
#     """
#     dig = get_pd_digitizer(srate=int(srate), vrange=float(vrange),
#                            aperture_us=0.0)
#     mean, std = _measure_dark(dig, srate, vrange, duration_s)
#     print(f"PD background (digitize, {vrange} V range): {mean:.6g} V "
#           f"(std {std:.3g} V)")
#     return mean, std


# def _triple_lorentzian(f_ghz, baseline, contrast, center_ghz, fwhm_ghz):
#     """Three equal-weight Lorentzians at the 14N hyperfine positions."""
#     split = N14_SPLITTING_MHZ * 1e-3
#     hwhm = fwhm_ghz / 2.0
#     out = np.zeros_like(np.asarray(f_ghz, dtype=float))
#     for offset in (-split, 0.0, split):
#         out = out + 1.0 / (1.0 + ((f_ghz - (center_ghz + offset)) / hwhm) ** 2)
#     return baseline * (1.0 - contrast * out / 3.0)


# def fit_odmr(freqs_ghz, norm_mean, norm_ste=None):
#     """Fit a 14N hyperfine triplet. Returns a dict, or None if the fit fails."""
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


# if __name__ == "__main__":
#     # Re-plot a saved sweep: put its file stem here.
#     file_stem = None
#     if file_stem:
#         kpl.init_kplotlib()
#         data = dm.get_raw_data(file_stem=file_stem, load_npz=True)
#         freqs = np.asarray(data["freqs_ghz"])
#         fig, ax = plt.subplots()
#         ax.errorbar(freqs, data["norm_mean"], yerr=data["norm_ste"], fmt="o-")
#         ax.set_xlabel("Frequency (GHz)")
#         ax.set_ylabel("Normalized signal")
#         ax.set_title("Confocal ESR")
#         kpl.show(block=True)




#### below is the version with raw counts plotted


# -*- coding: utf-8 -*-
"""
confocal_resonance_pd_dig.py -- CW-ODMR with a photodiode read out by the
Keithley DAQ6510 in DIGITIZE mode, on the sequence file resonance_pd.py.

HOW THE READOUT WORKS
---------------------
Each period of resonance_pd.py has two windows, REF (MW off) then SIG
(MW on), with a rising edge on do_pd_gate at the start of each. Every edge
starts a contiguous burst of samples on the DAQ's own clock -- the
one-burst-per-gate pattern of confocal_pulsed_odmr_pd.py:

  * The DAQ is armed for 2*n bursts and the streamer plays EXACTLY n
    periods, so burst k belongs to gate k % 2 (0 = REF, 1 = SIG).
  * A short capture (missed edge), or burst start times that do not match
    the sequence's edge spacing (extra edge), discards the chunk, so REF and
    SIG cannot be silently swapped.
  * Every burst re-anchors to its own edge: no clock slip, no fold.

Each burst is skip_ns + window_ns long. REF and SIG are the means over the
window, after the first skip_ns, which keeps the MW switching transient and
the PD amp's settling out of the average. The full bursts are saved, so
rewindow() can re-cut them offline with any skip and window.

TIMING
------
window_ns and skip_ns are the only timing inputs. The window defaults to
one mains cycle (16.67 ms at 60 Hz), so every window integrates hum and its
harmonics to zero, in REF and SIG alike. The sequence is built around the
burst: the gate window IS the burst, MW settle is 0 (skip_ns does that job,
and can be changed afterwards), and each edge comes REARM_GAP_NS after the
previous burst ends. The readout duration in the config is not used: in
this sequence it never changed what was measured, only stretched the period.

To reproduce the timing of confocal_resonance_pd.py (NPLC 0.6, settle 0),
pass window_ns=10_000_000, skip_ns=0. Compare the two modes on sig - ref
(diff_v), which does not depend on pd_offset_v.

RUN check_readout_windows() FIRST.

BACKGROUND
----------
Measured automatically. tb.reset_cfm() at the start leaves the pulse
streamer's outputs low, so the laser is off; the routine digitizes the PD
for a moment then, at the sweep's range and rate, and subtracts that level
from every REF and SIG value. That removes the amp offset, PD dark current
and room light. Laser scatter and non-NV fluorescence cannot be separated
from the NV signal automatically; they scale the contrast but do not move
or reshape the lines. pd_offset_v overrides the measurement if you want to
subtract a background you measured yourself.

Units: ref/sig are VOLTS above that background, with pd_sign applied.
"""

import time
import warnings

import matplotlib.pyplot as plt
import numpy as np

from utils import tool_belt as tb
from utils import data_manager as dm
from utils import kplotlib as kpl
from utils.constants import VirtualLaserKey
import majorroutines.targeting as targeting

# EDIT THIS IMPORT to wherever get_pd_digitizer actually lives.
from utils.pd_daq_counter import get_pd_digitizer

SEQ_FILE = "resonance_pd.py"

# 50 kS/s = 20 us per sample: ample for ms-long CW windows, and 20x less data
# than the 1 MS/s the pulsed routines use. The aperture is AUTO (= 1/srate),
# so the samples tile the window without gaps and the window mean is a full
# integral at any rate.
DEFAULT_SRATE = 50_000

# Default skip: past the MW switching transient and the settling of a PD amp
# down to ~1 kHz bandwidth. check_readout_windows() shows what yours needs.
DEFAULT_SKIP_NS = 1_000_000

# Gap between the end of a burst and the next edge, which is also when the MW
# toggles. Covers the DAQ's re-arm and trigger latency with lots of room; the
# DCV routine needed this much for its per-reading overhead.
REARM_GAP_NS = 1_500_000

# The sequence's trigger pulse is 50 us; a burst must be longer than that.
MIN_BURST_NS = 100_000

# Chunks bound the DAQ buffer, the time lost to a failed capture, and how
# long safe_stop() takes to respond. No clock-slip limit: bursts re-anchor.
CHUNK_TARGET_S = 5.0
MAX_CHUNK_SAMPLES = 200_000     # the ceiling the other DIG routines use
MAX_FAILED_CHUNKS = 3           # per point, before the point is skipped
FREQ_SETTLE_S = 0.01

# Automatic background: laser-off data taken at the start, after a short
# wait for the PD amp to settle from whatever was on before.
DARK_S = 0.2
DARK_SETTLE_S = 0.1

# Burst start times must match the sequence's edge spacing to within this.
EDGE_TOL_NS = 200_000

# 14N hyperfine splitting, used by the optional fit.
N14_SPLITTING_MHZ = 2.158

_rel_note_shown = False


# ---------------------------------------------------------------------------
# timing
# ---------------------------------------------------------------------------
def _window_samples(skip_ns, window_ns, srate):
    """(n_skip, n_window) in samples. The window is rounded DOWN so it never
    reaches past the span that was asked for."""
    n_skip = int(round(float(skip_ns) * srate * 1e-9))
    n_win = (int(window_ns) * int(srate)) // 1_000_000_000
    if n_skip < 0:
        raise ValueError("skip_ns must be >= 0")
    if n_win < 2:
        raise ValueError(
            f"a {window_ns} ns window at {srate} S/s is {n_win} sample(s)")
    return n_skip, n_win


def _plan(uwave_ind, laser_power, window_ns, skip_ns, mains_hz, srate):
    """Everything fixed for the whole sweep, including the seq args."""
    srate = int(srate)
    if not 1_000 <= srate <= 1_000_000:
        raise ValueError(f"srate must be 1e3 .. 1e6 S/s, got {srate}")
    line_cycle = window_ns is None
    if line_cycle:
        window_ns = int(round(1e9 / float(mains_hz)))
    n_skip, n_win = _window_samples(skip_ns, window_ns, srate)
    n_samp = n_skip + n_win
    if 2 * n_samp > MAX_CHUNK_SAMPLES:
        raise ValueError(
            f"one period needs {2 * n_samp} samples, more than "
            f"MAX_CHUNK_SAMPLES ({MAX_CHUNK_SAMPLES}); lower srate")

    # Burst length in ns, rounded up so the recorded samples fit inside it
    burst_ns = -(-n_samp * 1_000_000_000 // srate)
    if burst_ns <= MIN_BURST_NS:
        raise ValueError(
            f"skip + window is {burst_ns} ns; it must exceed {MIN_BURST_NS} "
            "ns (the sequence's trigger pulse is 50 us)")

    # resonance_pd.py arguments: the gate window is the burst, MW settle is 0
    # (skip_ns does that job), meas_buffer is the re-arm gap, and the
    # "aperture" -- what occupies the DAQ after each edge -- is the burst.
    seq_args = [
        int(burst_ns),
        int(uwave_ind),
        VirtualLaserKey.SPIN_READOUT,
        laser_power,
        0,
        int(REARM_GAP_NS),
        int(burst_ns),
        None,           # trig_width_ns -> module default
    ]
    return {
        "srate": srate,
        "window_ns": int(window_ns),
        "skip_ns": int(skip_ns),
        "line_cycle_window": line_cycle,
        "mains_hz": float(mains_hz),
        "n_skip": n_skip,
        "n_win": n_win,
        "n_samp": n_samp,
        "burst_ns": int(burst_ns),
        "spacing_ns": int(burst_ns + REARM_GAP_NS),
        "seq_args": seq_args,
    }


def _load_sequence(pulsegen, plan):
    """Load resonance_pd.py and return the timing it actually plays."""
    ret = pulsegen.stream_load(SEQ_FILE, tb.encode_seq_args(plan["seq_args"]))
    vals = [int(v) for v in np.atleast_1d(ret)]
    if len(vals) < 4:
        raise RuntimeError(
            f"{SEQ_FILE} returned {vals}; expected [period, spacing, "
            "ref_trig, sig_trig]. Restart the pulse streamer server if the "
            "file was edited.")
    timing = {
        "period_ns": vals[0],
        "spacing_ns": vals[1],
        "ref_trig_ns": vals[2],
        "sig_trig_ns": vals[3],
    }
    if timing["spacing_ns"] != plan["spacing_ns"]:
        raise RuntimeError(
            f"{SEQ_FILE} is playing a trigger spacing of "
            f"{timing['spacing_ns']} ns but the routine planned "
            f"{plan['spacing_ns']} ns. Restart the pulse streamer server if "
            "the file was edited.")
    return timing


def _chunk_reps(timing, n_samp, num_reps):
    by_time = max(1, int(CHUNK_TARGET_S / (timing["period_ns"] * 1e-9)))
    by_buffer = max(1, MAX_CHUNK_SAMPLES // (2 * n_samp))
    return int(min(num_reps, by_time, by_buffer))


def _print_plan(plan, timing, reps_per_chunk):
    ms = 1e-6
    src = (f" (1 mains cycle at {plan['mains_hz']:.0f} Hz)"
           if plan["line_cycle_window"] else "")
    dt_ms = 1e3 / plan["srate"]
    print(f"Window: {plan['n_win'] * dt_ms:.3f} ms averaged{src}, after a "
          f"{plan['n_skip'] * dt_ms:.3f} ms skip")
    print(f"Timing: burst {plan['burst_ns'] * ms:.3f} ms, trigger spacing "
          f"{timing['spacing_ns'] * ms:.3f} ms, period "
          f"{timing['period_ns'] * ms:.3f} ms")
    print(f"Digitize: {plan['srate']} S/s, {plan['n_samp']} samples per "
          f"burst; {reps_per_chunk} reps ({2 * reps_per_chunk} bursts) per arm")


def _measure_dark(dig, srate, vrange, duration_s=DARK_S):
    """(mean, per-sample std) of the PD in raw volts, free-running, at the
    sweep's range and rate. Measures whatever the PD sees right now."""
    dig.connect()
    n = max(1_000, int(float(duration_s) * int(srate)))
    # PDDaqDigitizer has no public free-running read, so call the server
    volts, _rel = dig._daq.digitize_burst(n, int(srate), 0.0, float(vrange),
                                          30.0)
    v = np.asarray(volts, dtype=float)
    if v.size < 10:
        raise RuntimeError("background measurement returned no data")
    return float(v.mean()), float(v.std(ddof=1))


def _background(dig, plan, vrange, pd_offset_v):
    """(offset_v, dark_std_v, source).

    Unless pd_offset_v is given, measures the PD with the laser off. Call it
    after tb.reset_cfm() and before anything is streamed, while the laser is
    still off.
    """
    if pd_offset_v is not None:
        print(f"Background: {float(pd_offset_v):.6g} V (given)")
        return float(pd_offset_v), float("nan"), "given"
    time.sleep(DARK_SETTLE_S)
    mean, std = _measure_dark(dig, plan["srate"], vrange)
    print(f"Background: {mean:.6g} V, measured with the laser off "
          f"({std * 1e3:.3f} mV rms per sample)")
    return mean, std, "auto_dark"


def _check_light(ref_v, dark_std_v):
    """Say so if REF is not clearly above the laser-off level."""
    if not np.isfinite(dark_std_v):
        return
    tol = 3.0 * dark_std_v
    if ref_v < -tol:
        print(f"note: REF is {-ref_v * 1e3:.3f} mV BELOW the laser-off "
              "level, so pd_sign is probably backwards for your amp: flip "
              "it.")
    elif ref_v < tol:
        print(f"note: REF is within {tol * 1e3:.3f} mV of the laser-off "
              "level, i.e. hardly any light reaches the PD. Expected if the "
              "collection path is blocked: read sig - ref then, not sig/ref. "
              "Otherwise the laser was probably not off at the start: pass "
              "pd_offset_v.")


# ---------------------------------------------------------------------------
# acquisition
# ---------------------------------------------------------------------------
def _as_bursts(traces, n_trig, n_samp):
    """read_traces() output -> (n_trig, n_samp), or None if short."""
    if traces is None:
        return None
    arr = np.asarray(traces, dtype=float).ravel()
    if arr.size < n_trig * n_samp:
        return None
    return arr[: n_trig * n_samp].reshape(n_trig, n_samp)


def _check_burst_starts(rel, n_trig, n_samp, timing):
    """None if the bursts started where the sequence put the edges, else why.

    Burst k starts `spacing` after burst k-1 when k is odd (REF -> SIG) and
    `period - spacing` after it when k is even (SIG -> next REF). A gap of
    about twice that means a missed edge; a short one means an extra edge
    (ringing on the gate line) started a burst. Either way the REF/SIG
    assignment of everything after it is wrong.
    """
    global _rel_note_shown
    rel = np.asarray(rel, dtype=float).ravel()
    usable = rel.size == n_trig * n_samp and n_trig >= 2
    if usable:
        gaps_ns = np.diff(rel[::n_samp]) * 1e9
        usable = bool(np.all(np.isfinite(gaps_ns)) and np.all(gaps_ns > 0))
    if not usable:
        if not _rel_note_shown:
            print("    note: no usable per-sample timestamps, so burst start "
                  "times are not being checked")
            _rel_note_shown = True
        return None

    want = np.where(np.arange(gaps_ns.size) % 2 == 0,
                    timing["spacing_ns"],
                    timing["period_ns"] - timing["spacing_ns"])
    bad = np.flatnonzero(np.abs(gaps_ns - want) > EDGE_TOL_NS)
    if bad.size:
        k = int(bad[0])
        return (f"bursts {k} and {k + 1} started {gaps_ns[k] / 1e6:.3f} ms "
                f"apart, expected {want[k] / 1e6:.3f} ms (missed or extra "
                "edge)")
    return None


def acquire_point(dig, pulsegen, plan, timing, num_reps, reps_per_chunk,
                  i0, i1, verify_triggers=True):
    """Average the REF and SIG bursts over num_reps periods.

    Returns (avg, per_rep, reps_used, chunks_failed):
      avg      (2, n_samp) rep-averaged bursts; row 0 REF, row 1 SIG
      per_rep  (reps_used, 2) window mean of every REF and SIG burst
    avg and per_rep are None if no chunk succeeded.
    """
    n_samp = plan["n_samp"]
    period_s = timing["period_ns"] * 1e-9
    acc = np.zeros((2, n_samp))
    per_rep = []
    done = failed = 0
    while done < num_reps:
        n = int(min(reps_per_chunk, num_reps - done))
        n_trig = 2 * n
        # One chunk of sequence plus the transfer, with room to spare
        dig.timeout_s = 1.5 * n * period_s + 5.0
        dig.arm(num_triggers=n_trig, samples_per_trigger=n_samp)
        # EXACTLY n periods, no spares: a missed edge then comes back as a
        # short capture instead of a later period's edge making up the
        # count with REF and SIG swapped
        pulsegen.stream_start(n)
        bursts = _as_bursts(dig.read_traces(), n_trig, n_samp)

        if bursts is None:
            problem = "short capture (an edge was missed)"
        elif verify_triggers:
            problem = _check_burst_starts(dig.last_rel, n_trig, n_samp, timing)
        else:
            problem = None
        if problem:
            dig.abort()
            failed += 1
            print(f"    {problem} at rep {done}/{num_reps}; chunk discarded")
            if failed >= MAX_FAILED_CHUNKS:
                if bursts is not None:
                    print("    every chunk had a full count but odd burst "
                          "start times. If the gate line is clean (scope "
                          "it), the DAQ's timestamps may not be reliable on "
                          "this firmware: rerun with verify_triggers=False.")
                break
            continue

        b = bursts.reshape(n, 2, n_samp)
        acc += b.sum(axis=0)
        per_rep.append(b[:, :, i0:i1].mean(axis=2))
        done += n

    if done == 0:
        return None, None, 0, failed
    return acc / done, np.concatenate(per_rep, axis=0), done, failed


def _point_stats(per_rep):
    """Means, per-rep scatter and standard errors from (reps, 2) means."""
    ref_k, sig_k = per_rep[:, 0], per_rep[:, 1]
    n = per_rep.shape[0]
    ddof = 1 if n > 1 else 0
    ref, sig = float(ref_k.mean()), float(sig_k.mean())
    # Per-rep ratios keep the REF/SIG correlation (laser noise common to
    # both windows cancels), which propagating two separate stds would not
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_k = sig_k / ref_k
    norm_sem = (float(np.std(ratio_k, ddof=ddof) / np.sqrt(n))
                if np.all(np.isfinite(ratio_k)) else float("nan"))
    return {
        "ref": ref,
        "sig": sig,
        "ref_std": float(ref_k.std(ddof=ddof)),
        "sig_std": float(sig_k.std(ddof=ddof)),
        "diff": sig - ref,
        "diff_sem": float((sig_k - ref_k).std(ddof=ddof) / np.sqrt(n)),
        "norm": sig / ref if ref != 0 else float("nan"),
        "norm_sem": norm_sem,
    }


def _nanmean0(a):
    """nanmean over axis 0 that stays quiet about all-NaN columns."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(a, axis=0)


# ---------------------------------------------------------------------------
# calibration -- RUN THIS FIRST
# ---------------------------------------------------------------------------
def check_readout_windows(
    freq_ghz,
    num_reps=200,
    uwave_ind=0,
    *,
    uwave_power_dbm=7,
    laser_power=None,
    rf_on=True,
    pd_offset_v=None,
    pd_sign=1.0,
    vrange=1.0,
    window_ns=None,
    skip_ns=DEFAULT_SKIP_NS,
    mains_hz=60.0,
    srate=DEFAULT_SRATE,
    verify_triggers=True,
    do_plot=True,
):
    """Capture at one frequency and plot the rep-averaged REF and SIG bursts,
    and SIG - REF, against time from the edge, skip and window shaded.

    On resonance with light you want two flat traces with SIG below REF.
    With the collection path blocked, look at SIG - REF: it does not depend on
    pd_offset_v, and its shape tells a switching transient (a spike that dies
    away inside the skip) from a steady offset (flat from the first sample).
    Set skip_ns just past whatever transient you see.

    rf_on=False leaves the sig gen's RF off while the sequence still toggles
    the MW gate line, separating coupling from the gate signal itself from
    coupling from the microwaves.

    The background is measured automatically, as in main().
    """
    tb.reset_cfm()
    kpl.init_kplotlib()
    if float(vrange) <= 0:
        raise ValueError("digitize mode has no autorange; give vrange > 0")
    plan = _plan(uwave_ind, laser_power, window_ns, skip_ns, mains_hz, srate)
    i0, i1 = plan["n_skip"], plan["n_samp"]

    pulsegen = tb.get_server_pulse_streamer()
    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    dig = get_pd_digitizer(srate=plan["srate"], vrange=float(vrange),
                           pd_sign=float(pd_sign), offset_v=0.0,
                           aperture_us=0.0, timeout_s=30.0)
    # Laser still off here: nothing has been streamed since reset_cfm()
    offset, dark_std, offset_src = _background(dig, plan, vrange, pd_offset_v)
    dig.offset_v = offset
    saved = (dig.want_rel, dig.timeout_s)
    dig.want_rel = bool(verify_triggers)

    try:
        timing = _load_sequence(pulsegen, plan)
        reps_per_chunk = _chunk_reps(timing, plan["n_samp"], int(num_reps))
        _print_plan(plan, timing, reps_per_chunk)

        if uwave_power_dbm is not None:
            sig_gen.set_amp(float(uwave_power_dbm))
        sig_gen.set_freq(float(freq_ghz))
        if rf_on:
            sig_gen.uwave_on()
        else:
            sig_gen.uwave_off()
            print("RF output OFF: the MW gate line still toggles")
        time.sleep(FREQ_SETTLE_S)

        avg, per_rep, used, failed = acquire_point(
            dig, pulsegen, plan, timing, int(num_reps), reps_per_chunk,
            i0, i1, verify_triggers)
    finally:
        try:
            dig.abort()
        except Exception:
            pass
        dig.want_rel, dig.timeout_s = saved
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        tb.reset_cfm()

    if avg is None:
        print(f"No data captured ({failed} chunk(s) failed). If every chunk "
              "came back short, check that do_pd_gate reaches EXT TRIG IN.")
        return None

    st = _point_stats(per_rep)
    _check_light(st["ref"], dark_std)
    d = avg[1] - avg[0]
    n_early = max(1, (i1 - i0) // 10)
    n_late = max(1, (i1 - i0) // 2)
    dt_ms = 1e3 / plan["srate"]

    print(f"\n  reps averaged : {used} ({failed} chunk(s) discarded)")
    print(f"  REF           : {st['ref']:.6g} V  (per-rep std "
          f"{st['ref_std'] * 1e6:.1f} uV)")
    print(f"  SIG           : {st['sig']:.6g} V  (per-rep std "
          f"{st['sig_std'] * 1e6:.1f} uV)")
    print(f"  SIG - REF     : {st['diff'] * 1e6:+.2f} +/- "
          f"{st['diff_sem'] * 1e6:.2f} uV over the window")
    print(f"    in the skip : {d[:i0].mean() * 1e6:+.2f} uV" if i0 else
          "    (no skip)")
    print(f"    first {n_early * dt_ms:.3f} ms of window: "
          f"{d[i0:i0 + n_early].mean() * 1e6:+.2f} uV; last "
          f"{n_late * dt_ms:.3f} ms: {d[i1 - n_late:i1].mean() * 1e6:+.2f} uV")
    if st["ref"] != 0:
        print(f"  sig/ref       : {st['norm']:.6f} +/- {st['norm_sem']:.6f} "
              f"(contrast {(1 - st['norm']) * 100:+.3f} %)")

    if do_plot:
        t_ms = np.arange(plan["n_samp"]) * dt_ms
        fig, (ax0, ax1) = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
        ax0.plot(t_ms, avg[0] * 1e3, lw=1, label="REF (MW off)")
        ax0.plot(t_ms, avg[1] * 1e3, lw=1, label="SIG (MW on)")
        ax0.set_ylabel("photodiode (mV)")
        ax1.plot(t_ms, d * 1e6, lw=1, color="k")
        ax1.axhline(0.0, color="gray", lw=0.7, ls="--")
        ax1.set_ylabel("SIG - REF (uV)")
        ax1.set_xlabel("time after trigger edge (ms)")
        for ax in (ax0, ax1):
            if i0:
                ax.axvspan(0, i0 * dt_ms, color="gray", alpha=0.12,
                           label="skip" if ax is ax0 else None)
            ax.axvspan(i0 * dt_ms, i1 * dt_ms, color="tab:green", alpha=0.08,
                       label="averaging window" if ax is ax0 else None)
        ax0.legend(fontsize=8)
        title = f"{freq_ghz:.4f} GHz, {used} reps"
        if not rf_on:
            title += ", RF OFF"
        if st["ref"] != 0:
            title += f", contrast {(1 - st['norm']) * 100:.3f} %"
        ax0.set_title(title)
        plt.tight_layout()
        plt.show(block=True)

    return {"avg": avg, "per_rep": per_rep, "plan": plan, "timing": timing,
            **st}


# ---------------------------------------------------------------------------
# main sweep
# ---------------------------------------------------------------------------
def main(
    nv_sig,
    freq_center_ghz,
    freq_span_mhz,
    num_steps,
    num_reps,              # periods per point per run; 1 period = REF + SIG
    num_runs,
    uwave_ind,
    *,                     # everything below is keyword-only
    uwave_power_dbm=7,     # None = the sig gen's power from the config
    laser_power=None,      # analog-modulated laser only; None = digital
    pd_offset_v=None,      # None = measured with the laser off at start
    pd_sign=1.0,           # -1 for an inverting PD amp
    vrange=10.0,            # 0.1 | 1 | 10 | 100 | 1000 V; NO autorange
    window_ns=None,        # averaged span per window; None = 1 mains cycle
    skip_ns=DEFAULT_SKIP_NS,  # recorded but not averaged, after each edge
    mains_hz=60.0,         # only used for the default window
    optimize_between_runs=False,
    shuffle=True,
    do_plot=True,
    do_fit=False,
    srate=DEFAULT_SRATE,   # digitizer samples/s, 1e3 .. 1e6
    verify_triggers=True,  # check burst start times (sends timestamps too)
    save_bursts=True,      # keep averaged traces for rewindow()
):
    """CW-ODMR sweep. num_reps is periods per (run, frequency).

    For the timing of confocal_resonance_pd.py (NPLC 0.6, settle 0) pass
    window_ns=10_000_000, skip_ns=0.
    """
    tb.reset_cfm()
    kpl.init_kplotlib()

    if int(num_reps) < 1:
        raise ValueError("num_reps must be >= 1")
    if float(vrange) <= 0:
        raise ValueError("digitize mode has no autorange; give vrange > 0")
    plan = _plan(uwave_ind, laser_power, window_ns, skip_ns, mains_hz, srate)
    n_samp, i0, i1 = plan["n_samp"], plan["n_skip"], plan["n_samp"]

    pulsegen = tb.get_server_pulse_streamer()
    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    if uwave_power_dbm is None:
        uwave_power_dbm = tb.get_virtual_sig_gen_dict(
            int(uwave_ind)).get("uwave_power", None)

    dig = get_pd_digitizer(srate=plan["srate"], vrange=float(vrange),
                           pd_sign=float(pd_sign), offset_v=0.0,
                           aperture_us=0.0, timeout_s=30.0)
    # Laser still off here: nothing has been streamed since reset_cfm()
    offset, dark_std, offset_src = _background(dig, plan, vrange, pd_offset_v)
    dig.offset_v = offset

    # First load up front so a bad argument fails before anything is on
    timing = _load_sequence(pulsegen, plan)
    reps_per_chunk = _chunk_reps(timing, n_samp, int(num_reps))
    _print_plan(plan, timing, reps_per_chunk)
    est_s = num_runs * num_steps * num_reps * timing["period_ns"] * 1e-9
    print(f"Estimated acquisition time: {est_s / 60:.1f} min (excl. overhead)")

    span_ghz = freq_span_mhz * 1e-3
    freqs_ghz = np.linspace(freq_center_ghz - span_ghz / 2,
                            freq_center_ghz + span_ghz / 2, num_steps)

    shape = (num_runs, num_steps)
    arrays = {k: np.full(shape, np.nan) for k in (
        "ref", "sig", "ref_std", "sig_std", "diff_sem", "norm_sem")}
    reps_used = np.zeros(shape, dtype=int)
    chunks_failed = np.zeros(shape, dtype=int)
    freq_order = np.tile(np.arange(num_steps), (num_runs, 1))
    bursts = (np.full((num_runs, num_steps, 2, n_samp), np.nan)
              if save_bursts else None)

    timestamp = dm.get_time_stamp()
    file_path = dm.get_file_path(__file__, timestamp,
                                 getattr(nv_sig, "name", "nv"))

    fig = ax = ax_raw = line_norm = line_ref = line_sig = None
    if do_plot:
        # Raw REF and SIG on the left, SIG/REF on the right. ax stays the
        # normalized panel, which is where the fit is drawn.
        fig_w, fig_h = plt.rcParams["figure.figsize"]
        fig, (ax_raw, ax) = plt.subplots(1, 2, figsize=(2 * fig_w, fig_h))
        fig.suptitle("Confocal ESR")
        ax_raw.set_xlabel("Frequency (GHz)")
        ax_raw.set_ylabel("Photodiode (V)")
        (line_ref,) = ax_raw.plot([], [], "o-", label="REF (MW off)")
        (line_sig,) = ax_raw.plot([], [], "o-", label="SIG (MW on)")
        ax_raw.legend()
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("Normalized signal")
        (line_norm,) = ax.plot([], [], "o-")

    save_args = dict(
        file_path=file_path, timestamp=timestamp, nv_sig=nv_sig,
        freqs_ghz=freqs_ghz, num_reps=num_reps, num_runs=num_runs,
        uwave_ind=uwave_ind, uwave_power_dbm=uwave_power_dbm,
        laser_power=laser_power, plan=plan, timing=timing, arrays=arrays,
        reps_used=reps_used, chunks_failed=chunks_failed,
        freq_order=freq_order, bursts=bursts, offset=offset,
        offset_src=offset_src, dark_std=dark_std, pd_sign=pd_sign,
        vrange=vrange,
    )

    tb.init_safe_stop()
    runs_completed = 0
    light_checked = False
    t_start = time.monotonic()
    # Restored in the finally below; the digitizer is shared with the other
    # DIG routines
    saved = (dig.want_rel, dig.timeout_s)
    dig.want_rel = bool(verify_triggers)

    # Everything below is inside try/finally so a mid-sweep exception still
    # leaves the hardware safe, and what was collected is still saved.
    try:
        for run_ind in range(num_runs):
            if tb.safe_stop():
                break
            print(f"Run {run_ind + 1}/{num_runs}")

            # Before each run, so every run (the first too) starts on the NV
            if optimize_between_runs:
                targeting.compensate_for_drift(nv_sig)
            # Reload every run: drift compensation loads its own sequence
            if _load_sequence(pulsegen, plan) != timing:
                raise RuntimeError("sequence timing changed between runs")

            if uwave_power_dbm is not None:
                sig_gen.set_amp(float(uwave_power_dbm))
            sig_gen.set_freq(float(freq_center_ghz))
            sig_gen.uwave_on()

            order = np.arange(num_steps)
            if shuffle:
                np.random.shuffle(order)
            freq_order[run_ind] = order

            for step_ind in order:
                if tb.safe_stop():
                    break
                f = float(freqs_ghz[step_ind])
                sig_gen.set_freq(f)
                time.sleep(FREQ_SETTLE_S)

                t0 = time.perf_counter()
                avg, per_rep, used, failed = acquire_point(
                    dig, pulsegen, plan, timing, int(num_reps),
                    reps_per_chunk, i0, i1, verify_triggers)
                wall = time.perf_counter() - t0
                chunks_failed[run_ind, step_ind] = failed
                if avg is None:
                    print(f"  f={f:.6f} GHz | no data ({failed} chunk(s) "
                          "failed)")
                    continue

                st = _point_stats(per_rep)
                if not light_checked:
                    light_checked = True
                    _check_light(st["ref"], dark_std)
                for key in arrays:
                    arrays[key][run_ind, step_ind] = st[key]
                reps_used[run_ind, step_ind] = used
                if bursts is not None:
                    bursts[run_ind, step_ind] = avg

                note = f", {failed} chunk(s) dropped" if failed else ""
                print(f"  f={f:.6f} GHz | ref={st['ref']:.6g} V, "
                      f"sig={st['sig']:.6g} V, sig-ref="
                      f"{st['diff'] * 1e6:+.1f} +/- {st['diff_sem'] * 1e6:.1f}"
                      f" uV, norm={st['norm']:.6f} | {wall:.2f} s, "
                      f"{used} reps{note}", flush=True)

                if do_plot:
                    # Raw REF and SIG, averaged over the runs so far
                    line_ref.set_data(freqs_ghz, _nanmean0(arrays["ref"]))
                    line_sig.set_data(freqs_ghz, _nanmean0(arrays["sig"]))
                    ax_raw.relim()
                    ax_raw.autoscale_view()

                    with np.errstate(divide="ignore", invalid="ignore"):
                        norm_live = _nanmean0(arrays["sig"] / arrays["ref"])
                    line_norm.set_data(freqs_ghz, norm_live)
                    ax.relim()
                    ax.autoscale_view()
                    plt.pause(0.01)

            runs_completed = run_ind + 1
            # Incremental save: a crash on run 9 of 10 should not cost 1-8.
            _save(runs_completed=runs_completed, **save_args)

    finally:
        try:
            dig.abort()
        except Exception:
            pass
        dig.want_rel, dig.timeout_s = saved
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        tb.reset_cfm()

    # ---- analysis ---------------------------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        norm_runs = arrays["sig"] / arrays["ref"]
    n_finite = np.sum(np.isfinite(norm_runs), axis=0)
    norm_mean = _nanmean0(norm_runs)
    if np.max(n_finite, initial=0) >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            norm_ste = (np.nanstd(norm_runs, axis=0, ddof=1)
                        / np.sqrt(np.maximum(n_finite, 1)))
    else:
        # Run-to-run STE needs >= 2 runs; fall back on the per-rep scatter
        norm_ste = _nanmean0(arrays["norm_sem"])

    if np.any(np.isfinite(norm_mean)):
        print(f"Final: norm_mean min={np.nanmin(norm_mean):.6f} "
              f"max={np.nanmax(norm_mean):.6f}, runs averaged="
              f"{runs_completed}, elapsed="
              f"{(time.monotonic() - t_start) / 60:.1f} min")
    else:
        print("Final: no valid points collected.")

    fit_result = None
    if do_fit and np.sum(np.isfinite(norm_mean)) >= 6:
        fit_result = fit_odmr(freqs_ghz, norm_mean, norm_ste)
        if fit_result is not None:
            print(f"Fit: center {fit_result['center_ghz']:.6f} GHz, "
                  f"FWHM {fit_result['fwhm_mhz']:.3f} MHz, "
                  f"contrast {fit_result['contrast'] * 100:.2f}%")
            if do_plot:
                dense = np.linspace(freqs_ghz[0], freqs_ghz[-1], 500)
                ax.plot(dense, fit_result["model"](dense), "-", lw=1.5)
                plt.pause(0.01)

    raw_data = _save(runs_completed=runs_completed, fig=fig,
                     norm_mean=norm_mean, norm_ste=norm_ste,
                     fit_result=fit_result, **save_args)
    print(f"Saved data to {file_path}")
    return raw_data


def _save(file_path, timestamp, nv_sig, freqs_ghz, num_reps, num_runs,
          uwave_ind, uwave_power_dbm, laser_power, plan, timing, arrays,
          reps_used, chunks_failed, freq_order, bursts, offset, offset_src,
          dark_std, pd_sign, vrange, runs_completed, fig=None, norm_mean=None,
          norm_ste=None, fit_result=None):
    with np.errstate(divide="ignore", invalid="ignore"):
        norm_runs = arrays["sig"] / arrays["ref"]
    if norm_mean is None:
        norm_mean = _nanmean0(norm_runs)
    if norm_ste is None:
        norm_ste = np.full(np.asarray(freqs_ghz).size, np.nan)

    raw_data = {
        "timestamp": timestamp,
        "nv_sig": nv_sig,
        "freqs_ghz": np.asarray(freqs_ghz).tolist(),
        "num_reps": int(num_reps),
        "num_runs": int(num_runs),
        "runs_completed": int(runs_completed),
        "uwave_ind": int(uwave_ind),
        "uwave_power_dbm": uwave_power_dbm,
        "laser_power": laser_power,
        "readout_type": "pd_daq6510_digitize",
        "seq_file": SEQ_FILE,
        # Same key names as the DCV routine. VOLTS, not counts.
        "sig_counts": arrays["sig"].tolist(),
        "ref_counts": arrays["ref"].tolist(),
        "sig_std_per_rep": arrays["sig_std"].tolist(),
        "ref_std_per_rep": arrays["ref_std"].tolist(),
        # sig - ref does not depend on the background
        "diff_v": (arrays["sig"] - arrays["ref"]).tolist(),
        "diff_sem_v": arrays["diff_sem"].tolist(),
        "norm_sem_per_point": arrays["norm_sem"].tolist(),
        "reps_used": reps_used.tolist(),
        "chunks_failed": chunks_failed.tolist(),
        "freq_order": freq_order.tolist(),
        "norm_mean": np.asarray(norm_mean).tolist(),
        "norm_ste": np.asarray(norm_ste).tolist(),
        "diff_mean_v": _nanmean0(arrays["sig"] - arrays["ref"]).tolist(),
        "timing": {
            **{k: int(v) for k, v in timing.items()},
            "burst_ns": int(plan["burst_ns"]),
            "rearm_gap_ns": int(REARM_GAP_NS),
        },
        "daq": {
            "mode": "digitize",
            "srate": int(plan["srate"]),
            "window_ns": int(plan["window_ns"]),
            "skip_ns": int(plan["skip_ns"]),
            "line_cycle_window": bool(plan["line_cycle_window"]),
            "mains_hz": plan["mains_hz"],
            "samples_per_burst": int(plan["n_samp"]),
            "window_idx": [int(plan["n_skip"]), int(plan["n_samp"])],
            "offset_v": float(offset),
            "offset_source": offset_src,
            "dark_std_v": float(dark_std),
            "pd_sign": float(pd_sign),
            "vrange": float(vrange),
        },
    }
    if bursts is not None:
        raw_data["bursts"] = bursts.tolist()
        raw_data["bursts-units"] = (
            "volts after offset and sign, rep-averaged, "
            "[run][freq][gate: 0=REF 1=SIG][sample]")
    if fit_result is not None:
        raw_data["fit"] = {k: v for k, v in fit_result.items()
                           if k != "model"}
    dm.save_raw_data(raw_data, file_path)
    if fig is not None:
        dm.save_figure(fig, file_path)
    return raw_data


# ---------------------------------------------------------------------------
# offline / helpers
# ---------------------------------------------------------------------------
def rewindow(raw_data, skip_ns=None, window_ns=None):
    """Re-cut the saved bursts with a different skip and/or window.

    None keeps the value the sweep used, so rewindow(raw_data) reproduces
    the saved result. Returns (freqs_ghz, norm_mean, diff_mean_v).
    """
    daq = raw_data["daq"]
    bursts = np.asarray(raw_data["bursts"], dtype=float)
    skip = daq["skip_ns"] if skip_ns is None else skip_ns
    if window_ns is not None:
        window = window_ns
    elif skip_ns is None:
        window = daq["window_ns"]
    else:
        # a new skip with the old window would run off the end; keep the
        # window ending where the burst ends
        window = (bursts.shape[-1] * 1e9 / daq["srate"]) - float(skip)
    n_skip, n_win = _window_samples(skip, window, daq["srate"])
    if n_skip + n_win > bursts.shape[-1]:
        raise ValueError(
            f"skip + window = {n_skip + n_win} samples, but the saved bursts "
            f"are {bursts.shape[-1]} samples long")
    w = bursts[..., n_skip:n_skip + n_win].mean(axis=-1)   # (run, step, gate)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = w[..., 1] / w[..., 0]
    return (np.asarray(raw_data["freqs_ghz"]), _nanmean0(norm),
            _nanmean0(w[..., 1] - w[..., 0]))


def measure_pd_background(duration_s=1.0, srate=DEFAULT_SRATE, vrange=1.0):
    """Measure a PD background by hand. Returns (mean_v, std_v), raw volts.

    Not needed for a sweep: main() and check_readout_windows() measure the
    laser-off background themselves. Use this when you also want to
    subtract laser scatter and non-NV fluorescence: park off the NV with the
    laser on, call this, and pass the mean as pd_offset_v.
    """
    dig = get_pd_digitizer(srate=int(srate), vrange=float(vrange),
                           aperture_us=0.0)
    mean, std = _measure_dark(dig, srate, vrange, duration_s)
    print(f"PD background (digitize, {vrange} V range): {mean:.6g} V "
          f"(std {std:.3g} V)")
    return mean, std


def _triple_lorentzian(f_ghz, baseline, contrast, center_ghz, fwhm_ghz):
    """Three equal-weight Lorentzians at the 14N hyperfine positions."""
    split = N14_SPLITTING_MHZ * 1e-3
    hwhm = fwhm_ghz / 2.0
    out = np.zeros_like(np.asarray(f_ghz, dtype=float))
    for offset in (-split, 0.0, split):
        out = out + 1.0 / (1.0 + ((f_ghz - (center_ghz + offset)) / hwhm) ** 2)
    return baseline * (1.0 - contrast * out / 3.0)


def fit_odmr(freqs_ghz, norm_mean, norm_ste=None):
    """Fit a 14N hyperfine triplet. Returns a dict, or None if the fit fails."""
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


if __name__ == "__main__":
    # Re-plot a saved sweep: put its file stem here.
    file_stem = None
    if file_stem:
        kpl.init_kplotlib()
        data = dm.get_raw_data(file_stem=file_stem, load_npz=True)
        freqs = np.asarray(data["freqs_ghz"])
        fig, ax = plt.subplots()
        ax.errorbar(freqs, data["norm_mean"], yerr=data["norm_ste"], fmt="o-")
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("Normalized signal")
        ax.set_title("Confocal ESR")
        kpl.show(block=True)