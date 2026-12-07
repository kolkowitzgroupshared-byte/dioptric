# # -*- coding: utf-8 -*-
# """
# Measure NV spin contrast and readout SNR with an ANALOG photodiode read by
# a Keithley DAQ6510 in DIGITIZE mode (1 MS/s, 1 us aperture).

# PD/DAQ counterpart of the APD+tagger contrast/SNR measurement. Runs
# `spin_contrast_simple_pd.py` (MW-OFF reference half, MW-ON signal half) and
# reports, for one fixed readout duration:

#     contrast    = (ref - sig) / (ref - dark)
#     snr_per_rep = mean(ref_r - sig_r) / std(ref_r - sig_r)
#     snr_total   = snr_per_rep * sqrt(num_reps_total)

# with a run-to-run error bar on both.

# THREE THINGS DIFFER FROM THE APD VERSION
# ----------------------------------------
# 1.  SNR IS MEASURED, NOT ASSUMED.  (ref-sig)/sqrt(ref+sig) is the Poisson
#     shot-noise expression for photon COUNTS.  A photodiode gives volts and
#     at these levels is amplifier/Johnson-noise limited, so sqrt(ref+sig) is
#     not a noise estimate -- it is not even dimensionally meaningful.  The
#     empirical per-repetition scatter is used instead, which is the correct
#     definition under any noise mechanism.

#     (Comparing numbers with the APD routine: its docstring says
#     /sqrt(total_reps) but the code omits it, so it reports whole-dataset
#     SNR.  That is `snr_total` below, not `snr_per_rep`.)

# 2.  DARK LEVEL ONLY ENTERS THE CONTRAST.  The PD offset is common to both
#     windows within a repetition, so it cancels exactly in (ref - sig) and
#     must NOT be subtracted before computing SNR -- doing so only injects
#     the baseline window's noise.  It is subtracted in the contrast
#     denominator, where the quantity has to be photocurrent above dark.

# 3.  ACQUISITION IS CHUNKED INTO ARMS.  The pulse streamer clock and the
#     DAQ's ADC clock are independent.  A few ppm of relative drift slips the
#     reshape by a full 1 us sample in a fraction of a second, smearing both
#     windows.  Each arm is held to `max_capture_s`, read out, and the DAQ
#     re-armed on a later trigger edge.  Per-ARM re-arming is fine; it is
#     per-REPETITION re-arming at a ~30 us period that the trigger model
#     cannot do.

# READOUT ALIGNMENT MATTERS MORE THAN IT LOOKS
# --------------------------------------------
# Only samples lying entirely inside the readout window are used -- a 1 us
# sample straddling a pulse edge mixes in dark level and biases the result.
# So if the readout starts mid-sample, the first partial sample is thrown
# away, and with green spin readout that first microsecond is where nearly
# all the contrast lives.  With a default config (front=250, pol=4000,
# gap=3000, uwave=100) the readout starts at 10350 ns, 350 ns into a sample,
# which costs ~20% of the contrast and makes a 1 us readout unusable
# entirely.  `align_ns="auto"` pads the front so the readout starts on an
# exact sample boundary.  Leave it on auto unless you have a reason not to.

# @author: chemistatcode
# """

# import traceback

# import matplotlib.pyplot as plt
# import numpy as np

# import majorroutines.targeting as targeting
# import utils.kplotlib as kpl
# import utils.tool_belt as tb
# from utils import common
# from utils import data_manager as dm
# from utils.constants import VirtualLaserKey

# SEQ_NAME = "spin_contrast_simple_pd.py"

# SAMPLE_NS = 1000        # 1 us at 1 MS/s
# MIN_END_PAD_NS = 4000   # must match the sequence file

# # ======================================================================
# # DAQ ADAPTER -- utils.pd_daq_counter.PDDaqDigitizer
# #
# # NOT tb.get_server_counter(): that is the Swabian tagger, which cannot
# # digitize. The DAQ6510 is reached through the triggered_KEIT_daq6510
# # LabRAD server, wrapped by PDDaqDigitizer.
# #
# # Armed with num_triggers=1, so the server's trigger model is
# #     WAIT(EXT) -> MDIG(N samples) -> BRANCH(count=1)
# # i.e. ONE edge, then N contiguous samples on the instrument's own clock.
# # That is what this routine's analysis assumes: the sequence emits an edge
# # every period, the first one starts the capture, and the rest are ignored
# # because the model has already left WAIT.
# #
# # Per-repetition triggering (num_triggers=num_reps) is the other mode the
# # server supports and would remove the clock-drift problem entirely, but
# # the model has to get back to WAIT between bursts, and at a ~40 us period
# # there is no slack for that. If you want to try it, the failure is loud
# # rather than silent -- read_traces() returns None on a short capture.
# # ======================================================================


# def get_digitizer(vrange=1.0, srate=1_000_000, aperture_us=0.0,
#                   offset_v=0.0, pd_sign=1.0, timeout_s=60.0, edge="RIS"):
#     """Configure the shared PDDaqDigitizer singleton.

#     offset_v and pd_sign default to raw volts so this routine's own sign
#     detection and in-period dark window see unmodified data. If you have
#     already characterised them with measure_offset(), passing them here is
#     fine too -- the sign detection will simply find +1 and agree.
#     """
#     from utils.pd_daq_counter import get_pd_digitizer

#     return get_pd_digitizer(
#         srate=int(srate),
#         aperture_us=float(aperture_us),
#         vrange=float(vrange),
#         edge=str(edge),
#         timeout_s=float(timeout_s),
#         offset_v=float(offset_v),
#         pd_sign=float(pd_sign),
#     )


# def check_bandwidth(readout_ns, vrange=1.0, srate=1_000_000, digitizer=None):
#     """Measure the PD + transimpedance amp rise time and compare it to the
#     readout window. RUN THIS BEFORE TRUSTING ANY CONTRAST NUMBER.

#     The DAQ will happily hand you 1 us samples of a signal the amplifier has
#     already smeared over 100 us, and nothing downstream can undo that. A
#     high-gain TIA built for NV photoluminescence is often 1-10 kHz, which
#     would make a 3 us readout window meaningless -- the contrast would be
#     smeared across the whole period and read close to zero for a reason
#     that has nothing to do with the spin.

#     Chop the laser with the pulse streamer at a few kHz first; this needs
#     no sequence of its own.
#     """
#     dig = digitizer or get_digitizer(vrange=vrange, srate=srate)
#     t_us, volts, rise_us = dig.measure_step_response()
#     if rise_us is None:
#         print("No clean edge found -- is the laser actually being chopped?")
#         return t_us, volts, None

#     read_us = readout_ns / 1000.0
#     verdict = (
#         f"rise time {rise_us:.2f} us vs readout window {read_us:.2f} us -- "
#     )
#     if rise_us > read_us:
#         verdict += (
#             "THE AMPLIFIER IS SLOWER THAN THE WINDOW. The readout is being "
#             "averaged with whatever came before it, so the contrast you "
#             "measure will be far below the true value. Lengthen the readout "
#             "and the dark gaps, or use a faster transimpedance stage."
#         )
#     elif rise_us > 0.3 * read_us:
#         verdict += ("marginal; the first part of the window is still "
#                     "settling. Expect some contrast loss.")
#     else:
#         verdict += "fine, the window is well within the amplifier's response."
#     print(verdict)
#     return t_us, volts, rise_us


# def daq_arm(digitizer, num_samples):
#     """Arm for ONE trigger edge and a burst of num_samples at 1 MS/s.

#     Returns only once the trigger model is verifiably out of IDLE, so the
#     caller may start the pulse streamer immediately afterwards.
#     """
#     digitizer.arm(num_triggers=1, samples_per_trigger=int(num_samples))


# def daq_read(digitizer, num_samples):
#     """Collect the burst. Returns None on a short or malformed capture."""
#     traces = digitizer.read_traces()
#     if traces is None:
#         return None
#     flat = np.asarray(traces, dtype=float).ravel()
#     if flat.size < int(num_samples):
#         print(f"DAQ returned {flat.size}/{num_samples} samples")
#         return None
#     return flat[: int(num_samples)]


# # ======================================================================
# # TIMING -- local copy of the sequence file's arithmetic, deliberately.
# # main() cross-checks it against the sequence's own return values so a
# # change on one side that is not mirrored on the other fails loudly here
# # instead of silently mis-placing a readout window.
# # ======================================================================


# def plan_timing(pol_ns, readout_ns, uwave_ns, gap_ns, tail_ns,
#                 uwave_delay_ns, laser_delay_ns, align_ns=0):
#     pol_ns, readout_ns = int(pol_ns), int(readout_ns)
#     uwave_ns, gap_ns, tail_ns = int(uwave_ns), int(gap_ns), int(tail_ns)

#     front = max(int(uwave_delay_ns), int(laser_delay_ns)) + int(align_ns)
#     exp_ns = pol_ns + gap_ns + uwave_ns + gap_ns + readout_ns + tail_ns
#     exp_pad = (-exp_ns) % SAMPLE_NS
#     tail_ns += exp_pad
#     exp_ns += exp_pad
#     core = front + 2 * exp_ns
#     end_pad = MIN_END_PAD_NS + (-(core + MIN_END_PAD_NS)) % SAMPLE_NS
#     period_ns = core + end_pad

#     ref_readout_ns = front + pol_ns + gap_ns + uwave_ns + gap_ns
#     sig_readout_ns = ref_readout_ns + exp_ns

#     return {
#         "front_ns": front,
#         "exp_ns": exp_ns,
#         "period_ns": period_ns,
#         "samples_per_period": period_ns // SAMPLE_NS,
#         "pol_ns": pol_ns,
#         "readout_ns": readout_ns,
#         "uwave_ns": uwave_ns,
#         "gap_ns": gap_ns,
#         "tail_ns": tail_ns,
#         "laser_pulses": [
#             (front, front + pol_ns),
#             (ref_readout_ns, ref_readout_ns + readout_ns),
#             (front + exp_ns, front + exp_ns + pol_ns),
#             (sig_readout_ns, sig_readout_ns + readout_ns),
#         ],
#         "ref_readout_ns": ref_readout_ns,
#         "sig_readout_ns": sig_readout_ns,
#         "base_start_ns": core + 1000,
#         "base_end_ns": period_ns - 1000,
#     }


# def resolve_align_ns(pol_ns, uwave_ns, gap_ns, uwave_delay_ns,
#                      laser_delay_ns, align_ns="auto"):
#     """Front padding that puts ref_readout_ns on an exact sample boundary.

#     sig_readout is ref_readout + exp_ns and exp_ns is already a whole number
#     of samples, so aligning the reference aligns the signal too.
#     """
#     if align_ns != "auto":
#         return int(align_ns)
#     front = max(int(uwave_delay_ns), int(laser_delay_ns))
#     ref = front + int(pol_ns) + int(gap_ns) + int(uwave_ns) + int(gap_ns)
#     return int((-ref) % SAMPLE_NS)


# def get_delays(uwave_ind, readout_vkey):
#     config = common.get_config_dict()
#     vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))
#     sig_gen_name = vsg["physical_name"]
#     uwave_delay = int(
#         config["Microwaves"]["PhysicalSigGens"][sig_gen_name]["delay"])
#     laser_name = tb.get_physical_laser_name(readout_vkey)
#     laser_delay = int(config["Optics"]["PhysicalLasers"][laser_name]["delay"])
#     return uwave_delay, laser_delay


# # ======================================================================
# # ANALYSIS -- pure numpy, no hardware. Unit-testable offline.
# # ======================================================================


# def build_template(plan):
#     """Laser duty cycle in each 1 us sample over one period, 0..1.

#     This is what the recorded period is correlated against to find where
#     the period actually starts in the capture.
#     """
#     spp = plan["samples_per_period"]
#     tmpl = np.zeros(spp, dtype=float)
#     for a, b in plan["laser_pulses"]:
#         i0, i1 = a // SAMPLE_NS, min((b - 1) // SAMPLE_NS, spp - 1)
#         for i in range(i0, i1 + 1):
#             s0, s1 = i * SAMPLE_NS, (i + 1) * SAMPLE_NS
#             tmpl[i] += max(0, min(s1, b) - max(s0, a)) / SAMPLE_NS
#     return np.clip(tmpl, 0.0, 1.0)


# def find_phase(period_trace, template):
#     """Circular shift k such that np.roll(period_trace, -k) matches template.

#     Valid because the period is a whole number of samples: every period in
#     the capture is rotated by the SAME unknown k, so the fold can be done at
#     arbitrary phase and de-rotated afterwards.
#     """
#     x = np.asarray(period_trace, dtype=float)
#     x = x - x.mean()
#     t = np.asarray(template, dtype=float)
#     t = t - t.mean()
#     scores = np.array([np.dot(np.roll(x, -k), t) for k in range(x.size)])
#     return int(np.argmax(scores)), scores


# def detect_sign(flat, plan, template):
#     """+1 if laser-on reads above dark, -1 if the front end inverts.

#     Sign has to be settled BEFORE the phase, not after: on an inverted trace
#     the phase search happily locks onto the shift that puts the dark gaps
#     under the template's laser pulses, and both windows are then read out of
#     the wrong part of the period.

#     Matched-filter test, which needs no phase: correlation is linear in the
#     trace, so the score array for -1 is exactly the negative of the score
#     array for +1.  Whichever sign gives the larger PEAK correlation is the
#     one whose light lines up with the template.
#     """
#     periods = fold(flat, plan["samples_per_period"])
#     _, scores = find_phase(periods.mean(axis=0), template)
#     return 1 if scores.max() >= -scores.min() else -1


# def fold(flat, spp, drop_first=1):
#     """Reshape a flat capture into (num_periods, spp), dropping edges."""
#     flat = np.asarray(flat, dtype=float).ravel()
#     n_full = flat.size // spp
#     if n_full <= drop_first + 1:
#         raise ValueError(
#             f"capture holds only {n_full} full periods of {spp} samples")
#     periods = flat[: n_full * spp].reshape(n_full, spp)
#     return periods[drop_first:-1]  # first = trigger/AOM transient, last = partial


# def verify_alignment(period_trace, plan, margin=3.0):
#     """Confirm the polarization window really is brighter than the dark gap.

#     Cheap catch for a sign or phase determination that went wrong for a
#     reason the matched filter did not anticipate -- much better to stop here
#     than to report a contrast read out of the wrong samples.
#     """
#     a, b = plan["laser_pulses"][0]
#     p0, p1 = int(np.ceil(a / SAMPLE_NS)), int(np.floor(b / SAMPLE_NS))
#     b0 = int(np.ceil(plan["base_start_ns"] / SAMPLE_NS))
#     b1 = int(np.floor(plan["base_end_ns"] / SAMPLE_NS))
#     if p1 <= p0 or b1 <= b0:
#         return True, 0.0
#     light = period_trace[p0:p1].mean()
#     dark = period_trace[b0:b1].mean()
#     spread = np.std(period_trace[b0:b1]) + 1e-12
#     return (light - dark) > margin * spread, float(light - dark)


# def phase_drift_check(periods, template, tol=0):
#     """Phase of the first vs last third of an arm.  Any difference means the
#     two clocks slipped a full sample mid-arm and the arm is smeared."""
#     n = periods.shape[0]
#     if n < 6:
#         return True
#     third = n // 3
#     k0, _ = find_phase(periods[:third].mean(axis=0), template)
#     k1, _ = find_phase(periods[-third:].mean(axis=0), template)
#     spp = template.size
#     slip = min((k1 - k0) % spp, (k0 - k1) % spp)
#     return slip <= tol


# def window_slice(start_ns, len_ns, spp):
#     """Samples lying ENTIRELY inside [start_ns, start_ns+len_ns).

#     A 1 us sample straddling a pulse edge is part dark, so including it
#     biases the level toward the baseline and dilutes the contrast.
#     """
#     i0 = int(np.ceil(start_ns / SAMPLE_NS))
#     i1 = min(int(np.floor((start_ns + len_ns) / SAMPLE_NS)), spp)
#     return i0, max(i1, i0)


# def analyze_arm(flat, plan, template, pd_sign):
#     """Flat capture -> phase-corrected, sign-corrected (num_periods, spp)."""
#     spp = plan["samples_per_period"]
#     periods = pd_sign * fold(flat, spp)
#     k, _ = find_phase(periods.mean(axis=0), template)
#     periods = np.roll(periods, -k, axis=1)
#     good, delta = verify_alignment(periods.mean(axis=0), plan)
#     if not good:
#         raise RuntimeError(
#             f"After sign={pd_sign:+d} and phase={k}, the polarization window "
#             f"is only {delta:.4g} V above the dark gap -- the period start "
#             f"was not located. Check that the DAQ trigger is wired to the "
#             f"sequence's do_daq_trigger line and that the laser is on."
#         )
#     return periods, k, phase_drift_check(periods, template)


# def contrast_and_snr(n, d_sum, d_sumsq, ref_sum, sig_sum, base_mean):
#     """Reduce accumulated statistics to contrast and SNR."""
#     if n < 2:
#         return dict(contrast=np.nan, snr_per_rep=np.nan, snr_total=np.nan,
#                     ref_mean=np.nan, sig_mean=np.nan, diff_mean=np.nan,
#                     diff_std=np.nan, num_reps=int(n))
#     ref_mean = ref_sum / n
#     sig_mean = sig_sum / n
#     diff_mean = d_sum / n
#     var = (d_sumsq - n * diff_mean ** 2) / (n - 1)
#     diff_std = float(np.sqrt(max(var, 0.0)))
#     denom = ref_mean - base_mean
#     return dict(
#         contrast=(ref_mean - sig_mean) / denom if denom else np.nan,
#         snr_per_rep=diff_mean / diff_std if diff_std > 0 else np.nan,
#         snr_total=(diff_mean / diff_std) * np.sqrt(n) if diff_std > 0 else np.nan,
#         ref_mean=float(ref_mean),
#         sig_mean=float(sig_mean),
#         diff_mean=float(diff_mean),
#         diff_std=diff_std,
#         num_reps=int(n),
#     )


# # ======================================================================
# # MAIN
# # ======================================================================


# def plan_from_seq_ret(ret, fallback=None):
#     """Build the timing plan from what the SEQUENCE says it is doing.

#     The routine and the sequence run in different processes and read the
#     config at different times, so any number the routine re-derives locally
#     can disagree with what the hardware actually runs -- a stale server
#     config or a client-side pi_pulse override is enough. These values come
#     back from the sequence itself, so they cannot drift.

#     Accepts the 9-element return (full breakdown) or the older 3-element
#     one, in which case the missing pieces are taken from `fallback` and the
#     caller is warned.
#     """
#     if ret is None:
#         return None
#     vals = [int(v) for v in list(ret)]
#     if len(vals) >= 9:
#         (period, ref, sig, front, pol, read, uwave, gap, tail) = vals[:9]
#         exact = True
#     elif len(vals) >= 3 and fallback is not None:
#         period, ref, sig = vals[:3]
#         pol, read = fallback["pol_ns"], fallback["readout_ns"]
#         uwave, gap = fallback["uwave_ns"], fallback["gap_ns"]
#         tail = fallback["tail_ns"]
#         front = ref - (pol + gap + uwave + gap)   # relies on local uwave_ns
#         exact = False
#     else:
#         return None

#     exp = sig - ref
#     core = front + 2 * exp
#     return {
#         "front_ns": front, "exp_ns": exp, "period_ns": period,
#         "samples_per_period": period // SAMPLE_NS,
#         "pol_ns": pol, "readout_ns": read, "uwave_ns": uwave,
#         "gap_ns": gap, "tail_ns": tail,
#         "laser_pulses": [
#             (front, front + pol),
#             (ref, ref + read),
#             (front + exp, front + exp + pol),
#             (sig, sig + read),
#         ],
#         "ref_readout_ns": ref, "sig_readout_ns": sig,
#         "base_start_ns": core + 1000, "base_end_ns": period - 1000,
#         "from_sequence": exact,
#     }


# def load_aligned(pulsegen_server, build_args, align_ns, local_plan,
#                  max_tries=4):
#     """stream_load, then nudge align_ns until the SEQUENCE's readout starts
#     on a sample boundary.

#     Aligning against the routine's own arithmetic is not good enough: if the
#     two sides disagree about any input, the routine aligns a readout that
#     is not the one being played. This closes the loop on the real number.
#     """
#     for _ in range(max_tries):
#         args = build_args(align_ns)
#         ret = pulsegen_server.stream_load(SEQ_NAME, tb.encode_seq_args(args))
#         plan = plan_from_seq_ret(ret, fallback=local_plan)
#         if plan is None:
#             return None, align_ns, args
#         if not plan["from_sequence"]:
#             print("NOTE: sequence returned only 3 values; update "
#                   f"{SEQ_NAME} so the routine can place windows exactly")
#         off = plan["ref_readout_ns"] % SAMPLE_NS
#         if off == 0:
#             return plan, align_ns, args
#         print(f"  readout landed {off} ns into a sample; "
#               f"align_ns {align_ns} -> {align_ns + SAMPLE_NS - off}")
#         align_ns += SAMPLE_NS - off
#     raise RuntimeError(
#         f"Could not align the readout to a sample boundary after "
#         f"{max_tries} attempts (align_ns={align_ns}). The sequence's "
#         f"ref_readout_ns is not moving 1:1 with align_ns."
#     )


# def _get_pulse_duration_ns(nv_sig, vkey, fallback_ns):
#     pulse_durations = getattr(nv_sig, "pulse_durations", None)
#     if pulse_durations is None:
#         return int(fallback_ns)
#     try:
#         return int(pulse_durations.get(vkey, fallback_ns))
#     except Exception:
#         return int(fallback_ns)


# def main(
#     nv_sig,
#     freq_center_ghz,
#     num_reps,
#     num_runs,
#     uwave_ind,
#     readout_ns=1000,
#     pol_ns=None,
#     gap_ns=3000,
#     tail_ns=3000,
#     align_ns="auto",
#     uwave_power_dbm=7,
#     pi_pulse_ns=184.2,
#     optimize_between_runs=False,
#     max_capture_s=0.1,
#     daq_buffer_samples=1_000_000,
#     pd_sign=None,
#     keep_diffs=500_000,
#     vrange=0.1,
#     srate=1_000_000,
#     offset_v=-0.0007,
#     digitizer=None,
#     do_plot=True,
# ):
#     """Measure spin contrast and readout SNR with a PD + DAQ6510.

#     Args:
#         readout_ns: spin-readout pulse duration.  Must be at least 2 us for
#             a 1 MS/s sampler to place one whole sample inside it, and is
#             best left a multiple of 1 us.
#         pd_sign: +1 if laser-on reads more positive than dark, -1 if your
#             transimpedance stage inverts.  None = detect automatically.
#         max_capture_s: wall-clock length of one DAQ arm.  Keep it short; see
#             note 3 in the module docstring.
#         keep_diffs: cap on how many per-rep differences are retained for the
#             histogram.  Statistics use every rep regardless.
#         vrange: digitize input range in volts (0.1 | 1 | 10 | 100 | 1000).
#             There is NO autorange in digitize mode and clipping is silent
#             in the average, so this has to be right.  PDDaqDigitizer warns
#             if samples reach 98% of it.
#         srate: samples/s.  1 MS/s is the DAQ6510 maximum and what the
#             sequence's 1 us sample grid assumes.
#         offset_v: raw-volt background subtracted by the digitizer.  Leave
#             at 0 and let the in-period dark window handle it, unless you
#             have measured laser scatter with measure_offset().
#         digitizer: an existing PDDaqDigitizer; built from the above if None.
#     """
#     kpl.init_kplotlib()

#     pulsegen_server = tb.get_server_pulse_streamer()
#     # NOT tb.get_server_counter() -- that is the tagger, which cannot
#     # digitize. See the DAQ ADAPTER block at the top of this file.
#     dig = digitizer or get_digitizer(vrange=vrange, srate=srate,
#                                      offset_v=offset_v)
#     sig_gen = tb.get_server_sig_gen(int(uwave_ind))
#     vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))

#     orig_pi_pulse = vsg["pi_pulse"]
#     if pi_pulse_ns is not None:
#         vsg["pi_pulse"] = int(pi_pulse_ns)
#     uwave_ns = int(vsg["pi_pulse"])

#     uwave_freq_ghz = float(freq_center_ghz)
#     uwave_power_dbm = (float(vsg["uwave_power"]) if uwave_power_dbm is None
#                        else float(uwave_power_dbm))

#     spin_pol_vkey = VirtualLaserKey.SPIN_POL
#     readout_vkey = VirtualLaserKey.SPIN_READOUT
#     if pol_ns is None:
#         vld_pol = tb.get_virtual_laser_dict(spin_pol_vkey)
#         pol_ns = _get_pulse_duration_ns(nv_sig, spin_pol_vkey,
#                                         vld_pol["duration"])
#     pol_ns, readout_ns = int(pol_ns), int(readout_ns)

#     # -------------------- Timing --------------------
#     # Local arithmetic is a starting guess only. The sequence runs in the
#     # pulse gen server process against its own config, so its answer wins.
#     uwave_delay, laser_delay = get_delays(uwave_ind, readout_vkey)
#     align_ns = resolve_align_ns(pol_ns, uwave_ns, gap_ns, uwave_delay,
#                                 laser_delay, align_ns)
#     local_plan = plan_timing(pol_ns, readout_ns, uwave_ns, gap_ns, tail_ns,
#                              uwave_delay, laser_delay, align_ns)

#     # Pass the enum NAMES, not the enum objects: LabRAD flattens a
#     # VirtualLaserKey to its lowercase value on the way to the pulse gen
#     # server, and the sequence's lookup is name-first.
#     def build_args(a):
#         return [int(pol_ns), int(readout_ns), int(gap_ns), int(tail_ns),
#                 int(uwave_ind), spin_pol_vkey.name, readout_vkey.name, None,
#                 int(a)]

#     tb.init_safe_stop()
#     plan, align_ns, seq_args = load_aligned(pulsegen_server, build_args,
#                                             align_ns, local_plan)
#     if plan is None:
#         print("stream_load returned no timing; falling back to local "
#               "arithmetic, which may not match what the hardware plays")
#         plan = local_plan
#         seq_args = build_args(align_ns)
#     seq_args_string = tb.encode_seq_args(seq_args)

#     # Disagreement is informative, not fatal -- the sequence's numbers are
#     # used either way. Report the INPUTS, since the arithmetic is identical
#     # on both sides and only an input can differ.
#     if (plan["period_ns"], plan["ref_readout_ns"]) != (
#             local_plan["period_ns"], local_plan["ref_readout_ns"]):
#         print("NOTE: the sequence's timing differs from this routine's local "
#               "estimate. Using the sequence's. Inputs:")
#         print(f"      {'':14}{'sequence':>10}{'routine':>10}")
#         for k, lbl in (("uwave_ns", "pi_pulse"), ("front_ns", "front"),
#                        ("pol_ns", "pol"), ("gap_ns", "gap"),
#                        ("readout_ns", "readout"), ("tail_ns", "tail")):
#             print(f"      {lbl:<14}{plan.get(k, '?'):>10}"
#                   f"{local_plan.get(k, '?'):>10}")
#         print("      A pi_pulse or delay difference usually means the pulse "
#               "gen server cached its config at startup; restart it, and note "
#               "that pi_pulse_ns= only changes the CLIENT-side dict.")

#     spp = plan["samples_per_period"]
#     period_ns = plan["period_ns"]
#     template = build_template(plan)
#     readout_ns = plan["readout_ns"]

#     r0, r1 = window_slice(plan["ref_readout_ns"], readout_ns, spp)
#     s0, s1 = window_slice(plan["sig_readout_ns"], readout_ns, spp)
#     b0, b1 = window_slice(plan["base_start_ns"],
#                           plan["base_end_ns"] - plan["base_start_ns"], spp)
#     n_read = r1 - r0
#     if n_read < 1:
#         raise ValueError(
#             f"readout_ns={readout_ns} starting at {plan['ref_readout_ns']} ns "
#             f"contains no whole 1 us sample. Increase readout_ns to >= 2000."
#         )
#     if n_read == 1:
#         print(f"NOTE: readout_ns={readout_ns} gives only one 1 us sample per "
#               f"window. It will work, but SNR grows as sqrt(samples) and "
#               f"there is no margin against timing jitter; try 2000-3000 ns.")

#     # -------------------- Arm sizing --------------------
#     reps_per_arm = int(max(4, min(
#         max_capture_s * 1e9 / period_ns,
#         daq_buffer_samples / spp - 2,
#     )))
#     arm_samples = (reps_per_arm + 2) * spp
#     arms_per_run = int(max(1, np.ceil(int(num_reps) / reps_per_arm)))

#     print(f"period {period_ns} ns ({spp} samples); align_ns={align_ns}")
#     print(f"readout {readout_ns} ns -> samples [{r0}:{r1}] ref, "
#           f"[{s0}:{s1}] sig, [{b0}:{b1}] dark ({n_read} readout samples)")
#     print(f"{reps_per_arm} reps/arm ({arm_samples * 1e-6:.3f} s), "
#           f"{arms_per_run} arms/run, {num_runs} runs")
#     if arm_samples > 20_000:
#         print(f"NOTE: each arm transfers {arm_samples} samples. "
#               f"triggered_KEIT_daq6510.py currently has "
#               f"USE_BINARY_TRANSFER = False, so this comes back as ASCII "
#               f"(and fetch() pulls READ,REL, so twice that many numbers). "
#               f"Expect the transfer to dominate the {arm_samples * 1e-6:.2f} s "
#               f"of acquisition. Setting USE_BINARY_TRANSFER = True in that "
#               f"server is the single biggest speedup available here.")
#     if int(num_runs) < 2:
#         print("NOTE: num_runs=1 gives no run-to-run scatter, so the reported "
#               "error bars will be NaN. Use num_runs>=3.")

#     # -------------------- Storage --------------------
#     tot = dict(n=0, d_sum=0.0, d_sumsq=0.0, ref_sum=0.0, sig_sum=0.0,
#                base_sum=0.0)
#     run_results = []
#     diffs_kept = []
#     period_avg = np.zeros(spp)
#     period_avg_n = 0
#     drift_warnings = 0

#     try:
#         for run_ind in range(int(num_runs)):
#             if tb.safe_stop():
#                 break
#             print(f"\nRun {run_ind + 1}/{num_runs}")

#             if optimize_between_runs:
#                 try:
#                     targeting.compensate_for_drift(nv_sig, no_crash=True)
#                 except Exception:
#                     traceback.print_exc()

#             # reset_cfm inside drift compensation drops the MW state
#             sig_gen.set_amp(uwave_power_dbm)
#             sig_gen.set_freq(uwave_freq_ghz)
#             sig_gen.uwave_on()
#             pulsegen_server.stream_load(SEQ_NAME, seq_args_string)

#             run = dict(n=0, d_sum=0.0, d_sumsq=0.0, ref_sum=0.0, sig_sum=0.0,
#                        base_sum=0.0)

#             for arm_ind in range(arms_per_run):
#                 if tb.safe_stop():
#                     break

#                 # arm() returns only once the trigger model is out of IDLE,
#                 # so the streamer can be started right after it -- no sleep,
#                 # and no risk of losing the opening edge.
#                 daq_arm(dig, arm_samples)
#                 pulsegen_server.stream_start(int(reps_per_arm + 4))
#                 flat = daq_read(dig, arm_samples)
#                 if flat is None:
#                     print(f"  arm {arm_ind}: capture failed, skipping")
#                     continue

#                 if pd_sign is None:
#                     pd_sign = detect_sign(flat, plan, template)
#                     print(f"  PD sign detected: {pd_sign:+d}")

#                 periods, k, stable = analyze_arm(flat, plan, template, pd_sign)
#                 if not stable:
#                     drift_warnings += 1
#                     print(f"  arm {arm_ind}: phase slipped mid-arm -- lower "
#                           f"max_capture_s (now {max_capture_s} s)")

#                 ref = periods[:, r0:r1].mean(axis=1)
#                 sig = periods[:, s0:s1].mean(axis=1)
#                 base = periods[:, b0:b1].mean(axis=1)
#                 d = ref - sig     # PD offset cancels here; do not subtract base

#                 for acc in (run, tot):
#                     acc["n"] += d.size
#                     acc["d_sum"] += float(d.sum())
#                     acc["d_sumsq"] += float((d ** 2).sum())
#                     acc["ref_sum"] += float(ref.sum())
#                     acc["sig_sum"] += float(sig.sum())
#                     acc["base_sum"] += float(base.sum())

#                 if len(diffs_kept) * d.size < keep_diffs:
#                     diffs_kept.append(d)
#                 period_avg += periods.sum(axis=0)
#                 period_avg_n += periods.shape[0]

#             res = contrast_and_snr(run["n"], run["d_sum"], run["d_sumsq"],
#                                    run["ref_sum"], run["sig_sum"],
#                                    run["base_sum"] / max(run["n"], 1))
#             run_results.append(res)
#             if np.isfinite(res["contrast"]):
#                 print(f"  contrast = {100 * res['contrast']:.3f}%   "
#                       f"SNR/rep = {res['snr_per_rep']:.4f}   "
#                       f"({res['num_reps']} reps)")
#             else:
#                 print("  run produced no usable data")

#     finally:
#         try:
#             sig_gen.uwave_off()
#         except Exception:
#             pass
#         vsg["pi_pulse"] = orig_pi_pulse
#         tb.reset_cfm()

#     # -------------------- Final --------------------
#     baseline = tot["base_sum"] / max(tot["n"], 1)
#     final = contrast_and_snr(tot["n"], tot["d_sum"], tot["d_sumsq"],
#                              tot["ref_sum"], tot["sig_sum"], baseline)
#     period_avg = period_avg / max(period_avg_n, 1)

#     run_c = np.array([r["contrast"] for r in run_results], dtype=float)
#     run_s = np.array([r["snr_per_rep"] for r in run_results], dtype=float)
#     n_ok = int(np.isfinite(run_c).sum())
#     c_err = (float(np.nanstd(run_c, ddof=1) / np.sqrt(n_ok))
#              if n_ok > 1 else np.nan)
#     s_err = (float(np.nanstd(run_s, ddof=1) / np.sqrt(n_ok))
#              if n_ok > 1 else np.nan)

#     diffs = np.concatenate(diffs_kept) if diffs_kept else np.array([])

#     # -------------------- Plot --------------------
#     fig = None
#     if do_plot:
#         fig, (ax_tr, ax_h, ax_r) = plt.subplots(3, 1, figsize=(8, 11))
#         fig.suptitle(f"PD spin contrast -- {getattr(nv_sig, 'name', 'nv')}")

#         # The essential diagnostic: were the right samples read?
#         ax_tr.plot(np.arange(spp), period_avg, drawstyle="steps-mid",
#                    color="k", lw=1.2)
#         for (a, b, lbl, col) in ((r0, r1, "ref", "tab:blue"),
#                                  (s0, s1, "sig", "tab:red"),
#                                  (b0, b1, "dark", "tab:gray")):
#             ax_tr.axvspan(a - 0.5, b - 0.5, alpha=0.20, color=col, label=lbl)
#         ax_tr.set_xlabel("Sample within period (us from trigger)")
#         ax_tr.set_ylabel("PD (V)")
#         ax_tr.legend(loc="best", fontsize=8)
#         ax_tr.grid(True, linestyle="--", alpha=0.4)

#         if diffs.size:
#             ax_h.hist(diffs, bins=80, color="darkorange", alpha=0.8)
#             ax_h.axvline(0, color="k", lw=1)
#             ax_h.axvline(final["diff_mean"], color="tab:blue", lw=1.5,
#                          label=f"mean = {final['diff_mean']:.4g} V")
#             ax_h.axvspan(final["diff_mean"] - final["diff_std"],
#                          final["diff_mean"] + final["diff_std"],
#                          color="tab:blue", alpha=0.15,
#                          label=f"std = {final['diff_std']:.4g} V")
#             ax_h.set_xlabel("Per-rep (ref - sig)  (V)")
#             ax_h.set_ylabel("Reps")
#             ax_h.legend(loc="best", fontsize=8)
#             ax_h.grid(True, linestyle="--", alpha=0.4)

#         idx = np.arange(1, len(run_results) + 1)
#         ax_r.errorbar(idx, 100 * run_c, fmt="o-", color="steelblue",
#                       label="contrast")
#         if np.isfinite(final["contrast"]):
#             ax_r.axhline(100 * final["contrast"], color="steelblue", ls=":",
#                          alpha=0.7)
#         ax_r.set_xlabel("Run")
#         ax_r.set_ylabel("Contrast (%)")
#         ax_r2 = ax_r.twinx()
#         ax_r2.plot(idx, run_s, "s--", color="seagreen", alpha=0.7,
#                    label="SNR/rep")
#         ax_r2.set_ylabel("SNR per rep")
#         ax_r.grid(True, linestyle="--", alpha=0.4)
#         ax_r.legend(loc="upper left", fontsize=8)
#         ax_r2.legend(loc="upper right", fontsize=8)
#         plt.tight_layout()

#     # -------------------- Save --------------------
#     ts = dm.get_time_stamp()
#     file_path = dm.get_file_path(__file__, ts, getattr(nv_sig, "name", "nv"))
#     raw_data = {
#         "timestamp": ts,
#         "nv_sig": nv_sig,
#         "sequence": SEQ_NAME,
#         "contrast": final["contrast"],
#         "contrast_err": c_err,
#         "snr_per_rep": final["snr_per_rep"],
#         "snr_per_rep_err": s_err,
#         "snr_total": final["snr_total"],
#         "ref_mean_v": final["ref_mean"],
#         "sig_mean_v": final["sig_mean"],
#         "baseline_v": float(baseline),
#         "ref_above_dark_v": final["ref_mean"] - float(baseline),
#         "diff_mean_v": final["diff_mean"],
#         "diff_std_v": final["diff_std"],
#         "num_reps_total": final["num_reps"],
#         "run_contrast": run_c.tolist(),
#         "run_snr_per_rep": run_s.tolist(),
#         "period_avg_v": period_avg.tolist(),
#         "ref_slice": [int(r0), int(r1)],
#         "sig_slice": [int(s0), int(s1)],
#         "dark_slice": [int(b0), int(b1)],
#         "period_ns": int(period_ns),
#         "samples_per_period": int(spp),
#         "readout_ns": int(readout_ns),
#         "readout_samples_used": int(n_read),
#         "pol_ns": int(pol_ns),
#         "gap_ns": int(gap_ns),
#         "tail_ns": int(tail_ns),
#         "align_ns": int(align_ns),
#         "uwave_ns": int(uwave_ns),
#         "num_reps": int(num_reps),
#         "num_runs": int(num_runs),
#         "reps_per_arm": int(reps_per_arm),
#         "uwave_ind": int(uwave_ind),
#         "uwave_freq_ghz": uwave_freq_ghz,
#         "uwave_power_dbm": uwave_power_dbm,
#         "pd_sign": int(pd_sign) if pd_sign is not None else None,
#         "drift_warnings": int(drift_warnings),
#         "optimize_between_runs": bool(optimize_between_runs),
#     }
#     dm.save_raw_data(raw_data, file_path)
#     if fig is not None:
#         dm.save_figure(fig, file_path)
#     print(f"\nSaved to {file_path}")

#     # -------------------- Summary --------------------
#     print("\n" + "=" * 62)
#     print("PD SPIN CONTRAST / SNR")
#     print("=" * 62)
#     print(f"  readout            {readout_ns} ns "
#           f"({n_read} whole samples used)")
#     print(f"  reps               {final['num_reps']} "
#           f"over {len(run_results)} run(s)")
#     print(f"  ref  (above dark)  {final['ref_mean'] - baseline:.6f} V")
#     print(f"  sig  (above dark)  {final['sig_mean'] - baseline:.6f} V")
#     inv = " (sign-inverted; only ref-dark and sig-dark are meaningful)" \
#         if pd_sign == -1 else ""
#     print(f"  dark level         {baseline:.6f} V{inv}")
#     print("-" * 62)
#     if np.isfinite(c_err):
#         print(f"  contrast           {100 * final['contrast']:.3f} "
#               f"+/- {100 * c_err:.3f} %")
#         print(f"  SNR per rep        {final['snr_per_rep']:.4f} "
#               f"+/- {s_err:.4f}")
#     else:
#         print(f"  contrast           {100 * final['contrast']:.3f} %")
#         print(f"  SNR per rep        {final['snr_per_rep']:.4f}")
#     print(f"  SNR whole dataset  {final['snr_total']:.1f}   "
#           f"(compare to the APD routine's number)")
#     if drift_warnings:
#         print(f"  WARNING: {drift_warnings} arm(s) slipped phase mid-capture; "
#               f"lower max_capture_s and re-run")
#     print("=" * 62)

#     if do_plot and fig is not None:
#         plt.show(block=False)
#         plt.pause(0.5)

#     return raw_data







# -*- coding: utf-8 -*-
"""
Measure NV spin contrast and readout SNR with an ANALOG photodiode read by
a Keithley DAQ6510 in DIGITIZE mode (1 MS/s, 1 us aperture).

PD/DAQ counterpart of the APD+tagger contrast/SNR measurement. Runs
`spin_contrast_simple_pd.py` (MW-OFF reference half, MW-ON signal half) and
reports, for one fixed readout duration:

    contrast    = (ref - sig) / (ref - dark)
    snr_per_rep = mean(ref_r - sig_r) / std(ref_r - sig_r)
    snr_total   = snr_per_rep * sqrt(num_reps_total)

with a run-to-run error bar on both.

THREE THINGS DIFFER FROM THE APD VERSION
----------------------------------------
1.  SNR IS MEASURED, NOT ASSUMED.  (ref-sig)/sqrt(ref+sig) is the Poisson
    shot-noise expression for photon COUNTS.  A photodiode gives volts and
    at these levels is amplifier/Johnson-noise limited, so sqrt(ref+sig) is
    not a noise estimate -- it is not even dimensionally meaningful.  The
    empirical per-repetition scatter is used instead, which is the correct
    definition under any noise mechanism.

    (Comparing numbers with the APD routine: its docstring says
    /sqrt(total_reps) but the code omits it, so it reports whole-dataset
    SNR.  That is `snr_total` below, not `snr_per_rep`.)

2.  DARK LEVEL ONLY ENTERS THE CONTRAST.  The PD offset is common to both
    windows within a repetition, so it cancels exactly in (ref - sig) and
    must NOT be subtracted before computing SNR -- doing so only injects
    the baseline window's noise.  It is subtracted in the contrast
    denominator, where the quantity has to be photocurrent above dark.

    The background is recorded IN THE SEQUENCE: the end pad of every
    period is a laser-off, MW-off window, and its mean is the dark level
    used above.  No manual offset is needed -- a constant offset_v
    subtracted by the digitizer hits ref, sig and dark equally and cancels
    out of both contrast and SNR (it only shifts the printed dark level).
    Because it is re-measured every ~40 us it also tracks TIA/DAQ offset
    drift, which a once-measured number cannot (digitize mode has no
    autozero).

    The same window gives the BACKGROUND NOISE: the difference of two
    readout-length dark averages one period apart is the exact estimator
    used for (ref - sig), just without light.  Its scatter is the
    electronic floor (TIA + DAQ + pickup), and the summary splits the
    measured noise into electronic and light-induced (shot + laser) parts.

3.  ACQUISITION IS CHUNKED INTO ARMS.  The pulse streamer clock and the
    DAQ's ADC clock are independent.  A few ppm of relative drift slips the
    reshape by a full 1 us sample in a fraction of a second, smearing both
    windows.  Each arm is held to `max_capture_s`, read out, and the DAQ
    re-armed on a later trigger edge.  Per-ARM re-arming is fine; it is
    per-REPETITION re-arming at a ~30 us period that the trigger model
    cannot do.

READOUT ALIGNMENT MATTERS MORE THAN IT LOOKS
--------------------------------------------
Only samples lying entirely inside the readout window are used -- a 1 us
sample straddling a pulse edge mixes in dark level and biases the result.
So if the readout starts mid-sample, the first partial sample is thrown
away, and with green spin readout that first microsecond is where nearly
all the contrast lives.  With a default config (front=250, pol=4000,
gap=3000, uwave=100) the readout starts at 10350 ns, 350 ns into a sample,
which costs ~20% of the contrast and makes a 1 us readout unusable
entirely.  `align_ns="auto"` pads the front so the readout starts on an
exact sample boundary.  Leave it on auto unless you have a reason not to.

@author: chemistatcode
"""

import traceback

import matplotlib.pyplot as plt
import numpy as np

import majorroutines.targeting as targeting
import utils.kplotlib as kpl
import utils.tool_belt as tb
from utils import common
from utils import data_manager as dm
from utils.constants import VirtualLaserKey

SEQ_NAME = "spin_contrast_simple_pd.py"

SAMPLE_NS = 1000        # 1 us at 1 MS/s
MIN_END_PAD_NS = 4000   # must match the sequence file
DARK_MARGIN_NS = 1000   # must match the sequence file

# ======================================================================
# DAQ ADAPTER -- utils.pd_daq_counter.PDDaqDigitizer
#
# NOT tb.get_server_counter(): that is the Swabian tagger, which cannot
# digitize. The DAQ6510 is reached through the triggered_KEIT_daq6510
# LabRAD server, wrapped by PDDaqDigitizer.
#
# Armed with num_triggers=1, so the server's trigger model is
#     WAIT(EXT) -> MDIG(N samples) -> BRANCH(count=1)
# i.e. ONE edge, then N contiguous samples on the instrument's own clock.
# That is what this routine's analysis assumes: the sequence emits an edge
# every period, the first one starts the capture, and the rest are ignored
# because the model has already left WAIT.
#
# Per-repetition triggering (num_triggers=num_reps) is the other mode the
# server supports and would remove the clock-drift problem entirely, but
# the model has to get back to WAIT between bursts, and at a ~40 us period
# there is no slack for that. If you want to try it, the failure is loud
# rather than silent -- read_traces() returns None on a short capture.
# ======================================================================


def get_digitizer(vrange=1.0, srate=1_000_000, aperture_us=0.0,
                  offset_v=0.0, pd_sign=1.0, timeout_s=60.0, edge="RIS"):
    """Configure the shared PDDaqDigitizer singleton.

    offset_v and pd_sign default to raw volts so this routine's own sign
    detection and in-period dark window see unmodified data. If you have
    already characterised them with measure_offset(), passing them here is
    fine too -- the sign detection will simply find +1 and agree.
    """
    from utils.pd_daq_counter import get_pd_digitizer

    return get_pd_digitizer(
        srate=int(srate),
        aperture_us=float(aperture_us),
        vrange=float(vrange),
        edge=str(edge),
        timeout_s=float(timeout_s),
        offset_v=float(offset_v),
        pd_sign=float(pd_sign),
    )


def check_bandwidth(readout_ns, vrange=1.0, srate=1_000_000, digitizer=None):
    """Measure the PD + transimpedance amp rise time and compare it to the
    readout window. RUN THIS BEFORE TRUSTING ANY CONTRAST NUMBER.

    The DAQ will happily hand you 1 us samples of a signal the amplifier has
    already smeared over 100 us, and nothing downstream can undo that. A
    high-gain TIA built for NV photoluminescence is often 1-10 kHz, which
    would make a 3 us readout window meaningless -- the contrast would be
    smeared across the whole period and read close to zero for a reason
    that has nothing to do with the spin.

    Chop the laser with the pulse streamer at a few kHz first; this needs
    no sequence of its own.
    """
    dig = digitizer or get_digitizer(vrange=vrange, srate=srate)
    t_us, volts, rise_us = dig.measure_step_response()
    if rise_us is None:
        print("No clean edge found -- is the laser actually being chopped?")
        return t_us, volts, None

    read_us = readout_ns / 1000.0
    verdict = (
        f"rise time {rise_us:.2f} us vs readout window {read_us:.2f} us -- "
    )
    if rise_us > read_us:
        verdict += (
            "THE AMPLIFIER IS SLOWER THAN THE WINDOW. The readout is being "
            "averaged with whatever came before it, so the contrast you "
            "measure will be far below the true value. Lengthen the readout "
            "and the dark gaps, or use a faster transimpedance stage."
        )
    elif rise_us > 0.3 * read_us:
        verdict += ("marginal; the first part of the window is still "
                    "settling. Expect some contrast loss.")
    else:
        verdict += "fine, the window is well within the amplifier's response."
    print(verdict)
    return t_us, volts, rise_us


def daq_arm(digitizer, num_samples):
    """Arm for ONE trigger edge and a burst of num_samples at 1 MS/s.

    Returns only once the trigger model is verifiably out of IDLE, so the
    caller may start the pulse streamer immediately afterwards.
    """
    digitizer.arm(num_triggers=1, samples_per_trigger=int(num_samples))


def daq_read(digitizer, num_samples):
    """Collect the burst. Returns None on a short or malformed capture."""
    traces = digitizer.read_traces()
    if traces is None:
        return None
    flat = np.asarray(traces, dtype=float).ravel()
    if flat.size < int(num_samples):
        print(f"DAQ returned {flat.size}/{num_samples} samples")
        return None
    return flat[: int(num_samples)]


# ======================================================================
# TIMING -- local copy of the sequence file's arithmetic, deliberately.
# main() cross-checks it against the sequence's own return values so a
# change on one side that is not mirrored on the other fails loudly here
# instead of silently mis-placing a readout window.
# ======================================================================


def plan_timing(pol_ns, readout_ns, uwave_ns, gap_ns, tail_ns,
                uwave_delay_ns, laser_delay_ns, align_ns=0):
    pol_ns, readout_ns = int(pol_ns), int(readout_ns)
    uwave_ns, gap_ns, tail_ns = int(uwave_ns), int(gap_ns), int(tail_ns)

    front = max(int(uwave_delay_ns), int(laser_delay_ns)) + int(align_ns)
    exp_ns = pol_ns + gap_ns + uwave_ns + gap_ns + readout_ns + tail_ns
    exp_pad = (-exp_ns) % SAMPLE_NS
    tail_ns += exp_pad
    exp_ns += exp_pad
    core = front + 2 * exp_ns
    read_samples = -(-readout_ns // SAMPLE_NS)            # ceil
    pad_min = max(MIN_END_PAD_NS,
                  read_samples * SAMPLE_NS + 2 * DARK_MARGIN_NS)
    end_pad = pad_min + (-(core + pad_min)) % SAMPLE_NS
    period_ns = core + end_pad

    ref_readout_ns = front + pol_ns + gap_ns + uwave_ns + gap_ns
    sig_readout_ns = ref_readout_ns + exp_ns

    return {
        "front_ns": front,
        "exp_ns": exp_ns,
        "period_ns": period_ns,
        "samples_per_period": period_ns // SAMPLE_NS,
        "pol_ns": pol_ns,
        "readout_ns": readout_ns,
        "uwave_ns": uwave_ns,
        "gap_ns": gap_ns,
        "tail_ns": tail_ns,
        "laser_pulses": [
            (front, front + pol_ns),
            (ref_readout_ns, ref_readout_ns + readout_ns),
            (front + exp_ns, front + exp_ns + pol_ns),
            (sig_readout_ns, sig_readout_ns + readout_ns),
        ],
        "ref_readout_ns": ref_readout_ns,
        "sig_readout_ns": sig_readout_ns,
        "base_start_ns": core + DARK_MARGIN_NS,
        "base_end_ns": period_ns - DARK_MARGIN_NS,
    }


def resolve_align_ns(pol_ns, uwave_ns, gap_ns, uwave_delay_ns,
                     laser_delay_ns, align_ns="auto"):
    """Front padding that puts ref_readout_ns on an exact sample boundary.

    sig_readout is ref_readout + exp_ns and exp_ns is already a whole number
    of samples, so aligning the reference aligns the signal too.
    """
    if align_ns != "auto":
        return int(align_ns)
    front = max(int(uwave_delay_ns), int(laser_delay_ns))
    ref = front + int(pol_ns) + int(gap_ns) + int(uwave_ns) + int(gap_ns)
    return int((-ref) % SAMPLE_NS)


def get_delays(uwave_ind, readout_vkey):
    config = common.get_config_dict()
    vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))
    sig_gen_name = vsg["physical_name"]
    uwave_delay = int(
        config["Microwaves"]["PhysicalSigGens"][sig_gen_name]["delay"])
    laser_name = tb.get_physical_laser_name(readout_vkey)
    laser_delay = int(config["Optics"]["PhysicalLasers"][laser_name]["delay"])
    return uwave_delay, laser_delay


# ======================================================================
# ANALYSIS -- pure numpy, no hardware. Unit-testable offline.
# ======================================================================


def build_template(plan):
    """Laser duty cycle in each 1 us sample over one period, 0..1.

    This is what the recorded period is correlated against to find where
    the period actually starts in the capture.
    """
    spp = plan["samples_per_period"]
    tmpl = np.zeros(spp, dtype=float)
    for a, b in plan["laser_pulses"]:
        i0, i1 = a // SAMPLE_NS, min((b - 1) // SAMPLE_NS, spp - 1)
        for i in range(i0, i1 + 1):
            s0, s1 = i * SAMPLE_NS, (i + 1) * SAMPLE_NS
            tmpl[i] += max(0, min(s1, b) - max(s0, a)) / SAMPLE_NS
    return np.clip(tmpl, 0.0, 1.0)


def find_phase(period_trace, template):
    """Circular shift k such that np.roll(period_trace, -k) matches template.

    Valid because the period is a whole number of samples: every period in
    the capture is rotated by the SAME unknown k, so the fold can be done at
    arbitrary phase and de-rotated afterwards.
    """
    x = np.asarray(period_trace, dtype=float)
    x = x - x.mean()
    t = np.asarray(template, dtype=float)
    t = t - t.mean()
    scores = np.array([np.dot(np.roll(x, -k), t) for k in range(x.size)])
    return int(np.argmax(scores)), scores


def detect_sign(flat, plan, template):
    """+1 if laser-on reads above dark, -1 if the front end inverts.

    Sign has to be settled BEFORE the phase, not after: on an inverted trace
    the phase search happily locks onto the shift that puts the dark gaps
    under the template's laser pulses, and both windows are then read out of
    the wrong part of the period.

    Matched-filter test, which needs no phase: correlation is linear in the
    trace, so the score array for -1 is exactly the negative of the score
    array for +1.  Whichever sign gives the larger PEAK correlation is the
    one whose light lines up with the template.
    """
    periods = fold(flat, plan["samples_per_period"])
    _, scores = find_phase(periods.mean(axis=0), template)
    return 1 if scores.max() >= -scores.min() else -1


def fold(flat, spp, drop_first=1):
    """Reshape a flat capture into (num_periods, spp), dropping edges."""
    flat = np.asarray(flat, dtype=float).ravel()
    n_full = flat.size // spp
    if n_full <= drop_first + 1:
        raise ValueError(
            f"capture holds only {n_full} full periods of {spp} samples")
    periods = flat[: n_full * spp].reshape(n_full, spp)
    return periods[drop_first:-1]  # first = trigger/AOM transient, last = partial


def verify_alignment(period_trace, plan, margin=3.0):
    """Confirm the polarization window really is brighter than the dark gap.

    Cheap catch for a sign or phase determination that went wrong for a
    reason the matched filter did not anticipate -- much better to stop here
    than to report a contrast read out of the wrong samples.
    """
    a, b = plan["laser_pulses"][0]
    p0, p1 = int(np.ceil(a / SAMPLE_NS)), int(np.floor(b / SAMPLE_NS))
    b0 = int(np.ceil(plan["base_start_ns"] / SAMPLE_NS))
    b1 = int(np.floor(plan["base_end_ns"] / SAMPLE_NS))
    if p1 <= p0 or b1 <= b0:
        return True, 0.0
    light = period_trace[p0:p1].mean()
    dark = period_trace[b0:b1].mean()
    spread = np.std(period_trace[b0:b1]) + 1e-12
    return (light - dark) > margin * spread, float(light - dark)


def phase_drift_check(periods, template, tol=0):
    """Phase of the first vs last third of an arm.  Any difference means the
    two clocks slipped a full sample mid-arm and the arm is smeared."""
    n = periods.shape[0]
    if n < 6:
        return True
    third = n // 3
    k0, _ = find_phase(periods[:third].mean(axis=0), template)
    k1, _ = find_phase(periods[-third:].mean(axis=0), template)
    spp = template.size
    slip = min((k1 - k0) % spp, (k0 - k1) % spp)
    return slip <= tol


def window_slice(start_ns, len_ns, spp):
    """Samples lying ENTIRELY inside [start_ns, start_ns+len_ns).

    A 1 us sample straddling a pulse edge is part dark, so including it
    biases the level toward the baseline and dilutes the contrast.
    """
    i0 = int(np.ceil(start_ns / SAMPLE_NS))
    i1 = min(int(np.floor((start_ns + len_ns) / SAMPLE_NS)), spp)
    return i0, max(i1, i0)


def analyze_arm(flat, plan, template, pd_sign):
    """Flat capture -> phase-corrected, sign-corrected (num_periods, spp)."""
    spp = plan["samples_per_period"]
    periods = pd_sign * fold(flat, spp)
    k, _ = find_phase(periods.mean(axis=0), template)
    periods = np.roll(periods, -k, axis=1)
    good, delta = verify_alignment(periods.mean(axis=0), plan)
    if not good:
        raise RuntimeError(
            f"After sign={pd_sign:+d} and phase={k}, the polarization window "
            f"is only {delta:.4g} V above the dark gap -- the period start "
            f"was not located. Check that the DAQ trigger is wired to the "
            f"sequence's do_daq_trigger line and that the laser is on."
        )
    return periods, k, phase_drift_check(periods, template)


def contrast_and_snr(n, d_sum, d_sumsq, ref_sum, sig_sum, base_mean):
    """Reduce accumulated statistics to contrast and SNR."""
    if n < 2:
        return dict(contrast=np.nan, snr_per_rep=np.nan, snr_total=np.nan,
                    ref_mean=np.nan, sig_mean=np.nan, diff_mean=np.nan,
                    diff_std=np.nan, num_reps=int(n))
    ref_mean = ref_sum / n
    sig_mean = sig_sum / n
    diff_mean = d_sum / n
    var = (d_sumsq - n * diff_mean ** 2) / (n - 1)
    diff_std = float(np.sqrt(max(var, 0.0)))
    denom = ref_mean - base_mean
    return dict(
        contrast=(ref_mean - sig_mean) / denom if denom else np.nan,
        snr_per_rep=diff_mean / diff_std if diff_std > 0 else np.nan,
        snr_total=(diff_mean / diff_std) * np.sqrt(n) if diff_std > 0 else np.nan,
        ref_mean=float(ref_mean),
        sig_mean=float(sig_mean),
        diff_mean=float(diff_mean),
        diff_std=diff_std,
        num_reps=int(n),
    )


def dark_null_slice(b0, b1, n_read):
    """Readout-length sub-window at the END of the dark window [b0:b1].

    The background-noise estimator is dark[k] - dark[k+1]: two averages of
    n_read dark samples one period apart, i.e. the same estimator as
    ref - sig with the light taken away.  The end of the dark window is
    used because it is farthest from the last laser pulse (least TIA tail).
    """
    m = min(int(n_read), max(int(b1) - int(b0), 0))
    return int(b1) - m, int(b1)


def noise_budget(diff_std, null_std, ref_above_dark_v=np.nan,
                 sig_above_dark_v=np.nan, n_read=None, tia_gain_v_per_a=None):
    """Split std(ref - sig) into its electronic and light-induced parts.

    Independent noise adds in variance, so
        light = sqrt(total^2 - dark^2)          (shot + laser intensity)
    With the transimpedance gain G [V/A, into the DAQ's high-Z input] the
    shot-noise floor of the same estimator is also given: a window average
    over T = n_read us at level V above dark has variance q*G*V/T, so
        shot  = sqrt(q * G * (V_ref + V_sig) / T).
    """
    out = dict(total_v=float(diff_std), dark_v=float(null_std),
               light_v=np.nan, dark_var_frac=np.nan,
               shot_v=np.nan, x_shot=np.nan)
    if not (np.isfinite(diff_std) and np.isfinite(null_std)) \
            or diff_std <= 0:
        return out
    out["light_v"] = float(np.sqrt(max(diff_std ** 2 - null_std ** 2, 0.0)))
    out["dark_var_frac"] = float(null_std ** 2 / diff_std ** 2)
    if tia_gain_v_per_a and n_read:
        q = 1.602176634e-19
        t_s = n_read * SAMPLE_NS * 1e-9
        v = abs(ref_above_dark_v) + abs(sig_above_dark_v)
        if np.isfinite(v) and v > 0:
            out["shot_v"] = float(np.sqrt(q * abs(tia_gain_v_per_a) * v / t_s))
            out["x_shot"] = float(diff_std / out["shot_v"])
    return out


# ======================================================================
# MAIN
# ======================================================================


def plan_from_seq_ret(ret, fallback=None):
    """Build the timing plan from what the SEQUENCE says it is doing.

    The routine and the sequence run in different processes and read the
    config at different times, so any number the routine re-derives locally
    can disagree with what the hardware actually runs -- a stale server
    config or a client-side pi_pulse override is enough. These values come
    back from the sequence itself, so they cannot drift.

    Accepts the 11-element return (full breakdown + background window), the
    9-element one, or the older 3-element one, in which case the missing
    pieces are taken from `fallback` and the caller is warned.
    """
    if ret is None:
        return None
    vals = [int(v) for v in list(ret)]
    dark = tuple(vals[9:11]) if len(vals) >= 11 else None
    if len(vals) >= 9:
        (period, ref, sig, front, pol, read, uwave, gap, tail) = vals[:9]
        exact = True
    elif len(vals) >= 3 and fallback is not None:
        period, ref, sig = vals[:3]
        pol, read = fallback["pol_ns"], fallback["readout_ns"]
        uwave, gap = fallback["uwave_ns"], fallback["gap_ns"]
        tail = fallback["tail_ns"]
        front = ref - (pol + gap + uwave + gap)   # relies on local uwave_ns
        exact = False
    else:
        return None

    exp = sig - ref
    core = front + 2 * exp
    if dark is None:
        dark = (core + DARK_MARGIN_NS, period - DARK_MARGIN_NS)
    return {
        "front_ns": front, "exp_ns": exp, "period_ns": period,
        "samples_per_period": period // SAMPLE_NS,
        "pol_ns": pol, "readout_ns": read, "uwave_ns": uwave,
        "gap_ns": gap, "tail_ns": tail,
        "laser_pulses": [
            (front, front + pol),
            (ref, ref + read),
            (front + exp, front + exp + pol),
            (sig, sig + read),
        ],
        "ref_readout_ns": ref, "sig_readout_ns": sig,
        "base_start_ns": dark[0], "base_end_ns": dark[1],
        "from_sequence": exact,
    }


def load_aligned(pulsegen_server, build_args, align_ns, local_plan,
                 max_tries=4):
    """stream_load, then nudge align_ns until the SEQUENCE's readout starts
    on a sample boundary.

    Aligning against the routine's own arithmetic is not good enough: if the
    two sides disagree about any input, the routine aligns a readout that
    is not the one being played. This closes the loop on the real number.
    """
    for _ in range(max_tries):
        args = build_args(align_ns)
        ret = pulsegen_server.stream_load(SEQ_NAME, tb.encode_seq_args(args))
        plan = plan_from_seq_ret(ret, fallback=local_plan)
        if plan is None:
            return None, align_ns, args
        if not plan["from_sequence"]:
            print("NOTE: sequence returned only 3 values; update "
                  f"{SEQ_NAME} so the routine can place windows exactly")
        off = plan["ref_readout_ns"] % SAMPLE_NS
        if off == 0:
            return plan, align_ns, args
        print(f"  readout landed {off} ns into a sample; "
              f"align_ns {align_ns} -> {align_ns + SAMPLE_NS - off}")
        align_ns += SAMPLE_NS - off
    raise RuntimeError(
        f"Could not align the readout to a sample boundary after "
        f"{max_tries} attempts (align_ns={align_ns}). The sequence's "
        f"ref_readout_ns is not moving 1:1 with align_ns."
    )


def _get_pulse_duration_ns(nv_sig, vkey, fallback_ns):
    pulse_durations = getattr(nv_sig, "pulse_durations", None)
    if pulse_durations is None:
        return int(fallback_ns)
    try:
        return int(pulse_durations.get(vkey, fallback_ns))
    except Exception:
        return int(fallback_ns)


def main(
    nv_sig,
    freq_center_ghz,
    num_reps,
    num_runs,
    uwave_ind,
    readout_ns=1000,
    pol_ns=None,
    gap_ns=3000,
    tail_ns=3000,
    align_ns="auto",
    uwave_power_dbm=7,
    pi_pulse_ns=172.0,
    optimize_between_runs=False,
    max_capture_s=0.01,
    daq_buffer_samples=1_000_000,
    pd_sign=None,
    keep_diffs=500_000,
    vrange=0.1,
    srate=1_000_000,
    offset_v=0.0,
    digitizer=None,
    do_plot=True,
    tia_gain_v_per_a=None,
    window_pad=(0, 0),
):
    """Measure spin contrast and readout SNR with a PD + DAQ6510.

    Args:
        readout_ns: spin-readout pulse duration.  Must be at least 2 us for
            a 1 MS/s sampler to place one whole sample inside it, and is
            best left a multiple of 1 us.
        pd_sign: +1 if laser-on reads more positive than dark, -1 if your
            transimpedance stage inverts.  None = detect automatically.
        max_capture_s: wall-clock length of one DAQ arm.  Keep it short; see
            note 3 in the module docstring.
        keep_diffs: cap on how many per-rep differences are retained for the
            histogram.  Statistics use every rep regardless.
        vrange: digitize input range in volts (0.1 | 1 | 10 | 100 | 1000).
            There is NO autorange in digitize mode and clipping is silent
            in the average, so this has to be right.  PDDaqDigitizer warns
            if samples reach 98% of it.
        srate: samples/s.  1 MS/s is the DAQ6510 maximum and what the
            sequence's 1 us sample grid assumes.
        offset_v: NOT NEEDED -- leave at 0.  The background is measured in
            the sequence's dark window on every period (module note 2).  A
            constant subtracted here cancels out of contrast and SNR and
            only shifts the printed dark level; 0 keeps the saved data in
            raw volts, which is also what the vrange clip limit applies to.
            Kept only so old calling scripts do not break.
        digitizer: an existing PDDaqDigitizer; built from the above if None.
        tia_gain_v_per_a: optional transimpedance gain in V/A, as seen by
            the DAQ's high-Z input (amplified PDs often quote 50-ohm gain,
            which is half).  If given, the summary also reports the
            shot-noise floor and how far above it the measurement sits.
        window_pad: (before, after) whole samples added to BOTH readout
            windows, e.g. (1, 1) to also read the sample before and the
            sample after. Use it when the readout light spreads over
            several samples (pulse off the sample grid, amplifier tail).
    """
    kpl.init_kplotlib()

    pulsegen_server = tb.get_server_pulse_streamer()
    # NOT tb.get_server_counter() -- that is the tagger, which cannot
    # digitize. See the DAQ ADAPTER block at the top of this file.
    dig = digitizer or get_digitizer(vrange=vrange, srate=srate,
                                     offset_v=offset_v)
    if offset_v:
        print(f"NOTE: offset_v={offset_v} V is not needed -- the dark level "
              f"is measured in the sequence every period. It cancels out of "
              f"contrast and SNR; only the printed dark level shifts by it.")
    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))

    orig_pi_pulse = vsg["pi_pulse"]
    if pi_pulse_ns is not None:
        vsg["pi_pulse"] = int(pi_pulse_ns)
    uwave_ns = int(vsg["pi_pulse"])

    uwave_freq_ghz = float(freq_center_ghz)
    uwave_power_dbm = (float(vsg["uwave_power"]) if uwave_power_dbm is None
                       else float(uwave_power_dbm))

    spin_pol_vkey = VirtualLaserKey.SPIN_POL
    readout_vkey = VirtualLaserKey.SPIN_READOUT
    if pol_ns is None:
        vld_pol = tb.get_virtual_laser_dict(spin_pol_vkey)
        pol_ns = _get_pulse_duration_ns(nv_sig, spin_pol_vkey,
                                        vld_pol["duration"])
    pol_ns, readout_ns = int(pol_ns), int(readout_ns)

    # -------------------- Timing --------------------
    # Local arithmetic is a starting guess only. The sequence runs in the
    # pulse gen server process against its own config, so its answer wins.
    uwave_delay, laser_delay = get_delays(uwave_ind, readout_vkey)
    align_ns = resolve_align_ns(pol_ns, uwave_ns, gap_ns, uwave_delay,
                                laser_delay, align_ns)
    local_plan = plan_timing(pol_ns, readout_ns, uwave_ns, gap_ns, tail_ns,
                             uwave_delay, laser_delay, align_ns)

    # Pass the enum NAMES, not the enum objects: LabRAD flattens a
    # VirtualLaserKey to its lowercase value on the way to the pulse gen
    # server, and the sequence's lookup is name-first.
    # uwave_ns goes in explicitly (10th arg): without it the sequence falls
    # back to pi_pulse from the SERVER's config, so pi_pulse_ns= above
    # changed this routine's timing arithmetic but not the pulse played.
    def build_args(a):
        return [int(pol_ns), int(readout_ns), int(gap_ns), int(tail_ns),
                int(uwave_ind), spin_pol_vkey.name, readout_vkey.name, None,
                int(a), int(uwave_ns)]

    tb.init_safe_stop()
    plan, align_ns, seq_args = load_aligned(pulsegen_server, build_args,
                                            align_ns, local_plan)
    if plan is None:
        print("stream_load returned no timing; falling back to local "
              "arithmetic, which may not match what the hardware plays")
        plan = local_plan
        seq_args = build_args(align_ns)
    seq_args_string = tb.encode_seq_args(seq_args)

    # Disagreement is informative, not fatal -- the sequence's numbers are
    # used either way. Report the INPUTS, since the arithmetic is identical
    # on both sides and only an input can differ.
    if (plan["period_ns"], plan["ref_readout_ns"]) != (
            local_plan["period_ns"], local_plan["ref_readout_ns"]):
        print("NOTE: the sequence's timing differs from this routine's local "
              "estimate. Using the sequence's. Inputs:")
        print(f"      {'':14}{'sequence':>10}{'routine':>10}")
        for k, lbl in (("uwave_ns", "pi_pulse"), ("front_ns", "front"),
                       ("pol_ns", "pol"), ("gap_ns", "gap"),
                       ("readout_ns", "readout"), ("tail_ns", "tail")):
            print(f"      {lbl:<14}{plan.get(k, '?'):>10}"
                  f"{local_plan.get(k, '?'):>10}")
        print("      A delay difference usually means the pulse gen server "
              "cached its config at startup; restart it. A pi_pulse "
              "difference means the server is still running an old copy of "
              f"{SEQ_NAME} that ignores the uwave_ns argument.")

    spp = plan["samples_per_period"]
    period_ns = plan["period_ns"]
    template = build_template(plan)
    readout_ns = plan["readout_ns"]

    r0, r1 = window_slice(plan["ref_readout_ns"], readout_ns, spp)
    s0, s1 = window_slice(plan["sig_readout_ns"], readout_ns, spp)
    # Widen both readout windows by whole samples (window_pad = before,
    # after) to catch light that spills into the neighbouring samples.
    pre, post = (int(v) for v in window_pad)
    r0, r1 = max(r0 - pre, 0), min(r1 + post, spp)
    s0, s1 = max(s0 - pre, 0), min(s1 + post, spp)
    b0, b1 = window_slice(plan["base_start_ns"],
                          plan["base_end_ns"] - plan["base_start_ns"], spp)
    n_read = r1 - r0
    if n_read < 1:
        raise ValueError(
            f"readout_ns={readout_ns} starting at {plan['ref_readout_ns']} ns "
            f"contains no whole 1 us sample. Increase readout_ns to >= 2000."
        )
    if n_read == 1:
        print(f"NOTE: readout_ns={readout_ns} gives only one 1 us sample per "
              f"window. It will work, but SNR grows as sqrt(samples) and "
              f"there is no margin against timing jitter; try 2000-3000 ns.")

    # Background noise: n_read dark samples at the end of the dark window,
    # differenced period-to-period (see dark_null_slice).  If an old
    # sequence left the dark window shorter than the readout, fewer
    # samples are used and the result is rescaled assuming white noise.
    n0, n1 = dark_null_slice(b0, b1, n_read)
    n_null = n1 - n0
    if n_null < 1:
        raise ValueError(f"dark window [{b0}:{b1}] holds no whole sample; "
                         f"is {SEQ_NAME} on the server up to date?")
    null_scale = float(np.sqrt(n_null / n_read))
    if n_null < n_read:
        print(f"NOTE: dark window holds only {n_null} of the {n_read} samples "
              f"the noise floor needs; rescaling assuming white noise "
              f"(dark noise is then approximate).")

    # -------------------- Arm sizing --------------------
    # An arm is bounded from above by clock drift (max_capture_s) and by the
    # DAQ buffer -- but also, obviously, by how many reps were actually
    # asked for. Omitting that last bound made a num_reps=500 request
    # capture a full-length 3225-rep arm and take 6x longer than requested.
    reps_per_arm = int(max(4, min(
        max_capture_s * 1e9 / period_ns,
        daq_buffer_samples / spp - 2,
        int(num_reps),
    )))
    arm_samples = (reps_per_arm + 2) * spp
    arms_per_run = int(max(1, np.ceil(int(num_reps) / reps_per_arm)))

    print(f"period {period_ns} ns ({spp} samples); align_ns={align_ns}")
    print(f"readout {readout_ns} ns -> samples [{r0}:{r1}] ref, "
          f"[{s0}:{s1}] sig, [{b0}:{b1}] dark, [{n0}:{n1}] dark-noise "
          f"({n_read} readout samples)")
    print(f"{reps_per_arm} reps/arm ({arm_samples * 1e-6:.3f} s), "
          f"{arms_per_run} arms/run, {num_runs} runs")
    if arm_samples > 20_000:
        print(f"NOTE: each arm transfers {arm_samples} samples. "
              f"triggered_KEIT_daq6510.py currently has "
              f"USE_BINARY_TRANSFER = False, so this comes back as ASCII "
              f"(and fetch() pulls READ,REL, so twice that many numbers). "
              f"Expect the transfer to dominate the {arm_samples * 1e-6:.2f} s "
              f"of acquisition. Setting USE_BINARY_TRANSFER = True in that "
              f"server is the single biggest speedup available here.")
    if int(num_runs) < 2:
        print("NOTE: num_runs=1 gives no run-to-run scatter, so the reported "
              "error bars will be NaN. Use num_runs>=3.")

    # -------------------- Storage --------------------
    tot = dict(n=0, d_sum=0.0, d_sumsq=0.0, ref_sum=0.0, sig_sum=0.0,
               base_sum=0.0)
    null = dict(n=0, s=0.0, ss=0.0)   # background-noise estimator
    run_results = []
    diffs_kept = []
    nulls_kept = []
    period_avg = np.zeros(spp)
    period_avg_n = 0
    drift_warnings = 0

    try:
        for run_ind in range(int(num_runs)):
            if tb.safe_stop():
                break
            print(f"\nRun {run_ind + 1}/{num_runs}")

            if optimize_between_runs:
                try:
                    targeting.compensate_for_drift(nv_sig, no_crash=True)
                except Exception:
                    traceback.print_exc()

            # reset_cfm inside drift compensation drops the MW state
            sig_gen.set_amp(uwave_power_dbm)
            sig_gen.set_freq(uwave_freq_ghz)
            sig_gen.uwave_on()
            pulsegen_server.stream_load(SEQ_NAME, seq_args_string)

            run = dict(n=0, d_sum=0.0, d_sumsq=0.0, ref_sum=0.0, sig_sum=0.0,
                       base_sum=0.0)

            reps_done = 0
            for arm_ind in range(arms_per_run):
                if tb.safe_stop():
                    break

                # Shorten the final arm rather than overshooting to the next
                # whole multiple of reps_per_arm.
                this_reps = min(reps_per_arm, int(num_reps) - reps_done)
                if this_reps < 1:
                    break
                this_samples = (this_reps + 2) * spp

                # arm() returns only once the trigger model is out of IDLE,
                # so the streamer can be started right after it -- no sleep,
                # and no risk of losing the opening edge.
                daq_arm(dig, this_samples)
                pulsegen_server.stream_start(int(this_reps + 4))
                flat = daq_read(dig, this_samples)
                if flat is None:
                    print(f"  arm {arm_ind}: capture failed, skipping")
                    continue

                if pd_sign is None:
                    pd_sign = detect_sign(flat, plan, template)
                    print(f"  PD sign detected: {pd_sign:+d}")

                periods, k, stable = analyze_arm(flat, plan, template, pd_sign)
                if not stable:
                    drift_warnings += 1
                    print(f"  arm {arm_ind}: phase slipped mid-arm -- lower "
                          f"max_capture_s (now {max_capture_s} s)")

                ref = periods[:, r0:r1].mean(axis=1)
                sig = periods[:, s0:s1].mean(axis=1)
                base = periods[:, b0:b1].mean(axis=1)
                d = ref - sig     # PD offset cancels here; do not subtract base

                # Same estimator in the dark: consecutive periods only, so
                # never across an arm boundary.
                dk = periods[:, n0:n1].mean(axis=1)
                dn = (dk[:-1] - dk[1:]) * null_scale
                null["n"] += dn.size
                null["s"] += float(dn.sum())
                null["ss"] += float((dn ** 2).sum())
                if len(nulls_kept) * max(dn.size, 1) < keep_diffs:
                    nulls_kept.append(dn)

                for acc in (run, tot):
                    acc["n"] += d.size
                    acc["d_sum"] += float(d.sum())
                    acc["d_sumsq"] += float((d ** 2).sum())
                    acc["ref_sum"] += float(ref.sum())
                    acc["sig_sum"] += float(sig.sum())
                    acc["base_sum"] += float(base.sum())

                if len(diffs_kept) * d.size < keep_diffs:
                    diffs_kept.append(d)
                period_avg += periods.sum(axis=0)
                period_avg_n += periods.shape[0]
                reps_done += periods.shape[0]

            res = contrast_and_snr(run["n"], run["d_sum"], run["d_sumsq"],
                                   run["ref_sum"], run["sig_sum"],
                                   run["base_sum"] / max(run["n"], 1))
            run_results.append(res)
            if np.isfinite(res["contrast"]):
                print(f"  contrast = {100 * res['contrast']:.3f}%   "
                      f"SNR/rep = {res['snr_per_rep']:.4f}   "
                      f"({res['num_reps']} reps)")
            else:
                print("  run produced no usable data")

    finally:
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        vsg["pi_pulse"] = orig_pi_pulse
        tb.reset_cfm()

    # -------------------- Final --------------------
    baseline = tot["base_sum"] / max(tot["n"], 1)
    final = contrast_and_snr(tot["n"], tot["d_sum"], tot["d_sumsq"],
                             tot["ref_sum"], tot["sig_sum"], baseline)
    period_avg = period_avg / max(period_avg_n, 1)

    run_c = np.array([r["contrast"] for r in run_results], dtype=float)
    run_s = np.array([r["snr_per_rep"] for r in run_results], dtype=float)
    n_ok = int(np.isfinite(run_c).sum())
    c_err = (float(np.nanstd(run_c, ddof=1) / np.sqrt(n_ok))
             if n_ok > 1 else np.nan)
    s_err = (float(np.nanstd(run_s, ddof=1) / np.sqrt(n_ok))
             if n_ok > 1 else np.nan)

    # Background noise (dark - dark, same estimator as ref - sig) and the
    # split of the measured noise into electronic and light-induced parts.
    null_mean = null["s"] / max(null["n"], 1)
    dark_noise_v = (float(np.sqrt(max(
        (null["ss"] - null["n"] * null_mean ** 2) / (null["n"] - 1), 0.0)))
        if null["n"] > 1 else np.nan)
    budget = noise_budget(final["diff_std"], dark_noise_v,
                          final["ref_mean"] - baseline,
                          final["sig_mean"] - baseline,
                          n_read, tia_gain_v_per_a)

    diffs = np.concatenate(diffs_kept) if diffs_kept else np.array([])
    nulls = np.concatenate(nulls_kept) if nulls_kept else np.array([])

    # -------------------- Plot --------------------
    fig = None
    if do_plot:
        fig, (ax_tr, ax_h, ax_r) = plt.subplots(3, 1, figsize=(8, 11))
        fig.suptitle(f"PD spin contrast -- {getattr(nv_sig, 'name', 'nv')}")

        # The essential diagnostic: were the right samples read?
        ax_tr.plot(np.arange(spp), period_avg, drawstyle="steps-mid",
                   color="k", lw=1.2)
        for (a, b, lbl, col) in ((r0, r1, "ref", "tab:blue"),
                                 (s0, s1, "sig", "tab:red"),
                                 (b0, b1, "dark", "tab:gray")):
            ax_tr.axvspan(a - 0.5, b - 0.5, alpha=0.20, color=col, label=lbl)
        ax_tr.axvspan(n0 - 0.5, n1 - 0.5, fill=False, hatch="///",
                      edgecolor="dimgray", lw=0.8, label="dark noise")
        ax_tr.set_xlabel("Sample within period (us from trigger)")
        ax_tr.set_ylabel("PD (V)")
        ax_tr.legend(loc="best", fontsize=8)
        ax_tr.grid(True, linestyle="--", alpha=0.4)

        if diffs.size:
            both = np.concatenate([diffs, nulls]) if nulls.size else diffs
            bins = (np.linspace(both.min(), both.max(), 81)
                    if both.max() > both.min() else 80)
            ax_h.hist(diffs, bins=bins, color="darkorange", alpha=0.8,
                      label="ref - sig")
            if nulls.size:
                # Same estimator with the light off: the gap between the two
                # widths is the noise the light itself adds.
                ax_h.hist(nulls, bins=bins, color="dimgray", alpha=0.45,
                          label=f"dark - dark (std = {dark_noise_v:.4g} V)")
            ax_h.axvline(0, color="k", lw=1)
            ax_h.axvline(final["diff_mean"], color="tab:blue", lw=1.5,
                         label=f"mean = {final['diff_mean']:.4g} V")
            ax_h.axvspan(final["diff_mean"] - final["diff_std"],
                         final["diff_mean"] + final["diff_std"],
                         color="tab:blue", alpha=0.15,
                         label=f"std = {final['diff_std']:.4g} V")
            ax_h.set_xlabel("Per-rep difference of window means  (V)")
            ax_h.set_ylabel("Reps")
            ax_h.legend(loc="best", fontsize=8)
            ax_h.grid(True, linestyle="--", alpha=0.4)

        idx = np.arange(1, len(run_results) + 1)
        ax_r.errorbar(idx, 100 * run_c, fmt="o-", color="steelblue",
                      label="contrast")
        if np.isfinite(final["contrast"]):
            ax_r.axhline(100 * final["contrast"], color="steelblue", ls=":",
                         alpha=0.7)
        ax_r.set_xlabel("Run")
        ax_r.set_ylabel("Contrast (%)")
        ax_r2 = ax_r.twinx()
        ax_r2.plot(idx, run_s, "s--", color="seagreen", alpha=0.7,
                   label="SNR/rep")
        ax_r2.set_ylabel("SNR per rep")
        ax_r.grid(True, linestyle="--", alpha=0.4)
        ax_r.legend(loc="upper left", fontsize=8)
        ax_r2.legend(loc="upper right", fontsize=8)
        plt.tight_layout()

    # -------------------- Save --------------------
    ts = dm.get_time_stamp()
    file_path = dm.get_file_path(__file__, ts, getattr(nv_sig, "name", "nv"))
    raw_data = {
        "timestamp": ts,
        "nv_sig": nv_sig,
        "sequence": SEQ_NAME,
        "contrast": final["contrast"],
        "contrast_err": c_err,
        "snr_per_rep": final["snr_per_rep"],
        "snr_per_rep_err": s_err,
        "snr_total": final["snr_total"],
        "ref_mean_v": final["ref_mean"],
        "sig_mean_v": final["sig_mean"],
        "baseline_v": float(baseline),
        "ref_above_dark_v": final["ref_mean"] - float(baseline),
        "diff_mean_v": final["diff_mean"],
        "diff_std_v": final["diff_std"],
        "num_reps_total": final["num_reps"],
        "run_contrast": run_c.tolist(),
        "run_snr_per_rep": run_s.tolist(),
        "period_avg_v": period_avg.tolist(),
        "ref_slice": [int(r0), int(r1)],
        "sig_slice": [int(s0), int(s1)],
        "dark_slice": [int(b0), int(b1)],
        "period_ns": int(period_ns),
        "samples_per_period": int(spp),
        "readout_ns": int(readout_ns),
        "readout_samples_used": int(n_read),
        "window_pad": [int(pre), int(post)],
        "pol_ns": int(pol_ns),
        "gap_ns": int(gap_ns),
        "tail_ns": int(tail_ns),
        "align_ns": int(align_ns),
        "uwave_ns": int(uwave_ns),
        "num_reps": int(num_reps),
        "num_runs": int(num_runs),
        "reps_per_arm": int(reps_per_arm),
        "uwave_ind": int(uwave_ind),
        "uwave_freq_ghz": uwave_freq_ghz,
        "uwave_power_dbm": uwave_power_dbm,
        "pd_sign": int(pd_sign) if pd_sign is not None else None,
        "drift_warnings": int(drift_warnings),
        "optimize_between_runs": bool(optimize_between_runs),
        # Background, measured in-sequence (dark window) -- no manual offset
        "offset_v": float(offset_v),
        "dark_noise_v": dark_noise_v,          # electronic floor, std(dark-dark)
        "dark_noise_slice": [int(n0), int(n1)],
        "dark_noise_pairs": int(null["n"]),
        "light_noise_v": budget["light_v"],    # sqrt(diff_std^2 - dark^2)
        "dark_var_frac": budget["dark_var_frac"],
        "tia_gain_v_per_a": (float(tia_gain_v_per_a)
                             if tia_gain_v_per_a else None),
        "shot_noise_v": budget["shot_v"],
        "noise_over_shot": budget["x_shot"],
    }
    dm.save_raw_data(raw_data, file_path)
    if fig is not None:
        dm.save_figure(fig, file_path)
    print(f"\nSaved to {file_path}")

    # -------------------- Summary --------------------
    print("\n" + "=" * 62)
    print("PD SPIN CONTRAST / SNR")
    print("=" * 62)
    print(f"  readout            {readout_ns} ns "
          f"({n_read} samples used, window_pad={pre},{post})")
    print(f"  reps               {final['num_reps']} "
          f"over {len(run_results)} run(s)")
    print(f"  ref  (above dark)  {final['ref_mean'] - baseline:.6f} V")
    print(f"  sig  (above dark)  {final['sig_mean'] - baseline:.6f} V")
    inv = " (sign-inverted; only ref-dark and sig-dark are meaningful)" \
        if pd_sign == -1 else ""
    print(f"  dark level         {baseline:.6f} V{inv}  (in-sequence)")
    print("-" * 62)
    if np.isfinite(c_err):
        print(f"  contrast           {100 * final['contrast']:.3f} "
              f"+/- {100 * c_err:.3f} %")
        print(f"  SNR per rep        {final['snr_per_rep']:.4f} "
              f"+/- {s_err:.4f}")
    else:
        print(f"  contrast           {100 * final['contrast']:.3f} %")
        print(f"  SNR per rep        {final['snr_per_rep']:.4f}")
    print(f"  SNR whole dataset  {final['snr_total']:.1f}   "
          f"(compare to the APD routine's number)")
    print("-" * 62)
    print("  NOISE per rep (std of the same two-window difference)")
    print(f"  total   ref - sig      {final['diff_std']:.4g} V")
    if np.isfinite(dark_noise_v):
        print(f"  dark    electronics    {dark_noise_v:.4g} V   "
              f"({100 * budget['dark_var_frac']:.0f}% of variance)")
        print(f"  light   shot + laser   {budget['light_v']:.4g} V")
    if np.isfinite(budget["shot_v"]):
        print(f"  shot-noise floor       {budget['shot_v']:.4g} V   "
              f"(total {budget['x_shot']:.2f}x, light part "
              f"{budget['light_v'] / budget['shot_v']:.2f}x)")
    if np.isfinite(budget["dark_var_frac"]):
        if budget["dark_var_frac"] > 0.5:
            print("  -> electronics-limited: TIA/DAQ noise dominates")
        else:
            print("  -> light-limited: shot/laser noise dominates; the "
                  "TIA/DAQ are not the bottleneck")
    if drift_warnings:
        print(f"  WARNING: {drift_warnings} arm(s) slipped phase mid-capture; "
              f"lower max_capture_s and re-run")
    print("=" * 62)

    if do_plot and fig is not None:
        plt.show(block=False)
        plt.pause(0.5)

    return raw_data