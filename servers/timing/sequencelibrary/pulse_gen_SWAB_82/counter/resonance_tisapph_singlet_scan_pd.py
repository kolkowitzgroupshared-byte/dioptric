# # -*- coding: utf-8 -*-
# """
# Ti:sapph singlet scan sequence for ANALOG photodiode readout with a Keithley
# DAQ6510 in DIGITIZE mode (1 MS/s, 1 us aperture).

# PD/DAQ counterpart of resonance_tisapph_singlet_scan.py.  The four-experiment
# structure is unchanged.  In the default gate order (pattern A):

#     gate 0 = ms0,  Ti:sapph OFF
#     gate 1 = ms0,  Ti:sapph ON
#     gate 2 = ms1,  Ti:sapph OFFa
#     gate 3 = ms1,  Ti:sapph ON

# The Ti:sapph position within each pair is now selectable, and can alternate
# between repetitions -- see note 7 and the ALT_* block.  In every order the
# Ti:sapph is LOW during the readout pulse, as in the APD version: it probes,
# then turns off, then you read out.


# WHAT IS DIFFERENT FROM THE APD VERSION, AND WHY
# -----------------------------------------------
# 1.  ONE DAQ TRIGGER EDGE PER GATE (four per repetition), replacing the APD
#     gate.  Each edge starts a short contiguous burst that straddles one
#     readout pulse.  This is possible here -- and was NOT possible for
#     spin contrast -- purely because of the timescale: the gates are about
#     one PROBE apart (~1 ms at the default probe_ns), and the DAQ's trigger
#     model has ample time to return to WAIT between them.  At the ~31 us
#     period of spin_contrast_simple_pd.py it did not, which is why that file
#     has to arm once and free-run through thousands of repetitions and then
#     recover the phase by cross-correlation.

#     Nothing of that machinery is needed here.  The hardware puts each burst
#     where you asked for it.  There is no folding, no phase search, no
#     sign-then-phase ordering problem, and no need for a period that is a
#     whole number of microseconds.

#     THE CROSSOVER MATTERS IF YOU SHORTEN THE PROBE.  Gate spacing is
#     block_ns ~= probe_ns.  Somewhere below roughly 100 us of gate spacing
#     the trigger model will stop keeping up and edges will be dropped.  The
#     failure is loud (the routine's capture comes back short and the arm is
#     discarded), not silent, but if you push probe_ns that low you will need
#     the free-running + fold approach from spin_contrast_simple_pd.py
#     instead.  check_gate_timing() in the routine measures where you are.

# 2.  THE BURST STRADDLES THE READOUT: it starts pre_ns BEFORE the readout
#     pulse and continues post_ns after it.  Three things come out of one
#     capture:

#         [0 : trig_guard]      the DAQ trigger pulse itself -- discarded
#         [trig_guard : n_pre]  pre-window, still inside the probe
#         [n_pre : ...]         the readout response
#         [... : end]           settled tail

#     The settled tail is the baseline.  The pre-window is a Ti:sapph LEAKAGE
#     DIAGNOSTIC -- see note 4.

# 3.  A BASELINE IS MANDATORY HERE, unlike in spin contrast.  Every metric in
#     this experiment is a RATIO:

#         spin_contrast = (ms0 - ms1) / ms0
#         response      = (on - off) / off

#     A photodiode reports V = signal + background.  The numerators are safe
#     (the background cancels), but the DENOMINATORS are not: you compute
#     (S)/(R+B) instead of S/R, and every contrast comes out compressed by
#     R/(R+B).  In spin_contrast_simple_pd.py the dark level cancelled twice
#     and offset_v was a genuine no-op; here it is load-bearing.  So each
#     burst carries its own baseline window and the routine subtracts it
#     per repetition, per gate.

# 4.  THE PRE-WINDOW MEASURES Ti:sapph LEAKAGE.  It sits in the last pre_ns of
#     the probe, so for gates 1 and 3 the Ti:sapph is still ON during it and
#     for gates 0 and 2 it is OFF.  Differencing those two levels is a direct,
#     in-situ measurement of how much 840-850 nm light reaches the diode.

#     This matters more for a photodiode than it did for a gated APD behind a
#     confocal pinhole and a filter stack.  Silicon is still responsive at
#     850 nm.  If leakage were to reach the READOUT window it would raise
#     ms0_on and ms1_on but not the OFF gates, which inflates both single-state
#     response curves while CANCELLING in delta_response -- so the headline
#     metric would look clean while the underlying numbers were wrong.  Here
#     the Ti:sapph is off before the readout starts, so the only route in is
#     the transimpedance amplifier's own decay time.  Which is exactly why
#     check_bandwidth() is a prerequisite, not a nicety.

# 5.  A REP PAD AT THE END OF THE PERIOD (rep_pad_ns).  The four gates are
#     otherwise evenly spaced, so a single spurious trigger edge would rotate
#     the gate assignment -- ms0_off silently becomes ms0_on -- while still
#     delivering exactly the expected number of readings.  Padding the end of
#     the period makes the gap from gate 3 to the next gate 0 measurably
#     longer than the others, so the routine can read the gate phase straight
#     out of the DAQ's relative timestamps.  Same idea as the end pad in
#     spin_contrast_simple_pd.py, for the same reason, and it costs ~0.5% of
#     the period.

# 6.  No sample-boundary alignment knob.  Each burst has its own sample grid
#     starting at its own trigger edge, so there is no global grid to align to
#     and align_ns has nothing to do.  What remains is a fixed trigger latency
#     common to every burst, which shifts where the readout lands WITHIN the
#     burst by a constant.  The routine finds that empirically from the
#     averaged burst rather than assuming an index, which is also why the
#     burst is captured wide.


# ON MAKING THE SEQUENCE SHORTER
# ------------------------------
#     block_ns = pol + transient + uwave + transient + probe + readout + tail

# At the default probe_ns = 1e6 that is 1,005,710 ns of which the probe is
# 1,000,000 -- 99.4%.  Shortening everything else to zero would buy 0.6%.
# The period is the probe, four times over, and nothing else is worth touching.

# The two levers that actually matter are therefore:
#   * probe_ns  -- run calibrate_probe_ns() in the routine to find how short
#                  the probe can be before the singlet response stops
#                  saturating.  This is a measurement, not a guess.
#   * num_reps  -- the ensemble needs far fewer repetitions than a single NV
#                  for the same SNR.  That is where the 18 h -> ~15 min came
#                  from, not from the sequence length.

# Note that dropping the probe from the OFF gates would halve the period and
# is WRONG: the OFF gates are the control, and they have to spend the same
# time between polarization and readout as the ON gates or they differ by
# T1 relaxation as well as by the Ti:sapph.


# 7.  THE TI:SAPPH GATE ORDER CAN ALTERNATE (alt_mode).  The ON gate of each
#     pair is always one block LATER than its OFF control, so a millisecond of
#     drift enters every single-state response with a fixed sign.  alt_mode=2
#     plays BOTH orders inside one period -- eight blocks, pattern A then
#     pattern B -- so consecutive repetitions see opposite drift signs and the
#     average is clean.  See the ALT_* block below for the full argument.

#     Alternating costs nothing: the period doubles but so does the number of
#     repetitions it delivers, so the time per repetition is unchanged.


# Args:
#     [pol_ns, probe_ns, readout_ns, uwave_ind, spin_pol_vkey, readout_vkey,
#      (pre_ns), (post_ns), (rep_pad_ns), (trig_trim_ns), (gap_ns),
#      (alt_mode), (uwave_ns)]

#     Indices 0-5 match the APD sequence exactly.  The rest are optional, and
#     are read BY POSITION -- a short list silently takes defaults for
#     everything past its end, so build it with the routine's
#     build_seq_args() rather than by hand:
#       pre_ns      capture this long before each readout   (default 5000)
#       post_ns     capture this long after each readout    (default 10000)
#       rep_pad_ns  end-of-period pad, see note 5           (default 10000)
#       trig_trim_ns  SUB-microsecond trigger trim, signed    (default 0)
#                   pre_ns can only move the trigger in whole 1 us samples;
#                   this moves it inside one, so a 1 us optical pulse can be
#                   centred in a sample rather than straddling two. Positive
#                   fires the trigger earlier. Must be within +/-1000 ns.
#       gap_ns      dark gap between the Ti:sapph switching off and the green
#                   readout starting                          (default 1000)
#                   pre_ns is grown automatically to stay longer than it, so
#                   the leakage window keeps reaching into the probe.
#       alt_mode    0 = Ti:sapph on gates 1,3 (pattern A, the original)
#                   1 = Ti:sapph on gates 0,2 (pattern B, reversed)
#                   2 = both, alternating every repetition   (default 0)
#       uwave_ns    MW pulse length; None -> pi_pulse from the virtual sig gen

# Returns a flat list of ints -- the full timing breakdown, so the routine
# places its windows from what the hardware is ACTUALLY playing rather than
# from its own copy of this arithmetic fed by a possibly-different config.
# The scalars come first (RETURN_SCALARS), then n_blocks readout starts and
# n_blocks trigger starts.  Read it with parse_return(), not by index.
# """

# from pulsestreamer import Sequence, OutputState
# import numpy as np

# from utils import tool_belt as tb
# from utils.constants import Digital, VirtualLaserKey

# LOW = Digital.LOW
# HIGH = Digital.HIGH

# SAMPLE_NS = 1000          # 1 us at 1 MS/s

# # Width of the DAQ trigger pulse.  The DAQ6510 rear-panel EXT TRIG input wants
# # a pulse comfortably wider than its own input filter; 100 ns (what the tagger
# # sample clock used) is too narrow.  A too-narrow pulse shows up as a capture
# # that returns ZERO readings -- it does NOT show up as arm() failing to leave
# # IDLE, because the trigger model leaves IDLE on :INIT before any edge arrives.
# TRIG_PULSE_NS = 2000

# # Dead time kept between the end of a burst and the next polarization pulse.
# GUARD_NS = 2000

# DEFAULT_PRE_NS = 5000
# DEFAULT_POST_NS = 10000
# DEFAULT_REP_PAD_NS = 10000
# # Sub-microsecond trim on the trigger position.  pre_ns can only move the
# # trigger in whole samples; this moves it inside one.  Needed because the
# # DAQ's own trigger latency is an unmeasured hardware constant -- if it is a
# # few hundred ns, a 1 us optical pulse straddles two samples instead of
# # sitting inside one.  calibrate_trigger_trim() in the routine measures it.
# DEFAULT_TRIG_TRIM_NS = 0

# # Dark gap between the Ti:sapph switching off and the green readout starting.
# # The APD version had none -- probe ran straight into readout -- which was
# # harmless behind a gated APD but not for a photodiode, where the only thing
# # separating probe light from signal is the amplifier's own decay time.
# #
# # It also EARNS its cost. With a gap, the pre-readout capture splits into two
# # windows that see different things:
# #     inside the probe : Ti:sapph ON for gates 1,3  -> leakage at full strength
# #     inside the gap   : Ti:sapph OFF for every gate -> leakage after gap_ns
# #                                                       of decay
# # Differencing ON and OFF gates in BOTH gives the decay directly, which is the
# # number that says whether any probe light survives to readout time. Without a
# # gap that measurement does not exist.
# DEFAULT_GAP_NS = 1000

# # The gate-to-gate spacing below which the DAQ trigger model is unlikely to
# # get back to WAIT in time.  Warned about, not enforced -- measure it with
# # check_gate_timing() rather than trusting this number.
# MIN_SAFE_GATE_SPACING_NS = 100_000

# # ----------------------------------------------------------------------
# # TI:SAPPH GATE ORDER, AND WHY IT IS WORTH ALTERNATING
# # ----------------------------------------------------------------------
# # The four gates are SEQUENTIAL: gate 1 happens one whole block (~1 ms) after
# # gate 0.  So in the fixed pattern A the Ti:sapph-ON gate is always LATER in
# # time than its OFF control, and any drift over that millisecond -- green
# # power drooping, PD baseline wandering, the amplifier warming -- enters
# #
# #     ms0_response = (ms0_on - ms0_off) / ms0_off
# #
# # with a FIXED SIGN.  A 0.1% droop across a block is indistinguishable from a
# # 0.1% Ti:sapph response, and the measured effect here is only ~0.23%.
# #
# # Pattern B puts the Ti:sapph on the EARLY gate of each pair instead, which
# # flips the sign of the drift term while leaving the physics alone:
# #
# #     pattern A   gate 0,1,2,3 = ms0_off, ms0_on,  ms1_off, ms1_on
# #     pattern B   gate 0,1,2,3 = ms0_on,  ms0_off, ms1_on,  ms1_off
# #
# #     resp(A) = true + leakage + drift
# #     resp(B) = true + leakage - drift
# #
# # so (A+B)/2 recovers the drift-free response and (A-B)/2 MEASURES the drift.
# # That second number is not a by-product; it is the thing that tells leakage
# # and drift apart, because leakage follows the Ti:sapph (it swaps with the
# # pattern) while drift follows the clock (it does not).
# #
# # NOTE what does NOT need this: delta_response and delta_spin_contrast are
# # differences of two same-signed drift terms, so they already cancel it to
# # first order.  What alternating fixes is the SINGLE-STATE numbers -- resp0,
# # resp1, spin_contrast_off, spin_contrast_on -- which currently carry the
# # drift undiluted.
# # SWAPPING THE TI:SAPPH IS NOT THE WHOLE STORY.  It cancels the drift in the
# # RESPONSES, where ON and OFF are one block apart inside a pair.  It does
# # nothing for the SPIN CONTRASTS,
# #
# #     spin_contrast = (ms0 - ms1) / ms0
# #
# # because ms0 and ms1 are two blocks apart and the Ti:sapph swap moves both
# # of them together.  Cancelling that needs the MW order swapped as well, which
# # is an independent second alternation.  Mode 3 runs the full four-pattern
# # cycle and cancels drift in everything; mode 2 is the cheaper half of it.
# #
# # Patterns are DEFINED by the gate they play, and the MW/Ti:sapph trains are
# # derived from those labels -- so a pattern can never disagree with its name.
# ALT_FIXED_A = 0     # ms0_off, ms0_on,  ms1_off, ms1_on   (original wiring)
# ALT_FIXED_B = 1     # ms0_on,  ms0_off, ms1_on,  ms1_off  (Ti:sapph swapped)
# ALT_FIXED_C = 2     # ms1_off, ms1_on,  ms0_off, ms0_on   (MW swapped)
# ALT_FIXED_D = 3     # ms1_on,  ms1_off, ms0_on,  ms0_off  (both swapped)
# ALT_PER_REP = 4     # A,B alternating          --  8 blocks, 2 reps/period
# ALT_FULL_CYCLE = 5  # A,B,C,D alternating      -- 16 blocks, 4 reps/period

# PATTERN_LABELS = {
#     ALT_FIXED_A: ("ms0_off", "ms0_on", "ms1_off", "ms1_on"),
#     ALT_FIXED_B: ("ms0_on", "ms0_off", "ms1_on", "ms1_off"),
#     ALT_FIXED_C: ("ms1_off", "ms1_on", "ms0_off", "ms0_on"),
#     ALT_FIXED_D: ("ms1_on", "ms1_off", "ms0_on", "ms0_off"),
# }
# # Which four-block groups each mode plays, in order.
# ALT_GROUPS = {
#     ALT_FIXED_A: (ALT_FIXED_A,),
#     ALT_FIXED_B: (ALT_FIXED_B,),
#     ALT_FIXED_C: (ALT_FIXED_C,),
#     ALT_FIXED_D: (ALT_FIXED_D,),
#     ALT_PER_REP: (ALT_FIXED_A, ALT_FIXED_B),
#     ALT_FULL_CYCLE: (ALT_FIXED_A, ALT_FIXED_B, ALT_FIXED_C, ALT_FIXED_D),
# }
# # MW HIGH selects ms1; Ti:sapph HIGH is the "on" half of each pair.  Both read
# # straight off the labels, so the hardware cannot drift from the naming.
# MW_PATTERN = {k: tuple(s.startswith("ms1") for s in v)
#               for k, v in PATTERN_LABELS.items()}
# TISAPPH_PATTERN = {k: tuple(s.endswith("_on") for s in v)
#                    for k, v in PATTERN_LABELS.items()}

# # Scalar fields, always present and always in this order.  The readout and
# # trigger start times follow, n_blocks of each -- variable length, which is
# # why n_blocks is a scalar and has to be read before them.
# RETURN_SCALARS = (
#     "period_ns", "block_ns", "front_ns", "pol_ns", "transient_ns",
#     "uwave_ns", "probe_ns", "readout_ns", "tail_ns", "rep_pad_ns",
#     "pre_ns", "post_ns", "burst_samples", "trig_guard_samples",
#     "trig_trim_ns", "gap_ns", "probe_window_samples",
#     "n_blocks", "alt_mode",
# )


# def parse_return(ret):
#     """Flat int list from get_seq() -> dict.  Use this instead of positional
#     indexing; the readout/trigger arrays are variable length."""
#     vals = [int(v) for v in list(ret)]
#     if len(vals) < len(RETURN_SCALARS):
#         raise ValueError(
#             f"sequence returned {len(vals)} values, fewer than the "
#             f"{len(RETURN_SCALARS)} scalars -- mismatched file revisions")
#     out = dict(zip(RETURN_SCALARS, vals))
#     n = out["n_blocks"]
#     rest = vals[len(RETURN_SCALARS):]
#     if len(rest) != 2 * n:
#         raise ValueError(
#             f"sequence returned {len(rest)} start times, expected {2 * n} "
#             f"for n_blocks={n}")
#     out["readout_starts_ns"] = rest[:n]
#     out["trig_starts_ns"] = rest[n:]
#     return out


# # Kept so anything that imported the old name still resolves.  It describes
# # the 4-block case only; parse_return() is the general reader.
# RETURN_LAYOUT = RETURN_SCALARS + tuple(
#     f"readout{i}_ns" for i in range(4)) + tuple(
#     f"trig{i}_ns" for i in range(4))


# def _as_int(name, value):
#     try:
#         value = int(value)
#     except Exception:
#         raise TypeError(f"{name} must be int-like, got {value!r}")
#     if value < 0:
#         raise ValueError(f"{name} must be >= 0, got {value}")
#     return value


# def _vkey_from_arg(x):
#     """Accept a VirtualLaserKey, its NAME, or its VALUE.

#     Both spellings really do turn up.  A routine that passes the enum directly
#     gets flattened by LabRAD to the enum's VALUE ("spin_readout"), while a
#     routine that passes a literal gets the NAME ("SPIN_READOUT").
#     VirtualLaserKey[...] only resolves names, so it must not be the only
#     lookup or one of the two callers dies with a bare KeyError.
#     """
#     if isinstance(x, VirtualLaserKey):
#         return x
#     if isinstance(x, int):
#         return VirtualLaserKey(x)
#     if isinstance(x, str):
#         name = x.split(".")[-1]
#         for lookup in (
#             lambda: VirtualLaserKey[name],           # exact name
#             lambda: VirtualLaserKey[name.upper()],   # case-insensitive name
#             lambda: VirtualLaserKey(x),              # exact value
#             lambda: VirtualLaserKey(name),           # value, dotted form
#         ):
#             try:
#                 return lookup()
#             except (KeyError, ValueError):
#                 continue
#         raise KeyError(
#             f"{x!r} is not a VirtualLaserKey name or value. "
#             f"Names: {[k.name for k in VirtualLaserKey]}. "
#             f"Values: {[k.value for k in VirtualLaserKey]}."
#         )
#     raise TypeError(f"Bad virtual laser key: {x!r}")


# def _clean(train):
#     """Drop zero-length entries and merge neighbours at the same level.

#     front_buffer - delay is 0 whenever one channel holds the largest delay,
#     so zero-length entries happen constantly and some pulse streamer firmware
#     rejects them.
#     """
#     out = []
#     for dur, lvl in train:
#         dur = int(dur)
#         if dur <= 0:
#             continue
#         if out and out[-1][1] == lvl:
#             out[-1] = (out[-1][0] + dur, lvl)
#         else:
#             out.append((dur, lvl))
#     return out


# def _check_train(name, train, period_ns):
#     """Every channel must span exactly one period, or the pulse streamer
#     silently stretches/truncates the loop and every burst drifts."""
#     total = sum(int(d) for d, _ in train)
#     if total != int(period_ns):
#         raise ValueError(
#             f"{name} train spans {total} ns but the period is {period_ns} ns "
#             f"(off by {total - int(period_ns):+d})"
#         )
#     return train


# def plan_timing(pol_ns, probe_ns, readout_ns, uwave_ns, transient_ns,
#                 meas_buffer_ns, uwave_delay_ns, spin_pol_delay_ns,
#                 readout_delay_ns, tisapph_delay_ns,
#                 pre_ns=DEFAULT_PRE_NS, post_ns=DEFAULT_POST_NS,
#                 rep_pad_ns=DEFAULT_REP_PAD_NS,
#                 trig_trim_ns=DEFAULT_TRIG_TRIM_NS,
#                 gap_ns=DEFAULT_GAP_NS,
#                 alt_mode=ALT_FIXED_A):
#     """All sequence arithmetic in one pure function, no hardware, no config.

#     The routine keeps its own copy of this and cross-checks the results, so a
#     change here that is not mirrored there shows up immediately instead of as
#     a quietly mis-placed readout window.

#     All times are nanoseconds in the LIGHT frame -- i.e. measured from
#     front_buffer, after delay compensation -- which is the frame the DAQ
#     trigger lives in too, since the trigger line has no delay of its own.
#     """
#     pol_ns = _as_int("pol_ns", pol_ns)
#     probe_ns = _as_int("probe_ns", probe_ns)
#     readout_ns = _as_int("readout_ns", readout_ns)
#     uwave_ns = _as_int("uwave_ns", uwave_ns)
#     transient_ns = _as_int("transient_ns", transient_ns)
#     meas_buffer_ns = _as_int("meas_buffer_ns", meas_buffer_ns)
#     rep_pad_ns = _as_int("rep_pad_ns", rep_pad_ns)

#     # pre/post define the burst layout, so they must be whole samples or the
#     # dark and readout windows land at inconsistent sub-sample phases.
#     pre_ns = _as_int("pre_ns", pre_ns)
#     post_ns = _as_int("post_ns", post_ns)
#     pre_ns += (-pre_ns) % SAMPLE_NS
#     post_ns += (-post_ns) % SAMPLE_NS

#     # Signed, and deliberately NOT rounded -- that is its whole purpose.
#     trig_trim_ns = int(trig_trim_ns)
#     if abs(trig_trim_ns) >= SAMPLE_NS:
#         raise ValueError(
#             f"trig_trim_ns={trig_trim_ns} is a whole sample or more; use "
#             f"pre_ns for that and keep the trim inside +/-{SAMPLE_NS} ns")

#     # Whole samples, so the gap lands on a burst-sample boundary and the
#     # probe / gap windows can be separated by index.
#     gap_ns = _as_int("gap_ns", gap_ns)
#     gap_ns += (-gap_ns) % SAMPLE_NS

#     # The capture must reach back PAST the gap into the probe, or the leakage
#     # window sits where the Ti:sapph is already off for every gate and reads a
#     # false zero -- worse than not measuring it. Keep at least 2 samples of
#     # probe beyond the trigger-pulse guard.
#     trig_guard_samples = int(np.ceil(TRIG_PULSE_NS / SAMPLE_NS))
#     need = gap_ns + (trig_guard_samples + 2) * SAMPLE_NS
#     if pre_ns < need:
#         print(f"[singlet_scan_pd] pre_ns {pre_ns} -> {need} so the leakage "
#               f"window still reaches into the probe past the {gap_ns} ns gap")
#         pre_ns = need

#     # Gate order.  Mode 2 puts BOTH patterns in one period, so a single
#     # streamer loop plays two experimental repetitions -- alternation happens
#     # in hardware, with no reloading and no extra time.
#     alt_mode = int(alt_mode)
#     if alt_mode not in ALT_GROUPS:
#         raise ValueError(
#             f"alt_mode must be one of {sorted(ALT_GROUPS)}; got {alt_mode}. "
#             f"0-3 are fixed orders, {ALT_PER_REP} alternates the Ti:sapph, "
#             f"{ALT_FULL_CYCLE} alternates the Ti:sapph and the microwave.")
#     groups = ALT_GROUPS[alt_mode]
#     use_mw, use_tis = [], []
#     for g in groups:
#         use_mw.extend(MW_PATTERN[g])
#         use_tis.extend(TISAPPH_PATTERN[g])
#     n_blocks = len(use_mw)
#     reps_per_period = n_blocks // 4

#     front = int(max(uwave_delay_ns, spin_pol_delay_ns,
#                     readout_delay_ns, tisapph_delay_ns))

#     # The burst has to finish before the next block's polarization pulse, so
#     # the tail is widened if meas_buffer alone is not long enough to hold it.
#     tail_ns = max(meas_buffer_ns, post_ns + GUARD_NS)

#     block_ns = (pol_ns + transient_ns + uwave_ns + transient_ns
#                 + probe_ns + gap_ns + readout_ns + tail_ns)
#     period_ns = front + n_blocks * block_ns + rep_pad_ns

#     # Offset of the readout pulse within a block
#     readout_in_block = (pol_ns + transient_ns + uwave_ns + transient_ns
#                         + probe_ns + gap_ns)

#     readout_starts = [front + b * block_ns + readout_in_block
#                       for b in range(n_blocks)]
#     # Positive trim fires the trigger EARLIER, so the flash lands later
#     # within the burst. Same sense as pre_ns, just finer.
#     trig_starts = [r - pre_ns - trig_trim_ns for r in readout_starts]

#     # The burst spans pre + readout + post, rounded up to whole samples.
#     readout_samples = int(np.ceil(readout_ns / SAMPLE_NS))
#     burst_samples = (pre_ns // SAMPLE_NS) + readout_samples + (post_ns // SAMPLE_NS)


#     return {
#         "front_ns": front,
#         "block_ns": block_ns,
#         "period_ns": period_ns,
#         "pol_ns": pol_ns,
#         "transient_ns": transient_ns,
#         "uwave_ns": uwave_ns,
#         "probe_ns": probe_ns,
#         "readout_ns": readout_ns,
#         "tail_ns": tail_ns,
#         "meas_buffer_ns": meas_buffer_ns,
#         "rep_pad_ns": rep_pad_ns,
#         "pre_ns": pre_ns,
#         "post_ns": post_ns,
#         "trig_trim_ns": trig_trim_ns,
#         "gap_ns": gap_ns,
#         # Burst samples before this index are inside the PROBE (Ti:sapph on
#         # for gates 1,3); from here to n_pre is inside the GAP (off for all).
#         "probe_window_samples": int((pre_ns - gap_ns) // SAMPLE_NS),
#         "burst_samples": int(burst_samples),
#         "trig_guard_samples": trig_guard_samples,
#         "readout_starts_ns": readout_starts,
#         "trig_starts_ns": trig_starts,
#         "gate_spacing_ns": block_ns,
#         # Gate phase marker: the gap from the LAST gate of a period to the
#         # first gate of the next is longer than the gaps within it by exactly
#         # this much, so the routine can read the phase off the timestamps.
#         "rep_boundary_extra_ns": front + rep_pad_ns,
#         "alt_mode": alt_mode,
#         "n_blocks": n_blocks,
#         # How many experimental repetitions one streamer period plays: 1 in
#         # the fixed modes, 2 when alternating.
#         "reps_per_period": reps_per_period,
#         # Which Ti:sapph pattern each four-block group uses, in order.
#         "group_patterns": list(groups),
#         "block_use_mw": use_mw,
#         "block_use_tisapph": use_tis,
#     }


# ARG_NAMES = (
#     "pol_ns", "probe_ns", "readout_ns", "uwave_ind", "spin_pol_vkey",
#     "readout_vkey", "pre_ns", "post_ns", "rep_pad_ns", "trig_trim_ns",
#     "gap_ns", "alt_mode", "uwave_ns",
# )


# def _unpack_args(args):
#     """Positional args -> named values.

#     Optional entries are read BY INDEX, so a caller that builds a short list
#     silently gets defaults for everything past its end.  That has bitten this
#     file before: a 10-item list drops gap_ns.  Build the list with the
#     routine's build_seq_args() rather than by hand.
#     """
#     args = list(args)
#     if len(args) < 6:
#         raise ValueError(
#             f"args must be [{', '.join(ARG_NAMES[:6])}] followed by the "
#             f"optional [{', '.join(ARG_NAMES[6:])}]; got {len(args)} entries"
#         )

#     def _opt(i, default):
#         if len(args) > i and args[i] is not None:
#             return int(args[i])
#         return default

#     (pol_ns, probe_ns, readout_ns, uwave_ind,
#      spin_pol_vkey, readout_vkey) = args[:6]
#     pre_ns = _opt(6, DEFAULT_PRE_NS)
#     post_ns = _opt(7, DEFAULT_POST_NS)
#     rep_pad_ns = _opt(8, DEFAULT_REP_PAD_NS)
#     trig_trim_ns = _opt(9, DEFAULT_TRIG_TRIM_NS)   # may be negative
#     gap_ns = _opt(10, DEFAULT_GAP_NS)
#     alt_mode = _opt(11, ALT_FIXED_A)
#     uwave_ns = args[12] if len(args) > 12 else None
#     return (pol_ns, probe_ns, readout_ns, uwave_ind, spin_pol_vkey,
#             readout_vkey, pre_ns, post_ns, rep_pad_ns, trig_trim_ns,
#             gap_ns, alt_mode, uwave_ns)


# def _block_train(pol_lvl, uwave_lvl, probe_lvl, readout_lvl, p):
#     """One block's worth of (duration, level) entries for a single channel."""
#     return [
#         (p["pol_ns"], pol_lvl),
#         (p["transient_ns"], LOW),
#         (p["uwave_ns"], uwave_lvl),
#         (p["transient_ns"], LOW),
#         (p["probe_ns"], probe_lvl),
#         (p["gap_ns"], LOW),          # everything dark: probe off, green not yet on
#         (p["readout_ns"], readout_lvl),
#         (p["tail_ns"], LOW),
#     ]


# def get_seq(pulse_streamer, config, args, num_reps=1):
#     # num_reps is accepted for call-signature compatibility with the APD
#     # version and is deliberately unused: the pulse streamer loops this
#     # one-period sequence and the DAQ is armed per gate, so nothing in here
#     # depends on the repetition count.
#     (pol_ns, probe_ns, readout_ns, uwave_ind, spin_pol_vkey_arg,
#      readout_vkey_arg, pre_ns, post_ns, rep_pad_ns, trig_trim_ns,
#      gap_ns, alt_mode, uwave_ns_arg) = _unpack_args(args)

#     uwave_ind = int(uwave_ind)
#     spin_pol_vkey = _vkey_from_arg(spin_pol_vkey_arg)
#     readout_vkey = _vkey_from_arg(readout_vkey_arg)

#     pulser_wiring = config["Wiring"]["PulseGen"]

#     # The BNC that goes to the DAQ6510 rear-panel EXT TRIG IN.  If you have a
#     # dedicated line, add "do_daq_trigger" to the wiring dict; otherwise this
#     # falls back to the PD gate line, then to the (now unused) APD gate line.
#     if "do_daq_trigger" in pulser_wiring:
#         do_daq_trigger = pulser_wiring["do_daq_trigger"]
#     elif "do_pd_gate" in pulser_wiring:
#         do_daq_trigger = pulser_wiring["do_pd_gate"]
#         print("[singlet_scan_pd] no do_daq_trigger in wiring; using do_pd_gate")
#     else:
#         do_daq_trigger = pulser_wiring["do_apd_gate"]
#         print("[singlet_scan_pd] no do_daq_trigger or do_pd_gate in wiring; "
#               "reusing do_apd_gate for the DAQ trigger")

#     do_sample_clock = pulser_wiring["do_sample_clock"]
#     do_tisapph_aom = pulser_wiring["do_laser_TISAPPH_dm"]

#     vsg = tb.get_virtual_sig_gen_dict(uwave_ind)
#     sig_gen_name = vsg["physical_name"]
#     do_sig_gen_gate = pulser_wiring[f"do_{sig_gen_name}_dm"]
#     uwave_delay = int(
#         config["Microwaves"]["PhysicalSigGens"][sig_gen_name]["delay"])

#     uwave_ns = vsg["pi_pulse"] if uwave_ns_arg is None else uwave_ns_arg
#     uwave_ns = _as_int("uwave_ns", uwave_ns)

#     spin_pol_laser_name = tb.get_physical_laser_name(spin_pol_vkey)
#     readout_laser_name = tb.get_physical_laser_name(readout_vkey)
#     spin_pol_delay = int(
#         config["Optics"]["PhysicalLasers"][spin_pol_laser_name]["delay"])
#     readout_delay = int(
#         config["Optics"]["PhysicalLasers"][readout_laser_name]["delay"])
#     tisapph_delay = int(
#         config["Optics"]["PhysicalLasers"]["laser_TISAPPH"]["delay"])

#     meas_buffer = int(config["CommonDurations"]["cw_meas_buffer"])
#     transient = 1000

#     p = plan_timing(pol_ns, probe_ns, readout_ns, uwave_ns, transient,
#                     meas_buffer, uwave_delay, spin_pol_delay, readout_delay,
#                     tisapph_delay, pre_ns, post_ns, rep_pad_ns, trig_trim_ns,
#                     gap_ns, alt_mode)

#     front = p["front_ns"]
#     block = p["block_ns"]
#     period = p["period_ns"]
#     n_blocks = p["n_blocks"]

#     # ---- sanity checks, warned about rather than enforced ----
#     if p["pre_ns"] > p["probe_ns"]:
#         print(f"[singlet_scan_pd] WARNING: pre_ns={p['pre_ns']} exceeds "
#               f"probe_ns={p['probe_ns']}, so the pre-window reaches back past "
#               f"the start of the probe. The Ti:sapph leakage diagnostic will "
#               f"be diluted; shorten pre_ns or lengthen probe_ns.")
#     if p["pre_ns"] <= TRIG_PULSE_NS:
#         print(f"[singlet_scan_pd] WARNING: pre_ns={p['pre_ns']} leaves no "
#               f"sample between the {TRIG_PULSE_NS} ns trigger pulse and the "
#               f"readout, so there is no clean pre-window. Use pre_ns >= "
#               f"{TRIG_PULSE_NS + 2 * SAMPLE_NS}.")
#     if p["readout_ns"] < 2 * SAMPLE_NS:
#         print(f"[singlet_scan_pd] NOTE: readout_ns={p['readout_ns']} covers "
#               f"{p['readout_ns'] / SAMPLE_NS:.1f} samples at 1 MS/s. That is "
#               f"workable -- the routine integrates the amplifier's whole "
#               f"response bump, not just the samples during the optical pulse "
#               f"-- but it leaves no margin, so check the burst-shape plot.")
#     if p["gate_spacing_ns"] < MIN_SAFE_GATE_SPACING_NS:
#         print(f"[singlet_scan_pd] WARNING: gates are only "
#               f"{p['gate_spacing_ns']} ns apart. The DAQ trigger model may "
#               f"not return to WAIT in time and edges will be dropped. Run "
#               f"check_gate_timing() before trusting a long scan; below this "
#               f"spacing you want the free-running + fold approach from "
#               f"spin_contrast_simple_pd.py instead.")

#     mode_txt = ", ".join(
#         "/".join(PATTERN_LABELS[g]) for g in p["group_patterns"])
#     print(f"[singlet_scan_pd] pol={p['pol_ns']} probe={p['probe_ns']} "
#           f"read={p['readout_ns']} uwave={uwave_ns} tail={p['tail_ns']} "
#           f"-> block={block} ns, period={period} ns ({period * 1e-6:.3f} ms); "
#           f"burst={p['burst_samples']} samples "
#           f"(pre={p['pre_ns']}, post={p['post_ns']})")
#     print(f"[singlet_scan_pd] gate order: {mode_txt} -- {n_blocks} blocks "
#           f"and {n_blocks} trigger edges per period, "
#           f"{p['reps_per_period']} repetition(s) per period")

#     seq = Sequence()

#     # ---- DAQ trigger: one edge per gate, pre_ns before each readout ----
#     trig_train = []
#     cursor = 0
#     for t in p["trig_starts_ns"]:
#         trig_train.append((t - cursor, LOW))
#         trig_train.append((TRIG_PULSE_NS, HIGH))
#         cursor = t + TRIG_PULSE_NS
#     trig_train.append((period - cursor, LOW))
#     trig_train = _clean(trig_train)
#     seq.setDigital(do_daq_trigger,
#                    _check_train("daq_trigger", trig_train, period))

#     # ---- Sample clock: an APD-era leftover.  The DAQ ignores it -- it
#     #      latched samples for the tagger.  Kept only as a per-period marker
#     #      to trigger a scope on while debugging the PD front end. ----
#     if do_sample_clock != do_daq_trigger:
#         clk_train = _clean([
#             (period - 200, LOW),
#             (100, HIGH),
#             (100, LOW),
#         ])
#         seq.setDigital(do_sample_clock,
#                        _check_train("sample_clock", clk_train, period))
#     else:
#         print("[singlet_scan_pd] do_sample_clock is the same channel as the "
#               "DAQ trigger; skipping the clock train")

#     # ---- Microwaves ----
#     mw_train = [(front - uwave_delay, LOW)]
#     for use_mw in p["block_use_mw"]:
#         mw_train.extend(_block_train(LOW, HIGH if use_mw else LOW, LOW, LOW, p))
#     mw_train.append((rep_pad_ns + uwave_delay, LOW))
#     mw_train = _clean(mw_train)
#     seq.setDigital(do_sig_gen_gate, _check_train("microwave", mw_train, period))

#     # ---- Ti:sapph AOM: HIGH through the probe only, LOW during the readout ----
#     tis_train = [(front - tisapph_delay, LOW)]
#     for use_tis in p["block_use_tisapph"]:
#         tis_train.extend(
#             _block_train(LOW, LOW, HIGH if use_tis else LOW, LOW, p))
#             # _block_train(HIGH if use_tis else LOW, LOW, LOW, LOW, p))
#             # _block_train(LOW, LOW, LOW if use_tis else LOW, LOW, p))
#             # _block_train(LOW, LOW, LOW, HIGH, p))
#     tis_train.append((rep_pad_ns + tisapph_delay, LOW))
#     tis_train = _clean(tis_train)
#     seq.setDigital(do_tisapph_aom, _check_train("tisapph", tis_train, period))

#     # ---- Spin polarization / readout laser(s) ----
#     # If polarization and readout share one physical laser they must be one
#     # train, or the second setDigital call overwrites the first.
#     if spin_pol_laser_name == readout_laser_name:
#         shared_delay = max(spin_pol_delay, readout_delay)
#         laser_train = [(front - shared_delay, LOW)]
#         for _ in range(n_blocks):
#             laser_train.extend(_block_train(HIGH, LOW, LOW, HIGH, p))
#             # laser_train.extend(_block_train(HIGH, LOW, LOW, LOW, p))
#         # for use_tis in p["block_use_tisapph"]:
#         #       laser_train.extend(_block_train(HIGH, LOW, HIGH if use_tis else LOW, HIGH, p))
#         laser_train.append((rep_pad_ns + shared_delay, LOW))
#         laser_train = _clean(laser_train)
#         _check_train("laser", laser_train, period)
#         tb.process_laser_seq(seq, readout_vkey, laser_train)
#     else:
#         pol_train = [(front - spin_pol_delay, LOW)]
#         for _ in range(n_blocks):
#             pol_train.extend(_block_train(HIGH, LOW, LOW, LOW, p))
#         pol_train.append((rep_pad_ns + spin_pol_delay, LOW))
#         pol_train = _clean(pol_train)
#         _check_train("spin_pol_laser", pol_train, period)
#         tb.process_laser_seq(seq, spin_pol_vkey, pol_train)

#         read_train = [(front - readout_delay, LOW)]
#         for _ in range(n_blocks):
#             read_train.extend(_block_train(LOW, LOW, LOW, HIGH, p))
#         read_train.append((rep_pad_ns + readout_delay, LOW))
#         read_train = _clean(read_train)
#         _check_train("readout_laser", read_train, period)
#         tb.process_laser_seq(seq, readout_vkey, read_train)

#     final = OutputState([], 0.0, 0.0)

#     # Return the FULL breakdown, not just the period.  The routine runs in a
#     # different process from this one (LabRAD), reading a config that may have
#     # been loaded at a different time, so anything it re-derives locally can
#     # silently disagree with what actually runs.  These are the numbers the
#     # hardware is really using.  Field order is RETURN_LAYOUT.
#     ret = [p[name] for name in RETURN_SCALARS]
#     ret.extend(p["readout_starts_ns"])
#     ret.extend(p["trig_starts_ns"])
#     return seq, final, [int(v) for v in ret]


# if __name__ == "__main__":
#     # Pure-arithmetic check first: no config, no hardware.
#     LABEL = {0: "ms0_off", 1: "ms0_on", 2: "ms1_off", 3: "ms1_on"}
#     for mode, name in ((ALT_FIXED_A, "0  fixed A"),
#                        (ALT_FIXED_B, "1  fixed B"),
#                        (ALT_PER_REP, "2  alternating")):
#         d = plan_timing(
#             pol_ns=2000, probe_ns=1_000_000, readout_ns=1000, uwave_ns=100,
#             transient_ns=1000, meas_buffer_ns=1000,
#             uwave_delay_ns=0, spin_pol_delay_ns=0, readout_delay_ns=0,
#             tisapph_delay_ns=0, alt_mode=mode,
#         )
#         gates = []
#         for mw, tis in zip(d["block_use_mw"], d["block_use_tisapph"]):
#             gates.append(f"ms{int(mw)}_{'on' if tis else 'off'}")
#         print(f"\nalt_mode {name}")
#         print(f"  {'blocks':22s} {d['n_blocks']}  "
#               f"({d['reps_per_period']} rep(s) per period)")
#         print(f"  {'gate order':22s} {', '.join(gates)}")
#         print(f"  {'period (ms)':22s} {d['period_ns'] * 1e-6:.4f}")
#         print(f"  {'ms per repetition':22s} "
#               f"{d['period_ns'] * 1e-6 / d['reps_per_period']:.4f}")
#         print(f"  {'burst_samples':22s} {d['burst_samples']}")

#     from utils import common

#     cfg = common.get_config_dict()
#     #        pol   probe  read  ind  pol_vkey    readout_vkey   pre    post
#     #        rep_pad  trim  gap  alt_mode
#     args = [2000, 1e5, 1000, 0, "SPIN_POL", "SPIN_READOUT", 5000, 10000,
#             10000, 0, 0, ALT_PER_REP]
#     seq, final, ret = get_seq(None, cfg, args)
#     print("\nreturn:")
#     parsed = parse_return(ret)
#     for name in RETURN_SCALARS:
#         print(f"  {name:24s} {parsed[name]}")
#     print(f"  {'readout_starts_ns':24s} {parsed['readout_starts_ns']}")
#     print(f"  {'trig_starts_ns':24s} {parsed['trig_starts_ns']}")
#     seq.plot()
















# -*- coding: utf-8 -*-
"""
Ti:sapph singlet scan sequence for ANALOG photodiode readout with a Keithley
DAQ6510 in DIGITIZE mode (1 MS/s, 1 us aperture).

PD/DAQ counterpart of resonance_tisapph_singlet_scan.py.  The four-experiment
structure is unchanged.  In the default gate order (pattern A):

    gate 0 = ms0,  Ti:sapph OFF
    gate 1 = ms0,  Ti:sapph ON
    gate 2 = ms1,  Ti:sapph OFFa
    gate 3 = ms1,  Ti:sapph ON

The Ti:sapph position within each pair is now selectable, and can alternate
between repetitions -- see note 7 and the ALT_* block.  In every order the
Ti:sapph is LOW during the readout pulse, as in the APD version: it probes,
then turns off, then you read out.


WHAT IS DIFFERENT FROM THE APD VERSION, AND WHY
-----------------------------------------------
1.  ONE DAQ TRIGGER EDGE PER GATE (four per repetition), replacing the APD
    gate.  Each edge starts a short contiguous burst that straddles one
    readout pulse.  This is possible here -- and was NOT possible for
    spin contrast -- purely because of the timescale: the gates are about
    one PROBE apart (~1 ms at the default probe_ns), and the DAQ's trigger
    model has ample time to return to WAIT between them.  At the ~31 us
    period of spin_contrast_simple_pd.py it did not, which is why that file
    has to arm once and free-run through thousands of repetitions and then
    recover the phase by cross-correlation.

    Nothing of that machinery is needed here.  The hardware puts each burst
    where you asked for it.  There is no folding, no phase search, no
    sign-then-phase ordering problem, and no need for a period that is a
    whole number of microseconds.

    THE CROSSOVER MATTERS IF YOU SHORTEN THE PROBE.  Gate spacing is
    block_ns ~= probe_ns.  Somewhere below roughly 100 us of gate spacing
    the trigger model will stop keeping up and edges will be dropped.  The
    failure is loud (the routine's capture comes back short and the arm is
    discarded), not silent, but if you push probe_ns that low you will need
    the free-running + fold approach from spin_contrast_simple_pd.py
    instead.  check_gate_timing() in the routine measures where you are.

2.  THE BURST STRADDLES THE READOUT: it starts pre_ns BEFORE the readout
    pulse and continues post_ns after it.  Three things come out of one
    capture:

        [0 : trig_guard]      the DAQ trigger pulse itself -- discarded
        [trig_guard : n_pre]  pre-window, still inside the probe
        [n_pre : ...]         the readout response
        [... : end]           settled tail

    The settled tail is the baseline.  The pre-window is a Ti:sapph LEAKAGE
    DIAGNOSTIC -- see note 4.

3.  A BASELINE IS MANDATORY HERE, unlike in spin contrast.  Every metric in
    this experiment is a RATIO:

        spin_contrast = (ms0 - ms1) / ms0
        response      = (on - off) / off

    A photodiode reports V = signal + background.  The numerators are safe
    (the background cancels), but the DENOMINATORS are not: you compute
    (S)/(R+B) instead of S/R, and every contrast comes out compressed by
    R/(R+B).  In spin_contrast_simple_pd.py the dark level cancelled twice
    and offset_v was a genuine no-op; here it is load-bearing.  So each
    burst carries its own baseline window and the routine subtracts it
    per repetition, per gate.

4.  THE PRE-WINDOW MEASURES Ti:sapph LEAKAGE.  It sits in the last pre_ns of
    the probe, so for gates 1 and 3 the Ti:sapph is still ON during it and
    for gates 0 and 2 it is OFF.  Differencing those two levels is a direct,
    in-situ measurement of how much 840-850 nm light reaches the diode.

    This matters more for a photodiode than it did for a gated APD behind a
    confocal pinhole and a filter stack.  Silicon is still responsive at
    850 nm.  If leakage were to reach the READOUT window it would raise
    ms0_on and ms1_on but not the OFF gates, which inflates both single-state
    response curves while CANCELLING in delta_response -- so the headline
    metric would look clean while the underlying numbers were wrong.  Here
    the Ti:sapph is off before the readout starts, so the only route in is
    the transimpedance amplifier's own decay time.  Which is exactly why
    check_bandwidth() is a prerequisite, not a nicety.

5.  A REP PAD AT THE END OF THE PERIOD (rep_pad_ns).  The four gates are
    otherwise evenly spaced, so a single spurious trigger edge would rotate
    the gate assignment -- ms0_off silently becomes ms0_on -- while still
    delivering exactly the expected number of readings.  Padding the end of
    the period makes the gap from gate 3 to the next gate 0 measurably
    longer than the others, so the routine can read the gate phase straight
    out of the DAQ's relative timestamps.  Same idea as the end pad in
    spin_contrast_simple_pd.py, for the same reason, and it costs ~0.5% of
    the period.

6.  No sample-boundary alignment knob.  Each burst has its own sample grid
    starting at its own trigger edge, so there is no global grid to align to
    and align_ns has nothing to do.  What remains is a fixed trigger latency
    common to every burst, which shifts where the readout lands WITHIN the
    burst by a constant.  The routine finds that empirically from the
    averaged burst rather than assuming an index, which is also why the
    burst is captured wide.


ON MAKING THE SEQUENCE SHORTER
------------------------------
    block_ns = pol + transient + uwave + transient + probe + readout + tail

At the default probe_ns = 1e6 that is 1,005,710 ns of which the probe is
1,000,000 -- 99.4%.  Shortening everything else to zero would buy 0.6%.
The period is the probe, four times over, and nothing else is worth touching.

The two levers that actually matter are therefore:
  * probe_ns  -- run calibrate_probe_ns() in the routine to find how short
                 the probe can be before the singlet response stops
                 saturating.  This is a measurement, not a guess.
  * num_reps  -- the ensemble needs far fewer repetitions than a single NV
                 for the same SNR.  That is where the 18 h -> ~15 min came
                 from, not from the sequence length.

Note that dropping the probe from the OFF gates would halve the period and
is WRONG: the OFF gates are the control, and they have to spend the same
time between polarization and readout as the ON gates or they differ by
T1 relaxation as well as by the Ti:sapph.


7.  THE TI:SAPPH GATE ORDER CAN ALTERNATE (alt_mode).  The ON gate of each
    pair is always one block LATER than its OFF control, so a millisecond of
    drift enters every single-state response with a fixed sign.  alt_mode=2
    plays BOTH orders inside one period -- eight blocks, pattern A then
    pattern B -- so consecutive repetitions see opposite drift signs and the
    average is clean.  See the ALT_* block below for the full argument.

    Alternating costs nothing: the period doubles but so does the number of
    repetitions it delivers, so the time per repetition is unchanged.


Args:
    [pol_ns, probe_ns, readout_ns, uwave_ind, spin_pol_vkey, readout_vkey,
     (pre_ns), (post_ns), (rep_pad_ns), (trig_trim_ns), (gap_ns),
     (alt_mode), (uwave_ns)]

    Indices 0-5 match the APD sequence exactly.  The rest are optional, and
    are read BY POSITION -- a short list silently takes defaults for
    everything past its end, so build it with the routine's
    build_seq_args() rather than by hand:
      pre_ns      capture this long before each readout   (default 5000)
      post_ns     capture this long after each readout    (default 10000)
      rep_pad_ns  end-of-period pad, see note 5           (default 10000)
      trig_trim_ns  SUB-microsecond trigger trim, signed    (default 0)
                  pre_ns can only move the trigger in whole 1 us samples;
                  this moves it inside one, so a 1 us optical pulse can be
                  centred in a sample rather than straddling two. Positive
                  fires the trigger earlier. Must be within +/-1000 ns.
      gap_ns      dark gap between the Ti:sapph switching off and the green
                  readout starting                          (default 1000)
                  pre_ns is grown automatically to stay longer than it, so
                  the leakage window keeps reaching into the probe.
                  Rounded UP to whole 1 us samples, so any value from 1 to
                  1000 plays a 1000 ns gap; 0 is the only way to get none.
      alt_mode    0 = Ti:sapph on gates 1,3 (pattern A, the original)
                  1 = Ti:sapph on gates 0,2 (pattern B, reversed)
                  2 = both, alternating every repetition   (default 0)
      uwave_ns    MW pulse length; None -> pi_pulse from the virtual sig gen

Returns a flat list of ints -- the full timing breakdown, so the routine
places its windows from what the hardware is ACTUALLY playing rather than
from its own copy of this arithmetic fed by a possibly-different config.
The scalars come first (RETURN_SCALARS), then n_blocks readout starts and
n_blocks trigger starts.  Read it with parse_return(), not by index.
"""

from pulsestreamer import Sequence, OutputState
import numpy as np

from utils import tool_belt as tb
from utils.constants import Digital, VirtualLaserKey

LOW = Digital.LOW
HIGH = Digital.HIGH

SAMPLE_NS = 1000          # 1 us at 1 MS/s

# Width of the DAQ trigger pulse.  The DAQ6510 rear-panel EXT TRIG input wants
# a pulse comfortably wider than its own input filter; 100 ns (what the tagger
# sample clock used) is too narrow.  A too-narrow pulse shows up as a capture
# that returns ZERO readings -- it does NOT show up as arm() failing to leave
# IDLE, because the trigger model leaves IDLE on :INIT before any edge arrives.
TRIG_PULSE_NS = 2000

# Dead time kept between the end of a burst and the next polarization pulse.
GUARD_NS = 2000

DEFAULT_PRE_NS = 5000
DEFAULT_POST_NS = 10000
DEFAULT_REP_PAD_NS = 10000
# Sub-microsecond trim on the trigger position.  pre_ns can only move the
# trigger in whole samples; this moves it inside one.  Needed because the
# DAQ's own trigger latency is an unmeasured hardware constant -- if it is a
# few hundred ns, a 1 us optical pulse straddles two samples instead of
# sitting inside one.  calibrate_trigger_trim() in the routine measures it.
DEFAULT_TRIG_TRIM_NS = 0

# Dark gap between the Ti:sapph switching off and the green readout starting.
# The APD version had none -- probe ran straight into readout -- which was
# harmless behind a gated APD but not for a photodiode, where the only thing
# separating probe light from signal is the amplifier's own decay time.
#
# It also EARNS its cost. With a gap, the pre-readout capture splits into two
# windows that see different things:
#     inside the probe : Ti:sapph ON for gates 1,3  -> leakage at full strength
#     inside the gap   : Ti:sapph OFF for every gate -> leakage after gap_ns
#                                                       of decay
# Differencing ON and OFF gates in BOTH gives the decay directly, which is the
# number that says whether any probe light survives to readout time. Without a
# gap that measurement does not exist.
DEFAULT_GAP_NS = 1000

# The gate-to-gate spacing below which the DAQ trigger model is unlikely to
# get back to WAIT in time.  Warned about, not enforced -- measure it with
# check_gate_timing() rather than trusting this number.
MIN_SAFE_GATE_SPACING_NS = 100_000

# ----------------------------------------------------------------------
# TI:SAPPH GATE ORDER, AND WHY IT IS WORTH ALTERNATING
# ----------------------------------------------------------------------
# The four gates are SEQUENTIAL: gate 1 happens one whole block (~1 ms) after
# gate 0.  So in the fixed pattern A the Ti:sapph-ON gate is always LATER in
# time than its OFF control, and any drift over that millisecond -- green
# power drooping, PD baseline wandering, the amplifier warming -- enters
#
#     ms0_response = (ms0_on - ms0_off) / ms0_off
#
# with a FIXED SIGN.  A 0.1% droop across a block is indistinguishable from a
# 0.1% Ti:sapph response, and the measured effect here is only ~0.23%.
#
# Pattern B puts the Ti:sapph on the EARLY gate of each pair instead, which
# flips the sign of the drift term while leaving the physics alone:
#
#     pattern A   gate 0,1,2,3 = ms0_off, ms0_on,  ms1_off, ms1_on
#     pattern B   gate 0,1,2,3 = ms0_on,  ms0_off, ms1_on,  ms1_off
#
#     resp(A) = true + leakage + drift
#     resp(B) = true + leakage - drift
#
# so (A+B)/2 recovers the drift-free response and (A-B)/2 MEASURES the drift.
# That second number is not a by-product; it is the thing that tells leakage
# and drift apart, because leakage follows the Ti:sapph (it swaps with the
# pattern) while drift follows the clock (it does not).
#
# NOTE what does NOT need this: delta_response and delta_spin_contrast are
# differences of two same-signed drift terms, so they already cancel it to
# first order.  What alternating fixes is the SINGLE-STATE numbers -- resp0,
# resp1, spin_contrast_off, spin_contrast_on -- which currently carry the
# drift undiluted.
# SWAPPING THE TI:SAPPH IS NOT THE WHOLE STORY.  It cancels the drift in the
# RESPONSES, where ON and OFF are one block apart inside a pair.  It does
# nothing for the SPIN CONTRASTS,
#
#     spin_contrast = (ms0 - ms1) / ms0
#
# because ms0 and ms1 are two blocks apart and the Ti:sapph swap moves both
# of them together.  Cancelling that needs the MW order swapped as well, which
# is an independent second alternation.  Mode 3 runs the full four-pattern
# cycle and cancels drift in everything; mode 2 is the cheaper half of it.
#
# Patterns are DEFINED by the gate they play, and the MW/Ti:sapph trains are
# derived from those labels -- so a pattern can never disagree with its name.
ALT_FIXED_A = 0     # ms0_off, ms0_on,  ms1_off, ms1_on   (original wiring)
ALT_FIXED_B = 1     # ms0_on,  ms0_off, ms1_on,  ms1_off  (Ti:sapph swapped)
ALT_FIXED_C = 2     # ms1_off, ms1_on,  ms0_off, ms0_on   (MW swapped)
ALT_FIXED_D = 3     # ms1_on,  ms1_off, ms0_on,  ms0_off  (both swapped)
ALT_PER_REP = 4     # A,B alternating          --  8 blocks, 2 reps/period
ALT_FULL_CYCLE = 5  # A,B,C,D alternating      -- 16 blocks, 4 reps/period

PATTERN_LABELS = {
    ALT_FIXED_A: ("ms0_off", "ms0_on", "ms1_off", "ms1_on"),
    ALT_FIXED_B: ("ms0_on", "ms0_off", "ms1_on", "ms1_off"),
    ALT_FIXED_C: ("ms1_off", "ms1_on", "ms0_off", "ms0_on"),
    ALT_FIXED_D: ("ms1_on", "ms1_off", "ms0_on", "ms0_off"),
}
# Which four-block groups each mode plays, in order.
ALT_GROUPS = {
    ALT_FIXED_A: (ALT_FIXED_A,),
    ALT_FIXED_B: (ALT_FIXED_B,),
    ALT_FIXED_C: (ALT_FIXED_C,),
    ALT_FIXED_D: (ALT_FIXED_D,),
    ALT_PER_REP: (ALT_FIXED_A, ALT_FIXED_B),
    ALT_FULL_CYCLE: (ALT_FIXED_A, ALT_FIXED_B, ALT_FIXED_C, ALT_FIXED_D),
}
# MW HIGH selects ms1; Ti:sapph HIGH is the "on" half of each pair.  Both read
# straight off the labels, so the hardware cannot drift from the naming.
MW_PATTERN = {k: tuple(s.startswith("ms1") for s in v)
              for k, v in PATTERN_LABELS.items()}
TISAPPH_PATTERN = {k: tuple(s.endswith("_on") for s in v)
                   for k, v in PATTERN_LABELS.items()}

# Scalar fields, always present and always in this order.  The readout and
# trigger start times follow, n_blocks of each -- variable length, which is
# why n_blocks is a scalar and has to be read before them.
RETURN_SCALARS = (
    "period_ns", "block_ns", "front_ns", "pol_ns", "transient_ns",
    "uwave_ns", "probe_ns", "readout_ns", "tail_ns", "rep_pad_ns",
    "pre_ns", "post_ns", "burst_samples", "trig_guard_samples",
    "trig_trim_ns", "gap_ns", "probe_window_samples",
    "n_blocks", "alt_mode",
)


def parse_return(ret):
    """Flat int list from get_seq() -> dict.  Use this instead of positional
    indexing; the readout/trigger arrays are variable length."""
    vals = [int(v) for v in list(ret)]
    if len(vals) < len(RETURN_SCALARS):
        raise ValueError(
            f"sequence returned {len(vals)} values, fewer than the "
            f"{len(RETURN_SCALARS)} scalars -- mismatched file revisions")
    out = dict(zip(RETURN_SCALARS, vals))
    n = out["n_blocks"]
    rest = vals[len(RETURN_SCALARS):]
    if len(rest) != 2 * n:
        raise ValueError(
            f"sequence returned {len(rest)} start times, expected {2 * n} "
            f"for n_blocks={n}")
    out["readout_starts_ns"] = rest[:n]
    out["trig_starts_ns"] = rest[n:]
    return out


# Kept so anything that imported the old name still resolves.  It describes
# the 4-block case only; parse_return() is the general reader.
RETURN_LAYOUT = RETURN_SCALARS + tuple(
    f"readout{i}_ns" for i in range(4)) + tuple(
    f"trig{i}_ns" for i in range(4))


def _as_int(name, value):
    try:
        value = int(value)
    except Exception:
        raise TypeError(f"{name} must be int-like, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _vkey_from_arg(x):
    """Accept a VirtualLaserKey, its NAME, or its VALUE.

    Both spellings really do turn up.  A routine that passes the enum directly
    gets flattened by LabRAD to the enum's VALUE ("spin_readout"), while a
    routine that passes a literal gets the NAME ("SPIN_READOUT").
    VirtualLaserKey[...] only resolves names, so it must not be the only
    lookup or one of the two callers dies with a bare KeyError.
    """
    if isinstance(x, VirtualLaserKey):
        return x
    if isinstance(x, int):
        return VirtualLaserKey(x)
    if isinstance(x, str):
        name = x.split(".")[-1]
        for lookup in (
            lambda: VirtualLaserKey[name],           # exact name
            lambda: VirtualLaserKey[name.upper()],   # case-insensitive name
            lambda: VirtualLaserKey(x),              # exact value
            lambda: VirtualLaserKey(name),           # value, dotted form
        ):
            try:
                return lookup()
            except (KeyError, ValueError):
                continue
        raise KeyError(
            f"{x!r} is not a VirtualLaserKey name or value. "
            f"Names: {[k.name for k in VirtualLaserKey]}. "
            f"Values: {[k.value for k in VirtualLaserKey]}."
        )
    raise TypeError(f"Bad virtual laser key: {x!r}")


def _clean(train):
    """Drop zero-length entries and merge neighbours at the same level.

    front_buffer - delay is 0 whenever one channel holds the largest delay,
    so zero-length entries happen constantly and some pulse streamer firmware
    rejects them.

    A NEGATIVE entry is different: it means an edge was scheduled before the
    one preceding it, which is a timing bug, not padding. It raises. Dropping
    it silently is what once turned "the first trigger lands before t = 0"
    into an opaque "train spans N ns but the period is M ns".
    """
    out = []
    for dur, lvl in train:
        dur = int(dur)
        if dur < 0:
            raise ValueError(
                f"negative-duration entry ({dur} ns) in a pulse train: an "
                f"edge was scheduled {-dur} ns before the edge preceding it")
        if dur == 0:
            continue
        if out and out[-1][1] == lvl:
            out[-1] = (out[-1][0] + dur, lvl)
        else:
            out.append((dur, lvl))
    return out


def _check_train(name, train, period_ns):
    """Every channel must span exactly one period, or the pulse streamer
    silently stretches/truncates the loop and every burst drifts."""
    total = sum(int(d) for d, _ in train)
    if total != int(period_ns):
        raise ValueError(
            f"{name} train spans {total} ns but the period is {period_ns} ns "
            f"(off by {total - int(period_ns):+d})"
        )
    return train


def plan_timing(pol_ns, probe_ns, readout_ns, uwave_ns, transient_ns,
                meas_buffer_ns, uwave_delay_ns, spin_pol_delay_ns,
                readout_delay_ns, tisapph_delay_ns,
                pre_ns=DEFAULT_PRE_NS, post_ns=DEFAULT_POST_NS,
                rep_pad_ns=DEFAULT_REP_PAD_NS,
                trig_trim_ns=DEFAULT_TRIG_TRIM_NS,
                gap_ns=DEFAULT_GAP_NS,
                alt_mode=ALT_FIXED_A):
    """All sequence arithmetic in one pure function, no hardware, no config.

    The routine keeps its own copy of this and cross-checks the results, so a
    change here that is not mirrored there shows up immediately instead of as
    a quietly mis-placed readout window.

    All times are nanoseconds in the LIGHT frame -- i.e. measured from
    front_buffer, after delay compensation -- which is the frame the DAQ
    trigger lives in too, since the trigger line has no delay of its own.
    """
    pol_ns = _as_int("pol_ns", pol_ns)
    probe_ns = _as_int("probe_ns", probe_ns)
    readout_ns = _as_int("readout_ns", readout_ns)
    uwave_ns = _as_int("uwave_ns", uwave_ns)
    transient_ns = _as_int("transient_ns", transient_ns)
    meas_buffer_ns = _as_int("meas_buffer_ns", meas_buffer_ns)
    rep_pad_ns = _as_int("rep_pad_ns", rep_pad_ns)

    # pre/post define the burst layout, so they must be whole samples or the
    # dark and readout windows land at inconsistent sub-sample phases.
    pre_ns = _as_int("pre_ns", pre_ns)
    post_ns = _as_int("post_ns", post_ns)
    pre_ns += (-pre_ns) % SAMPLE_NS
    post_ns += (-post_ns) % SAMPLE_NS

    # Signed, and deliberately NOT rounded -- that is its whole purpose.
    trig_trim_ns = int(trig_trim_ns)
    if abs(trig_trim_ns) >= SAMPLE_NS:
        raise ValueError(
            f"trig_trim_ns={trig_trim_ns} is a whole sample or more; use "
            f"pre_ns for that and keep the trim inside +/-{SAMPLE_NS} ns")

    # Whole samples, so the gap lands on a burst-sample boundary and the
    # probe / gap windows can be separated by index.
    gap_ns = _as_int("gap_ns", gap_ns)
    gap_ns += (-gap_ns) % SAMPLE_NS

    # The capture must reach back PAST the gap into the probe, or the leakage
    # window sits where the Ti:sapph is already off for every gate and reads a
    # false zero -- worse than not measuring it. Keep at least 2 samples of
    # probe beyond the trigger-pulse guard.
    trig_guard_samples = int(np.ceil(TRIG_PULSE_NS / SAMPLE_NS))
    need = gap_ns + (trig_guard_samples + 2) * SAMPLE_NS
    if pre_ns < need:
        print(f"[singlet_scan_pd] pre_ns {pre_ns} -> {need} so the leakage "
              f"window still reaches into the probe past the {gap_ns} ns gap")
        pre_ns = need

    # Gate order.  Mode 2 puts BOTH patterns in one period, so a single
    # streamer loop plays two experimental repetitions -- alternation happens
    # in hardware, with no reloading and no extra time.
    alt_mode = int(alt_mode)
    if alt_mode not in ALT_GROUPS:
        raise ValueError(
            f"alt_mode must be one of {sorted(ALT_GROUPS)}; got {alt_mode}. "
            f"0-3 are fixed orders, {ALT_PER_REP} alternates the Ti:sapph, "
            f"{ALT_FULL_CYCLE} alternates the Ti:sapph and the microwave.")
    groups = ALT_GROUPS[alt_mode]
    use_mw, use_tis = [], []
    for g in groups:
        use_mw.extend(MW_PATTERN[g])
        use_tis.extend(TISAPPH_PATTERN[g])
    n_blocks = len(use_mw)
    reps_per_period = n_blocks // 4

    front = int(max(uwave_delay_ns, spin_pol_delay_ns,
                    readout_delay_ns, tisapph_delay_ns))

    # The burst has to finish before the next block's polarization pulse, so
    # the tail is widened if meas_buffer alone is not long enough to hold it.
    tail_ns = max(meas_buffer_ns, post_ns + GUARD_NS)

    block_ns = (pol_ns + transient_ns + uwave_ns + transient_ns
                + probe_ns + gap_ns + readout_ns + tail_ns)

    # Offset of the readout pulse within a block
    readout_in_block = (pol_ns + transient_ns + uwave_ns + transient_ns
                        + probe_ns + gap_ns)

    # Every trigger fires pre_ns + trig_trim_ns before its readout. When less
    # than that precedes the FIRST readout -- probe_ns = 0 with gap_ns = 0 is
    # the usual case -- the first trigger would land before t = 0. Wrapping it
    # into the previous period is not an option: the first period after
    # stream_start would then begin on gate 1 and every gate label would
    # rotate. Instead the whole period starts later by the shortfall. front is
    # every channel's lead-in, so all trains move together, delay compensation
    # is untouched, and the burst geometry does not change. Zero whenever
    # probe_ns + gap_ns is long enough, so normal points are unaffected.
    lead_ns = max(0, pre_ns + trig_trim_ns - (front + readout_in_block))
    front += lead_ns

    period_ns = front + n_blocks * block_ns + rep_pad_ns

    readout_starts = [front + b * block_ns + readout_in_block
                      for b in range(n_blocks)]
    # Positive trim fires the trigger EARLIER, so the flash lands later
    # within the burst. Same sense as pre_ns, just finer.
    trig_starts = [r - pre_ns - trig_trim_ns for r in readout_starts]

    # The burst spans pre + readout + post, rounded up to whole samples.
    readout_samples = int(np.ceil(readout_ns / SAMPLE_NS))
    burst_samples = (pre_ns // SAMPLE_NS) + readout_samples + (post_ns // SAMPLE_NS)


    return {
        "front_ns": front,
        # Part of front_ns added so the first trigger fits (0 normally).
        # Deliberately not in RETURN_SCALARS, so the return layout is unchanged.
        "lead_ns": lead_ns,
        "block_ns": block_ns,
        "period_ns": period_ns,
        "pol_ns": pol_ns,
        "transient_ns": transient_ns,
        "uwave_ns": uwave_ns,
        "probe_ns": probe_ns,
        "readout_ns": readout_ns,
        "tail_ns": tail_ns,
        "meas_buffer_ns": meas_buffer_ns,
        "rep_pad_ns": rep_pad_ns,
        "pre_ns": pre_ns,
        "post_ns": post_ns,
        "trig_trim_ns": trig_trim_ns,
        "gap_ns": gap_ns,
        # Burst samples before this index are inside the PROBE (Ti:sapph on
        # for gates 1,3); from here to n_pre is inside the GAP (off for all).
        "probe_window_samples": int((pre_ns - gap_ns) // SAMPLE_NS),
        "burst_samples": int(burst_samples),
        "trig_guard_samples": trig_guard_samples,
        "readout_starts_ns": readout_starts,
        "trig_starts_ns": trig_starts,
        "gate_spacing_ns": block_ns,
        # Gate phase marker: the gap from the LAST gate of a period to the
        # first gate of the next is longer than the gaps within it by exactly
        # this much, so the routine can read the phase off the timestamps.
        "rep_boundary_extra_ns": front + rep_pad_ns,
        "alt_mode": alt_mode,
        "n_blocks": n_blocks,
        # How many experimental repetitions one streamer period plays: 1 in
        # the fixed modes, 2 when alternating.
        "reps_per_period": reps_per_period,
        # Which Ti:sapph pattern each four-block group uses, in order.
        "group_patterns": list(groups),
        "block_use_mw": use_mw,
        "block_use_tisapph": use_tis,
    }


ARG_NAMES = (
    "pol_ns", "probe_ns", "readout_ns", "uwave_ind", "spin_pol_vkey",
    "readout_vkey", "pre_ns", "post_ns", "rep_pad_ns", "trig_trim_ns",
    "gap_ns", "alt_mode", "uwave_ns",
)


def _unpack_args(args):
    """Positional args -> named values.

    Optional entries are read BY INDEX, so a caller that builds a short list
    silently gets defaults for everything past its end.  That has bitten this
    file before: a 10-item list drops gap_ns.  Build the list with the
    routine's build_seq_args() rather than by hand.
    """
    args = list(args)
    if len(args) < 6:
        raise ValueError(
            f"args must be [{', '.join(ARG_NAMES[:6])}] followed by the "
            f"optional [{', '.join(ARG_NAMES[6:])}]; got {len(args)} entries"
        )

    def _opt(i, default):
        if len(args) > i and args[i] is not None:
            return int(args[i])
        return default

    (pol_ns, probe_ns, readout_ns, uwave_ind,
     spin_pol_vkey, readout_vkey) = args[:6]
    pre_ns = _opt(6, DEFAULT_PRE_NS)
    post_ns = _opt(7, DEFAULT_POST_NS)
    rep_pad_ns = _opt(8, DEFAULT_REP_PAD_NS)
    trig_trim_ns = _opt(9, DEFAULT_TRIG_TRIM_NS)   # may be negative
    gap_ns = _opt(10, DEFAULT_GAP_NS)
    alt_mode = _opt(11, ALT_FIXED_A)
    uwave_ns = args[12] if len(args) > 12 else None
    return (pol_ns, probe_ns, readout_ns, uwave_ind, spin_pol_vkey,
            readout_vkey, pre_ns, post_ns, rep_pad_ns, trig_trim_ns,
            gap_ns, alt_mode, uwave_ns)


def _block_train(pol_lvl, uwave_lvl, probe_lvl, readout_lvl, p):
    """One block's worth of (duration, level) entries for a single channel."""
    return [
        (p["pol_ns"], pol_lvl),
        (p["transient_ns"], LOW),
        (p["uwave_ns"], uwave_lvl),
        (p["transient_ns"], LOW),
        (p["probe_ns"], probe_lvl),
        (p["gap_ns"], LOW),          # everything dark: probe off, green not yet on
        (p["readout_ns"], readout_lvl),
        (p["tail_ns"], LOW),
    ]


def get_seq(pulse_streamer, config, args, num_reps=1):
    # num_reps is accepted for call-signature compatibility with the APD
    # version and is deliberately unused: the pulse streamer loops this
    # one-period sequence and the DAQ is armed per gate, so nothing in here
    # depends on the repetition count.
    (pol_ns, probe_ns, readout_ns, uwave_ind, spin_pol_vkey_arg,
     readout_vkey_arg, pre_ns, post_ns, rep_pad_ns, trig_trim_ns,
     gap_ns, alt_mode, uwave_ns_arg) = _unpack_args(args)

    uwave_ind = int(uwave_ind)
    spin_pol_vkey = _vkey_from_arg(spin_pol_vkey_arg)
    readout_vkey = _vkey_from_arg(readout_vkey_arg)

    pulser_wiring = config["Wiring"]["PulseGen"]

    # The BNC that goes to the DAQ6510 rear-panel EXT TRIG IN.  If you have a
    # dedicated line, add "do_daq_trigger" to the wiring dict; otherwise this
    # falls back to the PD gate line, then to the (now unused) APD gate line.
    if "do_daq_trigger" in pulser_wiring:
        do_daq_trigger = pulser_wiring["do_daq_trigger"]
    elif "do_pd_gate" in pulser_wiring:
        do_daq_trigger = pulser_wiring["do_pd_gate"]
        print("[singlet_scan_pd] no do_daq_trigger in wiring; using do_pd_gate")
    else:
        do_daq_trigger = pulser_wiring["do_apd_gate"]
        print("[singlet_scan_pd] no do_daq_trigger or do_pd_gate in wiring; "
              "reusing do_apd_gate for the DAQ trigger")

    do_sample_clock = pulser_wiring["do_sample_clock"]
    do_tisapph_aom = pulser_wiring["do_laser_TISAPPH_dm"]

    vsg = tb.get_virtual_sig_gen_dict(uwave_ind)
    sig_gen_name = vsg["physical_name"]
    do_sig_gen_gate = pulser_wiring[f"do_{sig_gen_name}_dm"]
    uwave_delay = int(
        config["Microwaves"]["PhysicalSigGens"][sig_gen_name]["delay"])

    uwave_ns = vsg["pi_pulse"] if uwave_ns_arg is None else uwave_ns_arg
    uwave_ns = _as_int("uwave_ns", uwave_ns)

    spin_pol_laser_name = tb.get_physical_laser_name(spin_pol_vkey)
    readout_laser_name = tb.get_physical_laser_name(readout_vkey)
    spin_pol_delay = int(
        config["Optics"]["PhysicalLasers"][spin_pol_laser_name]["delay"])
    readout_delay = int(
        config["Optics"]["PhysicalLasers"][readout_laser_name]["delay"])
    tisapph_delay = int(
        config["Optics"]["PhysicalLasers"]["laser_TISAPPH"]["delay"])

    meas_buffer = int(config["CommonDurations"]["cw_meas_buffer"])
    transient = 1000

    p = plan_timing(pol_ns, probe_ns, readout_ns, uwave_ns, transient,
                    meas_buffer, uwave_delay, spin_pol_delay, readout_delay,
                    tisapph_delay, pre_ns, post_ns, rep_pad_ns, trig_trim_ns,
                    gap_ns, alt_mode)

    front = p["front_ns"]
    block = p["block_ns"]
    period = p["period_ns"]
    n_blocks = p["n_blocks"]

    # ---- sanity checks, warned about rather than enforced ----
    if p["lead_ns"]:
        print(f"[singlet_scan_pd] NOTE: the first trigger would fire "
              f"{p['lead_ns']} ns before the period starts (pre_ns="
              f"{p['pre_ns']}, probe={p['probe_ns']}, gap={p['gap_ns']}); "
              f"the period now starts {p['lead_ns']} ns later so it fits")
    if p["pre_ns"] > p["probe_ns"]:
        print(f"[singlet_scan_pd] WARNING: pre_ns={p['pre_ns']} exceeds "
              f"probe_ns={p['probe_ns']}, so the pre-window reaches back past "
              f"the start of the probe. The Ti:sapph leakage diagnostic will "
              f"be diluted; shorten pre_ns or lengthen probe_ns.")
    if p["pre_ns"] <= TRIG_PULSE_NS:
        print(f"[singlet_scan_pd] WARNING: pre_ns={p['pre_ns']} leaves no "
              f"sample between the {TRIG_PULSE_NS} ns trigger pulse and the "
              f"readout, so there is no clean pre-window. Use pre_ns >= "
              f"{TRIG_PULSE_NS + 2 * SAMPLE_NS}.")
    if p["readout_ns"] < 2 * SAMPLE_NS:
        print(f"[singlet_scan_pd] NOTE: readout_ns={p['readout_ns']} covers "
              f"{p['readout_ns'] / SAMPLE_NS:.1f} samples at 1 MS/s. That is "
              f"workable -- the routine integrates the amplifier's whole "
              f"response bump, not just the samples during the optical pulse "
              f"-- but it leaves no margin, so check the burst-shape plot.")
    if p["gate_spacing_ns"] < MIN_SAFE_GATE_SPACING_NS:
        print(f"[singlet_scan_pd] WARNING: gates are only "
              f"{p['gate_spacing_ns']} ns apart. The DAQ trigger model may "
              f"not return to WAIT in time and edges will be dropped. Run "
              f"check_gate_timing() before trusting a long scan; below this "
              f"spacing you want the free-running + fold approach from "
              f"spin_contrast_simple_pd.py instead.")

    mode_txt = ", ".join(
        "/".join(PATTERN_LABELS[g]) for g in p["group_patterns"])
    print(f"[singlet_scan_pd] pol={p['pol_ns']} probe={p['probe_ns']} "
          f"read={p['readout_ns']} uwave={uwave_ns} tail={p['tail_ns']} "
          f"-> block={block} ns, period={period} ns ({period * 1e-6:.3f} ms); "
          f"burst={p['burst_samples']} samples "
          f"(pre={p['pre_ns']}, post={p['post_ns']})")
    print(f"[singlet_scan_pd] gate order: {mode_txt} -- {n_blocks} blocks "
          f"and {n_blocks} trigger edges per period, "
          f"{p['reps_per_period']} repetition(s) per period")

    seq = Sequence()

    # ---- DAQ trigger: one edge per gate, pre_ns before each readout ----
    trig_train = []
    cursor = 0
    for t in p["trig_starts_ns"]:
        trig_train.append((t - cursor, LOW))
        trig_train.append((TRIG_PULSE_NS, HIGH))
        cursor = t + TRIG_PULSE_NS
    trig_train.append((period - cursor, LOW))
    trig_train = _clean(trig_train)
    seq.setDigital(do_daq_trigger,
                   _check_train("daq_trigger", trig_train, period))

    # ---- Sample clock: an APD-era leftover.  The DAQ ignores it -- it
    #      latched samples for the tagger.  Kept only as a per-period marker
    #      to trigger a scope on while debugging the PD front end. ----
    if do_sample_clock != do_daq_trigger:
        clk_train = _clean([
            (period - 200, LOW),
            (100, HIGH),
            (100, LOW),
        ])
        seq.setDigital(do_sample_clock,
                       _check_train("sample_clock", clk_train, period))
    else:
        print("[singlet_scan_pd] do_sample_clock is the same channel as the "
              "DAQ trigger; skipping the clock train")

    # ---- Microwaves ----
    mw_train = [(front - uwave_delay, LOW)]
    for use_mw in p["block_use_mw"]:
        mw_train.extend(_block_train(LOW, HIGH if use_mw else LOW, LOW, LOW, p))
    mw_train.append((rep_pad_ns + uwave_delay, LOW))
    mw_train = _clean(mw_train)
    seq.setDigital(do_sig_gen_gate, _check_train("microwave", mw_train, period))

    # ---- Ti:sapph AOM: HIGH through the probe only, LOW during the readout ----
    tis_train = [(front - tisapph_delay, LOW)]
    for use_tis in p["block_use_tisapph"]:
        tis_train.extend(
            # _block_train(LOW, LOW, HIGH if use_tis else LOW, LOW, p))
            _block_train(LOW, LOW, LOW, HIGH if use_tis else LOW, p))
            # _block_train(HIGH if use_tis else LOW, LOW, LOW, LOW, p))
            # _block_train(LOW, LOW, LOW if use_tis else LOW, LOW, p))
            # _block_train(LOW, LOW, LOW, HIGH, p))
    tis_train.append((rep_pad_ns + tisapph_delay, LOW))
    tis_train = _clean(tis_train)
    seq.setDigital(do_tisapph_aom, _check_train("tisapph", tis_train, period))

    # ---- Spin polarization / readout laser(s) ----
    # If polarization and readout share one physical laser they must be one
    # train, or the second setDigital call overwrites the first.
    if spin_pol_laser_name == readout_laser_name:
        shared_delay = max(spin_pol_delay, readout_delay)
        laser_train = [(front - shared_delay, LOW)]
        for _ in range(n_blocks):
            laser_train.extend(_block_train(HIGH, LOW, LOW, HIGH, p))
            # laser_train.extend(_block_train(HIGH, LOW, LOW, LOW, p))
        # for use_tis in p["block_use_tisapph"]:
        #       laser_train.extend(_block_train(HIGH, LOW, HIGH if use_tis else LOW, HIGH, p))
        laser_train.append((rep_pad_ns + shared_delay, LOW))
        laser_train = _clean(laser_train)
        _check_train("laser", laser_train, period)
        tb.process_laser_seq(seq, readout_vkey, laser_train)
    else:
        pol_train = [(front - spin_pol_delay, LOW)]
        for _ in range(n_blocks):
            pol_train.extend(_block_train(HIGH, LOW, LOW, LOW, p))
        pol_train.append((rep_pad_ns + spin_pol_delay, LOW))
        pol_train = _clean(pol_train)
        _check_train("spin_pol_laser", pol_train, period)
        tb.process_laser_seq(seq, spin_pol_vkey, pol_train)

        read_train = [(front - readout_delay, LOW)]
        for _ in range(n_blocks):
            read_train.extend(_block_train(LOW, LOW, LOW, HIGH, p))
        read_train.append((rep_pad_ns + readout_delay, LOW))
        read_train = _clean(read_train)
        _check_train("readout_laser", read_train, period)
        tb.process_laser_seq(seq, readout_vkey, read_train)

    final = OutputState([], 0.0, 0.0)

    # Return the FULL breakdown, not just the period.  The routine runs in a
    # different process from this one (LabRAD), reading a config that may have
    # been loaded at a different time, so anything it re-derives locally can
    # silently disagree with what actually runs.  These are the numbers the
    # hardware is really using.  Field order is RETURN_LAYOUT.
    ret = [p[name] for name in RETURN_SCALARS]
    ret.extend(p["readout_starts_ns"])
    ret.extend(p["trig_starts_ns"])
    return seq, final, [int(v) for v in ret]


if __name__ == "__main__":
    # Pure-arithmetic check first: no config, no hardware.
    LABEL = {0: "ms0_off", 1: "ms0_on", 2: "ms1_off", 3: "ms1_on"}
    for mode, name in ((ALT_FIXED_A, "0  fixed A"),
                       (ALT_FIXED_B, "1  fixed B"),
                       (ALT_PER_REP, "2  alternating")):
        d = plan_timing(
            pol_ns=2000, probe_ns=1_000_000, readout_ns=1000, uwave_ns=100,
            transient_ns=1000, meas_buffer_ns=1000,
            uwave_delay_ns=0, spin_pol_delay_ns=0, readout_delay_ns=0,
            tisapph_delay_ns=0, alt_mode=mode,
        )
        gates = []
        for mw, tis in zip(d["block_use_mw"], d["block_use_tisapph"]):
            gates.append(f"ms{int(mw)}_{'on' if tis else 'off'}")
        print(f"\nalt_mode {name}")
        print(f"  {'blocks':22s} {d['n_blocks']}  "
              f"({d['reps_per_period']} rep(s) per period)")
        print(f"  {'gate order':22s} {', '.join(gates)}")
        print(f"  {'period (ms)':22s} {d['period_ns'] * 1e-6:.4f}")
        print(f"  {'ms per repetition':22s} "
              f"{d['period_ns'] * 1e-6 / d['reps_per_period']:.4f}")
        print(f"  {'burst_samples':22s} {d['burst_samples']}")

    from utils import common

    cfg = common.get_config_dict()
    #        pol   probe  read  ind  pol_vkey    readout_vkey   pre    post
    #        rep_pad  trim  gap  alt_mode
    args = [2000, 10e3, 1000, 0, "SPIN_POL", "SPIN_READOUT", 5000, 10000,
            10000, 0, 0, ALT_PER_REP]
    seq, final, ret = get_seq(None, cfg, args)
    print("\nreturn:")
    parsed = parse_return(ret)
    for name in RETURN_SCALARS:
        print(f"  {name:24s} {parsed[name]}")
    print(f"  {'readout_starts_ns':24s} {parsed['readout_starts_ns']}")
    print(f"  {'trig_starts_ns':24s} {parsed['trig_starts_ns']}")
    seq.plot()