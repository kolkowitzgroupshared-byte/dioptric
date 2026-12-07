# -*- coding: utf-8 -*-
"""
benchmark_rearm -- how small can GUARD_NS be?

Finds the shortest DAQ idle time that still catches every trigger, and turns
it into a GUARD_NS value for resonance_tisapph_singlet_scan_pd.py.

WHY SWEEPING THE PROBE MEASURES THE GUARD
After each trigger the DAQ records one burst (pre + readout + post) and is
then idle until the next trigger:

    idle = block_ns - burst_samples * SAMPLE_NS

GUARD_NS (in the tail) and probe_ns (before the readout) both add to that idle
time one-for-one. So sweeping probe_ns at the CURRENT GUARD_NS measures exactly
what a larger GUARD_NS would buy -- no edits to the sequence file needed.

Each setting runs real-sized arms (same sizing as the sweep) through the
sweep's own check_rearm(). A setting passes only if every arm returns every
burst; a timeout or an exception counts as a failure. Microwaves and the
Ti:sapph are not needed -- the DAQ only sees trigger edges.

Put this file next to the sweep (majorroutines/confocal/) and run
    benchmark_rearm(nv_sig)
with the same pol/readout/pre/post/gap/alt_mode you use for the real sweep.
"""

import utils.tool_belt as tb
from utils.constants import VirtualLaserKey
from majorroutines.confocal.confocal_resonance_singlet_scan_pd import (
    ALT_PER_REP,
    SAMPLE_NS,
    SEQ_NAME,
    _arm_sizing,
    _get_pulse_duration_ns,
    build_seq_args,
    get_digitizer,
    plan_from_seq_ret,
)
from majorroutines.confocal.confocal_resonance_singlet_probe_sweep_pd import (
    check_rearm,
)

# Long (safe) to short. Idle time at each is roughly pol + pi pulse + probe.
DEFAULT_PROBES_NS = (150_000, 100_000, 80_000, 60_000, 50_000, 40_000,
                     30_000, 25_000, 20_000, 15_000, 10_000, 5_000, 0)


def benchmark_rearm(
    nv_sig,
    probe_list_ns=DEFAULT_PROBES_NS,
    arms_per_setting=20,
    margin_ns=10_000,
    # ---- use the SAME values as the real sweep ----
    num_reps=4096,
    readout_ns=1000,
    pol_ns=None,
    pre_ns=5000,
    post_ns=4000,
    gap_ns=1000,
    trig_trim_ns=0,
    alt_mode=ALT_PER_REP,
    uwave_ind=0,
    max_samples_per_arm=12_000,
    vrange=1.0,
    srate=1_000_000,
    offset_v=0.0,
    digitizer=None,
):
    """Print a pass/fail table vs DAQ idle time and a recommended GUARD_NS.

    Returns a list of (probe_ns, idle_ns, passed). Takes a few minutes; each
    failing setting costs one DAQ timeout (>= 10 s).
    """
    tb.reset_cfm()
    pulsegen = tb.get_server_pulse_streamer()
    dig = digitizer or get_digitizer(vrange=vrange, srate=srate,
                                     offset_v=offset_v)

    pol_vkey = VirtualLaserKey.SPIN_POL
    read_vkey = VirtualLaserKey.SPIN_READOUT
    if pol_ns is None:
        pol_ns = _get_pulse_duration_ns(
            nv_sig, pol_vkey, tb.get_virtual_laser_dict(pol_vkey)["duration"])

    def load(probe_ns):
        args = build_seq_args(int(pol_ns), int(probe_ns), int(readout_ns),
                              uwave_ind, pol_vkey, read_vkey, pre_ns, post_ns,
                              trig_trim_ns=trig_trim_ns, gap_ns=gap_ns,
                              alt_mode=alt_mode)
        enc = tb.encode_seq_args(args)
        plan = plan_from_seq_ret(pulsegen.stream_load(SEQ_NAME, enc))
        idle = int(plan["block_ns"]) - int(plan["burst_samples"]) * SAMPLE_NS
        return enc, plan, idle

    # Timing at probe 0 -- the point the guard has to protect.
    try:
        _, plan0, idle0 = load(0)
    except Exception:
        tb.reset_cfm()
        raise RuntimeError(
            "probe 0 does not load. The first DAQ trigger sits pre_ns before "
            "the readout, which at probe 0 lands before t = 0 when front + "
            "pol + pi pulse < ~2 us. GUARD_NS cannot fix that; a longer pol "
            "can.")
    extra_tail_now = int(plan0["tail_ns"]) - int(plan0["post_ns"])

    # Same arm size as the real sweep, so the DAQ does the same work per arm.
    reps_per_arm, _ = _arm_sizing(int(num_reps), int(plan0["burst_samples"]),
                                  None, max_samples_per_arm,
                                  int(plan0["reps_per_period"]))

    # Timestamps on: if they affect the re-arm time at all, test the worse case.
    rel0 = getattr(dig, "want_rel", None)
    if rel0 is not None:
        dig.want_rel = True

    print(f"pol = {pol_ns} ns, burst = {plan0['burst_samples']} samples, "
          f"{reps_per_arm} reps/arm, {arms_per_setting} arms per setting")
    print(f"{'probe_us':>9} {'idle_us':>8} {'spacing_us':>11}  result")

    results = []
    try:
        for probe in sorted({int(p) for p in probe_list_ns}, reverse=True):
            enc, plan, idle = load(probe)
            result = "OK"
            for _ in range(int(arms_per_setting)):
                try:
                    ok, got, expected = check_rearm(
                        dig, pulsegen, plan, enc, num_reps=reps_per_arm,
                        verbose=False)
                    if not ok:
                        result = f"FAIL (got {got}/{expected} bursts)"
                except Exception as exc:
                    ok, result = False, f"FAIL ({type(exc).__name__})"
                if not ok:
                    break
            results.append((probe, idle, result == "OK"))
            print(f"{probe / 1e3:>9.1f} {idle / 1e3:>8.1f} "
                  f"{int(plan['block_ns']) / 1e3:>11.1f}  {result}")
    finally:
        if rel0 is not None:
            dig.want_rel = rel0
        tb.reset_cfm()

    if results and all(passed for _, _, passed in results):
        print(f"\nEvery setting passed, including probe 0 "
              f"({idle0 / 1e3:.1f} us idle). The current tail is already "
              f"enough; no GUARD_NS change needed.")
        return results

    # Shortest idle that passed, with every longer idle also passing.
    ok_idle = None
    for _, idle, passed in results:               # longest idle first
        if not passed:
            break
        ok_idle = idle
    if ok_idle is None:
        print("\nNothing passed, not even the longest idle. Check the trigger "
              "wiring and the DAQ setup before trusting any of this.")
        return results

    guard_new = extra_tail_now + max(0, ok_idle + int(margin_ns) - idle0)
    print(f"\nshortest idle that caught every trigger: {ok_idle / 1e3:.1f} us")
    print(f"idle at probe 0 now:                     {idle0 / 1e3:.1f} us "
          f"(tail - post = {extra_tail_now} ns)")
    print(f"-> set GUARD_NS = {guard_new} ns in the sequence file "
          f"(includes {margin_ns / 1e3:.0f} us margin)")
    return results
if __name__ == "__main__":
    from majorroutines.confocal.confocal_benchmark_DAQrearm import benchmark_rearm
    nv_sig = ...   # the same nv_sig you use in the sweep's control panel
    benchmark_rearm(nv_sig)