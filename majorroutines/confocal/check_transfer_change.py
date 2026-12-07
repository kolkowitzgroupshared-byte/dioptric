# -*- coding: utf-8 -*-
"""
Measure the effect of a transfer change (binary, want_rel, burst size).

Run ONCE BEFORE the change and ONCE AFTER. Results are saved to a JSON file
beside this script, so the two runs do NOT have to be in the same Python
session -- which matters, because you restart the LabRAD server in between.

    from majorroutines.confocal import check_transfer_change

    check_transfer_change.measure(nv_sig, label="ascii")    # before
    # ... edit the server, restart it, reconnect ...
    check_transfer_change.measure(nv_sig, label="binary")   # after

    check_transfer_change.report()      # re-print the comparison any time


WHY NOT benchmark_transfer()
----------------------------
It sweeps the arm SIZE to fit transfer-time vs sample-count. On this rig the
second and later arms come back holding exactly the first arm's sample count:

     40      2,560     0.3s  ok
     80      5,120     got 2560/5120   <- stale
    130      8,320     got 2560/8320   <- stale
    186     11,904     got 2560/11904  <- stale

Re-arming at a DIFFERENT size does not take effect. A real scan never does
that -- every arm is the same 186 reps -- which is why scans work fine and
only the benchmark trips over it.

So this measures what actually matters: ONE fixed arm size, the same one your
scan uses, timed over several repeats. No fit, no size sweep, no bug.


WHY IT ALSO CHECKS THE VOLTAGES
-------------------------------
Binary transfer sends raw bytes and depends on ':FORM:BORD SWAP' matching your
machine's endianness. Get that wrong and the data comes back FASTER AND WRONG
-- plausible-looking floats that are byte-swapped garbage. Speed alone cannot
catch that, so the gate levels are recorded too and compared across runs.
"""
import json
import os
import time

import numpy as np

STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "transfer_runs.json")


def _load():
    if not os.path.exists(STORE):
        return {}
    try:
        with open(STORE) as f:
            return json.load(f)
    except Exception:
        return {}


def _save(store):
    with open(STORE, "w") as f:
        json.dump(store, f, indent=2)


def _get_routine(routine=None):
    if routine is not None:
        return routine
    try:
        from majorroutines.confocal import (
            confocal_resonance_singlet_scan_pd as r)
    except ImportError:
        import confocal_resonance_singlet_scan_pd as r
    return r


def measure(nv_sig, label, routine=None, n_repeat=8, want_rel=True,
            reps_per_arm=None,
            max_samples_per_arm=12_000, uwave_ind=0, vrange=1.0,
            srate=1_000_000, probe_ns=1_000_000, readout_ns=1000,
            pol_ns=None, pre_ns=5000, post_ns=10000, trig_trim_ns=0,
            gap_ns=1000, alt_mode=None, digitizer=None, prime_reps=32):
    """Time one fixed-size arm, repeated n_repeat times. Save under `label`."""
    R = _get_routine(routine)
    import utils.tool_belt as tb
    from utils.constants import VirtualLaserKey

    if alt_mode is None:
        alt_mode = R.ALT_PER_REP

    pulsegen_server = tb.get_server_pulse_streamer()
    dig = digitizer or R.get_digitizer(vrange=vrange, srate=srate)

    readout_vkey = VirtualLaserKey.SPIN_READOUT
    spin_pol_vkey = VirtualLaserKey.SPIN_POL
    if pol_ns is None:
        pol_ns = R._get_pulse_duration_ns(
            nv_sig, spin_pol_vkey,
            tb.get_virtual_laser_dict(spin_pol_vkey)["duration"])

    args = R.build_seq_args(pol_ns, probe_ns, readout_ns, uwave_ind,
                            spin_pol_vkey, readout_vkey, pre_ns, post_ns,
                            trig_trim_ns=trig_trim_ns, gap_ns=gap_ns,
                            alt_mode=alt_mode)
    ret = pulsegen_server.stream_load(R.SEQ_NAME, tb.encode_seq_args(args))
    plan = R.plan_from_seq_ret(ret)

    burst = plan["burst_samples"]
    n_blocks = int(plan["n_blocks"])
    rpp = int(plan["reps_per_period"])
    period_s = plan["period_ns"] * 1e-9

    reps, samples = R._arm_sizing(10 ** 9, burst, reps_per_arm,
                                  max_samples_per_arm, rpp)
    n_per = reps // rpp
    n_trig = n_blocks * n_per
    acq_s = n_per * period_s

    # THE POINT OF want_rel: with it False the server asks the DAQ for
    # 'READ' instead of 'READ,REL' -- one number per sample instead of two.
    # measure() drives the digitizer directly, so unlike main() nothing sets
    # this for us; without it a 'norel' run silently still fetches timestamps
    # and comes back 1.00x, which is exactly what happened the first time.
    rel_supported = hasattr(dig, "want_rel")
    if rel_supported:
        dig.want_rel = bool(want_rel)
    elif not want_rel:
        print("  WARNING: this pd_daq_counter.py has no want_rel attribute, "
              "so timestamps are ALWAYS fetched and want_rel=False does "
              "nothing. Add 'self.want_rel = True' to PDDaqDigitizer.__init__ "
              "and pass it through read_traces().")

    print(f"\n=== '{label}' : timing {n_repeat} identical arms ===")
    print(f"  {reps} reps/arm, {n_trig} triggers, {samples:,} samples")
    print(f"  acquisition per arm is fixed at {acq_s:.3f} s")
    print(f"  want_rel = {bool(want_rel) if rel_supported else 'UNSUPPORTED'}"
          f"   ({'READ' if rel_supported and not want_rel else 'READ,REL'}"
          f" -> {1 if rel_supported and not want_rel else 2} numbers/sample)\n")

    dig.timeout_s = float(max(30.0, 20.0 * acq_s + 60.0))
    walls, ok = [], 0
    for i in range(int(n_repeat)):
        t0 = time.time()
        dig.arm(num_triggers=n_trig, samples_per_trigger=burst)
        pulsegen_server.stream_start(int(n_per))
        traces = dig.read_traces()
        wall = time.time() - t0
        good = traces is not None and np.asarray(traces).size == samples
        ok += bool(good)
        walls.append(wall)
        print(f"    arm {i + 1:>2}: {wall:6.2f} s"
              + ("" if good else "   <- CAPTURE FAILED"))

    if ok < 2:
        print(f"\n  only {ok}/{n_repeat} arms succeeded -- cannot time this. "
              f"Check the trigger cable and the Keithley server console.")
        return None

    # Drop the first arm: it carries one-off setup the rest do not.
    w = np.asarray(walls[1:] if len(walls) > 2 else walls, dtype=float)
    wall_med = float(np.median(w))
    xfer = max(wall_med - acq_s, 1e-6)

    out = {
        "label": label, "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "reps_per_arm": int(reps), "samples_per_arm": int(samples),
        "arms_ok": int(ok), "arms_tried": int(n_repeat),
        "wall_median_s": wall_med, "acq_s": float(acq_s),
        "transfer_s": float(xfer),
        "samples_per_s": float(samples / xfer),
        "walls_s": [float(x) for x in walls],
        "want_rel": bool(want_rel) if rel_supported else None,
    }

    # ---------- correctness ----------
    print(f"\n=== '{label}' : reading gate levels ===")
    diag = R.check_gate_timing(nv_sig, uwave_ind=uwave_ind, num_reps=400,
                               probe_ns=probe_ns, readout_ns=readout_ns,
                               pol_ns=pol_ns, pre_ns=pre_ns, post_ns=post_ns,
                               trig_trim_ns=trig_trim_ns, gap_ns=gap_ns,
                               alt_mode=alt_mode, vrange=vrange, srate=srate,
                               digitizer=dig, do_plot=False)
    b = np.asarray(diag["burst_by_gate"], dtype=float)
    out["gate_peak_v"] = [float(np.nanmax(x)) for x in b]
    # Baseline-subtracted signal. The raw peak carries the PD's DC dark level,
    # which drifts between runs on its own -- comparing that flags ordinary
    # baseline wander as if it were a decode error. The bump ABOVE the settled
    # tail is what a wrong byte order would actually destroy.
    out["gate_signal_v"] = [float(np.nanmax(x) - np.nanmedian(x[-4:]))
                            for x in b]
    out["burst_mean_v"] = float(np.nanmean(b))

    store = _load()
    store[label] = out
    _save(store)
    print(f"\n  saved as '{label}' in {STORE}")
    _report(store)
    return out


def _report(store=None):
    store = store or _load()
    if len(store) < 2:
        print("\n  (one run saved -- run again after the change to compare)")
        return
    labels = sorted(store, key=lambda k: store[k]["when"])
    w = max(14, max(len(x) for x in labels) + 2)
    line = "=" * (20 + w * len(labels))
    print("\n" + line); print("TRANSFER COMPARISON"); print(line)
    print(f"  {'':18}" + "".join(f"{x:>{w}}" for x in labels))
    print("  " + "-" * (18 + w * len(labels)))

    def row(name, key, fmt="{:,.0f}"):
        print(f"  {name:18}" + "".join(
            fmt.format(store[x][key]).rjust(w) for x in labels))

    row("samples/arm", "samples_per_arm")
    row("wall/arm s", "wall_median_s", "{:.2f}")
    row("acquisition s", "acq_s", "{:.2f}")
    row("transfer s", "transfer_s", "{:.2f}")
    row("samples/s", "samples_per_s")
    if all("want_rel" in store[x] for x in labels):
        print(f"  {'want_rel':18}" + "".join(
            str(store[x]["want_rel"]).rjust(w) for x in labels))
    print("  " + "-" * (18 + w * len(labels)))

    base, last = store[labels[0]], store[labels[-1]]
    sp = last["samples_per_s"] / max(base["samples_per_s"], 1e-9)
    print(f"\n  SPEED   {labels[-1]} is {sp:.2f}x "
          f"{'faster' if sp > 1 else 'SLOWER'} than {labels[0]}")
    saved = (base["transfer_s"] - last["transfer_s"]) * 452 * 16 * 5 / 3600
    if abs(saved) > 0.05:
        print(f"          -> {saved:+.1f} h on a 16-wavelength x 5-run scan")

    print(f"\n  CORRECTNESS   baseline-subtracted signal must be unchanged")
    key = ("gate_signal_v" if "gate_signal_v" in base and
           "gate_signal_v" in last else "gate_peak_v")
    if key == "gate_peak_v":
        print("    (old file: comparing raw peaks, which include DC drift)")
    a = np.asarray(base[key], dtype=float)
    bb = np.asarray(last[key], dtype=float)
    print(f"    {labels[0]:>12}: " + "  ".join(f"{v:+.6f}" for v in a))
    print(f"    {labels[-1]:>12}: " + "  ".join(f"{v:+.6f}" for v in bb))
    worst = float(np.nanmax(np.abs(bb - a)) / max(np.nanmax(np.abs(a)), 1e-12))
    print(f"    worst difference: {worst:.2%} of the signal")

    if not np.all(np.isfinite(bb)):
        print("\n  ** FAIL ** non-finite voltages. The binary decode is "
              "broken; revert USE_BINARY_TRANSFER to False.")
    elif worst > 0.25:
        print("\n  ** FAIL ** the voltages moved far more than noise explains."
              "\n     Byte order or word width. Try ':FORM:BORD NORM' instead"
              "\n     of SWAP, or ':FORM:DATA REAL,32' with datatype='f'."
              "\n     Revert to ASCII until it reads the same as before.")
    elif worst > 0.05:
        print("\n  MARGINAL -- larger than noise should give. Re-run both.")
    else:
        print("\n  PASS -- same numbers, so the speedup is real. Keep it.")
    print(line)


def report():
    _report()


if __name__ == "__main__":
    report()