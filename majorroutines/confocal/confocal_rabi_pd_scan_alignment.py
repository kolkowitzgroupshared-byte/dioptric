# -*- coding: utf-8 -*-
"""
Find the sub-sample alignment offset.

The DAQ's trigger latency has a fraction-of-a-microsecond part that
find_shift() cannot see -- it only resolves whole samples. So you cannot
calculate where the sample boundaries fall; you have to scan for them.

align_ns slides the whole sequence relative to the trigger in 100 ns steps.
At the right value the 1 us readout flash sits inside a single sample
instead of straddling two, and a 1-sample window becomes possible.

Metric: fraction of the readout light in the brightest single sample.
  1.0  -> entirely in one sample, perfectly aligned
  0.5  -> split evenly across two, worst case
Using a fraction rather than an absolute level means laser drift during the
scan does not bias the result.
"""

import numpy as np

# EDIT to your module path
from majorroutines.confocal.confocal_rabi_pd import (
    check_readout_windows, window_idx, SAMPLE_NS,
)


def scan_alignment(
    polarization_ns=2000,
    readout_ns=1000,
    gap_ns=2000,
    tail_ns=2000,
    max_tau_ns=500,
    num_reps=2000,
    step_ns=100,
    vrange=0.1,
    pd_sign=1.0,
    uwave_power_dbm=None,      # MW off -- alignment is a laser question
):
    print(f"{'align':>6} {'peak mV':>9} {'2-sample mV':>12} {'in one':>8}")
    print("-" * 40)

    rows = []
    for align_ns in range(0, SAMPLE_NS, int(step_ns)):
        r = check_readout_windows(
            polarization_ns=polarization_ns, readout_ns=readout_ns,
            gap_ns=gap_ns, tail_ns=tail_ns, max_tau_ns=max_tau_ns,
            num_reps=num_reps, vrange=vrange, pd_sign=pd_sign,
            uwave_power_dbm=uwave_power_dbm, align_ns=align_ns,
            do_plot=False,
        )
        if r is None:
            print(f"{align_ns:>6}  capture failed")
            continue

        fold, shift, plan = r["fold"], r["shift"], r["plan"]
        n = fold.size

        base_i = window_idx(plan["base_start_ns"], plan["base_end_ns"],
                            shift, n, pad=0)
        base = float(fold[base_i].mean())

        ref_i = window_idx(plan["ref_readout_ns"],
                           plan["ref_readout_ns"] + plan["readout_ns"],
                           shift, n, pad=0)
        vals = fold[ref_i] - base

        total = float(vals.sum())
        peak = float(vals.max())
        frac = peak / total if total > 0 else float("nan")

        print(f"{align_ns:>6} {peak * 1e3:>9.4f} {total * 1e3:>12.4f} "
              f"{frac:>7.1%}")
        rows.append((align_ns, peak, total, frac))

    if not rows:
        print("\nno usable points")
        return None

    best = max(rows, key=lambda r: r[3])
    print(f"\nbest align_ns = {best[0]} ({best[3]:.1%} of the light in one "
          f"sample)")
    if best[3] < 0.9:
        print("  under 90% -- a 1-sample window would still clip. Either "
              "narrow the scan around this value with step_ns=25, or stay "
              "with the 2-sample window.")
    else:
        print(f"  pass align_ns={best[0]} to main() and set pad=0 in "
              "window_idx for a genuine 1-sample readout.")

    totals = np.array([r[2] for r in rows])
    spread = (totals.max() - totals.min()) / totals.mean()
    print(f"  2-sample total varied {spread:.1%} across the scan "
          f"(should be near zero -- larger means laser drift, not alignment)")
    return rows


if __name__ == "__main__":
    scan_alignment()