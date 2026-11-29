"""Two-block correlated RQS, four storage/retrieval phase cycles.

All timings are prevalidated by the host. No hardware runs on import.
The final Z measurement is phase-cycled in offline analysis.
"""
from qm import qua
from servers.timing.sequencelibrary.QM_opx import seq_utils
from servers.timing.sequencelibrary.QM_opx.camera import base_scc_sequence


def get_seq(base_scc_seq_args, waits, axes, offsets, counts,
            first_ids, second_ids, lags, store_phases, retrieve_phases, num_reps=1,
            simulation_mw_only=False):
    if not first_ids or not (len(first_ids)==len(second_ids)==len(lags)==len(store_phases)==len(retrieve_phases)):
        raise ValueError("Inconsistent correlation step arrays")
    if min(waits)<4 or min(lags)<4:
        raise ValueError("QUA waits must be >=4 cycles")
    buffer=seq_utils.get_widefield_operation_buffer()
    with qua.program() as seq:
        seq_utils.init()
        if not simulation_mw_only:
            seq_utils.macro_run_aods()
        gap=qua.declare(int,value=waits)
        axis=qua.declare(int,value=axes)
        offset=qua.declare(int,value=offsets)
        count=qua.declare(int,value=counts)
        r=qua.declare(int)
        s=qua.declare(int)
        lag=qua.declare(int)
        a=qua.declare(int)
        b=qua.declare(int)
        j=qua.declare(int)
        k=qua.declare(int)
        def pi2_x(inds, phase):
            with qua.if_(phase==0):
                seq_utils.macro_pi_on_2_pulse(inds,phase=0)
            with qua.else_():
                seq_utils.macro_pi_on_2_pulse(inds,phase=180)
        def block(inds, mask):
            qua.assign(k,offset[mask])
            with qua.for_(j,0,j<count[mask],j+1):
                qua.wait(gap[k+j])
                with qua.if_(axis[k+j]==0):
                    seq_utils.macro_pi_pulse(inds,phase=0)
                with qua.else_():
                    seq_utils.macro_pi_pulse(inds,phase=90)
            qua.wait(gap[k+count[mask]])
        def signal(inds, step):
            r,s,lag,a,b=step
            qua.align()
            seq_utils.macro_pi_on_2_pulse(inds,phase=90)
            block(inds,r)
            pi2_x(inds,a)
            qua.wait(lag)
            pi2_x(inds,b)
            block(inds,s)
            seq_utils.macro_pi_on_2_pulse(inds,phase=270)
            qua.align()
            qua.wait(buffer)
        with qua.for_each_((r,s,lag,a,b),(first_ids,second_ids,lags,store_phases,retrieve_phases)):
            if simulation_mw_only:
                # Simulator diagnostic only: same sensing macro, no optical
                # preparation, SCC, trigger wait or step pause.
                for _ in range(num_reps):
                    signal(base_scc_seq_args[-1], (r,s,lag,a,b))
            else:
                base_scc_sequence.macro(base_scc_seq_args,[signal],(r,s,lag,a,b),num_reps,reference=True)
    return seq,[]


if __name__ == "__main__":
    # Run this file in VS Code or with python -m, from the Dioptric environment.
    # These defaults are convenient for a short diagnostic. CLI overrides optional.
    import argparse
    import copy
    import tempfile
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
    import numpy as np
    from qm import QuantumMachinesManager, SimulationConfig
    from utils import common
    from majorroutines.widefield.rqs_c13_correlation import build_protocol, sequence_args

    parser = argparse.ArgumentParser(description="Simulate correlated RQS (never execute hardware)")
    parser.add_argument("--duration-us", type=float, default=6.)
    parser.add_argument("--n-pi", type=int, default=2)
    parser.add_argument("--lag-us", type=float, default=15.)
    parser.add_argument("--pair", nargs=2, default=["R1", "R2"])
    parser.add_argument("--mask-mode", choices=["multisine", "uniform"], default="multisine")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--bank-size", type=int, default=8192)
    parser.add_argument("--wait-corrections-cc", nargs=3, type=int, default=[0, 0, 0])
    parser.add_argument("--wait-corrections-s-cc", nargs=3, type=int, default=None)
    parser.add_argument("--lag-correction-cc", type=int, default=0)
    parser.add_argument("--pilot-corrections", action="store_true", help="Use measured two-X-pulse chain-1 corrections")
    parser.add_argument("--full-scc", action="store_true", help="Include optical and SCC; may show only first shot due to trigger/pause")
    parser.add_argument("--phase", choices=["all", "++", "+-", "-+", "--"], default="all")
    parser.add_argument("--sim-us", type=float, default=None)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--out", default=None, help="Optional simulation PNG path")
    args = parser.parse_args()

    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config_module = common.get_config_module()
    config = config_module.config
    opx_config = copy.deepcopy(config_module.opx_config)
    # Never mutate the live configuration; use its calibrated MW widths.
    uwave_ind = 1
    mw = config["Microwaves"]["VirtualSigGens"][uwave_ind]
    pi_ns = int(mw["pi_pulse"])
    pi2_ns = int(mw["pi_on_2_pulse"])
    if args.pilot_corrections:
        from majorroutines.widefield.rqs_c13_correlation import PILOT_R_CC,PILOT_S_CC,PILOT_LAG_CC
        if args.n_pi!=2 or (pi_ns,pi2_ns)!=(92,44):
            raise ValueError("Measured pilot corrections apply only to two X pulses with 92/44 ns widths")
        args.wait_corrections_cc=PILOT_R_CC
        args.wait_corrections_s_cc=PILOT_S_CC
        args.lag_correction_cc=PILOT_LAG_CC
    proto = build_protocol(
        duration_us=args.duration_us, n_pi=args.n_pi, n_masks=2,
        seed=args.seed, bank_size=args.bank_size, mask_mode=args.mask_mode,
        pairs=[tuple(args.pair)], lag_ns=[round(args.lag_us * 1000)],
        pi_ns=pi_ns, pi2_ns=pi2_ns,
        wait_corrections_cc=args.wait_corrections_cc,
        wait_corrections_s_cc=args.wait_corrections_s_cc,
        lag_correction_cc=args.lag_correction_cc,
    )
    labels = lambda row: ("+" if row["a"] == 1 else "-") + ("+" if row["b"] == 1 else "-")
    rows = [i for i,row in enumerate(proto["steps"])
            if args.phase == "all" or labels(row) == args.phase]
    print("Simulation: T =", args.duration_us, "us per block; pi =", pi_ns,
          "ns; pi/2 =", pi2_ns, "ns; storage lag =", args.lag_us, "us", flush=True)
    for name in dict.fromkeys(args.pair):
        m = proto["masks"][name]
        print(name, "nominal pi centers (ns):", m["pulse_centers_ns"],
              "axes (deg):", m["axes_deg"], "waits (cc):", m["corrected_gaps_cc"], flush=True)
    print("Phase rows:", [labels(proto["steps"][i]) for i in rows], flush=True)
    base = [
        [[109.062, 107.003], [110.183, 105.383]],
        [1000, 1000], [1.0, 1.0],
        [[73.477, 72.33], [74.328, 70.992]],
        [168, 184], [1.0, 1.0],
        [False, False], [uwave_ind],
    ]
    seq, _ = get_seq(base, *sequence_args(proto, rows), 1,
                     simulation_mw_only=not args.full_scc)
    # The microwave-only mode exercises all phase branches without camera waits.
    # Full SCC mode may stop at the first trigger/pause as in other sequences.
    sim_us = args.sim_us
    if sim_us is None:
        sim_us = (max(400., 2*args.duration_us+args.lag_us+200.) if args.full_scc
                  else max(100., len(rows)*(2*args.duration_us+args.lag_us+30.)))
    sim_config = SimulationConfig(duration=int(np.ceil(sim_us * 1000 / 4)))
    qmm = QuantumMachinesManager(**config["DeviceIDs"]["QM_opx_args"])
    # Direct simulator API: do not open a physical QM, execute a job,
    # or close all quantum machines (which could disrupt another experiment).
    sim = qmm.simulate(opx_config, seq, sim_config)
    samples = sim.get_simulated_samples()
    if not args.full_scc:
        # The configured microwave switch has a constant IQ delay; relative
        # switch-edge timing therefore measures the inter-pulse gaps directly.
        el = opx_config["elements"][seq_utils.get_sig_gen_element(uwave_ind)]
        port = next(iter(el["digitalInputs"].values()))["port"]
        outputs = getattr(samples, port[0])
        candidates = [np.asarray(v, float) for k,v in outputs.digital.items()
                      if str(k).split("-")[-1] == str(port[-1])]
        if not candidates:
            raise RuntimeError("No microwave switch samples in simulator output")
        on = max(candidates, key=lambda v: np.ptp(v)) > .5
        edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        windows = list(zip(edges[::2], edges[1::2]))
        expected_widths = [pi2_ns]+[pi_ns]*args.n_pi+[pi2_ns]*2+[pi_ns]*args.n_pi+[pi2_ns]
        nwin = len(expected_widths)
        print("Microwave switch windows:", len(windows), "expected:", len(rows)*nwin, flush=True)
        corrections = [[], [], [], [], [], [], []]
        if len(windows) != len(rows)*nwin:
            print("Incomplete timing report: increase --sim-us or inspect extra pulses.", flush=True)
        else:
            for shot, row_id in enumerate(rows):
                row = proto["steps"][row_id]
                win = np.asarray(windows[shot*nwin:(shot+1)*nwin], dtype=int)
                widths = win[:,1]-win[:,0]
                if not np.array_equal(widths, expected_widths):
                    print("Pulse width mismatch:", widths.tolist(), flush=True)
                    corrections = None
                    break
                gaps = win[1:,0]-win[:-1,1]
                n = args.n_pi
                for role,(measured, name) in enumerate([(gaps[:n+1],row["r"]),(gaps[n+2:],row["s"])]):
                    ideal = np.asarray(proto["masks"][name]["gaps_cc"])*4
                    residual = measured-ideal
                    corrections[3*role].append(int(residual[0]))
                    corrections[3*role+1].extend(map(int,residual[1:-1]))
                    corrections[3*role+2].append(int(residual[-1]))
                    print(labels(row),name,"measured gaps ns:",measured.tolist(),
                          "residual ns:",residual.tolist(),flush=True)
                lag_error = int(gaps[n+1]-row["lag_ns"])
                corrections[6].append(lag_error)
                print(labels(row),"storage lag ns:",int(gaps[n+1]),"residual ns:",lag_error,flush=True)
            if corrections is not None:
                print("Residuals by gap type (ns), R/S/lag:",[sorted(set(x)) for x in corrections],flush=True)
                if all(x and set(x)=={0} for x in corrections):
                    print("PASS: all measured microwave gaps match requested timing exactly",flush=True)
                if all(len(set(x))==1 for x in corrections):
                    cs = args.wait_corrections_s_cc or args.wait_corrections_cc
                    proposed = [int(x[0])+4*c for x,c in zip(corrections,
                                [*args.wait_corrections_cc,*cs,args.lag_correction_cc])]
                    if all(x>=0 and x%4==0 for x in proposed):
                        print("Candidate wait_corrections_cc =",tuple(x//4 for x in proposed[:3]),
                              "wait_corrections_s_cc =",tuple(x//4 for x in proposed[3:6]),
                              "lag_correction_cc =",proposed[6]//4,flush=True)
                else:
                    print("Nonuniform residuals within block role; inspect phase/loop overhead.",flush=True)
    samples.con1.plot()
    fig = plt.gcf()
    out = Path(args.out) if args.out else Path(tempfile.gettempdir()) / "rqs_c13_correlation_sim.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("Simulation plot:", out, flush=True)
    if not args.no_show:
        plt.show(block=True)
    else:
        plt.close("all")
