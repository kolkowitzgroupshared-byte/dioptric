"""Simulator-only timing validation; never opens or executes a physical QM."""
import copy,json
from pathlib import Path
import numpy as np
from majorroutines.widefield import rqs_optimized_correlation as opt
from majorroutines.widefield.rqs_c13_correlation import sequence_args

def validate(timeout_sec=300., padding_us=5., candidate_path=None):
    from qm import QuantumMachinesManager,SimulationConfig
    from utils import common
    from servers.timing.sequencelibrary.QM_opx import seq_utils
    from servers.timing.sequencelibrary.QM_opx.camera import rqs_optimized_correlation as seq
    c=common.get_config_module();cfg=copy.deepcopy(c.opx_config)
    mw=c.config["Microwaves"]["VirtualSigGens"][1]
    assert (int(mw["pi_pulse"]),int(mw["pi_on_2_pulse"]))==(92,44)
    base=[[[109.062,107.003],[110.183,105.383]],[1000,1000],[1.,1.],
          [[73.477,72.33],[74.328,70.992]],[168,184],[1.,1.],[False,False],[1]]
    kwargs=dict(c.config["DeviceIDs"]["QM_opx_args"])
    kwargs["timeout"]=min(30.,timeout_sec)
    qmm=QuantumMachinesManager(**kwargs)
    # QM SDK 1.1.7 sets SimulationApi._timeout=None independently
    # of the manager timeout. Bound only this local simulator client.
    sim_api=getattr(qmm,"_simulation_api",None)
    if sim_api is not None and hasattr(sim_api,"_timeout"):
        sim_api._timeout=float(timeout_sec)
    port=next(iter(cfg["elements"][seq_utils.get_sig_gen_element(1)]["digitalInputs"].values()))["port"]
    def measure(p,indices):
        program,_=seq.get_seq(base,*sequence_args(p,indices),1,simulation_mw_only=True)
        # 1 us programmed inter-shot buffer; allow additional initialization
        # and loop/control overhead. Raise on any truncated pulse window.
        duration=5000+sum(12000+p["steps"][i]["lag_ns"]+int(padding_us*1000) for i in indices)
        try:
            sim=qmm.simulate(cfg,program,SimulationConfig(duration=int(np.ceil(duration/4))))
        except TimeoutError as exc:
            raise RuntimeError("OPX simulator RPC timed out; no new timing calibration was written. Check simulator availability, then rerun.") from exc
        samples=sim.get_simulated_samples();out=getattr(samples,port[0])
        arr=max([np.asarray(v,float) for k,v in out.digital.items() if str(k).split("-")[-1]==str(port[-1])],key=np.ptp)
        edges=np.flatnonzero(np.diff(np.r_[0,(arr>.5).astype(int),0]))
        win=np.array(list(zip(edges[::2],edges[1::2])))
        at=0;res=[]
        for i in indices:
            row=p["steps"][i];m=p["masks"][row["r"]];n=m["n_pi"]
            widths=[44]+[92]*n+[44,44]+[92]*n+[44]
            w=win[at:at+len(widths)];at+=len(widths)
            if len(w)!=len(widths) or not np.array_equal(w[:,1]-w[:,0],widths):
                raise RuntimeError(("pulse width/count mismatch",i,w.tolist()))
            ideal=np.array([4*g for g in m["gaps_cc"]]+[row["lag_ns"]]+[4*g for g in m["gaps_cc"]])
            err=w[1:,0]-w[:-1,1]-ideal
            if np.any(err%4):raise RuntimeError("Fractional-cycle timing residual")
            err=err//4
            res.append((n,err[:n+1].tolist(),err[n+2:].tolist(),int(err[n+1])))
        if at!=len(win):raise RuntimeError(("extra windows",at,len(win)))
        return res
    if candidate_path is None:candidate_path=opt.CALIBRATION
    if candidate_path is not None:
        record=json.loads(Path(candidate_path).read_text(encoding="utf-8"))
        if (record.get("pi_ns"),record.get("pi2_ns"))!=(92,44):
            raise ValueError("Candidate pulse widths mismatch")
        corr=record["corrections"]
        print("Using measured candidate corrections, NOT yet validated:",corr,flush=True)
    else:
        # First pass: one representative mask of each count, all four phases.
        p=opt.build_design("v1")
        # Use short 200 ns diagnostic delays in the uncorrected pass;
        # the corrected pass still uses each mask's actual shortest saved delay.
        indices=[]
        for n in range(5):
            j=min((i for i,row in enumerate(p["steps"]) if i%4==0 and p["masks"][row["r"]]["n_pi"]==n),key=lambda i:p["steps"][i]["lag_ns"])
            indices.extend(range(j,j+4))
            for i in range(j,j+4):
                p["steps"][i]["lag_ns"]=200
        corr={};lags=set()
        for a in range(0,len(indices),4):
            print("Uncorrected simulator rows",indices[a:a+4],flush=True)
            for n,r,s,lag in measure(p,indices[a:a+4]):
                v=dict(r=r,s=s)
                if str(n) in corr and corr[str(n)]!=v:raise RuntimeError("Phase-dependent corrections")
                corr[str(n)]=v;lags.add(lag)
        if len(lags)!=1:raise RuntimeError("Count-dependent lag corrections")
        corr["lag"]=lags.pop()
        print("Candidate corrections",corr,flush=True)
    version="two_pi_120"
    p=opt.build_design(version,corrections=corr)
    for name in p["masks"]:
        matches=[i for i,row in enumerate(p["steps"]) if row["r"]==name and i%4==0]
        for j in sorted({min(matches,key=lambda i:p["steps"][i]["lag_ns"]),max(matches,key=lambda i:p["steps"][i]["lag_ns"])}):
            print("Corrected simulator",version,name,p["steps"][j]["lag_ns"],flush=True)
            for n,r,s,lag in measure(p,list(range(j,j+4))):
                if any(r+s+[lag]):raise RuntimeError(("residual",version,name,r,s,lag))
    record=dict(verified=True,design_version=version,protocol_sha256=p["sha256"],pi_ns=92,pi2_ns=44,corrections=corr,
                scope="all extended-delay masks, four phases, minimum and maximum acquired lag; microwave-only",
                physical_phase_verified=False)
    opt.EXTENDED_CALIBRATION.write_text(json.dumps(record,indent=2))
    print("PASS extended timing; physical phase and full SCC still require pilot.",flush=True)
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-sec",type=float,default=300.)
    parser.add_argument("--padding-us",type=float,default=5.)
    parser.add_argument("--candidate",type=Path,default=None,help="Measured candidate corrections; still run every corrected waveform check")
    args=parser.parse_args()
    if args.timeout_sec<=0 or args.padding_us<3:parser.error("positive timeout and padding >=3 us required")
    validate(args.timeout_sec,args.padding_us,args.candidate)
