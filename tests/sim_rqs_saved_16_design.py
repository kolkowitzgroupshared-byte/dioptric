"""Simulate the exact saved optimized design; never open a physical QM or execute a job."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from qm import QuantumMachinesManager,SimulationConfig
from utils import common
from majorroutines.widefield.rqs_multimask_correlation import load_saved_design
from majorroutines.widefield.rqs_c13_correlation import sequence_args
from servers.timing.sequencelibrary.QM_opx.camera.rqs_c13_correlation import get_seq
from servers.timing.sequencelibrary.QM_opx import seq_utils
DEFAULT=r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_master\sc_rqs_optimized_16_masks\2026_12\2026_12_05_design_v1\protocol.json"
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--protocol",default=DEFAULT)
    a.add_argument("--output",default=None)
    args=a.parse_args()
    p=load_saved_design(args.protocol)
    cfg=common.get_config_module()
    config=cfg.config;opx=copy.deepcopy(cfg.opx_config)
    mw=config["Microwaves"]["VirtualSigGens"][1]
    assert (int(mw["pi_pulse"]),int(mw["pi_on_2_pulse"]))==(p["pi_ns"],p["pi2_ns"]),(mw["pi_pulse"],mw["pi_on_2_pulse"])
    names=sorted({r["r"] for r in p["samples"]})
    assert len(names)==16
    # Shortest and longest measured lag for every mask; all four phase branches.
    ids=[]
    for name in names:
        ss=sorted([j for j,s in enumerate(p["samples"]) if s["r"]==name],key=lambda j:p["samples"][j]["lag_ns"])
        for j in [ss[0],ss[-1]]:
            ids.extend(range(j*4,j*4+4))
    base=[[[107.72,107.70]],[164],[1.0],[[72.44,73.22]],[88],[1.0],[False],[1]]
    el=opx["elements"][seq_utils.get_sig_gen_element(1)]
    port=next(iter(el["digitalInputs"].values()))["port"]
    qmm=QuantumMachinesManager(**config["DeviceIDs"]["QM_opx_args"])
    records=[]
    for i in range(0,len(ids),16):
        ix=ids[i:i+16]
        seq,_=get_seq(base,*sequence_args(p,ix),1,simulation_mw_only=True)
        us=sum(2*p["duration_us"]+p["steps"][j]["lag_ns"]/1000+60 for j in ix)+100
        sim=qmm.simulate(opx,seq,SimulationConfig(duration=int(np.ceil(us*250))))
        samples=sim.get_simulated_samples()
        outputs=getattr(samples,port[0])
        candidates=[np.asarray(v,float) for k,v in outputs.digital.items() if str(k).split("-")[-1]==str(port[-1])]
        if not candidates:raise RuntimeError("No MW switch samples")
        on=max(candidates,key=lambda v:np.ptp(v))>.5
        edges=np.flatnonzero(np.diff(np.r_[0,on.astype(int),0]))
        windows=np.asarray(list(zip(edges[::2],edges[1::2])),dtype=int)
        expected=[44,92,92,44,44,92,92,44]
        if len(windows)!=8*len(ix):raise RuntimeError(f"Expected {8*len(ix)} switch windows, got {len(windows)}")
        for k,j in enumerate(ix):
            row=p["steps"][j];win=windows[k*8:k*8+8]
            widths=win[:,1]-win[:,0]
            gaps=win[1:,0]-win[:-1,1]
            ideal=np.r_[np.array(p["masks"][row["r"]]["gaps_cc"])*4,row["lag_ns"],np.array(p["masks"][row["s"]]["gaps_cc"])*4]
            record=dict(sample_id=row["sample_id"],mask=row["r"],lag_ns=row["lag_ns"],a=row["a"],b=row["b"],width_residual_ns=(widths-expected).tolist(),gap_residual_ns=(gaps-ideal).tolist())
            records.append(record)
        print("SIMULATED",len(records),"of",len(ids),"phase settings; max residual ns",max(abs(v) for r in records for v in r["width_residual_ns"]+r["gap_residual_ns"]),flush=True)
    ok=all(v==0 for r in records for v in r["width_residual_ns"]+r["gap_residual_ns"])
    out=dict(saved_design_sha256=p["saved_design_sha256"],simulated_settings=len(records),masks=len(names),scope="microwave-only; min/max measured lags per mask, four phases each",passed=ok,records=records)
    if args.output:Path(args.output).write_text(json.dumps(out,indent=2))
    print("PASS" if ok else "FAIL","microwave timing simulation",flush=True)
    if not ok:raise SystemExit(1)
if __name__=="__main__":main()
