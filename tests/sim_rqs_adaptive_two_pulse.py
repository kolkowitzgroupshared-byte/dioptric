"""Microwave-only simulation of every exact phase setting and nested subset.
Does not open a physical QM, execute hardware, or change lab config.
"""
import copy,json,argparse,time
from pathlib import Path
import numpy as np
from qm import QuantumMachinesManager,SimulationConfig
from utils import common
from majorroutines.widefield import rqs_adaptive_two_pulse as ad
from majorroutines.widefield.rqs_c13_correlation import sequence_args
from servers.timing.sequencelibrary.QM_opx.camera.rqs_c13_correlation import get_seq
from servers.timing.sequencelibrary.QM_opx import seq_utils

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",default=str(ad.DEFAULT_PROTOCOL))
    parser.add_argument("--output",default=str(ad.DEFAULT_CERTIFICATE))
    parser.add_argument("--timeout-sec",type=float,default=60.)
    parser.add_argument("--chunk-size",type=int,default=4)
    parser.add_argument("--diagnostic-only",action="store_true",help="Short simulator test only; never creates certificate")
    args=parser.parse_args()
    if args.timeout_sec<=0 or not 1<=args.chunk_size<=16:parser.error("Invalid timeout/chunk size")
    p=ad.load_design(args.protocol);cfg=common.get_config_module();opx=copy.deepcopy(cfg.opx_config)
    mw=cfg.config["Microwaves"]["VirtualSigGens"][1]
    assert (int(mw["pi_pulse"]),int(mw["pi_on_2_pulse"]))==(92,44)
    base=[[[107.72,107.70]],[164],[1.0],[[72.44,73.22]],[88],[1.0],[False],[1]]
    el=opx["elements"][seq_utils.get_sig_gen_element(1)]
    port=next(iter(el["digitalInputs"].values()))["port"]
    kwargs=dict(cfg.config["DeviceIDs"]["QM_opx_args"])
    kwargs["timeout"]=min(30.,args.timeout_sec)
    qmm=QuantumMachinesManager(**kwargs)
    api=getattr(qmm,"_simulation_api",None)
    if api is not None and hasattr(api,"_timeout"):
        api._timeout=float(args.timeout_sec)
    records=[];subset_records=[]
    def check(ix):
        seq,_=get_seq(base,*sequence_args(p,ix),1,simulation_mw_only=True)
        us=sum((2*p["masks"][p["steps"][j]["r"]]["duration_ns"]+p["steps"][j]["lag_ns"])/1000+5 for j in ix)+5
        print("Requesting simulation",ix,"duration_us",us,flush=True)
        sim=qmm.simulate(opx,seq,SimulationConfig(duration=int(np.ceil(us*250))))
        samples=sim.get_simulated_samples()
        outputs=getattr(samples,port[0])
        candidates=[np.asarray(v,float) for k,v in outputs.digital.items() if str(k).split("-")[-1]==str(port[-1])]
        if not candidates:raise RuntimeError("Missing MW switch output")
        on=max(candidates,key=lambda v:np.ptp(v))>.5
        edges=np.flatnonzero(np.diff(np.r_[0,on.astype(int),0]))
        windows=np.asarray(list(zip(edges[::2],edges[1::2])),dtype=int)
        if len(windows)!=8*len(ix):raise RuntimeError(f"Expected {8*len(ix)} switch windows, got {len(windows)}")
        ret=[]
        for k,j in enumerate(ix):
            row=p["steps"][j];win=windows[k*8:k*8+8]
            ideal=np.r_[np.array(p["masks"][row["r"]]["gaps_cc"])*4,row["lag_ns"],np.array(p["masks"][row["s"]]["gaps_cc"])*4]
            wd=(win[:,1]-win[:,0]-np.array([44,92,92,44,44,92,92,44])).tolist()
            gd=(win[1:,0]-win[:-1,1]-ideal).tolist()
            ret.append(dict(phase_index=j,sample_id=row["sample_id"],a=row["a"],b=row["b"],width_residual_ns=wd,gap_residual_ns=gd))
        return ret
    # Every exact phase row; shuffled phase order matching host run behavior.
    rng=np.random.default_rng(92)
    order=rng.permutation(len(p["steps"])).tolist()
    short=min(range(len(p["steps"])),key=lambda j:2*p["masks"][p["steps"][j]["r"]]["duration_ns"]+p["steps"][j]["lag_ns"])
    diag=check([short])
    print("Diagnostic residuals",diag,flush=True)
    if any(x!=0 for r in diag for x in r["width_residual_ns"]+r["gap_residual_ns"]):raise RuntimeError("Short diagnostic failed")
    if args.diagnostic_only:
        print("PASS short diagnostic only; no certificate written",flush=True)
        return
    for i in range(0,len(order),args.chunk_size):
        records+=check(order[i:i+args.chunk_size])
        print("SIMULATED",len(records),"of",len(order),"phase settings; max residual ns",max(abs(x) for r in records for x in r["width_residual_ns"]+r["gap_residual_ns"]),flush=True)
    # Small subset test at each extra averaging level, includes both phase polarities.
    for level in (800,1200,1600):
        ix=[i for i,z in enumerate(p["steps"]) if p["samples"][z["sample_id"]]["shots_per_phase"]>=level]
        ix=rng.permutation(ix).tolist()[:min(12,len(ix))]
        for j in range(0,len(ix),args.chunk_size):subset_records+=check(ix[j:j+args.chunk_size])
    ok=all(x==0 for r in records+subset_records for x in r["width_residual_ns"]+r["gap_residual_ns"])
    cert=dict(passed=ok,source_design_sha256=p["source_design_sha256"],compiled_sha256=p["sha256"],timing_source_hashes=ad.fingerprint(),opx_config_sha256=ad.config_hash(cfg.opx_config),simulated_phase_settings=len(records),scope="MW-only exact phase rows plus representative nested subsets; no optical/readout or physical validation",records=records,subset_records=subset_records,timestamp=time.time())
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(cert,indent=2))
    print("PASS" if ok else "FAIL","microwave-only timing",output,flush=True)
    if not ok:raise SystemExit(1)
if __name__=="__main__":main()
