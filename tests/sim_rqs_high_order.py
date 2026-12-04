"""Read-only OPX timing simulation for the new coherent higher-order sequence.
Never opens a physical QM, executes a job, or closes all quantum machines.
Run from the repository root with python -m tests.sim_rqs_high_order.
Candidate corrections must be independently verified for all chosen settings.
"""
import argparse
import copy
import numpy as np
from majorroutines.widefield import rqs_high_order_correlation as ho

def main():
    from qm import QuantumMachinesManager, SimulationConfig
    from utils import common
    from servers.timing.sequencelibrary.QM_opx.camera import rqs_high_order_correlation as seq
    from servers.timing.sequencelibrary.QM_opx import seq_utils
    a=argparse.ArgumentParser()
    a.add_argument("--order",type=int,choices=[2,3,4],default=3)
    a.add_argument("--lag-ns",type=int,default=1200)
    a.add_argument("--mask",default="R1")
    a.add_argument("--all-phases",action="store_true")
    args=a.parse_args();n=args.order
    c=common.get_config_module();cfg=copy.deepcopy(c.opx_config)
    mw=c.config["Microwaves"]["VirtualSigGens"][1]
    pi=int(mw["pi_pulse"]);pi2=int(mw["pi_on_2_pulse"])
    base=[[[109.062,107.003],[110.183,105.383]],[1000,1000],[1.,1.],
          [[73.477,72.33],[74.328,70.992]],[168,184],[1.,1.],[False,False],[1]]
    qmm=QuantumMachinesManager(**c.config["DeviceIDs"]["QM_opx_args"])
    el=cfg["elements"][seq_utils.get_sig_gen_element(1)]
    port=next(iter(el["digitalInputs"].values()))["port"]
    corr=[(0,0,0)]*n;gc=[0]*(n-1)
    for iteration in (0,1):
        p=ho.build_protocol(order=n,mask=args.mask,lag_tuples_ns=[(args.lag_ns,)*(n-1)],
            pi_ns=pi,pi2_ns=pi2,block_corrections_cc=corr,gap_corrections_cc=gc)
        m=len(p["steps"]);rows=list(range(m)) if args.all_phases else sorted(set([0,m//3,2*m//3,m-1]))
        # Small batches bound simulator resource use.
        residual=[]
        for k in range(0,len(rows),4):
            batch=rows[k:k+4]
            program,_=seq.get_seq(base,*ho.sequence_args(p,batch),num_reps=1,simulation_mw_only=True)
            duration_ns=len(batch)*(n*6000+(n-1)*args.lag_ns+20000)
            print("Simulation",iteration,"phase rows",batch,flush=True)
            sim=qmm.simulate(cfg,program,SimulationConfig(duration=int(np.ceil(duration_ns/4))))
            samp=sim.get_simulated_samples();out=getattr(samp,port[0])
            candidates=[np.asarray(v,float) for key,v in out.digital.items() if str(key).split("-")[-1]==str(port[-1])]
            if not candidates:raise RuntimeError("Missing microwave switch trace")
            arr=max(candidates,key=np.ptp)
            edges=np.flatnonzero(np.diff(np.r_[0,(arr>.5).astype(int),0]))
            win=np.array(list(zip(edges[::2],edges[1::2])))
            expected=[pi2]+([pi,pi,pi2,pi2]*(n-1))+[pi,pi,pi2]
            if len(win)!=len(expected)*len(batch):raise ValueError(("window count",len(win),len(expected)*len(batch)))
            ideal=[]
            for j in range(n):
                ideal.extend([v*4 for v in p["masks"][p["contact_masks"][j]]["gaps_cc"]])
                if j<n-1:ideal.append(args.lag_ns)
            for ix in range(len(batch)):
                w=win[ix*len(expected):(ix+1)*len(expected)]
                if not np.array_equal(w[:,1]-w[:,0],expected):raise ValueError("Pulse width mismatch")
                residual.append(w[1:,0]-w[:-1,1]-np.array(ideal))
        residual=np.asarray(residual);print("Residuals (ns):",residual.tolist(),flush=True)
        if not np.all(residual==residual[0]) or np.any(residual[0]%4):raise ValueError("Phase-dependent or fractional timing")
        if iteration==0:
            r=residual[0]//4
            corr=[tuple(map(int,r[j*4:j*4+3])) for j in range(n)]
            gc=[int(r[j*4+3]) for j in range(n-1)]
            print("Candidate block_corrections_cc =",corr,"gap_corrections_cc =",gc,flush=True)
        elif np.any(residual):raise ValueError("Corrected timing still mismatched")
        else:print("PASS microwave timing for sampled settings only:",corr,gc,flush=True)
    print("Still required: physical phase/sign, full SCC, injected AC, and storage/bath controls.")
if __name__=="__main__":main()
