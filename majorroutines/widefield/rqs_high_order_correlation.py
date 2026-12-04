"""Coherent phase-cycled 2/3/4-contact moment pilot, single final SCC.
Related to Xia et al. PRL 134,253601 (2025); NOT an exact reproduction:
storage is longitudinal without bath-decoupling DD. Interpret as classical
filtered sine-product initially; quantum TOC interpretation requires controls.
"""
import itertools
import numpy as np
from majorroutines.widefield import rqs_c13_correlation as base
from majorroutines.widefield.rqs_multimask_correlation import digest

def build_protocol(order=4, duration_us=6., field_g=31.2, seed=37,
                   mask="R1", lag_tuples_ns=None, pi_ns=92, pi2_ns=44,
                   block_corrections_cc=None, gap_corrections_cc=None):
    if order not in (2,3,4):raise ValueError("Order must be 2, 3, or 4")
    if lag_tuples_ns is None:
        lag_tuples_ns=[(l,)*(order-1) for l in range(200,30201,2000)]
    lags=[tuple(int(v) for v in t) for t in lag_tuples_ns]
    if not lags or len(set(lags))!=len(lags) or any(len(t)!=order-1 or min(t)<16 or any(v%4 for v in t) for t in lags):
        raise ValueError("Unique lag tuples of length order-1, >=16 ns, 4 ns grid")
    # No default corrections from the two-block sequence may be reused.
    corr=tuple(tuple(map(int,c)) for c in (block_corrections_cc if block_corrections_cc is not None else [(0,0,0)]*order))
    gc=tuple(map(int,gap_corrections_cc if gap_corrections_cc is not None else [0]*(order-1)))
    if len(corr)!=order or any(len(c)!=3 or min(c)<0 for c in corr) or len(gc)!=order-1 or min(gc)<0:
        raise ValueError("Invalid correction shapes")
    if any(t[j]//4-gc[j]<4 for t in lags for j in range(order-1)):raise ValueError("Corrected storage waits too short")
    # Keep the mask identities identical to the original generation at zero corrections;
    # actual finite-pulse role-specific waits are then checked independently.
    p=base.build_protocol(duration_us=duration_us,n_pi=2,n_masks=2,
        field_g=field_g,seed=seed,bank_size=8192,phase_cycle="X",
        pairs=[("R1","R2")],lag_ns=[200],pi_ns=pi_ns,pi2_ns=pi2_ns,
        wait_corrections_cc=base.PILOT_R_CC,wait_corrections_s_cc=base.PILOT_S_CC,
        lag_correction_cc=base.PILOT_LAG_CC)
    if isinstance(mask,str):names=[mask]*order
    else:names=list(mask)
    if len(names)!=order or any(k not in p["masks"] for k in names):raise ValueError("Unknown mask list")
    waits=[]
    for k,c in zip(names,corr):
        g=p["masks"][k]["gaps_cc"];w=[g[0]-c[0],g[1]-c[1],g[2]-c[2]]
        if min(w)<4:raise ValueError("Corrected block wait too short")
        waits.append(w)
    out=dict(schema_version=1,order=int(order),duration_us=float(duration_us),
        field_g=float(field_g),larmor_hz=float(field_g*base.GAMMA_C13),
        pi_ns=int(pi_ns),pi2_ns=int(pi2_ns),seed=int(seed),masks=p["masks"],contact_masks=names,
        block_corrections_cc=corr,gap_corrections_cc=gc,waits_cc=waits,
        lag_tuples_ns=lags,steps=[],timing_validation_status="unverified",
        observable="phase-cycled sine product; classical weak-phase limit",
        storage="longitudinal; no active bath decoupling")
    for j,t in enumerate(lags):
        for signs in itertools.product((1,-1),repeat=2*(order-1)):
            out["steps"].append(dict(sample_id=j,lags_ns=t,signs=signs,weight=int(np.prod(signs))))
    if len(out["steps"])>4096:raise ValueError("Split into <=4096 settings; smaller batches preferred")
    out["sha256"]=digest(out)
    return out

def sequence_args(p, indices):
    rows=[p["steps"][int(i)] for i in indices]
    return [p["order"],p["waits_cc"],
        [[r["lags_ns"][j]//4-p["gap_corrections_cc"][j] for r in rows] for j in range(p["order"]-1)],
        [[0 if r["signs"][j]>0 else 1 for r in rows] for j in range(2*(p["order"]-1))]]

def acquire(nv_list, *, num_reps=2,num_runs=50,timing_verified=False,
            block_corrections_cc=None,gap_corrections_cc=None,**kwargs):
    if timing_verified is not True or block_corrections_cc is None or gap_corrections_cc is None:
        raise RuntimeError("New sequence: measured per-contact and gap corrections required; no live acquisition without explicit verification")
    if not nv_list or num_reps<2 or num_reps%2 or num_runs<1:raise ValueError("Invalid acquisition size")
    from utils import tool_belt as tb,widefield,data_manager as dm
    from majorroutines.widefield import base_routine
    cfg=tb.get_virtual_sig_gen_dict(1)
    p=build_protocol(pi_ns=int(cfg["pi_pulse"]),pi2_ns=int(cfg["pi_on_2_pulse"]),
        block_corrections_cc=block_corrections_cc,gap_corrections_cc=gap_corrections_cc,**kwargs)
    p["timing_validation_status"]="user_verified";p["sha256"]=digest(p)
    args=widefield.get_base_scc_seq_args(nv_list,[1]);pulse=tb.get_server_pulse_gen()
    def run_fn(order):
        pulse.stream_load("rqs_high_order_correlation.py",tb.encode_seq_args([args,*sequence_args(p,order)]),num_reps)
    raw=base_routine.main(nv_list=nv_list,num_steps=len(p["steps"]),num_reps=num_reps,
        num_runs=num_runs,run_fn=run_fn,uwave_ind_list=[1],num_exps=2,ref_by_rep_parity=True,load_iq=True)
    raw.update(timestamp=dm.get_time_stamp(),rqs_high_order_protocol=p,
        rqs_completed_runs=sum(x is not None for x in raw["step_ind_master_list"]))
    dm.save_raw_data(raw.copy(),dm.get_file_path(__file__,raw["timestamp"],widefield.get_repr_nv_sig(nv_list).name))
    tb.reset_cfm()
    return raw

if __name__=="__main__":
    for n in (2,3,4):
        p=build_protocol(order=n)
        print("Dry run",n,"contacts:",len(p["lag_tuples_ns"]),"tuples",len(p["steps"]),"settings")
