"""Fixed-mask RQS diagnostic, offline-safe import. No acquisition on import/CLI.
Reuse the unchanged RQS sequence with three previously acquired masks.
Explicit operator approval and timing check required before live acquisition.
"""
from pathlib import Path
import json,itertools,copy,uuid,time
import numpy as np
from majorroutines.widefield import rqs_adaptive_two_pulse as ad
from majorroutines.widefield import rqs_c13_correlation as base
ROOT=Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_sc_analysis\rqs_multimask_correlation\2026_12\45eaa3336a2f")
SOURCE=ROOT/"19_full_joint_adaptive"/"2026_12_09"/"final_manifest_snapshot.json"
OUT=ROOT/"20_fixed_mask_diagnostics"/"2026_12_09"
STOP_FILE=Path.home()/"Documents"/"STOP_RQS_FIXED_MASK_DIAGNOSTICS"
CERT=OUT/"timing_diagnostic.json"
LAGS=[200+2000*i for i in range(16)]+[45200,60200,90200,120200]
def protocol(num_runs=20,num_reps=2):
    if type(num_runs) is not int or num_runs<2 or type(num_reps) is not int or num_reps<2 or num_reps%2:
        raise ValueError("Positive runs and even repetitions required")
    src=json.loads(SOURCE.read_text())["compiled_protocol"]
    if src["sha256"]!=ad.canonical_hash(src):raise ValueError("Source hash mismatch")
    masks={}
    for name,old in (("short6","R3"),("long_high","R2"),("long_low","R5")):
        m=copy.deepcopy(src["masks"][old]);m["name"]=name;m["kind"]="fixed_mask_diagnostic"
        masks[name]=m
    q={k:src[k] for k in ("pi_ns","pi2_ns","field_g","larmor_hz","timing_convention","wait_corrections_cc","wait_corrections_s_cc","lag_correction_cc")}
    q.update(schema_version="rqs_fixed_mask_diagnostics_v1",source_parent_sha256=src["sha256"],masks=masks,samples=[],steps=[])
    for lag in LAGS:
        for name in masks:
            sid=len(q["samples"])
            q["samples"].append(dict(sample_id=sid,r=name,s=name,lag_ns=lag,shots_per_phase=num_runs*num_reps,purpose="fixed_mask_delay"))
            for a,b in itertools.product((1,-1),repeat=2):q["steps"].append(dict(r=name,s=name,lag_ns=lag,a=a,b=b,weight=a*b,sample_id=sid))
    q["source_design_sha256"]=ad.canonical_hash(q);q["sha256"]=ad.canonical_hash(q)
    validate(q)
    return q
def validate(q):
    assert q["sha256"]==ad.canonical_hash(q)
    assert (q["pi_ns"],q["pi2_ns"])==(92,44)
    assert q["wait_corrections_cc"]==list(base.PILOT_R_CC) and q["wait_corrections_s_cc"]==list(base.PILOT_S_CC) and q["lag_correction_cc"]==base.PILOT_LAG_CC
    for m in q["masks"].values():
        c=np.array(m["pulse_centers_ns"]);T=m["duration_ns"]
        gaps=np.r_[c[0]-46,np.diff(c)-92,T-c[-1]-46]
        assert m["axes_deg"]==[0,0] and len(c)==2 and np.array_equal(gaps,4*np.array(m["gaps_cc"]))
        for key,corr in (("corrected_gaps_cc",q["wait_corrections_cc"]),("corrected_gaps_s_cc",q["wait_corrections_s_cc"])):
            assert np.array_equal(np.array(m["gaps_cc"])-np.array(corr),m[key]) and min(m[key])>=4
    assert len(q["samples"])==60 and len(q["steps"])==240
    for i,s in enumerate(q["samples"]):
        assert s["lag_ns"]%4==0 and s["lag_ns"]//4-q["lag_correction_cc"]>=4
        assert [(z["a"],z["b"],z["weight"]) for z in q["steps"][4*i:4*i+4]]==[(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]
def plan(q,num_runs=20,num_reps=2,checkpoint_runs=5):
    if type(checkpoint_runs) is not int or not 1<=checkpoint_runs<=10:raise ValueError("Checkpoint size 1..10")
    chunks=[]
    # Alternate even/odd delay subsets; each has all three masks and <=120 phase rows.
    for start in range(0,num_runs,checkpoint_runs):
        for parity in (0,1):
            ids=[s["sample_id"] for s in q["samples"] if (s["sample_id"]//3)%2==parity]
            ix=[j for j,s in enumerate(q["steps"]) if s["sample_id"] in ids]
            chunks.append(dict(chunk_index=len(chunks),sample_ids=ids,phase_indices=ix,num_runs=min(checkpoint_runs,num_runs-start),num_reps=num_reps))
    actual=np.zeros(60,int)
    for c in chunks:
        actual[c["sample_ids"]]+=c["num_runs"]*num_reps
        assert len(c["phase_indices"])==120
        seq=base.sequence_args(ad.chunk_protocol(q,c),list(range(120)))
        assert min(seq[0])>=4 and min(seq[6])>=4 and len(seq[4])==120
    assert actual.tolist()==[s["shots_per_phase"] for s in q["samples"]]
    return chunks
def expected(q,j):
    z=q["steps"][j];return [44,92,92,44,44,92,92,44],np.r_[4*np.array(q["masks"][z["r"]]["gaps_cc"]),z["lag_ns"],4*np.array(q["masks"][z["s"]]["gaps_cc"])].tolist()
def simulate():
    """Representative MW-only direct simulator; never opens/executes physical QM.
    Tests all phases, each mask, shortest and longest lag. Not full timing certification.
    """
    from qm import QuantumMachinesManager,SimulationConfig
    from utils import common
    from servers.timing.sequencelibrary.QM_opx import seq_utils
    from servers.timing.sequencelibrary.QM_opx.camera.rqs_c13_correlation import get_seq
    q=protocol();cfg=common.get_config_module();opx=copy.deepcopy(cfg.opx_config)
    mw=cfg.config["Microwaves"]["VirtualSigGens"][1]
    assert (int(mw["pi_pulse"]),int(mw["pi_on_2_pulse"]))==(92,44)
    args=dict(cfg.config["DeviceIDs"]["QM_opx_args"]);args["timeout"]=15.
    qmm=QuantumMachinesManager(**args)
    api=getattr(qmm,"_simulation_api",None)
    if api is not None and hasattr(api,"_timeout"):api._timeout=25.
    port=next(iter(opx["elements"][seq_utils.get_sig_gen_element(1)]["digitalInputs"].values()))["port"]
    base_args=[[[107.72,107.70]],[164],[1.0],[[72.44,73.22]],[88],[1.0],[False],[1]]
    records=[]
    for sid in [0,1,2,57,58,59]:
        ix=list(range(4*sid,4*sid+4));seq,_=get_seq(base_args,*base.sequence_args(q,ix),1,simulation_mw_only=True)
        dur=q["masks"][q["samples"][sid]["r"]]["duration_ns"]
        us=4*((2*dur+q["samples"][sid]["lag_ns"])/1000+30)+30
        print("Simulator test",sid,flush=True)
        sim=qmm.simulate(opx,seq,SimulationConfig(duration=int(np.ceil(us*250))))
        samples=sim.get_simulated_samples();outputs=getattr(samples,port[0])
        cand=[np.asarray(v,float) for k,v in outputs.digital.items() if str(k).split("-")[-1]==str(port[-1])]
        if not cand:raise RuntimeError("Missing MW digital output")
        on=max(cand,key=lambda x:np.ptp(x))>.5
        edges=np.flatnonzero(np.diff(np.r_[0,on.astype(int),0]))
        win=np.asarray(list(zip(edges[::2],edges[1::2])),int)
        if len(win)!=32:raise RuntimeError(f"Expected 32 windows; got {len(win)}")
        for k,j in enumerate(ix):
            a=win[k*8:k*8+8];widths,gaps=expected(q,j)
            dw=(a[:,1]-a[:,0]-widths).tolist();dg=(a[1:,0]-a[:-1,1]-gaps).tolist()
            records.append(dict(phase_index=j,width_residual_ns=dw,gap_residual_ns=dg))
    passed=all(not any(z["width_residual_ns"]+z["gap_residual_ns"]) for z in records)
    rec=dict(passed=passed,scope="24 representative MW-only phase rows, not physical IQ or SCC verification",protocol_sha256=q["sha256"],timing_source_hashes=ad.fingerprint(),opx_config_sha256=ad.config_hash(cfg.opx_config),records=records)
    OUT.mkdir(parents=True,exist_ok=True);CERT.write_text(json.dumps(rec,indent=2))
    if not passed:raise RuntimeError("Timing residuals detected; inspect report")
    return rec
def acquire(nv_list,*,num_runs=20,num_reps=2,checkpoint_runs=5,confirm_hardware_ready=False,physical_timing_reviewed=False):
    """No injected tone; new independent raw-data group. Never auto-starts."""
    if confirm_hardware_ready is not True or physical_timing_reviewed is not True:
        raise RuntimeError("Confirm no other acquisition, restored wiring, no external tone and physical timing review")
    if STOP_FILE.exists():raise RuntimeError(f"Stop file exists: {STOP_FILE}")
    q=protocol(num_runs,num_reps);chunks=plan(q,num_runs,num_reps,checkpoint_runs)
    from utils import common,tool_belt as tb,widefield,data_manager as dm
    from majorroutines.widefield import base_routine
    cert=json.loads(CERT.read_text())
    if cert.get("passed") is not True or cert.get("protocol_sha256")!=protocol()["sha256"] or cert.get("timing_source_hashes")!=ad.fingerprint() or cert.get("opx_config_sha256")!=ad.config_hash(common.get_config_module().opx_config):
        raise RuntimeError("Representative simulator report missing/mismatched; run simulate and review")
    old=json.loads((ROOT/"10_recovery_checkpoint"/"2026_12_07-13_52_32_900147"/"nv_list.json").read_text())
    if [v.name for v in nv_list]!=[z["name"] for z in old]:raise ValueError("Expected original 119 NVs in order")
    cfg=tb.get_virtual_sig_gen_dict(1)
    if (int(cfg["pi_pulse"]),int(cfg["pi_on_2_pulse"]))!=(92,44):raise RuntimeError("MW pulse calibration changed")
    group=uuid.uuid4().hex[:12];name=widefield.get_repr_nv_sig(nv_list).name
    path=dm.get_file_path(__file__,dm.get_time_stamp(),f"{name}-fixed-mask-{group}-manifest").with_suffix(".json")
    validation=dict(mode="representative_mw_simulation_plus_operator_review",physical_timing_reviewed=True,simulator_scope=cert["scope"],simulator_report=str(CERT))
    manifest=dict(schema="rqs_fixed_mask_checkpoint_v1",group_id=group,compiled_protocol=q,plan=chunks,files=[],complete=False,actual_shots_per_phase=[0]*60,timing_validation=validation,manifest_path=str(path))
    def commit():dm.save_text(json.dumps(manifest,indent=2),path,suffix=".json")
    commit();print("Manifest",path,"Graceful stop",STOP_FILE,flush=True)
    args=widefield.get_base_scc_seq_args(nv_list,[1]);pulse=tb.get_server_pulse_gen()
    try:
        for c in chunks:
            if STOP_FILE.exists():break
            local=ad.chunk_protocol(q,c)
            def run_fn(order):
                if STOP_FILE.exists():raise RuntimeError("User requested graceful stop")
                pulse.stream_load("rqs_c13_correlation.py",tb.encode_seq_args([args,*base.sequence_args(local,order)]),num_reps)
            print("Checkpoint",c["chunk_index"]+1,"/",len(chunks),flush=True)
            raw=base_routine.main(nv_list=nv_list,num_steps=len(local["steps"]),num_reps=num_reps,num_runs=c["num_runs"],run_fn=run_fn,uwave_ind_list=[1],num_exps=2,ref_by_rep_parity=True,load_iq=True)
            valid=[i for i,order in enumerate(raw["step_ind_master_list"]) if order is not None and sorted(order)==list(range(len(local["steps"]))) and np.isfinite(raw["counts"][:,:,i,:,:]).all()]
            n=len(valid);raw.update(timestamp=dm.get_time_stamp(),rqs_adaptive_chunk=c,rqs_adaptive_group_id=group,rqs_timing_validation=validation,rqs_correlation_protocol=local,rqs_valid_run_indices=valid,rqs_completed_runs=n)
            fp=dm.get_file_path(__file__,raw["timestamp"],f"{name}-fixed-mask-{group}-chunk{c['chunk_index']+1:03d}")
            dm.save_raw_data(raw.copy(),fp)
            manifest["files"].append(dict(chunk_index=c["chunk_index"],path=str(fp),completed_runs=n,requested_runs=c["num_runs"],sample_ids=c["sample_ids"],acquisition_error=raw.get("acquisition_error")))
            for sid in c["sample_ids"]:manifest["actual_shots_per_phase"][sid]+=n*num_reps
            manifest["complete"]=manifest["actual_shots_per_phase"]==[z["shots_per_phase"] for z in q["samples"]]
            commit()
            if n!=c["num_runs"] or raw.get("acquisition_error"):break
        return manifest
    finally:tb.reset_cfm()
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--simulate",action="store_true");args=parser.parse_args()
    if args.simulate:print(simulate())
    else:
        q=protocol();chunks=plan(q);OUT.mkdir(parents=True,exist_ok=True)
        (OUT/"protocol_pilot.json").write_text(json.dumps(q,indent=2))
        (OUT/"plan_pilot.json").write_text(json.dumps(chunks,indent=2))
        print("OFFLINE PASS",len(q["samples"]),"settings",len(chunks),"checkpoints",sum(s["shots_per_phase"] for s in q["samples"])*4,"signal shots/NV",flush=True)
