"""Posterior-designed two-X-pulse RQS, variable mask duration and shot allocation.

No hardware calls on import or plan construction. Acquisition requires explicit user approval and either a matching simulator
certificate or a separately recorded manual calibration override. Production
routines and the QUA pulse sequence are not modified.
"""
from __future__ import annotations
import hashlib
import itertools
import json
import time
import uuid
from pathlib import Path
import numpy as np
from majorroutines.widefield import rqs_c13_correlation as base

DEFAULT_PROTOCOL = Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_sc_analysis\rqs_multimask_correlation\2026_12\45eaa3336a2f\17_joint_posterior_shot_design\2026_12_08-00_00_08_854717\balanced_joint_variable_SIMULATION_ONLY.json")
DEFAULT_CERTIFICATE = Path.home() / "Documents" / "rqs_adaptive_two_pulse_timing_certificate.json"
STOP_FILE = Path.home() / "Documents" / "STOP_RQS_ADAPTIVE_TWO_PULSE"
ROOT = Path(__file__).resolve().parents[2]
TIMING_FILES = (
    "majorroutines/widefield/rqs_adaptive_two_pulse.py",
    "majorroutines/widefield/rqs_c13_correlation.py",
    "servers/timing/sequencelibrary/QM_opx/camera/rqs_c13_correlation.py",
    "servers/timing/sequencelibrary/QM_opx/camera/base_scc_sequence.py",
    "servers/timing/sequencelibrary/QM_opx/seq_utils.py",
)
def canonical_hash(obj):
    return hashlib.sha256(json.dumps({k:v for k,v in obj.items() if k!="sha256"},sort_keys=True,separators=(",",":")).encode()).hexdigest()

def fingerprint():
    # Exact source hash. Config separately bound via deterministic repr hash.
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in TIMING_FILES}

def config_hash(opx):
    return hashlib.sha256(repr(opx).encode()).hexdigest()

def load_design(path=DEFAULT_PROTOCOL):
    path=Path(path)
    if path.drive.upper()=="G:" and not path.is_file():
        path=Path(r"\\192.168.0.197\G").joinpath(*path.parts[1:])
    p=json.loads(path.read_text(encoding="utf-8-sig"))
    if p.get("sha256")!=canonical_hash(p):raise ValueError("Design hash mismatch")
    if p.get("design")!="balanced_joint_variable":raise ValueError("Expected posterior-balanced variable-shot design")
    if p.get("timing_verified") is not False or p.get("acquisition_authorized") is not False:
        raise ValueError("Expected untouched simulation-only source design")
    rows=p["settings"]
    if len(rows)!=32 or sorted(z["setting"] for z in rows)!=list(range(32)):raise ValueError("Expected 32 settings")
    if sum(z["shots_per_phase"] for z in rows)!=25600:raise ValueError("Shot budget mismatch")
    masks={};samples=[];steps=[];seen=set()
    for z in sorted(rows,key=lambda q:q["setting"]):
        m=z["first"];lag=z["lag_ns"];shots=z["shots_per_phase"];sid=z["setting"]
        if z["first"]!=z["second"] or m["axes_deg"]!=[0,0] or len(m["centers_ns"])!=2:raise ValueError("Two identical X-pulse masks required")
        if type(shots) is not int or shots<=0 or shots>3200 or shots%400:raise ValueError("Invalid shot count")
        if not np.isfinite(lag) or lag!=int(lag) or lag%4 or lag<56 or lag>240000:raise ValueError("Invalid lag")
        T=float(m["duration_ns"]);c=np.asarray(m["centers_ns"],float)
        if not np.isfinite(T) or not np.isfinite(c).all() or T%4 or not 0<T<=60000 or np.any((c-46)%4):raise ValueError("Invalid duration/center grid")
        g=(np.r_[c-46,T]-np.r_[0,c+46])/4
        if not np.all(g==g.astype(int)) or int(g.sum())+46!=int(T/4):raise ValueError("Gap sum mismatch")
        gaps=g.astype(int);cr=gaps-np.array(base.PILOT_R_CC);cs=gaps-np.array(base.PILOT_S_CC)
        if min(cr)<4 or min(cs)<4:raise ValueError("Corrected wait too short")
        key=(T,*c,int(lag))
        if key in seen:raise ValueError("Duplicate setting")
        seen.add(key)
        name=next((k for k,v in masks.items() if v["duration_ns"]==T and v["pulse_centers_ns"]==c.tolist()),None)
        if name is None:
            name=f"R{len(masks)+1}"
            masks[name]=dict(name=name,kind="posterior_optimized",duration_ns=T,n_pi=2,phase_cycle="X",axes_deg=[0,0],pulse_centers_ns=c.tolist(),gaps_cc=gaps.tolist(),corrected_gaps_cc=cr.tolist(),corrected_gaps_s_cc=cs.tolist())
        samples.append(dict(sample_id=sid,r=name,s=name,lag_ns=int(lag),shots_per_phase=shots,purpose=z["purpose"]))
        for a,b in itertools.product((1,-1),repeat=2):
            steps.append(dict(r=name,s=name,lag_ns=int(lag),a=a,b=b,weight=a*b,sample_id=sid))
    q=dict(schema_version="rqs_adaptive_variable_duration_v1",source_design_sha256=p["sha256"],
           source_parent_sha256=p["parent_sha256"],pi_ns=92,pi2_ns=44,field_g=31.2,larmor_hz=33399.6,
           timing_convention="end prep pi2 to start projection pi2; lag end storage to start retrieval",
           wait_corrections_cc=list(base.PILOT_R_CC),wait_corrections_s_cc=list(base.PILOT_S_CC),
           lag_correction_cc=base.PILOT_LAG_CC,masks=masks,samples=samples,steps=steps)
    q["sha256"]=canonical_hash(q)
    return q

def make_plan(q,num_reps=2,checkpoint_runs=50):
    """Nested subsets, same shot counts. Each chunk has complete four-phase cycles."""
    if type(num_reps) is not int or num_reps<2 or num_reps%2 or 400%num_reps:raise ValueError("Even repetitions dividing 400 required")
    if type(checkpoint_runs) is not int or checkpoint_runs<1:raise ValueError("Positive checkpoint_runs required")
    plan=[];previous=0
    for level in sorted({z["shots_per_phase"] for z in q["samples"]}):
        ids=[z["sample_id"] for z in q["samples"] if z["shots_per_phase"]>=level]
        nr=(level-previous)//num_reps
        for start in range(0,nr,checkpoint_runs):
            count=min(nr-start,checkpoint_runs)
            ix=[i for i,z in enumerate(q["steps"]) if z["sample_id"] in ids]
            plan.append(dict(chunk_index=len(plan),level=level,sample_ids=ids,phase_indices=ix,num_runs=count,num_reps=num_reps))
        previous=level
    actual={i:0 for i in range(len(q["samples"]))}
    for c in plan:
        for i in c["sample_ids"]:actual[i]+=c["num_runs"]*c["num_reps"]
    if actual!={z["sample_id"]:z["shots_per_phase"] for z in q["samples"]}:raise RuntimeError("Incorrect shot allocation")
    return plan

def chunk_protocol(q,c):
    # Keep entire mask bank to preserve QUA array indexing and instruction structure.
    return dict(q,steps=[q["steps"][i] for i in c["phase_indices"]],global_step_indices=c["phase_indices"],global_sample_ids=c["sample_ids"])

def require_certificate(q,certificate_path,opx):
    path=Path(certificate_path)
    if not path.is_file():
        raise RuntimeError(
            f"OPX timing certificate missing: {path}. "
            "Run python -m tests.sim_rqs_adaptive_two_pulse from the Dioptric environment; "
            "only proceed after a passed microwave timing report and physical calibration review."
        )
    cert=json.loads(path.read_text())
    if cert.get("passed") is not True or cert.get("source_design_sha256")!=q["source_design_sha256"] or cert.get("compiled_sha256")!=q["sha256"]:
        raise RuntimeError("Missing/mismatched passed simulator certificate")
    if cert.get("timing_source_hashes")!=fingerprint() or cert.get("opx_config_sha256")!=config_hash(opx):
        raise RuntimeError("Timing code/config changed after simulation")
    if cert.get("simulated_phase_settings")!=len(q["steps"]):raise RuntimeError("Incomplete timing coverage")
    return cert

def timing_validation(q,certificate_path,opx,*,timing_verified=False,skip_simulator_validation=False):
    """Do not manufacture certificates: record the operator's attestation separately."""
    if timing_verified is not True:
        raise RuntimeError("Explicit timing_verified=True required after calibration review")
    if skip_simulator_validation is True:
        return None,dict(mode="operator_calibrated_simulator_bypassed",
            operator_asserted_calibration=True,simulator_verified=False,
            source_design_sha256=q["source_design_sha256"],compiled_sha256=q["sha256"],
            timing_source_hashes=fingerprint(),opx_config_sha256=config_hash(opx),
            timestamp=time.time())
    if skip_simulator_validation is not False:
        raise ValueError("skip_simulator_validation must be a boolean")
    cert=require_certificate(q,certificate_path,opx)
    return cert,dict(mode="simulator_certificate_and_operator_review",
        operator_asserted_calibration=True,simulator_verified=True,
        source_design_sha256=q["source_design_sha256"],compiled_sha256=q["sha256"],
        timing_source_hashes=cert["timing_source_hashes"],opx_config_sha256=cert["opx_config_sha256"],
        timestamp=time.time())


def readable_path(path):
    p=Path(path)
    if p.drive.upper()=="G:" and not p.is_file():
        p=Path(r"\\192.168.0.197\G").joinpath(*p.parts[1:])
    return p

def prepare_resume(manifest_path,q,num_reps=2,checkpoint_runs=50,expected_names=None):
    make_plan(q,num_reps,checkpoint_runs)
    m=json.loads(readable_path(manifest_path).read_text(encoding="utf-8-sig"))
    if m.get("schema")!="rqs_adaptive_checkpoint_v1" or m["compiled_protocol"]!=q:
        raise ValueError("Resume protocol mismatch")
    actual=np.zeros(len(q["samples"]),dtype=int);seen=set();paths=set();nv_ids=None
    for e in m["files"]:
        j=e["chunk_index"];c=m["plan"][j]
        if j in seen or c["chunk_index"]!=j or c["num_reps"]!=num_reps:raise ValueError("Invalid checkpoint identity/repetitions")
        seen.add(j)
        f=readable_path(e["path"]).with_suffix(".txt")
        if str(f).lower() in paths:raise ValueError("Duplicate source path")
        paths.add(str(f).lower())
        r=json.loads(f.read_text(encoding="utf-8-sig"))
        if r["rqs_adaptive_group_id"]!=m["group_id"] or r["rqs_adaptive_chunk"]!=c or r["rqs_correlation_protocol"]!=chunk_protocol(q,c):
            raise ValueError("Checkpoint provenance mismatch")
        ids=[(z["name"],tuple(z["coords"]["pixel"])) for z in r["nv_list"]]
        if expected_names is not None and [z[0] for z in ids]!=expected_names:raise ValueError("Saved NV names differ")
        if nv_ids is None:nv_ids=ids
        elif nv_ids!=ids:raise ValueError("Saved NV identities differ")
        v=r["rqs_valid_run_indices"];n=e["completed_runs"];ns=len(c["phase_indices"])
        if len(set(v))!=len(v) or len(v)!=n or n!=r["rqs_completed_runs"] or not 0<=n<=c["num_runs"]:raise ValueError("Invalid saved run count")
        if c["sample_ids"]!=e["sample_ids"] or c["phase_indices"]!=[i for i,z in enumerate(q["steps"]) if z["sample_id"] in c["sample_ids"]]:raise ValueError("Invalid phase mapping")
        with np.load(f.with_suffix(".npz"),allow_pickle=False) as zz:
            x=zz["counts"]
            if x.shape!=(2,len(ids),c["num_runs"],ns,num_reps):raise ValueError("Unexpected saved counts shape")
            for k in v:
                if not 0<=k<c["num_runs"] or sorted(r["step_ind_master_list"][k])!=list(range(ns)) or not np.isfinite(x[:,:,k]).all():raise ValueError("Invalid saved run")
        actual[c["sample_ids"]]+=n*num_reps
    if actual.tolist()!=m["actual_shots_per_phase"]:raise ValueError("Saved shot totals disagree with manifest")
    target=np.array([z["shots_per_phase"] for z in q["samples"]])
    remaining=target-actual
    if np.any(remaining<0) or np.any(remaining%num_reps):raise ValueError("Invalid remaining shot budget")
    retained=m["plan"][:max(seen)+1] if seen else []
    pending=[];prev=0
    for level in sorted(set(remaining.tolist())-{0}):
        ids=np.flatnonzero(remaining>=level).tolist()
        nr=(level-prev)//num_reps
        ix=[i for i,z in enumerate(q["steps"]) if z["sample_id"] in ids]
        for start in range(0,nr,checkpoint_runs):
            pending.append(dict(chunk_index=len(retained)+len(pending),level=level,sample_ids=ids,phase_indices=ix,num_runs=min(checkpoint_runs,nr-start),num_reps=num_reps))
        prev=level
    check=actual.copy()
    for z in pending:check[z["sample_ids"]]+=z["num_runs"]*num_reps
    if not np.array_equal(check,target):raise ValueError("Resume plan budget mismatch")
    return m,retained+pending,pending

def acquire(nv_list, *, protocol_path=DEFAULT_PROTOCOL,certificate_path=DEFAULT_CERTIFICATE,
            timing_verified=False,skip_simulator_validation=False,num_reps=2,checkpoint_runs=50,stop_file=STOP_FILE,resume_manifest=None,confirm_previous_stopped=False):
    """Execute saved design only after explicit opt-in; checkpoint every <=50 runs.
    Create STOP_FILE to stop before the next run without losing the current
    completed run data. Ctrl+C may lose the current unsaved checkpoint.
    """
    q=load_design(protocol_path);plan=make_plan(q,num_reps,checkpoint_runs)
    if timing_verified is not True:raise RuntimeError("Explicit timing_verified=True required after calibration review")
    if not nv_list or len(nv_list)!=119:raise ValueError("Expected the original 119 NV population")
    from utils import common
    cert,validation=timing_validation(q,certificate_path,common.get_config_module().opx_config,
        timing_verified=timing_verified,skip_simulator_validation=skip_simulator_validation)
    if skip_simulator_validation:
        print("WARNING: operator-confirmed timing calibration; OPX simulator certificate bypassed. New exact timing waveforms are not independently verified.",flush=True)
    stop_file=Path(stop_file)
    if stop_file.exists():raise RuntimeError(f"Stop file already present: {stop_file}")
    # Compare exact NV names and order to recovered acquisition checkpoint.
    cp=DEFAULT_PROTOCOL.parents[2]/"10_recovery_checkpoint"/"2026_12_07-13_52_32_900147"/"nv_list.json"
    old=json.loads(cp.read_text())
    names=[nv.name for nv in nv_list]
    if names!=[z["name"] for z in old]:raise ValueError("NV names/order differ from source 128-setting data")
    from utils import tool_belt as tb,widefield,data_manager as dm
    from majorroutines.widefield import base_routine
    cfg=tb.get_virtual_sig_gen_dict(1)
    if (int(cfg["pi_pulse"]),int(cfg["pi_on_2_pulse"]))!=(92,44):raise RuntimeError("Chain 1 calibration mismatch")
    if resume_manifest is not None:
        if confirm_previous_stopped is not True:raise RuntimeError("Confirm previous acquisition has fully stopped and original calibration restored")
        source=readable_path(resume_manifest)
        original_bytes=source.read_bytes()
        manifest,plan,pending=prepare_resume(source,q,num_reps,checkpoint_runs,names)
        if not pending:return manifest
        prior=manifest["timing_validation"]
        if prior["opx_config_sha256"]!=validation["opx_config_sha256"]:raise RuntimeError("OPX config changed; do not merge without review")
        for k,v in prior["timing_source_hashes"].items():
            if k!= "majorroutines/widefield/rqs_adaptive_two_pulse.py" and validation["timing_source_hashes"].get(k)!=v:raise RuntimeError("Timing sequence changed")
        group=manifest["group_id"]
        manifest_path=source.with_name(source.stem+"-resume-"+uuid.uuid4().hex[:8]+".json")
        manifest["resumed_from"]=str(source)
        manifest["plan"]=plan
        manifest["manifest_path"]=str(manifest_path)
        manifest.setdefault("resume_timing_validations",[]).append(validation)
        if source.read_bytes()!=original_bytes:raise RuntimeError("Manifest changed during resume preparation")
    else:
        pending=plan
    args=widefield.get_base_scc_seq_args(nv_list,[1]);pulse=tb.get_server_pulse_gen()
    name=widefield.get_repr_nv_sig(nv_list).name
    if resume_manifest is None:
        group=uuid.uuid4().hex[:12]
        manifest_path=dm.get_file_path(__file__,dm.get_time_stamp(),f"{name}-rqs-adaptive-{group}-manifest").with_suffix(".json")
        manifest=dict(schema="rqs_adaptive_checkpoint_v1",group_id=group,compiled_protocol=q,certificate=cert,timing_validation=validation,plan=plan,files=[],complete=False,actual_shots_per_phase=[0]*len(q["samples"]),manifest_path=str(manifest_path))
    def save_manifest():
        dm.save_text(json.dumps(manifest,indent=2),manifest_path,suffix=".json")
    save_manifest()
    print("Manifest:",manifest_path,flush=True)
    print("Graceful stop: create",stop_file,flush=True)
    try:
        for c in pending:
            if stop_file.exists():break
            local=chunk_protocol(q,c)
            def run_fn(order):
                if stop_file.exists():raise RuntimeError("User requested graceful stop")
                pulse.stream_load("rqs_c13_correlation.py",tb.encode_seq_args([args,*base.sequence_args(local,order)]),num_reps)
            print(f"Checkpoint {c['chunk_index']+1}/{len(plan)}: {len(c['sample_ids'])} settings x {c['num_runs']} runs",flush=True)
            start=time.monotonic()
            raw=base_routine.main(nv_list=nv_list,num_steps=len(local["steps"]),num_reps=num_reps,
                num_runs=c["num_runs"],run_fn=run_fn,uwave_ind_list=[1],num_exps=2,ref_by_rep_parity=True,load_iq=True)
            valid=[i for i,order in enumerate(raw["step_ind_master_list"]) if order is not None and sorted(order)==list(range(len(local["steps"]))) and np.isfinite(raw["counts"][:,:,i,:,:]).all()]
            complete=len(valid);raw.update(timestamp=dm.get_time_stamp(),rqs_adaptive_chunk=c,rqs_adaptive_group_id=group,rqs_timing_validation=validation,rqs_correlation_protocol=local,rqs_valid_run_indices=valid,rqs_completed_runs=complete,rqs_complete=complete==c["num_runs"])
            path=dm.get_file_path(__file__,raw["timestamp"],f"{name}-rqs-adaptive-{group}-chunk{c['chunk_index']+1:03d}")
            dm.save_raw_data(raw.copy(),path)
            manifest["files"].append(dict(chunk_index=c["chunk_index"],path=str(path),completed_runs=complete,requested_runs=c["num_runs"],sample_ids=c["sample_ids"],seconds=time.monotonic()-start,acquisition_error=raw.get("acquisition_error")))
            for i in c["sample_ids"]:manifest["actual_shots_per_phase"][i]+=complete*num_reps
            manifest["complete"]=manifest["actual_shots_per_phase"]==[z["shots_per_phase"] for z in q["samples"]]
            save_manifest();print("Saved",path,flush=True)
            if complete!=c["num_runs"] or raw.get("acquisition_error"):break
        return manifest
    finally:
        tb.reset_cfm()

if __name__=="__main__":
    q=load_design();plan=make_plan(q)
    print("DRY RUN",q["sha256"],len(q["samples"]),"samples",len(q["masks"]),"masks",len(plan),"checkpoints")
    for c in plan:print(c["chunk_index"]+1,len(c["sample_ids"]),c["num_runs"],c["num_reps"],c["level"])
