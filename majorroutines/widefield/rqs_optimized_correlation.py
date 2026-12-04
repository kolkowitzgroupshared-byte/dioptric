"""Frozen V1/V2 optimized two-block designs. Offline build; gated acquisition.
Original multimask code and data format remain unchanged.
"""
import itertools
import json
from pathlib import Path
import numpy as np
from majorroutines.widefield import rqs_c13_correlation as base
from majorroutines.widefield.rqs_multimask_correlation import digest, split_design

# Exact nominal centers and selected lag grid indices from saved V1/V2 CSV.
PRESETS = {
"v1": [
([240],[8,17,30,31,39,42,54,55]),
([1344,3012,4820],[0,8,10,15,17,19,31,36]),
([3000],[10,19,24,28,32,41,49,55]),
([1172,2392,3608,4828],[4,6,13,23,29,30,31,40]),
([1816,4144],[9,11,24,36,39,41,42,57]),
([1012,2336,3664,4988],[12,15,23,30,37,48,49,56]),
([1828,4172],[15,18,22,24,32,45,47,49]),
([2996],[3,12,29,34,38,43,47,50]),
([1396,3000,4604],[2,6,24,29,46,47,53,58]),
([1096,2364,3636,4904],[5,15,23,24,32,38,40,41]),
([],[13,24,25,36,44,46,48,50]),
([1896,4144],[0,18,30,36,43,46,55,57]),
([1156,2556,3728,4936],[3,4,13,29,49,50,51,56]),
([3008],[5,14,17,40,45,48,51,55]),
([1308,3000,4692],[1,7,11,16,24,35,42,53]),
([1240,2412,3588,4760],[4,5,14,30,39,49,50,56])],
"v2": [
([1168],[0,1,4,6,8,11,12,15,18,19,21,23,24,51,53,54,55]),
([1308,3000,4692],[0,1,2,3,5,6,7,9,10,11,12,13,15,16,17,18,19,24,26,51,53,58]),
([1172,2392,3608,4828],[3,4,13,14,23,30,31,39,41,49,56,57]),
([3000],[0,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,24,25,27,50,52,54,55,58]),
([1912,4088],[0,1,2,3,6,8,9,10,12,16,17,18,22,24,29,35,44,50,55,57]),
([1096,2364,3636,4904],[1,3,4,5,11,13,14,15,23,24,29,30,31,39,40,41,49,50,52,56]),
([],[3,7,10,14,17,24,49,55])]
}
PRESETS["two_pi_120"] = [([3600, 4960], [3, 9, 10, 13, 23, 24, 30, 39, 56, 110, 113]), ([2120, 3880], [0, 1, 2, 5, 6, 7, 11, 12, 15, 16, 17, 20, 21, 22, 26, 27, 28, 31, 32, 35, 36, 37, 38, 41, 42, 47, 50, 53, 58, 64, 65, 114, 116, 119]), ([1200, 5760], [4, 8, 14, 19, 25, 37, 40, 43, 49, 55, 111, 117]), ([1120, 4880], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 52, 55, 56, 58, 59, 111, 112, 113, 116, 117]), ([5440, 5760], [7, 11, 22, 25, 28, 36, 39, 42, 53, 115])]
CALIBRATION = Path(__file__).with_name("rqs_optimized_timing.json")
EXTENDED_CALIBRATION = Path(__file__).with_name("rqs_two_pi_120_timing.json")
CANDIDATE = Path(__file__).resolve().parents[2] / "tests" / "rqs_optimized_timing_candidate.json"

def acquisition_design(*, allow_candidate_timing=False, **kwargs):
    """Prefer verified calibration. Explicit candidate mode never claims verified timing."""
    version=str(kwargs.get("design_version","v2")).lower()
    if version=="two_pi_120":
        if EXTENDED_CALIBRATION.is_file():
            record=json.loads(EXTENDED_CALIBRATION.read_text())
            if record.get("verified") is not True or record.get("design_version")!=version or (record.get("pi_ns"),record.get("pi2_ns"))!=(92,44):
                raise RuntimeError("Invalid extended-delay timing record")
            p=build_design(corrections=record["corrections"],**kwargs)
            if record.get("protocol_sha256")!=p["sha256"]:
                raise RuntimeError("Extended-delay protocol differs from simulated protocol")
            return p,"corrected_waveforms_validated"
        if allow_candidate_timing is not True:
            raise RuntimeError("New extended-delay design requires separate simulator validation: python -m tests.sim_rqs_two_pi_120")
        record=json.loads(CALIBRATION.read_text())
        if record.get("verified") is not True or (record.get("pi_ns"),record.get("pi2_ns"))!=(92,44):
            raise RuntimeError("Existing timing corrections invalid")
        p=build_design(corrections=record["corrections"],**kwargs)
        p["timing_validation_status"]="measured_candidate_not_fully_validated"
        p["timing_candidate_scope"]="V1/V2 calibration transferred to new extended-delay mask geometry; not independently validated"
        p["sha256"]=digest(p)
        return p,"measured_candidate_not_fully_validated"
    if CALIBRATION.is_file():
        return build_design(require_calibration=True, **kwargs), "corrected_waveforms_validated"
    if allow_candidate_timing is not True:
        return build_design(require_calibration=True, **kwargs), "corrected_waveforms_validated"
    record=json.loads(CANDIDATE.read_text(encoding="utf-8"))
    if (record.get("pi_ns"),record.get("pi2_ns"))!=(92,44) or record.get("verified") is not False:
        raise ValueError("Invalid measured candidate timing record")
    p=build_design(corrections=record["corrections"], **kwargs)
    p["timing_validation_status"]="measured_candidate_not_fully_validated"
    p["timing_candidate_scope"]=record["scope"]
    p["sha256"]=digest(p)
    return p,"measured_candidate_not_fully_validated"


def build_design(design_version="v2", *, field_g=31.2, design_seed=91,
                 duration_us=6.0, require_calibration=False, corrections=None):
    version=str(design_version).lower()
    if version not in PRESETS or duration_us!=6.0 or field_g!=31.2:
        raise ValueError("Frozen optimized designs require T=6 us, B=31.2 G. Regenerate and validate for other parameters.")
    if corrections is None and require_calibration:
        if version=="two_pi_120":
            raise RuntimeError("Use acquisition_design for separately validated extended timing")
        if not CALIBRATION.is_file():
            raise RuntimeError(
                "No validated optimized-RQS timing calibration. From the Dioptric repository root, "
                "run python -m tests.sim_rqs_optimized_correlation --timeout-sec 300. "
                "Do not set validation flags until the measured timing checks pass."
            )
        record=json.loads(CALIBRATION.read_text())
        if record.get("verified") is not True or record.get("pi_ns")!=92 or record.get("pi2_ns")!=44:
            raise RuntimeError("Timing calibration invalid")
        corrections=record["corrections"]
    masks={};draws=[]
    for i,(nominal,lags) in enumerate(PRESETS[version],1):
        name=f"M{i:02d}";n=len(nominal)
        # 92 ns = 23 ticks, center is on half-tick; +2 ns relative to design.
        starts=[int(t)//4-11 for t in nominal]
        centers=[4*(s+11.5) for s in starts]
        gaps=([starts[0]]+[b-a-23 for a,b in zip(starts[:-1],starts[1:])]+[1500-starts[-1]-23]) if n else [1500]
        if corrections is None:cr=cs=[0]*(n+1)
        else:
            v=corrections[str(n)]
            cr,cs=v["r"],v["s"]
        if len(cr)!=n+1 or len(cs)!=n+1:raise ValueError("Correction length mismatch")
        r=[g-c for g,c in zip(gaps,cr)];s=[g-c for g,c in zip(gaps,cs)]
        if min(r+s)<4 or sum(gaps)+23*n!=1500:raise ValueError(f"Invalid waits {name}")
        masks[name]=dict(name=name,kind="optimized",n_pi=n,phase_cycle="X",axes_deg=[0]*n,
            nominal_centers_ns=nominal,pulse_centers_ns=centers,gaps_cc=gaps,
            corrected_gaps_cc=r,corrected_gaps_s_cc=s)
        draws.extend((name,200+1000*j) for j in lags)
    if len(draws)!=128 or len(set(draws))!=128:raise ValueError("Preset sample count")
    # Shuffle whole phase-cycle groups once, so batches mix masks.
    rng=np.random.default_rng(design_seed);draws=[draws[i] for i in rng.permutation(len(draws))]
    rows=[];samples=[]
    for j,(name,lag) in enumerate(draws):
        samples.append(dict(r=name,s=name,lag_ns=lag))
        for a,b in itertools.product((1,-1),repeat=2):
            rows.append(dict(r=name,s=name,lag_ns=lag,a=a,b=b,weight=a*b*(-1)**masks[name]["n_pi"],sample_id=j))
    lagcorr=0 if corrections is None else int(corrections["lag"])
    if min(v["lag_ns"]//4-lagcorr for v in samples)<4:raise ValueError("Lag wait too short")
    p=dict(schema_version=2,design_version=version,mask_mode="optimized_"+version,
        sampling="frozen_fisher" if version=="v1" else "frozen_robust_fisher",
        duration_us=6.,field_g=31.2,larmor_hz=31.2*1070.5,pi_ns=92,pi2_ns=44,
        nominal_target_max_hz=450000.,lag_nyquist_hz=500000.,lags_ns=list(range(200,120201 if version=="two_pi_120" else 60201,1000)),
        lag_correction_cc=lagcorr,design_seed=int(design_seed),masks=masks,banks=[],
        pairs=[[k,k] for k in masks],steps=rows,samples=samples,
        timing_convention="end prep pi2 to start projection pi2; lag end storage to start retrieval",
        signal="phase-cycled Z; ideal weight a*b*(-1)**n_pi_first",
        timing_corrections=corrections,
        timing_validation_status="calibration_loaded" if corrections is not None else "unvalidated")
    p["sha256"]=digest(p)
    return p

def acquire(nv_list, *, num_reps=2, num_runs=100, batch_size=None,
            timing_verified=False, phase_verified=False, validation_pilot=False,
            allow_candidate_timing=False, **kwargs):
    """Batch-major acquisition, num_runs per batch. None preserves old raw return.
    Batched mode saves each raw file and an incrementally updated JSON manifest.
    It returns the manifest, not a concatenated raw count array.
    """
    if timing_verified is not True and allow_candidate_timing is not True:
        raise RuntimeError("Use verified timing or explicitly opt into measured candidate timing for an exploratory run.")
    if phase_verified is not True and validation_pilot is not True:
        raise RuntimeError("Validate physical parity/sign and full SCC on a short pilot before production.")
    if validation_pilot and (num_runs>5 or batch_size is None):
        raise ValueError("Validation pilot requires batch_size and no more than 5 runs per batch.")
    if "corrections" in kwargs or "require_calibration" in kwargs:
        raise ValueError("Live acquisition must load the simulator calibration, not supplied corrections.")
    if not nv_list or num_reps<2 or num_reps%2 or num_runs<1:
        raise ValueError("Require NVs, positive runs and even repetitions")
    from utils import tool_belt as tb, widefield, data_manager as dm
    from majorroutines.widefield import base_routine
    import uuid
    cfg=tb.get_virtual_sig_gen_dict(1)
    if (int(cfg["pi_pulse"]),int(cfg["pi_on_2_pulse"]))!=(92,44):
        raise RuntimeError("Pilot requires chain 1, 92/44 ns pulse widths")
    p,status=acquisition_design(allow_candidate_timing=allow_candidate_timing, **kwargs)
    if (p["pi_ns"],p["pi2_ns"])!=(92,44):raise ValueError("Pulse width mismatch")
    p["timing_validation_status"]=status
    p["physical_phase_user_confirmed"]=bool(phase_verified and not validation_pilot)
    if status=="measured_candidate_not_fully_validated":
        print("WARNING: using measured candidate corrections; corrected waveform validation is incomplete.",flush=True)
    if validation_pilot:
        print("Short hardware pilot; phase/contrast not yet validated.",flush=True)
    p["validation_pilot"]=bool(validation_pilot)
    if validation_pilot:
        # Keep first and last acquired delay for each mask; complete phase groups.
        # Use a distinct hash and never pool with a production manifest.
        ix=[]
        for name in p["masks"]:
            matches=[i for i,row in enumerate(p["samples"]) if row["r"]==name]
            ix.extend([min(matches,key=lambda i:p["samples"][i]["lag_ns"]),
                       max(matches,key=lambda i:p["samples"][i]["lag_ns"])])
        ix=sorted(set(ix))
        samples=[p["samples"][i] for i in ix]
        steps=[]
        for j,i in enumerate(ix):
            steps.extend(dict(row,sample_id=j) for row in p["steps"][4*i:4*i+4])
        p["samples"]=samples;p["steps"]=steps
    p["sha256"]=digest(p)
    batches=[p] if batch_size is None else split_design(p,batch_size)
    args=widefield.get_base_scc_seq_args(nv_list,[1])
    pulse=tb.get_server_pulse_gen()
    name=widefield.get_repr_nv_sig(nv_list).name+"-"+p["design_version"]+("-pilot" if validation_pilot else "")
    if status=="measured_candidate_not_fully_validated":
        name+="-candidate"
    group=uuid.uuid4().hex[:12]
    stamp=dm.get_time_stamp()
    manifest_path=dm.get_file_path(__file__,stamp,f"{name}-rqs-{group}-manifest").with_suffix(".json")
    manifest=dict(schema="rqs_multimask_batch_manifest_v1",group_id=group,
        parent_sha256=p["sha256"],num_batches=len(batches),batch_size=batch_size,
        num_runs_per_batch=num_runs,num_reps=num_reps,n_samples=len(p["samples"]),
        files=[],complete=False,manifest_path=str(manifest_path),
        design_version=p["design_version"],timing_validation_status=status,
        validation_pilot=bool(validation_pilot),physical_phase_user_confirmed=p["physical_phase_user_confirmed"])
    def save_manifest():
        dm.save_text(json.dumps(manifest,indent=2),manifest_path,suffix=".json")
    if batch_size is not None:save_manifest()
    try:
        for j,q in enumerate(batches):
            print(f"Batch {j+1}/{len(batches)}: {len(q['steps'])} phase settings, "
                  f"{len(q['steps'])*num_reps*2} frames/run",flush=True)
            def run_fn(order):
                pulse.stream_load("rqs_optimized_correlation.py",tb.encode_seq_args([args,*base.sequence_args(q,order)]),num_reps)
            raw=base_routine.main(nv_list=nv_list,num_steps=len(q["steps"]),num_reps=num_reps,
                num_runs=num_runs,run_fn=run_fn,uwave_ind_list=[1],num_exps=2,
                ref_by_rep_parity=True,load_iq=True)
            complete=sum(x is not None for x in raw["step_ind_master_list"])
            raw.update(timestamp=dm.get_time_stamp(),rqs_correlation_protocol=q,
                rqs_completed_runs=complete,rqs_complete=complete==num_runs)
            if batch_size is None:
                dm.save_raw_data(raw.copy(),dm.get_file_path(__file__,raw["timestamp"],name))
                return raw
            raw["rqs_multimask_batch"]=dict(group_id=group,batch_index=j,
                num_batches=len(batches),batch_size=int(batch_size),parent_protocol=p)
            path=dm.get_file_path(__file__,raw["timestamp"],f"{name}-rqs-{group}-batch{j+1:03d}")
            dm.save_raw_data(raw.copy(),path)
            manifest["files"].append(dict(batch_index=j,file_stem=path.stem,
                path=str(path),completed_runs=complete,requested_runs=num_runs,
                sample_ids=q["global_sample_ids"],protocol_sha256=q["sha256"],
                acquisition_error=raw.get("acquisition_error")))
            manifest["complete"]=len(manifest["files"])==len(batches) and all(f["completed_runs"]==num_runs for f in manifest["files"])
            save_manifest()
            print("Saved batch:",path,flush=True)
            del raw
            if complete!=num_runs:
                print("Incomplete batch; stopping remaining batches. See manifest:",manifest_path,flush=True)
                break
        print("Batch manifest:",manifest_path,flush=True)
        return manifest
    finally:
        tb.reset_cfm()

