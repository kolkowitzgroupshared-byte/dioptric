"""Sparse randomized mask-delay design using the existing two-block QUA sequence.
No hardware access during build_design or import. Live acquisition is opt-in.
"""
import hashlib
import itertools
import json
import numpy as np
from majorroutines.widefield import rqs_c13_correlation as base

def digest(p):
    return hashlib.sha256(json.dumps({k:v for k,v in p.items() if k!="sha256"},sort_keys=True).encode()).hexdigest()

def build_design(n_masks=64, n_samples=128, seed=37, design_seed=91,
                 lag_ns=None, duration_us=6., field_g=31.2,
                 bank_size=8192, mask_mode="multisine", pi_ns=92, pi2_ns=44,
                 wait_corrections_cc=base.PILOT_R_CC,
                 wait_corrections_s_cc=base.PILOT_S_CC,
                 lag_correction_cc=base.PILOT_LAG_CC):
    """Balanced randomized self-pair/lag draws; 4 phase settings per sample.
    n_samples is the total number of distinct mask-delay tuples, not per mask.
    The bank is fixed for all runs; changing design_seed changes sampled tuples.
    """
    lags=list(range(200,60201,1000)) if lag_ns is None else list(lag_ns)
    lags=[int(v) for v in lags]
    if len(set(lags))!=len(lags) or not lags or min(lags)<(lag_correction_cc+4)*4 or any(v%4 for v in lags):
        raise ValueError("Invalid lag grid")
    if not 1<=n_masks<=64 or not n_masks<=n_samples<=min(1024,n_masks*len(lags)):
        raise ValueError("Require every mask sampled, <=1024 unique tuples")
    p=base.build_protocol(duration_us=duration_us,n_pi=2,n_masks=n_masks,
        field_g=field_g,seed=seed,bank_size=bank_size,mask_mode=mask_mode,
        phase_cycle="X",pairs=[("R1","R1")],lag_ns=[lags[0]],
        pi_ns=pi_ns,pi2_ns=pi2_ns,wait_corrections_cc=wait_corrections_cc,
        wait_corrections_s_cc=wait_corrections_s_cc,lag_correction_cc=lag_correction_cc)
    rng=np.random.default_rng(design_seed)
    names=["R"+str(i+1) for i in range(n_masks)]
    # Randomized balanced mask counts, stratified lag coverage without repeats.
    draws=[]; seen=set(); lag_use={l:0 for l in lags}
    for _ in range((n_samples+n_masks-1)//n_masks):
        for k in rng.permutation(n_masks):
            if len(draws)==n_samples: break
            name=names[k]; available=[l for l in lags if (name,l) not in seen]
            m=min(lag_use[l] for l in available)
            lag=int(rng.choice([l for l in available if lag_use[l]==m]))
            seen.add((name,lag));lag_use[lag]+=1;draws.append((name,lag))
    p.update(pairs=[[k,k] for k in names],lags_ns=sorted(lags),
        lag_nyquist_hz=(1e9/(2*max(np.diff(sorted(lags)))) if len(lags)>1 else None),
        steps=[],sampling="sparse_balanced_self_pairs",design_seed=int(design_seed),
        samples=[{"r":k,"s":k,"lag_ns":l} for k,l in draws])
    for j,(k,l) in enumerate(draws):
        for a,b in itertools.product((1,-1),repeat=2):
            p["steps"].append(dict(r=k,s=k,lag_ns=l,a=a,b=b,weight=a*b,sample_id=j))
    p["sha256"]=digest(p)
    return p

def split_design(p, batch_size):
    """Partition complete phase cycles; retain global sample IDs and exact timings."""
    import copy
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer (mask-delay samples)")
    if p.get("sha256") != digest(p):
        raise ValueError("Parent protocol hash mismatch")
    if len(p["steps"]) != 4*len(p["samples"]):
        raise ValueError("Expected four phase settings per sample")
    groups=[]
    for j in range(len(p["samples"])):
        ix=[i for i,row in enumerate(p["steps"]) if row["sample_id"]==j]
        if len(ix)!=4 or {(p["steps"][i]["a"],p["steps"][i]["b"]) for i in ix} != set(itertools.product((1,-1),repeat=2)):
            raise ValueError("Incomplete phase cycle")
        groups.append(ix)
    batches=[]
    for start in range(0,len(groups),int(batch_size)):
        ids=list(range(start,min(start+int(batch_size),len(groups))))
        ix=[i for j in ids for i in groups[j]]
        q=copy.deepcopy(p)
        q["steps"]=[copy.deepcopy(p["steps"][i]) for i in ix]
        q["samples"]=[copy.deepcopy(p["samples"][i]) for i in ids]
        used={row[k] for row in q["steps"] for k in ("r","s")}
        q["masks"]={k:v for k,v in q["masks"].items() if k in used}
        q["pairs"]=[pair for pair in q["pairs"] if set(pair)<=used]
        q["parent_sha256"]=p["sha256"]
        q["global_step_indices"]=ix
        q["global_sample_ids"]=ids
        q["sha256"]=digest(q)
        batches.append(q)
    return batches


def load_saved_design(protocol_path):
    """Load an exact, hashed two-X-pulse design without generating new masks.

    This validates host timing and phase cycles, not physical OPX timing.
    Saved aliases are canonicalized in the acquisition copy only.
    """
    from pathlib import Path
    path = Path(protocol_path)
    if path.drive.upper() == "G:" and not path.is_file():
        path = Path(r"\\192.168.0.197\G").joinpath(*path.parts[1:])
    p = json.loads(path.read_text(encoding="utf-8-sig"))
    source_hash = p.get("sha256")
    if source_hash != digest(p):
        raise ValueError("Saved protocol hash mismatch")
    if p.get("schema_version") != 2 or p.get("sampling") not in (
        "sparse_balanced_self_pairs", "optimized_balanced_self_pairs"
    ):
        raise ValueError("Unsupported saved protocol schema")
    if any(k in p for k in ("parent_sha256", "global_step_indices", "global_sample_ids")):
        raise ValueError("Supply a complete parent protocol, not one batch")
    if (p["pi_ns"], p["pi2_ns"]) != (92, 44):
        raise ValueError("Saved design must use calibrated 92/44 ns pulse widths")
    if (tuple(p["wait_corrections_cc"]), tuple(p["wait_corrections_s_cc"]),
            p["lag_correction_cc"]) != (base.PILOT_R_CC, base.PILOT_S_CC, base.PILOT_LAG_CC):
        raise ValueError("Saved design differs from measured pilot corrections")
    total = base._ticks(p["duration_us"] * 1000, "duration")
    pc = base._ticks(p["pi_ns"], "pi width")
    if total <= 0 or not np.isfinite(p["field_g"]) or p["field_g"] <= 0:
        raise ValueError("Invalid duration or magnetic field")
    if not np.isclose(p["larmor_hz"], p["field_g"] * base.GAMMA_C13):
        raise ValueError("Inconsistent Larmor metadata")
    lags = p["lags_ns"]
    if (not lags or len(set(lags)) != len(lags)
            or any(base._ticks(l, "lag") - p["lag_correction_cc"] < 4 for l in lags)):
        raise ValueError("Invalid saved lag grid")
    masks = p["masks"]
    samples = p["samples"]
    if not 1 <= len(samples) <= 1024:
        raise ValueError("Invalid number of correlation samples")
    seen = set()
    for row in samples:
        r, s, lag = row["r"], row["s"], row["lag_ns"]
        if r != s or r not in masks or lag not in lags or (r, lag) in seen:
            raise ValueError("Invalid or duplicate saved mask-delay setting")
        seen.add((r, lag))
    used = {r for r, _ in seen}
    if not 1 <= len(used) <= 64 or {tuple(pair) for pair in p["pairs"]} != {(r,r) for r in used}:
        raise ValueError("Saved mask/pair table mismatch")
    for key, mask in masks.items():
        if mask["n_pi"] != 2 or mask["phase_cycle"] != "X" or mask["axes_deg"] != [0, 0]:
            raise ValueError("Saved masks must contain two X pulses")
        gaps = mask["gaps_cc"]
        if len(gaps) != 3 or any(int(g) != g or g < 0 for g in gaps) or sum(gaps) + 2*pc != total:
            raise ValueError("Invalid finite-pulse gap budget")
        centers = [(gaps[0]+pc/2)*4, (gaps[0]+pc+gaps[1]+pc/2)*4]
        if mask["pulse_centers_ns"] != centers:
            raise ValueError("Saved centers disagree with finite-pulse gaps")
        for attr, corr in (("corrected_gaps_cc", base.PILOT_R_CC),
                           ("corrected_gaps_s_cc", base.PILOT_S_CC)):
            expected = [g-c for g,c in zip(gaps,corr)]
            if mask[attr] != expected or min(expected) < 4:
                raise ValueError("Saved wait corrections are inconsistent")
        if mask["name"] != key:
            mask["source_mask_name"] = mask["name"]
            mask["name"] = key
    if len(p["steps"]) != 4*len(samples):
        raise ValueError("Missing phase settings")
    for j, sample in enumerate(samples):
        expected = {tuple((a,b)) for a,b in itertools.product((1,-1),repeat=2)}
        block = p["steps"][4*j:4*j+4]
        if {(r["a"],r["b"]) for r in block} != expected:
            raise ValueError("Incomplete saved phase cycle")
        for row in block:
            if (row["sample_id"] != j or row["weight"] != row["a"]*row["b"]
                    or any(row[k] != sample[k] for k in ("r","s","lag_ns"))):
                raise ValueError("Phase row does not match saved sample")
    p["saved_design_sha256"] = source_hash
    p["saved_design_path"] = str(path)
    p["timing_validation_status"] = "host_validated_saved_design"
    p["sha256"] = digest(p)
    split_design(p, 32)
    return p


def acquire(nv_list, *, num_reps=2, num_runs=100, batch_size=None,
            timing_verified=False, protocol_path=None, **kwargs):
    """Batch-major acquisition, num_runs per batch. None preserves old raw return.
    Batched mode saves each raw file and an incrementally updated JSON manifest.
    It returns the manifest, not a concatenated raw count array.
    protocol_path loads the exact saved parent instead of generating a design.
    """
    if timing_verified is not True:
        raise RuntimeError("First verify new mask timings with the QUA simulator; then set timing_verified=True")
    if not nv_list or num_reps<2 or num_reps%2 or num_runs<1:
        raise ValueError("Require NVs, positive runs and even repetitions")
    if protocol_path is not None and kwargs:
        raise ValueError("Do not combine protocol_path with random design parameters")
    p = load_saved_design(protocol_path) if protocol_path is not None else build_design(**kwargs)
    from utils import tool_belt as tb, widefield, data_manager as dm
    from majorroutines.widefield import base_routine
    import uuid
    cfg=tb.get_virtual_sig_gen_dict(1)
    if (int(cfg["pi_pulse"]),int(cfg["pi_on_2_pulse"]))!=(92,44):
        raise RuntimeError("Pilot requires chain 1, 92/44 ns pulse widths")
    if (p["pi_ns"],p["pi2_ns"])!=(92,44):raise ValueError("Pulse width mismatch")
    p["timing_validation_status"]="user_verified_new_masks";p["sha256"]=digest(p)
    batches=[p] if batch_size is None else split_design(p,batch_size)
    args=widefield.get_base_scc_seq_args(nv_list,[1])
    pulse=tb.get_server_pulse_gen()
    name=widefield.get_repr_nv_sig(nv_list).name
    group=uuid.uuid4().hex[:12]
    stamp=dm.get_time_stamp()
    manifest_path=dm.get_file_path(__file__,stamp,f"{name}-rqs-{group}-manifest").with_suffix(".json")
    manifest=dict(schema="rqs_multimask_batch_manifest_v1",group_id=group,
        parent_sha256=p["sha256"],num_batches=len(batches),batch_size=batch_size,
        num_runs_per_batch=num_runs,num_reps=num_reps,n_samples=len(p["samples"]),
        files=[],complete=False,manifest_path=str(manifest_path))
    def save_manifest():
        dm.save_text(json.dumps(manifest,indent=2),manifest_path,suffix=".json")
    if batch_size is not None:save_manifest()
    try:
        for j,q in enumerate(batches):
            print(f"Batch {j+1}/{len(batches)}: {len(q['steps'])} phase settings, "
                  f"{len(q['steps'])*num_reps*2} frames/run",flush=True)
            def run_fn(order):
                pulse.stream_load("rqs_c13_correlation.py",tb.encode_seq_args([args,*base.sequence_args(q,order)]),num_reps)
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

if __name__=="__main__":
    p=build_design()
    print("Dry run:",len(p["masks"])-1,"random masks,",len(p["samples"]),"tuples,",len(p["steps"]),"phase settings")
