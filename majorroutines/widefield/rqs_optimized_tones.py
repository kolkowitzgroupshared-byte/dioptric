"""Optimized RQS acquisition entry points (2026-12-14).
No acquisition at import. Default dry-run; explicit execute=True required.
"""
from pathlib import Path
import copy
import hashlib
import json
import math
import numpy as np

ROOT = Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_master\RQS_toolkit\2026_12\outputs\optimized_20261214_pi76_pi2_40")
PRESETS = {
    "single": "single_16k7_100mV",
    "multi": "multi_5freq_3tone_100mV",
    "fallback": "single_16k7_20mV_fallback",
    "centered_single": "centered_single_16k7_60mV",
    "centered_multi": "centered_multi_5freq_3tone_100mV",
    "centered_fallback": "centered_single_16k7_40mV",
}

def _read(preset):
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset: {preset}")
    bundle = ROOT / PRESETS[preset]
    info = json.loads((bundle / "preparation.json").read_text())
    timing = bundle.with_name(bundle.name + "_opx_timing")
    for filename, expected in info["timing_sha256"].items():
        actual = hashlib.sha256((timing / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Timing changed: {filename}; regenerate/validate")
    return bundle, timing, info

def select_orientation_a(nv_list, info, allow_subset=False):
    lookup = {}
    for nv in nv_list:
        if nv.name in lookup:
            raise ValueError(f"Duplicate NV name: {nv.name}")
        lookup[nv.name] = nv
    selected = []
    missing = []
    for entry in info["nv_candidates"]:
        name = entry["name"]
        if name not in lookup:
            missing.append(name)
            continue
        nv = lookup[name]
        # Match the stored sample identity and coordinate; allow small coordinate refinements.
        pixel = None
        for key, val in nv.coords.items():
            if str(getattr(key, "value", key)).lower() == "pixel" or str(getattr(key, "name", "")).lower() == "pixel":
                pixel = val
                break
        if pixel is None or np.linalg.norm(np.asarray(pixel, float)-entry["pixel"]) > 2:
            raise ValueError(f"NV coordinate mismatch: {name}, {pixel} vs {entry['pixel']}")
        selected.append(copy.copy(nv))
    if not selected or (missing and not allow_subset):
        raise ValueError(f"Expected 78 matched orientation-A NVs; found {len(selected)}. Missing: {missing[:8]}. Pass the full original NV list, or explicitly allow_subset=True.")
    if not any(getattr(nv, "representative", False) for nv in selected):
        selected[0].representative = True
    return selected

def _split_block(rows, shot_counts, limit):
    """Partition an original randomized block without changing any row or shot."""
    if limit is None:
        return [list(rows)]
    total = sum(int(shot_counts[i]) for i in rows)
    if max(int(shot_counts[i]) for i in rows) > limit:
        raise ValueError("Shot cap is smaller than a single row multiplicity")
    n = max(1, math.ceil(total / limit))
    while True:
        groups = [[] for _ in range(n)]
        loads = [0] * n
        # Distribute larger multiplicities first, keeping saved order within each group.
        for i in sorted(rows, key=lambda i: -int(shot_counts[i])):
            j = min(range(n), key=lambda j: loads[j])
            groups[j].append(i)
            loads[j] += int(shot_counts[i])
        if max(loads) <= limit:
            order = {i: j for j, i in enumerate(rows)}
            return [sorted(g, key=order.__getitem__) for g in groups if g]
        n += 1


def run(nv_list, preset, *, test=False, execute=False, field_off=True,
        tones=None, num_reps=None, num_runs=None, start_block=0, allow_subset=False, select_orientation=False,
        max_shots_per_block=100, start_subblock=0):
    """Run matched X/Y pilot or the entire saved plan, on/off paired by block.
    tones overrides the default only within candidate frequencies and output limit.
    A changed voltage may be outside the validated field-design range.
    All supplied NVs are acquired by default; select_orientation=True opts into the older orientation-A filter.
    Full blocks are subdivided to at most max_shots_per_block logical shots per run.
    None retains the original large blocks. start_block refers to the original
    zero-based block index, preserving compatibility with earlier acquisitions.
    start_subblock skips completed matched OFF/ON subblocks within that block.
    """
    import pandas as pd
    from utils import common
    from servers.timing.sequencelibrary.QM_opx.camera import rqs as seq
    bundle, timing, info = _read(preset)
    cfg = common.get_config_module()
    mw = cfg.config["Microwaves"]["VirtualSigGens"][1]
    actual = (float(mw["frequency"]), float(mw["uwave_power"]), int(mw["pi_pulse"]), int(mw["pi_on_2_pulse"]))
    expected = (info["mw_frequency_ghz"], info["mw_power_dbm"], info["pi_ns"], info["pi2_ns"])
    if actual != expected:
        raise RuntimeError(f"MW configuration mismatch: {actual} != {expected}")
    # Acquire the complete supplied NV list by default. Keep its order and
    # existing representative NV; orientation filtering belongs in analysis.
    selected = select_orientation_a(nv_list, info, allow_subset) if select_orientation else list(nv_list)
    if not selected:
        raise ValueError("Empty NV list")
    if len({nv.name for nv in selected}) != len(selected):
        raise ValueError("Duplicate NV names")
    acq = pd.read_csv(timing / "opx_ready_acquisition.csv")
    if len(acq) != info["rows"] or acq.shots.sum() != info["planned_shots"] or set(acq.plan_id) != {info["plan_id"]}:
        raise RuntimeError("Acquisition metadata mismatch")
    tones = [tuple(map(float,t)) for t in (info["tones"] if tones is None else tones)]
    if not tones or len(tones) > 5 or len({t[0] for t in tones}) != len(tones) or any(not math.isfinite(v) for t in tones for v in t):
        raise ValueError("Use 1-5 distinct finite tones")
    if any(f not in info["candidate_frequencies_hz"] or v < 0 for f,v,ph in tones):
        raise ValueError("Tone outside candidate frequency set, or negative amplitude")
    if any(v > .1 for _,v,_ in tones):
        raise ValueError("This preset is validated only up to 0.1 V per tone")
    norm = info["assumed_field_per_volt_nT"] * math.sqrt(sum(v*v for _,v,_ in tones))
    if norm > info["field_bound_nT"]*(1+1e-12):
        raise ValueError(f"Estimated field norm {norm:.1f} exceeds saved bound")
    seq.tone_settings(tones, info["pi2_ns"], True)
    blocks = [info["pilot_rows"]] if test else info["full_blocks"]
    if not test and sorted(i for b in blocks for i in b) != list(range(len(acq))):
        raise RuntimeError("Incomplete or duplicate full row coverage")
    if not isinstance(start_block,int) or not 0 <= start_block < len(blocks):
        raise ValueError("start_block is a zero-based block index")
    num_reps = (2 if test else 1) if num_reps is None else int(num_reps)
    num_runs = (10 if test else 1) if num_runs is None else int(num_runs)
    if min(num_reps,num_runs)<1:
        raise ValueError("Positive num_reps and num_runs required")
    if max_shots_per_block is not None and (
        isinstance(max_shots_per_block, bool) or not isinstance(max_shots_per_block, int) or max_shots_per_block < 1
    ):
        raise ValueError("max_shots_per_block must be a positive integer or None")
    shot_counts = acq.shots.to_numpy()
    subblocks = [[list(b)] if test else _split_block(b, shot_counts, max_shots_per_block) for b in blocks]
    if any(sorted(i for g in subblocks[k] for i in g) != sorted(b) for k,b in enumerate(blocks)):
        raise RuntimeError("Subblock partition changed acquisition row coverage")
    if not isinstance(start_subblock, int) or not 0 <= start_subblock < len(subblocks[start_block]):
        raise ValueError("start_subblock is a zero-based subblock index")
    work = [(k,j,g) for k in range(start_block,len(blocks)) for j,g in enumerate(subblocks[k])
            if k != start_block or j >= start_subblock]
    subblock_shots = [int(shot_counts[g].sum()) for k,j,g in work]
    shots = sum(subblock_shots)
    summary = dict(preset=preset, bundle=str(bundle), plan_id=info["plan_id"], nv_count=len(selected),
                   nv_selection="orientation_A" if select_orientation else "all_supplied",
                   tones=tones, test=test, field_off=field_off, num_reps=num_reps,num_runs=num_runs,
                   start_block=start_block, start_subblock=start_subblock, blocks=len(blocks),
                   subblocks=len(work), max_shots_per_block=max_shots_per_block,
                   min_logical_shots_per_subblock=min(subblock_shots),
                   max_logical_shots_per_subblock=max(subblock_shots),
                   max_physical_signal_shots_between_drift_checks=2*max(subblock_shots)*num_reps,
                   logical_shots_per_condition=shots,
                   physical_signal_shots_per_condition=2*shots*num_reps*num_runs,
                   estimated_field_norm_nT=norm, execute=execute)
    print("RQS launch summary:",json.dumps(summary,indent=2),flush=True)
    if not execute:
        return summary
    from majorroutines.widefield import rqs
    from utils import tool_belt as tb
    # Preserve each saved block immediately through rqs.main. No hardware calls before execute.
    result=[]
    for k,j,block_rows in work:
        for label,active in ([("OFF",[]),("ON",tones)] if field_off else [("ON",tones)]):
            if tb.safe_stop():
                raise RuntimeError("RQS safe stop requested; completed blocks are already saved")
            print(f"RQS {preset} block {k+1}/{len(blocks)} subblock {j+1}/{len(subblocks[k])} field {label}",flush=True)
            data=rqs.main(selected,num_reps,num_runs,str(bundle),rows=block_rows,phase_cycled=True,
                          tones=active,phase_locked=True)
            result.append(dict(block=k,subblock=j,condition=label,timestamp=data.get("timestamp")))
            if data.get("acquisition_error"):
                raise RuntimeError(f"Block {k} {label} incomplete: {data['acquisition_error']}")
            expected_steps=list(range(len(rqs.build_steps(acq,block_rows,True))))
            actual_steps=data.get("step_ind_master_list",[])
            if len(actual_steps)!=num_runs or any(v is None or sorted(v)!=expected_steps for v in actual_steps):
                raise RuntimeError(f"Block {k} {label}: incomplete acquisition")
            if not np.isfinite(data["counts"]).all():
                raise RuntimeError(f"Block {k} {label}: nonfinite photon counts")
    return result
