"""One-time source patch; no hardware access."""
from pathlib import Path
import shutil,datetime
root=Path(r"C:\Users\matth\GitHub\dioptric")
m=root/"majorroutines/widefield/rqs_multimask_correlation.py"
c=root/"controlpanels/control_panel-purcell.py"
def read(p):
    return p.read_bytes().decode("utf-8")
def replace_once(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new,1)
ms=read(m);cs=read(c)
mnl="\r\n" if "\r\n" in ms else "\n"
cnl="\r\n" if "\r\n" in cs else "\n"
ms=ms.replace("\r\n","\n");cs=cs.replace("\r\n","\n")
loader='''
def load_saved_design(protocol_path):
    """Load an exact, hashed two-X-pulse design without generating new masks.

    This validates host timing and phase cycles, not physical OPX timing.
    Saved aliases are canonicalized in the acquisition copy only.
    """
    from pathlib import Path
    path = Path(protocol_path)
    if path.drive.upper() == "G:" and not path.is_file():
        path = Path(r"\\\\192.168.0.197\\G").joinpath(*path.parts[1:])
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

'''
ms=replace_once(ms,"\ndef acquire(nv_list, *, num_reps=2, num_runs=100, batch_size=None,\n            timing_verified=False, **kwargs):", "\n"+loader+"\ndef acquire(nv_list, *, num_reps=2, num_runs=100, batch_size=None,\n            timing_verified=False, protocol_path=None, **kwargs):")
ms=replace_once(ms,'    It returns the manifest, not a concatenated raw count array.\n', '    It returns the manifest, not a concatenated raw count array.\n    protocol_path loads the exact saved parent instead of generating a design.\n')
ms=replace_once(ms,'    from utils import tool_belt as tb, widefield, data_manager as dm\n', '''    if protocol_path is not None and kwargs:
        raise ValueError("Do not combine protocol_path with random design parameters")
    p = load_saved_design(protocol_path) if protocol_path is not None else build_design(**kwargs)
    from utils import tool_belt as tb, widefield, data_manager as dm
''')
ms=replace_once(ms,'    p=build_design(**kwargs)\n','')
# Preserve random behavior. Add explicit optimized helper instead of changing the live call.
marker="\ndef do_rqs_high_order_correlation("
helper='''
def do_rqs_optimized_16_mask_correlation(
    nv_list,
    *,
    protocol_path=r"G:\\nvdata\\pc_Purcell\\branch_master\\sc_rqs_optimized_16_masks\\2026_12\\2026_12_05_design_v1\\protocol.json",
    batch_size=32,
    num_reps=2,
    num_runs=400,
    num_iterations=1,
    timing_verified=False,
):
    """Acquire the saved 16-mask, 128-sample design without rerandomizing it.

    Use timing_verified=True only after timing validation. This entry point
    deliberately does not change the existing random-design experiment.
    """
    if num_iterations < 1:
        raise ValueError("num_iterations must be positive")
    for ind in range(num_iterations):
        print(f"Optimized saved-design acquisition {ind + 1}/{num_iterations}")
        manifest = rqs_multimask_correlation.acquire(
            nv_list=nv_list,
            protocol_path=protocol_path,
            batch_size=batch_size,
            num_reps=num_reps,
            num_runs=num_runs,
            timing_verified=timing_verified,
        )
        if batch_size is not None and not manifest["complete"]:
            print("Incomplete saved-design acquisition; stopping iterations.")
            break

'''
cs=replace_once(cs,marker,"\n"+helper+marker)
# Existing function can also take explicit saved path; keep legacy defaults for random callers.
cs=replace_once(cs,'    design_seed=91,\n):\n    for ind in range(num_iterations):\n        print(f"\\nAcquisition {ind + 1}/{num_iterations}")\n\n        rqs_multimask_correlation.acquire(','''    design_seed=91,
    protocol_path=None,
):
    if protocol_path is not None:
        return do_rqs_optimized_16_mask_correlation(
            nv_list, protocol_path=protocol_path, batch_size=batch_size,
            num_reps=num_reps, num_runs=num_runs, num_iterations=num_iterations,
            timing_verified=timing_verified,
        )
    for ind in range(num_iterations):
        print(f"\\nAcquisition {ind + 1}/{num_iterations}")

        rqs_multimask_correlation.acquire(''')
# Explicit new helper is preferred; saved path on legacy wrapper requires explicit verification.
cs=replace_once(cs,'    timing_verified=True,\n    design_seed=91,\n    protocol_path=None,','    timing_verified=None,\n    design_seed=91,\n    protocol_path=None,')
cs=replace_once(cs,'            timing_verified=timing_verified,\n        )\n\ndef do_rqs_optimized_16_mask_correlation','            timing_verified=True if timing_verified is None else timing_verified,\n        )\n\ndef do_rqs_optimized_16_mask_correlation') if '            timing_verified=timing_verified,\n        )\n\ndef do_rqs_optimized_16_mask_correlation' in cs else replace_once(cs,'            timing_verified=timing_verified,\n        )\n\n\ndef do_rqs_optimized_16_mask_correlation','            timing_verified=True if timing_verified is None else timing_verified,\n        )\n\n\ndef do_rqs_optimized_16_mask_correlation')
# Leave active line unchanged.
cs=replace_once(cs,'        # do_rqs_multimask_correlation(nv_list, design_seed=92, num_iterations=1)','        # do_rqs_multimask_correlation(nv_list, design_seed=92, num_iterations=1)\n        # do_rqs_optimized_16_mask_correlation(nv_list, timing_verified=True)  # after timing validation')
compile(ms,str(m),"exec");compile(cs,str(c),"exec")
stamp=datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
for p,t,nl in [(m,ms,mnl),(c,cs,cnl)]:
    backup=p.with_name(p.name+".pre_saved_protocol_"+stamp+".bak")
    shutil.copy2(p,backup)
    p.write_bytes(t.replace("\n",nl).encode("utf-8"))
    print("PATCHED",p,"BACKUP",backup,flush=True)
