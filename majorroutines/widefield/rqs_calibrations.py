"""RQS calibration acquisitions, using the validated V2 timing bundle.

All public functions default to dry-run. No hardware is started by imports.
Run sequentially on Purcell, not concurrently with optical optimization.
"""
import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from majorroutines.widefield import rqs_single_tone_v2 as v2

PHASES = (0., 90., 180., 270.)
AMPS = (0., .02, .04, .06)
FREQUENCIES = (10e3, 16.7e3, 33.4e3, 50e3, 100e3, 200e3, 500e3, 1e6)
AXES = ((90, 0, 270), (90, 0, 90), (90, 0, 0), (90, 0, 180))


def _int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _scan(amps_v, phases_deg):
    amps = tuple(float(x) for x in amps_v)
    phases = tuple(float(x) % 360 for x in phases_deg)
    if (not amps or amps[0] != 0 or tuple(sorted(set(amps))) != amps
            or any(not math.isfinite(x) or x < 0 or x > v2.AMP for x in amps)):
        raise ValueError("Use increasing distinct amplitudes starting at zero, within 0-60 mV")
    if len(amps) < 3:
        raise ValueError("At least three amplitudes are required for a response calibration")
    if not phases or any(not math.isfinite(x) for x in phases) or len(set(phases)) != len(phases):
        raise ValueError("Distinct finite phases required")
    if not {0., 90., 180., 270.}.issubset(phases):
        raise ValueError("Include 0, 90, 180, 270 degrees for signed response diagnostics")
    return amps, phases


def _nv_metadata(nv_list, slm_mask_id, note):
    names = [nv.name for nv in nv_list]
    if not names or len(set(names)) != len(names):
        raise ValueError("Unique nonempty NV list required")
    # Include optical coordinates and pulse settings in the resume fingerprint.
    snapshot = [dict(name=nv.name, coords=repr(nv.coords),
                     pulse_durations=repr(getattr(nv, "pulse_durations", None)),
                     pulse_amps=repr(getattr(nv, "pulse_amps", None)),
                     threshold=repr(getattr(nv, "threshold", None))) for nv in nv_list]
    return dict(nv_names=names, nv_count=len(names), nv_settings=snapshot,
                slm_mask_id=str(slm_mask_id), note=str(note))


def _manifest(root, design, run_id):
    if run_id is None:
        run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not run_id or not all(c.isalnum() or c in "_-" for c in run_id):
        raise ValueError("Invalid run_id")
    out = root / design["kind"] / run_id
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    state = json.loads(path.read_text()) if path.exists() else dict(
        design=design, completed={}, attempts=[])
    if state["design"] != design:
        raise RuntimeError("Resume parameters differ from saved design")
    v2._atomic(path, state)
    print("Calibration run_id:", run_id, "\nManifest:", path, flush=True)
    return path, state


def _validate_data(data, nsteps, nruns, require_counts=True):
    steps = data.get("step_ind_master_list", [])
    if data.get("acquisition_error") or len(steps) != nruns or any(
            v is None or sorted(v) != list(range(nsteps)) for v in steps):
        raise RuntimeError("Incomplete acquisition; inspect saved data and resume")
    if require_counts:
        counts = data.get("counts")
        if not isinstance(counts, np.ndarray) or not np.isfinite(counts).all():
            raise RuntimeError("Missing or invalid acquisition counts")
    if not data.get("timestamp"):
        raise RuntimeError("Missing acquisition timestamp")


def _mask_run(nv_list, *, kind, execute, num_masks, repetitions,
              amps_v, phases_deg, num_reps, num_runs, masks_per_block,
              run_id, slm_mask_id, note):
    for name, val in (("num_masks", num_masks), ("repetitions", repetitions),
                      ("num_reps", num_reps), ("num_runs", num_runs),
                      ("masks_per_block", masks_per_block)):
        _int(val, name)
    stride = num_reps * num_runs
    if repetitions % stride:
        raise ValueError("repetitions must be divisible by num_reps*num_runs")
    if 4 * min(masks_per_block, num_masks) * num_reps > 400:
        raise ValueError("Too many signal shots between drift checks")
    if kind == "mask_coherence":
        amps, phases = (0.,), (0.,)
    else:
        amps, phases = _scan(amps_v, phases_deg)
    bundle, timing, info, acq, chosen, cond = v2.design(num_masks)
    v2._check_mw(info)
    from servers.timing.sequencelibrary.QM_opx.camera import rqs as seq
    # Randomized block membership, same for all conditions.
    order = np.random.default_rng(1216).permutation(num_masks)
    blocks = []
    for start in range(0, num_masks, masks_per_block):
        rows = [row for k in order[start:start+masks_per_block]
                for row in (chosen[k][1], chosen[k][2])]
        seq.load_rqs_rows(timing, rows)
        blocks.append(rows)
    settings = [dict(label="OFF", amp_v=0., phase_deg=0.)]
    settings.extend(dict(label=f"V{a:g}_P{p:g}", amp_v=a, phase_deg=p)
                    for a in amps if a > 0 for p in phases)
    for setting in settings[1:]:
        seq.tone_settings([(v2.FREQ, setting["amp_v"], setting["phase_deg"])],
                          info["pi2_ns"], True)
    # Stable metadata records exact planned timing and decoder sign.
    design = dict(kind=kind, source_plan_id=info["plan_id"], bundle=str(bundle),
                  timing=str(timing), frequency_hz=v2.FREQ,
                  sensing_ns=info["sensing_ns"], pi_ns=info["pi_ns"],
                  pi2_ns=info["pi2_ns"], num_masks=num_masks, condition=cond,
                  num_reps=num_reps, num_runs=num_runs, repetitions=repetitions,
                  blocks=blocks, mask_indices=[v[0] for v in chosen],
                  mask_centers_ns=[v[3] for v in chosen],
                  responses=[v[4].tolist() for v in chosen],
                  settings=settings,
                  row_metadata=[dict(row=int(j), row_id=str(acq.iloc[j].row_id),
                    sequence_index=int(acq.iloc[j].sequence_index),
                    basis=str(acq.iloc[j].basis),
                    decoder_sign=int(acq.iloc[j].outcome_sign_DECODER_ONLY))
                    for rows in blocks for j in rows],
                  **_nv_metadata(nv_list, slm_mask_id, note))
    rounds = repetitions // stride
    # A zero-field reference is shared across the nonzero settings within each
    # round/block. Rotate and reverse order to mitigate time-dependent bias.
    design["rounds"] = rounds
    design["acquisitions"] = rounds * len(blocks) * len(settings)
    design["signal_shots"] = 4 * num_masks * repetitions * len(settings)
    print({k: design[k] for k in ("kind", "num_masks", "condition", "rounds",
                                 "acquisitions", "signal_shots", "nv_count")},
          flush=True)
    if not execute:
        return design
    from majorroutines.widefield import rqs
    from utils import tool_belt as tb
    path, state = _manifest(bundle.parent / "calibration_runs", design, run_id)
    for ri in range(rounds):
        for bi, rows in enumerate(blocks):
            order = np.random.default_rng(20261216 + ri * len(blocks) + bi).permutation(len(settings)-1)+1
            order = [0, *map(int, order)] if (ri+bi)%2 == 0 else [*map(int, order), 0]
            for si in order:
                key = f"{ri}:{bi}:{si}"
                if key in state["completed"]:
                    continue
                if tb.safe_stop():
                    raise RuntimeError("Safe stop; resume using run_id")
                setting = settings[si]
                tones = [] if si == 0 else [(v2.FREQ, setting["amp_v"], setting["phase_deg"])]
                attempt = dict(key=key, setting=setting, timestamp=None)
                state["attempts"].append(attempt); v2._atomic(path, state)
                print(kind, key, setting["label"], flush=True)
                data = rqs.main(nv_list, num_reps, num_runs, str(bundle),
                                rows=rows, phase_cycled=True, tones=tones, phase_locked=True)
                attempt.update(timestamp=data.get("timestamp"), error=data.get("acquisition_error"))
                v2._atomic(path, state)
                _validate_data(data, len(rqs.build_steps(acq, rows, True)), num_runs)
                state["completed"][key] = attempt.copy()
                v2._atomic(path, state)
    return state


def mask_coherence(nv_list, *, execute=False, num_masks=64, repetitions=128,
                   num_reps=2, num_runs=16, masks_per_block=32, run_id=None,
                   slm_mask_id="", note=""):
    """Field-OFF X and Y vs matched physical mask timing; no RF applied."""
    return _mask_run(nv_list, kind="mask_coherence", execute=execute,
                     num_masks=num_masks, repetitions=repetitions,
                     amps_v=(0.,), phases_deg=(0.,), num_reps=num_reps,
                     num_runs=num_runs, masks_per_block=masks_per_block,
                     run_id=run_id, slm_mask_id=slm_mask_id, note=note)


def filter_response(nv_list, *, execute=False, num_masks=16, repetitions=128,
                    amps_v=AMPS, phases_deg=PHASES, num_reps=2, num_runs=16,
                    masks_per_block=16, run_id=None, slm_mask_id="", note=""):
    """Matched X/Y masks, RF amplitude and phase scan. OFF shared per round/block."""
    return _mask_run(nv_list, kind="filter_response", execute=execute,
                     num_masks=num_masks, repetitions=repetitions,
                     amps_v=amps_v, phases_deg=phases_deg, num_reps=num_reps,
                     num_runs=num_runs, masks_per_block=masks_per_block,
                     run_id=run_id, slm_mask_id=slm_mask_id, note=note)


def rf_frequency(nv_list, *, execute=False, frequencies_hz=FREQUENCIES,
                 amps_v=AMPS, phases_deg=PHASES, num_reps=10, num_runs=30,
                 attenuation_db=None, run_id=None, slm_mask_id="", note=""):
    """Signed IQ Hahn echo per frequency, four final-axis settings.

    The echo length is one tone period. Poor echo visibility and inadequate
    phase excursion must be flagged during analysis; not evidence of zero RF.
    No automatic increase beyond the calibrated 60 mV range.
    """
    _int(num_reps, "num_reps"); _int(num_runs, "num_runs")
    amps, phases = _scan(amps_v, phases_deg)
    freqs = tuple(float(f) for f in frequencies_hz)
    if not freqs or len(set(freqs)) != len(freqs) or any(
            not math.isfinite(f) or not 1e3 <= f <= 1e6 for f in freqs):
        raise ValueError("Distinct frequencies from 1 kHz to 1 MHz required")
    if len(amps) * len(phases) * num_reps > 400:
        raise ValueError("Too many signal shots between drift checks")
    from majorroutines.widefield import rqs_optimized_tones as opt
    bundle, _, info = opt._read(v2.PRESET)
    v2._check_mw(info)
    from servers.timing.sequencelibrary.QM_opx.camera import spin_echo_tone as seq
    timing = []
    for f in freqs:
        pi, pi2, period, wait = seq.echo_timing(f, [1])
        seq.step_settings(f, phases, amps, pi2)
        timing.append(dict(frequency_hz=f, pi_ns=pi, pi2_ns=pi2,
                           period_ns=period, wait_cc=wait))
    design = dict(kind="rf_frequency", frequencies_hz=list(freqs),
                  amps_v=list(amps), phases_deg=list(phases),
                  pulse_axes=[list(a) for a in AXES], timing=timing,
                  num_reps=num_reps, num_runs=num_runs,
                  attenuation_db=attenuation_db, acquisitions=4*len(freqs),
                  signal_shots=4*len(freqs)*len(amps)*len(phases)*num_reps*num_runs,
                  **_nv_metadata(nv_list, slm_mask_id, note))
    print({k: design[k] for k in ("kind", "frequencies_hz", "acquisitions",
                                 "signal_shots", "nv_count")}, flush=True)
    if not execute:
        return design
    from majorroutines.widefield import spin_echo_tone
    from utils import tool_belt as tb
    path, state = _manifest(bundle.parent / "calibration_runs", design, run_id)
    for fi, f in enumerate(freqs):
        for ai, axes in enumerate(AXES):
            key = f"{fi}:{ai}"
            if key in state["completed"]:
                continue
            if tb.safe_stop():
                raise RuntimeError("Safe stop; resume using run_id")
            attempt = dict(key=key, frequency_hz=f, axes=list(axes), timestamp=None)
            state["attempts"].append(attempt); v2._atomic(path, state)
            print("Signed frequency calibration", f, axes, flush=True)
            data = spin_echo_tone.main(nv_list, num_reps=num_reps, num_runs=num_runs,
                       amps_v=amps, freq_hz=f, phases_deg=phases,
                       pulse_phases_deg=axes, attenuation_db=attenuation_db,
                       uwave_ind_list=(1,))
            attempt.update(timestamp=data.get("timestamp"), error=data.get("acquisition_error"))
            v2._atomic(path, state)
            # spin_echo_tone currently compresses counts in place when saving.
            _validate_data(data, len(amps)*len(phases), num_runs, require_counts=False)
            state["completed"][key] = attempt.copy(); v2._atomic(path, state)
    return state
