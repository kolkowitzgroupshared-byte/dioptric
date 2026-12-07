# -*- coding: utf-8 -*-
"""
Pulsed ODMR on an NV ensemble read out with a photodiode + Keithley DAQ6510
in digitize mode.  Companion to the sequence file pulsed_resonance_pd.py;
built on confocal_rabi_pd.py.

HOW THE READOUT WORKS
---------------------
Unlike the Rabi routine there is no fold.  The sequence gives every gate
its own trigger edge -- gate 0 = REF (no MW), gate 1 = SIG (pi pulse) --
and each edge starts a short burst that straddles that gate's readout:

    [0 : trig_guard]       trigger pulse itself, ignored
    [trig_guard : peak-1)  pre-window: dark, holds the MW pulse in SIG
    [peak]                 the readout sample, found from the data
    [last half of post]    settled tail = baseline

The DAQ is armed for 2*n bursts and the pulse streamer plays EXACTLY n
periods, so burst k belongs to gate k % 2.  No spare periods, unlike the
Rabi routine, on purpose: if the DAQ misses an edge, the capture comes back
short and the chunk is thrown away, instead of a later period's edge making
up the count with REF and SIG swapped.

Each burst re-anchors to its own trigger, so there is no clock slip, no
cross-correlation and no whole-microsecond period to maintain.  What is
left is the DAQ's fixed trigger latency, which moves the readout within the
burst by a constant.  The readout sample is found from the averaged burst
at every step, like the fold shift in the Rabi routine, with a warning if
it moves.

The windows use the timing the sequence RETURNS (parse_return), not a local
copy of its arithmetic, so the routine and the sequence cannot disagree --
including about delays, which come from the config the pulse streamer uses.

RUN check_readout_windows() FIRST, on resonance.  It plots the averaged REF
and SIG bursts with the windows drawn on: you want a dark pre-window, one
clear readout bump inside the burst, and a flat tail.

THE PI PULSE AND THE MW POWER GO TOGETHER.  pi_pulse_ns is only a pi pulse
at the power it was measured at in the Rabi, so pass the same
uwave_power_dbm here, or the dips shrink.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

from utils import tool_belt as tb
from utils import kplotlib as kpl
from utils import data_manager as dm
from utils.constants import VirtualLaserKey
import majorroutines.targeting as targeting

# EDIT THIS IMPORT to wherever PDDaqDigitizer / get_pd_digitizer actually live.
from utils.pd_daq_counter import get_pd_digitizer

SEQ_FILE = "pulsed_resonance_pd.py"
SAMPLE_NS = 1000
SRATE = 1_000_000

# Bursts re-anchor to their own trigger, so unlike the Rabi there is no
# clock-slip limit on chunk length.  Chunks just bound the buffer, the time
# lost to a failed capture, and how long safe_stop() takes to respond.
CHUNK_TARGET_S = 1.0
MAX_CHUNK_SAMPLES = 200_000
DAQ_TIMEOUT_S = 10.0       # one chunk plus transfer; raise if chunks time out
MAX_FAILED_CHUNKS = 3      # per step, before the step is skipped
FREQ_SETTLE_S = 0.01

# Must match RETURN_SCALARS in pulsed_resonance_pd.py.  If the two drift,
# parse_return() fails loudly rather than mis-reading the timing.
RETURN_SCALARS = (
    "period_ns", "block_ns", "front_ns", "pol_ns", "gap_ns", "uwave_ns",
    "readout_ns", "tail_ns", "rep_pad_ns", "pre_ns", "post_ns",
    "burst_samples", "trig_guard_samples", "trig_trim_ns", "n_blocks",
)


# ----------------------------------------------------------------------
# sequence
# ----------------------------------------------------------------------
def parse_return(ret):
    """Flat int list from the sequence -> dict.  Copy of the sequence's."""
    vals = [int(v) for v in list(ret)]
    if len(vals) < len(RETURN_SCALARS):
        raise RuntimeError(
            f"{SEQ_FILE} returned {len(vals)} values, fewer than the "
            f"{len(RETURN_SCALARS)} scalars. The pulse streamer is probably "
            "running an older version of the file -- restart its server.")
    out = dict(zip(RETURN_SCALARS, vals))
    n = out["n_blocks"]
    rest = vals[len(RETURN_SCALARS):]
    if len(rest) != 2 * n:
        raise RuntimeError(
            f"{SEQ_FILE} returned {len(rest)} start times, expected {2 * n}")
    out["readout_starts_ns"] = rest[:n]
    out["trig_starts_ns"] = rest[n:]
    return out


def load_sequence(pulsegen, uwave_ind, pi_pulse_ns, polarization_ns,
                  readout_ns, gap_ns, trig_trim_ns, pre_ns, post_ns,
                  min_gate_spacing_ns):
    """Load the sequence and return the timing it actually plays."""
    seq_args = [
        int(polarization_ns), int(readout_ns), int(uwave_ind),
        None,                                  # spin_pol_vkey, unused
        VirtualLaserKey.SPIN_READOUT.name,     # green, see the LASERS block
        None,                                  # laser_power, unused
        pre_ns, post_ns,
        None,                                  # rep_pad_ns: default
        int(trig_trim_ns), int(gap_ns), int(pi_pulse_ns),
        min_gate_spacing_ns,                   # None: the file's constant
    ]
    ret = pulsegen.stream_load(SEQ_FILE, tb.encode_seq_args(seq_args))
    timing = parse_return(ret)

    # Catch a stale server cache or an argument-order mix-up before any
    # data is taken
    for key, want in (("pol_ns", polarization_ns), ("readout_ns", readout_ns),
                      ("uwave_ns", pi_pulse_ns), ("gap_ns", gap_ns),
                      ("trig_trim_ns", trig_trim_ns)):
        if timing[key] != int(want):
            raise RuntimeError(
                f"{SEQ_FILE} is playing {key}={timing[key]} but the routine "
                f"asked for {int(want)}. Restart the pulse streamer server "
                "if the file was edited.")
    if timing["n_blocks"] != 2:
        raise RuntimeError(f"expected 2 gates (REF, SIG), sequence has "
                           f"{timing['n_blocks']}")
    return timing


def _print_timing(timing, reps_per_chunk, num_reps):
    period_s = timing["period_ns"] * 1e-9
    print(f"  pi pulse          : {timing['uwave_ns']} ns")
    print(f"  gate spacing      : {timing['block_ns'] / 1000:.1f} us, "
          f"period {timing['period_ns'] / 1000:.1f} us")
    print(f"  burst             : {timing['burst_samples']} samples "
          f"(pre {timing['pre_ns']} ns, post {timing['post_ns']} ns)")
    print(f"  reps per chunk    : {reps_per_chunk} "
          f"({reps_per_chunk * period_s * 1e3:.0f} ms)")
    print(f"  hardware time/step: {num_reps * period_s:.3f} s")


# ----------------------------------------------------------------------
# acquisition
# ----------------------------------------------------------------------
def _chunk_reps(timing, num_reps):
    by_time = max(1, int(CHUNK_TARGET_S / (timing["period_ns"] * 1e-9)))
    per_rep = timing["n_blocks"] * timing["burst_samples"]
    by_buffer = max(1, MAX_CHUNK_SAMPLES // per_rep)
    return int(min(num_reps, by_time, by_buffer))


def _as_bursts(traces, n_trig, n_samp):
    """read_traces() output -> (n_trig, n_samp) array, or None if short.

    Accepts one row per trigger or one flat array.  Anything short means an
    edge was missed somewhere, after which the gate of every burst is
    unknown -- so the whole chunk is rejected rather than patched.
    """
    if traces is None:
        return None
    try:
        arr = np.asarray(traces, dtype=float)
        rows = list(arr) if arr.ndim == 2 else [arr.ravel()]
    except (TypeError, ValueError):          # ragged rows
        rows = [np.asarray(t, dtype=float).ravel() for t in traces]
    if len(rows) == n_trig and all(r.size >= n_samp for r in rows):
        return np.stack([r[:n_samp] for r in rows])
    flat = np.concatenate(rows) if rows else np.zeros(0)
    if flat.size < n_trig * n_samp:
        return None
    return flat[: n_trig * n_samp].reshape(n_trig, n_samp)


def acquire_bursts(dig, pulsegen, timing, num_reps, reps_per_chunk):
    """Average the REF and SIG bursts over num_reps repetitions.

    Returns (avg, reps_used, chunks_failed).  avg has shape
    (2, burst_samples): row 0 is REF, row 1 is SIG.  None if nothing worked.
    """
    n_blocks = timing["n_blocks"]
    n_samp = timing["burst_samples"]
    acc = np.zeros((n_blocks, n_samp))
    done = failed = 0
    while done < num_reps:
        n = int(min(reps_per_chunk, num_reps - done))
        n_trig = n_blocks * n
        dig.arm(num_triggers=n_trig, samples_per_trigger=n_samp)
        # EXACTLY n periods, no spares -- see the module docstring
        pulsegen.stream_start(n)
        bursts = _as_bursts(dig.read_traces(), n_trig, n_samp)
        if bursts is None:
            dig.abort()
            failed += 1
            print(f"  short capture at rep {done}/{num_reps}, chunk discarded")
            if failed >= MAX_FAILED_CHUNKS:
                break
            continue
        acc += bursts.reshape(n, n_blocks, n_samp).sum(axis=0)
        done += n
    if done == 0:
        return None, 0, failed
    return acc / done, done, failed


# ----------------------------------------------------------------------
# burst analysis
# ----------------------------------------------------------------------
def _regions(timing):
    n = timing["burst_samples"]
    guard = timing["trig_guard_samples"]
    # Later half of the post window: the amplifier has settled by then
    n_base = max(1, (timing["post_ns"] // SAMPLE_NS) // 2)
    return n, guard, n_base


def find_readout(avg, timing):
    """Index of the readout in the burst: the brightest sample of the
    REF+SIG average between the trigger guard and the baseline."""
    n, guard, n_base = _regions(timing)
    both = avg.mean(axis=0)
    both = both - both[n - n_base:].mean()
    return guard + int(np.argmax(both[guard:n - n_base]))


def integrate_bursts(avg, timing, peak=None, pad=0):
    """Baseline-subtracted REF and SIG readout sums, plus diagnostics.

    pad = 0 takes only the brightest sample, as confocal_rabi_pd.py does:
    at 1 us/sample the spin-contrast window fits inside one sample.
    """
    n, guard, n_base = _regions(timing)
    if peak is None:
        peak = find_readout(avg, timing)
    read_i = np.arange(max(guard, peak - pad), min(n - n_base, peak + pad + 1))
    base_i = np.arange(n - n_base, n)
    pre_i = np.arange(guard, max(guard, peak - 1))
    base = avg[:, base_i].mean(axis=1)                 # per gate
    vals = avg[:, read_i].sum(axis=1) - base * read_i.size
    # MW pickup: SIG minus REF in the dark pre-window.  Should be ~0.
    if pre_i.size:
        pickup = float((avg[1, pre_i] - base[1]).mean()
                       - (avg[0, pre_i] - base[0]).mean())
    else:
        pickup = np.nan
    return {"ref": float(vals[0]), "sig": float(vals[1]), "base": base,
            "peak": int(peak), "read_i": read_i, "base_i": base_i,
            "pre_i": pre_i, "mw_pickup": pickup}


# ----------------------------------------------------------------------
# shared setup
# ----------------------------------------------------------------------
def _resolve_pulses(nv_sig, uwave_ind, pi_pulse_ns, polarization_ns):
    if pi_pulse_ns is None:
        pi_pulse_ns = tb.get_virtual_sig_gen_dict(int(uwave_ind))["pi_pulse"]
        print(f"  pi_pulse_ns not given; using {pi_pulse_ns} ns from the "
              f"config for virtual sig gen {uwave_ind}")
    if polarization_ns is None:
        if nv_sig is None:
            raise ValueError(
                "pass polarization_ns explicitly when nv_sig is None")
        pol_dict = tb.get_virtual_laser_dict(VirtualLaserKey.SPIN_POL)
        polarization_ns = int(nv_sig.pulse_durations.get(
            VirtualLaserKey.SPIN_POL, pol_dict["duration"]))
    return int(pi_pulse_ns), int(polarization_ns)


def _start_mw(sig_gen, uwave_power_dbm, freq_ghz):
    if uwave_power_dbm is not None:
        sig_gen.set_amp(float(uwave_power_dbm))
    sig_gen.set_freq(float(freq_ghz))
    sig_gen.uwave_on()


# ----------------------------------------------------------------------
# calibration -- RUN THIS FIRST
# ----------------------------------------------------------------------
def check_readout_windows(
    nv_sig=None,
    uwave_freq_ghz=2.8312,
    num_reps=5000,
    uwave_ind=0,
    uwave_power_dbm=7,
    pi_pulse_ns=None,
    polarization_ns=None,
    readout_ns=1000,
    gap_ns=2000,
    trig_trim_ns=0,
    pre_ns=None,
    post_ns=None,
    min_gate_spacing_ns=None,
    window_pad=0,
    vrange=0.1,
    pd_sign=1.0,
    offset_v=-0.001025,
    do_plot=True,
):
    """Capture bursts at one frequency (put it on resonance) and plot the
    averaged REF and SIG bursts with the windows drawn on.

    What you want: a dark pre-window, one clear readout bump, a flat tail,
    and SIG below REF.  If the bump sits at the very start of the search
    region, the DAQ latency is eating the pre-window: raise pre_ns.
    """
    tb.reset_cfm()
    kpl.init_kplotlib()
    pulsegen = tb.get_server_pulse_streamer()
    pi_pulse_ns, polarization_ns = _resolve_pulses(
        nv_sig, uwave_ind, pi_pulse_ns, polarization_ns)

    timing = load_sequence(pulsegen, uwave_ind, pi_pulse_ns, polarization_ns,
                           readout_ns, gap_ns, trig_trim_ns, pre_ns, post_ns,
                           min_gate_spacing_ns)
    reps_per_chunk = _chunk_reps(timing, num_reps)
    _print_timing(timing, reps_per_chunk, num_reps)

    sig_gen = tb.get_server_sig_gen(int(uwave_ind))
    _start_mw(sig_gen, uwave_power_dbm, uwave_freq_ghz)
    time.sleep(FREQ_SETTLE_S)

    dig = get_pd_digitizer(srate=SRATE, vrange=vrange, pd_sign=pd_sign,
                           offset_v=offset_v, aperture_us=0.0,
                           timeout_s=DAQ_TIMEOUT_S)
    avg, used, failed = acquire_bursts(dig, pulsegen, timing, int(num_reps),
                                       reps_per_chunk)
    tb.reset_cfm()
    if avg is None:
        print("No data captured. If every chunk came back short, the DAQ is "
              "dropping trigger edges: raise MIN_GATE_SPACING_NS.")
        return None

    res = integrate_bursts(avg, timing, pad=window_pad)
    n, guard, n_base = _regions(timing)
    nominal = (timing["pre_ns"] + timing["trig_trim_ns"]) / SAMPLE_NS
    ref, sig = res["ref"], res["sig"]

    print(f"\n  reps averaged     : {used} ({failed} chunk(s) discarded)")
    print(f"  readout sample    : {res['peak']} of {n} (readout starts "
          f"{nominal:.1f} us after the trigger -> DAQ latency roughly "
          f"{nominal - res['peak']:.1f} us)")
    print(f"  baseline REF/SIG  : {res['base'][0] * 1e3:+.3f} / "
          f"{res['base'][1] * 1e3:+.3f} mV")
    print(f"  REF readout       : {ref * 1e3:+.4f} mV "
          f"({res['read_i'].size} sample(s))")
    print(f"  SIG readout       : {sig * 1e3:+.4f} mV")
    if ref != 0:
        print(f"  contrast          : {(1 - sig / ref) * 100:+.3f} %")
    print(f"  MW pickup         : {res['mw_pickup'] * 1e3:+.4f} mV "
          f"(SIG - REF in the pre-window; should be ~0)")
    # The MW pulse ends gap_ns before the readout.  DAQ latency moves both
    # earlier in the burst, and the MW can end up inside the trigger guard,
    # where the pickup check above does not look.
    mw_idx = res["peak"] - (timing["gap_ns"] + timing["uwave_ns"] / 2) / SAMPLE_NS
    if mw_idx < guard:
        need = timing["pre_ns"] + SAMPLE_NS * int(np.ceil(guard - mw_idx))
        print(f"  NOTE: the MW pulse lands inside the trigger guard (about "
              f"sample {mw_idx:.1f}), so the pickup check cannot see it. "
              f"pre_ns={need} moves it into the pre-window.")
    if res["peak"] == guard:
        print("  WARNING: the readout is at the very start of the search "
              "region -- it may be cut off. Raise pre_ns.")
    if res["peak"] == n - n_base - 1:
        print("  WARNING: the readout is at the very end of the search "
              "region. Check pre_ns and the trigger timing.")

    if do_plot:
        fig, ax = plt.subplots(figsize=(9, 4))
        idx = np.arange(n)
        ax.plot(idx, avg[0] * 1e3, marker=".", lw=1, label="REF (no MW)")
        ax.plot(idx, avg[1] * 1e3, marker=".", lw=1, label="SIG (pi pulse)")
        for sel, color, label in (
                (np.arange(guard), "gray", "trigger guard"),
                (res["pre_i"], "gold", "pre-window (MW pickup)"),
                (res["read_i"], "tab:blue", "readout"),
                (res["base_i"], "tab:green", "baseline")):
            for k, i in enumerate(sel):
                ax.axvspan(i - 0.5, i + 0.5, color=color, alpha=0.18,
                           label=label if k == 0 else None)
        ax.set_xlabel("sample within the burst (1 us each)")
        ax.set_ylabel("photodiode (mV)")
        title = f"Averaged bursts, {used} reps, {uwave_freq_ghz:.4f} GHz"
        if ref != 0:
            title += f", contrast {(1 - sig / ref) * 100:.2f} %"
        ax.set_title(title)
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.show(block=True)

    return {"avg": avg, "timing": timing, **res}


# ----------------------------------------------------------------------
# main sweep
# ----------------------------------------------------------------------
def main(
    nv_sig,
    freq_center_ghz=2.8312,
    freq_range_ghz=0.04,
    num_steps=41,
    num_reps=2000,
    num_runs=1,
    uwave_ind=0,
    uwave_power_dbm=7,
    pi_pulse_ns=None,
    polarization_ns=None,
    readout_ns=1000,
    gap_ns=2000,
    trig_trim_ns=0,
    pre_ns=None,
    post_ns=None,
    min_gate_spacing_ns=None,
    window_pad=0,
    vrange=0.1,
    pd_sign=1.0,
    offset_v=-0.001025,
    optimize_between_runs=False,
    do_plot=True,
    do_save=True,
):
    """num_reps is per (run, frequency).  Total averaging is
    num_reps * num_runs.

    pi_pulse_ns   from your Rabi; None = the sig gen's pi_pulse in the config.
                  Must go with uwave_power_dbm, the power the Rabi used.
    trig_trim_ns  sub-us trigger trim.  Same DAQ, same latency, so the value
                  calibrate_trigger_trim() found for the singlet scan applies.
    pre_ns, post_ns, min_gate_spacing_ns   None = the sequence's defaults.
    window_pad    0 = brightest sample only; 1 adds one sample either side.
    """
    print(time.strftime("%Y-%m-%d %H:%M:%S"))
    tb.reset_cfm()
    kpl.init_kplotlib()
    pulsegen = tb.get_server_pulse_streamer()

    pi_pulse_ns, polarization_ns = _resolve_pulses(
        nv_sig, uwave_ind, pi_pulse_ns, polarization_ns)
    freqs = np.linspace(freq_center_ghz - freq_range_ghz / 2,
                        freq_center_ghz + freq_range_ghz / 2, num_steps)

    def _load():
        return load_sequence(pulsegen, uwave_ind, pi_pulse_ns,
                             polarization_ns, readout_ns, gap_ns,
                             trig_trim_ns, pre_ns, post_ns,
                             min_gate_spacing_ns)

    timing = _load()
    reps_per_chunk = _chunk_reps(timing, num_reps)
    _print_timing(timing, reps_per_chunk, num_reps)
    n_samp = timing["burst_samples"]

    sig_gen = tb.get_server_sig_gen(int(uwave_ind))   # switched on per run
    dig = get_pd_digitizer(srate=SRATE, vrange=vrange, pd_sign=pd_sign,
                           offset_v=offset_v, aperture_us=0.0,
                           timeout_s=DAQ_TIMEOUT_S)

    ref_v = np.full((num_runs, num_steps), np.nan)
    sig_v = np.full((num_runs, num_steps), np.nan)
    peaks = np.full((num_runs, num_steps), np.nan)
    pickup = np.full((num_runs, num_steps), np.nan)
    reps_used = np.zeros((num_runs, num_steps), dtype=int)
    freq_order = np.zeros((num_runs, num_steps), dtype=int)
    # Every averaged burst is kept, so a window can be re-cut offline with
    # rewindow() instead of re-running the experiment
    bursts = np.full((num_runs, num_steps, 2, n_samp), np.nan)

    timestamp = dm.get_time_stamp()

    if do_plot:
        fig, ax = plt.subplots()
        ax.set_xlabel("MW frequency (GHz)")
        ax.set_ylabel("sig / ref")
        ax.set_title(f"Pulsed ODMR (DAQ6510), pi = {pi_pulse_ns} ns")
        (line_norm,) = ax.plot([], [], marker="o")
    else:
        fig = ax = line_norm = None

    tb.init_safe_stop()
    for run_ind in range(num_runs):
        if tb.safe_stop():
            break
        print(f"\nRun {run_ind + 1}/{num_runs}  {time.strftime('%H:%M:%S')}")

        if optimize_between_runs:
            targeting.compensate_for_drift(nv_sig)
        # Load at the start of EVERY run: drift compensation (which can run
        # before run 1 too) loads its own sequence and may touch the sig gen
        if _load() != timing:
            raise RuntimeError("sequence timing changed between runs")
        _start_mw(sig_gen, uwave_power_dbm, freqs[0])

        # Shuffled order, so slow drift does not masquerade as a lineshape
        order = np.random.permutation(num_steps)
        freq_order[run_ind] = order

        run_t0 = time.perf_counter()
        for step_ind in order:
            if tb.safe_stop():
                break
            freq = freqs[step_ind]
            sig_gen.set_freq(float(freq))
            time.sleep(FREQ_SETTLE_S)

            t0 = time.perf_counter()
            avg, used, failed = acquire_bursts(dig, pulsegen, timing,
                                               int(num_reps), reps_per_chunk)
            wall = time.perf_counter() - t0
            if avg is None:
                print(f"  {freq:.5f} GHz | no data ({failed} failed chunks)")
                continue

            res = integrate_bursts(avg, timing, pad=window_pad)
            ref_v[run_ind, step_ind] = res["ref"]
            sig_v[run_ind, step_ind] = res["sig"]
            peaks[run_ind, step_ind] = res["peak"]
            pickup[run_ind, step_ind] = res["mw_pickup"]
            reps_used[run_ind, step_ind] = used
            bursts[run_ind, step_ind] = avg

            norm = res["sig"] / res["ref"] if res["ref"] != 0 else np.nan
            print(f"  {freq:.5f} GHz | ref={res['ref'] * 1e3:+8.4f} "
                  f"sig={res['sig'] * 1e3:+8.4f} mV | norm={norm:.5f} | "
                  f"readout idx {res['peak']} | {wall:.2f}s ({used} reps)",
                  flush=True)

            if do_plot:
                with np.errstate(invalid="ignore", divide="ignore"):
                    norm_mean = np.nanmean(sig_v / ref_v, axis=0)
                line_norm.set_data(freqs, norm_mean)
                ax.relim()
                ax.autoscale_view()
                plt.pause(0.01)

        print(f"  run wall = {time.perf_counter() - run_t0:.1f} s")

        # A readout index that wanders means the trigger latency is not
        # stable, and every window is then suspect
        finite = peaks[np.isfinite(peaks)]
        if finite.size and np.unique(finite).size > 1:
            print(f"  WARNING: readout index is not constant "
                  f"({sorted(set(finite.astype(int)))}). Look at the saved "
                  "bursts, or fix it with rewindow(raw_data, peak=...).")

    with np.errstate(invalid="ignore", divide="ignore"):
        norm_runs = sig_v / ref_v
        norm = np.nanmean(norm_runs, axis=0)
    n_valid = np.sum(np.isfinite(norm_runs), axis=0)
    norm_ste = np.where(
        n_valid > 1,
        np.nanstd(norm_runs, axis=0) / np.sqrt(np.maximum(n_valid, 1)),
        np.nan)
    if np.any(np.isfinite(norm)):
        print(f"\n  lowest sig/ref at {freqs[np.nanargmin(norm)]:.5f} GHz")
    if np.any(np.isfinite(pickup)):
        print(f"  MW pickup (mean)  : {np.nanmean(pickup) * 1e3:+.4f} mV "
              "(should be ~0)")

    raw_data = {
        "timestamp": timestamp,
        "nv_sig": nv_sig,
        "readout": "DAQ6510 digitize, one burst per gate",
        "seq_file": SEQ_FILE,
        "srate": SRATE,
        "num_reps": int(num_reps),
        "num_runs": int(num_runs),
        "uwave_ind": int(uwave_ind),
        "uwave_power_dbm": uwave_power_dbm,
        "pi_pulse_ns": int(pi_pulse_ns),
        "polarization_ns": int(polarization_ns),
        "readout_ns": int(readout_ns),
        "gap_ns": int(gap_ns),
        "trig_trim_ns": int(trig_trim_ns),
        "window_pad": int(window_pad),
        "timing": timing,
        "vrange": float(vrange),
        "pd_sign": float(pd_sign),
        "offset_v": float(offset_v),
        "freqs": freqs.tolist(),
        "freq_order": freq_order.tolist(),
        "ref_v": ref_v.tolist(),
        "sig_v": sig_v.tolist(),
        "readout_idx": peaks.tolist(),
        "mw_pickup_v": pickup.tolist(),
        "reps_used": reps_used.tolist(),
        "bursts": bursts.tolist(),
        "bursts-units": "volts, rep-averaged, [run][freq][gate: 0=REF 1=SIG]",
    }
    proc_data = {
        "freqs": freqs.tolist(),
        "norm": norm.tolist(),
        "norm_ste": norm_ste.tolist(),
        "contrast": (1.0 - norm).tolist(),
    }

    if do_save:
        path = dm.get_file_path(__file__, timestamp,
                                getattr(nv_sig, "name", "nv"))
        dm.save_raw_data(raw_data, path)
        if fig is not None:
            dm.save_figure(fig, path)
        print(f"\nSaved to {path}")

    tb.reset_cfm()
    return raw_data, proc_data


def rewindow(raw_data, pad=0, peak=None):
    """Re-cut the saved bursts with a different window, no re-measurement.

    pad   samples added either side of the readout sample
    peak  force the readout index; None = find it per step as in main()
    """
    timing = raw_data["timing"]
    bursts = np.asarray(raw_data["bursts"], dtype=float)
    n_runs, n_steps = bursts.shape[:2]
    norm = np.full((n_runs, n_steps), np.nan)
    for r in range(n_runs):
        for s in range(n_steps):
            avg = bursts[r, s]
            if not np.all(np.isfinite(avg)):
                continue
            res = integrate_bursts(avg, timing, peak=peak, pad=pad)
            if res["ref"] != 0:
                norm[r, s] = res["sig"] / res["ref"]
    with np.errstate(invalid="ignore"):
        return np.asarray(raw_data["freqs"]), np.nanmean(norm, axis=0)


if __name__ == "__main__":
    pass