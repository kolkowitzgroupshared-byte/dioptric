# -*- coding: utf-8 -*-
"""
confocal_tisapph_pol_readout_wavelength_power_scan

The polarization x readout spin-contrast scan of
confocal_tisapph_pol_readout_scan, repeated at every combination of a list
of Ti:Sapph wavelengths and a list of Ti:Sapph powers. Each power is set by
the half-wave-plate lock of confocal_tisapph_counts_vs_power (PDA8A2
photodiode on the pickoff, read by the DAQ6510).

New file, written by Claude (Anthropic) on 2026-12-06 at the user's request.
It imports from those two routines and changes neither of them:
  * from confocal_tisapph_pol_readout_scan: the sequence
    (tisapph_pol_readout.py), the microwave and timing lookups, the analysis
    of one grid (process_grid), the printed summary, the live grid figure,
    and replot() / combine_raw_data();
  * from confocal_tisapph_counts_vs_power: the photodiode calibration file
    (PD_CAL_FILE), the plate lock (PdHwpPowerLock), the AOM warm-up, the
    photodiode level checks and the backlash handling.

THE RUN
-------
  0. AOM closed: the photodiode's dark level.
  At the LAST wavelength in wavelengths_nm (list the one with the least power
  last: the plate calibration turn passes through full transmission):
     tune, hold the AOM open for aom_warmup_s, calibrate the plate (one turn).
  For each wavelength, in the order given:
     1. plate to its minimum, tune the Ti:Sapph, take the photodiode's k;
     2. relearn the plate's curve with a small step up from the minimum;
     3. for each target power, in the order given -- one BLOCK:
          a. lock: AOM held open, plate turned until the photodiode reads the
             target within `tolerance` (a target the plate can't reach skips
             the block, with skip_unreachable=True);
          b. num_runs passes over the pol x readout grid, each in a new random
             order, num_reps reps per grid point, exactly as in
             confocal_tisapph_pol_readout_scan. With relock_every_run, the
             power is locked again before every run;
          c. the block's summary: contrast and SNR maps, best settings.
  At the end: AOM closed, dark level again, the stage's backlash setting put
  back. The safe-stop key (Ctrl+C) ends the scan after the grid point in
  progress; everything measured is saved.

The total time is (wavelengths x powers) pol/readout scans plus a lock per
run. The routine prints an estimate before it starts: keep the grid small,
or the runs few, when the lists are long.

WHAT "POWER" MEANS
------------------
As in confocal_tisapph_counts_vs_power: the power the pickoff transmits
toward the dichroic, from the photodiode and its calibration (PD_CAL_FILE,
or pd_calibration), with the AOM held OPEN. The lock always runs with the
AOM open (CW), so the target is the power during the Ti:Sapph pulses, not
the average over the sequence.

During the grid the AOM is pulsed, at a duty cycle that changes from one
grid point to the next, so it warms and cools. If its diffraction follows,
the power during the pulses moves away from the locked value. Two things
keep track of that:
  * relock_every_run=True locks the CW power again before every run, so a
    drift can't build up over a block;
  * monitor_pd=True reads the photodiode during every grid point.
    pd_mean_w is the mean power while the sequence ran (only readings that
    fall inside the stream, one aperture in from each end), dark parts of the
    period included; pd_mean_w / tisapph_duty estimates the power during the
    pulses (pd_peak_estimate_w in each block's results, the median over runs;
    grid points with fewer than PD_MIN_READINGS readings are left out, which
    at 1 PLC means points shorter than ~85 ms). Pulses shorter than the AOM's
    rise time make that estimate read low.
The hold of counts_vs_power (feedback on the plate during the counts) is not
used here: with pulsed light the photodiode's mean is not the power during
the pulses, and a hold would turn the power up to make up for the dark time.

DATA
----
One file, <timestamp>-<nv name>.txt, rewritten after every run: the scan's
settings, and one entry per block in "blocks" with
    wavelength_nm, target_power_w, power_w (mean of the block's locks) and
    power_std_w, lock (the first lock, with every angle tried), relocks (one
    per run), power_end_w (CW, after the last run), ref_counts / sig_counts
    (num_runs, n_pol, n_readout): total counts per run and grid point, summed
    over num_reps, as in confocal_tisapph_pol_readout_scan),
    step_wall_times_s, pd_mean_w, pd_num_readings, step_orders, and results
    (contrast and SNR maps, best settings, pd_peak_estimate_w). A skipped
    block says why in "skipped".
Also saved: the plate calibration, the AOM warm-up trace, the photodiode
record (dark levels, k per wavelength, the calibration used, DAQ settings),
and the period and Ti:Sapph duty cycle of every grid point. Each block's
grid figure goes in blocks/<timestamp>-<nv name>/; the summary figure (best
SNR, best contrast, and the best pol and readout durations, against power,
one line per wavelength) goes next to the data file.

REPLOT
------
    replot_summary(file)               the summary figure and table
    replot_block(file, block_index)    one block, with the pol/readout scan's replot()
    block_raw_data(file, block_index)  one block as a pol/readout-scan dict, e.g. for
                                       confocal_tisapph_pol_readout_scan.combine_raw_data
                                       (combine blocks taken at the same power only:
                                       combine_raw_data doesn't check the power)

FROM THE CONTROL PANEL
----------------------
    import majorroutines.confocal.confocal_tisapph_pol_readout_wavelength_power_scan as pol_ro_wl_p
    pol_ro_wl_p.main(
        nv_sig,
        wavelengths_nm=[720.0, 710.0, 700.0],
        target_powers_w=[0.5e-3, 1.0e-3, 1.5e-3],
        num_reps=8000, num_runs=10,
        pol_durations_ns=[1000, 10000, 100000, 1000000],
        readout_durations_ns=[250, 583, 1150, 2000])
"""

import time
import traceback
import warnings

import labrad
import matplotlib.pyplot as plt
import numpy as np

import majorroutines.confocal.confocal_tisapph_counts_vs_power as cvp
import majorroutines.confocal.confocal_tisapph_pol_readout_scan as prs
import majorroutines.targeting as targeting
from majorroutines.calibration import Tisapph_power_lock as hwp
from utils import common
from utils import data_manager as dm
from utils import kplotlib as kpl
from utils import pd_power_meter as pdm
from utils import tool_belt as tb
from utils.constants import VirtualLaserKey

ROUTINE = "confocal_tisapph_pol_readout_wavelength_power_scan"
SEQ_FILE = prs.SEQ_FILE  # "tisapph_pol_readout.py", the pol/readout scan's sequence
TISAPPH = prs.TISAPPH  # "laser_TISAPPH"
TRANSIENT_NS = prs.TRANSIENT_NS  # fixed dark gaps around the MW pulse

# Lock results that mean the target is out of the plate's reach
UNREACHABLE = ("above_max", "below_min")

# Only for the time estimate printed before the run
LOAD_OVERHEAD_S = 0.2  # LabRAD round trips + stream_load, per grid point
LOCK_S = 15.0  # one power lock

# A grid point needs at least this many photodiode readings (~17 ms each at
# 1 PLC) to count toward pd_peak_estimate_w
PD_MIN_READINGS = 3

# Per-block arrays, (num_runs, n_pol, n_readout), turned into lists for saving
BLOCK_ARRAYS = ("ref_counts", "sig_counts", "step_wall_times_s", "pd_mean_w",
                "pd_num_readings")

# region Helpers


def _as_array(values, name):
    """One number or a list -> 1D float array, all finite."""
    arr = np.atleast_1d(np.asarray(values, dtype=float)).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be one or more numbers, got {values!r}")
    return arr


def _f(value):
    """None (null in a saved file) -> NaN, anything else -> float."""
    return float("nan") if value is None else float(value)


def _tisapph_duty(pol_list, readout_list, period_ns, pol_laser, readout_laser):
    """Fraction of each period the Ti:Sapph AOM is commanded on: per period,
    two pol pulses and two readouts (reference and signal), on whichever of
    them use the Ti:Sapph. Shape (n_pol, n_readout)."""
    period_ns = np.asarray(period_ns, dtype=float)
    on_ns = np.zeros(period_ns.shape)
    if pol_laser == TISAPPH:
        on_ns = on_ns + 2.0 * np.asarray(pol_list, dtype=float)[:, None]
    if readout_laser == TISAPPH:
        on_ns = on_ns + 2.0 * np.asarray(readout_list, dtype=float)[None, :]
    return on_ns / period_ns


def _lock(lock, pulsegen_server, aom, target_w):
    """Lock the CW power: AOM held open, plate turned to the target."""
    pulsegen_server.constant(aom, [], [])
    t0 = time.perf_counter()
    result = lock.set_power(float(target_w))
    return {
        "target_w": float(target_w),
        "status": str(result["status"]),
        "power_w": float(result["power_w"]),
        "angle_deg": float(result["angle_deg"]),
        "moves": int(result["moves"]),
        "duration_s": time.perf_counter() - t0,
        "angles_deg": [float(a) for a in result["angles_deg"]],
        "powers_w": [float(p) for p in result["powers_w"]],
    }


def _lock_brief(result):
    keys = ("target_w", "status", "power_w", "angle_deg", "moves", "duration_s")
    return {key: result[key] for key in keys}


def _read_wavelength(tisapph):
    """The Ti:Sapph's wavelength as it reports it, for the record."""
    try:
        return float(tisapph.get_wavelength_nm())
    except Exception as exc:
        print(f"  (could not read the Ti:Sapph wavelength back: {exc})")
        return None


def _pd_window(pd, first, t_start, duration_s):
    """Mean power (W) and number of the photodiode readings taken while the
    stream ran: from index `first` on, timed between one aperture after
    t_start and one aperture before t_start + duration_s. Readings that
    overlap the dark time before or after the stream (AOM closed) are left
    out."""
    pd.poll()
    t, volts = pd.readings(first)
    margin = float(pd.aperture_s)
    keep = (t >= t_start + margin) & (t <= t_start + duration_s - margin)
    if not np.any(keep):
        return float("nan"), 0
    return float(np.mean(pd.to_watts(volts[keep]))), int(np.count_nonzero(keep))


def _new_block(index, w_ind, p_ind, wavelength, wavelength_read, target, k,
               k_note, num_runs, n_pol, n_ro):
    shape = (num_runs, n_pol, n_ro)
    return {
        "block_index": int(index),
        "wavelength_index": int(w_ind),
        "power_index": int(p_ind),
        "wavelength_nm": float(wavelength),
        "tisapph_wavelength_read_nm": wavelength_read,
        "target_power_w": float(target),
        "pd_k_v_per_w": float(k),
        "pd_k_note": k_note,
        "lock": None,
        "relocks": [],
        "power_w": None,
        "power_std_w": None,
        "power_end_w": None,
        "skipped": None,
        "complete": False,
        "num_runs_completed": 0,
        "ref_counts": np.full(shape, np.nan),
        "sig_counts": np.full(shape, np.nan),
        "step_wall_times_s": np.full(shape, np.nan),
        "pd_mean_w": np.full(shape, np.nan),
        "pd_num_readings": np.zeros(shape, dtype=int),
        "step_orders": [],
        "results": None,
        "start_s": None,
        "elapsed_s": None,
    }


def _update_power_stats(block):
    powers = [r["power_w"] for r in block["relocks"] if r is not None]
    if powers:
        block["power_w"] = float(np.mean(powers))
        block["power_std_w"] = float(np.std(powers, ddof=1)) if len(powers) > 1 else 0.0


def _block_power_w(block):
    """The block's power for plots: the mean of its locks, else the target."""
    power = block.get("power_w")
    if power is None or not np.isfinite(power):
        return float(block["target_power_w"])
    return float(power)


def _block_name(nv_name, block):
    return (f"{nv_name}-{block['wavelength_nm']:.2f}nm-"
            f"{block['target_power_w'] * 1e6:.0f}uW")


def _best(proc, key, pol_list, readout_list):
    """The best cell of a map as a dict (same fields as the pol/readout scan's
    proc_data["best_..."])."""
    ind = proc[key]
    if ind is None:
        return None
    i, j = ind
    return {
        "pol_ns": int(pol_list[i]),
        "readout_ns": int(readout_list[j]),
        "contrast": float(proc["contrast"][i, j]),
        "contrast_err": float(proc["contrast_err"][i, j]),
        "snr_per_sqrt_s": float(proc["snr_per_sqrt_s"][i, j]),
        "snr_per_sqrt_s_shot_noise": float(proc["snr_per_sqrt_s_shot_noise"][i, j]),
        "noise_vs_shot_noise": float(proc["noise_vs_shot_noise"][i, j]),
    }


def _block_results(block, num_reps, pol_list, readout_list, period_ns, duty):
    """process_grid on one block, plus the photodiode's estimate of the power
    during the pulses. Returns (results dict for the file, proc)."""
    proc = prs.process_grid(block["sig_counts"], block["ref_counts"], num_reps,
                            readout_list, period_ns)
    pd_mean = np.asarray(block["pd_mean_w"], dtype=float)
    n_pd = np.asarray(block["pd_num_readings"], dtype=float)
    duty = np.asarray(duty, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN cells
        peak = np.where((n_pd >= PD_MIN_READINGS) & (duty[None] > 0),
                        pd_mean / duty[None], np.nan)
        peak_est = np.nanmedian(peak, axis=0)
    results = {
        "snr_source": proc["snr_source"],
        "contrast": proc["contrast"].tolist(),
        "contrast_err": proc["contrast_err"].tolist(),
        "snr_per_sqrt_s": proc["snr_per_sqrt_s"].tolist(),
        "noise_vs_shot_noise": proc["noise_vs_shot_noise"].tolist(),
        "ref_kcps": proc["ref_kcps"].tolist(),
        "sig_kcps": proc["sig_kcps"].tolist(),
        "num_valid_runs": proc["num_valid_runs"].tolist(),
        "best_contrast": _best(proc, "best_contrast_ind", pol_list, readout_list),
        "best_snr_per_sqrt_s": _best(proc, "best_snr_ind", pol_list, readout_list),
        "best_snr_per_sqrt_s_shot_noise": _best(
            proc, "best_snr_shot_noise_ind", pol_list, readout_list),
        "pd_peak_estimate_w": peak_est.tolist(),
    }
    return results, proc


def _block_for_save(block):
    out = dict(block)
    for key in BLOCK_ARRAYS:
        out[key] = np.asarray(block[key]).tolist()
    return out


def _package(scan, record, pd_record, lock_settings, elapsed_s, error):
    """Everything in one flat dict, for the data file."""
    blocks = [_block_for_save(b) for b in record["blocks"]]
    return {
        **scan,
        "blocks_started": len(blocks),
        "blocks_completed": int(sum(1 for b in blocks if b["complete"])),
        "blocks": blocks,
        "power_lock": lock_settings,
        "calibrations": record["calibrations"],
        "warmup": record["warmup"],
        "photodiode": pd_record,
        "elapsed_s": float(elapsed_s),
        "acquisition_error": None if error is None else repr(error),
    }


def _print_scan_table(blocks):
    """One line per block: power reached and the best settings."""
    print()
    print(f"{'block':>5s} {'nm':>8s} {'target':>10s} {'locked':>10s} {'runs':>5s}   "
          f"{'best SNR/sqrt(s) at (pol, readout)':<40s} {'best contrast at (pol, readout)'}")
    for b in blocks:
        head = (f"{b['block_index'] + 1:>5d} {b['wavelength_nm']:8.2f} "
                f"{hwp._fmt_w(b['target_power_w']):>10s} ")
        if b.get("skipped"):
            print(head + f"{'--':>10s} {'--':>5s}   skipped: {b['skipped']}")
            continue
        res = b.get("results") or {}
        snr, con = res.get("best_snr_per_sqrt_s"), res.get("best_contrast")
        locked = hwp._fmt_w(b["power_w"]) if b.get("power_w") is not None else "--"
        snr_txt = (f"{_f(snr['snr_per_sqrt_s']):.2f} at ({snr['pol_ns']}, {snr['readout_ns']}) ns"
                   if snr else "--")
        con_txt = (f"{100 * _f(con['contrast']):.1f} % at ({con['pol_ns']}, {con['readout_ns']}) ns"
                   if con else "--")
        print(head + f"{locked:>10s} {b.get('num_runs_completed', 0):>5d}   {snr_txt:<40s} {con_txt}")
    print()


# endregion
# region Summary figure


class _SummaryFigure:
    """Across wavelength and power, one line per wavelength against the locked
    power: best SNR per sqrt(s), best contrast, and the pol and readout
    durations of the best-SNR cell."""

    TITLES = ("Best SNR per √s", "Best contrast (%)",
              "Pol. duration at best SNR (ns)", "Readout at best SNR (ns)")

    def __init__(self, wavelengths):
        self.wavelengths = np.atleast_1d(np.asarray(wavelengths, dtype=float))
        self.colors = plt.cm.plasma(np.linspace(0.0, 0.85, len(self.wavelengths)))
        self.fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
        (self.ax_snr, self.ax_c), (self.ax_pol, self.ax_ro) = axes
        self.axes = (self.ax_snr, self.ax_c, self.ax_pol, self.ax_ro)

    def update(self, blocks, title=""):
        for ax in self.axes:
            ax.clear()
        pols = []
        for w_ind, wavelength in enumerate(self.wavelengths):
            pts = []
            for b in blocks:
                res = b.get("results")
                if b.get("wavelength_index") != w_ind or not res:
                    continue
                snr, con = res.get("best_snr_per_sqrt_s"), res.get("best_contrast")
                if snr is None or con is None:
                    continue
                pts.append((_block_power_w(b), snr, con))
            if not pts:
                continue
            pts.sort(key=lambda p: p[0])
            x = 1e3 * np.array([p[0] for p in pts])
            color = self.colors[w_ind]
            label = f"{wavelength:g} nm"
            self.ax_snr.plot(x, [_f(p[1]["snr_per_sqrt_s"]) for p in pts], "-o",
                             color=color, label=label)
            self.ax_c.errorbar(
                x, [100 * _f(p[2]["contrast"]) for p in pts],
                yerr=[np.nan_to_num(100 * _f(p[2]["contrast_err"])) for p in pts],
                fmt="-o", capsize=2, color=color, label=label)
            pol = [p[1]["pol_ns"] for p in pts]
            pols += pol
            self.ax_pol.plot(x, pol, "-o", color=color, label=label)
            self.ax_ro.plot(x, [p[1]["readout_ns"] for p in pts], "-o",
                            color=color, label=label)
        for ax, ax_title in zip(self.axes, self.TITLES):
            ax.set_title(ax_title, fontsize=prs.FS_TITLE)
            ax.set_xlabel("Ti:Sapph power, CW, toward the dichroic (mW)",
                          fontsize=prs.FS_LABEL)
            ax.tick_params(labelsize=prs.FS_TICK)
            ax.grid(alpha=0.3)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=prs.FS_LEGEND)
        if pols and min(pols) > 0 and max(pols) / min(pols) >= 10:
            self.ax_pol.set_yscale("log")
        self.fig.suptitle(title, fontsize=10)

    def refresh(self, blocks, title=""):
        """update + draw; a plotting problem only prints a warning."""
        try:
            self.update(blocks, title)
            if plt.fignum_exists(self.fig.number):
                self.fig.canvas.draw_idle()
                plt.pause(0.01)
        except Exception as exc:
            print(f"  (summary plot not updated: {type(exc).__name__}: {exc})")


# endregion
# region Main


def main(
    nv_sig,
    wavelengths_nm,
    target_powers_w,
    num_reps,
    num_runs,
    pol_durations_ns=None,
    readout_durations_ns=None,
    uwave_ind=0,
    uwave_freq_ghz=None,
    pi_pulse_ns=None,
    uwave_power_dbm=None,
    pol_laser=TISAPPH,
    readout_laser=TISAPPH,
    shuffle_steps=True,
    optimize_between_runs=False,
    relock_every_run=True,
    skip_unreachable=True,
    monitor_pd=True,
    aom_warmup_s=300,
    tolerance=0.01,
    settle_s=20,
    aom_channels=(hwp.TISAPPH_AOM_CHANNEL,),
    min_power_w=20e-6,
    pd_calibration=cvp.PD_CAL_FILE,
    pd_readings=20,
    pd_nplc=1.0,
    pd_vrange=10.0,
    backlash="software",
    do_plot=True,
    do_save=True,
):
    """Pol x readout grid at every Ti:Sapph wavelength x power.

    Args:
        nv_sig: as for the pol/readout scan (name, coords, pulse_durations).
        wavelengths_nm: the Ti:Sapph wavelength, or a list. The photodiode
            calibration must cover all of them. Put the one with the least
            power last: the plate is calibrated there.
        target_powers_w: the powers (W, CW, transmitted toward the dichroic),
            in the order to take them; the same list at every wavelength.
        num_reps: repetitions per grid point per run (each = ref + signal).
        num_runs: passes over the grid per block.
        pol_durations_ns, readout_durations_ns: lists to scan (ns); every
            combination is measured. None = that axis isn't scanned and uses
            nv_sig.pulse_durations[SPIN_POL / SPIN_READOUT] (or the config),
            as in the pol/readout scan.
        uwave_ind, uwave_freq_ghz, pi_pulse_ns, uwave_power_dbm: as in the
            pol/readout scan (None -> config VirtualSigGens[uwave_ind]).
        pol_laser, readout_laser: physical laser names; at least one must be
            the Ti:Sapph. Both Ti:Sapph by default.
        shuffle_steps: a new random grid order every run.
        optimize_between_runs: targeting.compensate_for_drift before every
            run (it images with its own laser and resets the cfm).
        relock_every_run: lock the power again before every run after the
            first (the first run always starts from a fresh lock).
        skip_unreachable: skip a block whose target the plate can't reach
            (lock "above_max" / "below_min") instead of measuring it at the
            closest power.
        monitor_pd: read the photodiode during every grid point (see WHAT
            "POWER" MEANS in the module docstring).
        aom_warmup_s, tolerance, settle_s, aom_channels, min_power_w,
        pd_calibration, pd_readings, pd_nplc, pd_vrange, backlash: as in
            confocal_tisapph_counts_vs_power.main.
        do_plot, do_save: live figures; save the data and figures.

    Returns the dict that is saved.
    """
    # ------------------------------------------------------------- checks
    wavelengths = _as_array(wavelengths_nm, "wavelengths_nm")
    targets = _as_array(target_powers_w, "target_powers_w")
    if not np.all(targets > 0):
        raise ValueError("target_powers_w must all be above 0, in W")
    num_reps = int(num_reps)
    num_runs = int(num_runs)
    if num_reps < 1 or num_runs < 1:
        raise ValueError("num_reps and num_runs must be at least 1")
    uwave_ind = int(uwave_ind)
    pol_laser = str(pol_laser)
    readout_laser = str(readout_laser)
    if TISAPPH not in (pol_laser, readout_laser):
        raise ValueError(
            f"Neither pol_laser ({pol_laser}) nor readout_laser ({readout_laser}) "
            f"is the Ti:Sapph ({TISAPPH}), so its wavelength and power don't "
            "enter the measurement. Use confocal_tisapph_pol_readout_scan.")
    if backlash not in ("software", "kinesis", "off"):
        raise ValueError('backlash must be "software", "kinesis" or "off"')
    if aom_channels is None:
        raise ValueError("aom_channels is required: the photodiode sits after "
                         "the AOM, so the AOM is held open for every lock")
    aom = np.atleast_1d(aom_channels).astype(int).tolist()
    warmup_s = float(aom_warmup_s)
    settle_s = float(settle_s)

    config = common.get_config_dict()
    pol_source = "scanned"
    if pol_durations_ns is None:
        pol_durations_ns = [prs._duration_from_nv_sig(nv_sig, VirtualLaserKey.SPIN_POL)]
        pol_source = "fixed, from nv_sig / config"
    readout_source = "scanned"
    if readout_durations_ns is None:
        readout_durations_ns = [prs._duration_from_nv_sig(nv_sig, VirtualLaserKey.SPIN_READOUT)]
        readout_source = "fixed, from nv_sig / config"
    pol_list = prs._clean_durations(pol_durations_ns, "pol_durations_ns", allow_zero=True)
    readout_list = prs._clean_durations(readout_durations_ns, "readout_durations_ns",
                                        allow_zero=False)
    n_pol, n_ro = len(pol_list), len(readout_list)
    grid = [(i, j) for i in range(n_pol) for j in range(n_ro)]

    mw = prs._get_mw_params(uwave_ind, uwave_freq_ghz, pi_pulse_ns, uwave_power_dbm)
    timing = prs._get_timing(config, mw["sig_gen_name"], pol_laser, readout_laser)
    tau_ns = mw["pi_pulse_ns"]
    # Mirror of the sequence's period (checked against the pulser on step 1)
    shot_ns = (pol_list[:, None] + TRANSIENT_NS + tau_ns + TRANSIENT_NS
               + readout_list[None, :] + timing["meas_buffer_ns"])
    period_ns = timing["front_buffer_ns"] + 2 * shot_ns
    duty = _tisapph_duty(pol_list, readout_list, period_ns, pol_laser, readout_laser)

    # The photodiode calibration: raises now if a wavelength is outside it,
    # and stops now if a target would saturate the photodiode.
    if str(pd_calibration).startswith("PUT THE"):
        raise ValueError("No photodiode calibration: pass pd_calibration (or set "
                         "PD_CAL_FILE in confocal_tisapph_counts_vs_power).")
    cal = pdm.PDCalibration.load(pd_calibration)
    ks, k_notes = [], []
    for wavelength in wavelengths:
        k, note = cal.k_at(wavelength)
        ks.append(float(k))
        k_notes.append(note)
    cvp._check_levels(wavelengths, ks, k_notes, targets, dark_v=0.0,
                      margin_v=0.01, verbose=True)

    n_blocks = int(wavelengths.size * targets.size)
    run_s = (float(period_ns.sum()) * num_reps * 1e-9 + n_pol * n_ro * LOAD_OVERHEAD_S
             + (LOCK_S if relock_every_run else 0.0))
    block_s = LOCK_S + num_runs * run_s
    total_s = warmup_s + 60 + wavelengths.size * (settle_s + 10) + n_blocks * block_s

    src = mw["sources"]
    print("=" * 78)
    print("Pol x readout spin-contrast scan at each Ti:Sapph wavelength x power")
    print("=" * 78)
    print("wavelengths : " + ", ".join(f"{w:g}" for w in wavelengths) + " nm")
    print("powers      : " + ", ".join(hwp._fmt_w(p) for p in targets)
          + " (CW, toward the dichroic)")
    print(f"MW          : uwave_ind {uwave_ind} ({mw['sig_gen_name']}), "
          f"{mw['freq_ghz']:.6f} GHz [{src['freq']}], {mw['uwave_power_dbm']} dBm "
          f"[{src['power']}], pi pulse {tau_ns} ns [{src['pi_pulse']}]")
    print(f"lasers      : pol {pol_laser}, readout {readout_laser}")
    print(f"pol (ns)    : {pol_list.tolist()}  [{pol_source}]")
    print(f"readout (ns): {readout_list.tolist()}  [{readout_source}]")
    print(f"Ti:Sapph duty cycle over the grid: {100 * duty.min():.2g}-{100 * duty.max():.2g} %")
    print(f"grid {n_pol} x {n_ro}, {num_runs} runs x {num_reps} reps per block, "
          f"{n_blocks} blocks")
    print(f"lock        : tolerance {100 * tolerance:.3g} %, "
          + ("again before every run" if relock_every_run else "once per block")
          + (", skip unreachable targets" if skip_unreachable else ""))
    print(f"time        : about {block_s / 60:.0f} min per block, "
          f"{total_s / 3600:.1f} h in all")
    print("=" * 78)

    # ---------------------------------------------------------- hardware
    tb.reset_cfm()  # AOM closed for the dark level, MW off
    if do_plot:
        kpl.init_kplotlib()
    tisapph = tb.get_server_tisapph()
    pulsegen_server = tb.get_server_pulse_streamer()
    counter_server = tb.get_server_counter()
    sig_gen = tb.get_server_sig_gen(uwave_ind)
    cxn = labrad.connect()

    timestamp = dm.get_time_stamp()
    nv_name = getattr(nv_sig, "name", "nv")
    out_path = dm.get_file_path(__file__, timestamp, nv_name)
    if do_save:
        print(f"saving to {out_path}")
    else:
        print("*** do_save=False -- NOTHING WILL BE WRITTEN TO DISK ***")

    scan = {
        "timestamp": timestamp,
        "nv_sig": nv_sig,
        "routine": ROUTINE,
        "seq_file": SEQ_FILE,
        "counts_shape": "(num_runs, n_pol, n_readout), per block",
        "wavelengths_nm": wavelengths.tolist(),
        "target_powers_w": targets.tolist(),
        "blocks_planned": n_blocks,
        "pol_durations_ns": pol_list.tolist(),
        "readout_durations_ns": readout_list.tolist(),
        "pol_source": pol_source,
        "readout_source": readout_source,
        "num_reps": num_reps,
        "num_runs": num_runs,
        "uwave_ind": uwave_ind,
        "sig_gen_name": mw["sig_gen_name"],
        "uwave_freq_ghz": mw["freq_ghz"],
        "uwave_power_dbm": mw["uwave_power_dbm"],
        "pi_pulse_ns": tau_ns,
        "pi_pulse_ns_requested": mw["pi_pulse_ns_requested"],
        "mw_param_sources": mw["sources"],
        "pol_laser": pol_laser,
        "readout_laser": readout_laser,
        "laser_delays_ns": timing["laser_delays_ns"],
        "uwave_delay_ns": timing["uwave_delay_ns"],
        "front_buffer_ns": timing["front_buffer_ns"],
        "meas_buffer_ns": timing["meas_buffer_ns"],
        "transient_ns": TRANSIENT_NS,
        "period_ns": period_ns.tolist(),
        "tisapph_duty": duty.tolist(),
        "shuffle_steps": bool(shuffle_steps),
        "optimize_between_runs": bool(optimize_between_runs),
        "relock_every_run": bool(relock_every_run),
        "skip_unreachable": bool(skip_unreachable),
        "monitor_pd": bool(monitor_pd),
        "power_definition": ("CW power transmitted by the pickoff toward the "
                             "dichroic, from the photodiode, AOM held open"),
    }
    lock_settings = {
        "tolerance": float(tolerance),
        "aom_channels": aom,
        "aom_warmup_s": warmup_s,
        "settle_s": settle_s,
        "min_power_w": float(min_power_w),
        "motor": hwp.MOTOR,
        "power_monitor": f"PDA8A2 photodiode, {pdm.DAQ_SERVER} monitor",
        "backlash": backlash,
        "backlash_used": backlash,
        "approach_overshoot_deg": 0.0,
    }
    record = {"calibrations": [], "warmup": None, "blocks": []}
    pd_record = {
        "calibration": cal.record(),
        "k_v_per_w": ks,
        "k_notes": k_notes,
        "dark_start_v": None,
        "dark_start_std_v": None,
        "dark_end_v": None,
        "dark_end_std_v": None,
        "backlash_saved_deg": None,
    }

    rng = np.random.default_rng()
    t_run = time.perf_counter()
    period_checked = False
    acquisition_error = None
    stopped = False
    pd = motor = lock = None
    live = summary = None
    backlash_saved = None

    def _save(fig=None):
        if not do_save:
            return
        try:
            raw = _package(scan, record, pd_record, lock_settings,
                           time.perf_counter() - t_run, acquisition_error)
            dm.save_raw_data(raw, out_path)
            if fig is not None:
                dm.save_figure(fig, out_path)
        except Exception:
            print("  [save] failed -- continuing")
            print(traceback.format_exc())

    def _block_label(block):
        return (f"{block['wavelength_nm']:g} nm, {hwp._fmt_w(block['target_power_w'])} "
                f"target (block {block['block_index'] + 1}/{n_blocks})")

    def _acquire_block(block):
        """num_runs passes over the grid at this block's power. Returns True
        if the safe-stop key ended it."""
        nonlocal period_checked
        target = block["target_power_w"]
        for run_ind in range(num_runs):
            if tb.safe_stop():
                return True
            print(f"\n  --- run {run_ind + 1}/{num_runs} --- {time.strftime('%H:%M:%S')}")
            if optimize_between_runs:
                targeting.compensate_for_drift(nv_sig)

            if run_ind == 0 or relock_every_run:
                result = _lock(lock, pulsegen_server, aom, target)
                print(f"  lock {result['status']} after {result['moves']} moves: plate at "
                      f"{result['angle_deg']:.2f} deg, {hwp._fmt_w(result['power_w'])}")
                if run_ind == 0:
                    block["lock"] = result
                    if result["status"] in UNREACHABLE and skip_unreachable:
                        block["skipped"] = (
                            f"lock {result['status']}: the target is out of the plate's "
                            f"reach here ({hwp._fmt_w(result['power_w'])} reached)")
                        print(f"  SKIPPED -- {block['skipped']}")
                        return False
                elif result["status"] in UNREACHABLE:
                    print("  [warning] the lock couldn't reach the target; this run "
                          "is at the power above")
                block["relocks"].append(_lock_brief(result))
            else:
                block["relocks"].append(None)
            _update_power_stats(block)

            pd.ensure_capacity()  # between measurements only: it can restart the monitor
            prs._mw_on(sig_gen, mw)  # drift compensation resets the sig gen
            if shuffle_steps:
                order = [grid[k] for k in rng.permutation(len(grid))]
            else:
                order = list(grid)
            block["step_orders"].append([[int(i), int(j)] for i, j in order])

            counter_server.start_tag_stream()
            try:
                for step_ind, (i, j) in enumerate(order):
                    if tb.safe_stop():
                        break
                    pol_ns, ro_ns = int(pol_list[i]), int(readout_list[j])
                    seq_args = [tau_ns, pol_ns, ro_ns, uwave_ind, pol_laser, readout_laser]
                    step_t0 = time.perf_counter()
                    ret_vals = pulsegen_server.stream_load(SEQ_FILE, tb.encode_seq_args(seq_args))
                    if not period_checked:
                        loaded = int(ret_vals[0]) if hasattr(ret_vals, "__len__") else int(ret_vals)
                        expected = int(period_ns[i, j])
                        flag = "OK" if loaded == expected else "MISMATCH - check delays/buffers!"
                        print(f"  sequence period: {loaded} ns (expected {expected} ns) {flag}")
                        period_checked = True
                    counter_server.clear_buffer()
                    # The reading in progress started before the stream: skip it
                    first = pd.mark() + 1 if monitor_pd else None
                    t_stream = time.perf_counter()
                    pulsegen_server.stream_start(num_reps)
                    new_counts = counter_server.read_counter_summed(num_reps)  # [ref, sig]
                    wall = time.perf_counter() - step_t0
                    ref_val, sig_val = int(new_counts[0]), int(new_counts[1])
                    block["ref_counts"][run_ind, i, j] = ref_val
                    block["sig_counts"][run_ind, i, j] = sig_val
                    block["step_wall_times_s"][run_ind, i, j] = wall
                    pd_txt = ""
                    if monitor_pd:
                        p_mean, n_read = _pd_window(
                            pd, first, t_stream, num_reps * float(period_ns[i, j]) * 1e-9)
                        block["pd_mean_w"][run_ind, i, j] = p_mean
                        block["pd_num_readings"][run_ind, i, j] = n_read
                        if n_read:
                            pd_txt = f" | PD mean {hwp._fmt_w(p_mean)}"
                    c_val = 100 * (1 - sig_val / ref_val) if ref_val > 0 else float("nan")
                    print(f"  [{step_ind + 1:>3}/{len(order)}] pol {pol_ns:>7} ns  ro {ro_ns:>6} ns | "
                          f"ref {ref_val:>7}  sig {sig_val:>7}  C {c_val:6.2f} % | "
                          f"{wall:.2f} s{pd_txt}", flush=True)
            finally:
                try:
                    counter_server.stop_tag_stream()
                except Exception:
                    pass
                # Hold the AOM open between runs, so it stays warm for the next lock
                pulsegen_server.constant(aom, [], [])

            block["num_runs_completed"] = int(
                np.any(np.isfinite(block["ref_counts"]), axis=(1, 2)).sum())
            if live is not None:
                proc_live = prs.process_grid(
                    block["sig_counts"][: run_ind + 1], block["ref_counts"][: run_ind + 1],
                    num_reps, readout_list, period_ns)
                live.refresh(proc_live, status=f"{_block_label(block)}: after "
                                               f"{run_ind + 1}/{num_runs} runs")
            _save()
            if tb.safe_stop():
                return True
        return False

    def _finish_block(block, t_block):
        """CW power check, the block's results, its figure, MW off, save."""
        if block["skipped"] is None and block["num_runs_completed"] > 0:
            try:
                pulsegen_server.constant(aom, [], [])
                block["power_end_w"] = float(pd.get_power())
            except Exception:
                print("  (could not read the CW power after the block)")
                print(traceback.format_exc())
            results, proc = _block_results(block, num_reps, pol_list, readout_list,
                                           period_ns, duty)
            block["results"] = results
            block["complete"] = block["num_runs_completed"] == num_runs
            print(f"\n  ===== block {block['block_index'] + 1}/{n_blocks} summary: "
                  f"{_block_label(block)}, locked "
                  f"{hwp._fmt_w(_block_power_w(block))}, end "
                  + (hwp._fmt_w(block["power_end_w"]) if block["power_end_w"] is not None else "--")
                  + " =====")
            prs._print_summary(proc, pol_list, readout_list)
            if live is not None:
                num_done = block["num_runs_completed"]
                live.refresh(proc, status=f"{_block_label(block)}: "
                                          f"{prs._final_status(num_done, num_runs, num_reps)}")
                if do_save:
                    try:
                        fig_path = dm.get_file_path(
                            __file__, dm.get_time_stamp(), _block_name(nv_name, block),
                            subfolder=f"blocks/{timestamp}-{nv_name}")
                        dm.save_figure(live.fig, fig_path)
                    except Exception:
                        print("  (block figure not saved)")
                        print(traceback.format_exc())
            if summary is not None:
                summary.refresh(record["blocks"], f"{nv_name}  |  {timestamp}")
        try:
            sig_gen.uwave_off()
        except Exception:
            pass
        block["elapsed_s"] = time.perf_counter() - t_block
        _save()

    tb.init_safe_stop()
    try:
        motor = getattr(cxn, hwp.MOTOR)
        pd = pdm.PDPowerMeter(getattr(cxn, pdm.DAQ_SERVER), cal, nplc=pd_nplc,
                              vrange=pd_vrange, average_count=pd_readings)
        pd.start()

        # 0. The photodiode's dark level, AOM closed
        time.sleep(cvp.DARK_SETTLE_S)
        dark, dark_std = pd.measure_dark(cvp.DARK_S)
        pd_record["dark_start_v"], pd_record["dark_start_std_v"] = dark, dark_std
        print(f"\nphotodiode dark level {dark * 1e3:.3f} mV (+/- {dark_std * 1e6:.0f} uV), "
              f"{pd.rate():.0f} readings/s")
        if abs(dark) > cvp.DARK_MAX_V:
            print(f"  [warning] more than the PDA8A2's offset should be "
                  f"({cvp.DARK_MAX_V * 1e3:g} mV): is light reaching the photodiode "
                  "with the AOM closed?")
        cvp._check_levels(wavelengths, ks, k_notes, targets, dark_v=dark,
                          margin_v=0.0, verbose=False)

        # The gears' lash, as in counts_vs_power: Kinesis's correction off and
        # every move arriving from above, unless asked otherwise
        if backlash in ("software", "off"):
            if hasattr(motor, "set_backlash"):
                backlash_saved = float(motor.get_backlash())
                pd_record["backlash_saved_deg"] = backlash_saved
                motor.set_backlash(0.0)
            else:
                print("  [note] the motor server has no set_backlash, so Kinesis's "
                      "backlash correction stays on")
                backlash = "kinesis"
        overshoot = cvp.APPROACH_OVERSHOOT_DEG if backlash == "software" else 0.0
        lock_settings["backlash_used"] = backlash
        lock_settings["approach_overshoot_deg"] = overshoot

        lock = cvp.PdHwpPowerLock(pd, motor, tolerance, 1)
        lock.overshoot_deg = overshoot
        if do_plot:
            live = prs._ScanFigure(pol_list, readout_list, "")
            summary = _SummaryFigure(wavelengths)

        # Before the sweep, at the LAST wavelength: AOM on and warm, then the
        # plate calibration turn
        cal_nm = float(wavelengths[-1])
        print(f"\n----- {cal_nm:g} nm: AOM warm-up and plate calibration -----")
        tisapph.set_wavelength_nm(cal_nm)
        pd.set_wavelength(cal_nm)
        time.sleep(settle_s)
        pulsegen_server.constant(aom, [], [])
        if warmup_s > 0:
            print(f"warming the AOM up: {warmup_s:g} s with it open")
            record["warmup"], stopped = cvp._watch_power(pd, warmup_s, None)
        if not stopped:
            print("calibrating the plate...")
            fit = lock.calibrate(min_power_w)
            record["calibrations"].append(
                {"wavelength_nm": cal_nm, "pd_k_v_per_w": float(pd.k), **fit})
            cvp._warn_unreachable(targets, fit)
            _save()

        for w_ind, (wavelength, k, k_note) in enumerate(zip(wavelengths, ks, k_notes)):
            if stopped:
                break
            # 1. Plate to its minimum before tuning away, then the wavelength
            pulsegen_server.constant(aom, [], [])
            lock.set_power(0.0)
            print(f"\n=============== {wavelength:g} nm ===============")
            tisapph.set_wavelength_nm(float(wavelength))
            pd.set_wavelength(float(wavelength))
            time.sleep(settle_s)
            wavelength_read = _read_wavelength(tisapph)

            # 2. The plate's curve here, from its minimum and a small step up
            low = (lock._u(lock.angle), lock._read())
            lock._move(lock._angle(cvp.FIRST_STEP_U))
            step = (lock._u(lock.angle), lock._read())
            line = hwp._line_through(low, step)
            if line is not None:
                lock.shape = line
            print(f"  plate at its minimum: {hwp._fmt_w(low[1])}, a step up: "
                  f"{hwp._fmt_w(step[1])}" + ("" if line else " (no rise: last curve kept)"))

            # 3. Each power: one block
            for p_ind, target in enumerate(targets):
                if stopped or tb.safe_stop():
                    stopped = True
                    break
                block = _new_block(len(record["blocks"]), w_ind, p_ind, wavelength,
                                   wavelength_read, target, k, k_note, num_runs, n_pol, n_ro)
                record["blocks"].append(block)
                t_block = time.perf_counter()
                block["start_s"] = t_block - t_run
                print(f"\n----- block {block['block_index'] + 1}/{n_blocks}: "
                      f"{wavelength:g} nm, target {hwp._fmt_w(target)} -----")
                if live is not None:
                    shown_nm = wavelength_read if wavelength_read is not None else float(wavelength)
                    live.suptitle = (prs._figure_title(nv_name, pol_laser, readout_laser, shown_nm,
                                                       mw["freq_ghz"], tau_ns, mw["uwave_power_dbm"])
                                     + f"  |  Ti:Sapph {hwp._fmt_w(target)} target")
                stopped = _acquire_block(block)
                _finish_block(block, t_block)
        if stopped:
            print("\n[STOPPED] safe stop")

    except KeyboardInterrupt:
        print("\ninterrupted -- saving what we have")
    except Exception as exc:
        # e.g. a LabRAD / hardware error: save what was measured, re-raise at the end
        acquisition_error = exc
        print(f"\n!!! Scan stopped by {type(exc).__name__}: {exc}")
        print(traceback.format_exc())
        print("    Saving the data collected so far.")
    finally:
        try:
            pulsegen_server.reset()  # closes the AOM, stops the sequence
        except Exception:
            print(traceback.format_exc())
        if pd is not None and pd.running:
            try:
                time.sleep(cvp.DARK_SETTLE_S)
                pd_record["dark_end_v"], pd_record["dark_end_std_v"] = pd.measure_dark(cvp.DARK_S)
            except Exception:
                print(traceback.format_exc())
            try:
                pd_record["meter"] = pd.settings()
                pd.stop()
            except Exception:
                print(traceback.format_exc())
        if backlash_saved is not None:
            try:
                motor.set_backlash(backlash_saved)
            except Exception:
                print(traceback.format_exc())
        try:
            tb.reset_cfm()  # MW off, counter stopped
        except Exception:
            print(traceback.format_exc())
        tb.reset_safe_stop()
        try:
            cxn.disconnect()
        except Exception:
            pass
        raw = _package(scan, record, pd_record, lock_settings,
                       time.perf_counter() - t_run, acquisition_error)
        if record["blocks"]:
            _print_scan_table(raw["blocks"])
        cvp._report_dark(pd_record)
        if do_save and (record["blocks"] or record["calibrations"]):
            _save(summary.fig if summary is not None else None)
            print(f"Saved {raw['blocks_completed']}/{n_blocks} complete blocks to {out_path}")

    if acquisition_error is not None:
        raise acquisition_error
    return raw


# endregion
# region Replot


def block_raw_data(raw_data, block_index):
    """One block of a saved scan as a confocal_tisapph_pol_readout_scan raw
    dict, so that module's replot(), combine_raw_data() and replot_combined()
    work on it. Its timestamp gets "-blockNNN" added, so blocks of the same
    scan count as different scans when combined."""
    raw = prs._load_raw_data(raw_data)
    block = raw["blocks"][int(block_index)]
    keys = ("nv_sig", "seq_file", "pol_durations_ns", "readout_durations_ns",
            "pol_source", "readout_source", "num_reps", "num_runs", "uwave_ind",
            "sig_gen_name", "uwave_freq_ghz", "uwave_power_dbm", "pi_pulse_ns",
            "pi_pulse_ns_requested", "mw_param_sources", "pol_laser", "readout_laser",
            "laser_delays_ns", "uwave_delay_ns", "front_buffer_ns", "meas_buffer_ns",
            "transient_ns", "period_ns", "shuffle_steps")
    out = {key: raw.get(key) for key in keys}
    wavelength = block.get("tisapph_wavelength_read_nm")
    if wavelength is None:
        wavelength = block["wavelength_nm"]
    out.update({
        "timestamp": f"{raw['timestamp']}-block{int(block_index):03d}",
        "routine": "confocal_tisapph_pol_readout_scan",
        "counts_shape": "(num_runs, n_pol, n_readout)",
        "num_runs_completed": block.get("num_runs_completed"),
        "tisapph_wavelength_nm": wavelength,
        "tisapph_power_w": block.get("power_w"),
        "tisapph_target_power_w": block.get("target_power_w"),
        "ref_counts": block["ref_counts"],
        "sig_counts": block["sig_counts"],
        "step_wall_times_s": block["step_wall_times_s"],
        "step_orders": block["step_orders"],
        "elapsed_s": block.get("elapsed_s"),
        "acquisition_error": None,
        "from_wavelength_power_scan": {"timestamp": raw["timestamp"],
                                       "block_index": int(block_index)},
    })
    return out


def replot_block(raw_data, block_index, save_png=None):
    """Redraw one block with the pol/readout scan's replot() (same summary
    and figure as at the end of that scan). Returns (proc, fig)."""
    return prs.replot(block_raw_data(raw_data, block_index), save_png=save_png)


def replot_summary(raw_data, save_png=None):
    """Recompute every block from its counts, print the table and draw the
    summary figure. raw_data: the saved .txt (with or without .txt) or the
    dict. Returns the figure."""
    raw = prs._load_raw_data(raw_data)
    pol_list = np.asarray(raw["pol_durations_ns"], dtype=int)
    readout_list = np.asarray(raw["readout_durations_ns"], dtype=int)
    period_ns = np.asarray(raw["period_ns"], dtype=float)
    duty = np.asarray(raw["tisapph_duty"], dtype=float)
    blocks = []
    for saved in raw["blocks"]:
        block = dict(saved)
        for key in BLOCK_ARRAYS:
            block[key] = np.asarray(saved[key], dtype=float)
        if block.get("skipped") is None and np.any(np.isfinite(block["ref_counts"])):
            block["results"], _ = _block_results(block, int(raw["num_reps"]), pol_list,
                                                 readout_list, period_ns, duty)
        blocks.append(block)
    _print_scan_table(blocks)
    fig_obj = _SummaryFigure(raw["wavelengths_nm"])
    fig_obj.update(blocks, f"{prs._nv_name(raw)}  |  {raw.get('timestamp')}")
    if save_png is not None:
        fig_obj.fig.savefig(str(save_png))
        print(f"Figure saved to {save_png}")
    return fig_obj.fig


# endregion


if __name__ == "__main__":
    kpl.init_kplotlib()
    # file = r"G:\nvdata\pc_cryo\branch_master\confocal_tisapph_pol_readout_wavelength_power_scan\2026_12\<file>.txt"
    # replot_summary(file)
    # replot_block(file, 0)
    # kpl.show(block=True)
