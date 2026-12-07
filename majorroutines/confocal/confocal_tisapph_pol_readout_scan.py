# -*- coding: utf-8 -*-
"""
Spin contrast vs (polarization duration x readout duration) at a FIXED pi pulse.

Default: the Ti:Sapph does both the polarization (initialization) and the
readout; the green stays off. Microwave frequency, power and pi pulse come
from config["Microwaves"]["VirtualSigGens"][uwave_ind] unless overridden.

For every pair (pol_ns, readout_ns) in pol_durations_ns x readout_durations_ns
the sequence tisapph_pol_readout.py is loaded and run num_reps times. Each
repetition has two gated readouts, same convention as confocal_rabi.py:

    gate 0 = reference : pol -> 200 ns -> (no MW)       -> 200 ns -> readout   (ms = 0)
    gate 1 = signal    : pol -> 200 ns -> (MW pi pulse) -> 200 ns -> readout   (ms = +/-1)

The 200 ns dark gaps are fixed (TRANSIENT_NS), same as rabi.py.

Where the pol / readout durations come from:
    In do_rabi, tau is the scanned variable (built from min_tau, max_tau,
    num_steps) and pol / readout are single fixed values read from
    nv_sig.pulse_durations (your control panel). Here it is the other way
    around: tau is fixed (the pi pulse from config) and pol / readout are
    the scanned variables, so they are given as lists. Pass None for a list
    and that axis is not scanned: it uses the single value from
    nv_sig.pulse_durations (falling back to config), the same lookup
    confocal_rabi uses. Both None = one point at your control-panel values.

For every grid point the routine computes:

    contrast         C = 1 - sig / ref   (counts summed over all runs)
    SNR per sqrt(s)  = SNR reached after 1 s of averaging. With D = ref - sig
                       counts of one run at one grid point (num_reps reps,
                       taking T = num_reps * period):
                           SNR per sqrt(s) = [mean(D) / std(D)] / sqrt(T)
                       mean and std over runs, so it is measured from the
                       data (shot noise + laser noise + drift ...) and fairly
                       compares settings that take different times.
                       Needs >= 3 runs; with fewer, the shot-noise estimate
                       std(D) = sqrt(mean(ref + sig)) is used instead.
    noise / shot noise = std(D) / sqrt(mean(ref + sig)); 1 = shot-noise limited

Why the SNR too: the contrast alone always favours the SHORTEST readout,
because the spin-dependent part of the fluorescence only lasts a few hundred
ns; after that both spin states glow the same and the extra photons dilute
C. But a very short readout collects almost no photons, and a long pol pulse
costs time. SNR per sqrt(s) accounts for contrast, photons, noise and time,
so use it to choose settings and the contrast map to see the physics.

Loop structure (same as confocal_rabi.py):
    for each run:
        optional drift compensation
        for each (pol, readout) pair, in shuffled order:
            stream_load -> clear_buffer -> stream_start(num_reps)
            -> read_counter_summed -> [ref_total, sig_total]
        update live plot

Data: ref_counts / sig_counts have shape (num_runs, n_pol, n_readout) and hold
the total counts summed over num_reps for each run and grid point.

Saving (same scheme as confocal_resonance_singlet_scan.py):
    after every run : per_run/{start timestamp}-{nv name}/{time}-{nv name}-run001, -run002, ...
                      each a self-contained snapshot of all runs so far
                      (runs not measured yet are NaN); a failed save only
                      prints a warning and the scan continues
    at the end      : the main file + figure, also written if the scan is
                      stopped or a hardware error interrupts it
Any of these files can be redrawn with replot(), and two or more scans can
be merged with combine_raw_data() or merged + redrawn with replot_combined().

Created on November 3rd, 2026 (adapted from confocal_rabi.py)
"""

import copy
import json
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullFormatter

import majorroutines.targeting as targeting
from utils import common
from utils import data_manager as dm
from utils import kplotlib as kpl
from utils import tool_belt as tb
from utils.constants import VirtualLaserKey

SEQ_FILE = "tisapph_pol_readout.py"
TISAPPH = "laser_TISAPPH"
# Fixed dark gap before and after the MW pulse. This mirrors TRANSIENT_NS in
# tisapph_pol_readout.py (which is what the pulser actually uses); it is only
# needed here for the time estimate, and the loaded period is checked against
# it on the first step.
TRANSIENT_NS = 200

# Font sizes for the summary figure. Set explicitly so the 2x2 layout fits
# whatever global font size kplotlib uses (its default is too big for it).
FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND, FS_CELL = 11, 10, 9, 8, 8
# Numbers inside heatmap cells shrink with the cell size (up to FS_CELL); below
# this size they would be unreadable, so they are left out.
MIN_FS_CELL = 4.5

# region Setup helpers


def _tick_ns(ns):
    """Axis tick / table header: the number exactly as entered in the list (ns)."""
    return f"{int(round(float(ns)))}"


def _fmt_ns(ns):
    """Text label, always in ns, e.g. '1300 ns'."""
    return f"{_tick_ns(ns)} ns"


def _clean_durations(values, name, allow_zero):
    """Round to integer ns, sort, and drop duplicates."""
    arr = np.unique(np.rint(np.asarray(values, dtype=float).ravel()).astype(int))
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if np.any(arr < 0) or (not allow_zero and np.any(arr == 0)):
        rule = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"All {name} must be {rule} ns, got {arr.tolist()}")
    return arr


def _duration_from_nv_sig(nv_sig, vkey):
    """Same lookup as confocal_rabi: nv_sig.pulse_durations (control panel)
    first, then the duration in config VirtualLasers."""
    durations = getattr(nv_sig, "pulse_durations", None) or {}
    default = tb.get_virtual_laser_dict(vkey)["duration"]
    return int(durations.get(vkey, default))


def _get_mw_params(uwave_ind, uwave_freq_ghz, pi_pulse_ns, uwave_power_dbm):
    """Microwave settings: config values unless an override is given."""
    vsg = tb.get_virtual_sig_gen_dict(int(uwave_ind))

    def pick(override, key):
        if override is None:
            return vsg.get(key), "config"
        return override, "override"

    freq, freq_src = pick(uwave_freq_ghz, "frequency")
    pi_raw, pi_src = pick(pi_pulse_ns, "pi_pulse")
    power, power_src = pick(uwave_power_dbm, "uwave_power")
    if freq is None or pi_raw is None:
        raise ValueError(f"VirtualSigGens[{uwave_ind}] needs 'frequency' and 'pi_pulse'")
    return {
        "sig_gen_name": vsg["physical_name"],
        "freq_ghz": float(freq),
        "pi_pulse_ns": int(round(float(pi_raw))),  # the pulser works in integer ns
        "pi_pulse_ns_requested": float(pi_raw),
        "uwave_power_dbm": None if power is None else float(power),
        "sources": {"freq": freq_src, "pi_pulse": pi_src, "power": power_src},
    }


def _get_timing(config, sig_gen_name, pol_laser, readout_laser):
    """Delays and buffers, read the same way the sequence reads them."""
    lasers = config["Optics"]["PhysicalLasers"]
    wiring = config["Wiring"]["PulseGen"]
    laser_delays = {}
    for name in (pol_laser, readout_laser):
        if name not in lasers:
            raise KeyError(f"'{name}' not in config PhysicalLasers ({list(lasers)})")
        if f"do_{name}_dm" not in wiring:
            raise KeyError(f"'do_{name}_dm' not in config Wiring/PulseGen")
        laser_delays[name] = int(lasers[name]["delay"])
    uwave_delay = int(config["Microwaves"]["PhysicalSigGens"][sig_gen_name]["delay"])
    return {
        "laser_delays_ns": laser_delays,
        "uwave_delay_ns": uwave_delay,
        "front_buffer_ns": max([uwave_delay, *laser_delays.values()]),
        "meas_buffer_ns": int(config["CommonDurations"]["cw_meas_buffer"]),
    }


def _tisapph_wavelength(set_to_nm=None):
    """Optionally set, then read back, the Ti:Sapph wavelength for the record.
    If only reading fails, the scan still runs (wavelength saved as None)."""
    try:
        tisapph = common.labrad_connect().tisapph_m2_solstis
        if set_to_nm is not None:
            print(f"Setting Ti:Sapph wavelength to {set_to_nm:.4f} nm ...")
            tisapph.set_wavelength_nm(float(set_to_nm))
            time.sleep(1.0)
        wavelength = float(tisapph.get_wavelength_nm())
        print(f"Ti:Sapph wavelength: {wavelength:.4f} nm")
        return wavelength
    except Exception as exc:
        if set_to_nm is not None:
            raise  # don't scan at an unknown wavelength if one was requested
        print(f"(Could not read the Ti:Sapph wavelength: {exc})")
        return None


def _mw_on(sig_gen, mw):
    if mw["uwave_power_dbm"] is not None:
        sig_gen.set_amp(mw["uwave_power_dbm"])
    sig_gen.set_freq(mw["freq_ghz"])
    sig_gen.uwave_on()


# endregion
# region Processing


MIN_RUNS_FOR_MEASURED_SNR = 3  # std(D) needs a few runs to mean anything


def process_grid(sig_counts, ref_counts, num_reps, readout_list, period_ns):
    """
    sig_counts, ref_counts : (num_runs, n_pol, n_readout) total counts per run
        and grid point, each summed over num_reps reps (NaN = not measured).
    readout_list : (n_readout,) readout durations in ns
    period_ns    : (n_pol, n_readout) sequence period in ns. One period holds
                   one reference shot and one signal shot.

    Contrast:  C = 1 - sig/ref, from the counts summed over all runs.

    SNR per sqrt(s) = SNR reached after 1 s of averaging. For one run at one
    grid point, D = ref - sig counts, collected in T = num_reps * period:
        measured   : SNR/sqrt(s) = [mean(D) / std(D)] / sqrt(T)
                     mean and std over runs (needs >= 3 runs). Includes every
                     noise source: shot noise, laser power, drift, ...
        shot noise : same with std(D) -> sqrt(mean(ref + sig)), i.e. assuming
                     Poisson counting noise only
    noise_vs_shot_noise = std(D) / sqrt(mean(ref + sig)); 1 = shot-noise limited.
    """
    sig = np.asarray(sig_counts, dtype=float)
    ref = np.asarray(ref_counts, dtype=float)
    valid = np.isfinite(sig) & np.isfinite(ref)
    num_valid_runs = valid.sum(axis=0)
    n = num_valid_runs

    sig_tot = np.where(valid, sig, 0.0).sum(axis=0)
    ref_tot = np.where(valid, ref, 0.0).sum(axis=0)
    shots = n * float(num_reps)
    readout_s = np.asarray(readout_list, dtype=float)[None, :] * 1e-9
    run_time_s = float(num_reps) * np.asarray(period_ns, dtype=float) * 1e-9

    with np.errstate(divide="ignore", invalid="ignore"):
        sig_per_shot = np.where(shots > 0, sig_tot / shots, np.nan)
        ref_per_shot = np.where(shots > 0, ref_tot / shots, np.nan)
        ratio = np.where(ref_tot > 0, sig_tot / ref_tot, np.nan)
        contrast = 1.0 - ratio

        # Shot-noise (Poisson) error of C
        err_poisson = np.abs(ratio) * np.sqrt(1.0 / sig_tot + 1.0 / ref_tot)

        # Run-to-run scatter of C (also catches laser-power / drift noise)
        per_run_c = np.where(valid & (ref > 0), 1.0 - sig / ref, np.nan)
        n_c = np.isfinite(per_run_c).sum(axis=0)
        mean_c = np.nansum(per_run_c, axis=0) / np.maximum(n_c, 1)
        ss = np.nansum((per_run_c - mean_c) ** 2, axis=0)
        err_runs = np.where(
            n_c >= 3, np.sqrt(ss / np.maximum(n_c - 1, 1) / np.maximum(n_c, 1)), np.nan
        )
        # Error bar: whichever is larger (Poisson is the floor)
        contrast_err = np.fmax(err_poisson, err_runs)

        # SNR from the distribution of D = ref - sig over runs
        diff = np.where(valid, ref - sig, np.nan)
        mean_d = np.where(n > 0, np.nansum(diff, axis=0) / np.maximum(n, 1), np.nan)
        ss_d = np.nansum((diff - mean_d) ** 2, axis=0)
        std_d = np.where(
            n >= MIN_RUNS_FOR_MEASURED_SNR, np.sqrt(ss_d / np.maximum(n - 1, 1)), np.nan
        )
        std_d = np.where(std_d > 0, std_d, np.nan)
        shot_std_d = np.sqrt((ref_tot + sig_tot) / np.maximum(n, 1))  # Poisson std of one run's D
        shot_std_d = np.where((n > 0) & (shot_std_d > 0), shot_std_d, np.nan)

        snr_measured = mean_d / std_d / np.sqrt(run_time_s)
        snr_shot_noise = mean_d / shot_std_d / np.sqrt(run_time_s)
        noise_vs_shot_noise = std_d / shot_std_d
        # Kept for the record: shot-noise SNR of one reference + signal shot pair
        snr_per_shot_pair = (ref_per_shot - sig_per_shot) / np.sqrt(ref_per_shot + sig_per_shot)

        ref_kcps = ref_per_shot / readout_s / 1e3
        sig_kcps = sig_per_shot / readout_s / 1e3

        # Run-to-run standard error of photons per shot (>= 3 runs), used for
        # the error bars of the per-stretch count rate
        def _run_ste(counts):
            x = np.where(valid, counts / float(num_reps), np.nan)
            m = np.isfinite(x).sum(axis=0)
            mean = np.nansum(x, axis=0) / np.maximum(m, 1)
            ss_x = np.nansum((x - mean) ** 2, axis=0)
            return np.where(m >= 3, np.sqrt(ss_x / np.maximum(m - 1, 1) / np.maximum(m, 1)), np.nan)

        ref_per_shot_ste = _run_ste(ref)
        sig_per_shot_ste = _run_ste(sig)

    # Show the measured SNR when every measured cell has enough runs;
    # otherwise the shot-noise estimate (so a map is never a mix of both)
    has_data = n > 0
    measured_ok = bool(np.any(has_data)) and bool(
        np.all(n[has_data] >= MIN_RUNS_FOR_MEASURED_SNR)
    )
    snr_per_sqrt_s = snr_measured if measured_ok else snr_shot_noise

    def best(map2d):
        if not np.any(np.isfinite(map2d)):
            return None
        i, j = np.unravel_index(np.nanargmax(map2d), map2d.shape)
        return (int(i), int(j))

    return {
        "contrast": contrast,
        "contrast_err": contrast_err,
        "contrast_err_poisson": err_poisson,
        "contrast_err_runs": err_runs,
        "norm": ratio,
        "ref_per_shot": ref_per_shot,
        "sig_per_shot": sig_per_shot,
        "ref_kcps": ref_kcps,
        "sig_kcps": sig_kcps,
        "snr_per_sqrt_s": snr_per_sqrt_s,
        "snr_source": "measured" if measured_ok else "shot-noise estimate",
        "snr_per_sqrt_s_measured": snr_measured,
        "snr_per_sqrt_s_shot_noise": snr_shot_noise,
        "noise_vs_shot_noise": noise_vs_shot_noise,
        "snr_per_shot_pair_shot_noise": snr_per_shot_pair,
        "num_valid_runs": num_valid_runs,
        "shots": shots,
        "ref_per_shot_ste": ref_per_shot_ste,
        "sig_per_shot_ste": sig_per_shot_ste,
        "best_contrast_ind": best(contrast),
        "best_snr_ind": best(snr_per_sqrt_s),
        "best_snr_shot_noise_ind": best(snr_shot_noise),
    }


def _grid_table(data, pol_list, readout_list, fmt, title):
    col_w = max(9, max(len(_tick_ns(v)) for v in readout_list) + 2)
    lines = [
        f"{title}   (rows: pol in ns, columns: readout in ns)",
        "  pol \\ readout".ljust(16) + "".join(_tick_ns(v).rjust(col_w) for v in readout_list),
    ]
    for i, pol in enumerate(pol_list):
        cells = "".join(
            (fmt.format(x) if np.isfinite(x) else "--").rjust(col_w) for x in data[i]
        )
        lines.append(f"  {_tick_ns(pol):>12}  " + cells)
    return "\n".join(lines)


def _edge_hint(ind, n_pol, n_ro):
    """Warn when the optimum sits on the edge of the scanned grid."""
    i, j = ind
    hints = []
    if j == 0 and n_ro > 1:
        hints.append("shortest readout scanned")
    if j == n_ro - 1 and n_ro > 1:
        hints.append("longest readout scanned")
    if i == n_pol - 1 and n_pol > 1:
        hints.append("longest pol scanned")
    if i == 0 and n_pol > 1:
        hints.append("shortest pol scanned")
    if not hints:
        return ""
    return f"   <- at the {', '.join(hints)}; the true optimum may lie outside the grid"


def _print_summary(proc, pol_list, readout_list):
    n_pol, n_ro = len(pol_list), len(readout_list)
    measured = proc["snr_source"] == "measured"
    print()
    print(_grid_table(100 * proc["contrast"], pol_list, readout_list, "{:.1f}", "Contrast (%)"))
    print()
    if measured:
        print(_grid_table(proc["snr_per_sqrt_s"], pol_list, readout_list, "{:.2f}",
                          "SNR per sqrt(s), measured: mean(ref-sig)/std(ref-sig) over runs"))
        print()
        print(_grid_table(proc["noise_vs_shot_noise"], pol_list, readout_list, "{:.2f}",
                          "Measured noise / shot noise (1.00 = shot-noise limited)"))
    else:
        print(_grid_table(proc["snr_per_sqrt_s"], pol_list, readout_list, "{:.2f}",
                          f"SNR per sqrt(s), shot-noise estimate (measured SNR needs >= "
                          f"{MIN_RUNS_FOR_MEASURED_SNR} runs)"))
    print()
    print(_grid_table(proc["ref_per_shot"], pol_list, readout_list, "{:.4f}", "Reference photons per shot"))
    print()

    rows = [("Best contrast        ", "best_contrast_ind"),
            (f"Best SNR/sqrt(s) ({'measured' if measured else 'shot noise'})", "best_snr_ind")]
    if measured:
        rows.append(("Best SNR/sqrt(s) if shot-noise limited", "best_snr_shot_noise_ind"))
    for label, key in rows:
        ind = proc[key]
        if ind is None:
            print(f"{label}: no data")
            continue
        i, j = ind
        c, e = 100 * proc["contrast"][i, j], 100 * proc["contrast_err"][i, j]
        snr_key = "snr_per_sqrt_s_shot_noise" if key == "best_snr_shot_noise_ind" else "snr_per_sqrt_s"
        print(
            f"{label}: pol = {_fmt_ns(pol_list[i])}, readout = {_fmt_ns(readout_list[j])}"
            f"  (C = {c:.1f} ± {e:.1f} %, SNR/sqrt(s) = {proc[snr_key][i, j]:.2f})"
            + _edge_hint(ind, n_pol, n_ro)
        )
    if measured:
        n = proc["num_valid_runs"]
        n_min = int(n[n > 0].min())
        rel_unc = 1 / np.sqrt(2 * (n_min - 1))  # relative uncertainty of a std from n_min runs
        ratio = proc["noise_vs_shot_noise"]
        print(
            f"Median measured noise / shot noise: {np.nanmedian(ratio):.2f}. Each measured SNR "
            f"is uncertain by about ±{100 * rel_unc:.0f}% ({n_min} runs), "
            "so cells closer than that are a tie."
        )
        best = proc["best_snr_ind"]
        if best is not None and ratio[best] < 1 - rel_unc:
            print(
                f"  Caution: the measured-best cell has noise {ratio[best]:.2f}x shot noise. Photon "
                "counting can't beat shot noise, so that cell got a lucky small std; "
                "compare with the shot-noise best above, or add runs."
            )
    print()


# endregion
# region Plotting


def _figure_title(nv_name, pol_laser, readout_laser, wavelength_nm, freq_ghz, tau_ns, power_dbm):
    """Figure title, shared by main() and replot() so both draw the same figure."""
    wl_str = f", Ti:Sapph {wavelength_nm:.3f} nm" if wavelength_nm is not None else ""
    return (
        f"{nv_name}  |  pol: {pol_laser}, readout: {readout_laser}{wl_str}  |  "
        f"{freq_ghz:.4f} GHz, π = {tau_ns} ns, {power_dbm} dBm"
    )


def _final_status(num_runs_done, num_runs, num_reps):
    return f"{num_runs_done}/{num_runs} runs completed, {num_reps} reps each"


def _stretch_rates(readouts_ns, photons_per_shot, shots, per_shot_ste=None):
    """Count rate during each added stretch of readout, from neighboring readouts.

    Stretch 0 is [0, r0] and stretch k is [r(k-1), r(k)], with rate
    (photons(r_k) - photons(r_(k-1))) / (r_k - r_(k-1)). This maps how bright
    the light is at each time within the readout: flat = steady light.
    Only measured readouts are used (NaN cells are skipped).
    Error bars: for each readout, the larger of the Poisson error and the
    run-to-run standard error (per_shot_ste), as for the contrast. The
    run-to-run part matters at long readouts: a stretch rate is a small
    difference of two large photon numbers, so ~0.5 % brightness differences
    between readout settings already move it by ~100 kcps.
    Returns stretch midpoints (ns), rates (kcps) and errors (kcps).
    """
    r = np.asarray(readouts_ns, dtype=float)
    p = np.asarray(photons_per_shot, dtype=float)
    n = np.asarray(shots, dtype=float)
    ok = np.isfinite(p) & (n > 0)
    r, p, n = r[ok], p[ok], n[ok]
    if r.size == 0:
        return np.array([]), np.array([]), np.array([])
    starts = np.concatenate([[0.0], r[:-1]])
    widths = r - starts
    var_p = p / n  # Poisson variance of the mean photons per shot
    if per_shot_ste is not None:
        ste = np.asarray(per_shot_ste, dtype=float)[ok]
        var_p = np.fmax(var_p, ste**2)  # fmax ignores NaN (fewer than 3 runs)
    d_photons = np.diff(np.concatenate([[0.0], p]))
    d_var = var_p + np.concatenate([[0.0], var_p[:-1]])
    to_kcps = 1e6  # photons per ns -> kcps
    return starts + widths / 2, d_photons / widths * to_kcps, np.sqrt(d_var) / widths * to_kcps


class _ScanFigure:
    """2x2 summary figure, updated in place once per run.

    top-left : contrast map (%)             top-right : SNR-per-shot map
    bottom-left : contrast vs readout,      bottom-right: count rate in each
                  one line per pol                        added stretch of readout
                                                          (light vs time; flat =
                                                          steady light)
    The best cell of each map is outlined in red.
    """

    def __init__(self, pol_list, readout_list, suptitle):
        self.pol = np.asarray(pol_list)
        self.ro = np.asarray(readout_list)
        self.suptitle = suptitle
        n_pol, n_ro = len(self.pol), len(self.ro)
        self.colors = plt.cm.viridis(np.linspace(0.0, 0.85, n_pol))
        # Bottom panels use readout as x, unless only pol is scanned
        self.x_is_pol = n_ro == 1 and n_pol > 1
        x = self.pol if self.x_is_pol else self.ro
        self.log_x = x.max() / max(x.min(), 1) >= 10

        # Constrained layout, the same engine kplotlib turns on globally. (Calling
        # tight_layout on such a figure raises a RuntimeError once colorbars exist.)
        self.fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), layout="constrained")
        (self.ax_c, self.ax_snr), (self.ax_cut, self.ax_cts) = axes
        blank = np.full((n_pol, n_ro), np.nan)
        # Cells without a value (e.g. 0 reference photons) are drawn light grey
        cmap_c = colormaps["viridis"].copy()
        cmap_c.set_bad("0.88")
        cmap_snr = colormaps["magma"].copy()
        cmap_snr.set_bad("0.88")
        self.im_c = self.ax_c.imshow(blank, origin="lower", aspect="auto", cmap=cmap_c)
        self.im_snr = self.ax_snr.imshow(blank, origin="lower", aspect="auto", cmap=cmap_snr)
        for im, ax, label in ((self.im_c, self.ax_c, "Contrast (%)"), (self.im_snr, self.ax_snr, "SNR per √s")):
            cbar = self.fig.colorbar(im, ax=ax)
            cbar.set_label(label, fontsize=FS_LABEL)
            cbar.ax.tick_params(labelsize=FS_TICK)
        for ax in (self.ax_c, self.ax_snr):
            ax.set_xticks(range(n_ro))
            ax.set_xticklabels([_tick_ns(v) for v in self.ro], rotation=45, ha="right", fontsize=FS_TICK)
            ax.set_yticks(range(n_pol))
            ax.set_yticklabels([_tick_ns(v) for v in self.pol], fontsize=FS_TICK)
            ax.set_xlabel("Readout duration (ns)", fontsize=FS_LABEL)
            ax.set_ylabel("Polarization duration (ns)", fontsize=FS_LABEL)
        self.ax_c.set_title("Spin contrast  C = 1 − sig/ref", fontsize=FS_TITLE)
        self.ax_snr.set_title("SNR per √s", fontsize=FS_TITLE)
        self._overlays = []

    def _cell_fontsize(self, ax, labels):
        """Largest font (at most FS_CELL) at which the longest label fits inside
        one cell, from the heatmap's actual size on the figure. None if that
        font would be too small to read."""
        try:
            engine = self.fig.get_layout_engine()
            if engine is not None:
                engine.execute(self.fig)  # settle the layout so the axes size is final
        except Exception:
            pass  # older matplotlib: use the current axes size
        pos = ax.get_position()
        fig_w, fig_h = self.fig.get_size_inches()
        cell_w_pt = pos.width * fig_w * 72 / len(self.ro)
        cell_h_pt = pos.height * fig_h * 72 / len(self.pol)
        chars = max((len(label) for label in labels), default=1)
        fontsize = min(FS_CELL, 0.85 * cell_w_pt / (0.62 * chars), 0.6 * cell_h_pt)
        return fontsize if fontsize >= MIN_FS_CELL else None

    def _fill_map(self, ax, im, data, fmt, best):
        im.set_data(data)
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            return
        lo, hi = float(finite.min()), float(finite.max())
        if hi <= lo:
            hi = lo + 1e-12
        im.set_clim(lo, hi)
        labels = [[fmt.format(v) if np.isfinite(v) else "–" for v in row] for row in data]
        fontsize = self._cell_fontsize(ax, [label for row in labels for label in row])
        if fontsize is not None:
            for i in range(data.shape[0]):
                for j in range(data.shape[1]):
                    v = data[i, j]
                    if not np.isfinite(v):
                        color = "0.45"
                    else:
                        color = "black" if (v - lo) / (hi - lo) > 0.6 else "white"
                    txt = ax.text(j, i, labels[i][j], ha="center", va="center",
                                  fontsize=fontsize, color=color)
                    self._overlays.append(txt)
        if best is not None:
            i, j = best
            box = Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2.5)
            ax.add_patch(box)
            self._overlays.append(box)

    def update(self, proc, status=""):
        for artist in self._overlays:
            artist.remove()
        self._overlays = []

        contrast_pct = 100 * proc["contrast"]
        self._fill_map(self.ax_c, self.im_c, contrast_pct, "{:.1f}", proc["best_contrast_ind"])
        self._fill_map(self.ax_snr, self.im_snr, proc["snr_per_sqrt_s"], "{:.1f}", proc["best_snr_ind"])
        if proc["snr_source"] == "measured":
            snr_title = "SNR per √s  (measured: mean / std of ref − sig over runs)"
        else:
            snr_title = f"SNR per √s  (shot-noise estimate; measured needs ≥ {MIN_RUNS_FOR_MEASURED_SNR} runs)"
        self.ax_snr.set_title(snr_title, fontsize=FS_TITLE)

        # Contrast vs readout, one line per pol duration
        # (or contrast vs pol if only pol is scanned)
        err_pct = np.nan_to_num(100 * proc["contrast_err"], nan=0.0)
        if self.x_is_pol:
            x_vals, x_name = self.pol, "Polarization duration"
            lines = [(contrast_pct[:, 0], err_pct[:, 0], proc["ref_kcps"][:, 0],
                      proc["sig_kcps"][:, 0], self.colors[-1], f"readout {_fmt_ns(self.ro[0])}")]
        else:
            x_vals, x_name = self.ro, "Readout duration"
            lines = [(contrast_pct[i], err_pct[i], proc["ref_kcps"][i], proc["sig_kcps"][i],
                      self.colors[i], f"pol {_fmt_ns(pol)}") for i, pol in enumerate(self.pol)]

        ax = self.ax_cut
        ax.clear()
        for c_line, e_line, _, _, color, label in lines:
            if np.any(np.isfinite(c_line)):
                ax.errorbar(x_vals, c_line, yerr=e_line, marker="o", ms=4,
                            capsize=2, color=color, label=label)
        ax.axhline(0, color="gray", linewidth=0.6)
        ax.set_ylabel("Contrast (%)", fontsize=FS_LABEL)
        ax.set_title(f"Contrast vs {x_name.split()[0].lower()}", fontsize=FS_TITLE)
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=FS_LEGEND, ncol=2 if len(self.pol) > 5 else 1)

        # Bottom right. Readout scans: the count rate in each added stretch of
        # readout, (photons of one readout - photons of the next shorter one) /
        # (difference in length), plotted at the stretch middle. This is how
        # bright the light is at each time within the readout, so a flat line
        # means steady light; a low start shows the light switching on (e.g. the
        # AOM rise time). Pol-only scans have one readout, so they show the
        # average rate during the gate vs pol instead. Solid = ref, dashed = sig.
        ax = self.ax_cts
        ax.clear()
        if self.x_is_pol:
            for _, _, ref_line, sig_line, color, _ in lines:
                ax.plot(x_vals, ref_line, "-o", ms=3.5, color=color)
                ax.plot(x_vals, sig_line, "--o", ms=3.5, mfc="none", color=color)
            ax.set_ylabel("Count rate during gate (kcps)", fontsize=FS_LABEL)
            ax.set_title("Count rate during gate", fontsize=FS_TITLE)
        else:
            for i in range(len(self.pol)):
                color = self.colors[i]
                for key, ls, mfc in (("ref_per_shot", "-", color), ("sig_per_shot", "--", "none")):
                    mid, rate, err = _stretch_rates(self.ro, proc[key][i], proc["shots"][i],
                                                    proc[f"{key}_ste"][i])
                    if mid.size:
                        ax.errorbar(mid, rate, yerr=err, fmt="o", ls=ls, ms=3.5, mfc=mfc,
                                    color=color, capsize=2, elinewidth=0.8)
            ax.set_ylabel("Count rate in each stretch (kcps)", fontsize=FS_LABEL)
            ax.set_title("Count rate in each readout stretch (flat = steady light)",
                         fontsize=FS_TITLE)
        ax.grid(alpha=0.3)
        ax.legend(
            handles=[
                Line2D([], [], color="k", ls="-", marker="o", ms=3.5, label="reference (ms = 0)"),
                Line2D([], [], color="k", ls="--", marker="o", ms=3.5, mfc="none", label="signal (π pulse)"),
            ],
            fontsize=FS_LEGEND,
        )
        for ax in (self.ax_cut, self.ax_cts):
            if self.log_x:
                ax.set_xscale("log")
            ax.set_xticks(x_vals)
            ax.set_xticklabels([_tick_ns(v) for v in x_vals], rotation=45, ha="right", fontsize=FS_TICK)
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="y", labelsize=FS_TICK)
            ax.set_xlabel(f"{x_name} (ns)", fontsize=FS_LABEL)
        if not self.x_is_pol:
            self.ax_cts.set_xlabel("Time into the readout (ns); points at stretch middles",
                                   fontsize=FS_LABEL)

        self.fig.suptitle(f"{self.suptitle}\n{status}", fontsize=10)

    def draw(self):
        if plt.fignum_exists(self.fig.number):
            self.fig.canvas.draw_idle()
            plt.pause(0.01)

    def refresh(self, proc, status=""):
        """update + draw. A plotting problem only prints a warning, so it can
        never stop the data collection."""
        try:
            self.update(proc, status)
            self.draw()
        except Exception as exc:
            print(f"  (plot not updated: {type(exc).__name__}: {exc} -- data collection continues)")


# endregion
# region Main


def main(
    nv_sig,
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
    tisapph_wavelength_nm=None,
    shuffle_steps=True,
    optimize_between_runs=False,
    do_plot=True,
    do_save=True,
):
    """
    Parameters
    ----------
    num_reps : repetitions per grid point per run (each rep = ref + signal).
    num_runs : passes over the whole grid; averaged at the end.
    pol_durations_ns, readout_durations_ns : lists of durations (ns) to scan.
        Every combination is measured. Rounded to integer ns, sorted,
        deduplicated. None = not scanned: use the single value from
        nv_sig.pulse_durations[SPIN_POL / SPIN_READOUT] (falling back to
        config), the same values do_rabi uses.
    uwave_freq_ghz, pi_pulse_ns, uwave_power_dbm : None -> take them from
        config VirtualSigGens[uwave_ind]. pi_pulse_ns is rounded to integer ns.
    pol_laser, readout_laser : PHYSICAL laser names from the config. Both
        default to the Ti:Sapph; e.g. pol_laser="laser_COBO_520" gives green
        initialization with Ti:Sapph readout.
    tisapph_wavelength_nm : set the Ti:Sapph to this wavelength first.
        None = leave it alone (the current wavelength is still recorded).
    shuffle_steps : measure the grid in a new random order every run, so slow
        drifts do not line up with one axis of the grid.

    Returns
    -------
    raw_data, proc_data (dicts; both are also saved if do_save)
    """
    print(time.strftime("%Y-%m-%d %H:%M:%S"))
    tb.reset_cfm()
    if do_plot:
        kpl.init_kplotlib()

    # ---------------------------------------------------------------- setup
    config = common.get_config_dict()
    num_reps = int(num_reps)
    num_runs = int(num_runs)
    uwave_ind = int(uwave_ind)
    pol_laser = str(pol_laser)
    readout_laser = str(readout_laser)

    # Scanned axes come from the lists; an axis left as None uses the single
    # control-panel value (nv_sig.pulse_durations), like do_rabi does.
    pol_source = "scanned"
    if pol_durations_ns is None:
        pol_durations_ns = [_duration_from_nv_sig(nv_sig, VirtualLaserKey.SPIN_POL)]
        pol_source = "fixed, from nv_sig / config"
    readout_source = "scanned"
    if readout_durations_ns is None:
        readout_durations_ns = [_duration_from_nv_sig(nv_sig, VirtualLaserKey.SPIN_READOUT)]
        readout_source = "fixed, from nv_sig / config"
    pol_list = _clean_durations(pol_durations_ns, "pol_durations_ns", allow_zero=True)
    readout_list = _clean_durations(readout_durations_ns, "readout_durations_ns", allow_zero=False)
    n_pol, n_ro = len(pol_list), len(readout_list)
    grid = [(i, j) for i in range(n_pol) for j in range(n_ro)]

    mw = _get_mw_params(uwave_ind, uwave_freq_ghz, pi_pulse_ns, uwave_power_dbm)
    timing = _get_timing(config, mw["sig_gen_name"], pol_laser, readout_laser)
    tau_ns = mw["pi_pulse_ns"]

    # Mirror of the sequence's period formula (checked against the pulser on step 1)
    shot_ns = (
        pol_list[:, None] + TRANSIENT_NS + tau_ns + TRANSIENT_NS + readout_list[None, :]
        + timing["meas_buffer_ns"]
    )
    period_ns = timing["front_buffer_ns"] + 2 * shot_ns
    est_hw_s = float(period_ns.sum()) * num_reps * num_runs * 1e-9

    uses_tisapph = TISAPPH in (pol_laser, readout_laser)
    wavelength_nm = _tisapph_wavelength(tisapph_wavelength_nm) if uses_tisapph else None

    src = mw["sources"]
    print("=" * 74)
    print("Polarization x readout spin-contrast scan")
    print(
        f"  MW        : uwave_ind {uwave_ind} ({mw['sig_gen_name']}), "
        f"f = {mw['freq_ghz']:.6f} GHz [{src['freq']}], "
        f"P = {mw['uwave_power_dbm']} dBm [{src['power']}]"
    )
    print(
        f"  pi pulse  : {tau_ns} ns [{src['pi_pulse']}, requested "
        f"{mw['pi_pulse_ns_requested']:g} ns]"
    )
    for role, name in (("pol laser    ", pol_laser), ("readout laser", readout_laser)):
        print(f"  {role}: {name} (delay {timing['laser_delays_ns'][name]} ns)")
    print(f"  gaps      : {TRANSIENT_NS} ns before and after the MW (fixed), buffer {timing['meas_buffer_ns']} ns")
    print(f"  pol (ns)    : {pol_list.tolist()}  [{pol_source}]")
    print(f"  readout (ns): {readout_list.tolist()}  [{readout_source}]")
    print(
        f"  grid {n_pol} x {n_ro} = {n_pol * n_ro} points, {num_runs} runs x "
        f"{num_reps} reps -> {n_pol * n_ro * num_runs} sequence loads"
    )
    print(
        f"  pure sequence time ~ {est_hw_s / 60:.1f} min (+ LabRAD/load overhead, "
        "typically 0.1-0.3 s per load)"
    )
    print("=" * 74)

    counter_server = tb.get_server_counter()
    pulsegen_server = tb.get_server_pulse_streamer()
    sig_gen = tb.get_server_sig_gen(uwave_ind)
    _mw_on(sig_gen, mw)

    ref_counts = np.full((num_runs, n_pol, n_ro), np.nan)
    sig_counts = np.full((num_runs, n_pol, n_ro), np.nan)
    step_wall_times = np.full((num_runs, n_pol, n_ro), np.nan)
    step_orders = []
    rng = np.random.default_rng()
    period_checked = False
    timestamp = dm.get_time_stamp()
    nv_name = getattr(nv_sig, "name", "nv")

    fig_obj = None
    if do_plot:
        fig_obj = _ScanFigure(
            pol_list,
            readout_list,
            _figure_title(nv_name, pol_laser, readout_laser, wavelength_nm,
                          mw["freq_ghz"], tau_ns, mw["uwave_power_dbm"]),
        )

    def _build_raw_data(elapsed_s, error=None):
        """Self-contained snapshot of everything measured so far. Used for the
        per-run saves and the final save, so replot() can open either one.
        Runs not measured yet are NaN in ref_counts / sig_counts."""
        runs_with_data = int(np.any(np.isfinite(ref_counts), axis=(1, 2)).sum())
        return {
            "timestamp": timestamp,
            "nv_sig": nv_sig,
            "routine": "confocal_tisapph_pol_readout_scan",
            "seq_file": SEQ_FILE,
            "counts_shape": "(num_runs, n_pol, n_readout)",
            "pol_durations_ns": pol_list.tolist(),
            "readout_durations_ns": readout_list.tolist(),
            "num_reps": num_reps,
            "num_runs": num_runs,
            "num_runs_completed": runs_with_data,
            "uwave_ind": uwave_ind,
            "sig_gen_name": mw["sig_gen_name"],
            "uwave_freq_ghz": mw["freq_ghz"],
            "uwave_power_dbm": mw["uwave_power_dbm"],
            "pi_pulse_ns": tau_ns,
            "pi_pulse_ns_requested": mw["pi_pulse_ns_requested"],
            "mw_param_sources": mw["sources"],
            "pol_laser": pol_laser,
            "readout_laser": readout_laser,
            "tisapph_wavelength_nm": wavelength_nm,
            "laser_delays_ns": timing["laser_delays_ns"],
            "uwave_delay_ns": timing["uwave_delay_ns"],
            "front_buffer_ns": timing["front_buffer_ns"],
            "meas_buffer_ns": timing["meas_buffer_ns"],
            "transient_ns": TRANSIENT_NS,
            "pol_source": pol_source,
            "readout_source": readout_source,
            "period_ns": period_ns.tolist(),
            "shuffle_steps": bool(shuffle_steps),
            "step_orders": [list(order) for order in step_orders],
            "ref_counts": ref_counts.tolist(),
            "sig_counts": sig_counts.tolist(),
            "step_wall_times_s": step_wall_times.tolist(),
            "elapsed_s": float(elapsed_s),
            "acquisition_error": None if error is None else repr(error),
        }

    def _save_run_snapshot(run_ind):
        """Per-run save, same layout as confocal_resonance_singlet_scan:
        per_run/{start timestamp}-{nv name}/{save time}-{nv name}-run001, -run002, ...
        Each file holds all runs so far. A failed save only prints a warning;
        it never stops the scan."""
        try:
            per_run_path = dm.get_file_path(
                __file__,
                dm.get_time_stamp(),
                f"{nv_name}-run{run_ind + 1:03d}",
                subfolder=f"per_run/{timestamp}-{nv_name}",
            )
            dm.save_raw_data(_build_raw_data(time.perf_counter() - t_start), per_run_path)
            print(f"  [per-run save] {per_run_path}")
        except Exception:
            print("  [per-run save] FAILED -- continuing")
            print(traceback.format_exc())

    # ----------------------------------------------------------- acquisition
    tb.init_safe_stop()
    t_start = time.perf_counter()
    acquisition_error = None
    try:
        for run_ind in range(num_runs):
            if tb.safe_stop():
                break
            print(f"\n--- Run {run_ind + 1}/{num_runs} --- {time.strftime('%H:%M:%S')}")

            if optimize_between_runs:
                targeting.compensate_for_drift(nv_sig)
                _mw_on(sig_gen, mw)  # drift compensation can turn the sig gen off

            if shuffle_steps:
                order = [grid[k] for k in rng.permutation(len(grid))]
            else:
                order = list(grid)
            step_orders.append([[int(i), int(j)] for i, j in order])

            run_t0 = time.perf_counter()
            counter_server.start_tag_stream()
            try:
                for step_ind, (i, j) in enumerate(order):
                    if tb.safe_stop():
                        break
                    pol_ns = int(pol_list[i])
                    ro_ns = int(readout_list[j])
                    seq_args = [tau_ns, pol_ns, ro_ns, uwave_ind, pol_laser, readout_laser]
                    seq_args_string = tb.encode_seq_args(seq_args)

                    step_t0 = time.perf_counter()
                    ret_vals = pulsegen_server.stream_load(SEQ_FILE, seq_args_string)
                    if not period_checked:
                        loaded = int(ret_vals[0]) if hasattr(ret_vals, "__len__") else int(ret_vals)
                        expected = int(period_ns[i, j])
                        flag = "OK" if loaded == expected else "MISMATCH - check delays/buffers!"
                        print(f"  sequence period: {loaded} ns (expected {expected} ns) {flag}")
                        period_checked = True

                    counter_server.clear_buffer()
                    pulsegen_server.stream_start(num_reps)
                    new_counts = counter_server.read_counter_summed(num_reps)  # [ref, sig]
                    step_wall_times[run_ind, i, j] = time.perf_counter() - step_t0

                    ref_val = int(new_counts[0])
                    sig_val = int(new_counts[1])
                    ref_counts[run_ind, i, j] = ref_val
                    sig_counts[run_ind, i, j] = sig_val
                    c_val = 100 * (1 - sig_val / ref_val) if ref_val > 0 else float("nan")
                    print(
                        f"  [{step_ind + 1:>3}/{len(order)}] pol {pol_ns:>7} ns  ro {ro_ns:>6} ns | "
                        f"ref {ref_val:>7}  sig {sig_val:>7}  C {c_val:6.2f} % | "
                        f"{step_wall_times[run_ind, i, j]:.2f} s",
                        flush=True,
                    )
            finally:
                try:
                    counter_server.stop_tag_stream()
                except Exception:
                    pass

            measured = np.isfinite(step_wall_times[run_ind])
            run_hw_s = float(period_ns[measured].sum()) * num_reps * 1e-9
            print(f"  run {run_ind + 1} done: {time.perf_counter() - run_t0:.1f} s wall, {run_hw_s:.1f} s sequence time")

            if do_plot:
                proc_live = process_grid(
                    sig_counts[: run_ind + 1], ref_counts[: run_ind + 1], num_reps,
                    readout_list, period_ns,
                )
                fig_obj.refresh(proc_live, status=f"after {run_ind + 1}/{num_runs} runs")

            if do_save:
                _save_run_snapshot(run_ind)
    except Exception as exc:
        # e.g. a LabRAD / hardware error: save what was measured so far, then
        # re-raise at the end so the control panel still sees the error
        acquisition_error = exc
        print(f"\n!!! Acquisition stopped by {type(exc).__name__}: {exc}")
        print("    Saving the data collected so far.")

    total_wall_s = time.perf_counter() - t_start

    # ------------------------------------------------------------ processing
    proc = process_grid(sig_counts, ref_counts, num_reps, readout_list, period_ns)
    _print_summary(proc, pol_list, readout_list)
    num_runs_done = int(np.max(proc["num_valid_runs"])) if proc["num_valid_runs"].size else 0
    print(f"Total wall time {total_wall_s / 60:.1f} min for {num_runs_done} run(s).")

    def best_dict(key):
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

    raw_data = _build_raw_data(total_wall_s, acquisition_error)

    proc_data = {
        "pol_durations_ns": pol_list.tolist(),
        "readout_durations_ns": readout_list.tolist(),
        "contrast": proc["contrast"].tolist(),
        "contrast_err": proc["contrast_err"].tolist(),
        "norm": proc["norm"].tolist(),
        "ref_per_shot": proc["ref_per_shot"].tolist(),
        "sig_per_shot": proc["sig_per_shot"].tolist(),
        "ref_kcps": proc["ref_kcps"].tolist(),
        "sig_kcps": proc["sig_kcps"].tolist(),
        "snr_per_sqrt_s": proc["snr_per_sqrt_s"].tolist(),
        "snr_source": proc["snr_source"],
        "snr_per_sqrt_s_measured": proc["snr_per_sqrt_s_measured"].tolist(),
        "snr_per_sqrt_s_shot_noise": proc["snr_per_sqrt_s_shot_noise"].tolist(),
        "noise_vs_shot_noise": proc["noise_vs_shot_noise"].tolist(),
        "snr_per_shot_pair_shot_noise": proc["snr_per_shot_pair_shot_noise"].tolist(),
        "num_valid_runs": proc["num_valid_runs"].tolist(),
        "best_contrast": best_dict("best_contrast_ind"),
        "best_snr_per_sqrt_s": best_dict("best_snr_ind"),
        "best_snr_per_sqrt_s_shot_noise": best_dict("best_snr_shot_noise_ind"),
    }

    # Data first, so a plotting problem can never cost you the data
    file_path = None
    if do_save:
        file_path = dm.get_file_path(__file__, timestamp, nv_name)
        dm.save_raw_data(raw_data, file_path)
        print(f"Saved data to {file_path}")

    if do_plot:
        fig_obj.refresh(proc, status=_final_status(num_runs_done, num_runs, num_reps))
        if do_save:
            try:
                dm.save_figure(fig_obj.fig, file_path)
            except Exception as exc:
                print(f"  (figure not saved: {type(exc).__name__}: {exc})")

    tb.reset_cfm()
    if acquisition_error is not None:
        raise acquisition_error
    return raw_data, proc_data


# endregion
# region Replot


def _load_raw_data(raw_data):
    """A saved .txt path (with or without ".txt") or an already-loaded dict -> dict."""
    if isinstance(raw_data, dict):
        return raw_data
    path = Path(raw_data)
    if path.suffix != ".txt":
        path = path.with_name(path.name + ".txt")
    with open(path) as f:
        return json.load(f)


def _nv_name(raw_data):
    nv_sig = raw_data.get("nv_sig")
    if isinstance(nv_sig, dict):
        return nv_sig.get("name", "nv")
    return getattr(nv_sig, "name", "nv")


def replot(raw_data, save_png=None):
    """Recompute and redraw a saved scan, e.g. after a long run.

    raw_data : a saved .txt file -- the final one or any per-run snapshot
               (the path printed as "Saved data to ..." or "[per-run save] ...",
               with or without ".txt"), or the raw_data dict itself (as
               returned by main or loaded with dm.get_raw_data).
    save_png : optional path to also save the figure as an image.

    Uses only what main saved: ref_counts / sig_counts (num_runs, n_pol,
    n_readout), the pol / readout lists, num_reps, period_ns and the settings
    shown in the title. Runs the same process_grid, prints the same summary
    and draws the same figure as the end of the scan.
    Returns (proc, fig).
    """
    raw_data = _load_raw_data(raw_data)

    pol_list = np.asarray(raw_data["pol_durations_ns"], dtype=int)
    readout_list = np.asarray(raw_data["readout_durations_ns"], dtype=int)
    # dtype=float turns missing points (NaN / null) into NaN
    ref_counts = np.asarray(raw_data["ref_counts"], dtype=float)
    sig_counts = np.asarray(raw_data["sig_counts"], dtype=float)
    period_ns = np.asarray(raw_data["period_ns"], dtype=float)
    num_reps = int(raw_data["num_reps"])
    num_runs = int(raw_data["num_runs"])

    proc = process_grid(sig_counts, ref_counts, num_reps, readout_list, period_ns)
    _print_summary(proc, pol_list, readout_list)

    nv_name = _nv_name(raw_data)
    num_runs_done = int(np.max(proc["num_valid_runs"])) if proc["num_valid_runs"].size else 0
    sources = raw_data.get("combined_from")
    if sources:
        runs = " + ".join(str(src["num_runs"]) for src in sources)
        status = f"combined {len(sources)} scans: {runs} runs, {num_reps} reps each"
    else:
        status = _final_status(num_runs_done, num_runs, num_reps)

    fig_obj = _ScanFigure(
        pol_list,
        readout_list,
        _figure_title(nv_name, raw_data["pol_laser"], raw_data["readout_laser"],
                      raw_data.get("tisapph_wavelength_nm"), raw_data["uwave_freq_ghz"],
                      raw_data["pi_pulse_ns"], raw_data["uwave_power_dbm"]),
    )
    fig_obj.update(proc, status=status)
    if save_png is not None:
        fig_obj.fig.savefig(str(save_png))
        print(f"Figure saved to {save_png}")
    return proc, fig_obj.fig


# Settings that must agree before scans are combined: they change the physics
# or the timing of every cell. Value = tolerance for numbers (None = exact match).
_COMBINE_MUST_MATCH = {
    "pol_laser": None,
    "readout_laser": None,
    "sig_gen_name": None,
    "uwave_freq_ghz": 1e-9,
    "uwave_power_dbm": 1e-9,
    "pi_pulse_ns": None,
    "tisapph_wavelength_nm": 0.01,
    "front_buffer_ns": None,
    "meas_buffer_ns": None,
    "transient_ns": None,
}


def _setting_differences(data):
    diffs = []
    for key, tol in _COMBINE_MUST_MATCH.items():
        values = [d.get(key) for d in data]
        known = [v for v in values if v is not None]  # skip settings a file didn't record
        if len(known) < 2:
            continue
        if tol is None:
            same = all(v == known[0] for v in known)
        else:
            same = all(abs(float(v) - float(known[0])) <= tol for v in known)
        if not same:
            diffs.append(f"{key}: {values}")
    names = [_nv_name(d) for d in data]
    if len(set(names)) > 1:
        diffs.append(f"nv_sig name: {names}")
    return diffs


def _source_stamps(d):
    """Timestamps of the scans inside a dataset (several if it is itself combined)."""
    if d.get("combined_from"):
        return [src.get("timestamp") for src in d["combined_from"]]
    return [d.get("timestamp")]


def _json_list(arr):
    """Array -> nested list with NaN written as None (null in the .txt)."""
    arr = np.asarray(arr, dtype=float)
    return np.where(np.isnan(arr), None, arr).tolist()


def combine_raw_data(*datasets, allow_setting_mismatch=False, save_path=None):
    """Combine two (or more) saved scans into one raw_data dict, then pass it
    to replot() (or use replot_combined to do both).

    datasets : saved .txt paths and/or raw_data dicts, e.g.
               combine_raw_data(path_1, path_2)

    The runs are stacked, so ref_counts / sig_counts become
    (total runs, n_pol, n_readout) on the union of all pol and readout values:
      - same grid in every scan -> plain run stacking (like
        combine_tisapph_raw_data in confocal_resonance_singlet_scan.py), e.g.
        two 100-run scans become one 200-run scan
      - different grids -> each scan fills the cells it measured, so you can
        e.g. add a later scan with longer readouts. Cells measured by several
        scans get all their runs; cells no scan measured stay NaN (grey).

    Refuses to combine (ValueError):
      - different num_reps: the SNR uses the spread of the per-run totals, so
        every run must contain the same number of reps
      - the same scan twice (same timestamp), which would double count runs
      - different settings (lasers, MW frequency/power, pi pulse, Ti:Sapph
        wavelength within 0.01 nm, buffers, NV name), unless
        allow_setting_mismatch=True; then it warns and the title shows the
        first scan's settings

    save_path : optional .txt path to also save the combined data in the same
                format, so it can be replotted later with replot(save_path).
    Returns the combined raw_data dict. Which runs came from which scan is
    stored in "combined_run_ranges" and "combined_from".
    """
    if len(datasets) < 2:
        raise ValueError("Give at least two datasets to combine.")
    data = [_load_raw_data(d) for d in datasets]

    reps = [int(d["num_reps"]) for d in data]
    if len(set(reps)) > 1:
        raise ValueError(
            f"Different num_reps {reps}: runs with different numbers of reps are "
            "not the same measurement, so their spread (the SNR) can't be combined."
        )
    stamps = [stamp for d in data for stamp in _source_stamps(d)]
    repeated = {stamp for stamp in stamps if stamps.count(stamp) > 1}
    if repeated:
        raise ValueError(
            f"Scan(s) {sorted(map(str, repeated))} appear more than once (e.g. a file and an "
            "edited copy of it); combining them would double count the same runs."
        )
    diffs = _setting_differences(data)
    if diffs:
        msg = "The scans were taken with different settings:\n  " + "\n  ".join(diffs)
        if not allow_setting_mismatch:
            raise ValueError(msg + "\nPass allow_setting_mismatch=True to combine anyway.")
        print("WARNING: " + msg + "\n  Combining anyway; the title shows the first scan's settings.")

    pol_union = sorted({int(p) for d in data for p in d["pol_durations_ns"]})
    ro_union = sorted({int(r) for d in data for r in d["readout_durations_ns"]})
    n_pol, n_ro = len(pol_union), len(ro_union)
    run_counts = [len(d["ref_counts"]) for d in data]
    total_runs = sum(run_counts)

    ref = np.full((total_runs, n_pol, n_ro), np.nan)
    sig = np.full_like(ref, np.nan)
    wall = np.full_like(ref, np.nan)
    period_sum = np.zeros((n_pol, n_ro))
    period_weight = np.zeros((n_pol, n_ro))
    period_seen = np.full((n_pol, n_ro), np.nan)
    period_differs = False
    scans_per_cell = np.zeros((n_pol, n_ro), dtype=int)
    step_orders, run_ranges, sources = [], [], []

    first_row = 0
    for d, n_runs in zip(data, run_counts):
        pi = [pol_union.index(int(p)) for p in d["pol_durations_ns"]]
        ri = [ro_union.index(int(r)) for r in d["readout_durations_ns"]]
        rows = np.arange(first_row, first_row + n_runs)
        cells = np.ix_(pi, ri)
        ref[np.ix_(rows, pi, ri)] = np.asarray(d["ref_counts"], dtype=float)
        sig[np.ix_(rows, pi, ri)] = np.asarray(d["sig_counts"], dtype=float)
        if "step_wall_times_s" in d:
            wall[np.ix_(rows, pi, ri)] = np.asarray(d["step_wall_times_s"], dtype=float)

        period = np.asarray(d["period_ns"], dtype=float)
        seen = period_seen[cells]
        if np.any(np.isfinite(seen) & (seen != period)):
            period_differs = True
        period_seen[cells] = np.where(np.isfinite(seen), seen, period)
        period_sum[cells] += period * n_runs
        period_weight[cells] += n_runs
        scans_per_cell[cells] += 1

        for order in d.get("step_orders", []):  # measurement order, renumbered to the new grid
            step_orders.append([[pi[i], ri[j]] for i, j in order])
        run_ranges.append([int(first_row), int(first_row + n_runs)])
        sources.append({
            "timestamp": d.get("timestamp"),
            "num_runs": int(n_runs),
            "num_reps": int(d["num_reps"]),
            "pol_durations_ns": [int(p) for p in d["pol_durations_ns"]],
            "readout_durations_ns": [int(r) for r in d["readout_durations_ns"]],
            "tisapph_wavelength_nm": d.get("tisapph_wavelength_nm"),
            "pi_pulse_ns": d.get("pi_pulse_ns"),
            "uwave_freq_ghz": d.get("uwave_freq_ghz"),
            "uwave_power_dbm": d.get("uwave_power_dbm"),
            "data_edit_note": d.get("data_edit_note"),
        })
        first_row += n_runs

    if period_differs:
        print("WARNING: the scans' sequence periods differ on shared cells; "
              "using the run-weighted mean period there.")
    with np.errstate(invalid="ignore", divide="ignore"):
        period_ns = np.where(period_weight > 0, period_sum / period_weight, np.nan)

    elapsed = [d.get("elapsed_s", d.get("total_wall_time_s")) for d in data]
    errors = [d.get("acquisition_error") for d in data if d.get("acquisition_error")]
    combined = copy.deepcopy(data[0])
    for stale in ("total_wall_time_s", "data_edit_note"):  # described per scan in combined_from
        combined.pop(stale, None)
    combined.update({
        "pol_durations_ns": pol_union,
        "readout_durations_ns": ro_union,
        "num_runs": int(total_runs),
        "num_runs_completed": int(np.any(np.isfinite(ref), axis=(1, 2)).sum()),
        "ref_counts": _json_list(ref),
        "sig_counts": _json_list(sig),
        "step_wall_times_s": _json_list(wall),
        "period_ns": _json_list(period_ns),
        "step_orders": step_orders,
        "pol_source": "combined",
        "readout_source": "combined",
        "elapsed_s": float(sum(e for e in elapsed if e is not None)),
        "acquisition_error": errors or None,
        "combined_run_ranges": run_ranges,
        "combined_from": sources,
    })

    n_both = int((scans_per_cell > 1).sum())
    n_one = int((scans_per_cell == 1).sum())
    n_none = int((scans_per_cell == 0).sum())
    print(
        f"Combined {len(data)} scans: {' + '.join(map(str, run_counts))} runs "
        f"({reps[0]} reps each) on a {n_pol} pol x {n_ro} readout grid; cells measured by "
        f"several scans: {n_both}, by one: {n_one}, by none: {n_none} (grey)."
    )

    if save_path is not None:
        path = Path(save_path)
        if path.suffix != ".txt":
            path = path.with_name(path.name + ".txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(combined, indent=2))
        print(f"Combined data saved to {path}")
    return combined


def replot_combined(*datasets, allow_setting_mismatch=False, save_path=None, save_png=None):
    """combine_raw_data + replot in one call:
        replot_combined(path_1, path_2)
    Returns (combined, proc, fig)."""
    combined = combine_raw_data(
        *datasets, allow_setting_mismatch=allow_setting_mismatch, save_path=save_path
    )
    proc, fig = replot(combined, save_png=save_png)
    return combined, proc, fig


# endregion

if __name__ == "__main__":
    kpl.init_kplotlib()

    # Replot a saved scan: the final file or any per-run snapshot. Either paste
    # the path printed as "Saved data to ..." / "[per-run save] ...":
    # replot(r"C:\path\to\2026_11_05-...-confocal_tisapph_pol_readout_scan-(DenseNV).txt")
    # ...or load it the usual way and pass the dict:
    # data = dm.get_raw_data(file_stem="2026_11_05-...-(DenseNV)")
    # replot(data)

    # Combine two (or more) scans and replot, e.g. more runs or longer readouts:
    # replot(r"G:\nvdata\pc_cryo\branch_master\confocal_tisapph_pol_readout_scan\2026_11\2026_11_04-18_29_53-_DenseNV_-no_1ns_readout")
    replot_combined(r"G:\nvdata\pc_cryo\branch_master\confocal_tisapph_pol_readout_scan\2026_11\2026_11_04-18_29_53-_DenseNV_-no_1ns_readout.txt",
                    r"G:\nvdata\pc_cryo\branch_master\confocal_tisapph_pol_readout_scan\2026_11\2026_11_05-16_56_18-DenseNV-combined_100runs-no_200ns_readout.txt")
    # or keep the combined data as its own file:
    # combined = combine_raw_data(path_1, path_2, save_path=r"C:\path\to\combined.txt")
    # replot(combined)

    plt.show(block=True)