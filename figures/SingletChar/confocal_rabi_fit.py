# # -*- coding: utf-8 -*-
# """
# Fitting program for Single-NV / single-pixel Rabi sweep without base routine.

# Creator: chemistatcode
# Created on: March 31st, 2026
# """

# import json
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.optimize import curve_fit
# from pathlib import Path


# def rabi_oscillation(t, amp, freq, phase, decay, offset):
#     """Damped cosine function for Rabi oscillations."""
#     return amp * np.exp(-t / decay) * np.cos(2 * np.pi * freq * t + phase) + offset


# def load_data(data_dir, base_name):
#     """Load Rabi data, trying analysis npz first, then proc JSON, then raw JSON."""
#     data_dir = Path(data_dir)

#     # Option 1: analysis npz (saved by updated confocal_rabi.py)
#     analysis_npz = data_dir / f"{base_name}-analysis.npz"
#     if analysis_npz.exists():
#         npz = np.load(analysis_npz)
#         print(f"Loaded from {analysis_npz.name}")
#         return npz["taus_ns"], npz["norm"]

#     # Option 2: proc JSON (saved by updated confocal_rabi.py)
#     proc_txt = data_dir / f"{base_name}-proc.txt"
#     if proc_txt.exists():
#         with open(proc_txt, "r") as f:
#             proc = json.load(f)
#         print(f"Loaded from {proc_txt.name}")
#         return np.array(proc["tau_ns_list"]), np.array(proc["norm"])

#     # Option 3: raw JSON with inline sig_counts/ref_counts
#     raw_txt = data_dir / f"{base_name}.txt"
#     with open(raw_txt, "r") as f:
#         raw = json.load(f)
#     taus = np.array(raw.get("tau_ns_list", raw.get("taus_ns")), dtype=float)
#     # Try pre-computed norm first
#     if "norm" in raw:
#         norm = np.array(raw["norm"], dtype=float)
#         if np.any(np.isfinite(norm)):
#             print(f"Loaded norm from {raw_txt.name}")
#             return taus, norm
#     # Fall back to raw counts
#     sig = np.array(raw["sig_counts"], dtype=float)
#     ref = np.array(raw["ref_counts"], dtype=float)
#     # Drop incomplete runs (all-NaN rows)
#     valid = ~np.all(np.isnan(sig), axis=1)
#     sig_avg = np.nanmean(sig[valid], axis=0)
#     ref_avg = np.nanmean(ref[valid], axis=0)
#     norm = sig_avg / ref_avg
#     print(f"Loaded raw counts from {raw_txt.name}, {valid.sum()} valid runs")
#     return taus, norm

# #region File Input
# def main():
#     data_dir = r"G:\nvdata\pc_cryo\branch_master\confocal_rabi\2026_08"
#     base_name = "2026_08_14-19_24_12-(Wu)"

#     taus_ns, counts = load_data(data_dir, base_name)

#     # Drop any NaN/Inf points
#     valid = np.isfinite(counts)
#     taus_ns = taus_ns[valid]
#     counts = counts[valid]

#     if len(counts) == 0:
#         print("ERROR: No valid data points found. Check the data file.")
#         return

#     print(f"Fitting {len(counts)} data points")

#     # Initial parameter guesses
#     offset_guess = np.mean(counts)
#     amp_guess = (np.max(counts) - np.min(counts)) / 2.0

#     counts_zero_mean = counts - offset_guess
#     fft_vals = np.fft.rfft(counts_zero_mean)
#     fft_freqs = np.fft.rfftfreq(len(taus_ns), d=(taus_ns[1] - taus_ns[0]))
#     freq_guess = fft_freqs[np.argmax(np.abs(fft_vals[1:])) + 1]

#     if freq_guess == 0:
#         freq_guess = 1.0 / (taus_ns[-1] - taus_ns[0])

#     decay_guess = taus_ns[-1] / 2.0
#     phase_guess = 0.0

#     p0 = [amp_guess, freq_guess, phase_guess, decay_guess, offset_guess]
#     bounds = (
#         [0, 0, -2 * np.pi, 0, -np.inf],
#         [np.inf, np.inf, 2 * np.pi, np.inf, np.inf],
#     )

#     # Fit
#     try:
#         popt, pcov = curve_fit(rabi_oscillation, taus_ns, counts, p0=p0, bounds=bounds)
#         fit_y = rabi_oscillation(taus_ns, *popt)

#         # Goodness-of-fit
#         ss_res = np.sum((counts - fit_y) ** 2)
#         ss_tot = np.sum((counts - np.mean(counts)) ** 2)
#         r_squared = 1.0 - (ss_res / ss_tot)
#         dof = len(counts) - len(popt)
#         red_chi_sq = ss_res / dof
#         residuals = counts - fit_y
#         fit_success = True

#     except Exception as e:
#         print(f"Fit failed: {e}")
#         popt = p0
#         fit_y = rabi_oscillation(taus_ns, *popt)
#         residuals = counts - fit_y
#         r_squared = None
#         red_chi_sq = None
#         fit_success = False

#     # Terminal output
#     amp_fit, freq_fit, phase_fit, decay_fit, offset_fit = popt
#     rabi_period = 1.0 / freq_fit
#     pi_pulse = rabi_period / 2.0

#     print("\n" + "=" * 50)
#     print("RABI OSCILLATION FIT RESULTS")
#     print("=" * 50)
#     print(f"  Amplitude:       {amp_fit:.6f}")
#     print(f"  Frequency:       {freq_fit:.6f} GHz  ({freq_fit * 1000:.2f} MHz)")
#     print(f"  Phase:           {phase_fit:.4f} rad")
#     print(f"  Decay (T2*):     {decay_fit:.2f} ns")
#     print(f"  Offset:          {offset_fit:.6f}")
#     print("-" * 50)
#     print(f"  Rabi Period (1st oscillation): {rabi_period:.2f} ns")
#     print(f"  Pi-pulse time:                 {pi_pulse:.2f} ns")
#     if fit_success:
#         print(f"  R-squared:                     {r_squared:.6f}")
#         print(f"  Reduced chi-squared:           {red_chi_sq:.2e}")
#     print("=" * 50 + "\n")

#     # Plotting: two-panel figure
#     fig, (ax_main, ax_res) = plt.subplots(
#         2, 1, figsize=(9, 7), sharex=True,
#         gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
#     )

#     # Top panel: data + fit
#     ax_main.plot(
#         taus_ns, counts, "o", markersize=4, label="Data", color="navy", alpha=0.7
#     )
#     t_smooth = np.linspace(taus_ns[0], taus_ns[-1], 500)
#     ax_main.plot(
#         t_smooth, rabi_oscillation(t_smooth, *popt), "-",
#         label="Damped Rabi Fit", linewidth=2, color="darkorange",
#     )
#     ax_main.set_ylabel("Normalized Contrast")
#     ax_main.set_title("Confocal Rabi Oscillation")
#     ax_main.legend(loc="upper right")
#     ax_main.grid(True, linestyle="--", alpha=0.5)

#     if fit_success:
#         annotation = (
#             f"$f$ = {freq_fit * 1000:.1f} MHz\n"
#             f"$T_{{\\mathrm{{Rabi}}}}$ = {rabi_period:.1f} ns\n"
#             f"$\\pi$-pulse = {pi_pulse:.1f} ns\n"
#             f"$\\tau_{{decay}}$ = {decay_fit:.0f} ns\n"
#             f"$R^2$ = {r_squared:.4f}"
#         )
#         ax_main.text(
#             0.02, 0.02, annotation, transform=ax_main.transAxes,
#             fontsize=9, verticalalignment="bottom",
#             bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.8),
#         )

#     # Bottom panel: residuals
#     ax_res.plot(
#         taus_ns, residuals, "o", markersize=3, color="steelblue", alpha=0.7
#     )
#     ax_res.axhline(0, color="black", linewidth=0.8, linestyle="-")
#     ax_res.set_xlabel("Microwave Pulse Duration (ns)")
#     ax_res.set_ylabel("Residuals")
#     ax_res.grid(True, linestyle="--", alpha=0.5)

#     plt.tight_layout()
#     plt.show()


# if __name__ == "__main__":
#     main()







#### Jordan's version below!!!!!



# # -*- coding: utf-8 -*-
# """
# Robust fitting program for Single-NV / single-pixel Rabi sweep.

# Key changes vs. the original:
#   * Time is handled in microseconds, frequency in MHz, decay as a RATE (1/us).
#     -> every fit parameter is O(1), so the Jacobian is well conditioned.
#     -> "no decay" is rate = 0, a reachable boundary, not infinity.
#   * Taus are sorted before anything else.
#   * Frequency guess comes from a Lomb-Scargle-style periodogram that does NOT
#     assume uniform sampling (the old FFT used dt = taus[1]-taus[0], which is
#     wrong after NaN removal or if the tau order was randomized).
#   * Initialization is a 2D grid scan over (freq, rate) only.  For fixed
#     (freq, rate) the model is LINEAR in (A_cos, A_sin, offset), so those are
#     solved exactly by least squares.  This removes the amp/phase degeneracy
#     and almost all local minima.
#   * Proper reduced chi-squared using a noise estimate from successive
#     differences, plus 1-sigma parameter uncertainties.

# Original creator: chemistatcode
# """

# import json
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.optimize import curve_fit
# from pathlib import Path


# # ----------------------------------------------------------------------------
# # Model.  t in us, freq in MHz, rate in 1/us  (MHz * us = dimensionless, good)
# # ----------------------------------------------------------------------------
# def rabi_oscillation(t, amp, freq, phase, rate, offset):
#     """Damped cosine.  amp may be any sign; rate >= 0 (rate = 0 -> no decay)."""
#     return amp * np.exp(-rate * t) * np.cos(2 * np.pi * freq * t + phase) + offset


# # ----------------------------------------------------------------------------
# # Data loading (unchanged logic, just tidied)
# # ----------------------------------------------------------------------------
# def load_data(data_dir, base_name):
#     data_dir = Path(data_dir)

#     analysis_npz = data_dir / f"{base_name}-analysis.npz"
#     if analysis_npz.exists():
#         npz = np.load(analysis_npz)
#         print(f"Loaded from {analysis_npz.name}")
#         return np.asarray(npz["taus_ns"], float), np.asarray(npz["norm"], float)

#     proc_txt = data_dir / f"{base_name}-proc.txt"
#     if proc_txt.exists():
#         with open(proc_txt, "r") as f:
#             proc = json.load(f)
#         print(f"Loaded from {proc_txt.name}")
#         return np.array(proc["tau_ns_list"], float), np.array(proc["norm"], float)

#     raw_txt = data_dir / f"{base_name}.txt"
#     with open(raw_txt, "r") as f:
#         raw = json.load(f)
#     taus = np.array(raw.get("tau_ns_list", raw.get("taus_ns")), dtype=float)

#     if "norm" in raw:
#         norm = np.array(raw["norm"], dtype=float)
#         if np.any(np.isfinite(norm)):
#             print(f"Loaded norm from {raw_txt.name}")
#             return taus, norm

#     sig = np.array(raw["sig_counts"], dtype=float)
#     ref = np.array(raw["ref_counts"], dtype=float)
#     valid = ~np.all(np.isnan(sig), axis=1)
#     sig_avg = np.nanmean(sig[valid], axis=0)
#     ref_avg = np.nanmean(ref[valid], axis=0)
#     print(f"Loaded raw counts from {raw_txt.name}, {valid.sum()} valid runs")
#     return taus, sig_avg / ref_avg


# # ----------------------------------------------------------------------------
# # Frequency estimate that tolerates non-uniform / unsorted sampling
# # ----------------------------------------------------------------------------
# def periodogram_freqs(t, y, n_keep=5):
#     """Return the n_keep strongest candidate frequencies (MHz) for t in us."""
#     span = t[-1] - t[0]
#     dt_min = np.min(np.diff(t))
#     f_lo = 0.5 / span                     # at least half a period across the sweep
#     f_hi = 0.5 / dt_min                   # Nyquist from the tightest spacing
#     freqs = np.linspace(f_lo, f_hi, 4000)

#     yz = y - np.mean(y)
#     # Simple least-squares periodogram (equivalent to Lomb-Scargle power here)
#     power = np.empty_like(freqs)
#     for i, f in enumerate(freqs):
#         c = np.cos(2 * np.pi * f * t)
#         s = np.sin(2 * np.pi * f * t)
#         c -= c.mean()
#         s -= s.mean()
#         power[i] = (yz @ c) ** 2 / (c @ c) + (yz @ s) ** 2 / (s @ s)

#     # local maxima, strongest first
#     is_peak = np.r_[False, (power[1:-1] > power[:-2]) & (power[1:-1] > power[2:]), False]
#     peaks = np.flatnonzero(is_peak)
#     if peaks.size == 0:
#         return freqs[[np.argmax(power)]]
#     peaks = peaks[np.argsort(power[peaks])[::-1]]
#     return freqs[peaks[:n_keep]]


# # ----------------------------------------------------------------------------
# # Grid scan over (freq, rate); linear solve for (A_cos, A_sin, offset)
# # ----------------------------------------------------------------------------
# def best_start(t, y, freq_candidates, rate_candidates):
#     best = None
#     for f in freq_candidates:
#         for r in rate_candidates:
#             env = np.exp(-r * t)
#             M = np.column_stack([env * np.cos(2 * np.pi * f * t),
#                                  env * np.sin(2 * np.pi * f * t),
#                                  np.ones_like(t)])
#             coef, *_ = np.linalg.lstsq(M, y, rcond=None)
#             sse = np.sum((y - M @ coef) ** 2)
#             if best is None or sse < best[0]:
#                 a_cos, a_sin, off = coef
#                 amp = np.hypot(a_cos, a_sin)
#                 phase = np.arctan2(-a_sin, a_cos)   # A cos(wt + phi) expansion
#                 best = (sse, [amp, f, phase, r, off])
#     return best[1]


# def main():
#     data_dir = r"G:\nvdata\pc_cryo\branch_master\confocal_rabi_pd\2026_08"
#     base_name = "2026_08_19-21_01_16-(DenseNV)"

#     taus_ns, counts = load_data(data_dir, base_name)

#     # --- clean: drop non-finite, then SORT (critical for the frequency scan) --
#     good = np.isfinite(taus_ns) & np.isfinite(counts)
#     taus_ns, counts = taus_ns[good], counts[good]
#     order = np.argsort(taus_ns)
#     taus_ns, counts = taus_ns[order], counts[order]

#     if taus_ns.size < 6:
#         print("ERROR: not enough valid data points.")
#         return
#     print(f"Fitting {taus_ns.size} data points "
#           f"({taus_ns[0]:.0f} - {taus_ns[-1]:.0f} ns)")

#     t = taus_ns / 1000.0          # us

#     # --- initialization -------------------------------------------------------
#     span = t[-1] - t[0]
#     freq_cands = periodogram_freqs(t, counts, n_keep=5)
#     # rate = 0 means "no decay at all" and MUST be in the list
#     rate_cands = np.r_[0.0, np.array([4.0, 2.0, 1.0, 0.5]) / span]
#     p0 = best_start(t, counts, freq_cands, rate_cands)
#     print(f"Start guess: f = {p0[1]*1000:.1f} MHz(kHz-scale {p0[1]:.3f} MHz), "
#           f"rate = {p0[3]:.3f} /us, amp = {p0[0]:.4f}")

#     span_amp = np.ptp(counts)
#     bounds = (
#         [0.0,           freq_cands.min() * 0.3, -np.pi, 0.0,  counts.min() - span_amp],
#         [5 * span_amp,  freq_cands.max() * 1.5,  np.pi, 20.0 / span,
#                                                         counts.max() + span_amp],
#     )
#     p0 = np.clip(p0, bounds[0], bounds[1])

#     # --- fit ------------------------------------------------------------------
#     fit_success = True
#     try:
#         popt, pcov = curve_fit(rabi_oscillation, t, counts, p0=p0,
#                                bounds=bounds, x_scale="jac", maxfev=200000)
#         perr = np.sqrt(np.diag(pcov))
#     except Exception as e:
#         print(f"Fit failed: {e}")
#         popt, perr, fit_success = np.asarray(p0), np.full(5, np.nan), False

#     fit_y = rabi_oscillation(t, *popt)
#     residuals = counts - fit_y

#     # noise estimate from successive differences (robust to the oscillation)
#     sigma = np.std(np.diff(counts)) / np.sqrt(2.0)
#     dof = max(counts.size - popt.size, 1)
#     red_chi_sq = np.sum((residuals / sigma) ** 2) / dof
#     ss_tot = np.sum((counts - counts.mean()) ** 2)
#     r_squared = 1.0 - np.sum(residuals ** 2) / ss_tot

#     amp, freq, phase, rate, offset = popt
#     rabi_period_ns = 1000.0 / freq
#     pi_pulse_ns = rabi_period_ns / 2.0
#     decay_ns = 1000.0 / rate if rate > 0 else np.inf

#     print("\n" + "=" * 56)
#     print("RABI OSCILLATION FIT RESULTS")
#     print("=" * 56)
#     print(f"  Amplitude:        {amp:.6f} +/- {perr[0]:.6f}")
#     print(f"  Frequency:        {freq:.4f} +/- {perr[1]:.4f} MHz")
#     print(f"  Phase:            {phase:.4f} +/- {perr[2]:.4f} rad")
#     print(f"  Decay rate:       {rate:.4f} +/- {perr[3]:.4f} /us")
#     if np.isfinite(decay_ns):
#         print(f"  -> T_Rabi:        {decay_ns:.0f} ns")
#     else:
#         print(f"  -> T_Rabi:        not resolved (rate pinned at 0)")
#     print(f"  Offset:           {offset:.6f} +/- {perr[4]:.6f}")
#     print("-" * 56)
#     print(f"  Rabi period:      {rabi_period_ns:.2f} ns")
#     print(f"  Pi-pulse time:    {pi_pulse_ns:.2f} ns")
#     print(f"  R-squared:        {r_squared:.4f}")
#     print(f"  Reduced chi^2:    {red_chi_sq:.2f}   (sigma_est = {sigma:.4f})")
#     if np.isfinite(perr[3]) and rate < 2 * perr[3]:
#         print("  NOTE: decay is consistent with zero over this tau range --")
#         print("        extend the sweep before quoting a T_Rabi.")
#     print("=" * 56 + "\n")

#     # --- plot -----------------------------------------------------------------
#     fig, (ax_main, ax_res) = plt.subplots(
#         2, 1, figsize=(9, 7), sharex=True,
#         gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})

#     ax_main.errorbar(taus_ns, counts, yerr=sigma, fmt="o", ms=4, color="navy",
#                      alpha=0.75, elinewidth=0.8, capsize=2, label="Data")
#     t_smooth = np.linspace(0.0, t[-1], 800)
#     ax_main.plot(t_smooth * 1000, rabi_oscillation(t_smooth, *popt), "-",
#                  lw=2, color="darkorange", label="Damped Rabi fit")
#     ax_main.set_ylabel("Normalized Contrast")
#     ax_main.set_title("Confocal Rabi Oscillation")
#     ax_main.legend(loc="upper right")
#     ax_main.grid(True, ls="--", alpha=0.5)

#     decay_str = (f"{decay_ns:.0f} ns" if np.isfinite(decay_ns) else r"$\infty$")
#     ax_main.text(0.02, 0.02,
#                  f"$f$ = {freq:.2f} MHz\n"
#                  f"$T_{{\\mathrm{{Rabi}}}}$ = {rabi_period_ns:.1f} ns\n"
#                  f"$\\pi$-pulse = {pi_pulse_ns:.1f} ns\n"
#                  f"$\\tau_{{decay}}$ = {decay_str}\n"
#                  f"$R^2$ = {r_squared:.4f}",
#                  transform=ax_main.transAxes, fontsize=9, va="bottom",
#                  bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.85))

#     ax_res.plot(taus_ns, residuals, "o", ms=3, color="steelblue", alpha=0.75)
#     ax_res.axhline(0, color="black", lw=0.8)
#     ax_res.axhspan(-sigma, sigma, color="gray", alpha=0.2)
#     ax_res.set_xlabel("Microwave Pulse Duration (ns)")
#     ax_res.set_ylabel("Residuals")
#     ax_res.grid(True, ls="--", alpha=0.5)

#     plt.tight_layout()
#     plt.show()


# if __name__ == "__main__":
#     main()





#### below is the rabi fitting code for pd + keithley

# -*- coding: utf-8 -*-
"""
Robust fitting program for Single-NV / single-pixel Rabi sweep.

Handles both the APD routine (sig_counts / ref_counts) and the photodiode
routine (sig_v / ref_v), and reports the available keys instead of raising a
bare KeyError if it finds neither.

Units: time in microseconds, frequency in MHz, decay as a RATE (1/us), so
every fit parameter is O(1) and "no decay" is rate = 0 rather than infinity.

Original creator: chemistatcode
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from pathlib import Path


# ----------------------------------------------------------------------------
# Model.  t in us, freq in MHz, rate in 1/us  (MHz * us = dimensionless, good)
# ----------------------------------------------------------------------------
def rabi_oscillation(t, amp, freq, phase, rate, offset):
    """Damped cosine.  rate >= 0 (rate = 0 -> no decay)."""
    return amp * np.exp(-rate * t) * np.cos(2 * np.pi * freq * t + phase) + offset


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def load_data(data_dir, base_name):
    data_dir = Path(data_dir)

    # Option 1: analysis npz
    analysis_npz = data_dir / f"{base_name}-analysis.npz"
    if analysis_npz.exists():
        npz = np.load(analysis_npz)
        print(f"Loaded from {analysis_npz.name}")
        return np.asarray(npz["taus_ns"], float), np.asarray(npz["norm"], float)

    # Option 2: proc JSON
    proc_txt = data_dir / f"{base_name}-proc.txt"
    if proc_txt.exists():
        with open(proc_txt, "r") as f:
            proc = json.load(f)
        print(f"Loaded from {proc_txt.name}")
        return np.array(proc["tau_ns_list"], float), np.array(proc["norm"], float)

    # Option 3: raw JSON
    raw_txt = data_dir / f"{base_name}.txt"
    with open(raw_txt, "r") as f:
        raw = json.load(f)

    def pick(*names):
        """First present, non-null key from names, as a float array."""
        for n in names:
            if raw.get(n) is not None:
                return np.array(raw[n], dtype=float)
        return None

    taus = pick("tau_ns_list", "taus_ns", "taus", "tau_list")
    if taus is None:
        raise KeyError(f"No tau array in {raw_txt.name}. Keys: {sorted(raw)}")

    # Pre-computed norm, if the routine saved one
    norm = pick("norm", "norm_avg", "normalized_counts")
    if norm is not None and np.any(np.isfinite(norm)):
        print(f"Loaded norm from {raw_txt.name}")
        return taus, norm

    # Fall back to raw sig/ref.  Photodiode routines (confocal_rabi_pd) use
    # sig_v / ref_v in volts; APD routines use sig_counts / ref_counts.
    sig = pick("sig_v", "sig_counts", "sig_voltages", "sig_counts_list", "sig")
    ref = pick("ref_v", "ref_counts", "ref_voltages", "ref_counts_list", "ref")
    if sig is None or ref is None:
        raise KeyError(
            f"No usable signal/reference arrays in {raw_txt.name}.\n"
            f"Available keys: {sorted(raw)}"
        )

    if sig.ndim == 1:  # already averaged over runs
        print(f"Loaded pre-averaged sig/ref from {raw_txt.name}")
        return taus, sig / ref

    valid = ~np.all(np.isnan(sig), axis=1)  # drop incomplete runs
    if not valid.any():
        raise ValueError(f"All runs in {raw_txt.name} are NaN -- aborted acquisition?")
    sig_avg = np.nanmean(sig[valid], axis=0)
    ref_avg = np.nanmean(ref[valid], axis=0)
    print(f"Loaded raw sig/ref from {raw_txt.name}, "
          f"{valid.sum()}/{sig.shape[0]} valid runs")
    return taus, sig_avg / ref_avg


# ----------------------------------------------------------------------------
# Frequency estimate that tolerates non-uniform / unsorted sampling
# ----------------------------------------------------------------------------
def periodogram_freqs(t, y, n_keep=5):
    """Return the n_keep strongest candidate frequencies (MHz) for t in us."""
    span = t[-1] - t[0]
    dt_min = np.min(np.diff(t))
    f_lo = 0.5 / span                     # at least half a period across the sweep
    f_hi = 0.5 / dt_min                   # Nyquist from the tightest spacing
    freqs = np.linspace(f_lo, f_hi, 4000)

    yz = y - np.mean(y)
    power = np.empty_like(freqs)
    for i, f in enumerate(freqs):
        c = np.cos(2 * np.pi * f * t)
        s = np.sin(2 * np.pi * f * t)
        c -= c.mean()
        s -= s.mean()
        power[i] = (yz @ c) ** 2 / (c @ c) + (yz @ s) ** 2 / (s @ s)

    is_peak = np.r_[False,
                    (power[1:-1] > power[:-2]) & (power[1:-1] > power[2:]),
                    False]
    peaks = np.flatnonzero(is_peak)
    if peaks.size == 0:
        return freqs[[np.argmax(power)]]
    peaks = peaks[np.argsort(power[peaks])[::-1]]
    return freqs[peaks[:n_keep]]


# ----------------------------------------------------------------------------
# Grid scan over (freq, rate); linear solve for (A_cos, A_sin, offset)
# ----------------------------------------------------------------------------
def best_start(t, y, freq_candidates, rate_candidates):
    best = None
    for f in freq_candidates:
        for r in rate_candidates:
            env = np.exp(-r * t)
            M = np.column_stack([env * np.cos(2 * np.pi * f * t),
                                 env * np.sin(2 * np.pi * f * t),
                                 np.ones_like(t)])
            coef, *_ = np.linalg.lstsq(M, y, rcond=None)
            sse = np.sum((y - M @ coef) ** 2)
            if best is None or sse < best[0]:
                a_cos, a_sin, off = coef
                amp = np.hypot(a_cos, a_sin)
                phase = np.arctan2(-a_sin, a_cos)   # A cos(wt + phi) expansion
                best = (sse, [amp, f, phase, r, off])
    return best[1]


# ----------------------------------------------------------------------------
#region File Input
# ----------------------------------------------------------------------------
def main():
    data_dir = r"G:\nvdata\pc_cryo\branch_master\confocal_rabi\2026_12"
    base_name = "2026_12_06-16_01_39-(DenseNV)"

    taus_ns, counts = load_data(data_dir, base_name)

    # --- clean: drop non-finite, then SORT (critical for the frequency scan) --
    good = np.isfinite(taus_ns) & np.isfinite(counts)
    taus_ns, counts = taus_ns[good], counts[good]
    order = np.argsort(taus_ns)
    taus_ns, counts = taus_ns[order], counts[order]

    if taus_ns.size < 6:
        print("ERROR: not enough valid data points.")
        return
    print(f"Fitting {taus_ns.size} data points "
          f"({taus_ns[0]:.0f} - {taus_ns[-1]:.0f} ns)")

    t = taus_ns / 1000.0          # us

    # --- initialization -------------------------------------------------------
    span = t[-1] - t[0]
    freq_cands = periodogram_freqs(t, counts, n_keep=5)
    # rate = 0 means "no decay at all" and MUST be in the list
    rate_cands = np.r_[0.0, np.array([4.0, 2.0, 1.0, 0.5]) / span]
    p0 = best_start(t, counts, freq_cands, rate_cands)
    print(f"Start guess: f = {p0[1]:.3f} MHz, "
          f"rate = {p0[3]:.3f} /us, amp = {p0[0]:.5f}")

    span_amp = np.ptp(counts)
    bounds = (
        [0.0,          freq_cands.min() * 0.3, -np.pi, 0.0, counts.min() - span_amp],
        [5 * span_amp, freq_cands.max() * 1.5,  np.pi, 20.0 / span,
                                                       counts.max() + span_amp],
    )
    p0 = np.clip(p0, bounds[0], bounds[1])

    # --- fit ------------------------------------------------------------------
    fit_success = True
    try:
        popt, pcov = curve_fit(rabi_oscillation, t, counts, p0=p0,
                               bounds=bounds, x_scale="jac", maxfev=200000)
        perr = np.sqrt(np.diag(pcov))
    except Exception as e:
        print(f"Fit failed: {e}")
        popt, perr, fit_success = np.asarray(p0), np.full(5, np.nan), False

    fit_y = rabi_oscillation(t, *popt)
    residuals = counts - fit_y

    # noise estimate from successive differences (robust to the oscillation)
    sigma = np.std(np.diff(counts)) / np.sqrt(2.0)
    dof = max(counts.size - popt.size, 1)
    red_chi_sq = np.sum((residuals / sigma) ** 2) / dof
    ss_tot = np.sum((counts - counts.mean()) ** 2)
    r_squared = 1.0 - np.sum(residuals ** 2) / ss_tot

    amp, freq, phase, rate, offset = popt
    rabi_period_ns = 1000.0 / freq
    pi_pulse_ns = rabi_period_ns / 2.0
    decay_ns = 1000.0 / rate if rate > 0 else np.inf

    print("\n" + "=" * 56)
    print("RABI OSCILLATION FIT RESULTS")
    print("=" * 56)
    print(f"  Amplitude:        {amp:.6f} +/- {perr[0]:.6f}")
    print(f"  Frequency:        {freq:.4f} +/- {perr[1]:.4f} MHz")
    print(f"  Phase:            {phase:.4f} +/- {perr[2]:.4f} rad")
    print(f"  Decay rate:       {rate:.4f} +/- {perr[3]:.4f} /us")
    if np.isfinite(decay_ns):
        print(f"  -> T_Rabi:        {decay_ns:.0f} ns")
    else:
        print("  -> T_Rabi:        not resolved (rate pinned at 0)")
    print(f"  Offset:           {offset:.6f} +/- {perr[4]:.6f}")
    print("-" * 56)
    print(f"  Rabi period:      {rabi_period_ns:.2f} ns")
    print(f"  Pi-pulse time:    {pi_pulse_ns:.2f} ns")
    print(f"  R-squared:        {r_squared:.4f}")
    print(f"  Reduced chi^2:    {red_chi_sq:.2f}   (sigma_est = {sigma:.5f})")
    if not fit_success:
        print("  NOTE: optimizer failed -- values above are the START GUESS.")
    if np.isfinite(perr[3]) and rate < 2 * perr[3]:
        print("  NOTE: decay is consistent with zero over this tau range --")
        print("        extend the sweep before quoting a T_Rabi.")
    print("=" * 56 + "\n")

    # --- plot -----------------------------------------------------------------
    fig, (ax_main, ax_res) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})

    ax_main.errorbar(taus_ns, counts, yerr=sigma, fmt="o", ms=4, color="navy",
                     alpha=0.75, elinewidth=0.8, capsize=2, label="Data")
    t_smooth = np.linspace(0.0, t[-1], 800)
    ax_main.plot(t_smooth * 1000, rabi_oscillation(t_smooth, *popt), "-",
                 lw=2, color="darkorange", label="Damped Rabi fit")
    ax_main.set_ylabel("Normalized Contrast")
    ax_main.set_title("Confocal Rabi Oscillation")
    ax_main.legend(loc="upper right")
    ax_main.grid(True, ls="--", alpha=0.5)

    decay_str = (f"{decay_ns:.0f} ns" if np.isfinite(decay_ns) else r"$\infty$")
    ax_main.text(0.02, 0.02,
                 f"$f$ = {freq:.2f} MHz\n"
                 f"$T_{{\\mathrm{{Rabi}}}}$ = {rabi_period_ns:.1f} ns\n"
                 f"$\\pi$-pulse = {pi_pulse_ns:.1f} ns\n"
                 f"$\\tau_{{decay}}$ = {decay_str}\n"
                 f"$R^2$ = {r_squared:.4f}",
                 transform=ax_main.transAxes, fontsize=9, va="bottom",
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.85))

    ax_res.plot(taus_ns, residuals, "o", ms=3, color="steelblue", alpha=0.75)
    ax_res.axhline(0, color="black", lw=0.8)
    ax_res.axhspan(-sigma, sigma, color="gray", alpha=0.2)
    ax_res.set_xlabel("Microwave Pulse Duration (ns)")
    ax_res.set_ylabel("Residuals")
    ax_res.grid(True, ls="--", alpha=0.5)

    fig.subplots_adjust(left=0.10, right=0.97, top=0.94, bottom=0.08, hspace=0.05)
    plt.show()


if __name__ == "__main__":
    main()