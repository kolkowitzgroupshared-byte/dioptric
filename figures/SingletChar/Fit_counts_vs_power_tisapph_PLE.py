# """
# fit_counts_vs_power

# Fits the count rate against power from Tisapph_counts_vs_power runs, to tell
# a one-photon process (rate linear in power, e.g. anti-Stokes excitation) from
# a two-photon one (rate quadratic in power). Runs taken the same way (same
# wavelength and leak calibration) can be stacked: their points are pooled into
# one fit, and each run keeps its own marker on the plot.

# Models, each with an offset B for counts that don't depend on the power:
#     linear                 B + a P
#     quadratic              B + c P^2
#     power law              A P^n          (no offset: the log-log slope)
#     one-photon saturation  B + Rs P / (P + Ps)
#     two-photon saturation  B + Rs P^2 / (P^2 + Ps^2)
# The two saturation models are the fair pair: both bend over at high power,
# so neither wins on the bend alone.

# And two checks that need no model:
#   * the local exponent, d lnR / d lnP between neighbouring points of each
#     run: 1 for a one-photon process and 2 for a two-photon one at low power,
#     dropping as either saturates;
#   * the exponent within the points: during each count the locked power still
#     wanders by a fraction of a percent, and how strongly the counts follow
#     it is the same exponent, measured without comparing different points.
#     Pooled over the runs.

# Each fit weights the points by their error bars, the runs' block errors.
# How well it fits is R^2 = 1 - SS_res / SS_tot: SS_res sums the squared
# misses, data minus model, and SS_tot the squared deviations of the data from
# their mean, so R^2 is the fraction of the data's spread the model accounts
# for, and 1 is perfect. Data that rise smoothly give every model a high R^2,
# so models differ in the last digits; R^2 is printed with enough of them to
# show 1 - R^2, the part left unexplained, to two significant figures. The
# adjusted R^2, 1 - (1 - R^2)(N - 1)/(N - k) for N points and k parameters,
# charges each model for its parameters, so a model can't win just by being
# more flexible; the highest one is the best fit.

# MERGING RUNS, AND DROPPING BAD POINTS
# -------------------------------------
# Any number of runs can go in together, finished or crashed partway, at any
# wavelengths and powers. The points dropped are exactly the routine's red
# crosses: those whose lock didn't end "ok" (unless require_ok is False),
# plus any you list in exclude as (wavelength in nm, target in mW). Each is
# printed with the reason; every other point is kept, as the routine shows
# it. Repeats stay in too: two scans of 735 nm at 8 mW give two points, both
# fitted.

# A table gives, at every wavelength, the best model, its R^2, its typical
# miss and the power law's exponent, fitted with all the runs' points there.
# Then one figure. In its middle column, for every run and wavelength
# together, the two the routine draws on its right: the count rate against
# power, a colour per wavelength, and the map over wavelength and target
# power, the red crosses marked as in the routine (a map cell measured more
# than once shows the mean). On the left, the four fit panels below: at one
# wavelength (wavelength_nm, or the only one) all the models, as always; with
# several, every wavelength's best fit, power law, residuals and local
# exponents together, a colour each. In its right-hand column, the parameters
# of parameter_model (by default the one-photon saturation's B, Rs and Ps) and
# the power law's exponent n, fitted at each wavelength, against wavelength.
# Every model named, in the printouts and the legends, comes with its formula,
# R the count rate and P the power before the dichroic. No figure is saved;
# the points kept, the dropped ones and every fit go into <name>-fit.txt next
# to the first run.

# Runs merge best when taken the same way: a run on another day, with the NV
# less well focused, puts a second, lower curve at the same wavelength.

# dead_time_ns corrects the counts for the detector's dead time first
# (non-paralyzable, R / (1 - R tau)). At Mcps it bends the curve by several
# percent, so use the APD's spec before quoting a saturation power.

# TO RUN IT
# ---------
# Edit FOLDER and FILES at the bottom of this file and run it. FILES can hold
# run names in FOLDER (with or without .txt), wildcards such as
# "2026_10_29-22_*", full paths (which ignore FOLDER), or a folder, which
# takes every run in it, all merged. WAVELENGTH_NM picks the wavelengths for
# the four fit panels: None for all, a number, or a list. Or from a console:
#     import fit_counts_vs_power
#     fit_counts_vs_power.main(["2026_10_29-22_07_57-tisapph-counts-vs-power",
#                               "2026_10_29-22_29_37-tisapph-counts-vs-power"],
#                              folder=r"G:\nvdata\...\2026_10")
# or from a terminal, with full paths:
#     python fit_counts_vs_power.py G:\...\run_1.txt G:\...\run_2.txt
# compare_files takes further runs to draw as open circles and check against
# the best fit, without fitting them.
# """

# import json
# import sys
# from pathlib import Path

# import matplotlib.pyplot as plt
# import matplotlib.ticker as ticker
# import numpy as np
# from scipy.optimize import curve_fit

# # Bins for the within-point exponent, in s.
# WITHIN_BIN_S = 5.0

# # Markers for the stacked runs, in order.
# RUN_MARKERS = ("o", "s", "^", "D", "v", "P")


# def _linear(p, B, a):
#     return B + a * p


# def _quadratic(p, B, c):
#     return B + c * p**2


# def _power_law(p, A, n):
#     return A * p**n


# def _sat1(p, B, Rs, Ps):
#     return B + Rs * p / (p + Ps)


# def _sat2(p, B, Rs, Ps):
#     return B + Rs * p**2 / (p**2 + Ps**2)


# # name: (function, parameter names and units, starting guesses (P, R) -> list
# # of tries, colour). Saturation fits start from several Ps and keep the best.
# # Each model's formula, with R the count rate (kcps) and P the power before
# # the dichroic (mW): as text for the printouts, and as mathtext for the plots.
# FORMULAS = {
#     "linear": ("R = B + a P", r"$R = B + aP$"),
#     "quadratic": ("R = B + c P^2", r"$R = B + cP^2$"),
#     "power law": ("R = A P^n", r"$R = AP^n$"),
#     "one-photon saturation": ("R = B + Rs P / (P + Ps)",
#                               r"$R = B + R_s\,P/(P + P_s)$"),
#     "two-photon saturation": ("R = B + Rs P^2 / (P^2 + Ps^2)",
#                               r"$R = B + R_s\,P^2/(P^2 + P_s^2)$"),
# }

# # Other names accepted for a model, where one is chosen by name: a
# # one-photon process without saturation is the linear model, a two-photon
# # one the quadratic.
# ALIASES = {"one-photon": "linear", "two-photon": "quadratic"}

# MODELS = {
#     "linear": (_linear, ("B kcps", "a kcps/mW"),
#                lambda P, R: [np.polyfit(P, R, 1)[::-1]], "C0"),
#     "quadratic": (_quadratic, ("B kcps", "c kcps/mW^2"),
#                   lambda P, R: [np.polyfit(P**2, R, 1)[::-1]], "C3"),
#     "power law": (_power_law, ("A kcps", "n"),
#                   lambda P, R: [_log_slope_guess(P, R)], "C4"),
#     "one-photon saturation": (
#         _sat1, ("B kcps", "Rs kcps", "Ps mW"),
#         lambda P, R: [[0, R.max() * (1 + k), k * P.max()]
#                       for k in (0.5, 1, 3, 10)], "C2"),
#     "two-photon saturation": (
#         _sat2, ("B kcps", "Rs kcps", "Ps mW"),
#         lambda P, R: [[0, R.max() * (1 + k**2), k * P.max()]
#                       for k in (0.3, 0.6, 1, 3)], "C1"),
# }


# def _plain_log_ticks(axis, low, high):
#     """Ticks at 1, 2, 3, 5 times powers of ten, labelled as plain numbers."""
#     decades = 10.0 ** np.arange(np.floor(np.log10(low)),
#                                 np.ceil(np.log10(high)) + 1)
#     ticks = [m * d for d in decades for m in (1, 2, 3, 5)
#              if low <= m * d <= high]
#     axis.set_major_locator(ticker.FixedLocator(ticks))
#     axis.set_major_formatter(ticker.FormatStrFormatter("%g"))
#     axis.set_minor_formatter(ticker.NullFormatter())


# def _log_slope_guess(P, R):
#     n, ln_a = np.polyfit(np.log(P), np.log(R), 1)
#     return [np.exp(ln_a), n]


# def find_runs(entries, folder=""):
#     """The run files for entries: names in folder (with or without .txt),
#     wildcards in folder, full paths (which ignore folder), or folders, which
#     give every .txt run in them. A name that isn't found as a file is left
#     for the data manager to look up."""
#     entries = [entries] if isinstance(entries, (str, Path)) else list(entries)
#     if not entries:
#         raise ValueError("No runs given: put them in FILES at the bottom of "
#                          "this file, or pass them to main()")
#     found = []
#     for entry in entries:
#         path = Path(folder) / str(entry) if folder else Path(str(entry))
#         if any(c in path.name for c in "*?["):
#             matches = sorted(m for m in path.parent.glob(path.name)
#                              if m.suffix == ".txt")
#             if not matches:
#                 raise FileNotFoundError(f"No .txt runs match {path}")
#             found += matches
#         elif path.is_dir():
#             matches = sorted(path.glob("*.txt"))
#             if not matches:
#                 raise FileNotFoundError(f"No .txt runs in the folder {path}")
#             found += matches
#         elif path.is_file():
#             found.append(path)
#         elif Path(f"{path}.txt").is_file():
#             found.append(Path(f"{path}.txt"))
#         elif folder and not Path(folder).is_dir():
#             raise FileNotFoundError(f"The folder {folder} doesn't exist")
#         else:
#             found.append(entry)  # a name for the data manager
#     return found


# def run_wavelengths(run):
#     """Each point's wavelength: listed per point in runs that map several
#     wavelengths, and the run's one wavelength in runs from before that."""
#     n = len(run.get("power_w", []))
#     return np.broadcast_to(np.asarray(run.get("wavelength_nm", np.nan),
#                                       dtype=float), (n,))


# def _cut(run, keep):
#     """The run with only the points where keep is True."""
#     cut = dict(run, points=[p for p, k in zip(run["points"], keep) if k])
#     for key in ("wavelength_nm", "power_w", "power_std_w",
#                 "count_rate_kcps", "count_rate_err_kcps", "lock_status"):
#         if isinstance(run.get(key), list) and len(run[key]) == keep.size:
#             cut[key] = [v for v, k in zip(run[key], keep) if k]
#     return cut


# def select_wavelength(run, wavelength_nm):
#     """The run cut down to its points at wavelength_nm."""
#     return _cut(run, np.isclose(run_wavelengths(run), wavelength_nm,
#                                 atol=1e-3))


# def _num(value):
#     """A number from a data file, where JSON writes NaN as null."""
#     return np.nan if value is None else float(value)


# def clean_run(run, label, require_ok=True, exclude=()):
#     """The run without the points the routine marks with a red cross (a
#     lock that didn't end "ok", with require_ok) or listed in exclude as
#     (wavelength in nm, target in mW); and those points, each a dict with the
#     run, wavelength, target, power, count rate and why it was dropped. Every
#     other point is kept, as the routine shows it."""
#     keep, dropped = [], []
#     for point, nm in zip(run["points"], run_wavelengths(run)):
#         target_mw = round(1e3 * point["target_power_w"], 6)
#         why = []
#         if require_ok and point.get("lock_status", "ok") != "ok":
#             why.append(f"lock {point['lock_status']}")
#         if any(np.isclose(nm, x_nm, atol=1e-3)
#                and np.isclose(target_mw, x_mw, atol=1e-3)
#                for x_nm, x_mw in exclude):
#             why.append("excluded by hand")
#         keep.append(not why)
#         if why:
#             dropped.append({"run": label, "wavelength_nm": float(nm),
#                             "target_mw": target_mw,
#                             "power_mw": 1e3 * point["power_w"],
#                             "count_rate_kcps": point["count_rate_kcps"],
#                             "why": ", ".join(why)})
#     return _cut(run, np.array(keep, dtype=bool)), dropped


# def load_run(file):
#     """A saved run, from the path to its .txt file, or from its name through
#     the data manager."""
#     path = Path(str(file))
#     for candidate in (path, Path(f"{path}.txt")):
#         if candidate.is_file():
#             return json.loads(candidate.read_text(encoding="utf-8"))
#     try:
#         from utils import data_manager as dm  # names need the lab's setup
#     except ImportError:
#         raise FileNotFoundError(f"Can't find the run {file}") from None
#     return dm.get_raw_data(str(file))


# def _dead_time(R, sR, dead_time_ns):
#     """Count rates and errors (kcps) corrected for the detector's dead
#     time, non-paralyzable."""
#     if not dead_time_ns:
#         return R, sR
#     factor = 1 / (1 - np.asarray(R) * 1e3 * dead_time_ns * 1e-9)
#     return R * factor, sR * factor**2


# def _usable_errors(sR, R):
#     """Error bars to weight a fit with: a missing or zero one becomes the
#     median of the others, or 0.3 % of the rate if there are none."""
#     good = np.isfinite(sR) & (sR > 0)
#     if not good.any():
#         return 3e-3 * np.abs(R)
#     return np.where(good, sR, np.median(sR[good]))


# def rates(run, dead_time_ns=0.0):
#     """Power (mW), count rate and its error (kcps), sorted by power."""
#     P = 1e3 * np.asarray(run["power_w"], float)
#     R, sR = _dead_time(np.asarray(run["count_rate_kcps"], float),
#                        np.asarray(run["count_rate_err_kcps"], float),
#                        dead_time_ns)
#     sR = _usable_errors(sR, R)
#     order = np.argsort(P)
#     return P[order], R[order], sR[order]


# def fit_models(P, R, sR):
#     """Each model's best fit: parameters, errors, R^2 and adjusted R^2. None
#     where the fit doesn't converge."""
#     fits = {}
#     for name, (f, names, guesses, _) in MODELS.items():
#         k = len(names)
#         bounds = ((-np.inf, 0, 1e-9), (np.inf, np.inf, np.inf)) if k == 3 \
#             else (-np.inf, np.inf)
#         best = None
#         for p0 in guesses(P, R):
#             try:
#                 popt, pcov = curve_fit(f, P, R, p0=p0, sigma=sR,
#                                        absolute_sigma=False, bounds=bounds,
#                                        maxfev=50000)
#             except (RuntimeError, ValueError):
#                 continue
#             chi2 = float(np.sum(((R - f(P, *popt)) / sR) ** 2))
#             if best is None or chi2 < best["chi2"]:
#                 best = {"params": popt, "errors": np.sqrt(np.diag(pcov)),
#                         "chi2": chi2}
#         if best is not None:
#             miss = R - f(P, *best["params"])
#             r2 = 1 - np.sum(miss**2) / np.sum((R - R.mean())**2)
#             best["r2"] = float(r2)
#             best["r2_adj"] = (float(1 - (1 - r2) * (len(P) - 1)
#                                     / (len(P) - k))
#                               if len(P) > k else np.nan)
#             # the typical miss, as a percentage of the data
#             best["miss_pct"] = float(100 * np.sqrt(np.mean((miss / R)**2)))
#         fits[name] = best
#     return fits


# def local_exponents(P, R):
#     """d lnR / d lnP between neighbouring points, at their geometric mean
#     power; pairs of (nearly) equal power are skipped."""
#     lp, lr = np.log(P), np.log(R)
#     keep = np.diff(lp) > 0.05
#     return (np.exp((lp[:-1] + lp[1:]) / 2)[keep],
#             (np.diff(lr) / np.diff(lp))[keep])


# def within_point_exponent(runs, dead_time_ns=0.0, bin_s=WITHIN_BIN_S):
#     """The slope of ln(counts) against ln(power) over bin_s bins inside each
#     point of the runs, each point taken about its own mean, so that only the
#     power's wander during a count enters. Returns (slope, error), or None if
#     the runs lack the per-point readings."""
#     runs = [runs] if isinstance(runs, dict) else runs
#     xs, ys = [], []
#     for run, point in ((run, point) for run in runs
#                        for point in run["points"]):
#         period_s = run["period_ns"] * 1e-9
#         readout_s = run["readout_ns"] * 1e-9
#         counts = np.asarray(point.get("counts", []), float)
#         t_meter = np.asarray(point.get("meter_time_s", []), float)
#         meter = np.asarray(point.get("meter_power_w", []), float)
#         if counts.size < 2 or meter.size < 2:
#             continue
#         t_counts = (np.arange(counts.size) + 1) * period_s
#         edges = np.arange(0.0, t_counts[-1] + 1e-9, bin_s)
#         c_bins, p_bins = [], []
#         for start, stop in zip(edges[:-1], edges[1:]):
#             c = counts[(t_counts >= start) & (t_counts < stop)]
#             m = meter[(t_meter >= start) & (t_meter < stop)]
#             if c.size and m.size:
#                 c_bins.append(c.mean())
#                 p_bins.append(m.mean())
#         if len(c_bins) < 3:
#             continue
#         x = np.log(np.asarray(p_bins) / np.mean(p_bins))
#         y = np.log(np.asarray(c_bins) / np.mean(c_bins))
#         if dead_time_ns:  # the correction steepens small changes by this
#             rate = np.mean(c_bins) / readout_s
#             y = y / (1 - rate * dead_time_ns * 1e-9)
#         xs.append(x)
#         ys.append(y)
#     if not xs:
#         return None
#     x, y = np.concatenate(xs), np.concatenate(ys)
#     slope, intercept = np.polyfit(x, y, 1)
#     residual = y - (slope * x + intercept)
#     error = np.sqrt(np.sum(residual**2) / (x.size - 2)
#                     / np.sum((x - x.mean())**2))
#     return float(slope), float(error)


# def best_model(fits):
#     """The model with the highest adjusted R^2."""
#     scores = {n: f["r2_adj"] for n, f in fits.items()
#               if f is not None and np.isfinite(f["r2_adj"])}
#     return max(scores, key=scores.get)


# def fmt_r2(r2):
#     """R^2 with enough digits to show 1 - R^2 to two significant figures."""
#     if not np.isfinite(r2):
#         return "n/a"
#     left = 1 - r2
#     digits = 3 if left <= 0 else max(3, int(np.ceil(-np.log10(left))) + 1)
#     return f"{r2:.{digits}f}"


# def report(fits, data, local, within):
#     """Print each model's fit, each run's offset from the best one, and the
#     model-free exponents."""
#     best = best_model(fits)
#     print("\n" + ", ".join(
#         f"{label}: {P.size} point{'s' * (P.size != 1)}, "
#         f"{P.min():.2f}-{P.max():.2f} mW" for label, P, _, _ in data))
#     print(f"\n{'model':24s}{'formula':31s}{'R^2':>10s}{'adj. R^2':>10s}"
#           f"{'typical miss':>14s}   parameters")
#     for name, fit in fits.items():
#         if fit is None:
#             print(f"{name:24s}  (didn't converge)")
#             continue
#         params = ", ".join(
#             f"{label.split()[0]} = {v:.4g} +/- {e:.2g}"
#             + (f" {label.split()[1]}" if " " in label else "")
#             for label, v, e in zip(MODELS[name][1], fit["params"],
#                                    fit["errors"]))
#         print(f"{name:24s}{FORMULAS[name][0]:31s}{fmt_r2(fit['r2']):>10s}"
#               f"{fmt_r2(fit['r2_adj']):>10s}{fit['miss_pct']:12.2f} %"
#               f"   {params}")
#     print(f"\nbest: {best}")
#     if len(data) > 1:
#         f, params = MODELS[best][0], fits[best]["params"]
#         print("each run against it, on average: " + ", ".join(
#             f"{label} {100 * np.mean(R / f(P, *params) - 1):+.2f} %"
#             for label, P, R, _ in data))
#     for label, _, exponents in local:
#         if exponents.size:
#             print(f"local exponents, {label}, low to high power: "
#                   + ", ".join(f"{e:.2f}" for e in exponents))
#     if within is not None:
#         print(f"within-point exponent: {within[0]:.2f} +/- {within[1]:.2f}")
#     else:
#         print("within-point exponent: none, as the meter wasn't read during "
#               "the counts")
#     print("(one-photon: 1, two-photon: 2, at low power)")


# def model_name(name):
#     """A model's name in MODELS, from that name or one of ALIASES."""
#     chosen = ALIASES.get(name, name)
#     if chosen not in MODELS:
#         raise ValueError(
#             f"No model called {name!r}: choose from " + ", ".join(
#                 f"{n!r}" for n in MODELS) + ", or 'one-photon' for linear, "
#             "'two-photon' for quadratic")
#     return chosen


# def figure(analyses, table, dropped, fits=None, dead_time_ns=0.0, title="",
#            parameter_model="one-photon saturation"):
#     """The one figure. Left, the four fit panels for analyses (see _fit_one):
#     one wavelength's in full, or several together. Middle, from table (see
#     merged_points) and dropped: the routine's two right-hand panels for
#     every run and wavelength. Right, from fits (by wavelength, see
#     fit_table): parameter_model's parameters against wavelength."""
#     fig = plt.figure(figsize=(23, 9), constrained_layout=True)
#     layout = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1, 0.75))
#     panels = [fig.add_subplot(layout[row, col])
#               for row, col in ((0, 0), (0, 1), (1, 0), (1, 1))]
#     if len(analyses) == 1:
#         _draw_one(*panels, analyses[0])
#     elif analyses:
#         _draw_many(*panels, analyses)
#     else:
#         panels[0].text(0.5, 0.5, "too few points at any wavelength to fit",
#                        ha="center", transform=panels[0].transAxes)
#     _draw_combined(fig, fig.add_subplot(layout[0, 2]),
#                    fig.add_subplot(layout[1, 2]), table, dropped,
#                    dead_time_ns)
#     _draw_parameters(fig, layout[:, 3], fits or {}, parameter_model)
#     fig.suptitle(title)
#     return fig


# def _draw_parameters(fig, cell, fits, model="one-photon saturation"):
#     """The right-hand column: model's parameters fitted at each
#     wavelength, against wavelength, a small panel each, and the power law's
#     exponent n below them. Error bars too long for the panel run off its
#     edge."""
#     labels = MODELS[model][1]
#     rows = [(model, i, label) for i, label in enumerate(labels)]
#     if model != "power law":
#         rows.append(("power law", 1, "n"))
#     grid = cell.subgridspec(len(rows), 1)
#     axes = []
#     for i in range(len(rows)):
#         axes.append(fig.add_subplot(grid[i],
#                                     sharex=axes[0] if axes else None))
#     waves = sorted(fits)
#     if not waves:
#         axes[0].text(0.5, 0.5, "no wavelength fitted", ha="center",
#                      transform=axes[0].transAxes)
#     for ax, (name, index, label) in zip(axes, rows):
#         found = [(nm, fits[nm][name]["params"][index],
#                   fits[nm][name]["errors"][index])
#                  for nm in waves if fits[nm].get(name) is not None]
#         symbol, *unit = label.split()
#         symbol = {"Rs": "$R_s$", "Ps": "$P_s$"}.get(symbol, symbol)
#         ax.set_ylabel(symbol + (f" ({unit[0].replace('^2', '²')})"
#                                 if unit else ""))
#         if not found:
#             continue
#         x, y, e = (np.array(v) for v in zip(*found))
#         ax.plot(x, y, "-", color="0.65", lw=1, zorder=1)
#         ax.errorbar(x, y, yerr=e, fmt="o", color=MODELS[name][3], capsize=3,
#                     zorder=2)
#         span = np.ptp(y) or abs(y).max() or 1.0
#         reach = np.minimum(np.nan_to_num(e, nan=0.0), span)
#         low = np.min(y - reach) - 0.15 * span
#         high = np.max(y + reach) + 0.15 * span
#         if name == "power law":  # keep n = 1, one-photon, in view
#             low, high = min(low, 0.9), max(high, 1.05)
#             ax.axhline(1, ls="--", color="0.5", lw=1)
#             ax.text(x.min(), 1, " one-photon", va="top", color="0.4",
#                     fontsize=8, clip_on=True)
#         ax.set_ylim(low, high)
#     for ax in axes[:-1]:
#         ax.tick_params(labelbottom=False)
#     axes[-1].set_xlabel("wavelength (nm)")
#     if 0 < len(waves) <= 12:
#         axes[-1].set_xticks(waves)
#         axes[-1].set_xticklabels([f"{nm:g}" for nm in waves])
#     axes[0].set_title(f"{model} at each wavelength\n"
#                       f"{FORMULAS[model][1]}", fontsize=10)


# def _draw_one(ax_fit, ax_log, ax_res, ax_exp, analysis):
#     """The four fit panels at one wavelength: the fits, log-log with slopes
#     1 and 2, residuals, and the local exponent."""
#     data, fits = analysis["data"], analysis["fits"]
#     local, within = analysis["local"], analysis["within"]
#     P, R = _pooled(data)[:2]
#     grid = np.linspace(0, 1.05 * P.max(), 400)

#     for ax in (ax_fit, ax_log):
#         for (label, p, r, s), marker in zip(data, RUN_MARKERS):
#             ax.errorbar(p, r, yerr=s, fmt=marker, color="k", ms=5,
#                         capsize=2, zorder=3,
#                         label=label if len(data) > 1 else "data")
#         for i, (cp, cr, _) in enumerate(analysis["compare"]):
#             ax.plot(cp, cr, "o", mfc="none", mec="k", ms=7,
#                     label="other run" if i == 0 else None, zorder=3)
#     for name, fit in fits.items():
#         if fit is None or name == "power law":
#             continue
#         f, _, _, color = MODELS[name]
#         ax_fit.plot(grid, f(grid, *fit["params"]), color=color,
#                     label=f"{name}: {FORMULAS[name][1]} "
#                           f"($R^2$ = {fmt_r2(fit['r2'])})")
#     ax_fit.set_xlim(0, grid[-1])
#     ax_fit.set_ylim(bottom=0)
#     ax_fit.set_xlabel("power before the dichroic (mW)")
#     ax_fit.set_ylabel("count rate (kcps)")
#     ax_fit.set_title(f"fits at {analysis['nm']:g} nm (extended to zero "
#                      "power)")
#     ax_fit.legend(fontsize=8)

#     # Log-log: slopes 1 and 2 through the lowest-power point, and the fit.
#     span = np.geomspace(P.min() / 1.2, P.max() * 1.2, 50)
#     _slope_guides(ax_log, span, P[0], R[0])
#     pl = fits.get("power law")
#     if pl is not None:
#         A, n = pl["params"]
#         ax_log.plot(span, A * span**n, color=MODELS["power law"][3],
#                     label=f"power law {FORMULAS['power law'][1]}: "
#                           f"n = {n:.3f} +/- {pl['errors'][1]:.3f}")
#     _finish_log(ax_log, span)

#     ax_res.axhline(0, color="0.6", lw=1)
#     for name, fit in fits.items():
#         if fit is None:
#             continue
#         f, _, _, color = MODELS[name]
#         ax_res.plot(P, 100 * (R - f(P, *fit["params"])) / R, "o-",
#                     color=color, ms=4,
#                     label=f"{name}: {FORMULAS[name][1]}")
#     ax_res.set_xlabel("power before the dichroic (mW)")
#     ax_res.set_ylabel("data - fit (% of data)")
#     ax_res.set_title("residuals")
#     ax_res.legend(fontsize=8)

#     measured = np.linspace(P.min(), P.max(), 200)
#     sat = fits.get("one-photon saturation")
#     if sat is not None:
#         B, Rs, Ps = sat["params"]
#         curve = measured * Rs * Ps / ((measured + Ps) ** 2
#                                       * _sat1(measured, B, Rs, Ps))
#         ax_exp.plot(measured, curve, color=MODELS["one-photon saturation"][3],
#                     label="one-photon saturation fit, "
#                           + FORMULAS["one-photon saturation"][1])
#     if within is not None:
#         ax_exp.fill_between(measured[[0, -1]], within[0] - within[1],
#                             within[0] + within[1], color="C9", alpha=0.35,
#                             label=f"within points: {within[0]:.2f} +/- "
#                                   f"{within[1]:.2f}")
#     for (label, p, exponents), marker in zip(local, RUN_MARKERS):
#         ax_exp.plot(p, exponents, marker, color="k",
#                     label="between neighbouring points"
#                     + (f", {label}" if len(local) > 1 else ""))
#     _finish_exponent(ax_exp, P.min(), grid[-1])


# def _draw_many(ax_fit, ax_log, ax_res, ax_exp, analyses):
#     """The four fit panels with several wavelengths together, a colour
#     each: each one's best fit (extended to zero power), its power law on
#     log-log, the residuals of its best fit, and its local exponents."""
#     pooled = [_pooled(an["data"]) for an in analyses]
#     top = max(P.max() for P, _, _ in pooled)
#     grid = np.linspace(0, 1.05 * top, 400)
#     span = np.geomspace(min(P.min() for P, _, _ in pooled) / 1.2,
#                         top * 1.2, 50)
#     for k, (an, (P, R, sR)) in enumerate(zip(analyses, pooled)):
#         color, nm, fits = f"C{k % 10}", an["nm"], an["fits"]
#         best = best_model(fits)
#         f, params = MODELS[best][0], fits[best]["params"]
#         for ax in (ax_fit, ax_log):
#             ax.errorbar(P, R, yerr=sR, fmt="o", color=color, ms=4,
#                         capsize=2, zorder=3)
#         ax_fit.plot(grid, f(grid, *params), color=color,
#                     label=f"{nm:g} nm: {best}, {FORMULAS[best][1]} ($R^2$ = "
#                           f"{fmt_r2(fits[best]['r2'])})")
#         law = fits.get("power law")
#         if law is not None:
#             A, n = law["params"]
#             ax_log.plot(span, A * span**n, color=color,
#                         label=f"{nm:g} nm: n = {n:.3f} +/- "
#                               f"{law['errors'][1]:.3f}")
#         ax_res.plot(P, 100 * (R - f(P, *params)) / R, "o-", color=color,
#                     ms=4, label=f"{nm:g} nm: {best}, {FORMULAS[best][1]}")
#         for (_, p, exponents), marker in zip(an["local"], RUN_MARKERS):
#             ax_exp.plot(p, exponents, marker, color=color, ms=5)
#         ax_exp.plot([], [], "o", color=color, label=f"{nm:g} nm")
#     ax_fit.set_xlim(0, grid[-1])
#     ax_fit.set_ylim(bottom=0)
#     ax_fit.set_xlabel("power before the dichroic (mW)")
#     ax_fit.set_ylabel("count rate (kcps)")
#     ax_fit.set_title("best fit at each wavelength (extended to zero power)")
#     ax_fit.legend(fontsize=8)

#     lowest = min(range(len(pooled)), key=lambda k: pooled[k][0][0])
#     _slope_guides(ax_log, span, pooled[lowest][0][0], pooled[lowest][1][0])
#     _finish_log(ax_log, span)
#     ax_log.set_title("log-log; lines: power law "
#                      + FORMULAS["power law"][1])

#     ax_res.axhline(0, color="0.6", lw=1)
#     ax_res.set_xlabel("power before the dichroic (mW)")
#     ax_res.set_ylabel("data - best fit (% of data)")
#     ax_res.set_title("residuals of each wavelength's best fit")
#     ax_res.legend(fontsize=8)
#     _finish_exponent(ax_exp, span.min() * 1.2, grid[-1])


# def _slope_guides(ax, span, P0, R0):
#     """Slopes 1 and 2 on log-log, through (P0, R0)."""
#     for slope, style in ((1, "--"), (2, ":")):
#         ax.plot(span, R0 * (span / P0) ** slope, style, color="0.4",
#                 label=f"slope {slope} ({'one' if slope == 1 else 'two'}"
#                       "-photon)")


# def _finish_log(ax, span):
#     ax.set_xscale("log")
#     ax.set_yscale("log")
#     _plain_log_ticks(ax.xaxis, span.min(), span.max())
#     _plain_log_ticks(ax.yaxis, *ax.get_ylim())
#     ax.set_xlabel("power before the dichroic (mW)")
#     ax.set_ylabel("count rate (kcps)")
#     ax.set_title("log-log")
#     ax.legend(fontsize=8)


# def _finish_exponent(ax, label_at, right):
#     for level, label in ((1, "one-photon"), (2, "two-photon")):
#         ax.axhline(level, ls="--", color="0.5", lw=1)
#         ax.text(label_at, level + 0.04, label, color="0.4", fontsize=9)
#     ax.set_ylim(0, 2.3)
#     ax.set_xlim(0, right)
#     ax.set_xlabel("power before the dichroic (mW)")
#     ax.set_ylabel("local exponent  d lnR / d lnP")
#     ax.set_title("local exponent")
#     ax.legend(fontsize=8, loc="lower left")


# def _pooled(data):
#     """All the runs' points in one set, sorted by power."""
#     P, R, sR = (np.concatenate([d[i] for d in data]) for i in (1, 2, 3))
#     order = np.argsort(P)
#     return P[order], R[order], sR[order]


# def merged_points(runs, labels, dead_time_ns=0.0):
#     """Every point of the runs in one table, a dict of arrays: wavelength
#     (nm), target (mW), power and its scatter (mW), count rate and its error
#     (kcps), and the run it came from."""
#     rows = [(nm, round(1e3 * point["target_power_w"], 6),
#              1e3 * point["power_w"],
#              1e3 * _num(point.get("power_std_w")), point["count_rate_kcps"],
#              _num(point.get("count_rate_err_kcps")), label)
#             for run, label in zip(runs, labels)
#             for point, nm in zip(run["points"], run_wavelengths(run))]
#     table = {key: np.array([row[i] for row in rows],
#                            dtype=object if key == "run" else float)
#              for i, key in enumerate(("nm", "target_mw", "P", "sP", "R",
#                                       "sR", "run"))}
#     table["R"], table["sR"] = _dead_time(table["R"], table["sR"],
#                                          dead_time_ns)
#     return table


# def fit_table(table):
#     """Fit every wavelength in table (see merged_points) with at least 4
#     points, and print a line for each. Returns the fits by wavelength."""
#     fits = {}
#     print("\nmodels, with R the count rate (kcps) and P the power before the "
#           "dichroic (mW):")
#     for name, (text, _) in FORMULAS.items():
#         print(f"  {name:24s}{text}")
#     print(f"\n{'nm':>6} {'points':>6} {'power (mW)':>12}  {'best fit':24s}"
#           f"{'R^2':>10} {'typical miss':>13}   power-law exponent")
#     for nm in np.unique(np.round(table["nm"], 3)):
#         here = np.isclose(table["nm"], nm, atol=1e-3)
#         order = np.argsort(table["P"][here])
#         P, R = table["P"][here][order], table["R"][here][order]
#         sR = _usable_errors(table["sR"][here][order], R)
#         line = f"{nm:6g} {P.size:6d} {P.min():6.2f}-{P.max():<6.2f}"
#         if P.size < 4:
#             print(line + "  too few points to fit")
#             continue
#         fits[float(nm)] = fit = fit_models(P, R, sR)
#         best = best_model(fit)
#         law = fit.get("power law")
#         exponent = (f"{law['params'][1]:.3f} +/- {law['errors'][1]:.3f}"
#                     if law else "n/a")
#         print(line + f"  {best:24s}{fmt_r2(fit[best]['r2']):>10} "
#               f"{fit[best]['miss_pct']:11.2f} %   {exponent}")
#     print("(typical miss: how far the best fit sits from a typical point;"
#           " a wavelength\nwell above the others has points that don't sit on "
#           "one smooth curve.\npower-law exponent: 1 for one-photon, 2 for "
#           "two-photon, lower as either saturates)")
#     return fits


# def _draw_combined(fig, ax, ax_map, table, dropped, dead_time_ns=0.0):
#     """The routine's two right-hand panels, for every run and wavelength
#     together: each point's count rate against its power, a colour per
#     wavelength, and the map over wavelength and target power. A dropped
#     point is marked x, as the routine marks a lock that didn't end "ok" (a
#     red cross on the map); a map cell measured more than once shows the
#     mean."""
#     gone = {key: np.array([d[field] for d in dropped], dtype=float)
#             for key, field in (("nm", "wavelength_nm"),
#                                ("target_mw", "target_mw"), ("P", "power_mw"),
#                                ("R", "count_rate_kcps"))}
#     gone["R"], _ = _dead_time(gone["R"], 0.0, dead_time_ns)
#     waves = np.unique(np.round(np.concatenate([table["nm"], gone["nm"]]), 3))
#     for k, nm in enumerate(waves):
#         color = f"C{k % 10}"
#         here = np.isclose(table["nm"], nm, atol=1e-3)
#         if here.any():
#             ax.errorbar(table["P"][here], table["R"][here],
#                         xerr=table["sP"][here], yerr=table["sR"][here],
#                         fmt="o", color=color, capsize=3, label=f"{nm:g} nm")
#         out = np.isclose(gone["nm"], nm, atol=1e-3)
#         lock = np.array([d["why"].startswith("lock") for d in dropped],
#                         dtype=bool)
#         for group, label in ((out & lock, "lock not ok"),
#                              (out & ~lock, "excluded")):
#             if group.any():
#                 ax.plot(gone["P"][group], gone["R"][group], "x",
#                         color=color, ms=8, mew=2, label=f"{nm:g} nm, {label}")
#     ax.set_xlabel("power before the dichroic (mW)")
#     ax.set_ylabel("count rate (kcps)")
#     ax.set_title("count rate vs. power, all runs")
#     ax.legend(fontsize=8)

#     targets = np.unique(np.round(np.concatenate([table["target_mw"],
#                                                  gone["target_mw"]]), 3))
#     cells = np.full((targets.size, waves.size), np.nan)
#     for i, target in enumerate(targets):
#         for j, nm in enumerate(waves):
#             here = (np.isclose(table["target_mw"], target, atol=1e-3)
#                     & np.isclose(table["nm"], nm, atol=1e-3))
#             if here.any():
#                 cells[i, j] = table["R"][here].mean()
#     image = ax_map.imshow(cells, origin="lower", aspect="auto",
#                           interpolation="nearest", cmap="viridis")
#     fig.colorbar(image, ax=ax_map, label="count rate (kcps)")
#     marks = [(np.argmin(np.abs(waves - nm)), np.argmin(np.abs(targets - t)))
#              for nm, t in zip(gone["nm"], gone["target_mw"])]
#     if marks:
#         ax_map.plot(*np.transpose(marks), "x", color="r", ms=8, mew=2)
#     for axis, values in ((ax_map.xaxis, waves), (ax_map.yaxis, targets)):
#         ticks = np.arange(0, values.size,
#                           max(1, int(np.ceil(values.size / 12))))
#         axis.set_ticks(ticks)
#         axis.set_ticklabels([f"{values[i]:g}" for i in ticks])
#     ax_map.set_xlabel("wavelength (nm)")
#     ax_map.set_ylabel("target power (mW)")
#     ax_map.set_title("count rate map, all runs")


# def _fit_one(nm, runs, labels, compare_runs=(), dead_time_ns=0.0,
#              detail=True):
#     """The full analysis at one wavelength, stacking the points every run
#     has there: a dict of the data, fits, local and within-point exponents
#     and compared runs, for the figure; None with under 4 points. With
#     detail, prints the fits in full. compare_runs: (label, run) to draw as
#     open circles and check against the best fit, without fitting them."""
#     here = [(label, select_wavelength(run, nm))
#             for run, label in zip(runs, labels)]
#     here = [(label, run) for label, run in here if run.get("points")]
#     data = [(label, *rates(run, dead_time_ns)) for label, run in here]
#     P, R, sR = _pooled(data)
#     if P.size < 4:  # the three-parameter models need more points than that
#         print(f"{nm:g} nm: only {P.size} points, too few for the fit "
#               "panels")
#         return None
#     checks = {
#         # per point in runs that map several wavelengths, else the run's
#         "leak ratio": [run["points"][0].get("leak_ratio",
#                                             run.get("leak_ratio"))
#                        for _, run in here],
#         "readout": [run.get("readout_ns") for _, run in here],
#     }
#     for key, values in checks.items():
#         if len(set(values)) > 1:
#             print(f"[warning] at {nm:g} nm the runs differ in {key}, so "
#                   "stacking them may not be fair: " + ", ".join(
#                       f"{label} {value}"
#                       for (label, _), value in zip(here, values)))
#     fits = fit_models(P, R, sR)
#     local = [(label, *local_exponents(p, r)) for label, p, r, _ in data]
#     within = within_point_exponent([run for _, run in here], dead_time_ns)
#     if detail:
#         print(f"\n===== {nm:g} nm =====")
#         report(fits, data, local, within)

#     compare = []
#     best = best_model(fits)
#     for label, run in compare_runs:
#         run = select_wavelength(run, nm)
#         if not run.get("points"):
#             continue
#         compare.append(rates(run, dead_time_ns))
#         cp, cr, _ = compare[-1]
#         for p, r, q in zip(cp, cr, MODELS[best][0](cp,
#                                                    *fits[best]["params"])):
#             print(f"{label}: {p:.3f} mW, {r:.1f} kcps; {best} predicts "
#                   f"{q:.1f} ({100 * (r / q - 1):+.1f} %)")
#     return {"nm": nm, "data": data, "fits": fits, "local": local,
#             "within": within, "compare": compare}


# def main(files, folder="", wavelength_nm=None, compare_files=(),
#          dead_time_ns=0.0, require_ok=True, exclude=(),
#          parameter_model="one-photon saturation", save=True):
#     """Merge runs, dropping the routine's red crosses and anything in
#     exclude (see clean_run), fit every wavelength, and draw the one
#     figure, its fit panels for wavelength_nm (None for all, a number, or a
#     list): see the docstring at the top. No figure is saved; with save, the
#     points and fits go into <name>-fit.txt next to the first run. files and
#     folder as for find_runs. compare_files: other runs, found the same way,
#     to draw as open circles and check against the best fit, without fitting
#     them (with one wavelength in the fit panels). parameter_model: the model
#     whose parameters the right-hand column plots against wavelength, any in
#     MODELS or ALIASES. Returns the fits by wavelength."""
#     parameter_model = model_name(parameter_model)  # a wrong name stops here
#     found = find_runs(files, folder)
#     files, runs, labels, dropped = [], [], [], []
#     for file in found:
#         run = load_run(file)
#         label = run.get("timestamp") or Path(str(file)).stem
#         run, bad = clean_run(run, label, require_ok, exclude)
#         dropped += bad
#         if not run.get("points"):
#             print(f"skipping {label}: no points left")
#             continue
#         files.append(file)
#         runs.append(run)
#         labels.append(label)
#     for d in dropped:
#         print(f"dropped: {d['run']}  {d['wavelength_nm']:g} nm, target "
#               f"{d['target_mw']:g} mW: {d['why']}")
#     if not runs:
#         raise ValueError("None of the runs has any points left to fit")
#     table = merged_points(runs, labels, dead_time_ns)
#     print(f"\n{len(runs)} run{'s' * (len(runs) > 1)}: {table['P'].size} "
#           f"points kept, {len(dropped)} dropped")
#     fits = fit_table(table)

#     waves = np.unique(np.round(table["nm"], 3))
#     chosen = (waves if wavelength_nm is None
#               else np.atleast_1d(np.asarray(wavelength_nm, dtype=float)))
#     compare_runs = [(load_run(f).get("timestamp") or Path(str(f)).stem,
#                      load_run(f))
#                     for f in (find_runs(compare_files, folder)
#                               if compare_files else [])]
#     analyses = [_fit_one(float(nm), runs, labels,
#                          compare_runs if len(chosen) == 1 else (),
#                          dead_time_ns, detail=len(chosen) == 1)
#                 for nm in chosen]
#     analyses = [an for an in analyses if an is not None]
#     title = (" + ".join(labels)
#              + ("   fits at " + ", ".join(f"{an['nm']:g}" for an in analyses)
#                 + " nm" if analyses else "")
#              + (f"   dead time {dead_time_ns:g} ns corrected"
#                 if dead_time_ns else ""))
#     figure(analyses, table, dropped, fits, dead_time_ns, title,
#            parameter_model)
#     path = Path(str(files[0]))
#     out = path.parent if path.parent.is_dir() else Path.cwd()
#     if save:
#         record = {
#             "runs": labels,
#             "dead_time_ns": dead_time_ns,
#             # every point kept, with its run; powers in mW, rates in kcps
#             "points": [dict(zip(("wavelength_nm", "target_mw", "power_mw",
#                                  "power_scatter_mw", "count_rate_kcps",
#                                  "count_rate_err_kcps", "run"), row))
#                        for row in zip(*(table[key].tolist() for key in
#                                         ("nm", "target_mw", "P", "sP", "R",
#                                          "sR", "run")))],
#             "dropped": dropped,
#             # each model's formula, with R the count rate (kcps) and P the
#             # power before the dichroic (mW)
#             "formulas": {name: text for name, (text, _) in FORMULAS.items()},
#             # at each wavelength fitted: the best model, and every model's
#             # parameters (named as in MODELS), errors and R^2
#             "fits": {f"{nm:g}": {
#                 "best": best_model(fit),
#                 "models": {
#                     name: {"params": dict(zip(
#                                [label.split()[0] for label in MODELS[name][1]],
#                                f["params"].tolist())),
#                            "errors": f["errors"].tolist(),
#                            "r2": f["r2"], "r2_adj": f["r2_adj"]}
#                     for name, f in fit.items() if f is not None}}
#                 for nm, fit in fits.items()},
#         }
#         (out / f"{path.stem}-fit.txt").write_text(json.dumps(record,
#                                                              indent=1))
#         print(f"points and fits: {out / (path.stem + '-fit.txt')}")
#     return fits


# if __name__ == "__main__":
#     # The runs to merge: edit these and run the file. FILES can hold run
#     # names in FOLDER (with or without .txt), wildcards such as
#     # "2026_11_01-1*", full paths (which ignore FOLDER), or a folder, which
#     # takes every run in it. Keep the r before each path's quotes.
#     FOLDER = (r"G:\nvdata\pc_cryo\branch_master"
#               r"\confocal_tisapph_counts_vs_power\2026_11")
#     FILES = [
#         # "2026_11_02-17_36_10-tisapph-counts-vs-power",
#         # "2026_11_02-17_48_10-tisapph-counts-vs-power",
#         "2026_11_16-22_11_33-tisapph-counts-vs-power",
#     ]
#     # The wavelengths for the four fit panels: None for every one together,
#     # one (e.g. 735) for its fits in full, or a list (e.g. [725, 735]). The
#     # table and the two combined panels cover every wavelength anyway.
#     WAVELENGTH_NM = None
#     # Points dropped: the routine's red crosses, a lock that didn't end
#     # "ok" (unless REQUIRE_LOCK_OK is False), and any listed here as
#     # (wavelength in nm, target in mW), e.g. [(725, 8)]. All else is kept.
#     REQUIRE_LOCK_OK = True
#     EXCLUDE = []
#     # Write the points kept, the dropped ones and the fits to <name>-fit.txt
#     # next to the first run. No figure is saved either way.
#     SAVE_DATA = True
#     # The model whose parameters the right-hand column plots against
#     # wavelength: "linear" (also "one-photon"), "quadratic" (also
#     # "two-photon"), "power law", "one-photon saturation" or
#     # "two-photon saturation".
#     PARAMETER_MODEL = "linear"
#     # Your APD's dead time, to correct the counts for it; 0 for none.
#     DEAD_TIME_NS = 0

#     if len(sys.argv) > 1:  # full paths from a terminal instead
#         main(sys.argv[1:], wavelength_nm=WAVELENGTH_NM,
#              dead_time_ns=DEAD_TIME_NS, require_ok=REQUIRE_LOCK_OK,
#              exclude=EXCLUDE, parameter_model=PARAMETER_MODEL,
#              save=SAVE_DATA)
#     else:
#         main(FILES, folder=FOLDER, wavelength_nm=WAVELENGTH_NM,
#              dead_time_ns=DEAD_TIME_NS, require_ok=REQUIRE_LOCK_OK,
#              exclude=EXCLUDE, parameter_model=PARAMETER_MODEL,
#              save=SAVE_DATA)
#     plt.show()











### With fixed legends
"""
fit_counts_vs_power

Fits the count rate against power from Tisapph_counts_vs_power runs, to tell
a one-photon process (rate linear in power, e.g. anti-Stokes excitation) from
a two-photon one (rate quadratic in power). Runs taken the same way (same
wavelength and leak calibration) can be stacked: their points are pooled into
one fit, and each run keeps its own marker on the plot.

Models, each with an offset B for counts that don't depend on the power:
    linear                 B + a P
    quadratic              B + c P^2
    power law              A P^n          (no offset: the log-log slope)
    one-photon saturation  B + Rs P / (P + Ps)
    two-photon saturation  B + Rs P^2 / (P^2 + Ps^2)
The two saturation models are the fair pair: both bend over at high power,
so neither wins on the bend alone.

And two checks that need no model:
  * the local exponent, d lnR / d lnP between neighbouring points of each
    run: 1 for a one-photon process and 2 for a two-photon one at low power,
    dropping as either saturates;
  * the exponent within the points: during each count the locked power still
    wanders by a fraction of a percent, and how strongly the counts follow
    it is the same exponent, measured without comparing different points.
    Pooled over the runs.

Each fit weights the points by their error bars, the runs' block errors.
How well it fits is R^2 = 1 - SS_res / SS_tot: SS_res sums the squared
misses, data minus model, and SS_tot the squared deviations of the data from
their mean, so R^2 is the fraction of the data's spread the model accounts
for, and 1 is perfect. Data that rise smoothly give every model a high R^2,
so models differ in the last digits; R^2 is printed with enough of them to
show 1 - R^2, the part left unexplained, to two significant figures. The
adjusted R^2, 1 - (1 - R^2)(N - 1)/(N - k) for N points and k parameters,
charges each model for its parameters, so a model can't win just by being
more flexible; the highest one is the best fit.

MERGING RUNS, AND DROPPING BAD POINTS
-------------------------------------
Any number of runs can go in together, finished or crashed partway, at any
wavelengths and powers. The points dropped are exactly the routine's red
crosses: those whose lock didn't end "ok" (unless require_ok is False),
plus any you list in exclude as (wavelength in nm, target in mW). Each is
printed with the reason; every other point is kept, as the routine shows
it. Repeats stay in too: two scans of 735 nm at 8 mW give two points, both
fitted.

A table gives, at every wavelength, the best model, its R^2, its typical
miss and the power law's exponent, fitted with all the runs' points there.
Then one figure. In its middle column, for every run and wavelength
together, the two the routine draws on its right: the count rate against
power, a colour per wavelength, and the map over wavelength and target
power, the red crosses marked as in the routine (a map cell measured more
than once shows the mean). On the left, the four fit panels below: at one
wavelength (wavelength_nm, or the only one) all the models, as always; with
several, every wavelength's best fit, power law, residuals and local
exponents together, a colour each. A wavelength has the same colour in every
panel. Up to LEGEND_WAVELENGTHS of them (6), the legends name each one; with
more, the colour runs with the wavelength along one scale, read off a colour
bar at the top, each best fit's line style gives its model, and the legends
keep only what isn't a wavelength. In its right-hand column, the parameters
of parameter_model (by default the one-photon saturation's B, Rs and Ps) and
the power law's exponent n, fitted at each wavelength, against wavelength.
Every model named, in the printouts and the legends, comes with its formula,
R the count rate and P the power before the dichroic. No figure is saved;
the points kept, the dropped ones and every fit go into <name>-fit.txt next
to the first run.

Runs merge best when taken the same way: a run on another day, with the NV
less well focused, puts a second, lower curve at the same wavelength.

dead_time_ns corrects the counts for the detector's dead time first
(non-paralyzable, R / (1 - R tau)). At Mcps it bends the curve by several
percent, so use the APD's spec before quoting a saturation power.

TO RUN IT
---------
Edit FOLDER and FILES at the bottom of this file and run it. FILES can hold
run names in FOLDER (with or without .txt), wildcards such as
"2026_10_29-22_*", full paths (which ignore FOLDER), or a folder, which
takes every run in it, all merged. WAVELENGTH_NM picks the wavelengths for
the four fit panels: None for all, a number, or a list. Or from a console:
    import fit_counts_vs_power
    fit_counts_vs_power.main(["2026_10_29-22_07_57-tisapph-counts-vs-power",
                              "2026_10_29-22_29_37-tisapph-counts-vs-power"],
                             folder=r"G:\nvdata\...\2026_10")
or from a terminal, with full paths:
    python fit_counts_vs_power.py G:\...\run_1.txt G:\...\run_2.txt
compare_files takes further runs to draw as open circles and check against
the best fit, without fitting them.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.optimize import curve_fit

# Bins for the within-point exponent, in s.
WITHIN_BIN_S = 5.0

# Markers for the stacked runs, in order.
RUN_MARKERS = ("o", "s", "^", "D", "v", "P")

# Up to this many wavelengths, each takes a colour of the usual ten and a
# line of its own in the legends. With more, legends that long would cover
# the panels (and the ten colours would repeat), so the colour runs along
# WAVELENGTH_CMAP from the shortest wavelength to the longest instead, read
# off one colour bar at the top, and the legends keep only what isn't a
# wavelength.
LEGEND_WAVELENGTHS = 6
# Any matplotlib colormap, and the stretch of it used: plasma's last eighth
# is too pale to see on white.
WAVELENGTH_CMAP = "plasma"
WAVELENGTH_CMAP_RANGE = (0.0, 0.88)
# With the colour giving the wavelength, the line style of each
# wavelength's best fit gives its model.
MODEL_LINES = {"linear": ":", "quadratic": "-.", "power law": "--",
               "one-photon saturation": "-",
               "two-photon saturation": (0, (5, 1.5, 1, 1.5, 1, 1.5))}


def _linear(p, B, a):
    return B + a * p


def _quadratic(p, B, c):
    return B + c * p**2


def _power_law(p, A, n):
    return A * p**n


def _sat1(p, B, Rs, Ps):
    return B + Rs * p / (p + Ps)


def _sat2(p, B, Rs, Ps):
    return B + Rs * p**2 / (p**2 + Ps**2)


# name: (function, parameter names and units, starting guesses (P, R) -> list
# of tries, colour). Saturation fits start from several Ps and keep the best.
# Each model's formula, with R the count rate (kcps) and P the power before
# the dichroic (mW): as text for the printouts, and as mathtext for the plots.
FORMULAS = {
    "linear": ("R = B + a P", r"$R = B + aP$"),
    "quadratic": ("R = B + c P^2", r"$R = B + cP^2$"),
    "power law": ("R = A P^n", r"$R = AP^n$"),
    "one-photon saturation": ("R = B + Rs P / (P + Ps)",
                              r"$R = B + R_s\,P/(P + P_s)$"),
    "two-photon saturation": ("R = B + Rs P^2 / (P^2 + Ps^2)",
                              r"$R = B + R_s\,P^2/(P^2 + P_s^2)$"),
}

# Other names accepted for a model, where one is chosen by name: a
# one-photon process without saturation is the linear model, a two-photon
# one the quadratic.
ALIASES = {"one-photon": "linear", "two-photon": "quadratic"}

MODELS = {
    "linear": (_linear, ("B kcps", "a kcps/mW"),
               lambda P, R: [np.polyfit(P, R, 1)[::-1]], "C0"),
    "quadratic": (_quadratic, ("B kcps", "c kcps/mW^2"),
                  lambda P, R: [np.polyfit(P**2, R, 1)[::-1]], "C3"),
    "power law": (_power_law, ("A kcps", "n"),
                  lambda P, R: [_log_slope_guess(P, R)], "C4"),
    "one-photon saturation": (
        _sat1, ("B kcps", "Rs kcps", "Ps mW"),
        lambda P, R: [[0, R.max() * (1 + k), k * P.max()]
                      for k in (0.5, 1, 3, 10)], "C2"),
    "two-photon saturation": (
        _sat2, ("B kcps", "Rs kcps", "Ps mW"),
        lambda P, R: [[0, R.max() * (1 + k**2), k * P.max()]
                      for k in (0.3, 0.6, 1, 3)], "C1"),
}


def _plain_log_ticks(axis, low, high):
    """Ticks at 1, 2, 3, 5 times powers of ten, labelled as plain numbers."""
    decades = 10.0 ** np.arange(np.floor(np.log10(low)),
                                np.ceil(np.log10(high)) + 1)
    ticks = [m * d for d in decades for m in (1, 2, 3, 5)
             if low <= m * d <= high]
    axis.set_major_locator(ticker.FixedLocator(ticks))
    axis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    axis.set_minor_formatter(ticker.NullFormatter())


def _log_slope_guess(P, R):
    n, ln_a = np.polyfit(np.log(P), np.log(R), 1)
    return [np.exp(ln_a), n]


def find_runs(entries, folder=""):
    """The run files for entries: names in folder (with or without .txt),
    wildcards in folder, full paths (which ignore folder), or folders, which
    give every .txt run in them. A name that isn't found as a file is left
    for the data manager to look up."""
    entries = [entries] if isinstance(entries, (str, Path)) else list(entries)
    if not entries:
        raise ValueError("No runs given: put them in FILES at the bottom of "
                         "this file, or pass them to main()")
    found = []
    for entry in entries:
        path = Path(folder) / str(entry) if folder else Path(str(entry))
        if any(c in path.name for c in "*?["):
            matches = sorted(m for m in path.parent.glob(path.name)
                             if m.suffix == ".txt")
            if not matches:
                raise FileNotFoundError(f"No .txt runs match {path}")
            found += matches
        elif path.is_dir():
            matches = sorted(path.glob("*.txt"))
            if not matches:
                raise FileNotFoundError(f"No .txt runs in the folder {path}")
            found += matches
        elif path.is_file():
            found.append(path)
        elif Path(f"{path}.txt").is_file():
            found.append(Path(f"{path}.txt"))
        elif folder and not Path(folder).is_dir():
            raise FileNotFoundError(f"The folder {folder} doesn't exist")
        else:
            found.append(entry)  # a name for the data manager
    return found


def run_wavelengths(run):
    """Each point's wavelength: listed per point in runs that map several
    wavelengths, and the run's one wavelength in runs from before that."""
    n = len(run.get("power_w", []))
    return np.broadcast_to(np.asarray(run.get("wavelength_nm", np.nan),
                                      dtype=float), (n,))


def _cut(run, keep):
    """The run with only the points where keep is True."""
    cut = dict(run, points=[p for p, k in zip(run["points"], keep) if k])
    for key in ("wavelength_nm", "power_w", "power_std_w",
                "count_rate_kcps", "count_rate_err_kcps", "lock_status"):
        if isinstance(run.get(key), list) and len(run[key]) == keep.size:
            cut[key] = [v for v, k in zip(run[key], keep) if k]
    return cut


def select_wavelength(run, wavelength_nm):
    """The run cut down to its points at wavelength_nm."""
    return _cut(run, np.isclose(run_wavelengths(run), wavelength_nm,
                                atol=1e-3))


def _num(value):
    """A number from a data file, where JSON writes NaN as null."""
    return np.nan if value is None else float(value)


def clean_run(run, label, require_ok=True, exclude=()):
    """The run without the points the routine marks with a red cross (a
    lock that didn't end "ok", with require_ok) or listed in exclude as
    (wavelength in nm, target in mW); and those points, each a dict with the
    run, wavelength, target, power, count rate and why it was dropped. Every
    other point is kept, as the routine shows it."""
    keep, dropped = [], []
    for point, nm in zip(run["points"], run_wavelengths(run)):
        target_mw = round(1e3 * point["target_power_w"], 6)
        why = []
        if require_ok and point.get("lock_status", "ok") != "ok":
            why.append(f"lock {point['lock_status']}")
        if any(np.isclose(nm, x_nm, atol=1e-3)
               and np.isclose(target_mw, x_mw, atol=1e-3)
               for x_nm, x_mw in exclude):
            why.append("excluded by hand")
        keep.append(not why)
        if why:
            dropped.append({"run": label, "wavelength_nm": float(nm),
                            "target_mw": target_mw,
                            "power_mw": 1e3 * point["power_w"],
                            "count_rate_kcps": point["count_rate_kcps"],
                            "why": ", ".join(why)})
    return _cut(run, np.array(keep, dtype=bool)), dropped


def load_run(file):
    """A saved run, from the path to its .txt file, or from its name through
    the data manager."""
    path = Path(str(file))
    for candidate in (path, Path(f"{path}.txt")):
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    try:
        from utils import data_manager as dm  # names need the lab's setup
    except ImportError:
        raise FileNotFoundError(f"Can't find the run {file}") from None
    return dm.get_raw_data(str(file))


def _dead_time(R, sR, dead_time_ns):
    """Count rates and errors (kcps) corrected for the detector's dead
    time, non-paralyzable."""
    if not dead_time_ns:
        return R, sR
    factor = 1 / (1 - np.asarray(R) * 1e3 * dead_time_ns * 1e-9)
    return R * factor, sR * factor**2


def _usable_errors(sR, R):
    """Error bars to weight a fit with: a missing or zero one becomes the
    median of the others, or 0.3 % of the rate if there are none."""
    good = np.isfinite(sR) & (sR > 0)
    if not good.any():
        return 3e-3 * np.abs(R)
    return np.where(good, sR, np.median(sR[good]))


def rates(run, dead_time_ns=0.0):
    """Power (mW), count rate and its error (kcps), sorted by power."""
    P = 1e3 * np.asarray(run["power_w"], float)
    R, sR = _dead_time(np.asarray(run["count_rate_kcps"], float),
                       np.asarray(run["count_rate_err_kcps"], float),
                       dead_time_ns)
    sR = _usable_errors(sR, R)
    order = np.argsort(P)
    return P[order], R[order], sR[order]


def fit_models(P, R, sR):
    """Each model's best fit: parameters, errors, R^2 and adjusted R^2. None
    where the fit doesn't converge."""
    fits = {}
    for name, (f, names, guesses, _) in MODELS.items():
        k = len(names)
        bounds = ((-np.inf, 0, 1e-9), (np.inf, np.inf, np.inf)) if k == 3 \
            else (-np.inf, np.inf)
        best = None
        for p0 in guesses(P, R):
            try:
                popt, pcov = curve_fit(f, P, R, p0=p0, sigma=sR,
                                       absolute_sigma=False, bounds=bounds,
                                       maxfev=50000)
            except (RuntimeError, ValueError):
                continue
            chi2 = float(np.sum(((R - f(P, *popt)) / sR) ** 2))
            if best is None or chi2 < best["chi2"]:
                best = {"params": popt, "errors": np.sqrt(np.diag(pcov)),
                        "chi2": chi2}
        if best is not None:
            miss = R - f(P, *best["params"])
            r2 = 1 - np.sum(miss**2) / np.sum((R - R.mean())**2)
            best["r2"] = float(r2)
            best["r2_adj"] = (float(1 - (1 - r2) * (len(P) - 1)
                                    / (len(P) - k))
                              if len(P) > k else np.nan)
            # the typical miss, as a percentage of the data
            best["miss_pct"] = float(100 * np.sqrt(np.mean((miss / R)**2)))
        fits[name] = best
    return fits


def local_exponents(P, R):
    """d lnR / d lnP between neighbouring points, at their geometric mean
    power; pairs of (nearly) equal power are skipped."""
    lp, lr = np.log(P), np.log(R)
    keep = np.diff(lp) > 0.05
    return (np.exp((lp[:-1] + lp[1:]) / 2)[keep],
            (np.diff(lr) / np.diff(lp))[keep])


def within_point_exponent(runs, dead_time_ns=0.0, bin_s=WITHIN_BIN_S):
    """The slope of ln(counts) against ln(power) over bin_s bins inside each
    point of the runs, each point taken about its own mean, so that only the
    power's wander during a count enters. Returns (slope, error), or None if
    the runs lack the per-point readings."""
    runs = [runs] if isinstance(runs, dict) else runs
    xs, ys = [], []
    for run, point in ((run, point) for run in runs
                       for point in run["points"]):
        period_s = run["period_ns"] * 1e-9
        readout_s = run["readout_ns"] * 1e-9
        counts = np.asarray(point.get("counts", []), float)
        t_meter = np.asarray(point.get("meter_time_s", []), float)
        meter = np.asarray(point.get("meter_power_w", []), float)
        if counts.size < 2 or meter.size < 2:
            continue
        t_counts = (np.arange(counts.size) + 1) * period_s
        edges = np.arange(0.0, t_counts[-1] + 1e-9, bin_s)
        c_bins, p_bins = [], []
        for start, stop in zip(edges[:-1], edges[1:]):
            c = counts[(t_counts >= start) & (t_counts < stop)]
            m = meter[(t_meter >= start) & (t_meter < stop)]
            if c.size and m.size:
                c_bins.append(c.mean())
                p_bins.append(m.mean())
        if len(c_bins) < 3:
            continue
        x = np.log(np.asarray(p_bins) / np.mean(p_bins))
        y = np.log(np.asarray(c_bins) / np.mean(c_bins))
        if dead_time_ns:  # the correction steepens small changes by this
            rate = np.mean(c_bins) / readout_s
            y = y / (1 - rate * dead_time_ns * 1e-9)
        xs.append(x)
        ys.append(y)
    if not xs:
        return None
    x, y = np.concatenate(xs), np.concatenate(ys)
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    error = np.sqrt(np.sum(residual**2) / (x.size - 2)
                    / np.sum((x - x.mean())**2))
    return float(slope), float(error)


def best_model(fits):
    """The model with the highest adjusted R^2."""
    scores = {n: f["r2_adj"] for n, f in fits.items()
              if f is not None and np.isfinite(f["r2_adj"])}
    return max(scores, key=scores.get)


def fmt_r2(r2):
    """R^2 with enough digits to show 1 - R^2 to two significant figures."""
    if not np.isfinite(r2):
        return "n/a"
    left = 1 - r2
    digits = 3 if left <= 0 else max(3, int(np.ceil(-np.log10(left))) + 1)
    return f"{r2:.{digits}f}"


def report(fits, data, local, within):
    """Print each model's fit, each run's offset from the best one, and the
    model-free exponents."""
    best = best_model(fits)
    print("\n" + ", ".join(
        f"{label}: {P.size} point{'s' * (P.size != 1)}, "
        f"{P.min():.2f}-{P.max():.2f} mW" for label, P, _, _ in data))
    print(f"\n{'model':24s}{'formula':31s}{'R^2':>10s}{'adj. R^2':>10s}"
          f"{'typical miss':>14s}   parameters")
    for name, fit in fits.items():
        if fit is None:
            print(f"{name:24s}  (didn't converge)")
            continue
        params = ", ".join(
            f"{label.split()[0]} = {v:.4g} +/- {e:.2g}"
            + (f" {label.split()[1]}" if " " in label else "")
            for label, v, e in zip(MODELS[name][1], fit["params"],
                                   fit["errors"]))
        print(f"{name:24s}{FORMULAS[name][0]:31s}{fmt_r2(fit['r2']):>10s}"
              f"{fmt_r2(fit['r2_adj']):>10s}{fit['miss_pct']:12.2f} %"
              f"   {params}")
    print(f"\nbest: {best}")
    if len(data) > 1:
        f, params = MODELS[best][0], fits[best]["params"]
        print("each run against it, on average: " + ", ".join(
            f"{label} {100 * np.mean(R / f(P, *params) - 1):+.2f} %"
            for label, P, R, _ in data))
    for label, _, exponents in local:
        if exponents.size:
            print(f"local exponents, {label}, low to high power: "
                  + ", ".join(f"{e:.2f}" for e in exponents))
    if within is not None:
        print(f"within-point exponent: {within[0]:.2f} +/- {within[1]:.2f}")
    else:
        print("within-point exponent: none, as the meter wasn't read during "
              "the counts")
    print("(one-photon: 1, two-photon: 2, at low power)")


def model_name(name):
    """A model's name in MODELS, from that name or one of ALIASES."""
    chosen = ALIASES.get(name, name)
    if chosen not in MODELS:
        raise ValueError(
            f"No model called {name!r}: choose from " + ", ".join(
                f"{n!r}" for n in MODELS) + ", or 'one-photon' for linear, "
            "'two-photon' for quadratic")
    return chosen


def wavelength_colours(waves):
    """The colour of each of the wavelengths waves (nm), as a function of
    the wavelength, and the colour scale it comes from, for a colour bar:
    the usual ten colours for up to LEGEND_WAVELENGTHS wavelengths (with no
    scale, None), and for more, WAVELENGTH_CMAP from the shortest to the
    longest, so that no two share a colour."""
    waves = np.unique(np.round(np.asarray(waves, dtype=float), 3))
    scale = None
    if waves.size <= min(LEGEND_WAVELENGTHS, 10):  # the cycle has ten
        colours = [f"C{k}" for k in range(waves.size)]
    else:
        cmap = LinearSegmentedColormap.from_list(
            WAVELENGTH_CMAP, plt.get_cmap(WAVELENGTH_CMAP)(
                np.linspace(*WAVELENGTH_CMAP_RANGE, 256)))
        scale = ScalarMappable(Normalize(waves.min(), waves.max()), cmap)
        colours = list(scale.to_rgba(waves))

    def colour(nm):
        return colours[int(np.argmin(np.abs(waves - nm)))]
    return colour, scale


def _legend(ax, **kwargs):
    """ax's legend, unless nothing in ax has a label for it."""
    if ax.get_legend_handles_labels()[0]:
        ax.legend(**kwargs)


def figure(analyses, table, dropped, fits=None, dead_time_ns=0.0, title="",
           parameter_model="one-photon saturation"):
    """The one figure. Left, the four fit panels for analyses (see _fit_one):
    one wavelength's in full, or several together. Middle, from table (see
    merged_points) and dropped: the routine's two right-hand panels for
    every run and wavelength. Right, from fits (by wavelength, see
    fit_table): parameter_model's parameters against wavelength. A
    wavelength has the same colour in every panel; with more than
    LEGEND_WAVELENGTHS, a colour bar over the panels gives it."""
    fig = plt.figure(figsize=(23, 9), constrained_layout=True)
    layout = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1, 0.75))
    panels = [fig.add_subplot(layout[row, col])
              for row, col in ((0, 0), (0, 1), (1, 0), (1, 1))]
    waves = np.unique(np.round(np.concatenate(
        [table["nm"], [d["wavelength_nm"] for d in dropped]]), 3))
    colour, scale = wavelength_colours(waves)
    if len(analyses) == 1:
        _draw_one(*panels, analyses[0])
    elif analyses:
        _draw_many(*panels, analyses, colour)
    else:
        panels[0].text(0.5, 0.5, "too few points at any wavelength to fit",
                       ha="center", transform=panels[0].transAxes)
    ax_all = fig.add_subplot(layout[0, 2])
    _draw_combined(fig, ax_all, fig.add_subplot(layout[1, 2]), table,
                   dropped, dead_time_ns, colour)
    if scale is not None:  # over every panel coloured by wavelength
        bar = fig.colorbar(
            scale, ax=[ax_all] + (panels if len(analyses) > 1 else []),
            location="top", shrink=0.5, aspect=70)
        bar.set_label("wavelength (nm)")
        # a small tick at each wavelength measured
        bar.ax.xaxis.set_minor_locator(ticker.FixedLocator(waves))
    _draw_parameters(fig, layout[:, 3], fits or {}, parameter_model)
    fig.suptitle(title)
    return fig


def _draw_parameters(fig, cell, fits, model="one-photon saturation"):
    """The right-hand column: model's parameters fitted at each
    wavelength, against wavelength, a small panel each, and the power law's
    exponent n below them. Error bars too long for the panel run off its
    edge."""
    labels = MODELS[model][1]
    rows = [(model, i, label) for i, label in enumerate(labels)]
    if model != "power law":
        rows.append(("power law", 1, "n"))
    grid = cell.subgridspec(len(rows), 1)
    axes = []
    for i in range(len(rows)):
        axes.append(fig.add_subplot(grid[i],
                                    sharex=axes[0] if axes else None))
    waves = sorted(fits)
    if not waves:
        axes[0].text(0.5, 0.5, "no wavelength fitted", ha="center",
                     transform=axes[0].transAxes)
    for ax, (name, index, label) in zip(axes, rows):
        found = [(nm, fits[nm][name]["params"][index],
                  fits[nm][name]["errors"][index])
                 for nm in waves if fits[nm].get(name) is not None]
        symbol, *unit = label.split()
        symbol = {"Rs": "$R_s$", "Ps": "$P_s$"}.get(symbol, symbol)
        ax.set_ylabel(symbol + (f" ({unit[0].replace('^2', '²')})"
                                if unit else ""))
        if not found:
            continue
        x, y, e = (np.array(v) for v in zip(*found))
        ax.plot(x, y, "-", color="0.65", lw=1, zorder=1)
        ax.errorbar(x, y, yerr=e, fmt="o", color=MODELS[name][3], capsize=3,
                    zorder=2)
        span = np.ptp(y) or abs(y).max() or 1.0
        reach = np.minimum(np.nan_to_num(e, nan=0.0), span)
        low = np.min(y - reach) - 0.15 * span
        high = np.max(y + reach) + 0.15 * span
        if name == "power law":  # keep n = 1, one-photon, in view
            low, high = min(low, 0.9), max(high, 1.05)
            ax.axhline(1, ls="--", color="0.5", lw=1)
            ax.text(x.min(), 1, " one-photon", va="top", color="0.4",
                    fontsize=8, clip_on=True)
        ax.set_ylim(low, high)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("wavelength (nm)")
    if 0 < len(waves) <= 12:
        axes[-1].set_xticks(waves)
        axes[-1].set_xticklabels([f"{nm:g}" for nm in waves])
    axes[0].set_title(f"{model} at each wavelength\n"
                      f"{FORMULAS[model][1]}", fontsize=10)


def _draw_one(ax_fit, ax_log, ax_res, ax_exp, analysis):
    """The four fit panels at one wavelength: the fits, log-log with slopes
    1 and 2, residuals, and the local exponent."""
    data, fits = analysis["data"], analysis["fits"]
    local, within = analysis["local"], analysis["within"]
    P, R = _pooled(data)[:2]
    grid = np.linspace(0, 1.05 * P.max(), 400)

    for ax in (ax_fit, ax_log):
        for (label, p, r, s), marker in zip(data, RUN_MARKERS):
            ax.errorbar(p, r, yerr=s, fmt=marker, color="k", ms=5,
                        capsize=2, zorder=3,
                        label=label if len(data) > 1 else "data")
        for i, (cp, cr, _) in enumerate(analysis["compare"]):
            ax.plot(cp, cr, "o", mfc="none", mec="k", ms=7,
                    label="other run" if i == 0 else None, zorder=3)
    for name, fit in fits.items():
        if fit is None or name == "power law":
            continue
        f, _, _, color = MODELS[name]
        ax_fit.plot(grid, f(grid, *fit["params"]), color=color,
                    label=f"{name}: {FORMULAS[name][1]} "
                          f"($R^2$ = {fmt_r2(fit['r2'])})")
    ax_fit.set_xlim(0, grid[-1])
    ax_fit.set_ylim(bottom=0)
    ax_fit.set_xlabel("power after the dichroic (mW)")
    ax_fit.set_ylabel("count rate (kcps)")
    ax_fit.set_title(f"fits at {analysis['nm']:g} nm (extended to zero "
                     "power)")
    ax_fit.legend(fontsize=8)

    # Log-log: slopes 1 and 2 through the lowest-power point, and the fit.
    span = np.geomspace(P.min() / 1.2, P.max() * 1.2, 50)
    _slope_guides(ax_log, span, P[0], R[0])
    pl = fits.get("power law")
    if pl is not None:
        A, n = pl["params"]
        ax_log.plot(span, A * span**n, color=MODELS["power law"][3],
                    label=f"power law {FORMULAS['power law'][1]}: "
                          f"n = {n:.3f} +/- {pl['errors'][1]:.3f}")
    _finish_log(ax_log, span)

    ax_res.axhline(0, color="0.6", lw=1)
    for name, fit in fits.items():
        if fit is None:
            continue
        f, _, _, color = MODELS[name]
        ax_res.plot(P, 100 * (R - f(P, *fit["params"])) / R, "o-",
                    color=color, ms=4,
                    label=f"{name}: {FORMULAS[name][1]}")
    ax_res.set_xlabel("power after the dichroic (mW)")
    ax_res.set_ylabel("data - fit (% of data)")
    ax_res.set_title("residuals")
    ax_res.legend(fontsize=8)

    measured = np.linspace(P.min(), P.max(), 200)
    sat = fits.get("one-photon saturation")
    if sat is not None:
        B, Rs, Ps = sat["params"]
        curve = measured * Rs * Ps / ((measured + Ps) ** 2
                                      * _sat1(measured, B, Rs, Ps))
        ax_exp.plot(measured, curve, color=MODELS["one-photon saturation"][3],
                    label="one-photon saturation fit, "
                          + FORMULAS["one-photon saturation"][1])
    if within is not None:
        ax_exp.fill_between(measured[[0, -1]], within[0] - within[1],
                            within[0] + within[1], color="C9", alpha=0.35,
                            label=f"within points: {within[0]:.2f} +/- "
                                  f"{within[1]:.2f}")
    for (label, p, exponents), marker in zip(local, RUN_MARKERS):
        ax_exp.plot(p, exponents, marker, color="k",
                    label="between neighbouring points"
                    + (f", {label}" if len(local) > 1 else ""))
    _finish_exponent(ax_exp, P.min(), grid[-1])


def _draw_many(ax_fit, ax_log, ax_res, ax_exp, analyses, colour=None):
    """The four fit panels with several wavelengths together, each in its
    colour, colour(nm) (by default from wavelength_colours): each one's best
    fit (extended to zero power), its power law on log-log, the residuals
    of its best fit, and its local exponents. Up to LEGEND_WAVELENGTHS
    wavelengths, the legends name each one, with its best model and R^2
    or exponent. With more, the colour bar gives the wavelength (see
    figure), each best fit's line style its model, keyed in the legend,
    and the table printed the rest."""
    if colour is None:
        colour = wavelength_colours([an["nm"] for an in analyses])[0]
    named = len(analyses) <= LEGEND_WAVELENGTHS
    pooled = [_pooled(an["data"]) for an in analyses]
    top = max(P.max() for P, _, _ in pooled)
    grid = np.linspace(0, 1.05 * top, 400)
    span = np.geomspace(min(P.min() for P, _, _ in pooled) / 1.2,
                        top * 1.2, 50)
    winners = set()
    for an, (P, R, sR) in zip(analyses, pooled):
        color, nm, fits = colour(an["nm"]), an["nm"], an["fits"]
        best = best_model(fits)
        winners.add(best)
        line = "-" if named else MODEL_LINES[best]
        f, params = MODELS[best][0], fits[best]["params"]
        for ax in (ax_fit, ax_log):
            ax.errorbar(P, R, yerr=sR, fmt="o", color=color, ms=4,
                        capsize=2, zorder=3)
        ax_fit.plot(grid, f(grid, *params), color=color, ls=line,
                    label=f"{nm:g} nm: {best}, {FORMULAS[best][1]} ($R^2$ = "
                          f"{fmt_r2(fits[best]['r2'])})" if named else None)
        law = fits.get("power law")
        if law is not None:
            A, n = law["params"]
            ax_log.plot(span, A * span**n, color=color,
                        label=f"{nm:g} nm: n = {n:.3f} +/- "
                              f"{law['errors'][1]:.3f}" if named else None)
        ax_res.plot(P, 100 * (R - f(P, *params)) / R, marker="o", ls=line,
                    color=color, ms=4,
                    label=f"{nm:g} nm: {best}, {FORMULAS[best][1]}"
                    if named else None)
        for (_, p, exponents), marker in zip(an["local"], RUN_MARKERS):
            ax_exp.plot(p, exponents, marker, color=color, ms=5)
        if named:
            ax_exp.plot([], [], "o", color=color, label=f"{nm:g} nm")
    if not named:  # the key to the line styles, for the models that won
        for name in MODELS:
            if name in winners:
                ax_fit.plot([], [], color="0.3", ls=MODEL_LINES[name],
                            label=f"{name}: {FORMULAS[name][1]}")
    ax_fit.set_xlim(0, grid[-1])
    ax_fit.set_ylim(bottom=0)
    ax_fit.set_xlabel("power after the dichroic (mW)")
    ax_fit.set_ylabel("count rate (kcps)")
    ax_fit.set_title("best fit at each wavelength (extended to zero power)")
    _legend(ax_fit, fontsize=8, title=None if named else "best fit",
            title_fontsize=8)

    lowest = min(range(len(pooled)), key=lambda k: pooled[k][0][0])
    _slope_guides(ax_log, span, pooled[lowest][0][0], pooled[lowest][1][0])
    _finish_log(ax_log, span)
    ax_log.set_title("log-log; lines: power law "
                     + FORMULAS["power law"][1])

    ax_res.axhline(0, color="0.6", lw=1)
    ax_res.set_xlabel("power after the dichroic (mW)")
    ax_res.set_ylabel("data - best fit (% of data)")
    ax_res.set_title("residuals of each wavelength's best fit")
    _legend(ax_res, fontsize=8)
    _finish_exponent(ax_exp, span.min() * 1.2, grid[-1])


def _slope_guides(ax, span, P0, R0):
    """Slopes 1 and 2 on log-log, through (P0, R0)."""
    for slope, style in ((1, "--"), (2, ":")):
        ax.plot(span, R0 * (span / P0) ** slope, style, color="0.4",
                label=f"slope {slope} ({'one' if slope == 1 else 'two'}"
                      "-photon)")


def _finish_log(ax, span):
    ax.set_xscale("log")
    ax.set_yscale("log")
    _plain_log_ticks(ax.xaxis, span.min(), span.max())
    _plain_log_ticks(ax.yaxis, *ax.get_ylim())
    ax.set_xlabel("power after the dichroic (mW)")
    ax.set_ylabel("count rate (kcps)")
    ax.set_title("log-log")
    ax.legend(fontsize=8)


def _finish_exponent(ax, label_at, right):
    for level, label in ((1, "one-photon"), (2, "two-photon")):
        ax.axhline(level, ls="--", color="0.5", lw=1)
        ax.text(label_at, level + 0.04, label, color="0.4", fontsize=9)
    ax.set_ylim(0, 2.3)
    ax.set_xlim(0, right)
    ax.set_xlabel("power after the dichroic (mW)")
    ax.set_ylabel("local exponent  d lnR / d lnP")
    ax.set_title("local exponent")
    _legend(ax, fontsize=8, loc="lower left")


def _pooled(data):
    """All the runs' points in one set, sorted by power."""
    P, R, sR = (np.concatenate([d[i] for d in data]) for i in (1, 2, 3))
    order = np.argsort(P)
    return P[order], R[order], sR[order]


def merged_points(runs, labels, dead_time_ns=0.0):
    """Every point of the runs in one table, a dict of arrays: wavelength
    (nm), target (mW), power and its scatter (mW), count rate and its error
    (kcps), and the run it came from."""
    rows = [(nm, round(1e3 * point["target_power_w"], 6),
             1e3 * point["power_w"],
             1e3 * _num(point.get("power_std_w")), point["count_rate_kcps"],
             _num(point.get("count_rate_err_kcps")), label)
            for run, label in zip(runs, labels)
            for point, nm in zip(run["points"], run_wavelengths(run))]
    table = {key: np.array([row[i] for row in rows],
                           dtype=object if key == "run" else float)
             for i, key in enumerate(("nm", "target_mw", "P", "sP", "R",
                                      "sR", "run"))}
    table["R"], table["sR"] = _dead_time(table["R"], table["sR"],
                                         dead_time_ns)
    return table


def fit_table(table):
    """Fit every wavelength in table (see merged_points) with at least 4
    points, and print a line for each. Returns the fits by wavelength."""
    fits = {}
    print("\nmodels, with R the count rate (kcps) and P the power before the "
          "dichroic (mW):")
    for name, (text, _) in FORMULAS.items():
        print(f"  {name:24s}{text}")
    print(f"\n{'nm':>6} {'points':>6} {'power (mW)':>12}  {'best fit':24s}"
          f"{'R^2':>10} {'typical miss':>13}   power-law exponent")
    for nm in np.unique(np.round(table["nm"], 3)):
        here = np.isclose(table["nm"], nm, atol=1e-3)
        order = np.argsort(table["P"][here])
        P, R = table["P"][here][order], table["R"][here][order]
        sR = _usable_errors(table["sR"][here][order], R)
        line = f"{nm:6g} {P.size:6d} {P.min():6.2f}-{P.max():<6.2f}"
        if P.size < 4:
            print(line + "  too few points to fit")
            continue
        fits[float(nm)] = fit = fit_models(P, R, sR)
        best = best_model(fit)
        law = fit.get("power law")
        exponent = (f"{law['params'][1]:.3f} +/- {law['errors'][1]:.3f}"
                    if law else "n/a")
        print(line + f"  {best:24s}{fmt_r2(fit[best]['r2']):>10} "
              f"{fit[best]['miss_pct']:11.2f} %   {exponent}")
    print("(typical miss: how far the best fit sits from a typical point;"
          " a wavelength\nwell above the others has points that don't sit on "
          "one smooth curve.\npower-law exponent: 1 for one-photon, 2 for "
          "two-photon, lower as either saturates)")
    return fits


def _draw_combined(fig, ax, ax_map, table, dropped, dead_time_ns=0.0,
                   colour=None):
    """The routine's two right-hand panels, for every run and wavelength
    together: each point's count rate against its power, each wavelength in
    its colour, colour(nm) (by default from wavelength_colours), and the
    map over wavelength and target power. A dropped point is marked x, as
    the routine marks a lock that didn't end "ok" (a red cross on the map),
    or + if excluded by hand, keyed once in grey; a map cell measured more
    than once shows the mean. Up to LEGEND_WAVELENGTHS wavelengths, the
    legend names each one; with more, the colour bar does (see figure)."""
    gone = {key: np.array([d[field] for d in dropped], dtype=float)
            for key, field in (("nm", "wavelength_nm"),
                               ("target_mw", "target_mw"), ("P", "power_mw"),
                               ("R", "count_rate_kcps"))}
    gone["R"], _ = _dead_time(gone["R"], 0.0, dead_time_ns)
    waves = np.unique(np.round(np.concatenate([table["nm"], gone["nm"]]), 3))
    if colour is None:
        colour = wavelength_colours(waves)[0]
    named = waves.size <= LEGEND_WAVELENGTHS
    lock = np.array([d["why"].startswith("lock") for d in dropped],
                    dtype=bool)
    kinds = ((lock, "x", "dropped: lock not ok"),
             (~lock, "+", "dropped: excluded by hand"))
    for nm in waves:
        color = colour(nm)
        here = np.isclose(table["nm"], nm, atol=1e-3)
        if here.any():
            ax.errorbar(table["P"][here], table["R"][here],
                        xerr=table["sP"][here], yerr=table["sR"][here],
                        fmt="o", color=color, capsize=3,
                        label=f"{nm:g} nm" if named else None)
        out = np.isclose(gone["nm"], nm, atol=1e-3)
        for kind, marker, _ in kinds:
            group = out & kind
            if group.any():
                ax.plot(gone["P"][group], gone["R"][group], marker,
                        color=color, ms=8, mew=2)
    for kind, marker, label in kinds:  # one key for every wavelength
        if kind.any():
            ax.plot([], [], marker, color="0.35", ms=8, mew=2, label=label)
    ax.set_xlabel("power after the dichroic (mW)")
    ax.set_ylabel("count rate (kcps)")
    ax.set_title("count rate vs. power, all runs")
    _legend(ax, fontsize=8)

    targets = np.unique(np.round(np.concatenate([table["target_mw"],
                                                 gone["target_mw"]]), 3))
    cells = np.full((targets.size, waves.size), np.nan)
    for i, target in enumerate(targets):
        for j, nm in enumerate(waves):
            here = (np.isclose(table["target_mw"], target, atol=1e-3)
                    & np.isclose(table["nm"], nm, atol=1e-3))
            if here.any():
                cells[i, j] = table["R"][here].mean()
    image = ax_map.imshow(cells, origin="lower", aspect="auto",
                          interpolation="nearest", cmap="viridis")
    fig.colorbar(image, ax=ax_map, label="count rate (kcps)")
    marks = [(np.argmin(np.abs(waves - nm)), np.argmin(np.abs(targets - t)))
             for nm, t in zip(gone["nm"], gone["target_mw"])]
    if marks:
        ax_map.plot(*np.transpose(marks), "x", color="r", ms=8, mew=2)
    for axis, values in ((ax_map.xaxis, waves), (ax_map.yaxis, targets)):
        ticks = np.arange(0, values.size,
                          max(1, int(np.ceil(values.size / 12))))
        axis.set_ticks(ticks)
        axis.set_ticklabels([f"{values[i]:g}" for i in ticks])
    ax_map.set_xlabel("wavelength (nm)")
    ax_map.set_ylabel("target power (mW)")
    ax_map.set_title("count rate map, all runs")


def _fit_one(nm, runs, labels, compare_runs=(), dead_time_ns=0.0,
             detail=True):
    """The full analysis at one wavelength, stacking the points every run
    has there: a dict of the data, fits, local and within-point exponents
    and compared runs, for the figure; None with under 4 points. With
    detail, prints the fits in full. compare_runs: (label, run) to draw as
    open circles and check against the best fit, without fitting them."""
    here = [(label, select_wavelength(run, nm))
            for run, label in zip(runs, labels)]
    here = [(label, run) for label, run in here if run.get("points")]
    data = [(label, *rates(run, dead_time_ns)) for label, run in here]
    P, R, sR = _pooled(data)
    if P.size < 4:  # the three-parameter models need more points than that
        print(f"{nm:g} nm: only {P.size} points, too few for the fit "
              "panels")
        return None
    checks = {
        # per point in runs that map several wavelengths, else the run's
        "leak ratio": [run["points"][0].get("leak_ratio",
                                            run.get("leak_ratio"))
                       for _, run in here],
        "readout": [run.get("readout_ns") for _, run in here],
    }
    for key, values in checks.items():
        if len(set(values)) > 1:
            print(f"[warning] at {nm:g} nm the runs differ in {key}, so "
                  "stacking them may not be fair: " + ", ".join(
                      f"{label} {value}"
                      for (label, _), value in zip(here, values)))
    fits = fit_models(P, R, sR)
    local = [(label, *local_exponents(p, r)) for label, p, r, _ in data]
    within = within_point_exponent([run for _, run in here], dead_time_ns)
    if detail:
        print(f"\n===== {nm:g} nm =====")
        report(fits, data, local, within)

    compare = []
    best = best_model(fits)
    for label, run in compare_runs:
        run = select_wavelength(run, nm)
        if not run.get("points"):
            continue
        compare.append(rates(run, dead_time_ns))
        cp, cr, _ = compare[-1]
        for p, r, q in zip(cp, cr, MODELS[best][0](cp,
                                                   *fits[best]["params"])):
            print(f"{label}: {p:.3f} mW, {r:.1f} kcps; {best} predicts "
                  f"{q:.1f} ({100 * (r / q - 1):+.1f} %)")
    return {"nm": nm, "data": data, "fits": fits, "local": local,
            "within": within, "compare": compare}


def main(files, folder="", wavelength_nm=None, compare_files=(),
         dead_time_ns=0.0, require_ok=True, exclude=(),
         parameter_model="one-photon saturation", save=True):
    """Merge runs, dropping the routine's red crosses and anything in
    exclude (see clean_run), fit every wavelength, and draw the one
    figure, its fit panels for wavelength_nm (None for all, a number, or a
    list): see the docstring at the top. No figure is saved; with save, the
    points and fits go into <name>-fit.txt next to the first run. files and
    folder as for find_runs. compare_files: other runs, found the same way,
    to draw as open circles and check against the best fit, without fitting
    them (with one wavelength in the fit panels). parameter_model: the model
    whose parameters the right-hand column plots against wavelength, any in
    MODELS or ALIASES. Returns the fits by wavelength."""
    parameter_model = model_name(parameter_model)  # a wrong name stops here
    found = find_runs(files, folder)
    files, runs, labels, dropped = [], [], [], []
    for file in found:
        run = load_run(file)
        label = run.get("timestamp") or Path(str(file)).stem
        run, bad = clean_run(run, label, require_ok, exclude)
        dropped += bad
        if not run.get("points"):
            print(f"skipping {label}: no points left")
            continue
        files.append(file)
        runs.append(run)
        labels.append(label)
    for d in dropped:
        print(f"dropped: {d['run']}  {d['wavelength_nm']:g} nm, target "
              f"{d['target_mw']:g} mW: {d['why']}")
    if not runs:
        raise ValueError("None of the runs has any points left to fit")
    table = merged_points(runs, labels, dead_time_ns)
    print(f"\n{len(runs)} run{'s' * (len(runs) > 1)}: {table['P'].size} "
          f"points kept, {len(dropped)} dropped")
    fits = fit_table(table)

    waves = np.unique(np.round(table["nm"], 3))
    chosen = (waves if wavelength_nm is None
              else np.atleast_1d(np.asarray(wavelength_nm, dtype=float)))
    compare_runs = [(load_run(f).get("timestamp") or Path(str(f)).stem,
                     load_run(f))
                    for f in (find_runs(compare_files, folder)
                              if compare_files else [])]
    analyses = [_fit_one(float(nm), runs, labels,
                         compare_runs if len(chosen) == 1 else (),
                         dead_time_ns, detail=len(chosen) == 1)
                for nm in chosen]
    analyses = [an for an in analyses if an is not None]
    title = (" + ".join(labels)
             + ("   fits at " + ", ".join(f"{an['nm']:g}" for an in analyses)
                + " nm" if analyses else "")
             + (f"   dead time {dead_time_ns:g} ns corrected"
                if dead_time_ns else ""))
    figure(analyses, table, dropped, fits, dead_time_ns, title,
           parameter_model)
    path = Path(str(files[0]))
    out = path.parent if path.parent.is_dir() else Path.cwd()
    if save:
        record = {
            "runs": labels,
            "dead_time_ns": dead_time_ns,
            # every point kept, with its run; powers in mW, rates in kcps
            "points": [dict(zip(("wavelength_nm", "target_mw", "power_mw",
                                 "power_scatter_mw", "count_rate_kcps",
                                 "count_rate_err_kcps", "run"), row))
                       for row in zip(*(table[key].tolist() for key in
                                        ("nm", "target_mw", "P", "sP", "R",
                                         "sR", "run")))],
            "dropped": dropped,
            # each model's formula, with R the count rate (kcps) and P the
            # power before the dichroic (mW)
            "formulas": {name: text for name, (text, _) in FORMULAS.items()},
            # at each wavelength fitted: the best model, and every model's
            # parameters (named as in MODELS), errors and R^2
            "fits": {f"{nm:g}": {
                "best": best_model(fit),
                "models": {
                    name: {"params": dict(zip(
                               [label.split()[0] for label in MODELS[name][1]],
                               f["params"].tolist())),
                           "errors": f["errors"].tolist(),
                           "r2": f["r2"], "r2_adj": f["r2_adj"]}
                    for name, f in fit.items() if f is not None}}
                for nm, fit in fits.items()},
        }
        (out / f"{path.stem}-fit.txt").write_text(json.dumps(record,
                                                             indent=1))
        print(f"points and fits: {out / (path.stem + '-fit.txt')}")
    return fits


if __name__ == "__main__":
    # The runs to merge: edit these and run the file. FILES can hold run
    # names in FOLDER (with or without .txt), wildcards such as
    # "2026_11_01-1*", full paths (which ignore FOLDER), or a folder, which
    # takes every run in it. Keep the r before each path's quotes.
    FOLDER = (r"G:\nvdata\pc_cryo\branch_master"
              r"\confocal_tisapph_counts_vs_power\2026_12")
    FILES = [
        # "2026_12_01-10_50_12-tisapph-counts-vs-power-pd",
        "2026_12_01-12_13_35-tisapph-counts-vs-power-pd-below-696p3nm",  
    ]
    # The wavelengths for the four fit panels: None for every one together,
    # one (e.g. 735) for its fits in full, or a list (e.g. [725, 735]). The
    # table and the two combined panels cover every wavelength anyway.
    WAVELENGTH_NM = None
    # Points dropped: the routine's red crosses, a lock that didn't end
    # "ok" (unless REQUIRE_LOCK_OK is False), and any listed here as
    # (wavelength in nm, target in mW), e.g. [(725, 8)]. All else is kept.
    REQUIRE_LOCK_OK = True
    EXCLUDE = []
    # Write the points kept, the dropped ones and the fits to <name>-fit.txt
    # next to the first run. No figure is saved either way.
    SAVE_DATA = True
    # The model whose parameters the right-hand column plots against
    # wavelength: "linear" (also "one-photon"), "quadratic" (also
    # "two-photon"), "power law", "one-photon saturation" or
    # "two-photon saturation".
    PARAMETER_MODEL = "linear"
    # Your APD's dead time, to correct the counts for it; 0 for none.
    DEAD_TIME_NS = 0

    if len(sys.argv) > 1:  # full paths from a terminal instead
        main(sys.argv[1:], wavelength_nm=WAVELENGTH_NM,
             dead_time_ns=DEAD_TIME_NS, require_ok=REQUIRE_LOCK_OK,
             exclude=EXCLUDE, parameter_model=PARAMETER_MODEL,
             save=SAVE_DATA)
    else:
        main(FILES, folder=FOLDER, wavelength_nm=WAVELENGTH_NM,
             dead_time_ns=DEAD_TIME_NS, require_ok=REQUIRE_LOCK_OK,
             exclude=EXCLUDE, parameter_model=PARAMETER_MODEL,
             save=SAVE_DATA)
    plt.show()




