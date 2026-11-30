"""
Correlated randomized quantum spectroscopy analysis.

Features:
    - Partial acquisition support
    - Pooled SCC reference normalization
    - Four-phase correlation extraction
    - Average correlation traces with programmed sequence panel
    - Configurable contrast/polarity selection for the primary average
    - All NVs retained and ranked; filtered, contrast-weighted and unfiltered averages
    - Individual NV correlation traces with matching FFTs
    - FFT spectra
    - Larmor-frequency fitting
    - Multiple compatible input files (pooled before normalization)
    - Interactive plotting and one multipage PDF for all combined datasets
    - Data manager saving of numerical results
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _count_sums(raw, run_indices=None):
    """Sum photon counts in complete runs, in canonical step order.

    Reduce each acquisition before combining, so even large file lists do
    not require concatenating all raw count tensors in memory.
    """
    p = raw["rqs_correlation_protocol"]
    counts = np.asarray(raw["counts"])
    if counts.ndim != 5 or counts.shape[0] != 2:
        raise ValueError("Invalid SCC count dimensions")
    if counts.shape[-1] < 2 or counts.shape[-1] % 2:
        raise ValueError("SCC requires complete pairs of reference repetitions")
    if counts.shape[3] != len(p["steps"]):
        raise ValueError("Count/step mismatch")
    orders = raw["step_ind_master_list"]
    if len(orders) != counts.shape[2]:
        raise ValueError("Run metadata/count mismatch")
    valid = np.array([i for i, order in enumerate(orders) if order is not None], dtype=int)
    if run_indices is not None:
        valid = np.intersect1d(valid, run_indices)
    if not len(valid):
        raise ValueError("No completed runs")
    canonical = np.arange(counts.shape[3])
    for i in valid:
        if not np.array_equal(np.sort(orders[i]), canonical):
            raise ValueError(f"Invalid step order for run {i}")
    n_nv, n_steps, n_reps = counts.shape[1], counts.shape[3], counts.shape[4]
    signal = np.zeros((n_nv, n_steps), dtype=np.float64)
    ref_a = np.zeros(n_nv, dtype=np.float64)
    ref_b = np.zeros(n_nv, dtype=np.float64)
    # Bound temporary memory usage. Counts are indexed by canonical step ID,
    # not shuffled acquisition order, in Dioptric base_routine.
    for start in range(0, len(valid), 16):
        arr = np.take(counts, valid[start:start+16], axis=2)
        if not np.isfinite(arr).all():
            raise ValueError("Invalid photon counts in a completed run")
        signal += arr[0].sum(axis=(1, 3), dtype=np.float64)
        ref_a += arr[1, :, :, :, ::2].sum(axis=(1, 2, 3), dtype=np.float64)
        ref_b += arr[1, :, :, :, 1::2].sum(axis=(1, 2, 3), dtype=np.float64)
    return dict(signal=signal, ref_a=ref_a, ref_b=ref_b,
                signal_n=len(valid)*n_reps,
                reference_n=len(valid)*n_steps*(n_reps//2),
                valid=valid, n_reps=n_reps)


def _load_combined(sources, loader):
    """Pool compatible acquisitions with weights proportional to shot counts.

    Strict compatibility checks intentionally reject mismatched protocols or
    NV configurations, rather than silently averaging different experiments.
    """
    import hashlib
    import json
    if isinstance(sources, (str, Path)):
        sources = [sources]
    sources = list(sources)
    if not sources:
        raise ValueError("file_list is empty")
    pooled = None
    metadata = []
    baseline = None
    seen_stems = set()
    def signature(value):
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.generic):
                return obj.item()
            if hasattr(obj, "__dict__"):
                return vars(obj)
            raise TypeError(f"Cannot compare {type(obj)}")
        return json.dumps(value, sort_keys=True, default=convert)
    for source in sources:
        stem, raw = loader(source)
        stem = str(stem)
        if stem in seen_stems:
            raise ValueError(f"Duplicate input dataset: {stem}")
        seen_stems.add(stem)
        if "nv_list" not in raw:
            raise ValueError(f"Cannot verify NV identities for {stem}")
        proto = raw["rqs_correlation_protocol"]
        config = {
            "protocol": signature({k:v for k,v in proto.items() if k != "sha256"}),
            "NV configurations and ordering": signature(raw["nv_list"]),
            "microwave settings": signature({k:raw.get(k) for k in
                ("uwave_ind", "uwave_freq", "load_iq", "num_exps_per_rep")}),
        }
        if baseline is None:
            baseline = config
            first = {"rqs_correlation_protocol": proto}
        else:
            for key in baseline:
                if baseline[key] != config[key]:
                    raise ValueError(f"Cannot combine {stem}: mismatched {key}")
        part = _count_sums(raw)
        if part["signal"].shape[0] != len(raw["nv_list"]):
            raise ValueError(f"NV metadata/count mismatch in {stem}")
        if pooled is None:
            pooled = {key:part[key].copy() for key in ("signal", "ref_a", "ref_b")}
            pooled.update(signal_n=0, reference_n=0)
        elif pooled["signal"].shape != part["signal"].shape:
            raise ValueError(f"Count dimensions differ in {stem}")
        else:
            for key in ("signal", "ref_a", "ref_b"):
                pooled[key] += part[key]
        for key in ("signal_n", "reference_n"):
            pooled[key] += part[key]
        metadata.append(dict(stem=stem, requested=int(raw["num_runs"]),
                             completed=len(part["valid"]), reps=part["n_reps"],
                             valid_runs=part["valid"].tolist()))
        print(f"Loaded {stem}: {len(part['valid'])}/{raw['num_runs']} runs, "
              f"{part['n_reps']} reps/run")
        del raw, part
    first.update(num_runs=sum(m["requested"] for m in metadata),
                 num_reps=metadata[0]["reps"] if len({m["reps"] for m in metadata})==1 else "mixed",
                 pooled_counts=pooled, source_metadata=metadata)
    # Combined output name stays short even with many acquisitions.
    digest = hashlib.sha256(signature([m["stem"] for m in metadata]).encode()).hexdigest()[:10]
    stem = (metadata[0]["stem"] if len(metadata)==1 else
            f"{metadata[0]['stem']}-combined-{len(metadata)}files-{digest}")
    return stem, first


def extract(raw, run_indices=None):
    """Phase cycle after shot-weighted pooling of the two SCC references."""
    p = raw["rqs_correlation_protocol"]
    if "pooled_counts" in raw:
        if run_indices is not None:
            raise ValueError("Run subsets are unavailable after pooling")
        part = raw["pooled_counts"]
        valid_runs = np.arange(sum(m["completed"] for m in raw["source_metadata"]))
    else:
        part = _count_sums(raw, run_indices)
        valid_runs = part["valid"]
    sig = part["signal"] / part["signal_n"]
    ref_a = part["ref_a"] / part["reference_n"]
    ref_b = part["ref_b"] / part["reference_n"]

    # Preserve the reference polarity.
    delta = ref_a - ref_b

    # No contrast threshold or polarity selection at extraction. Only undefined division
    # (exactly zero or nonfinite reference difference) is masked.
    good = np.isfinite(delta) & (delta != 0)

    with np.errstate(divide="ignore", invalid="ignore"):
        M = (
            2 * sig
            - ref_a[:, None]
            - ref_b[:, None]
        ) / delta[:, None]

    M[~good] = np.nan

    pairs = [tuple(x) for x in p["pairs"]]
    lags = list(p["lags_ns"])

    G = np.zeros(
        (sig.shape[0], len(pairs), len(lags))
    )

    seen = {}

    for j, row in enumerate(p["steps"]):

        pair_ind = pairs.index(
            (row["r"], row["s"])
        )

        lag_ind = lags.index(row["lag_ns"])

        key = (pair_ind, lag_ind)

        seen.setdefault(key, []).append(
            (row["a"], row["b"])
        )

        G[:, pair_ind, lag_ind] += (
            row["weight"] * M[:, j] / 4
        )

    if (
        len(seen) != len(pairs) * len(lags)
        or any(
            len(v) != 4 or len(set(v)) != 4
            for v in seen.values()
        )
    ):
        raise ValueError("Incomplete phase cycle")

    return G, M, delta, valid_runs


def complex_spectrum(G, lags_ns):
    """
    Mean-subtracted, Hann-windowed FFT.
    """

    t = np.asarray(lags_ns, dtype=float) * 1e-9
    dt = np.diff(t)

    if (
        len(t) < 4
        or not np.allclose(
            dt, dt[0], rtol=1e-8, atol=1e-13
        )
        or dt[0] <= 0
    ):
        raise ValueError(
            "FFT requires a uniform increasing delay grid"
        )

    window = np.hanning(len(t))

    centered = G - np.mean(
        G, axis=-1, keepdims=True
    )

    fft = (
        2
        * np.fft.rfft(
            centered * window, axis=-1
        )
        / window.sum()
    )

    f = np.fft.rfftfreq(len(t), dt[0])

    return f, fft


def spectrum(G, lags_ns):

    f, fft = complex_spectrum(G, lags_ns)

    return f, np.abs(fft)


def fit_larmor(lags_ns, G, larmor_hz):
    """
    Fit offset + cosine + sine at the expected
    nuclear Larmor frequency.
    """

    t = np.asarray(lags_ns) * 1e-9

    omega = 2 * np.pi * larmor_hz

    X = np.column_stack(
        [
            np.ones(len(t)),
            np.cos(omega * t),
            np.sin(omega * t),
        ]
    )

    coef = np.linalg.lstsq(
        X, G, rcond=None
    )[0]

    offset, cos_amp, sin_amp = coef

    amplitude = np.hypot(
        cos_amp, sin_amp
    )

    phase = np.arctan2(
        -sin_amp, cos_amp
    )

    return {
        "offset": offset,
        "amplitude": amplitude,
        "phase_rad": phase,
        "cos_amp": cos_amp,
        "sin_amp": sin_amp,
        "fitted_trace": X @ coef,
    }


def plot_sequence(ax, protocol, r, s):
    """Draw the programmed sensing sequence for the selected mask pair.

    Pulse centers are read from the saved protocol (not reconstructed from
    the seed). The storage gap and boundary pulses are schematic; this is
    not a hardware timing trace.
    """
    from matplotlib.patches import Rectangle

    T = float(protocol["duration_us"])
    lag_us = np.asarray(protocol["lags_ns"], dtype=float) / 1000
    masks = protocol["masks"]
    if not isinstance(masks, dict):
        masks = {m["name"]: m for m in masks}

    gap = 0.65 * T  # display only: actual storage delay is scanned
    starts = (0.0, T + gap)
    end = 2 * T + gap
    colors = ("#2878B5", "#16836B")
    ax.axvspan(T, T + gap, color="#D9A441", alpha=0.12)
    ax.hlines(0, -0.12*T, end + 0.26*T, color="0.35", lw=1)

    for name, start, color in zip((r, s), starts, colors):
        mask = masks[name]
        centers = np.asarray(mask["pulse_centers_ns"], dtype=float) / 1000
        axes = mask.get("axes_deg", [None] * len(centers))
        if len(axes) != len(centers):
            axes = [None] * len(centers)
        ax.add_patch(Rectangle((start, -0.08), T, 0.88,
                               facecolor=color, edgecolor="none", alpha=0.08))
        for k, (t, phase) in enumerate(zip(centers, axes)):
            x = start + t
            ax.vlines(x, 0, 0.70, color=color, lw=2.7)
            if len(centers) <= 4:
                phase_name = {0: "X", 90: "Y", 180: "−X", 270: "−Y"}.get(phase, "")
                ax.text(x, 0.73 + 0.12*(k % 2),
                        f"π{phase_name}", ha="center", va="bottom", fontsize=9, color=color)
        ax.text(start+T/2, 1.10, f"{name}  |  {len(centers)} π pulses  |  T = {T:g} µs",
                ha="center", va="center", color=color, fontweight="semibold", fontsize=10)
        if len(centers) <= 4:
            times = ", ".join(f"{t:.3f}" for t in centers)
            ax.text(start+T/2, -0.26, f"π centers: {times} µs",
                    ha="center", va="center", fontsize=9, color=color)
        else:
            ax.text(start+T/2, -0.26, "Pulse positions from saved mask",
                    ha="center", va="center", fontsize=9, color=color)

    # Preparation, storage, retrieval and final projection pulses.
    # Their marker widths are schematic, not calibrated pulse durations.
    for x, text in zip((0, T, T+gap, end),
                       ("Prep π/2", "Store ±π/2", "Retrieve ±π/2", "Final π/2")):
        ax.vlines(x, 0, 0.43, color="0.15", lw=3)
        ax.text(x, -0.08, text, ha="center", va="top", fontsize=9)
    ax.annotate("SCC", xy=(end+0.22*T, 0.2), xytext=(end+0.04*T, 0.2),
                arrowprops=dict(arrowstyle="->", color="0.35"),
                va="center", fontsize=9)
    ax.text(T+gap/2, 0.48,
            f"Storage delay\n{lag_us.min():g}–{lag_us.max():g} µs\n({len(lag_us)} points)",
            ha="center", va="center", fontsize=10)
    ax.text(end/2, -0.48,
            "Four storage/retrieval phase combinations: ++, +−, −+, −−  |  Storage gap not to scale",
            ha="center", va="center", fontsize=9, color="0.35")
    ax.set_xlim(-0.18*T, end+0.32*T)
    ax.set_ylim(-0.60, 1.25)
    ax.axis("off")
    ax.set_title("Fixed programmed masks | scanned storage delay and phases", fontsize=12, pad=8)



PAGE_SIZE = (13, 9)


def measurement_definitions(raw, r, s, n_defined, n_selected, n_total, f,
                            min_reference, polarity_label):
    """Compact, equation-first acquisition and observable definitions."""
    p = raw['rqs_correlation_protocol']
    part = raw['pooled_counts']
    n = part['signal_n']
    nref = part['reference_n']
    k = len(p['steps'])
    runs = sum(m['completed'] for m in raw['source_metadata'])
    fig = plt.figure(figsize=PAGE_SIZE, facecolor='white')
    fig.text(.055,.955, f'{r}–{s} | Measurement and normalization', fontsize=20, weight='bold', va='top')
    fig.text(.055,.900, f"{runs}/{raw['num_runs']} runs  |  {len(raw['source_metadata'])} files  |  {n_total} NVs  |  {p['duration_us']:g} µs/block", fontsize=12)
    ax = fig.add_axes([.055,.685,.89,.18]); ax.axis('off')
    rows = [
        ['Delay points / mask pairs / phase settings', f"{len(p['lags_ns'])} / {len(p['pairs'])} / 4", 'Settings per run', str(k)],
        ['Reps per setting per run', str(raw['num_reps']), 'Experiments per rep', '2: signal + reference'],
        ['Signal shots per phase setting', f'{n:,}', 'Reference shots per state (pooled)', f'{nref:,}'],
        ['Signal frames', f'{k*n:,}', 'Reference frames', f'{k*n:,}'],
    ]
    tab = ax.table(cellText=rows, cellLoc='left', colWidths=[.33,.12,.35,.20], bbox=[0,0,1,1]); tab.auto_set_font_size(False); tab.set_fontsize(10)
    for (i,j), cell in tab.get_celld().items():
        cell.set_edgecolor('#D5DFE6'); cell.set_facecolor('#EDF3F7' if j%2==0 else 'white')
    fig.text(.055,.647,'01  Each repetition: two independent SCC readouts',fontsize=13,weight='bold')
    fig.text(.055,.613,'Signal: initialize → two sensing blocks → SCC.  Reference: initialize → I or πX → SCC.',fontsize=11)
    fig.text(.055,.582,r'$S_i^{ab}(\tau)=\langle C_{i,\mathrm{sig}}^{ab}(\tau)\rangle,\qquad A_i=\langle C_{i,\mathrm{ref},m_s=0}\rangle,\qquad B_i=\langle C_{i,\mathrm{ref},m_s=\pm1}\rangle$',fontsize=15)
    fig.text(.055,.543,'A: reference on even repetition index (no MW); B: odd index (π pulse). Both pooled over settings and runs.',fontsize=10)
    fig.text(.055,.494,'02  Signed population normalization and four-phase correlation',fontsize=13,weight='bold')
    fig.text(.055,.452,r'$\Delta_i=A_i-B_i,\qquad M_i^{ab}(\tau)=\frac{2S_i^{ab}(\tau)-A_i-B_i}{\Delta_i},\qquad G_{i,rs}(\tau)=\frac{1}{4}\sum_{a,b=\pm1}w_{ab}M_i^{ab}(\tau)$',fontsize=15)
    fig.text(.055,.382,r'$w_{ab}=ab(-1)^{n_{\pi,r}},\qquad \Phi_k=\gamma_e\int_0^T y_k(t)B(t_k+t)\,dt,\qquad G_{i,rs}\sim\langle\sin\Phi_1\sin\Phi_2\rangle$',fontsize=15)
    weights = [(x['a'],x['b'],x['weight']) for x in p['steps'] if x['r']==r and x['s']==s and x['lag_ns']==p['lags_ns'][0]]
    fig.text(.055,.344,'Saved weights: '+', '.join(f'({a:+d},{b:+d}): {w:+g}' for a,b,w in weights)+'   |   Classical ideal model; sign follows readout convention.',fontsize=10)
    fig.text(.055,.307,'03  Averages and spectra',fontsize=13,weight='bold')
    fig.text(.055,.263,r'$\overline{G}_{\mathrm{sel}}=\frac{1}{N_s}\sum_{i\in\mathcal{S}}G_i,\qquad \overline{G}_{w}=\frac{\sum_{i\in\mathcal{D}}\Delta_i^2G_i}{\sum_{i\in\mathcal{D}}\Delta_i^2},\qquad \overline{G}_{\mathrm{all}}=\frac{1}{N_d}\sum_{i\in\mathcal{D}}G_i$',fontsize=15)
    fig.text(.055,.205,r'$F_X(f)=\frac{2}{\sum_j h_j}\left|\mathrm{FFT}[h_j(X_j-\overline{X})]\right|,\quad h_j=\mathrm{Hann},\quad G_{\mathrm{fit}}=c+u\cos(2\pi f_L\tau)+v\sin(2\pi f_L\tau)$',fontsize=14)
    fig.text(.055,.153,f"Selected: {n_selected}/{n_total} | Defined: {n_defined}/{n_total} | FFT bin: {(f[1]-f[0])/1000:.3f} kHz | Fixed fL: {p['larmor_hz']/1000:.4f} kHz",fontsize=11)
    fig.text(.055,.112,f'04  Selection: |Δ| ≥ {min_reference:g} photons; {polarity_label}.',fontsize=12,weight='bold')
    fig.text(.055,.067,'D = all mathematically defined NVs; S = selected NVs. Weighted and unfiltered means use D.\nAll NV plots retained, ranked by |Δ|. No run splitting. Weight ∝ Δ² assumes comparable count noise.',fontsize=10,linespacing=1.4)
    return fig


def main(source, save_figures=True, show_figures=True, show_individual_nvs=True,
         max_frequency_khz=500, show_individual_windows=False,
         min_reference=2.5, reference_polarity="auto"):
    from analysis.sc_rqs_work.sc_rqs_c13_analysis import _load_file
    from utils import data_manager as dm
    stem, raw = _load_combined(source, _load_file)
    p = raw['rqs_correlation_protocol']
    part = raw['pooled_counts']
    lags_ns = np.asarray(p['lags_ns']); lags_us = lags_ns/1000
    larmor_hz = p['larmor_hz']
    G, M, delta, valid = extract(raw)
    A = part['ref_a']/part['reference_n']; B = part['ref_b']/part['reference_n']
    # Rank all NVs, including undefined values (last). Preserve signed normalization.
    rank_order = np.argsort(-np.where(np.isfinite(delta), np.abs(delta), -np.inf), kind='stable')
    defined = np.isfinite(G).all(axis=(1,2))
    if not defined.any():
        print('WARNING: all normalized traces are undefined; plots will be empty.')
    # Keep the mathematical-validity mask independent of the selection mask.
    # A low-contrast NV remains plotted and stored, but may be excluded from
    # the primary average. The two comparison averages ignore this selection.
    if not np.isfinite(min_reference) or min_reference < 0:
        raise ValueError("min_reference must be finite and nonnegative")
    if reference_polarity == "auto":
        polarity = np.sign(np.median(delta[defined])) if defined.any() else 0
        if polarity == 0 and defined.any():
            raise ValueError("Ambiguous reference polarity; specify positive, negative or any")
    elif reference_polarity == "positive":
        polarity = 1
    elif reference_polarity == "negative":
        polarity = -1
    elif reference_polarity == "any":
        polarity = 0
    else:
        raise ValueError("reference_polarity must be auto, positive, negative or any")
    polarity_label = {1:"positive polarity", -1:"negative polarity", 0:"either polarity"}[polarity]
    selected = defined & (np.abs(delta) >= min_reference)
    if polarity != 0:
        selected &= polarity * delta > 0
    # Normalize weights stably; zero/undefined traces receive zero weight.
    weights = np.zeros(len(delta), dtype=float)
    if defined.any():
        weights[defined] = (delta[defined] / np.max(np.abs(delta[defined])))**2
        weights /= weights.sum()
    f, spec = spectrum(G, lags_ns)
    n_nv = len(delta); n_def = int(defined.sum()); n_selected = int(selected.sum())
    if not n_selected:
        print("WARNING: no NV passes primary selection; filtered average will be undefined.")
    n = part['signal_n']; k = len(p['steps'])
    print(f'Combined {len(raw["source_metadata"])} files: {len(valid)}/{raw["num_runs"]} runs, {n} signal shots/setting')
    print(f'{k} settings; 2 experiments/rep; {k*n:,} signal + {k*n:,} reference frames')
    print(f'All {n_nv} NVs retained; {n_def} defined; {n_selected} selected for primary average')
    print(f'Primary selection: |A-B| >= {min_reference:g} photons; {polarity_label}')
    print('Weighted/unfiltered averages use all mathematically defined NVs.')
    print('Reference contrast |A-B|: median', np.nanmedian(np.abs(delta)))
    if n_def != n_nv: print('Undefined NV indices:',np.flatnonzero(~defined).tolist())
    path = Path(dm.get_file_path(__file__, dm.get_time_stamp(), stem+'-correlated-rqs-contrast-selection'))
    if show_figures and plt.get_backend().lower() == 'agg':
        try: plt.switch_backend('TkAgg')
        except ImportError as exc: print(f'Interactive plotting unavailable: {exc}')
    elif not show_figures: plt.switch_backend('Agg')
    results = {}
    from contextlib import nullcontext
    pdf_path = path.with_suffix('.pdf')
    pages = 0
    with (PdfPages(pdf_path,metadata={'Title':f'Correlated RQS - {stem}'}) if save_figures else nullcontext(None)) as pdf:
        def emit(fig, interactive=True):
            nonlocal pages
            if pdf is not None:
                # Explicit identical media boxes, independent of global rcParams.
                with matplotlib.rc_context({'savefig.bbox':None}):
                    pdf.savefig(fig, bbox_inches=None)
                pages += 1
            if not show_figures or not interactive: plt.close(fig)

        for j,(r,s) in enumerate(p['pairs']):
            pair = f'{r}-{s}'
            g = G[:,j]; sp = spec[:,j]
            empty = np.full(len(lags_ns), np.nan)
            average = np.mean(g[selected], axis=0) if n_selected else empty.copy()
            unfiltered = np.mean(g[defined], axis=0) if n_def else empty.copy()
            weighted = np.average(g[defined], axis=0, weights=weights[defined]) if n_def else empty.copy()
            _, average_fft = spectrum(average, lags_ns)
            _, weighted_fft = spectrum(weighted, lags_ns)
            _, unfiltered_fft = spectrum(unfiltered, lags_ns)
            def fit_if_defined(trace):
                return (fit_larmor(lags_ns, trace, larmor_hz) if np.isfinite(trace).all()
                        else dict(offset=np.nan, amplitude=np.nan, phase_rad=np.nan,
                                  fitted_trace=empty.copy()))
            fit = fit_if_defined(average)
            fit_weighted = fit_if_defined(weighted)
            fit_unfiltered = fit_if_defined(unfiltered)
            print(f'{pair}: weighted fit amplitude={fit_weighted["amplitude"]:.5f}; '
                  f'unfiltered fit amplitude={fit_unfiltered["amplitude"]:.5f}')
            print(f'{pair}: average offset={fit["offset"]:.5f}, Larmor amplitude={fit["amplitude"]:.5f}')
            for q in np.argsort(average_fft[1:])[::-1][:5]+1 if n_selected else []:
                print(f'  {f[q]/1000:.3f} kHz: {average_fft[q]:.5f}')
            fig = plt.figure(figsize=PAGE_SIZE, layout='constrained')
            gs = fig.add_gridspec(2,2,height_ratios=[1,1.6]); plot_sequence(fig.add_subplot(gs[0,:]),p,r,s)
            fig.suptitle(f'{pair} | Filtered average\n{len(valid)} runs • {n} signal shots/setting • {n_selected}/{n_nv} selected NVs',fontsize=15)
            ax = fig.add_subplot(gs[1,0]); ax.plot(lags_us,average,'o-',ms=3,label=f'Mean of {n_selected} NVs')
            ax.plot(lags_us,fit['fitted_trace'],lw=2,label=f'Fixed {larmor_hz/1000:.2f} kHz fit'); ax.axhline(fit['offset'],ls=':',color='gray')
            ax.set(xlabel='Storage delay (µs)',ylabel='Normalized phase-cycled G',title=f'Filtered average: |Δ| ≥ {min_reference:g} ({polarity_label})'); ax.legend(fontsize=9)
            ax = fig.add_subplot(gs[1,1]); ax.plot(f/1000,average_fft,'o-',ms=3); ax.axvline(larmor_hz/1000,color='red',ls='--',label='Expected 13C')
            ax.set(xlabel='Frequency (kHz)',ylabel='FFT amplitude of G',title='FFT of filtered average',xlim=(0,max_frequency_khz)); ax.legend()
            emit(fig)
            emit(measurement_definitions(raw,r,s,n_def,n_selected,n_nv,f,min_reference,polarity_label),False)
            # Independent comparisons with identical input counts and FFT convention.
            fig, axes = plt.subplots(3, 2, figsize=PAGE_SIZE, layout='constrained')
            fig.suptitle(f'{pair} | Average comparison (same pooled acquisitions)', fontsize=16)
            for row, (label, trace, fft, fit_row, count, color) in enumerate([
                ('Filtered', average, average_fft, fit, n_selected, '#2878B5'),
                ('Contrast-weighted (Δ²)', weighted, weighted_fft, fit_weighted, n_def, '#16836B'),
                ('Unfiltered', unfiltered, unfiltered_fft, fit_unfiltered, n_def, '#B66A26'),
            ]):
                ax, fx = axes[row]
                ax.plot(lags_us, trace, 'o-', ms=2, color=color)
                ax.plot(lags_us, fit_row['fitted_trace'], color='0.25', lw=1.3, ls='--')
                ax.set(title=f'{label} | {count} NVs | Fit A={fit_row["amplitude"]:.4g}',
                       xlabel='Storage delay (µs)', ylabel='G')
                fx.plot(f/1000, fft, 'o-', ms=2, color=color)
                fx.axvline(larmor_hz/1000, color='red', ls='--', lw=1)
                fx.set(title=f'{label} | FFT of average', xlabel='Frequency (kHz)',
                       ylabel='FFT amplitude', xlim=(0,max_frequency_khz))
                if count == 0:
                    ax.text(.5,.5,'No selected/defined NVs',ha='center',transform=ax.transAxes)
            emit(fig)
            if j==0:
                for start in range(0,len(raw['source_metadata']),14):
                    fig,ax=plt.subplots(figsize=PAGE_SIZE); ax.axis('off'); fig.suptitle('Combined acquisitions | source files',fontsize=17)
                    rows=[[m['stem'],str(m['completed']),str(m['requested']),str(m['reps'])] for m in raw['source_metadata'][start:start+14]]
                    tab=ax.table(cellText=rows,colLabels=['Source dataset','Completed','Requested','Reps'],colWidths=[.64,.12,.12,.12],cellLoc='left',bbox=[0,.56,1,.34]); tab.auto_set_font_size(False); tab.set_fontsize(10)
                    for (i,c),cell in tab.get_celld().items():
                        cell.set_edgecolor('#D5DFE6'); cell.set_facecolor('#DFEAF3' if i==0 else 'white'); cell.set_text_props(weight='bold' if i==0 else 'normal')
                    ax.text(0,.43,f'{len(valid)} completed runs | {n} signal shots per phase setting\nFixed masks and NV configuration verified across all files. Counts pooled before normalization.',transform=ax.transAxes,fontsize=12)
                    emit(fig,False)
                fig,ax=plt.subplots(figsize=PAGE_SIZE,layout='constrained'); ranks=np.arange(1,n_nv+1)
                ax.plot(ranks,np.abs(delta[rank_order]),'-',lw=.8,color='0.65')
                ax.scatter(ranks[selected[rank_order]],np.abs(delta[rank_order][selected[rank_order]]),s=20,label='Selected for primary average',color='#2878B5')
                ax.scatter(ranks[~selected[rank_order]],np.abs(delta[rank_order][~selected[rank_order]]),s=20,label='Not selected (still plotted)',color='#B66A26')
                ax.axhline(min_reference,ls='--',color='0.4',label=f'Contrast threshold = {min_reference:g}')
                ax.set(xlabel='NV rank (1 = largest contrast)',ylabel='|A − B| (photons)',title='SCC reference contrast | all NVs'); ax.legend(); ax.grid(alpha=.2)
                emit(fig)
            fig,axes=plt.subplots(1,2,figsize=PAGE_SIZE,layout='constrained')
            fig.suptitle(f'{pair} | All {n_nv} NVs ranked by reference contrast',fontsize=15)
            ticks=np.unique(np.linspace(0,n_nv-1,min(12,n_nv),dtype=int))
            lag_step=lags_us[1]-lags_us[0]; fstep=(f[1]-f[0])/1000
            finite_g=np.abs(g[np.isfinite(g)]); vmax=max(float(np.percentile(finite_g,95)),1e-12) if finite_g.size else 1
            finite_sp=sp[np.isfinite(sp)]; svmax=max(float(np.percentile(finite_sp,95)),1e-12) if finite_sp.size else 1
            for ax,arr,extent,cm,vmin,vmax_,title,xlabel,clabel in [
                (axes[0],g[rank_order],(lags_us[0]-lag_step/2,lags_us[-1]+lag_step/2,n_nv-.5,-.5),'RdBu_r',-vmax,vmax,'Correlation traces','Storage delay (µs)','G'),
                (axes[1],sp[rank_order],(-fstep/2,f[-1]/1000+fstep/2,n_nv-.5,-.5),'viridis',0,svmax,'FFT spectra','Frequency (kHz)','FFT amplitude')]:
                cmap=plt.get_cmap(cm).copy(); cmap.set_bad('lightgray'); im=ax.imshow(np.ma.masked_invalid(arr),aspect='auto',interpolation='nearest',origin='upper',extent=extent,cmap=cmap,vmin=vmin,vmax=vmax_)
                ax.set(title=title,xlabel=xlabel,ylabel='Rank / original NV index'); ax.set_yticks(ticks, [f'{t+1} / {rank_order[t]}' for t in ticks]); fig.colorbar(im,ax=ax,label=clabel,extend='both' if vmin<0 else 'max')
            axes[1].axvline(larmor_hz/1000,color='white',ls='--'); axes[1].set_xlim(0,max_frequency_khz); emit(fig)
            if show_individual_nvs:
                per_page=4; n_pages=int(np.ceil(n_nv/per_page))
                for page in range(n_pages):
                    fig,axes=plt.subplots(per_page,2,figsize=PAGE_SIZE,squeeze=False,layout='constrained')
                    fig.suptitle(f'{pair} | Individual NV correlations and FFTs ({page+1}/{n_pages})\nRanked by |A − B|, strongest first',fontsize=14)
                    subset=rank_order[page*per_page:(page+1)*per_page]
                    for row,i in enumerate(subset):
                        rank=page*per_page+row+1; ax,fx=axes[row]
                        status = 'selected' if selected[i] else ('not selected' if defined[i] else 'undefined')
                        ax.set_title(f'Rank {rank} | NV {i} | A={A[i]:.2f}, B={B[i]:.2f}, Δ={delta[i]:+.2f} | {status}',fontsize=9)
                        fx.set_title(f'NV {i} | FFT | weight={weights[i]:.3%}',fontsize=10)
                        ax.plot(lags_us,g[i],'o-',ms=2); ax.axhline(0,color='gray',lw=.7); ax.set(xlabel='Storage delay (µs)',ylabel='G')
                        fx.plot(f/1000,sp[i],'o-',ms=2); fx.axvline(larmor_hz/1000,color='red',ls='--',lw=1); fx.set(xlabel='Frequency (kHz)',ylabel='FFT amplitude',xlim=(0,max_frequency_khz))
                        if not defined[i]:
                            for a in (ax,fx): a.text(.5,.5,'Undefined normalization',ha='center',transform=a.transAxes)
                    for row in range(len(subset),per_page):
                        for ax in axes[row]: ax.axis('off')
                    emit(fig,show_individual_windows or not save_figures)
            # Legacy average keys now refer to the selected/filtered average.
            for suffix, trace, fft, fit_row in [
                ('', average, average_fft, fit),
                ('_filtered', average, average_fft, fit),
                ('_weighted', weighted, weighted_fft, fit_weighted),
                ('_unfiltered', unfiltered, unfiltered_fft, fit_unfiltered),
            ]:
                results.update({f'{pair}_average{suffix}':trace,
                                f'{pair}_average_fft{suffix}':fft,
                                f'{pair}_larmor_fit{suffix}':fit_row['fitted_trace'],
                                f'{pair}_larmor_amplitude{suffix}':fit_row['amplitude'],
                                f'{pair}_larmor_offset{suffix}':fit_row['offset'],
                                f'{pair}_larmor_phase_rad{suffix}':fit_row['phase_rad']})
    dm.save_npz(path,G=G,M=M,reference_a=A,reference_b=B,reference_delta=delta,nv_indices=np.arange(n_nv),nv_rank_order=rank_order,defined_nv_mask=defined,selected_nv_mask=selected,accepted_nv_indices=np.flatnonzero(selected),contrast_weights=weights,min_reference=min_reference,reference_polarity=reference_polarity,resolved_reference_polarity=polarity,frequency_hz=f,spectrum=spec,lags_ns=lags_ns,pairs=np.asarray(p['pairs']),completed_runs=valid,source_stems=np.asarray([m['stem'] for m in raw['source_metadata']]),source_completed_runs=np.asarray([m['completed'] for m in raw['source_metadata']]),source_requested_runs=np.asarray([m['requested'] for m in raw['source_metadata']]),source_reps=np.asarray([m['reps'] for m in raw['source_metadata']]),source_run_indices=np.asarray([i for m in raw['source_metadata'] for i in m['valid_runs']]),source_run_file_index=np.repeat(np.arange(len(raw['source_metadata'])),[m['completed'] for m in raw['source_metadata']]),total_signal_reps_per_setting=n,reference_shots_per_state=part['reference_n'],**results)
    if save_figures: print(f'Saved PDF ({pages} pages): {pdf_path}')
    print('Saved analysis:',path)
    return G,f,spec


if __name__ == '__main__':
    file_list = [
        '2026_11_29-17_32_35-johnson-nv0_2026_10_02',
        '2026_11_30-02_36_37-johnson-nv0_2026_10_02',
        '2026_11_30-03_37_25-johnson-nv0_2026_10_02',
    ]
    # Selection applies ONLY to the primary average; no NV plots are removed.
    min_reference = 2.5  # photons; 0.0 disables contrast cutoff
    reference_polarity = "auto"  # auto / negative / positive / any
    # Set min_reference=0 and reference_polarity="any" for no selection.
    save_figures = True
    show_figures = True
    show_individual_nvs = True  # All NVs, four per PDF page
    show_individual_windows = False  # Avoid opening dozens of interactive windows
    max_frequency_khz = 500
    G,f,spec = main(file_list,save_figures=save_figures,show_figures=show_figures,show_individual_nvs=show_individual_nvs,show_individual_windows=show_individual_windows,max_frequency_khz=max_frequency_khz,min_reference=min_reference,reference_polarity=reference_polarity)
    if show_figures and plt.get_backend().lower() != 'agg': plt.show(block=True)
    else: plt.close('all')
