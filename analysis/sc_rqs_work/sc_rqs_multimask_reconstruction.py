"""
Sparse multi-mask two-contact noise-spectrum reconstruction.

Weak-phase stationary classical model.
Spectral bin powers are in relative phase-variance units.
Absolute magnetic PSD requires additional calibration.
"""

from pathlib import Path
import json
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import lsq_linear

from analysis.sc_rqs_work.sc_rqs_higher_moments import extract
from utils import data_manager as dm
from analysis.sc_rqs_work.sc_rqs_multimask_nv_report import nv_diagnostics, save_nv_report


# # region User settings

DATA_DIR = Path(
    r"G:\nvdata\pc_Purcell\branch_master"
    r"\rqs_multimask_correlation\2026_12"
)

FILE_NAMES = [
    "2026_12_01-23_04_36-johnson-nv0_2026_10_02-rqs-8f37c947671b-manifest.json",
    ""
]

MIN_REFERENCE = 2.5
REGULARIZATION = 0.03
SIGN = 1

MIN_FREQ_KHZ = 16.4
MAX_FREQ_KHZ = 450.0
FREQ_STEP_KHZ = 16.4

SHOW_ALL_NV_MEAN = True  # Show the mean of all NVs, even if not selected.
SAVE_RESULTS = True
SHOW_PLOTS = True
SAVE_NV_PDF = True

# Output is managed by dm, never by a repository-local outputs folder.
NAS_G_ROOT = Path(r"\\192.168.0.197\G")

# region User settings

# DATA_DIR = Path(
#     r"G:\nvdata\pc_Purcell\branch_master"
#     r"\rqs_optimized_correlation\2026_12"
# )

# FILE_NAMES = [
#     "2026_12_03-22_09_11-johnson-nv0_2026_10_02-two_pi_120-candidate-rqs-222c140b3b8a-manifest.json"
# ]

# MIN_REFERENCE = 2.5
# REGULARIZATION = 0.03
# SIGN = 1

# MIN_FREQ_KHZ = 8.2
# MAX_FREQ_KHZ = 450.0
# FREQ_STEP_KHZ = 4.1

# SHOW_ALL_NV_MEAN = True
# SAVE_RESULTS = True
# SHOW_PLOTS = True
# SAVE_NV_PDF = True

# NAS_G_ROOT = Path(r"\\192.168.0.197\G")

# endregion


def resolve_nas_path(path):
    """Use the same G: NAS share if this Windows session has no mapped drive."""
    path = Path(path)
    if path.drive.upper() == "G:" and not Path("G:/").exists():
        if not NAS_G_ROOT.is_dir():
            raise OSError("G: drive and NAS UNC fallback are both unavailable")
        return NAS_G_ROOT.joinpath(*path.parts[1:])
    return path


# endregion


# region Filter functions


def response(f_hz, centers_ns, T):
    """
    Complex normalized modulation integral Y(f)/T.

    Assumes instantaneous pi pulses.
    """

    f = np.asarray(f_hz, dtype=float)

    edges = np.r_[
        0,
        np.asarray(centers_ns) * 1e-9,
        T,
    ]

    dt = np.diff(edges)
    mid = (edges[1:] + edges[:-1]) / 2

    modulation = (-1) ** np.arange(len(dt))

    return (
        np.exp(2j * np.pi * f[:, None] * mid)
        * np.sinc(f[:, None] * dt)
        * dt
        * modulation
    ).sum(axis=1) / T


def matrix(p, rows, f_hz):
    """
    Construct the randomized measurement matrix.

    Each row corresponds to one mask-delay combination.
    Each column corresponds to one frequency bin.
    """

    T = p["duration_us"] * 1e-6

    cache = {
        k: response(
            f_hz,
            v["pulse_centers_ns"],
            T,
        )
        for k, v in p["masks"].items()
    }

    A = []

    for row in rows:

        d = T + (
            row["lag_ns"] + 2 * p["pi2_ns"]
        ) * 1e-9

        kernel = np.real(
            cache[row["r"]].conj()
            * cache[row["s"]]
            * np.exp(
                2j * np.pi * np.asarray(f_hz) * d
            )
        )

        A.append(kernel)

    return np.asarray(A)


# endregion


# region Spectral reconstruction


def reconstruct(
    result,
    f_hz=None,
    regularization=0.03,
    sign=1,
):
    """
    Nonnegative spectral inversion with a common offset
    and second-order smoothness regularization.

    Sign must be independently calibrated.
    """

    p = result["protocol"]

    if p.get("order", 2) != 2:
        raise ValueError(
            "Only second-order protocols are supported."
        )

    if sign not in (-1, 1):
        raise ValueError("Sign must be +1 or -1.")

    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError("Invalid regularization.")

    if f_hz is None:
        f = np.arange(16.4, 451, 16.4) * 1000
    else:
        f = np.asarray(f_hz, dtype=float)

    if (
        f.ndim != 1
        or len(f) < 3
        or not np.isfinite(f).all()
        or np.any(np.diff(f) <= 0)
        or f[0] < 0
    ):
        raise ValueError("Invalid frequency grid.")

    nyquist = p.get("lag_nyquist_hz")

    if nyquist is not None and f[-1] > nyquist:
        raise ValueError(
            "Frequency exceeds nominal lag-grid Nyquist."
        )

    # Measurement matrix
    A = matrix(p, result["rows"], f)

    # First column accounts for a constant offset
    X = np.column_stack([
        np.ones(len(A)),
        sign * A,
    ])

    # Second derivative smoothness penalty
    L = np.diff(
        np.eye(len(f)),
        n=2,
        axis=0,
    )

    penalty = np.column_stack([
        np.zeros(len(L)),
        L,
    ])

    scale = np.linalg.norm(A, 2)

    design = np.vstack([
        X,
        np.sqrt(regularization) * scale * penalty,
    ])

    # Offset unrestricted; spectral powers nonnegative
    bounds = (
        np.r_[-np.inf, np.zeros(len(f))],
        np.full(len(f) + 1, np.inf),
    )

    def solve(y):

        y = np.asarray(y, dtype=float)

        if not np.isfinite(y).all():
            return np.full(len(f) + 1, np.nan)

        target = np.r_[
            y,
            np.zeros(len(L)),
        ]

        fit = lsq_linear(
            design,
            target,
            bounds=bounds,
            tol=1e-10,
        )

        if not fit.success:
            raise RuntimeError(fit.message)

        return fit.x

    # Ensemble reconstruction
    fits = {
        k: solve(result[k])
        for k in (
            "selected_mean",
            "weighted_mean",
            "all_mean",
        )
    }

    # Individual NV reconstruction
    individual = np.array([
        solve(y) for y in result["G"]
    ])

    predictions = {
        k: X @ v
        for k, v in fits.items()
    }

    residuals = {
        k: result[k] - predictions[k]
        for k in fits
    }

    centered_A = A - A.mean(axis=0)

    singular = np.linalg.svd(
        centered_A,
        compute_uv=False,
    )

    rank = np.linalg.matrix_rank(centered_A)

    condition_number = (
        singular[0] / singular[-1]
        if singular[-1] > 0
        else np.inf
    )

    return {
        "f_hz": f,
        "A": A,
        "coefficients": fits,
        "individual": individual,
        "predictions": predictions,
        "residuals": residuals,
        "singular_values": singular,
        "rank": int(rank),
        "condition_number": condition_number,
        "regularization": regularization,
        "sign": sign,
    }


# endregion


# region Diagnostics


def print_diagnostics(result, recon):

    p = result["protocol"]

    print("\n" + "=" * 60)
    print("MULTI-MASK RQS RECONSTRUCTION")
    print("=" * 60)

    print(f"Total NVs: {len(result['G'])}")
    print(f"Selected NVs: {np.sum(result['selected'])}")
    print(f"Defined NVs: {np.sum(result['defined'])}")

    random_masks = [
        name for name in p["masks"]
        if name.startswith("R")
    ]

    print(f"Random masks: {len(random_masks)}")
    print(f"Mask-delay samples: {len(result['rows'])}")
    print(f"Correlation shape: {result['G'].shape}")

    print(
        "Shots per setting:",
        result["shots_per_setting"],
    )

    print(f"Sensing duration: {p['duration_us']} us")
    print(f"Magnetic field: {p['field_g']} G")

    print(
        f"Expected Larmor frequency: "
        f"{p['larmor_hz'] / 1000:.4f} kHz"
    )

    print(
        f"Median absolute reference contrast: "
        f"{np.median(np.abs(result['contrast'])):.4f}"
    )

    print(
        f"Matrix rank: "
        f"{recon['rank']}/{len(recon['f_hz'])}"
    )

    print(
        f"Condition number: "
        f"{recon['condition_number']:.4f}"
    )

    print(
        f"Regularization: "
        f"{recon['regularization']}"
    )

    print(f"Reconstruction sign: {recon['sign']}")

    # Batch-specific reference diagnostics
    if result.get("batch_records"):

        print("\nBATCH DIAGNOSTICS")

        for batch in result["batch_records"]:

            contrast = batch["contrast"]

            print(
                f"Group {batch['group_id']}, "
                f"Batch {batch['batch_index'] + 1}: "
                f"{batch['completed_runs']} runs, "
                f"median contrast = "
                f"{np.median(contrast):.4f}"
            )

    # Spectrum and goodness of fit
    for key in ["selected_mean", "weighted_mean"]:

        spectrum = recon["coefficients"][key][1:]
        residual = recon["residuals"][key]

        if not np.isfinite(spectrum).all():
            continue

        peak_indices = np.argsort(spectrum)[::-1][:5]

        print(f"\n{key.upper()}")

        print(
            f"RMSE: "
            f"{np.sqrt(np.mean(residual**2)):.6f}"
        )

        measured = result[key]

        ss_res = np.sum(residual**2)

        ss_tot = np.sum(
            (measured - np.mean(measured)) ** 2
        )

        r2 = (
            1 - ss_res / ss_tot
            if ss_tot > 0
            else np.nan
        )

        print(f"R-squared: {r2:.4f}")

        print("Largest spectral bins:")

        for ind in peak_indices:

            print(
                f"  {recon['f_hz'][ind] / 1000:8.2f} kHz"
                f"    Power = {spectrum[ind]:.6f}"
            )

    print("=" * 60)


# endregion


# region Plotting


def plot(
    result,
    recon,
    output=None,
    show=True,
    show_all_nv_mean=False,
):

    fig, ax = plt.subplots(
        3,
        2,
        figsize=(14, 12),
        layout="constrained",
    )

    f = recon["f_hz"] / 1000
    p = result["protocol"]
    larmor_khz = p["larmor_hz"] / 1000

    # ----------------------------------
    # 1. Ensemble reconstructed spectrum
    # ----------------------------------

    keys = [
        "selected_mean",
        "weighted_mean",
    ]

    if show_all_nv_mean:
        keys.append("all_mean")

    for key in keys:

        v = recon["coefficients"][key]

        ax[0, 0].plot(
            f,
            v[1:],
            ".-",
            label=key.replace("_mean", ""),
        )

    ax[0, 0].axvline(
        larmor_khz,
        ls="--",
        color="gray",
        label=f"13C: {larmor_khz:.2f} kHz",
    )

    ax[0, 0].set(
        xlabel="Frequency (kHz)",
        ylabel="Relative spectral bin power",
        title="Reconstructed spectrum",
    )

    ax[0, 0].legend()

    # ----------------------------------
    # 2. Measured versus predicted
    # ----------------------------------

    ax[0, 1].plot(
        result["weighted_mean"],
        ".",
        label="Measured",
    )

    ax[0, 1].plot(
        recon["predictions"]["weighted_mean"],
        ".-",
        alpha=0.8,
        label="Reconstructed",
    )

    ax[0, 1].set(
        xlabel="Mask-delay sample index",
        ylabel="Correlation",
        title="Measured versus reconstructed correlation",
    )

    ax[0, 1].legend()

    # ----------------------------------
    # 3. Measurement matrix
    # ----------------------------------

    im = ax[1, 0].imshow(
        recon["A"],
        aspect="auto",
        cmap="coolwarm",
        interpolation="nearest",
        extent=[
            f[0],
            f[-1],
            len(recon["A"]),
            0,
        ],
    )

    fig.colorbar(im, ax=ax[1, 0])

    ax[1, 0].set(
        xlabel="Frequency (kHz)",
        ylabel="Mask-delay sample",
        title="Randomized measurement matrix",
    )

    # ----------------------------------
    # 4. Singular values
    # ----------------------------------

    ax[1, 1].semilogy(
        np.arange(
            1,
            len(recon["singular_values"]) + 1,
        ),
        recon["singular_values"],
        ".-",
    )

    ax[1, 1].set(
        xlabel="Singular value index",
        ylabel="Singular value",
        title=(
            f"Matrix rank: {recon['rank']}/{len(f)}"
            f" | Condition: "
            f"{recon['condition_number']:.2f}"
        ),
    )

    # ----------------------------------
    # 5. Individual selected NV spectra
    # ----------------------------------

    selected = np.flatnonzero(result["selected"])

    # Sort NVs by absolute reference contrast
    selected = selected[
        np.argsort(
            -np.abs(result["contrast"][selected])
        )
    ]

    if len(selected):

        individual = recon["individual"][selected, 1:]

        finite = individual[np.isfinite(individual)]

        vmax = (
            np.percentile(finite, 98)
            if len(finite)
            else None
        )

        if vmax is not None and vmax <= 0:
            vmax = None

        im = ax[2, 0].imshow(
            individual,
            aspect="auto",
            interpolation="nearest",
            cmap="viridis",
            vmin=0,
            vmax=vmax,
            extent=[
                f[0],
                f[-1],
                len(selected),
                0,
            ],
        )

        fig.colorbar(
            im,
            ax=ax[2, 0],
            label="Relative bin power",
        )

        ax[2, 0].axvline(
            larmor_khz,
            color="white",
            ls="--",
            alpha=0.7,
        )

    ax[2, 0].set(
        xlabel="Frequency (kHz)",
        ylabel="Selected NV contrast rank",
        title=f"Individual NV spectra: N = {len(selected)}",
    )

    # ----------------------------------
    # 6. Fit residuals
    # ----------------------------------

    ax[2, 1].plot(
        recon["residuals"]["weighted_mean"],
        ".-",
        label="Weighted residual",
    )

    ax[2, 1].axhline(
        0,
        color="gray",
        ls="--",
    )

    ax[2, 1].set(
        xlabel="Mask-delay sample index",
        ylabel="Measured - predicted",
        title="Reconstruction residuals",
    )

    # ----------------------------------
    # Overall title
    # ----------------------------------

    fig.suptitle(
        "Multi-mask randomized quantum sensing\n"
        f"B = {p['field_g']} G | "
        f"T = {p['duration_us']} us | "
        f"Samples = {len(result['rows'])} | "
        f"Regularization = {recon['regularization']}",
        fontsize=14,
    )

    # ----------------------------------
    # Reference contrast figure
    # ----------------------------------

    fig_ref, ax_ref = plt.subplots(
        1,
        2,
        figsize=(12, 4.5),
        layout="constrained",
    )

    nv_indices = np.arange(len(result["contrast"]))

    ax_ref[0].plot(
        nv_indices,
        result["contrast"],
        ".",
        label="All NVs",
    )

    ax_ref[0].plot(
        nv_indices[result["selected"]],
        result["contrast"][result["selected"]],
        ".",
        label="Selected NVs",
    )

    ax_ref[0].axhline(
        -MIN_REFERENCE,
        ls="--",
        color="gray",
    )

    ax_ref[0].axhline(
        MIN_REFERENCE,
        ls="--",
        color="gray",
    )

    ax_ref[0].set(
        xlabel="NV index",
        ylabel="Signed reference contrast",
        title="Reference contrast by NV",
    )

    ax_ref[0].legend()

    ax_ref[1].hist(
        np.abs(result["contrast"]),
        bins=25,
    )

    ax_ref[1].axvline(
        MIN_REFERENCE,
        ls="--",
        color="gray",
        label="Selection threshold",
    )

    ax_ref[1].set(
        xlabel="Absolute reference contrast",
        ylabel="Number of NVs",
        title="Reference contrast distribution",
    )

    ax_ref[1].legend()

    # ----------------------------------
    # Save output
    # ----------------------------------

    if output is not None:

        path = resolve_nas_path(output)
        # Explicit .txt base path avoids truncating decimal-valued labels.
        reference_path = path.with_name(path.stem + "_reference.txt")
        dm.save_figure(fig, path)
        dm.save_figure(fig_ref, reference_path)

        individual_diagnostics = nv_diagnostics(result, recon)
        dm.save_npz(
            path,
            **individual_diagnostics,

            f_hz=recon["f_hz"],
            A=recon["A"],

            G=result["G"],
            contrast=result["contrast"],
            selected_nv=result["selected"],
            selected_nv_indices=selected,

            individual=recon["individual"],

            selected=recon["coefficients"]["selected_mean"],
            weighted=recon["coefficients"]["weighted_mean"],
            all_mean=recon["coefficients"]["all_mean"],

            measured_selected=result["selected_mean"],
            measured_weighted=result["weighted_mean"],

            predicted_weighted=(
                recon["predictions"]["weighted_mean"]
            ),

            residual_weighted=(
                recon["residuals"]["weighted_mean"]
            ),

            singular_values=recon["singular_values"],
            condition_number=recon["condition_number"],

            shots_by_setting=result["shots_by_setting"],
            shots_by_sample=result["shots_by_sample"],

            completed_runs_by_setting=(
                result["completed_runs_by_setting"]
            ),

            regularization=recon["regularization"],
            sign=recon["sign"],
        )

        pdf_path, pdf_pages = (None, 0)
        if SAVE_NV_PDF:
            pdf_path, pdf_pages = save_nv_report(
                result, recon, individual_diagnostics, path, fig, fig_ref
            )
            print(f"All-NV PDF saved ({pdf_pages} pages): {pdf_path}")

        # Small, human-readable provenance alongside processed arrays.
        metadata = {
            "schema": "rqs_multimask_reconstruction_v1",
            "timestamp": dm.get_time_stamp(),
            "source_files": result.get("source_files", []),
            "parent_sha256": p.get("sha256"),
            "group_ids": sorted({b["group_id"] for b in result.get("batch_records", [])}),
            "num_nvs": len(result["G"]),
            "selected_nvs": int(np.sum(result["selected"])),
            "min_reference": MIN_REFERENCE,
            "frequency_grid_hz": recon["f_hz"].tolist(),
            "regularization": float(recon["regularization"]),
            "sign": int(recon["sign"]),
            "condition_number": float(recon["condition_number"]),
            "matrix_rank": int(recon["rank"]),
            "duration_us": p["duration_us"],
            "field_g": p["field_g"],
            "larmor_hz": p["larmor_hz"],
            "processed_npz": path.with_suffix(".npz").name,
            "figure": path.with_suffix(".png").name,
            "reference_figure": reference_path.with_suffix(".png").name,
            "individual_nv_report": pdf_path.name if pdf_path else None,
            "individual_nv_report_pages": pdf_pages,
        }
        dm.save_text(json.dumps(metadata, indent=2), path, suffix=".json")

        print(f"\nResults saved to:\n{path.parent}")

    if show:
        plt.show()

    return fig


# endregion


# region Main


def main():

    files = [
        resolve_nas_path(DATA_DIR / name)
        for name in FILE_NAMES
    ]

    for file in files:

        if not file.exists():
            raise FileNotFoundError(file)

        print(f"Loading: {file.name}")

    # Extract and combine acquired batches
    result = extract(
        files,
        min_reference=MIN_REFERENCE,
    )

    result["source_files"] = [str(f) for f in files]
    result["min_reference"] = MIN_REFERENCE

    # Frequency reconstruction grid
    f_hz = np.arange(
        MIN_FREQ_KHZ,
        MAX_FREQ_KHZ + 1e-9,
        FREQ_STEP_KHZ,
    ) * 1000

    # Perform inversion
    recon = reconstruct(
        result,
        f_hz=f_hz,
        regularization=REGULARIZATION,
        sign=SIGN,
    )

    # Print experimental and numerical statistics
    print_diagnostics(result, recon)

    # Output file name
    output = None

    if SAVE_RESULTS:

        groups = sorted({b["group_id"] for b in result.get("batch_records", [])})
        group_label = groups[0] if len(groups) == 1 else "combined"
        reg_label = str(REGULARIZATION).replace(".", "p")
        # Standard dm timestamp + unique suffix avoids collisions.
        name = (
            f"multimask-{group_label}-reg_{reg_label}"
            f"_sign_{SIGN:+d}-{uuid4().hex[:8]}"
        )
        stamp = dm.get_time_stamp()
        output = dm.get_analysis_output_folder(
            files, "01_standard_reconstruction",
            dataset_id=groups[0] if len(groups) == 1 else None,
            parameters={"regularization": REGULARIZATION, "sign": SIGN,
                        "frequency_grid_hz": f_hz.tolist(), "min_reference": MIN_REFERENCE},
        ) / f"{stamp}-{name}.txt"

    # Generate figures
    plot(
        result,
        recon,
        output=output,
        show=SHOW_PLOTS,
        show_all_nv_mean=SHOW_ALL_NV_MEAN,
    )

    return result, recon


if __name__ == "__main__":

    result, recon = main()


# endregion