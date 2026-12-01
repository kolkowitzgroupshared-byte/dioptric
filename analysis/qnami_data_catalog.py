# -*- coding: utf-8 -*-
"""Catalog QNami/Purcell data and save derived inventory to G:/nvdata.

This script does not modify raw experiment data.  It scans experiment metadata,
builds a chronological catalog, and writes analysis products beside the Purcell
data tree so later physics-analysis scripts can work from a reproducible index.
"""

from __future__ import annotations
import argparse
import csv
import json
import re
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt


DEFAULT_ROOT = Path(r"G:\nvdata\pc_Purcell\branch_master")
SAMPLE_TOKEN = "qnami"
TIMESTAMP_RE = re.compile(r"^(\d{4}_\d{2}_\d{2}-\d{2}_\d{2}_\d{2})")
def parse_timestamp(name: str):
    match = TIMESTAMP_RE.match(name)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y_%m_%d-%H_%M_%S")
    except ValueError:
        return None


def safe_json_load(path: Path):
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def array_span(value):
    if not isinstance(value, list) or len(value) == 0:
        return None, None, 0
    finite = [float(v) for v in value if isinstance(v, (int, float))]
    if not finite:
        return None, None, len(value)
    return min(finite), max(finite), len(value)
def metadata_row(root: Path, txt_path: Path, deep: bool = False):
    rel = txt_path.relative_to(root)
    experiment = rel.parts[0] if rel.parts else "unknown"
    timestamp = parse_timestamp(txt_path.name)

    row = {
        "experiment": experiment,
        "timestamp": timestamp.isoformat() if timestamp else "",
        "file_stem": txt_path.stem,
        "relative_txt_path": str(rel),
    }
    if not deep:
        return row

    data, error = safe_json_load(txt_path)
    row["metadata_ok"] = error is None
    row["metadata_error"] = error or ""
    if data is None:
        return row

    nv_list = data.get("nv_list", [])
    row["num_nvs"] = len(nv_list) if isinstance(nv_list, list) else None
    for key in ("num_steps", "num_reps", "num_runs", "uwave_ind", "uwave_freq"):
        value = data.get(key)
        if isinstance(value, (dict, list)):
            row[key] = json.dumps(value, separators=(",", ":"))
        else:
            row[key] = value

    tau_min, tau_max, tau_count = array_span(data.get("taus"))
    row["tau_count"] = tau_count
    row["tau_min"] = tau_min
    row["tau_max"] = tau_max
    row["tau_units"] = data.get("tau-units", "")

    config = data.get("config") or {}
    spatial = config.get("SpatialCalibrations") or {}
    row["active_nv_coords_path"] = spatial.get("active_nv_coords_path", "")
    row["slm_fourier_calib_path"] = spatial.get("slm_fourier_calib_path", "")
    row["dmd_triangle_calib_path"] = spatial.get("dmd_triangle_calib_path", "")

    microwaves = (config.get("Microwaves") or {}).get("VirtualSigGens") or {}
    row["microwave_state"] = json.dumps(microwaves, separators=(",", ":"))
    return row


def collect_rows(
    root: Path,
    sample_token: str = SAMPLE_TOKEN,
    deep: bool = False,
    experiment_filter: set[str] | None = None,
):
    rows = []
    scan_roots = (
        [root / name for name in sorted(experiment_filter)]
        if experiment_filter
        else [root]
    )

    candidates = []
    for scan_root in scan_roots:
        if not scan_root.exists():
            continue

        month_dirs = [
            path
            for path in scan_root.iterdir()
            if path.is_dir() and re.match(r"^\d{4}_\d{2}$", path.name)
        ]
        if not month_dirs:
            month_dirs = [scan_root]

        for month_dir in month_dirs:
            candidates.extend(month_dir.glob(f"*{sample_token}*.txt"))

    for txt_path in candidates:
        if "qnami_data_catalog" in txt_path.parts:
            continue
        try:
            rel = txt_path.relative_to(root)
        except ValueError:
            continue

        rows.append(metadata_row(root, txt_path, deep=deep))

    rows.sort(key=lambda row: (row.get("timestamp", ""), row["file_stem"]))
    return rows


def summarize_rows(rows):
    by_experiment = defaultdict(list)
    for row in rows:
        by_experiment[row["experiment"]].append(row)

    experiments = []
    for experiment, group in by_experiment.items():
        timestamps = [r["timestamp"] for r in group if r.get("timestamp")]
        experiments.append(
            {
                "experiment": experiment,
                "metadata_files": len(group),
                "metadata_errors": sum(
                    r.get("metadata_ok") is False for r in group
                ),
                "earliest": min(timestamps) if timestamps else "",
                "latest": max(timestamps) if timestamps else "",
            }
        )
    experiments.sort(key=lambda item: item["latest"], reverse=True)

    return {
        "sample_token": SAMPLE_TOKEN,
        "metadata_file_count": len(rows),
        "experiment_type_count": len(experiments),
        "experiments": experiments,
    }


def output_dir(root: Path, when: datetime):
    folder = root / "qnami_data_catalog" / when.strftime("%Y_%m")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def write_csv(rows, path: Path):
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(payload, path: Path):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)


def make_summary_figure(summary, path: Path):
    experiments = summary["experiments"]
    top = experiments[:25]
    if not top:
        return

    names = [item["experiment"] for item in reversed(top)]
    counts = [item["metadata_files"] for item in reversed(top)]

    fig, ax = plt.subplots(figsize=(10, max(6, 0.32 * len(names))))
    ax.barh(names, counts)
    ax.set_xlabel("QNami metadata files")
    ax.set_ylabel("Experiment type")
    ax.set_title("QNami / Purcell experiment history")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--sample-token", default=SAMPLE_TOKEN)
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Parse complete JSON metadata; slower over the network share.",
    )
    parser.add_argument(
        "--experiments",
        nargs="*",
        default=None,
        help="Optional top-level experiment folders to include.",
    )
    args = parser.parse_args()

    root = args.root
    if not root.exists():
        raise FileNotFoundError(root)

    experiment_filter = set(args.experiments) if args.experiments else None
    mode = "deep" if args.deep else "fast"
    print(f"Scanning QNami metadata under: {root} ({mode} mode)")
    rows = collect_rows(
        root,
        args.sample_token,
        deep=args.deep,
        experiment_filter=experiment_filter,
    )
    summary = summarize_rows(rows)

    now = datetime.now()
    out = output_dir(root, now)
    stem = now.strftime("%Y_%m_%d-%H_%M_%S") + "-qnami_data_catalog"

    csv_path = out / f"{stem}.csv"
    json_path = out / f"{stem}.json"
    fig_path = out / f"{stem}.png"

    write_csv(rows, csv_path)
    write_json(summary, json_path)
    make_summary_figure(summary, fig_path)

    print(f"Cataloged metadata files: {len(rows)}")
    print(f"Experiment types: {summary['experiment_type_count']}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved PNG: {fig_path}")

if __name__ == "__main__":
    main()
