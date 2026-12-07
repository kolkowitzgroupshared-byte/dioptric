"""
export_npz_to_mat.py
====================
Convert a charge_state_particle_memory .npz + .txt pair into a .mat file
ready to load in MATLAB with nv_charge_switching_analysis.m

Usage:
    python export_npz_to_mat.py path\to\data.npz

The .txt file is found automatically (same name, .txt extension).
The .mat file is saved in the same folder as the .npz.

Requirements:
    pip install numpy scipy
"""

import sys
import json
from pathlib import Path

import numpy as np
import scipy.io as sio


def convert(npz_path):
    npz_path = Path(npz_path)
    txt_path = npz_path.with_suffix('.txt')
    out_path = npz_path.with_name(npz_path.stem + '_converted.mat')

    print(f'Input NPZ : {npz_path}')
    print(f'Input TXT : {txt_path}')
    print(f'Output MAT: {out_path}')
    print()

    # Load npz
    print('Loading .npz ...')
    npz = np.load(npz_path, allow_pickle=True)
    counts_raw = npz['counts']                      # (1, 631, runs, 1, 13)
    thresholds = npz['analysis_thresholds']         # (631,)
    dmd_indices = npz['dmd_indices']                # (631,)
    print(f'  counts shape: {counts_raw.shape}')

    # Squeeze to (num_nvs, num_runs, 13)
    counts = counts_raw[0, :, :, 0, :].astype(np.float64)
    num_nvs, num_runs = counts.shape[0], counts.shape[1]
    print(f'  counts (MATLAB): {num_nvs} NVs x {num_runs} runs x 13 reps')

    # Load txt metadata
    print('Loading .txt ...')
    with open(txt_path, 'r') as f:
        meta = json.load(f)

    dark_wait_s       = float(meta.get('dark_wait_s', meta.get('dark_wait', 0)))
    experiment_wall_s = float(meta.get('experiment_wall_s', 0))
    timestamp         = str(meta.get('timestamp', ''))

    print(f'  dark_wait_s       = {dark_wait_s:.0f} s')
    print(f'  experiment_wall_s = {experiment_wall_s:.0f} s ({experiment_wall_s/3600:.2f} h)')
    print(f'  timestamp         = {timestamp}')

    # Save .mat
    print(f'\nSaving .mat ...')
    sio.savemat(str(out_path), {
        'counts':               counts,
        'analysis_thresholds':  thresholds.astype(np.float64).reshape(-1, 1),
        'dmd_indices':          dmd_indices.astype(np.float64).reshape(-1, 1),
        'num_nvs':              float(num_nvs),
        'num_runs':             float(num_runs),
        'dark_wait_s':          dark_wait_s,
        'experiment_wall_s':    experiment_wall_s,
        'timestamp':            timestamp,
    })

    size_mb = out_path.stat().st_size / 1e6
    print(f'Done. File size: {size_mb:.1f} MB')
    print(f'\nIn MATLAB:')
    print(f"  DATA_FILE = '{out_path}';")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python export_npz_to_mat.py path\\to\\data.npz')
        sys.exit(1)
    convert(sys.argv[1])
