"""
export_npz_to_mat.py
====================
Convert charge_state_particle_memory .npz + .txt pairs into .mat files
ready to load in MATLAB with nv_charge_switching_analysis.m

Usage:
    # Convert a single file:
    python export_npz_to_mat.py path\to\data.npz

    # Convert ALL .npz files in a folder:
    python export_npz_to_mat.py path\to\folder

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

    print(f'Input NPZ : {npz_path.name}')

    if not txt_path.exists():
        print(f'  WARNING: txt file not found, skipping.')
        return False

    # Load npz
    npz = np.load(npz_path, allow_pickle=True)
    counts_raw  = npz['counts']
    thresholds  = npz['analysis_thresholds']
    dmd_indices = npz['dmd_indices']

    # Squeeze to (num_nvs, num_runs, 13)
    counts   = counts_raw[0, :, :, 0, :].astype(np.float64)
    num_nvs  = counts.shape[0]
    num_runs = counts.shape[1]

    # Load txt metadata
    with open(txt_path, 'r') as f:
        meta = json.load(f)

    dark_wait_s       = float(meta.get('dark_wait_s', meta.get('dark_wait', 0)))
    experiment_wall_s = float(meta.get('experiment_wall_s', 0))
    timestamp         = str(meta.get('timestamp', ''))

    # Save .mat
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
    print(f'  -> {out_path.name}  '
          f'({num_nvs} NVs x {num_runs} runs, '
          f'dark_wait={dark_wait_s:.0f}s, {size_mb:.1f} MB)')
    return True


def convert_folder(folder):
    folder = Path(folder)
    npz_files = sorted(folder.glob('*.npz'))

    # Skip already-converted files
    npz_files = [f for f in npz_files if '_converted' not in f.name]

    if not npz_files:
        print(f'No .npz files found in {folder}')
        return

    print(f'Found {len(npz_files)} .npz files in {folder}\n')
    ok = 0
    for i, npz in enumerate(npz_files, 1):
        print(f'[{i}/{len(npz_files)}] ', end='')
        if convert(npz):
            ok += 1

    print(f'\nDone: {ok}/{len(npz_files)} files converted.')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage:')
        print('  python export_npz_to_mat.py path\\to\\data.npz       (single file)')
        print('  python export_npz_to_mat.py path\\to\\folder          (all files in folder)')
        sys.exit(1)

    target = Path(sys.argv[1])

    if target.is_dir():
        convert_folder(target)
    elif target.suffix == '.npz':
        convert(target)
    else:
        print(f'ERROR: {target} is not a .npz file or a folder.')
        sys.exit(1)
