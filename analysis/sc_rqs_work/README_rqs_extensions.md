# Purcell RQS extensions (2026-12-01)

Added separate modules; existing rqs_c13_correlation.py unchanged.

Dry-run from dioptric root:
    python -m majorroutines.widefield.rqs_multimask_correlation
    python -m majorroutines.widefield.rqs_high_order_correlation

New higher-order microwave simulator:
    python -m tests.sim_rqs_high_order --order 3 --lag-ns 1200
    python -m tests.sim_rqs_high_order --order 4 --lag-ns 1200 --all-phases
No live hardware acquisition is performed by these commands.

Acquire functions deliberately gated. Do not set timing_verified=True until the new
sequence timing and phase have been verified for the intended settings. The
existing 92/44 ns two-X calibration cannot be assumed for higher-order sequence.
For multimask, validate the existing sequence with new masks, especially minimum
waits, all phase branches and representative delay extremes. A per-mask scan is
not required for sparse inversion. For OPX stability use <=128 unique tuples
(512 rows) initially, or 64 tuples (256 rows).

Analysis:
    python -m analysis.sc_rqs_work.sc_rqs_multimask_reconstruction STEM --sign 1
    python -m analysis.sc_rqs_work.sc_rqs_higher_moments STEM
Sign must be calibrated using a known injected field. The default lambda 0.03
is a numerical prior, not experimentally tuned. Compare regularization strengths,
grid choices and held-out settings. Absolute PSD requires gain calibration.
Different protocol hashes are not pooled; joint reconstruction across batches
requires an explicit joint design model. Reference contrast selection defaults
to 2.5 photons and dominant polarity; weighted and unfiltered averages included.

Higher-order: phase-cycled product of sin phases in ideal classical model;
raw moment, not centered cumulant. In weak phase limit relates to filtered
moments. Fourth connected correlation requires matched six pair moments and
mean subtraction. Third ordinary odd moment can vanish for a symmetric bath.
The mixed-quadrature quantum-specific third signal of Meinel et al.,
Nat Commun 13, 5318 (2022) is a separate experiment, not implemented here.
Related coherent channel approach: Xia et al., PRL 134, 253601 (2025).
Our storage lacks active nuclear decoupling; quantitative quantum TOC
interpretation requires further calibration. No measured improvement claimed.

Offline verification: 64 masks, 128 tuples, 512 settings, 27-bin matrix rank 27,
condition 9.738. Noiseless recovery maximum bin error 3.625e-6. Exact Bloch
phase products for order 2/3/4, synthetic signed pooling including partial runs.
Actual 252-run regression gives 82 selected/119 defined, 32.787 kHz FFT amplitudes
0.0439591 selected, 0.0405699 weighted, 0.0417430 all. Full SCC QUA construction
succeeded; microwave simulator did not return verified timing results during
implementation. No live acquisition launched.


## Fixed-design batching
The control-panel do_rqs_multimask_correlation wrapper now defaults to
batch_size=32 (number of mask-delay samples, not phase rows).
With n_masks=64, n_samples=128, num_reps=2, num_runs=100 this means four
128-step batches, each with 512 frames/run and 100 runs. The original
512-setting design and total 204800 camera frames are preserved.
The batches execute sequentially (100 runs of batch 1, then batch 2, etc.),
not interleaved. Longer-term drift may therefore differ from the unbatched
experiment; compare the batch-local contrast diagnostics.
Use batch_size=None for the original unbatched behavior.
The acquire function returns a manifest dict in batched mode and raw data
in unbatched mode. Each batch saves its own TXT/NPZ in the normal data-manager
folder and the same group ID is included in all names. The JSON manifest
is updated after each batch. An incomplete batch is saved and stops the
remaining acquisition; automatic resume is not implemented.

Analyze the entire design:
    python -m analysis.sc_rqs_work.sc_rqs_multimask_reconstruction "PATH_TO_MANIFEST.json" --sign 1
Use --sign only after calibration. Alternatively supply all four batch file
stems or paths as positional arguments, in any order. Full design hashes,
global step IDs, exact mask/delay/phase rows, NV identities, and duplicate
batch IDs are validated. Missing phase settings raise an error. Unequal
completed shot counts are reported; the inversion remains unweighted across
settings. References are pooled across completed batches to preserve the
original signed-normalization convention. Batch-local contrast diagnostics
are returned by extract(), and per-setting shot counts saved in analysis NPZ.

Offline regression:
    python -m unittest tests.test_rqs_multimask_batching -v
Five tests passed (same design/timing arrays, identical reconstructed
correlations, missing/duplicate/tampered inputs, unequal shots, manifest).
Mocked acquisition confirms correct batch counts and early stop. The original
252-run data analysis is unchanged. No live timing or hardware tests were
performed as part of batching; timing_verified guard is unchanged.
