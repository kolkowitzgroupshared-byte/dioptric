# Autonomous quantum spectroscopy compiler — offline pilot

This workspace is deliberately isolated from Dioptric acquisition routines and live configuration.
It does NOT import QUA, LabRAD, camera, OPX, control-panel, or acquisition-server code.
It does not install packages, start or stop lab processes, write raw data, or generate executable pulse programs.

## Reproduce (on Purcell)
Use the existing dioptric Python environment. Run from any directory:
    python -B analysis/sc_ai_quantum_sensing/test_offline.py
    python -B analysis/sc_ai_quantum_sensing/pilot.py
    python -B analysis/sc_ai_quantum_sensing/nonlinear_pilot.py
Use absolute script paths if working outside the repo. These entry points set BLAS threads to one
and Windows process priority to BELOW_NORMAL. Pilot outputs use unique version directories.
Inputs are read-only historical batch metadata and the verified 96-setting reconstruction NPZ.
No GPU, package installation, or network services required (apart from read/write on existing NAS).

## Modules
- physics.py: normalized modulation integral with fixed 6 us reference time, linear and finite
  Gaussian-phase kernels; full electron + small interacting nuclear-cluster Hamiltonian,
  four-phase ideal rotation sequence matching saved RQS convention.
- inference.py: finite 0/1/2-line hypotheses, positive line powers, analytically marginalized
  Gaussian nuisance model, posterior predictive Bayes factors, population-aware approximate
  information gain with diversity and rare-environment bonus.
- design.py: self/cross pairs, forward/reverse masks, variable durations/pulse counts, bath-period
  pairs, D-optimal, nuisance-Schur-complement and adjacent-line discrimination proxies.
- nonlinear.py: exact classical Gaussian-phase forward model; marginalization over six bath/
  background variants; information proxy rewards line hypotheses rather than bath variation.
- pilot.py: real data baseline identity, physical tests, closed-loop two-block synthetic benchmark.
- nonlinear_pilot.py: physics-aware proposals, independent null calibration and off-grid held-out
  injection benchmark with seven fixed plans, global-to-local ideal quantum Hamiltonian fit.
- test_offline.py: deterministic tests of physics and inference.

## Inputs and outputs
G:\nvdata\pc_Purcell\branch_sc_analysis\rqs_multimask_correlation\2026_12\45eaa3336a2f\
Inputs: 01_standard_reconstruction\2026_12_07-07_23_38_791647\
Outputs: 08_ai_spectroscopy_compiler\<unique timestamp>\
First pilot: 2026_12_07-12_03_04_736193
Nonlinear pilot: 2026_12_07-12_06_09_941928
Each report contains JSON results, numerical arrays, simulated proposals, and source snapshot.
The first pilot used a local Hamiltonian fit that failed; the nonlinear pilot adds global screening
and solves a synthetic noiseless one-spin example. Do not confuse that with real-NV fitting.

## Gate before any experiment
Do not pass SIMULATION_ONLY controls to the acquisition routine. For each proposed mask, validate
QUA clock granularity, finite pulse durations, role-specific wait corrections, sequence parity,
storage-state coherence, microwave/optical duty cycle, hardware scheduling, and safe limits.
Existing timing corrections apply only to the calibrated two-X-pulse sequence.
Do not assume that variable-duration controls preserve reference contrast.
Use actual wall time and independently measured noise/covariance/contrast to optimize shots.
A proposed protocol must be separately reviewed and tested before any hardware execution.

## Scope and scientific limitations
The current framework is a working offline pilot, not a complete autonomous lab controller.
The inference bank discretizes frequency and power; it is NOT true continuous-frequency inference.
Grouped information gain uses a Gaussian moment approximation, not exact Bayesian EIG.
The nonlinear bank has finite, hand-chosen bath/background hypotheses; it is not a complete bath model.
Diagonal noise is estimated from real shot-half differences; covariance, photon likelihood,
finite pulse errors, image registration, and control drift need calibration. Signed nuisance
amplitudes in the linear pilot are a modeling simplification. Equal number of settings and
an approximate optical overhead are used, not measured equal wall time.
Synthetic results are limited and not statistically powered; no validated discoveries on real data.
The independent null test has only 16 null NVs; zero false positives is NOT evidence of zero FDR.
The exact Hamiltonian solver assumes ideal instantaneous electron pulses, unpolarized nuclear state,
up to four spin-1/2 nuclei, simplified isotropic interactions and a two-level electron.
It is not a finite-pulse/full spin-1 calibrated model; exact inversion on noisy data remains to test.
The current adjacent-line design proxy is not a validated superresolution measurement.
Future modules: continuous variable-dimension posterior / split-merge moves, realistic finite
pulses, photon likelihood, learned drift, sequential weak measurements, conditional state
and quench protocols, higher-order correlation observables, differentiated sequence search,
validated hardware compiler and experimental approval gate. Do not claim these are implemented.

## Versioning
Local workspace only, intentionally uncommitted. No tracked code or other computer was changed.
