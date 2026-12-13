
## Continuous-frequency and robust-control extension (Dec 7, 2026)

Added files (all offline; use existing Python):
- continuous.py: separate K=0,1,2 tempered SMC model-evidence estimates with
  continuous frequencies and positive powers. Continuous nuisance priors
  include bath width/center/power, broad background, memory and block decay,
  and contrast. Analytically marginalized Gaussian offset. Smooth kernel
  interpolation at 250 Hz is numerical approximation, not a frequency grid
  imposed on the inferred spectrum.
- robust_design.py: posterior sample-based target-information proxy (line
  multiplicity, smooth continuous frequency features, power), nuisance
  variation penalized, robust score over three stress scenarios. Greedy
  diversity plus continuous local Powell pulse-center/delay search, quantized
  to 4 ns timing. No hardware timing corrections or execution.
- continuous_pilot.py: all 83 real selected NVs; independent SMC repetitions
  for 8; paired off-grid synthetic benchmark against earlier discrete inference.
- shot_noise_sweep.py: second independently generated synthetic cohort; compare
  three designs and noise multipliers. Does not acquire shots or modify data.
- test_continuous.py: forward interpolation, evidence quadrature, posterior
  normalization and quantized optimization checks.

Run via absolute script path in the existing environment:
    python -B test_continuous.py
    python -B continuous_pilot.py
    python -B shot_noise_sweep.py
The sweep points to the fixed first continuous-pilot result directory; to
repeat on a new pilot result, explicitly change its P path in a separate copy.

Continuous-pilot results:
G:\nvdata\pc_Purcell\branch_sc_analysis\rqs_multimask_correlation\2026_12\45eaa3336a2f\09_continuous_robust_ai\2026_12_07-12_41_41_795223\

Important limitations:
- Prior K=0/1/2; prior frequencies uniform 12.3–450 kHz, powers log-uniform
  .012–.65 in relative phase covariance units. Continuous particles are not
  a proof of unimodality or exact Bayesian convergence. Model evidence is
  Monte Carlo estimated; conditional 90% intervals are not unconditional
  detection confidence. Broad intervals can include unrelated modes.
- Noise assumes independent Gaussian fluctuations with shot-half-derived scale.
  Lifetime and contrast priors are illustrative, not experimentally calibrated.
  No finite-pulse model, actual SCC photon likelihood, measured noise covariance,
  drift correction, or nuclear-cluster inference in this stage.
- The robust score is a regularized moment proxy, not exact mutual information,
  and local search is not a global optimum. The first pilot improved its
  surrogate utility but did not beat original RQS on validated line count
  in a harder independent benchmark (2/48 for both continuous designs).
- All 128+40 measurement counts are simulated; not verified equal wall time.
  Validation uses unseen simulated measurements, not new real acquired data.
  No real additional nuclei validated; no new pulse sequences are executable.
- Run below-normal process priority and one BLAS thread. No package installation,
  acquisition imports or hardware access. New code is uncommitted.
