# Correlated RQS on Purcell

New independent acquisition, QUA sequence, and analysis. No existing RQS routines changed.
Use only with calibrated NVs and chain 1. No hardware acquisition runs on import.

## Offline preview
From the repository root, in dioptric:
```python
from majorroutines.widefield.rqs_c13_correlation import build_protocol
p = build_protocol(duration_us=60., n_pi=4, n_masks=2)
print(p["masks"], p["pairs"], p["lags_ns"])
p6 = build_protocol(duration_us=6., n_pi=4, n_masks=2)
```
T is each sensing window (prep pi/2 end to projection pi/2 start), not both blocks combined.
The free-interval budget includes the finite refocusing pulses. All times must be 4 ns representable.
Counts can be a scalar or list; n_masks is random masks per count.
Default auto phase cycle: full XY8 for multiples of 8, XY4 for multiples of 4, otherwise X.
Odd all-X first blocks require a parity sign; saved with phase weights.
The multisine grid is automatically centered around n_pi/(2*T), with ~1.01/T spacing.
Explicit frequencies_hz can override; if exact-count multisine masks are unavailable, change grid/count/T or use mask_mode="uniform" (not multisine).
The default 16-point lag grid adjusts to the highest nominal target, but is a pilot only.
Always check aliasing and resolution; e.g. 6 us, 4 pulses centers near 333 kHz, not 33.4 kHz.
For a longer high-resolution scan specify lag_ns directly.
Names P (single count) or P4/P8 etc, R1...; choose ordered pairs explicitly to control runtime.
Default pairs include periodic self-pairs and all random ordered pairs; maximum 4096 phase-resolved steps.
field_g is metadata; no magnet actuation.

## Hardware validation gate
New QUA uses existing SCC and IQ macros but actual timing overhead must be measured with a QUA timing simulation or appropriate hardware timing check in an authorized lab session.
Do not reuse old RQS 40/16 ns corrections blindly.
wait_corrections_cc=(first, internal, final), lag_correction_cc=storage wait correction, all in 4 ns cycles.
Check actual pulse centers in BOTH blocks and both middle phase branches, population-storage lag, and calibrated projection sign.
No optical reset/readout between sensing blocks. Four conditions (++,+-,-+,--) each with dual-rail SCC.
Only once validated, call do_rqs_c13_correlation with timing_verified=True AND measured corrections.
The control panel entry remains commented.

## Analysis
```powershell
python analysis/sc_rqs_c13_correlation.py FULL_SOURCE_TXT
```
SCC normalize each phase, combine saved weights/4, exclude incomplete runs, split-half QC arrays, per-NV/pair FFT, standard dm output.
Uniform increasing delay grid needed for FFT. FFT peaks are exploratory, not proof of nuclear identity.
The ideal phase-cycle relation has been tested; quantum bath interpretation requires conditional Hamiltonian modeling.
```powershell
python tests/test_rqs_c13_correlation.py
```
Tests build actual QUA program objects offline; they do not run or time the OPX.
