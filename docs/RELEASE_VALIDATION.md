# Release validation: version 0.1.0

Validated on 9 November 2026. Release tag: `v0.1.0-cpu-replay`.
Machine-readable evidence and normalized source hashes are in
[RELEASE_VALIDATION.json](RELEASE_VALIDATION.json).

## Installation and source

- Windows x86-64, Python 3.12.10.
- A new virtual environment installed 84 packages using
  isolated pip and the public PyPI / official PyTorch CPU indexes. No packages
  were copied from the archived environment. `pip check` passed.
- Torch 2.11.0+cpu, no CUDA build, one CPU thread. The exact CPU wheel URL and
  SHA256 are recorded in the JSON evidence.
- Historical source base: `fef1f627d015a65a01d934a89e865dace57a2866`.
  The six unrelated local plotting/orchestrator edits are outside this release.

## Executed checks

| Check | Result |
| --- | --- |
| Standard-library replay tests in a venv created without pip | 10 passed |
| Full historical/replay/comparison suite with fresh dependencies | 67 passed, 0 skipped |
| Historical tests within the full suite | 45 |
| New replay/comparison tests within the full suite | 22 |
| Independent future-mutation and truncated-prefix checks | 24 passed across 8 fitted adapters |
| Complete CPU comparison | 9 configurations; 5000 optimizer steps per neural variant |
| Paired forecast support | 157 targets: 127 normal, 30 within event |
| Common detector support | 159 decision slots |
| Comparison manifest | 53 hashed artifacts verified |
| Baseline manifest | 7 hashed artifacts verified |
| Baseline numerical files vs first delivery | All 6 byte-identical |
| Maximum paired-MAE difference vs first complete CPU run | 0 °C |

The six unchanged baseline numerical files are `sample.csv`, `events.csv`,
`forecasts.csv`, `replay.csv`, `event_scores.csv` and `metrics.json`. Its report
text now points to the completed optional model comparison. Generated example
bytes are protected by `.gitattributes` so Git line-ending conversion cannot
invalidate their manifests.

The complete CPU comparison took 322.51
seconds in this run. These timings include library/runtime costs and are not
a cross-machine performance benchmark. Each model's fit and inference timings
remain in its metadata and comparison CSV.

The test suite checks forecast issue/target timing, chronological boundary
purging, event-label isolation, data-gap resets, train-only fitting and scaling,
paired scoring support, unchanged coefficients/weights during prediction,
real CPU neural execution, plot API compatibility, offline baseline execution,
byte reproducibility and false-alert time after event recovery.

## Scope

These checks validate the synthetic replay and the CPU adaptation. Historical
boiler grids, physical-fault performance, fifteen-minute event-onset risk,
ARIMAX/multivariate LSTM context, AGV, SQL and Tableau remain separate work.
PNG byte identity and cross-machine timing are outside the guarantee. Figures
are reviewed visually before publication.

## Independent clean checkout

A separate Git clone of source commit a4bc2f81e48cd5bb02e31485c262102573de368a passed
all 67 tests with zero skips, plus all 10 tests in a second environment created
without pip. All 58 normalized source hashes and 60 hashed example artifacts
matched. All eight regenerated baseline files were byte-identical to the
committed example. The nine saved model ledgers were rescored using only the
standard library, producing an identical comparison. Both source CSV Git blobs
matched the upstream hashes. The worktree remained clean.

The final publication adds this validation evidence to the same executable
source and declared settings. Original local work remains preserved separately.
