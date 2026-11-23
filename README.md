# Industrial time-series forecasting and causal CPU replay

Forecast industrial sensor readings three minutes ahead, then evaluate each
prediction only when its target reading arrives. This project combines an
existing boiler forecasting study with an offline replay and a CPU comparison
of persistence, ARIMA, SES, Holt, AutoETS, MLP and LSTM.

Project author: **João Jesus**. The historical study originated in a time-series
analysis course. The replay and CPU integration were developed with assistance
from OpenAI Codex in November 2026. Version: **0.1.0**.

## Licence

Original project code and accompanying project-authored documentation are
licensed under the [MIT License](LICENSE). Copyright (c) 2026 João Jesus.
External data, article materials and dependencies retain their own terms;
see [licence scope and third-party notices](THIRD_PARTY_NOTICES.md).

## Quick start: no dependencies

Requires Python 3.12. From the repository root:

```sh
python -m industrial_replay --output outputs/cpu_replay
python -m unittest discover -s tests -p test_cpu_replay.py -v
```

The replay uses only the standard library. It creates its own fictional series;
execution needs no account, dataset download, GPU, or network access. To isolate
it completely, create an environment with `python -m venv --without-pip .venv-cpu`
and use that environment's Python executable for the commands above.

On Windows, clone with long-path support because the historical output tree has
deep paths:

```sh
git clone --config core.longpaths=true https://github.com/joaojesus-dot/Time-series-Forecast-Analysis.git
cd Time-series-Forecast-Analysis
```

The output contains the input series, a forecast ledger, the joined replay,
event scores, metrics, a report, and SHA256 hashes. Existing files with the same
names in the selected output directory are regenerated. Seed: `20261109`.

## What is evaluated

- One reading every 30 seconds; each forecast targets exactly **t + 180 s**.
- Six fictional hours: 3 h training, 1.5 h validation, 1.5 h test, in that order.
- A predeclared +9 °C step at 05:00–05:15 and six missing readings at
  05:36–05:38:30, on 1 January 2026 UTC.
- A model-specific threshold from the 99.5th nearest-rank validation error
  percentile, with a predeclared 0.5 °C floor.
- An alert requires three consecutive valid residuals, at least two above the
  threshold. A missing reading or forecast resets the window. An empty alert
  means unavailable, rather than an evaluated non-alert.

`forecasts.csv` records issue time, target time and prediction. `replay.csv`
joins a new observation to the forecast issued three minutes earlier. Nothing
interpolates a gap. Forecast scores exclude origins whose targets cross a split
boundary. Event annotations enter offline scoring only; models and the detector
never receive them. The threshold becomes available at 04:30, before test
decisions. Fitted coefficients, neural weights and global scaling use training
data only.

The standalone persistence result is **0.865232 °C test MAE** on 162 scored
within-test pairs, 93.1% forecast coverage, one detected episode, 30 s delay,
and one false alert episode. The return to the normal level causes that false
alert; it remains in the result.

![Persistence replay, event, alerts and missing readings](examples/cpu_replay/replay.png)

Inspect the [baseline report](examples/cpu_replay/report.md),
[metrics](examples/cpu_replay/metrics.json), and
[row-level replay](examples/cpu_replay/replay.csv).

## Compare the historical families on CPU

The adapter reuses the existing fixed SES/Holt routines and neural architecture
selectors. Statistical models use StatsForecast; neural models use
NeuralForecast. Every model is fitted afresh on the fictional training block.
No real-boiler weights or fitted real-data parameters enter the replay.

The tested installation uses Windows x86-64 and Python 3.12. Create a separate
environment; package installation requires network access:

```powershell
python -m venv .venv-models-cpu
& '.\.venv-models-cpu\Scripts\python.exe' -m pip install -r requirements-cpu.txt
& '.\.venv-models-cpu\Scripts\python.exe' -m industrial_replay.compare --max-steps 5000 --output outputs/cpu_model_comparison
& '.\.venv-models-cpu\Scripts\python.exe' -m industrial_replay.plot_comparison outputs/cpu_model_comparison
& '.\.venv-models-cpu\Scripts\python.exe' -m unittest discover -s tests -p 'test_*.py' -v
```

On Linux/macOS the environment executable is `.venv-models-cpu/bin/python`;
those platforms have not been validated for this release. Requirements select
Torch **2.11.0+cpu** from the official PyTorch CPU index, with scientific
dependencies pinned in `constraints-cpu.txt`. `requirements.txt` remains the
separate historical CUDA environment record.

The declared CPU run uses 5000 optimizer steps per neural variant, 128 windows
per batch, one CPU thread, float32 and zero data-loader workers. Historical
GPU experiments used 4096-window batches and up to 12000 steps. This experiment
adapts the same architectures to CPU and a new sample; it does not reproduce
the historical boiler leaderboard.

The principal comparison scores **157 identical target instants** for every
model, with **159 common detector decision slots**. Native coverage and scores
remain available separately. After a gap, the added models wait for six valid
consecutive readings before issuing another forecast.

| Model | Paired MAE °C | Normal-period MAE °C | Alert minutes outside event |
| --- | ---: | ---: | ---: |
| Persistence | **0.890** | 0.660 | 4.0 |
| ARIMA (1,0,1) | 0.931 | 0.661 | 4.5 |
| SES | 1.007 | 0.760 | 5.5 |
| Holt | 1.557 | 1.101 | 17.0 |
| AutoETS | 1.974 | 1.300 | 15.5 |
| MLP, two layers of 6 | 1.138 | 0.477 | 4.0 |
| MLP, two layers of 16 | 1.221 | 0.603 | 6.0 |
| LSTM, one layer of 6 | 1.742 | **0.202** | 4.0 |
| LSTM, two layers of 6 | 1.792 | 0.249 | 4.5 |

Every configuration detects the constructed episode after 30 seconds.
Persistence has the lowest overall error here. The single-layer LSTM has lower
normal-period error, but larger error during the elevated interval. These are
results on one fixture, rather than evidence of real-fault detection performance.

The baseline's 0.865232 °C native MAE and 0.889979 °C paired MAE use different
target sets. A contiguous alert overlapping an event can also have zero false
*episodes* while continuing to alert after recovery; both false episodes and
normal-period alert minutes are reported.

![Paired errors and alert behaviour across the nine CPU configurations](examples/cpu_model_comparison/comparison.png)

Read the [comparison protocol](docs/CPU_MODEL_COMPARISON.md),
[generated report](examples/cpu_model_comparison/report.md),
[row-level evidence](examples/cpu_model_comparison/), and
[release validation](docs/RELEASE_VALIDATION.md). Each added model has its own
issued forecasts, replay, event scores, settings, and training-data hash.
To recompute scores from saved ledgers without retraining or scientific packages:

```sh
python -m industrial_replay.compare --summarize-existing --output examples/cpu_model_comparison
```

## Provenance and scope

The replay series is generated entirely by the included sine functions and
seeded uniform noise. Its readings, timestamps, units, event and gap are
fictional. It contains no external telemetry or fitted real-data parameters.

The historical boiler CSVs are separate third-party data from
[Hu et al., Figshare v1](https://doi.org/10.6084/m9.figshare.28868849.v1),
whose dataset metadata specifies **CC0**. The associated
[Scientific Data article](https://doi.org/10.1038/s41597-025-05096-4) has a
different licence, **CC BY-NC-ND 4.0**. Its copied Figure 3 has been removed
from the current tree and replaced with attribution; older Git revisions still
contain it. No history has been rewritten. See the scoped
[provenance and authorship record](docs/CPU_REPLAY_PROVENANCE.md) and
[dataset verification](data/chinese_boiler_dataset/PROVENANCE.json).

`python_scripts/` and the older boiler outputs retain the historical experiment
work. Those full grids have not been rerun for this release. The original
project code is licensed separately under MIT; the dataset's CC0 designation
does not determine the code or article licences.

One constructed event establishes reproducible execution and causal ordering.
It does not establish physical failure detection, calibrated probabilities, or
advance warning. A residual alert is also separate from an operating-limit
check; no historical boiler temperature band is used as a safety specification.

Possible next work is a separately validated model for an event starting in the
next 15 minutes, with purged future labels and out-of-sample features. Contextual
ARIMAX/multivariate LSTM, the AGV adaptation, SQL and Tableau are later work.
They are not implemented by this release.

## Regenerate the standalone figure

The replay itself needs no plotting packages. For the optional PNG:

```sh
python -m pip install -r requirements-plot.txt
python -m industrial_replay.plot outputs/cpu_replay
```

Numerical and text artifacts are reproducible on the tested Python version;
PNG byte identity is outside that guarantee. CPU timing depends on the machine.
