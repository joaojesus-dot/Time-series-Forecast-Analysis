# Industrial time-series forecasting and replay

This project studies forecasts of an industrial boiler temperature. Stage 5
replays the derived readings in timestamp order using three-minute persistence.
The forecast for each target time can be checked against the reading that
arrived later.

Project author: **João Jesus**. The historical forecasting work originated in a
time-series analysis course. The replay extension was developed with assistance
from OpenAI Codex starting on 9 November 2026.

## Run Stage 5 in VS Code

1. Open the repository folder and select the forecasting interpreter, normally
   `.venv-models-cpu`, with **Python: Select Interpreter**. Use Python 3.12 and
   the dependencies in `requirements-cpu.txt` to recreate that environment.
2. Open **Tasks: Run Task** and choose **Stage 5 - Boiler Replay**.
3. Enter the data root containing `chinese_boiler_dataset/derived/subset_B_1min.csv`.
   Accept `data` for the working copy's own data. To use another local checkout,
   enter the full path to its `data` folder. If you have the raw files in this
   checkout, **Stage 0 - Preprocessing** can generate the derived CSV first.
4. Open `outputs/chinese_boiler_dataset/current/stage_5_replay/report.md` for MAE
   and coverage. Use the CSVs to inspect individual forecasts and matched readings.

VS Code runs the same command available at the terminal. From the repository
root in PowerShell:

```powershell
& '.\.venv-models-cpu\Scripts\python.exe' -m python_scripts.orchestrator --replay --data-dir data --output-dir outputs
```

`--data-dir` selects the inputs and `--output-dir` selects the root for generated
artifacts. A missing input produces an error with the expected file path.
Stage 5 reads the derived CSV directly and uses a baseline with no trainable
parameters.

To draw the boiler persistence trace and absolute errors after the replay:

```powershell
& '.\.venv-models-cpu\Scripts\python.exe' -m python_scripts.replay.plots outputs/chinese_boiler_dataset/current/stage_5_replay --boiler
```

## Read the results

| File | What to look at |
| --- | --- |
| `forecasts.csv` | `issued_at`, `target_at` and the forecast in ?C. The target is 180 seconds after issuance. |
| `replay.csv` | The observation and forecast matched at `target_at`, the residual `observed_c - forecast_c`, and the availability status. |
| `report.md` | MAE and coverage across the eligible timestamps. |
| `manifest.json` | Input and output hashes, time basis, target column, cadence and horizon. |

The stage configuration lives in [boiler_replay.json](python_scripts/config/boiler_replay.json).
The timestamp and target columns come from the existing boiler configuration.
[Forecasting config notes](python_scripts/config/README.md) describe all stages.

## Code layout

- [Orchestrator](python_scripts/orchestrator.py) is the entry point used by the VS Code tasks.
- [Preprocessing](python_scripts/preprocessing/boiler.py) prepares the boiler data and Stage 0 reports.
- [Forecasting](python_scripts/forecasting/pipeline.py) runs the selected experiments using the modules under
  `models/` and saves their outputs.
- [Plot refresh](python_scripts/plots/refresh.py) reads saved results when a task runs with `--plots-only`.
  [Offline comparison commands](python_scripts/plots/cli_actions.py) also read saved results. Run
  `python -m python_scripts.plots --help` to see their inputs. The stage modules draw the figures and
  [reports](python_scripts/reports) format the corresponding tables and Markdown.
- The Stage 2 comparison task reads two archived runs and creates comparison artifacts. Its plot-only
  refresh uses the comparison CSVs already on disk. The historical commands
  `python -m python_scripts.plots.offline_stage2` and `python -m python_scripts.plots.offline_stage4_lstm`
  use their own saved result layouts.
- [Replay stage](python_scripts/replay/stage.py) loads the derived CSV and builds the chronological trace.
  [ReplayEngine.advance](python_scripts/replay/core.py) settles the forecast due at the current timestamp
  before issuing the next one.
  [Replay artifacts](python_scripts/replay/artifacts.py) write the tables and manifest,
  [replay reports](python_scripts/reports/replay.py) format the metrics, and
  [Stage 5 plots](python_scripts/plots/stage_5_replay.py) draw the optional figures from saved results.

## Optional synthetic replay and model comparison

The seeded 30-second example is an offline demonstration of causal replay,
gaps and a residual-based detector. The standard library is enough to generate
it. From the repository root:

```powershell
& '.\.venv-cpu\Scripts\python.exe' -m python_scripts.replay.demo
```

Results appear under `outputs/chinese_boiler_dataset/current/stage_5_replay/synthetic_demo/`.
The default fictional experiment previously recorded a persistence MAE of
**0.865232 ?C** across its 162 valid test pairs. Its injected episode and alert
metrics describe the synthetic test case.

The optional scientific environment compares persistence with the historical
univariate model families on the same fictional inputs. The following
commands fit those configurations and render the saved comparison:

```powershell
& '.\.venv-models-cpu\Scripts\python.exe' -m python_scripts.replay.comparison --max-steps 5000
& '.\.venv-models-cpu\Scripts\python.exe' -m python_scripts.replay.plots outputs/chinese_boiler_dataset/current/stage_5_replay/model_comparison --comparison
```

To render the synthetic example, use the same plotting module with the
`synthetic_demo` path and omit `--comparison`. The plotting commands need
Matplotlib. `--summarize-existing` on the comparison command reads the saved
ledgers using the standard library.

The standalone CPU demonstration and its original instructions are available in the [v0.1.0 CPU replay release](https://github.com/joaojesus-dot/Time-series-Forecast-Analysis/releases/tag/v0.1.0-cpu-replay).

## Full forecasting runs on CPU

Add `--forecasting-device cpu` to a forecasting command to run the configured neural
grid on the CPU environment. The override keeps the candidate list, batch size and
training-step limits. The smoke-test task serves short execution checks.

## Temporal validation and open evidence

- Stage 0 uses right-labelled aggregation so the timestamp is the close of the bin. Raw observations retain
  their times and units. The supplied AutoReg repairs are matched by sensor and timestamp. The source paper
  describes fitting those repairs on preceding readings.
- The Stage 1–4 tables are exploratory rankings on the original evaluation period. That period informed
  candidate or model selection. Use later unseen observations and freeze preprocessing, model settings and
  forecast horizon before scoring a final comparison.
- Rolling forecasts record their issue times. ARIMAX reconstructs the forecast from observations available
  by that issue time and aligns lagged sensors by timestamp. Previously saved ARIMAX and ARIMA grid
  results retain their historical meaning. A new run recomputes incompatible checkpoints.
- Stage 5 measures error and coverage for persistence. Comparing fitted models on the real boiler still
  requires issuing forecasts on the same chronological support. The synthetic CPU experiment tests the
  replay contract separately.

## Data and licence

The project code uses the [MIT License](LICENSE). See the [third-party notices](THIRD_PARTY_NOTICES.md) and [dataset provenance](data/chinese_boiler_dataset/PROVENANCE.json) for the boiler data and earlier replay release.
