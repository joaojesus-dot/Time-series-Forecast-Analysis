# Forecasting furnace temperature three minutes ahead

**Could a temperature forecast give an industrial boiler operator time to assess a rising trend before a protection system intervenes?** This case study uses public boiler telemetry to explore that question. The forecast target is the temperature in the upper-right part of the furnace chamber, sensor `TE_8313B.AV_0#`. [Dataset variable definitions](https://pmc.ncbi.nlm.nih.gov/articles/PMC12052967/#Tab1)

[Results and evidence](outputs/chinese_boiler_dataset/final/README.md) · [Run the project](#run-the-project)

## Why three minutes?

Automatic protection responds to critical conditions. A forecast could give the operator an earlier indication that the trend warrants attention. I chose **three minutes** as a working assumption for the time a person might need to notice a change and assess the situation. In practice, the available response time depends on the plant and the action required. The experiment evaluates historical forecast accuracy. An operational alarm assessment would require separate evidence on lead time, missed events and false alarms. [HSE guidance on alarm management](https://www.hse.gov.uk/humanfactors/topics/alarm-management.htm)

I used a **one-step forecast** to screen preprocessing choices. It predicts the next recorded observation, so its lead time depends on the sampling interval. It spans five seconds in the raw series, 30 seconds in the first aggregated series and a minute in the second. I used the same three-minute horizon across sampling intervals to test the question that mattered for the operating decision. The three-minute comparison evaluated the candidates carried forward from one-step screening. A full three-minute search across preprocessing choices remains future work.

## Decisions and findings

| Decision | What the run showed |
| --- | --- |
| **Prepare the data in chronological order.** Match repaired readings by sensor and timestamp, close each aggregation window before using it, and fit scaling on training data. | Smoothing raised average one-step MAE within each cadence. The candidates taken forward used unsmoothed inputs. [Preprocessing evidence](outputs/chinese_boiler_dataset/final/stage_1_screening/plots/smoothing_and_one_step_mae.png) |
| **Carry forward one-minute readings with first differencing.** | On that candidate, the MLP's R² went from **0.960** one step ahead to **0.810** three minutes ahead. It had the highest three-minute R² of the three cadence candidates in that baseline comparison. [Horizon comparison](outputs/chinese_boiler_dataset/final/stage_2_horizon_impact/comparison/metrics/horizon_impact_summary.csv) |
| **Compare model families, then test a model that uses historical sensors.** Use persistence, which carries the latest available reading forward, as a reference. | ARIMA led the univariate review at one minute (**R² 0.838**). On **120 matched three-minute forecasts**, the selected ARIMAX with historical sensor inputs had a scaled MAE of **0.229**, versus **0.271** for persistence. [Univariate results](outputs/chinese_boiler_dataset/final/stage_3_advanced_models/model_comparison/stage3_univariate_model_comparison.md) · [Matched scores](outputs/chinese_boiler_dataset/final/stage_4_multivariate_models/model_comparison/subset_c_arimax_vs_persistence_metrics.csv) |
| **Make the forecasts traceable in replay.** Record when each forecast was issued and when its target was observed. | Stage 5 evaluated persistence over **7,197 eligible three-minute forecasts**, with **100% coverage** and a **3.28 °C MAE**. This replay covers a broader period and reports errors in physical units. [Replay report](outputs/chinese_boiler_dataset/final/stage_5_replay/report.md) |

![Observed furnace temperatures and matched ARIMAX and persistence forecasts, with scaled mean absolute errors of 0.229 and 0.271](outputs/chinese_boiler_dataset/final/stage_4_multivariate_models/model_comparison/subset_c_arimax_vs_persistence.png)

**Conclusion.** One-step accuracy gave an optimistic picture of the three-minute task. The selected ARIMAX with historical sensor inputs beat persistence on the matched sample. These exploratory results use a historical period that also informed model selection. An independent validation would fix the configurations in advance and score both models on the same timestamps in a later period. [Run manifest and evidence](outputs/chinese_boiler_dataset/final/README.md)

## Development timeline

1. **Specialisation course in time-series data analysis · Stages 0–4.** I prepared the boiler data, screened preprocessing candidates with a one-step MLP, tested the three-minute horizon, then compared univariate and multivariate models at that horizon.
2. **Portfolio preparation · Stage 5.** I added offline, timestamp-by-timestamp replay so a reviewer could see what the model knew at issuance, which value it predicted and how that forecast compared with the later observation.
3. **Windows desktop app.** I added Boiler Forecast Lab so reviewers can browse the portfolio plots and reports, try one model configuration at a time using values from the original study, and compare named experiments. The replay and desktop extensions were developed with assistance from OpenAI Codex.

## Run the project

- **Inspect the analysis without training.** Open the [eight selected charts and their supporting tables](outputs/chinese_boiler_dataset/final/README.md).
- **Explore on Windows (x64).** Download `BoilerForecastLab-win-x64.zip` from [Releases](https://github.com/joaojesus-dot/Time-series-Forecast-Analysis/releases) when the Windows package is available. Extract the whole ZIP and start `ForecastDesk.exe`. The app opens on **Final portfolio run**, with **Plots** and **Reports** available in the window. Under **Run**, name an experiment, pick a model and run one configuration. **Compare** shows the metric differences for runs on the same evaluation basis. Local runs from the packaged app are stored in `%LOCALAPPDATA%\BoilerForecastLab\history`.
- **Run from VS Code or the terminal.** The [stage configuration guide](python_scripts/config/README.md) describes the tasks, the input files and the output layout.

<details>
<summary>Build the Windows package</summary>

Use the [Package Boiler Forecast Lab](https://github.com/joaojesus-dot/Time-series-Forecast-Analysis/actions/workflows/package-windows-app.yml) workflow to build the ZIP as a workflow artifact. To build it locally, use PowerShell on Windows x64 with the .NET 10 SDK and uv installed, then run `./desktop/Build-Package.ps1 -OutputDirectory <folder>`. The package includes the CPU runtime, the boiler data and the final portfolio artefacts. The academic pipeline and its full searches remain available via the terminal.

</details>

<details>
<summary>Terminal commands for preprocessing and replay</summary>

Use a Python 3.12 environment created from `requirements-cpu.txt`. Run these commands from the repository root in PowerShell.

```powershell
$python = '.\.venv-models-cpu\Scripts\python.exe'
& $python -m python_scripts.orchestrator --skip-forecasting --data-dir data --output-dir outputs
& $python -m python_scripts.orchestrator --replay --data-dir data --output-dir outputs
& $python -m python_scripts.replay.plots outputs/chinese_boiler_dataset/current/stage_5_replay --boiler
```

Stage 0 reads `data.csv` and `data_AutoReg.csv` under `data/chinese_boiler_dataset/`. Skip the first command when the derived `subset_B_1min.csv` is already available in `data/chinese_boiler_dataset/derived/`. The **Stage 0 - Preprocessing** and **Stage 5 - Boiler Replay** VS Code tasks expose the same workflow.

The replay folder contains `forecasts.csv` with the issue and target timestamps, `replay.csv` with matched observations and residuals, plus the report and hash manifest. Add `--forecasting-device cpu` when running the full forecasting stages on a CPU environment. The desktop app saves separate run histories under `outputs/chinese_boiler_dataset/history/desktop/`.

</details>

<details>
<summary>Code map and synthetic demo</summary>

The [orchestrator](python_scripts/orchestrator.py) calls [preprocessing](python_scripts/preprocessing/boiler.py) and the [forecasting pipeline](python_scripts/forecasting/pipeline.py). [Models](python_scripts/models), [plots](python_scripts/plots) and [reports](python_scripts/reports) implement the experiments and their outputs. The [replay stage](python_scripts/replay/stage.py) builds the chronological trace, and the [desktop project](desktop/ForecastDesk.csproj) calls the Python pipeline.

Run `python -m python_scripts.replay.demo` for the separate synthetic replay. The seeded example exercises missing readings and a residual-based detector on fictional inputs. The optional `python -m python_scripts.replay.comparison --max-steps 5000` command runs the synthetic model comparison in the scientific Python environment.

</details>

## Data and licence

Project author **João Jesus**. The public boiler dataset is credited to Zhong Cao and colleagues and issued under CC0. [Source dataset](https://doi.org/10.6084/m9.figshare.28868849.v1)

The project code uses the [MIT License](LICENSE). [Third-party notices](THIRD_PARTY_NOTICES.md)

The earlier standalone CPU replay remains available at [v0.1.0-cpu-replay](https://github.com/joaojesus-dot/Time-series-Forecast-Analysis/tree/v0.1.0-cpu-replay).
