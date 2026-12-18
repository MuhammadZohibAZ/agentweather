# 🌦️ AgentWeather: 24-hour weather & air-quality forecasting for South Asian cities with a LangGraph agent team

End-to-end, fully automated and **free-to-run** ML system that forecasts six metrics 24 hours ahead for
**8 cities in 5 countries**: Karachi (primary), Lahore, Islamabad, Delhi, Mumbai, Dhaka, Kathmandu and Colombo:
**AQI, temperature, precipitation (+ rain probability), humidity, UV index and wind (speed + direction)**.
A LangGraph graph of four agents turns the forecasts into hazard alerts for three audiences and a news-style
weather report, and watches for data drift and model drift. Every agent decision and every LLM call is logged.

|                                         |                                                                                                       |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| **Live dashboard** | https://muhammadzohibaz.github.io/agentweather/ (Streamlit running in the browser via stlite; the first load can take about a minute) |
| **Report**                        | [docs/REPORT.md](docs/REPORT.md) + measured results in [docs/REPORT_RESULTS.md](docs/REPORT_RESULTS.md) |
| **Setup guide**                   | [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md)                                                             |
| **How it works (learning guide)** | [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md)                                                       |

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    OW[OpenWeather<br/>pollutants + current weather]
    AQ[AQICN<br/>station AQI]
    OM[Open-Meteo<br/>weather, UV, air quality]
  end
  subgraph Hourly["GitHub Actions: every hour"]
    FP[Feature pipeline<br/>fuse, impute, engineer]
    subgraph LG["LangGraph graph (shared state)"]
      LS[load state] --> FA[Forecast Agent] --> AA[Alert Agent]
      AA -->|new alert / daily| RA[Weather Report Agent] --> DA[Drift Agent]
      AA -->|otherwise| DA
      DA --> PS[persist state + logs]
    end
    FP --> LS
  end
  subgraph Daily["GitHub Actions: daily + on drift"]
    TP[Training pipeline<br/>naive, Ridge, RF, SARIMAX, LSTM<br/>champion vs challenger + SHAP]
  end
  Sources --> FP
  FP --> FS[(Hopsworks Feature Store<br/>+ Model Registry)]
  FP --> MR[(Free mirror:<br/>repo `store` branch)]
  FS --> TP
  TP --> FS
  TP --> MR
  DA -->|retrain=true| TP
  LG --> FS
  LG --> MR
  MR --> DB[Streamlit dashboard]
  FS -.fallback.-> DB
  RA & AA -.LLM.-> GQ[Groq LLM<br/>+ fallback model<br/>+ templates]
```

## What is where

| Brief requirement                                                         | Where                                                                                                                                                                    |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Fetch, fuse, time-align, impute, engineer features                        | [`src/agentweather/features.py`](src/agentweather/features.py), [`feature_pipeline.py`](src/agentweather/feature_pipeline.py), [`sources/`](src/agentweather/sources) |
| Historical backfill, 24h-shifted targets                                  | `feature_pipeline.py --backfill`, `features.make_targets`                                                                                                            |
| Statistical / classical / deep models + naive baseline                    | [`models/`](src/agentweather/models): `sarimax.py`, `classical.py` (Ridge, RF), `lstm.py` (PyTorch), `NaiveModel`                                               |
| Time-based split, RMSE/MAE/R², replace only if better                    | [`training_pipeline.py`](src/agentweather/training_pipeline.py) (45-day validation, 24h purge gap, champion vs challenger)                                              |
| Feature Store + Model Registry                                            | [`store.py`](src/agentweather/store.py) (Hopsworks, with a free mirror so quotas never block the system)                                                                |
| 4 agents in one LangGraph graph with shared state                         | [`agents/graph.py`](src/agentweather/agents/graph.py), `forecast_agent.py`, `alert_agent.py`, `report_agent.py`, `drift_agent.py`                               |
| LLM with proper fallbacks                                                 | [`llm.py`](src/agentweather/llm.py): primary model → fallback model → template                                                                                        |
| Forecast Ledger, agent call log, failure log, drift log                   | feature groups `forecast_ledger`, `agent_call_log`, `agent_failure_log`, `drift_log`                                                                             |
| Hourly / daily / on-drift automation                                      | [`.github/workflows/`](.github/workflows)                                                                                                                               |
| Dashboard (forecasts, report, agent activity, EDA, SHAP, drift, failures) | [`dashboard/app.py`](dashboard/app.py)                                                                                                                                  |
| SHAP explanations                                                         | [`explain.py`](src/agentweather/explain.py)                                                                                                                             |
| Hazard alerts for all metrics                                             | [`alert_rules.py`](src/agentweather/alert_rules.py)                                                                                                                     |
| Multiple cities | [`config.py`](src/agentweather/config.py) `CITY_REGISTRY` + `use_city()`: every city runs through the same pipeline; one model bundle per city; tables partitioned by city |
| Tests                                                                     | [`tests/`](tests): AQI, causal imputation, target shift, SARIMAX math, PSI, LLM fallback chain, full graph run, city isolation |

## Quick start (local)

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt && uv pip install -e .
cp .env.example .env            # add your keys (all optional for a first local run)
python -m agentweather.feature_pipeline --backfill --start 2024-01-01
python -m agentweather.training_pipeline
python -m agentweather.run_hourly
streamlit run dashboard/app.py
pytest -q
```

Without any keys everything still runs: weather and pollutants come from Open-Meteo, data stays in `data/store`,
and the agents use their template fallbacks.
