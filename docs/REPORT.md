# AgentWeather: project report

**Project:** 10Pearls Shine, Data Sciences: AgentWeather · **Primary city:** Karachi, Pakistan · **Also:** Lahore, Islamabad, Delhi, Mumbai, Dhaka, Kathmandu, Colombo
**Author:** TODO (you): your name
**Live dashboard:** TODO (you): Streamlit URL · **Measured results:** [REPORT_RESULTS.md](REPORT_RESULTS.md) (generated from the live system by `scripts/build_report.py`)

---

## 0. Scope: eight South Asian cities

The brief asks for one city. The system runs the identical pipeline for 8 cities in 5 countries (Pakistan, India,
Bangladesh, Nepal, Sri Lanka). Karachi is the primary city in this report; [REPORT_RESULTS.md § 4](REPORT_RESULTS.md)
compares all cities. Design: `config.use_city()` switches the active city; every table has a `city` column
(reads are filtered to the active city); one model bundle per city in the registry, each with its own
champion/challenger rule; a failure in one city never stops the others; drift retrains only the affected cities.
Free-tier cost: OpenWeather ~48 calls per city per day (~390 of the 1,000 free calls); Hopsworks jobs do not grow
with the number of cities because all cities share the same feature groups.

## 1. Data sources

| Source | Data | Role | History |
|---|---|---|---|
| **OpenWeather** Air Pollution API | Hourly PM2.5, PM10, O3, NO2, SO2, CO (µg/m³) | Primary pollutant source, used to compute the AQI target | Free, back to Nov 2020 |
| **OpenWeather** Current Weather API | Temperature, humidity, pressure, wind, clouds, rain | Fallback for the current hour + stored as a cross-check (`raw_current`) | Live only |
| **AQICN** (WAQI) | Station US-EPA AQI and sub-indices | Fallback AQI + cross-check of our computed AQI | Live only (no free history API) |
| **Open-Meteo** (forecast, historical-forecast and air-quality APIs) | Temperature, humidity, dew point, precipitation, pressure, cloud cover, wind speed/direction/gusts, UV index; pollutant fallback | Primary weather source | Same data historically and live |

**Why Open-Meteo is the primary weather source:** the free OpenWeather tier has no historical weather, so
the backfill needs another source, and training on one source but serving with another creates
train/serve skew. We verified that Open-Meteo's historical and live endpoints return **identical values**
for overlapping hours (mean absolute difference 0.000 for all variables), so features are consistent
between training and production.

**Time alignment:** all timestamps are stored as naive UTC, floored to the hour; sources are joined on
the hour; the series is reindexed to a complete hourly grid so every missing hour becomes an explicit gap.
Dashboard and reports convert to Asia/Karachi (UTC+5).

**Fusion strategy (source priority):** for each variable the first available source in a fixed priority
list wins, and lower-priority sources fill its gaps (`features.WEATHER_PRIORITY`, `POLLUTANT_PRIORITY`).
Averaging was rejected because the sources measure different things (model grid vs station), and an
average shifts every time one source drops out. Raw per-source values are kept in `raw_observations` /
`raw_current` so the choice can be audited (the dashboard's EDA tab compares our AQI with AQICN).

**AQI:** OpenWeather's index is on a 1-5 scale and AQICN's on the US-EPA 0-500 scale, so they cannot be
averaged. We compute the US-EPA AQI from concentrations (2024 PM2.5 breakpoints, unit conversion to
ppb/ppm, truncation rules, maximum over pollutants) in `aqi.py`. Simplification: breakpoints are applied
to hourly concentrations (an "hourly AQI" like AQICN shows) instead of official 24h/8h averages.
Fallback chain: computed EPA AQI → AQICN → Open-Meteo `us_aqi`.

## 2. Imputation

Causal (only past values are used), in four steps (`features.impute`):

1. **Cross-source fill**: the secondary source for the same hour (during fusion).
2. **Forward fill ≤ 3 h**: weather changes little within 3 hours.
3. **Seasonal fill ≤ 48 h**: copy the same hour of the previous day (the daily cycle is the dominant
   pattern, see EDA). Precipitation long gaps are set to 0 (dry is by far the most common state).
4. **Median** of the column for anything left.

Values from steps 3-4 are guesses, so **no training target is created from them** (`long_mask`).
The number of imputed variables per row is stored as `imputed_count`.
Robustness to API downtime: the hourly run re-downloads the last 8 days every time, so a missed or delayed
GitHub cron run is healed automatically by the next one.

## 3. Feature engineering and targets

- Time: hour, weekday, month, day of year, weekend flag, sine/cosine of hour and day of year.
- For 10 key variables: lags 1/3/24 h, differences 1/3 h (rate of change), rolling mean 6/24 h, rolling std 24 h; plus 24h rain sum and 24h max temperature. All windows end at *t* (no look-ahead).
- Wind as vector components u, v (direction is circular); direction recovered with `atan2`.
- **Targets**: observation at *t*+24h (`shift(-24)`); the newest 24 rows have no target and are used only for forecasting. Rain = precipitation ≥ 0.1 mm (classification).

## 4. Models

| Family | Model | Notes |
|---|---|---|
| Baseline | **Naive**: value 24 h before the target time | Every model is compared with it |
| Classical ML | **Ridge** (RidgeCV, α per target) + **logistic regression** for rain | Standardised features |
| Classical ML | **Random Forest** (multi-output on standardised targets) + RF classifier for rain | |
| Statistical | **SARIMAX(2,0,1)(1,0,1,24)** with 2 daily Fourier pairs as exogenous terms | Fitted on the last 60 days of training data |
| Deep learning | **LSTM** (PyTorch): 24-hour input sequence, 64 units, two heads (8 regressions + rain logit) | Early stopping on the last 10% of training time |

**Validation:** time-based split, last 45 days = validation, 24 h purge gap before it.
**Metrics:** RMSE, MAE, R² per metric; AUC for rain; circular MAE (degrees) for wind direction.
**Selection:** per metric, the model with the lowest validation RMSE is used in production (so the naive
baseline is used where nothing beats it). **Skill** = mean of RMSE / naive RMSE.
**Registry rule:** the champion (current registry model) is re-scored on the same validation window as
the challenger; the challenger is registered only if its skill is lower.
**Explainability:** SHAP (LinearExplainer for Ridge, TreeExplainer for the Random Forest), mean |SHAP|
per feature in target units, stored in `model_explanations` and shown on the dashboard.

Test-run results (validation 45 days to Nov 2026, Open-Meteo data, skill = RMSE ÷ naive RMSE; final
numbers from the live system are in REPORT_RESULTS.md):

| Metric | Best model | Skill vs naive | Notes |
|---|---|---|---|
| AQI | Ridge | 0.86 | LSTM 0.90, RF 0.96, SARIMAX 1.03 |
| Temperature | Ridge | 0.91 | |
| Precipitation | Ridge | 0.74 | |
| Humidity | Random Forest | 0.88 | |
| UV index | **Naive** | 1.00 | UV repeats almost exactly day to day (lag-24 autocorrelation 0.98); every model was worse |
| Wind speed | Random Forest | 0.96 | |
| Rain (probability) | Random Forest | 0.77 | AUC 0.96 (naive 0.62) |
| Wind direction | Random Forest | circular MAE 28.8° | naive 30.0° |

## 5. Agent layer

One LangGraph `StateGraph` (`agents/graph.py`) with nodes `load_state → forecast → alert → [report] → drift → persist`.
The conditional edge after `alert` runs the Weather Report Agent only when there is a new alert, no report
in the last 24 h, or at 06:00 local time. State that must survive between runs (alert keys, last report,
last retrain request, cached alert advice) is saved to `agent_run_state` next to the Forecast Ledger.

- **Forecast Agent:** loads the champion bundle, applies it at the last 24 origins → one 24h-ahead
  forecast for each of the next 24 hours, for all metrics, written to `forecast_ledger`.
- **Alert Agent:** fixed rules for all six metrics (EPA AQI bands, temperature and NOAA heat index, hourly
  and 24h rain, rain probability, UV categories, Beaufort wind, humidity extremes). Messages for the general
  public, sensitive groups and outdoor workers = deterministic header with the numbers + LLM-written advice
  (template fallback). Advice is cached until the hazard set changes, to save LLM quota.
- **Weather Report Agent:** news-style headline and body from a JSON summary; template fallback.
- **Drift Agent:** data drift = PSI of the last 7 days vs the same-month training distribution with a
  calibrated per-feature threshold (95th percentile of historical weekly PSI, at least 0.3) plus a KS test;
  model drift = recent RMSE (ledger vs observations, last 72 h) / validation RMSE > 1.5. Retrain if ≥ 30% of
  features drift or ≥ 2 metrics show model drift, with a 20 h cooldown. Actions: drift log, GitHub warning
  + optional webhook, `retrain=true` → the training workflow runs.
- **LLM:** Groq `openai/gpt-oss-120b` → retry → `openai/gpt-oss-20b` → `qwen/qwen3.8-27b` (different vendor) →
  template. JSON output is validated. Every attempt is logged in `agent_call_log`; failures also in `agent_failure_log`.

## 6. Issues encountered and fixes

| Issue | Fix |
|---|---|
| OpenWeather (1-5) and AQICN (0-500) AQI scales are incompatible | Compute EPA AQI from concentrations; keep AQICN as cross-check |
| No free historical weather on OpenWeather | Open-Meteo for weather; verified identical historical vs live values |
| SARIMAX without a seasonal part collapsed to the average daily curve at 24 h ahead (AQI RMSE 37.4 vs naive 24.7) | Added seasonal (1,0,1,24) terms: AQI RMSE 25.5, temperature 2.81 → 1.41, humidity 29.6 → 18.2 |
| statsmodels gives forecasts from one origin at a time (too slow for 1,000+ validation origins) | Vectorised 24-step forecasts from the Kalman filtered states; unit-tested against `.forecast()` |
| Fixed PSI threshold (0.3) flagged 8 of 13 features in an ordinary week | Same-month reference + per-feature threshold calibrated on historical weeks |
| Changing the SARIMAX order broke loading an older saved model | Each model stores its own configuration |
| GitHub cron runs can be late or skipped | Every hourly run re-fetches 8 days and upserts (self-healing) |
| Groq retired the Llama models the code was first written for (`model ... does not exist`, 2026-11-30) | Switched to the models the account lists (`gpt-oss-120b`, `gpt-oss-20b`, `qwen3.8-27b`); model names are settings/secrets, so a future retirement needs no code change |
| AQICN live coverage in the region is thin (2026-11-30 check): only Delhi had a fresh station within 50 km; Lahore, Islamabad, Dhaka, Kathmandu and Colombo resolved to Indian stations 50-290 km away, Mumbai's was 5 h old | Same distance/freshness guard for every city; AQI always comes from OpenWeather concentrations, so coverage gaps don't affect forecasts |
| AQICN's only Karachi station (US Consulate) has not reported since March 2025; the city feed returns that stale value and the nearest-station lookup returns Ahmedabad (~700 km) | Readings are accepted only within 50 km and 3 h; otherwise logged as a source error. The design already used OpenWeather as the AQI source, so forecasts are unaffected |
| Free-tier risk (Hopsworks credits, Groq daily limits) during submission | Mirror store in the repo's `store` branch, batched Hopsworks sync, LLM advice cache, 3-level LLM fallback |
| A Hopsworks materialization execution stayed in SUBMITTED for 11 h (2026-11-30) and blocked every later write to `weather_targets` (Hopsworks starts one execution per job at a time) | Before each insert the store stops any execution stuck for more than 1 h and logs it (`HopsworksBackend._unstick`) |
| A network drop during training (2026-12-01) left Delhi's model in the mirror only and lost the `model_metrics` write to Hopsworks; nothing retried it | Failed direct writes are queued in the sync state and re-sent by the next 6-hourly sync; mirror-only models are uploaded by `repair_registry()` with their original `promoted_at`. Delhi was repaired this way (registry v1). Covered by a test |
| Report Agent: 7 of 14 Groq calls failed with "max completion tokens reached before generating a valid document" (2026-12-11). gpt-oss is a reasoning model, and its hidden reasoning tokens count against `max_tokens` | `reasoning_effort=low` for gpt-oss (`none` for qwen3). The same prompts then succeeded 8/8 on the primary model in 1.3-2.2 s. The fallback chain had covered every failure, so no report was lost |
| Kathmandu PM2.5: OpenWeather 307 vs Open-Meteo (CAMS) 131 µg/m³ for the same hour (2026-12-11). No ground station within 50 km can settle it | We keep OpenWeather for training and serving (consistency matters more than either source's absolute level). 307 is within OpenWeather's own Dec/Jan history for Kathmandu (p90 = 345). Listed as a limitation |
| Free-tier CPU quota (2026-12-11): the sync started ~11 materialization jobs at once, and the 7 agent-table jobs failed with "exceeded quota: requests.cpu=6". Data tables went first and succeeded | The sync now uploads every table without starting jobs, then runs the jobs at most 2 at a time (`HOPSWORKS_MAX_PARALLEL_JOBS`). A feature group's first insert (which Hopsworks always materializes) is made blocking. After the fix all 13 tables materialized, and the 7 new ones ran 2 min apart with no quota errors |
| First live run (2026-12-11) flagged data drift in 7 of 8 cities | Checked rather than ignored: the history API already showed Karachi's dew point swing from 19 °C to 4 °C in late November, and there is no step where the history and live APIs meet. This is genuine unseasonal weather. The 20 h cooldown caps retraining |
| First cloud bootstrap (2026-12-18): Open-Meteo's history API timed out for 4 of 8 cities. The backfill continued with pollution data only, overwrote those cities' stored weather with blanks, and training failed for them while the workflow still showed green | Fetched data is now merged over stored data, so a blank never replaces a known value; a city without weather data is not written; history requests get 120 s and 5 attempts; a partial failure turns the backfill or training run red. The 4 cities were then backfilled again. Covered by tests |
| HTTP errors quote the full request URL, including the API key, and the mirror branch is public | `config.redact` removes secrets when the error is raised and again before any text is stored. Covered by tests; no key was ever published |
| Hopsworks rejected `raw_current` (2026-12-18): its first insert had no AQICN columns, and mixed-city batches had NaN in a text column. The run was green; only the log showed it | Late columns are appended to the feature group, every batch is type-cleaned right before the insert, a failed sync waits 2 h before retrying, and an incomplete sync shows a warning on the run |
| Two materialization jobs failed with an internal HUDI metadata error (2026-12-18) and succeeded unchanged when rerun | The sync runs a failed job once more, alone; jobs resume from the last committed offset, so no rows are lost or duplicated |
| GitHub's cron started no run in the first hours of the new repo (2026-12-18) | Independent hourly check (a scheduled cloud task) starts the pipeline only if it has not run in the last 50 minutes |
| OpenWeather's pollution history began answering 502/504 for hours older than about 3 days (from 2026-12-18 ~21:50 UTC). The 8-day request then failed in every run: AQI fell back to Open-Meteo for new hours, and runs took 15-18 min instead of 5-6. Runs stayed green because the fallback worked; found on 2026-12-21 | The live run asks for the last 3 days in one-day requests, newest first, and keeps whatever arrives; older hours are already in the store. Covered by tests |
| Hopsworks froze the project on 2026-12-23 when the free credits were used up. Login, reads and the registry still work, but every materialization job is refused ("exceeded quota: frozen"); the last complete sync is 2026-12-21 14:09 UTC | Nothing stopped: the dashboard and training already read the mirror when Hopsworks is behind. After a sync where every table fails, the next attempt waits 24 h instead of 2 h, and syncing resumes by itself if the credits come back. Covered by a test |
| A short network error on 2026-12-29 23:52 UTC made the run's download of the `store` branch fail. The script treated that as a first run, started empty, and force-pushed one hour of data over the whole history. Training then found 0 training rows and failed from 2026-12-30; GitHub emailed the failures | The previous snapshot was still on GitHub by commit id; it was merged with everything written since (newer rows win), with no missing hours for any city. The script now asks GitHub whether the branch exists, stops the run if the download fails, and refuses to push a snapshot with under 90% of the files it restored. Tested against a local repository |
| TODO (you): add problems you hit while running it live (with dates) | |

## 7. Agent performance

Measured on the live system, see [REPORT_RESULTS.md § 3](REPORT_RESULTS.md):

- **Alert quality:** precision/recall of hourly "above advisory threshold" forecasts vs what was observed,
  plus counts of alerts by metric and severity. TODO (you): 2-3 sentences interpreting the table
  (e.g. are AQI advisories over- or under-issued?).
- **Drift detection:** number of checks, drift events, retrain requests and their outcome (was the
  retrained model promoted?). TODO (you): interpret.
- **LLM call failures:** calls by agent and status, failure reasons, median latency. Every failure was
  covered by the fallback chain, so no alert or report was ever missing. TODO (you): interpret.
- **Live forecast accuracy:** RMSE of ledger forecasts vs observations, compared with the validation RMSE.

## 8. Limitations and next steps

- Numerical weather prediction forecasts (e.g. Open-Meteo's own forecast for *t*+24) would be the strongest
  feature; we excluded them to keep the task a pure learning problem and because historical "as-issued"
  forecasts are not available for free.
- Point forecasts only; quantile models would give uncertainty bands for alerts.
- Hourly instead of official 24h-average EPA AQI.
- Rain amount: a two-part (hurdle) model would suit the zero-heavy distribution better.
