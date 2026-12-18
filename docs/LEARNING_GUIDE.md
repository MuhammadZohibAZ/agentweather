# Learning guide: how AgentWeather works, and why

Read this top to bottom once, with the code open next to it. Each section says **what** a part does,
**why** it is done that way, and **which file** to open. At the end there are questions an evaluator
may ask, with short answers.

---

## 0. The big picture in one paragraph

Every hour a GitHub Actions robot wakes up, downloads the latest weather and pollution data for Karachi,
cleans it and turns it into ~110 numeric **features**, and stores them. Then a **LangGraph** graph of four
agents runs: the **Forecast Agent** uses the best trained model to predict the next 24 hours, the **Alert
Agent** checks the forecast against fixed safety rules and writes warnings for three audiences, the
**Weather Report Agent** writes a newspaper-style report (using a free LLM from Groq), and the **Drift
Agent** checks whether the world has changed enough that the model needs retraining. Once a day (and
whenever the Drift Agent asks) a **training pipeline** trains five kinds of models, keeps the best one
per metric, and saves it to a **model registry**. A **Streamlit** website shows everything.

---

## 1. The tools, one by one

| Tool | What it is | What we use it for | Where |
|---|---|---|---|
| **Python** | Programming language | Everything | `src/agentweather/` |
| **pandas / NumPy** | Tables and arrays of numbers | All data handling | everywhere |
| **REST APIs** (OpenWeather, AQICN, Open-Meteo) | Websites that return data as JSON when you call a URL | Raw data | `sources/` |
| **Hopsworks Feature Store** | A database built for ML features: tables (*feature groups*) with a primary key and an *event time*, so you can ask "what did we know at time t?" | Store features, targets, forecasts and all logs | `store.py` |
| **Hopsworks Model Registry** | Versioned storage for trained models plus their metrics | Keep every promoted model; load the best | `store.py` |
| **scikit-learn** | Classic ML library | Ridge, Random Forest, logistic regression, scaling, metrics | `models/classical.py` |
| **statsmodels (SARIMAX)** | Classical time-series statistics | The statistical model family | `models/sarimax.py` |
| **PyTorch** | Deep-learning library | The LSTM | `models/lstm.py` |
| **SHAP** | Explains predictions: how much each feature pushed a prediction up or down | Model explanations on the dashboard | `explain.py` |
| **LangGraph** | Library for building agent workflows as a graph of steps (nodes) that share a state | The 4-agent layer | `agents/graph.py` |
| **Groq** | Very fast LLM API with a free tier, OpenAI-compatible | Writes alert advice and the weather report | `llm.py` |
| **GitHub Actions** | Free cloud computers that run your scripts on a schedule | Hourly pipeline, daily training, retrain on drift | `.github/workflows/` |
| **Streamlit** | Turns a Python script into a website | Dashboard | `dashboard/app.py` |
| **pytest** | Testing framework | 12 automatic checks | `tests/` |

---

## 2. Data: sources, fusion, imputation  (`sources/`, `features.py`)

**Sources and why each one is there**

- **Open-Meteo**: weather, UV, and also air quality. Free, no key, and has *the same data historically
  and live*. That gives **train/serve consistency**: the model is trained on the same kind of numbers it
  sees in production. (We checked: for overlapping hours the historical and live APIs return identical
  values.)
- **OpenWeather**: hourly pollutant concentrations (PM2.5, PM10, O3, NO2, SO2, CO), with free history back
  to 2020. Primary source for pollutants and therefore for AQI. Also current weather (stored as a cross-check).
- **AQICN**: live AQI from real ground stations. No free history, so it is a cross-check and a fallback.

**Fusion = combining sources into one row per hour.** The brief lets us average, use priority, or keep
both. We use **source priority** (`WEATHER_PRIORITY`, `POLLUTANT_PRIORITY`): the first source that has a
value wins, and lower-priority sources fill its gaps. Why not average? The sources measure different
things (a model grid cell vs a station), and averaging would change meaning whenever one source drops out.

**AQI trap.** OpenWeather's "aqi" is a 1-5 scale; AQICN uses the US EPA 0-500 scale. You can't average
those. We compute the EPA AQI ourselves from concentrations (`aqi.py`): convert units, find the breakpoint
band, interpolate linearly, then take the maximum over pollutants.

**Imputation (filling missing values)** (`features.impute`), in order:
1. Fill from the secondary source for the same hour (during fusion).
2. Forward-fill up to 3 hours (weather barely changes in 3 hours).
3. Longer gaps up to 48h: copy the same hour from the previous day (the daily cycle is the strongest pattern).
4. Anything left: column median.

It is **causal**: it only looks backwards, so no future information leaks in (a test checks this).
And targets are **not** created from step 3/4 values, because those are guesses, not observations.

---

## 3. Features and targets  (`features.py`)

- **Time features**: hour, day of week, month, day of year, plus **sine/cosine** versions. Why sine/cosine?
  Hour 23 and hour 0 are neighbours, but as plain numbers they are 23 apart. On a circle they are close.
- **Lags**: value 1h, 3h and 24h ago. **Rate of change**: difference over 1h and 3h. **Rolling stats**: mean
  over 6h and 24h, std over 24h. Every window **ends at time t**, so a feature never sees the future.
- **Wind direction is circular** (359° ≈ 1°). We predict the wind as two components **u** (east-west)
  and **v** (north-south) and convert back with `atan2`. Speed is predicted separately.
- **Targets**: for the row at time *t*, the target is the observation at *t + 24h* (a `shift(-24)`). The
  newest 24 rows have no target yet; they are only used for forecasting.
- **Rain** is mostly zero (~2-3% of hours in Karachi), so besides mm we predict **rain yes/no** as a
  probability with classifiers.

---

## 4. Models  (`models/`, `training_pipeline.py`)

**The naive baseline.** "Tomorrow at this hour = today at this hour." It is hard to beat. Temperature
and UV are ~0.97 correlated with the same hour yesterday. If a model can't beat this, it is useless.

| Family | Model | Idea |
|---|---|---|
| Classical ML | **Ridge** | Linear regression with an L2 penalty that keeps weights small (stable with 100+ correlated features). |
| Classical ML | **Random Forest** | Many decision trees on random subsets, averaged. Captures non-linear effects. |
| Statistical | **SARIMAX(2,0,1)(1,0,1,24)** | AR = depends on recent values, MA = on recent errors, the seasonal part at lag 24 = depends on the same hour yesterday, X = extra inputs (sine/cosine daily terms). |
| Deep learning | **LSTM** | A recurrent neural network that reads the last 24 hours as a sequence and remembers patterns. |

**Time-based split.** Never shuffle time series: shuffling lets the model train on Wednesday and be
tested on Tuesday. We train on everything up to 45 days ago and validate on the last 45 days, with a
**24-hour purge gap** between them (a training row's target lies 24h in the future, so it would
otherwise overlap the validation period).

**Metrics.** RMSE (punishes big errors), MAE (average error, same units), R² (share of variance explained;
1 = perfect, 0 = as good as predicting the mean). We also report **skill = RMSE ÷ naive RMSE** (below 1
beats the baseline) and, for wind direction, the circular error in degrees.

**Best model per metric.** The bundle uses whichever model had the lowest validation RMSE *for each
metric*. In our local test run (Open-Meteo data only): Ridge for AQI (skill 0.86), temperature and
precipitation; Random Forest for humidity, wind and rain (AUC 0.96); and **naive for UV**, because UV is
almost the same every day and no model beat yesterday. Reporting that honestly is a strength.

**Champion vs challenger.** The newly trained bundle (challenger) and the current registry model
(champion) are both scored on *today's* validation window. The challenger is registered only if it is
better. (Comparing last week's score with this week's would be comparing different exams.)

**SARIMAX speed trick.** statsmodels forecasts from one starting point at a time; we need a 24h-ahead
forecast from ~1,000 starting points. Because SARIMAX is a linear state-space model, the forecast is
`Z · T²⁴ · state(t)` plus known terms, so we compute all of them at once from the Kalman filter states.
A test proves it gives the same number as statsmodels.

**SHAP.** For each prediction, SHAP splits "prediction minus average prediction" into a contribution
per feature. Mean |SHAP| per feature = how much that feature matters, in the target's units (e.g.
"pm2_5 moves the AQI forecast by 9 points on average").

---

## 5. The agent layer  (`agents/`)

**What is LangGraph?** You define a **state** (a dictionary, `agents/state.py`), **nodes** (Python
functions that read the state and return updates), and **edges** (which node runs next, possibly
decided by a function: a *conditional edge*). `graph.invoke(initial_state)` runs it.

```
START → load_state → forecast → alert ─(new alert / daily / >24h since last)→ report → drift → persist → END
                                       └────────────── otherwise ─────────────────────↗
```

- **Shared state between runs**: at the end `persist` saves what must be remembered (alert keys, last
  report time, last retrain request, cached advice) to `agent_run_state`; the next run's `load_state`
  reads it back. That is how the Report Agent knows an alert is *new*.
- **Forecast Agent**: applies the model at each of the last 24 hours → one 24h-ahead forecast for every
  hour of the next day; writes them to the **Forecast Ledger**.
- **Alert Agent**: **fixed rules decide** whether there is a hazard (EPA AQI bands, NOAA heat index, UV
  index scale, rain intensity, Beaufort wind). The LLM only **words the advice** for the general public,
  sensitive groups and outdoor workers. Numbers in the message come from code, so the LLM can't make up
  figures.
- **Weather Report Agent**: an LLM writes a headline and a ~150-word report from a JSON summary.
- **Drift Agent**:
  - *Data drift*: **PSI** (Population Stability Index) compares the distribution of the last 7 days
    with the same calendar month in the training data. Weather is autocorrelated, so a single week is
    always narrow. We therefore **calibrated** the threshold per feature as the 95th percentile of PSI
    over all historical weeks ("more unusual than 95% of normal weeks").
  - *Model drift*: RMSE of recent forecasts (from the ledger) vs the validation RMSE. Ratio > 1.5 on 2+
    metrics → drift.
  - On drift: log it, alert the team (GitHub warning + optional webhook), and set `retrain=true`, which
    makes the hourly workflow start the training workflow. A 20h cooldown prevents retrain loops.

**LLM fallbacks** (`llm.py`): primary model → retry → smaller fallback model → template. Every attempt
is logged (prompt, response, latency, status); failures also go to `agent_failure_log`. The JSON answer
is validated, and an invalid answer counts as a failure.

---

## 6. Automation and storage  (`.github/workflows/`, `store.py`)

- `hourly.yml`: every hour at :07 → feature pipeline + agents → (if drift) calls `train.yml`.
- `train.yml`: daily at 00:40 UTC, on demand, or called on drift.
- `bootstrap.yml`: run once: backfill + first model.
- `tests.yml`: runs pytest on every push.
- **Concurrency group** `agentweather-store`: two jobs never write the store at the same time.
- **Secrets** are stored in GitHub, never in the code. Locally they come from `.env` (git-ignored).

**Mirror store.** Each write goes to parquet files in `data/store` (month-partitioned), which the
workflows save to and restore from the repo's `store` branch. Hopsworks receives the data directly
(backfill, training) or in batches every 6 hours (hourly data). If Hopsworks fails, nothing stops.

---

## 6b. Multiple cities  (`config.py`, `store.py`, `run_hourly.py`)

- `CITY_REGISTRY` lists 8 cities (name, coordinates, time zone, country); `config.use_city(name)` makes one active.
- **Same code for every city**: the hourly run loops over the cities. Fetch → features → the 4-agent graph run once per city.
- **One model bundle per city** (`agentweather_forecaster_<city>` in the registry). Delhi's smog and Colombo's sea air
  behave differently, and per-city champion/challenger means one city's retrain can't make another city worse.
- **Shared tables, `city` column**: every feature group has a `city` column; reads return only the active city.
  So adding a city adds rows, not Hopsworks jobs (one job per *table* per sync, whatever the number of cities).
- **Isolation**: a failing city is logged and skipped; the others continue. Drift retrains only the drifting cities.
- **Local time per city**: features (hour of day), the 06:00 report and alert times use each city's time zone.

## 7. Questions you may be asked

1. **Why is the naive baseline so strong?** Strong daily autocorrelation (temperature/UV ~0.97 at lag 24h).
2. **Why not a random train/test split?** Leakage: neighbouring hours are almost identical, so random
   splits give fake-good scores. Time split + 24h purge gap.
3. **How do you avoid data leakage?** Causal imputation, windows ending at t, targets from the future
   only as labels, purge gap, scaler fitted on training data only.
4. **Why predict u/v for wind?** Direction is circular. Averaging or regressing on degrees breaks at 0/360.
5. **Why is rain a classifier?** 97% zeros; regression would just predict ~0. A probability is more useful.
6. **What is PSI?** Σ (live% − ref%) × ln(live% / ref%) over bins; 0 = identical distributions.
7. **Why calibrate the PSI threshold?** One autocorrelated week is narrower than a month; a fixed 0.25
   flagged 8 of 13 features in a normal week. Calibrated = alarm only when it's unusual for a week.
8. **What if the LLM is down?** Fallback model, then templates; logged; the alert decisions don't depend on the LLM.
9. **Why fixed rules for alerts, not the LLM?** Safety decisions must be deterministic, auditable and testable.
10. **How do you decide to replace the model?** Champion and challenger scored on the same latest window.
11. **What does SHAP say?** (Check the Models & SHAP tab for your live run; this is from the test run.)
    AQI: dew point (moist sea air vs dry continental air), ozone, the 6h mean of PM2.5 and the AQI 24h ago
    (Ridge), and season (`doy_cos`) for the Random Forest. Temperature: the current value and the 1h/3h
    lags, plus season. So the models learn persistence + season + air-mass type, which makes physical sense.
12. **Why one model per city instead of one global model?** Cities have different climates and pollution sources;
    per-city models are simpler to validate, explain (per-city SHAP) and replace independently. A global model with a
    city feature could share learning between similar cities; that's a possible next step.
13. **Does more cities cost more?** API calls scale with cities (8 × 48 OpenWeather calls/day = ~390 of 1,000);
    Hopsworks jobs don't (shared tables); training time grows (~3-5 min per city, daily, free on public repos).
14. **What would you improve?** Use NWP forecasts as features (a professional forecast for tomorrow is
    the strongest predictor); quantile forecasts with uncertainty bands; a hurdle model for rain amount;
    an EPA NowCast AQI.
