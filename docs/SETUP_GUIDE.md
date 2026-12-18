# Setup guide: from zero to a live, submitted project

Follow the steps in order. Total time: about 1.5 hours, most of it waiting for installs and the first training run.
**Everything here is free.** No step asks for a credit card. If any site asks for one, stop and check you picked the free plan.

---

## Step 1: Create the accounts and get the keys (30 min)

Keep a private note (NOT in the repo) with each key as you get it.

| # | Service | What to do | Key name |
|---|---|---|---|
| 1 | **GitHub** | Sign up at github.com if you don't have an account. | — |
| 2 | **OpenWeather** | Sign up at openweathermap.org → profile menu → *My API keys* → copy the default key. **It can take up to 2 hours to activate**, so do this first. The free plan is enough (we use ~50 of the 1,000 free calls per day). | `OPENWEATHER_API_KEY` |
| 3 | **AQICN** | Go to aqicn.org/data-platform/token, enter your email, confirm, copy the token. | `AQICN_API_TOKEN` |
| 4 | **Groq** | Sign up at console.groq.com → *API Keys* → *Create API Key*. | `GROQ_API_KEY` |
| 5 | **Hopsworks** | Sign up at app.hopsworks.ai (free/serverless plan). A project is created for you; note its name. Then account menu → *Settings* → *API keys* → *New API key* → tick all scopes → copy. | `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT` |

> If Hopsworks only offers a paid plan or asks for a card when you sign up, skip it for now and tell your
> mentor. The project still runs completely without it (see "Free-tier safety" below), but the brief names
> Hopsworks, so try to get it.

## Step 2: Put the code on GitHub (10 min)

1. On github.com click **New repository** → name it `agentweather` → **Public** (public = unlimited free
   GitHub Actions minutes, and the evaluators must be able to see it) → do NOT add a README → *Create*.
2. In Terminal, inside this project folder:
   ```bash
   git add .
   git commit -m "AgentWeather: initial version"
   git branch -M main
   git remote add origin https://github.com/<your-username>/agentweather.git
   git push -u origin main
   ```
   If git asks for a password, use a GitHub **Personal access token** (GitHub → Settings → Developer settings →
   Personal access tokens → Tokens (classic) → tick `repo` and `workflow`).

## Step 3: Add the secrets to GitHub (5 min)

Repo → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**. Add each one:

`OPENWEATHER_API_KEY`, `AQICN_API_TOKEN`, `GROQ_API_KEY`, `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`,
`HOPSWORKS_HOST` (the `host=` value from the Hopsworks connection snippet, e.g. `eu-west.cloud.hopsworks.ai`)

Optional secret `CITIES` (e.g. `Karachi,Lahore,Delhi`) limits which cities run. Leave it out to run all 8.
Each city costs ~48 OpenWeather calls/day (free limit 1,000/day), so don't go above ~15 cities.

Then: repo → **Settings** → **Actions** → **General** → *Workflow permissions* → select
**Read and write permissions** → *Save*. (The workflows push the data mirror to the `store` branch.)

## Step 4: Bootstrap: backfill + first models (about 1.5-2.5 hours for 8 cities, runs in the cloud)

Repo → **Actions** tab → if asked, click *I understand my workflows, go ahead and enable them* →
**bootstrap-backfill-and-train** → **Run workflow** → keep start date `2024-01-01` → *Run*.

When it is green:
- the run summary shows the model comparison table,
- a new branch `store` exists (the free data mirror),
- in Hopsworks: *Feature Store* → feature groups `weather_features`, `weather_targets`, `raw_observations`,
  and *Model Registry* → `agentweather_forecaster`.

If it is red, open the failed step and read the last 30 lines. See "Troubleshooting" below.

## Step 5: Start the hourly agents

Actions → **hourly-pipeline** → **Run workflow** once by hand to check it works (about 4 min).
After that it runs by itself every hour at :07 for all cities, and training runs every day at 05:40 Karachi time
(one model bundle per city, ~3-5 min each).

Check after the first run: Actions run log ends with a line like
`[run] run_... | hazards=1 report=yes llm_calls=1 failures=0 retrain=False store=hopsworks+mirror`.

## Step 6: Check it from your laptop (optional)

```bash
source .venv/bin/activate
cp .env.example .env     # paste your keys into .env (never commit it, .gitignore already excludes it)
pytest -q                # 16 tests should pass
```

## Step 7: Deploy the dashboard (10 min)

1. Go to **share.streamlit.io** → sign in with GitHub → **Create app** → *Deploy a public app from GitHub*.
2. Repository `your-username/agentweather`, branch `main`, main file path **`dashboard/app.py`**.
3. **Advanced settings** → Python version **3.11**. Secrets are optional (the app reads this repo's public
   mirror by default); paste these only to enable the direct Hopsworks source:
   ```toml
   STORE_URL = "https://raw.githubusercontent.com/MuhammadZohibAZ/agentweather/store"
   HOPSWORKS_API_KEY = "..."
   HOPSWORKS_PROJECT = "..."
   HOPSWORKS_HOST = "eu-west.cloud.hopsworks.ai"
   ```
4. *Deploy*. Copy the app URL (`https://....streamlit.app`) into the table at the top of `README.md`, commit and push.
5. Open the URL in a private/incognito window to confirm it is **public**.

## Step 8: Let it run, then finish the report (last week before Jan 11)

The longer it runs, the better your report: model-drift checks need 24h+ of forecasts, and alert-quality
numbers need days. Aim for at least 7 days of hourly runs before the deadline.

1. Pull the latest numbers into the report:
   ```bash
   STORE_URL=https://raw.githubusercontent.com/<you>/agentweather/store python scripts/build_report.py
   ```
   This writes `docs/REPORT_RESULTS.md` and `docs/figures/`.
2. Read `docs/REPORT.md` and fill the parts marked **TODO (you)**: your own observations, issues you hit.
3. Commit and push.

---

## Submission checklist (do this on Jan 9-10, not Jan 11)

- [ ] Repo is **public** and opens in an incognito window
- [ ] README has the **live dashboard URL**, and the dashboard opens in incognito
- [ ] Actions tab: `hourly-pipeline` has green runs from the last hours, `training-pipeline` from the last day
- [ ] Dashboard tabs all show data: Forecast, Weather report, Agent activity, Drift, Models & SHAP, EDA
- [ ] `docs/REPORT.md` has no TODO left and `docs/REPORT_RESULTS.md` is freshly generated
- [ ] No keys anywhere in the repo: run `git grep -i "gsk_\|api_key *=" -- ':!*.example' ':!*.md'` and get nothing
- [ ] Submit **only the GitHub repo URL** via the "Open Submission Form" button

---

## Free-tier safety: what happens if a free limit is hit

The system was designed so that **no single free service running out can stop it**.

| If this runs out or goes down... | What happens automatically |
|---|---|
| **Hopsworks** (credits, quota, outage, expired key) | Every write also goes to the free mirror (`store` branch of your repo). Forecasts, agents, training and the dashboard keep working from the mirror. Hopsworks gets synced again when it is back. Hourly data is batch-synced to Hopsworks every 6 hours (`HOPSWORKS_SYNC_EVERY_H`) to use as few materialization jobs as possible. |
| **Groq** (rate limit, daily token cap, outage) | Retry → smaller fallback model → template text. Alert advice is cached and only regenerated when the hazards change, so we use roughly 5-15 LLM calls a day. Failures are logged and shown on the dashboard. |
| **OpenWeather** | Pollutants come from Open-Meteo instead (same units). Logged as a source error. |
| **AQICN** | Only a cross-check source; nothing depends on it. |
| **GitHub Actions** | Unlimited minutes for public repos. Each hourly run re-fetches 8 days of history, so a skipped or late run heals itself on the next one. |
| **Streamlit Cloud** | Free. Apps sleep after a period without visitors; the first visitor clicks "Yes, get this app back up" and it is back in ~30 seconds. Open your dashboard yourself every day or two near the deadline. |

**Keep the repo active:** GitHub disables scheduled workflows in repos with no activity for 60 days. The hourly
push to the `store` branch is activity, and the project is shorter than 60 days, but if you ever see
"scheduled workflow disabled", go to Actions → the workflow → *Enable workflow*.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `openweather ... 401` | Key not active yet (wait up to 2h) or secret pasted with a space. |
| `hopsworks login failed` | Wrong key or project name. Pipeline continues on the mirror; fix the secret and re-run. |
| `push failed` in *Save data mirror* | Step 3: set Workflow permissions to *Read and write*. |
| `No features/targets in the store` | Run the bootstrap workflow first (step 4). |
| Dashboard: "No data source available" | `STORE_URL` secret missing or the `store` branch doesn't exist yet (run step 4). |
| Groq `model_decommissioned` | Add repo secrets `GROQ_MODEL` / `GROQ_FALLBACK_MODEL` with current model names from console.groq.com/docs/models (the workflow already reads them). Templates cover you in the meantime. |
