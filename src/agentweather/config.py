"""Central configuration. Every tunable number lives here so the report can point at one file.

Values can be overridden with environment variables (see .env.example).
"""
from __future__ import annotations

import os
from pathlib import Path

try:  # load .env when running locally; on GitHub Actions secrets arrive as env vars
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


# ----------------------------------------------------------------------------- cities
# Every city goes through the SAME pipeline, one after another. `use_city()` switches the active
# city; the code reads config.CITY / LAT / LON / LOCAL_TZ / MODEL_NAME at call time.
CITY_REGISTRY = {  # name: (lat, lon, timezone, country)
    "Karachi": (24.8607, 67.0011, "Asia/Karachi", "Pakistan"),
    "Lahore": (31.5204, 74.3587, "Asia/Karachi", "Pakistan"),
    "Islamabad": (33.6844, 73.0479, "Asia/Karachi", "Pakistan"),
    "Delhi": (28.6139, 77.2090, "Asia/Kolkata", "India"),
    "Mumbai": (19.0760, 72.8777, "Asia/Kolkata", "India"),
    "Dhaka": (23.8103, 90.4125, "Asia/Dhaka", "Bangladesh"),
    "Kathmandu": (27.7172, 85.3240, "Asia/Kathmandu", "Nepal"),
    "Colombo": (6.9271, 79.8612, "Asia/Colombo", "Sri Lanka"),
}
PRIMARY_CITY = "Karachi"
# Comma-separated list in the CITIES env var / secret limits which cities run (default: all above).
# Free-tier budget per city/day: ~48 OpenWeather calls (limit 1,000/day for all cities together).
CITIES = [c.strip() for c in _env("CITIES", ",".join(CITY_REGISTRY)).split(",") if c.strip() in CITY_REGISTRY]


def slug(city: str) -> str:
    return city.lower().replace(" ", "_")


def use_city(city: str) -> None:
    """Make `city` the active city for everything that runs next."""
    global CITY, LAT, LON, LOCAL_TZ, COUNTRY, MODEL_NAME
    LAT, LON, LOCAL_TZ, COUNTRY = CITY_REGISTRY[city]
    CITY = city
    MODEL_NAME = f"agentweather_forecaster_{slug(city)}"  # one registry model per city


CITY = LAT = LON = LOCAL_TZ = COUNTRY = MODEL_NAME = None  # set by use_city() below
# AQICN station readings are only accepted if the station is close enough and the reading is fresh
AQICN_MAX_DISTANCE_KM = 50
AQICN_MAX_AGE_H = 3

# ----------------------------------------------------------------------------- keys
OPENWEATHER_API_KEY = _env("OPENWEATHER_API_KEY")
AQICN_API_TOKEN = _env("AQICN_API_TOKEN")
GROQ_API_KEY = _env("GROQ_API_KEY")
# Checked against the Groq model list on 2026-11-30 (Llama models are no longer offered)
GROQ_MODEL = _env("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODEL = _env("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")
GROQ_SECOND_FALLBACK_MODEL = _env("GROQ_SECOND_FALLBACK_MODEL", "qwen/qwen3.8-27b")
HOPSWORKS_API_KEY = _env("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT = _env("HOPSWORKS_PROJECT")
# Your Hopsworks cluster, shown in the UI connection snippet (e.g. eu-west.cloud.hopsworks.ai)
HOPSWORKS_HOST = _env("HOPSWORKS_HOST", "eu-west.cloud.hopsworks.ai")
# Hourly data is synced to Hopsworks in batches every N hours (each insert costs a materialization
# job, so batching keeps us far inside free-tier/credit limits). Backfill and training write directly.
# Each insert starts a ~2 min materialization job (measured 2026-11-30), so sync every 6 hours.
HOPSWORKS_MAX_PARALLEL_JOBS = int(_env("HOPSWORKS_MAX_PARALLEL_JOBS", "2"))  # free tier: 6 CPUs for all jobs
HOPSWORKS_SYNC_EVERY_H = int(_env("HOPSWORKS_SYNC_EVERY_H", "6"))
HOPSWORKS_RETRY_AFTER_H = 2  # wait this long after a partly failed sync
HOPSWORKS_ALL_FAILED_RETRY_H = 24  # every table failed (e.g. project frozen when free credits ran out, 2026-12-23)
TEAM_WEBHOOK_URL = _env("TEAM_WEBHOOK_URL")

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(_env("AGENTWEATHER_DATA_DIR", str(ROOT / "data")))
LOCAL_STORE_DIR = DATA_DIR / "store"
ARTIFACT_DIR = ROOT / "artifacts"

# ----------------------------------------------------------------------------- data
BACKFILL_START = _env("BACKFILL_START", "2024-01-01")
HOURLY_WINDOW_DAYS = 8          # live run re-fetches this much history (self-heals missed runs)
POLLUTION_WINDOW_DAYS = 3       # OpenWeather history fails for older hours since 2026-12-18; the store keeps them
HORIZON_H = 24                  # forecast horizon in hours
FFILL_LIMIT_H = 3               # imputation step 1: carry forward at most 3 hours
SEASONAL_FILL_LIMIT_H = 48      # imputation step 2: copy same hour of previous day(s)
RAIN_THRESHOLD_MM = 0.1         # an hour with >= 0.1 mm counts as "rain" for the classifier

# The six brief metrics map to these model targets (wind = speed + u/v vector components)
REGRESSION_TARGETS = [
    "aqi",
    "temperature",
    "precipitation",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_u",
    "wind_v",
]
CLASSIFICATION_TARGETS = ["rain"]
ALL_TARGETS = REGRESSION_TARGETS + CLASSIFICATION_TARGETS

# ----------------------------------------------------------------------------- training
VALIDATION_DAYS = 45            # newest 45 days = validation set
PURGE_GAP_H = 24                # gap between train and validation (targets look 24h ahead)
SARIMAX_TRAIN_DAYS = 45         # SARIMAX is fitted on the most recent 45 days of the train set
LSTM_SEQ_LEN = 24
LSTM_EPOCHS = int(_env("LSTM_EPOCHS", "25"))
RANDOM_SEED = 42

# ----------------------------------------------------------------------------- drift
PSI_THRESHOLD = 0.30            # PSI > 0.3 on a feature = significant data drift
DATA_DRIFT_FEATURE_SHARE = 0.30 # retrain if >= 30% of monitored features drift
MODEL_DRIFT_RATIO = 1.5         # retrain if live RMSE > 1.5x validation RMSE ...
MODEL_DRIFT_MIN_METRICS = 2     # ... on at least two metrics
MODEL_DRIFT_WINDOW_H = 72       # compare forecasts whose target time is in the last 72 hours
MODEL_DRIFT_MIN_PAIRS = 24
RETRAIN_COOLDOWN_H = 20         # do not request more than ~one drift retrain per day
DRIFT_MONITORED_FEATURES = [
    "aqi", "temperature", "humidity", "precipitation", "uv_index", "wind_speed",
    "pm2_5", "pm10", "pressure", "dew_point", "cloud_cover", "wind_u", "wind_v",
]

# ----------------------------------------------------------------------------- agents
REPORT_HOUR_LOCAL = 6           # daily report at 06:00 local time in each city

use_city(_env("CITY_NAME", PRIMARY_CITY))


def redact(text: str) -> str:
    """Remove secrets from text. The mirror branch and Actions logs are public, and HTTP errors quote the
    full request URL (OpenWeather/AQICN keys are query parameters) or the Groq organisation id."""
    import re

    for secret in (OPENWEATHER_API_KEY, AQICN_API_TOKEN, GROQ_API_KEY, HOPSWORKS_API_KEY, _env("TEAM_WEBHOOK_URL")):
        if secret and len(secret) > 7:
            text = text.replace(secret, "***")
    text = re.sub(r"(?i)\b(appid|token|api_key)=[^&\s'\"]+", r"\1=***", text)
    return re.sub(r"\borg_[A-Za-z0-9]{10,}", "org_***", text)
