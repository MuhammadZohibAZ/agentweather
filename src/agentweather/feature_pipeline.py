"""Feature pipeline: fetch -> fuse -> impute -> engineer -> store.

    python -m agentweather.feature_pipeline --backfill --start 2024-01-01   # historical backfill
    python -m agentweather.feature_pipeline                                 # hourly run
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta

import pandas as pd

from . import config, features
from .sources import aqicn, openmeteo, openweather
from .store import get_store, utcnow


def _safe(label: str, fn, *args):
    """A failing source must never kill the pipeline: log it and continue with the others."""
    try:
        df = fn(*args)
        print(f"[fetch] {label}: {len(df)} rows")
        return df, None
    except Exception as exc:
        print(f"[fetch] {label} FAILED: {exc}")
        return pd.DataFrame(), f"{label}: {exc}"


def _join(frames: list[pd.DataFrame]) -> pd.DataFrame:
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        raise RuntimeError("all data sources failed")
    out = frames[0]
    for f in frames[1:]:
        out = out.join(f, how="outer")
    return out


def _keep_known(fetched: pd.DataFrame, start, now: pd.Timestamp) -> pd.DataFrame:
    """New values win, but a value we already have is never replaced by a blank. Writes are upserts of
    whole rows, so without this an API outage would erase good history (seen live on 2026-12-18)."""
    known = get_store().mirror.read("raw_observations", start=start, city=config.CITY)
    if not known.empty:
        known = known.drop(columns=["city", "ts"], errors="ignore").drop_duplicates("timestamp", keep="last")
        known = known.set_index(pd.DatetimeIndex(known.pop("timestamp"), name="timestamp"))
        fetched = fetched.combine_first(known)
    fetched = fetched[(fetched.index >= pd.Timestamp(start)) & (fetched.index <= now)]
    weather = fetched["om_temperature"] if "om_temperature" in fetched else pd.Series(dtype=float)
    if weather.notna().sum() < 0.5 * len(fetched):
        raise RuntimeError("weather data missing for most hours (Open-Meteo down?); nothing written")
    return fetched


def _persist(raw_hist: pd.DataFrame, current: pd.DataFrame, feats: pd.DataFrame, targets: pd.DataFrame,
             direct: bool = False) -> None:
    """direct=True (backfill): write to Hopsworks now. Hourly runs go to the mirror and are batch-synced."""
    store = get_store()
    store.write("raw_observations", features.raw_with_keys(raw_hist), direct=direct, wait=direct)
    if current is not None and not current.empty:
        store.write("raw_current", features.raw_with_keys(current), direct=direct)
    store.write("weather_features", feats, direct=direct, wait=direct)
    store.write("weather_targets", targets.dropna(subset=[c for c in targets.columns if c.startswith("target_")], how="all"),
                direct=direct, wait=direct)


def _backfill_city(start: date, end: date, now: pd.Timestamp):
    print(f"[backfill] {config.CITY}: {start} -> {end}")
    om, _ = _safe("open-meteo history", openmeteo.fetch_history, start, end)
    ow, _ = _safe("openweather pollution history", openweather.fetch_pollution_history,
                  datetime.combine(start, datetime.min.time()), now.to_pydatetime())
    raw = _keep_known(_join([om, ow]), pd.Timestamp(start), now)
    feats, targets = features.build(raw)
    print(f"[backfill] {config.CITY}: {len(feats)} feature rows, "
          f"{targets.filter(like='target_').notna().all(axis=1).sum()} with all targets")
    targets = targets.dropna(subset=[c for c in targets.columns if c.startswith("target_")], how="all")
    return features.raw_with_keys(raw), feats, targets


def backfill(start: date, end: date | None = None, cities: list[str] | None = None) -> dict:
    """All cities are collected first and written ONCE per table (one Hopsworks job per table)."""
    end = end or utcnow().date()
    now = pd.Timestamp(utcnow()).floor("h")
    parts: dict[str, list] = {"raw_observations": [], "weather_features": [], "weather_targets": []}
    done, failed = [], []
    for city in cities or config.CITIES:
        config.use_city(city)
        try:
            raw, feats, targets = _backfill_city(start, end, now)
        except Exception as exc:  # one city failing must not block the others
            print(f"::error title=Backfill failed::{city}: {exc}")
            failed.append(city)
            continue
        parts["raw_observations"].append(raw)
        parts["weather_features"].append(feats)
        parts["weather_targets"].append(targets)
        done.append(city)
    store = get_store()
    for name, frames in parts.items():
        if frames:
            store.write(name, pd.concat(frames, ignore_index=True), direct=True, wait=True)
    print(f"[backfill] done for {len(done)} cities: {done} | failed: {failed}")
    return {"cities": done, "failed": failed}


def hourly() -> dict:
    """Live run for the ACTIVE city (config.use_city). Re-fetches the last 8 days so missed or late
    cron runs are healed automatically."""
    now = pd.Timestamp(utcnow()).floor("h")
    errors = []
    om, e1 = _safe("open-meteo recent", openmeteo.fetch_recent, config.HOURLY_WINDOW_DAYS)
    ow, e2 = _safe("openweather pollution", openweather.fetch_pollution_history,
                   (now - timedelta(days=config.HOURLY_WINDOW_DAYS)).to_pydatetime(), now.to_pydatetime())
    ow_now, e3 = _safe("openweather current", openweather.fetch_current_weather)
    aq, e4 = _safe("aqicn current", aqicn.fetch_current)
    errors += [e for e in (e1, e2, e3, e4) if e]

    raw_hist = _keep_known(_join([om, ow]), now - timedelta(days=config.HOURLY_WINDOW_DAYS), now)
    current = _join([ow_now, aq]) if not (ow_now.empty and aq.empty) else pd.DataFrame()
    raw_all = raw_hist.join(current.drop(columns=["aqicn_station"], errors="ignore"), how="outer") if not current.empty else raw_hist
    raw_all = raw_all[raw_all.index <= now]

    feats, targets = features.build(raw_all)
    _persist(raw_hist, current, feats, targets)
    latest = feats.iloc[-1]
    print(f"[hourly] {config.CITY} latest hour {latest['timestamp']}: AQI {latest['aqi']:.0f}, T {latest['temperature']:.1f}C")
    return {"features": feats, "targets": targets, "raw": raw_all, "source_errors": errors, "now": now}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--start", default=config.BACKFILL_START)
    ap.add_argument("--end", default=None)
    ap.add_argument("--cities", default="", help="comma-separated; default = config.CITIES")
    a = ap.parse_args()
    cities = [c.strip() for c in a.cities.split(",") if c.strip()] or config.CITIES
    if a.backfill:
        res = backfill(date.fromisoformat(a.start), date.fromisoformat(a.end) if a.end else None, cities)
        if res["failed"]:  # the good cities are saved; a red run makes the problem visible
            raise SystemExit(f"backfill failed for: {', '.join(res['failed'])}")
    else:
        for city in cities:
            config.use_city(city)
            hourly()


if __name__ == "__main__":
    main()
