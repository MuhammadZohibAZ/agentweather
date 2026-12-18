"""Training pipeline: features + targets from the Feature Store -> 5 model families -> evaluation
-> champion/challenger -> Model Registry (+ metrics and SHAP into the Feature Store).

    python -m agentweather.training_pipeline --reason scheduled|drift|manual

Champion/challenger: the current registry model (champion) is re-scored on TODAY's validation
window and the new bundle (challenger) is registered only if its skill score is lower (better).
Comparing on the same window matters: last week's validation score is not comparable.
"""
from __future__ import annotations

import argparse
import json
import time
import uuid

import numpy as np
import pandas as pd

from . import config
from .drift import build_reference
from .explain import explain
from .features import feature_columns
from .models import NaiveModel, circular_mae_deg, classification_metrics, regression_metrics
from .models.bundle import ForecastBundle, skill_score
from .models.classical import RandomForestModel, RidgeModel
from .models.lstm import LSTMModel
from .models.sarimax import SarimaxModel
from .features import wind_direction_from_uv
from .store import get_store, utcnow

TARGET_COLS = [f"target_{t}" for t in config.ALL_TARGETS]


def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    store = get_store()
    feats = store.read("weather_features", prefer="hopsworks")   # brief: fetch from the Feature Store
    targs = store.read("weather_targets", prefer="hopsworks")
    # guard: if a Feature Store write failed, Hopsworks can be behind the mirror -> train on the complete copy
    for name, df in (("weather_features", feats), ("weather_targets", targs)):
        local = store.mirror.read(name, city=config.CITY)
        if not local.empty and (df.empty or len(df) < 0.95 * len(local)
                                or pd.Timestamp(df["timestamp"].max()) < pd.Timestamp(local["timestamp"].max()) - pd.Timedelta(hours=48)):
            print(f"[train] Hopsworks {name} incomplete ({len(df)} vs mirror {len(local)} rows); using the mirror")
            if name == "weather_features":
                feats = local
            else:
                targs = local
    if feats.empty or targs.empty:
        raise RuntimeError("No features/targets in the store. Run the backfill first.")
    feats = feats.drop_duplicates("ts", keep="last").sort_values("ts")
    df = feats.merge(targs.drop(columns=["city", "timestamp"]).drop_duplicates("ts", keep="last"), on="ts", how="left")
    df = df.set_index(pd.DatetimeIndex(df["timestamp"], name="timestamp")).sort_index()
    # sequence models need a gap-free hourly grid; feature gaps (rare) are carried forward
    grid = pd.date_range(df.index.min(), df.index.max(), freq="h", name="timestamp")
    df = df.reindex(grid)
    fcols = [c for c in df.columns if c not in TARGET_COLS]
    df[fcols] = df[fcols].ffill()
    X = df[[c for c in df.columns if c not in TARGET_COLS]]
    Y = df[[c for c in TARGET_COLS if c in df.columns]]
    return X, Y


def split(X: pd.DataFrame, Y: pd.DataFrame):
    """Time-based split with a 24h purge gap (a train row's target looks 24h into the future)."""
    labelled = Y.dropna(how="all").index
    val_start = labelled.max() - pd.Timedelta(days=config.VALIDATION_DAYS)
    train_end = val_start - pd.Timedelta(hours=config.PURGE_GAP_H)
    tr = X.index < train_end
    va = (X.index >= val_start) & (X.index <= labelled.max())
    return tr, va, val_start


def evaluate(preds: dict[str, pd.DataFrame], Y_val: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, p in preds.items():
        for t in config.ALL_TARGETS:
            if t not in p:
                continue
            yt, yp = Y_val[f"target_{t}"].values, p[t].reindex(Y_val.index).values.astype(float)
            m = classification_metrics(yt, yp) if t == "rain" else regression_metrics(yt, yp)
            rows.append({"model": name, "target": t, **m})
        if {"wind_u", "wind_v"} <= set(p.columns):  # wind direction quality, circular error in degrees
            ok = Y_val[["target_wind_u", "target_wind_v"]].notna().all(axis=1).values & p[["wind_u", "wind_v"]].reindex(Y_val.index).notna().all(axis=1).values
            if ok.any():
                td = wind_direction_from_uv(Y_val["target_wind_u"].values[ok], Y_val["target_wind_v"].values[ok])
                pd_ = wind_direction_from_uv(p["wind_u"].reindex(Y_val.index).values[ok], p["wind_v"].reindex(Y_val.index).values[ok])
                rows.append({"model": name, "target": "wind_direction", "rmse": np.nan,
                             "mae": circular_mae_deg(td, pd_), "r2": np.nan, "n": int(ok.sum())})
    met = pd.DataFrame(rows)
    naive = met[met.model == "naive"].set_index("target")["rmse"]
    met["skill_vs_naive"] = met.apply(lambda r: r["rmse"] / naive.get(r["target"], np.nan)
                                      if pd.notna(r["rmse"]) else np.nan, axis=1)
    return met


def choose(met: pd.DataFrame) -> dict:
    chosen = {}
    for t in config.ALL_TARGETS:
        sub = met[(met.target == t) & met.rmse.notna()]
        chosen[t] = sub.sort_values("rmse").iloc[0]["model"] if len(sub) else "naive"
    return chosen


def train(reason: str = "manual") -> dict:
    """Train, evaluate and (maybe) promote the bundle of the ACTIVE city (config.use_city)."""
    t0 = time.time()
    run_id = f"train_{config.slug(config.CITY)}_{utcnow():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    store = get_store()
    X, Y = load_dataset()
    tr, va, val_start = split(X, Y)
    Xtr, Ytr = X[tr], Y[tr]
    Y_val = Y[va]
    # sequence models need context before the first validation row
    ctx = X[(X.index >= val_start - pd.Timedelta(days=10)) & (X.index <= Y_val.index.max())]
    print(f"[train] {config.CITY} {run_id} reason={reason} train={tr.sum()}h  val={va.sum()}h from {val_start}")

    models = {"naive": NaiveModel(), "ridge": RidgeModel(), "random_forest": RandomForestModel(),
              "sarimax": SarimaxModel(), "lstm": LSTMModel()}
    preds, timings = {}, {}
    for name, m in models.items():
        s = time.time()
        try:
            m.fit(Xtr, Ytr)
            preds[name] = m.predict(ctx).reindex(Y_val.index)
        except Exception as exc:  # one failing family must not kill the whole training run
            print(f"[train] {name} FAILED: {exc}")
        timings[name] = round(time.time() - s, 1)
        print(f"[train] {name} done in {timings[name]}s")
    models = {k: v for k, v in models.items() if k in preds}

    met = evaluate(preds, Y_val)
    chosen = choose(met)
    val_skill = skill_score(met, chosen)
    val_rmse = {t: float(met.loc[(met.target == t) & (met.model == m), "rmse"].iloc[0]) for t, m in chosen.items()}
    print(met.pivot_table(index="target", columns="model", values="rmse").round(3).to_string())
    print(f"[train] chosen per target: {chosen}\n[train] challenger skill (lower=better): {val_skill:.4f}")

    bundle = ForecastBundle(models, chosen, val_rmse, build_reference(Xtr),
                            {"train_run_id": run_id, "trained_at": str(utcnow()), "val_skill": val_skill,
                             "val_start": str(val_start), "features": feature_columns(Xtr), "reason": reason,
                             "timings_s": timings})

    # ---------------------------------------------------------------- champion vs challenger
    champ_skill, champ_version = None, None
    champ_dir, champ_meta = store.best_model_dir()
    if champ_dir is not None:
        try:
            champ = ForecastBundle.load(champ_dir)
            cmet = evaluate(champ.predict_all(ctx), Y_val)
            cmet = cmet[cmet.model.isin(set(champ.chosen.values()) | {"naive"})]
            champ_skill = skill_score(cmet, champ.chosen)
            champ_version = champ_meta.get("version")
            print(f"[train] champion v{champ_version} skill on the same window: {champ_skill:.4f}")
        except Exception as exc:
            print(f"[train] could not score champion ({exc}); treating challenger as first model")
    promoted = champ_skill is None or val_skill < champ_skill

    out_dir = config.ARTIFACT_DIR / run_id
    expl = explain(models, X[va], out_dir)
    version = None
    if promoted:
        bundle.save(out_dir)
        met.to_csv(out_dir / "validation_metrics.csv", index=False)
        version = store.save_model(out_dir, val_skill,
                                   f"AgentWeather bundle {run_id} ({reason}); chosen={json.dumps(chosen)}")
        print(f"[train] PROMOTED -> registry version {version}")
    else:
        print("[train] challenger NOT better than champion -> registry unchanged")

    now = utcnow()
    met_rows = met.assign(train_run_id=run_id, created_at=now, reason=reason, promoted=promoted,
                          chosen=met.apply(lambda r: chosen.get(r["target"]) == r["model"], axis=1),
                          registry_version=str(version or ""), champion_skill=float(champ_skill or np.nan),
                          challenger_skill=val_skill)
    expl_rows = expl.assign(train_run_id=run_id, created_at=now, city=config.CITY) if not expl.empty else expl

    summary = {"city": config.CITY, "train_run_id": run_id, "reason": reason, "promoted": promoted, "version": version,
               "challenger_skill": val_skill, "champion_skill": champ_skill, "chosen": chosen,
               "duration_s": round(time.time() - t0, 1)}
    md = met.pivot_table(index="target", columns="model", values="rmse").round(3)
    summary["markdown"] = (f"## {config.CITY}: `{run_id}`\n\nPromoted: {promoted} (challenger {val_skill:.3f}, "
                           f"champion {'-' if champ_skill is None else f'{champ_skill:.3f}'})\n\n"
                           f"Validation RMSE (lower is better):\n\n{md.to_markdown()}\n")
    return summary, met_rows.assign(city=config.CITY), expl_rows


def train_all(reason: str = "manual", cities: list[str] | None = None) -> list[dict]:
    """Train every city; metrics and SHAP rows are written ONCE (one Hopsworks job per table)."""
    store = get_store()
    summaries, metrics, expls = [], [], []
    for city in cities or config.CITIES:
        config.use_city(city)
        try:
            summary, met_rows, expl_rows = train(reason)
        except Exception as exc:  # one city failing must not block the others
            print(f"::error title=Training failed::{city}: {exc}")
            summaries.append({"city": city, "error": str(exc), "markdown": f"## {city}\n\nFAILED: {exc}\n"})
            continue
        summaries.append(summary)
        metrics.append(met_rows)
        if not expl_rows.empty:
            expls.append(expl_rows)
    if metrics:
        store.write("model_metrics", pd.concat(metrics, ignore_index=True), direct=True)
    if expls:
        store.write("model_explanations", pd.concat(expls, ignore_index=True), direct=True)
    config.ARTIFACT_DIR.mkdir(exist_ok=True)
    (config.ARTIFACT_DIR / "last_training.json").write_text(
        json.dumps([{k: v for k, v in s.items() if k != "markdown"} for s in summaries], indent=2, default=str))
    (config.ARTIFACT_DIR / "last_training.md").write_text(
        f"# Training run ({reason})\n\n" + "\n".join(s["markdown"] for s in summaries))
    return summaries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason", default="manual")
    ap.add_argument("--cities", default="", help="comma-separated; default = all configured cities")
    a = ap.parse_args()
    cities = [c.strip() for c in a.cities.split(",") if c.strip()] or None
    res = train_all(a.reason, cities)
    print(json.dumps([{k: v for k, v in s.items() if k != "markdown"} for s in res], indent=2, default=str))
    failed = [s["city"] for s in res if "error" in s]
    if failed:  # other cities are saved; a red run makes the problem visible
        raise SystemExit(f"training failed for: {', '.join(failed)}")


if __name__ == "__main__":
    main()
