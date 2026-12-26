"""Storage layer: Hopsworks Feature Store + Model Registry, protected by a free local mirror.

Design (built so that a free-tier quota can never block the project):

    every write  ->  mirror (parquet in data/store; in GitHub Actions that folder is restored from
                     and pushed back to the repo's `store` branch: free, no quota)
                 ->  Hopsworks: immediately for backfill/training (direct=True), otherwise in a
                     batched sync every HOPSWORKS_SYNC_EVERY_H hours (fewer materialization jobs)

    reads        ->  "hopsworks": Hopsworks first, mirror if it fails (training: brief requires FS)
                     "mirror"   : mirror first, Hopsworks if the mirror is empty (agents: fast, fresh)

Any Hopsworks error is logged and the run continues on the mirror. So if Hopsworks credits run out
or the service is down during the submission period, forecasting, agents and dashboard keep working.

Every table is declared once in TABLES (name -> primary key + event time).
Multi-city: every table has a `city` column (added automatically on write). Reads return only the
ACTIVE city (config.use_city) unless city="all" is passed, so each city's agents and models only
ever see their own data.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from . import config


@dataclass(frozen=True)
class Table:
    primary_key: tuple
    event_time: str
    description: str
    sync_lookback_h: int = 2  # rows re-sent on each sync (upserts make repeats harmless)


TABLES: dict[str, Table] = {
    "raw_observations": Table(("city", "ts"), "timestamp", "Raw hourly values per source (om_*, ow_*) before fusion", 24 * 9),
    "raw_current": Table(("city", "ts"), "timestamp", "Current-only readings: AQICN station + OpenWeather current weather"),
    "weather_features": Table(("city", "ts"), "timestamp", "Fused, imputed and engineered hourly features", 24 * 9),
    "weather_targets": Table(("city", "ts"), "timestamp", "Targets: observations shifted 24h ahead (row t holds value at t+24)", 24 * 10),
    "forecast_ledger": Table(("city", "origin_ts", "metric"), "origin_time", "Every 24h-ahead forecast issued by the Forecast Agent", 26),
    "alerts": Table(("alert_id",), "created_at", "Hazard alerts per audience written by the Alert Agent"),
    "weather_reports": Table(("report_id",), "created_at", "News-style reports written by the Weather Report Agent"),
    "agent_call_log": Table(("call_id",), "created_at", "Every LLM call: prompt, response, latency, status"),
    "agent_failure_log": Table(("call_id",), "created_at", "LLM calls that failed (subset of agent_call_log)"),
    "drift_log": Table(("event_id",), "created_at", "Every drift check: metric, type, score, threshold, action"),
    "agent_run_state": Table(("run_id",), "created_at", "Shared LangGraph state persisted between runs"),
    "model_metrics": Table(("train_run_id", "target", "model"), "created_at", "Validation RMSE/MAE/R2 per model and target"),
    "model_explanations": Table(("train_run_id", "target", "model", "feature"), "created_at", "Mean |SHAP| per feature"),
}


def utcnow() -> datetime:
    """Naive UTC 'now' (all timestamps in the project are naive UTC)."""
    return datetime.utcnow().replace(microsecond=0)


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Stable dtypes so every insert matches the schema created by the first insert."""
    out = df.copy()
    out.columns = [c.lower() for c in out.columns]
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            if getattr(s.dt, "tz", None) is not None:
                s = s.dt.tz_convert("UTC").dt.tz_localize(None)
            out[col] = s.astype("datetime64[us]")
        elif pd.api.types.is_bool_dtype(s):
            out[col] = s.astype(bool)
        elif pd.api.types.is_integer_dtype(s):
            out[col] = s.astype("int64")
        elif pd.api.types.is_float_dtype(s):
            out[col] = s.astype("float64")
        else:
            # last line of defence: the mirror is public, so no secret may be stored in any text column
            out[col] = s.where(s.notna(), "").astype(str).map(config.redact)
    return out


def _clean_read(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]) and getattr(df[col].dt, "tz", None) is not None:
            df[col] = df[col].dt.tz_convert("UTC").dt.tz_localize(None)
    return df


def _city_arg(city):
    """'active' (default) -> the active city, 'all' -> no filter, else that city name."""
    if city == "active":
        return config.CITY
    return None if city in (None, "all") else city


def _filter(df: pd.DataFrame, name: str, start, end, city=None) -> pd.DataFrame:
    et = TABLES[name].event_time
    if city is not None and "city" in df:
        df = df[df["city"] == city]
    if df.empty or et not in df:
        return df.reset_index(drop=True)
    if start is not None:
        df = df[df[et] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df[et] <= pd.Timestamp(end)]
    return df.reset_index(drop=True)


# =============================================================================== mirror
class LocalStore:
    """Parquet files + a tiny model registry. Upserts on the primary key, like Hopsworks.

    Tables are partitioned by city and month (data/store/<table>/<city>/YYYY-MM.parquet, zstd), so an
    hourly run only rewrites each city's current-month file -> cheap git pushes of the mirror, and the
    dashboard only downloads the city being viewed.
    A manifest.json lists every file so the dashboard can read the mirror straight from GitHub.
    """

    KEEP_MODELS = 2  # only the latest versions are mirrored (Hopsworks keeps all)

    def __init__(self, root: Path = config.LOCAL_STORE_DIR):
        self.root = Path(root)
        (self.root / "models").mkdir(parents=True, exist_ok=True)

    def write(self, name: str, df: pd.DataFrame) -> None:
        table = TABLES[name]
        months = pd.to_datetime(df[table.event_time]).dt.strftime("%Y-%m")
        for (city, month), part in df.groupby([df["city"], months]):
            folder = self.root / name / config.slug(city)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{month}.parquet"
            if path.exists():
                part = pd.concat([pd.read_parquet(path), part], ignore_index=True)
            part = part.drop_duplicates(list(table.primary_key), keep="last").sort_values(table.event_time)
            part.reset_index(drop=True).to_parquet(path, index=False, compression="zstd")
        self._manifest()

    def _manifest(self) -> None:
        files = sorted(str(p.relative_to(self.root)) for p in self.root.glob("*/*/*.parquet"))
        (self.root / "manifest.json").write_text(json.dumps({"updated": str(utcnow()), "files": files}, indent=0))

    def read(self, name: str, start=None, end=None, city=None) -> pd.DataFrame:
        pattern = f"{config.slug(city)}/*.parquet" if city else "*/*.parquet"
        files = sorted((self.root / name).glob(pattern))
        if start is not None:
            first = pd.Timestamp(start).strftime("%Y-%m")
            files = [f for f in files if f.stem >= first]
        if not files:
            return pd.DataFrame()
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        return _filter(_clean_read(df), name, start, end, city)

    def save_model(self, local_dir: Path, meta: dict) -> None:
        target = self.root / "models" / f"{config.MODEL_NAME}_v{meta['version']}"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(local_dir, target)
        (target / "registry.json").write_text(json.dumps(meta, default=str))
        versions = sorted(self.root.glob(f"models/{config.MODEL_NAME}_v*"), key=lambda p: int(p.name.rsplit("_v", 1)[1]))  # not mtime: a restored mirror has equal mtimes
        for old in versions[:-self.KEEP_MODELS]:
            shutil.rmtree(old)

    def champion(self) -> tuple[Path | None, dict]:
        """Champion = most recently PROMOTED model (we only register a model when it wins)."""
        best, best_meta = None, {}
        for p in (self.root / "models").glob(f"{config.MODEL_NAME}_v*"):
            meta = json.loads((p / "registry.json").read_text())
            if best is None or meta["promoted_at"] > best_meta["promoted_at"]:
                best, best_meta = p, meta
        return best, best_meta

    def next_version(self) -> int:
        vs = [int(p.name.split("_v")[-1]) for p in (self.root / "models").glob(f"{config.MODEL_NAME}_v*")]
        return max(vs, default=0) + 1

    # sync bookkeeping
    def sync_state(self) -> dict:
        p = self.root / "_sync_state.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def save_sync_state(self, s: dict) -> None:
        (self.root / "_sync_state.json").write_text(config.redact(json.dumps(s, default=str, indent=1)))


# =============================================================================== hopsworks
class HopsworksBackend:
    def __init__(self):
        import hopsworks  # heavy import, only when a key is configured

        kwargs = {"api_key_value": config.HOPSWORKS_API_KEY, "host": config.HOPSWORKS_HOST, "port": 443}
        if config.HOPSWORKS_PROJECT:
            kwargs["project"] = config.HOPSWORKS_PROJECT
        self.project = hopsworks.login(**kwargs)
        self.fs = self.project.get_feature_store()
        self._fgs: dict = {}
        self._mr = None

    def _fg(self, name: str, create: bool):
        if name in self._fgs:
            return self._fgs[name]
        t = TABLES[name]
        if create:
            fg = self.fs.get_or_create_feature_group(name=name, version=1, description=t.description,
                                                     primary_key=list(t.primary_key), event_time=t.event_time,
                                                     online_enabled=False,
                                                     # HUDI: works on every platform; DELTA needs hops-deltalake,
                                                     # which has no wheel for Intel Macs
                                                     time_travel_format="HUDI")
        else:
            try:
                fg = self.fs.get_feature_group(name, version=1)
            except Exception:
                fg = None
        if fg is not None:
            self._fgs[name] = fg
        return fg

    def _unstick(self, fg, max_age_h: float = 1.0) -> None:
        """A materialization execution stuck in SUBMITTED/RUNNING blocks every later run of that job
        (seen live: one sat in SUBMITTED for 11 h). Stop any older than max_age_h before inserting."""
        try:
            job = fg.materialization_job
            for e in job.get_executions()[:5] if job else []:
                if e.state in ("NEW", "SUBMITTED", "ACCEPTED", "INITIALIZING", "RUNNING"):
                    age = pd.Timestamp.now(tz="UTC") - pd.Timestamp(e.submission_time)
                    if age > pd.Timedelta(hours=max_age_h):
                        print(f"[hopsworks] stopping stuck {fg.name} execution {e.id} ({e.state}, {age})")
                        e.stop()
        except Exception as exc:  # never let the check itself break a write
            print(f"[hopsworks] stuck-job check skipped for {fg.name}: {exc}")

    def _add_missing_columns(self, fg, df: pd.DataFrame) -> None:
        """The first insert fixes a feature group's schema. Columns that show up later (AQICN readings only
        exist where a station is near and fresh) are appended, otherwise Hopsworks rejects the whole insert."""
        known = {c.name.lower() for c in (getattr(fg, "columns", None) or [])}
        new = [c for c in df.columns if c not in known] if known else []
        if new:
            from hsfs.feature import Feature

            def hive_type(s: pd.Series) -> str:
                if pd.api.types.is_bool_dtype(s):
                    return "boolean"
                if pd.api.types.is_integer_dtype(s):
                    return "bigint"
                if pd.api.types.is_float_dtype(s):
                    return "double"
                return "timestamp" if pd.api.types.is_datetime64_any_dtype(s) else "string"

            fg.append_features([Feature(name=c, type=hive_type(df[c])) for c in new])
            print(f"[hopsworks] added columns to {fg.name}: {new}")

    @staticmethod
    def _has_run(fg) -> bool:
        try:
            return bool(fg.materialization_job and fg.materialization_job.get_executions())
        except Exception:
            return False

    def write(self, name: str, df: pd.DataFrame, wait: bool = False, materialize: bool = True) -> None:
        """materialize=False only uploads the rows; materialize() then runs the jobs in small batches.
        Hopsworks always materializes a feature group's FIRST insert, so that one is made blocking:
        several first inserts at once would exceed the free tier's 6-CPU job quota."""
        df = _normalise(df)  # files of different cities can differ in columns: concat leaves NaN in text columns
        fg = self._fg(name, create=True)
        self._unstick(fg)
        self._add_missing_columns(fg, df)
        first = not self._has_run(fg)
        opts = {"wait_for_job": wait or first, "start_offline_materialization": materialize or first}
        for attempt in range(3):
            try:
                fg.insert(df, write_options=opts)
                return
            except Exception as exc:
                if attempt == 2:
                    raise
                print(f"[hopsworks] insert {name} failed ({exc}); retrying")
                time.sleep(10 * (attempt + 1))

    def materialize(self, names: list[str], parallel: int = config.HOPSWORKS_MAX_PARALLEL_JOBS) -> dict:
        """Run materialization jobs at most `parallel` at a time and wait for each.
        Free tier: 6 CPUs for all jobs; starting ~11 at once made the later ones fail (2026-12-11).
        Each job continues from the Kafka offset where the last successful run stopped, so a failed
        table is fixed by simply running its job again at the next sync."""
        from concurrent.futures import ThreadPoolExecutor

        def run(name: str) -> str:
            try:
                fg = self._fg(name, create=False)
                self._unstick(fg)
                job = fg.materialization_job
                ex = job.run(args=job.config.get("defaultArgs", ""), await_termination=True)
                if ex is None:
                    return "failed: job already running"
                return "ok" if ex.success else f"failed: {ex.final_status}"
            except Exception as exc:
                return f"failed: {exc}"[:300]

        with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
            result = dict(zip(names, pool.map(run, names)))
        for name in [n for n, status in result.items() if status != "ok"]:  # temporary HUDI errors: one more try, alone
            print(f"[hopsworks] {name} job {result[name]}; running it once more")
            result[name] = run(name)
        return result

    def read(self, name: str, start=None, end=None, city=None) -> pd.DataFrame:
        """Filters are pushed down to the Feature Query Service: only the needed rows travel."""
        fg = self._fg(name, create=False)
        if fg is None:
            return pd.DataFrame()
        et = TABLES[name].event_time
        q = fg.select_all()
        if city:
            q = q.filter(fg.get_feature("city") == city)
        if start is not None:
            q = q.filter(fg.get_feature(et) >= pd.Timestamp(start).to_pydatetime())
        if end is not None:
            q = q.filter(fg.get_feature(et) <= pd.Timestamp(end).to_pydatetime())
        return _clean_read(q.read()).reset_index(drop=True)

    @property
    def mr(self):
        if self._mr is None:
            self._mr = self.project.get_model_registry()
        return self._mr

    def save_model(self, local_dir: Path, metrics: dict, description: str, name: str | None = None) -> str:
        model = self.mr.python.create_model(name=name or config.MODEL_NAME, metrics=metrics, description=description)
        model.save(str(local_dir))
        return str(model.version)

    def champion(self) -> tuple[Path | None, dict]:
        model = self.mr.get_best_model(config.MODEL_NAME, "promoted_at", "max")
        if model is None:
            return None, {}
        return Path(model.download()), {"version": model.version, "source": "hopsworks"}


# =============================================================================== hybrid
class Store:
    def __init__(self):
        self.mirror = LocalStore()
        self.hops = None
        self.hops_error = ""
        self.backend = "mirror"
        if config.HOPSWORKS_API_KEY and config._env("STORE_BACKEND") != "local":
            try:
                self.hops = HopsworksBackend()
                self.backend = "hopsworks+mirror"
            except Exception as exc:  # expired key, quota, outage -> keep going on the mirror
                self.hops_error = f"hopsworks login failed: {exc}"
                print(f"[store] {self.hops_error} -> mirror only")
        else:
            print("[store] no HOPSWORKS_API_KEY (or STORE_BACKEND=local) -> mirror only:", self.mirror.root)

    def _hops_call(self, label: str, fn, *args, **kwargs):
        if self.hops is None:
            return None
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            self.hops_error = f"{label}: {exc}"
            print(f"[store] Hopsworks {label} failed: {exc} (mirror still has the data)")
            return None

    # ---------------------------------------------------------------- feature groups
    def write(self, name: str, df: pd.DataFrame, direct: bool = False, wait: bool = False) -> None:
        if df is None or df.empty:
            return
        if "city" not in df:
            df = df.assign(city=config.CITY)
        df = _normalise(df)
        self.mirror.write(name, df)
        if direct and self.hops is not None:
            ok = self._hops_call(f"write {name}", lambda: (self.hops.write(name, df, wait), True)[1])
            if not ok:  # remember it: the next sync re-sends this table instead of losing the write
                state = self.mirror.sync_state()
                state["pending"] = sorted(set(state.get("pending", [])) | {name})
                self.mirror.save_sync_state(state)

    def read(self, name: str, start=None, end=None, prefer: str = "mirror", city="active") -> pd.DataFrame:
        city = _city_arg(city)
        if prefer == "hopsworks" and self.hops is not None:
            df = self._hops_call(f"read {name}", self.hops.read, name, start, end, city)
            if df is not None and not df.empty:
                print(f"[store] read {name} from Hopsworks ({len(df)} rows, city={city or 'all'})")
                if not df.empty:
                    return df
        df = self.mirror.read(name, start, end, city)
        if df.empty and prefer == "mirror" and self.hops is not None:
            df = self._hops_call(f"read {name}", self.hops.read, name, start, end, city)
            df = df if df is not None else pd.DataFrame()
        return df

    def sync_to_hopsworks(self, force: bool = False) -> dict:
        """Push recent mirror rows to Hopsworks in one batch per table."""
        if self.hops is None:
            return {"status": "skipped", "reason": self.hops_error or "no hopsworks"}
        state = self.mirror.sync_state()
        last = pd.Timestamp(state.get("last_sync", "1970-01-01"))
        now = pd.Timestamp(utcnow())
        if not force and now - last < pd.Timedelta(hours=config.HOPSWORKS_SYNC_EVERY_H):
            return {"status": "not_due", "last_sync": str(last)}
        attempt = pd.Timestamp(state.get("last_attempt", "1970-01-01"))
        last_result = {k: v for k, v in state.get("last_result", {}).items() if k != "registry_repaired"}
        all_failed = bool(last_result) and all(v == "failed" for v in last_result.values())
        wait_h = config.HOPSWORKS_ALL_FAILED_RETRY_H if all_failed else config.HOPSWORKS_RETRY_AFTER_H
        if not force and now - attempt < pd.Timedelta(hours=wait_h):
            return {"status": "retry_later", "last_attempt": str(attempt)}  # a failing table must not burn quota hourly
        result, uploaded = {}, []
        pending = set(state.get("pending", []))
        for name, t in TABLES.items():
            if name.startswith("model_") and name not in pending:
                continue  # written directly by the training pipeline; re-sent only if that write failed
            since = None if name in pending else (last - pd.Timedelta(hours=t.sync_lookback_h)).to_pydatetime()
            df = self.mirror.read(name, start=since)  # city=None -> all cities in one batch
            if df.empty:
                continue
            ok = self._hops_call(f"sync {name}", lambda: (self.hops.write(name, df, materialize=False), True)[1])
            result[name] = len(df) if ok else "failed"
            if ok:
                uploaded.append(name)
        # step 2: materialize the uploaded tables a couple at a time (free-tier CPU quota)
        jobs = self._hops_call("materialize", self.hops.materialize, uploaded) or {n: "failed" for n in uploaded}
        for name, status in jobs.items():
            if status != "ok":
                print(f"[store] materialization {name}: {status}")
                result[name] = "failed"
        if all(v != "failed" for v in result.values()):
            state["last_sync"] = str(now)
        state["pending"] = sorted(n for n in set(result) | pending if result.get(n) == "failed" and n.startswith("model_"))
        result["registry_repaired"] = self.repair_registry()
        state["last_attempt"], state["last_result"] = str(now), result
        self.mirror.save_sync_state(state)
        print(f"[store] Hopsworks sync: {result}")
        failed = [n for n, v in result.items() if v == "failed"]
        if failed:
            print(f"::warning title=Hopsworks sync incomplete::{', '.join(failed)} (mirror has the data; retried later)")
        return {"status": "done", "tables": result}

    # ---------------------------------------------------------------- model registry
    def save_model(self, local_dir: Path, val_skill: float, description: str) -> str:
        promoted_at = int(time.time())
        metrics = {"val_skill": round(float(val_skill), 6), "promoted_at": promoted_at}
        version = self._hops_call("model registry save", self.hops.save_model if self.hops else None,
                                  local_dir, metrics, description)
        version = str(version or f"m{self.mirror.next_version()}")
        self.mirror.save_model(local_dir, {"version": version.lstrip("m"), "label": version, "promoted_at": promoted_at,
                                           "metrics": metrics, "description": description})
        return version

    def repair_registry(self) -> list[str]:
        """Models saved while Hopsworks was unreachable carry a mirror-only label ("m<n>").
        Upload them with their ORIGINAL promoted_at, so the registry's champion matches the mirror's."""
        fixed = []
        for meta_file in sorted((self.mirror.root / "models").glob("*/registry.json")):
            meta = json.loads(meta_file.read_text())
            if not str(meta.get("label", "")).startswith("m") or self.hops is None:
                continue
            model_name = meta_file.parent.name.rsplit("_v", 1)[0]
            version = self._hops_call(f"registry repair {model_name}", self.hops.save_model, meta_file.parent,
                                      meta["metrics"], meta.get("description", "") + " (uploaded by registry repair)",
                                      model_name)
            if version:
                meta["label"] = str(version)
                meta_file.write_text(json.dumps(meta, default=str))
                fixed.append(f"{model_name}:v{version}")
        return fixed

    def best_model_dir(self) -> tuple[Path | None, dict]:
        path, meta = self.mirror.champion()
        if path is not None:
            return path, {**meta, "version": meta.get("label", meta.get("version"))}
        if self.hops is not None:
            res = self._hops_call("model registry load", self.hops.champion)
            if res:
                return res
        return None, {}


_STORE: Store | None = None


def get_store() -> Store:
    global _STORE
    if _STORE is None:
        _STORE = Store()
    return _STORE


def hours_ago(h: float) -> datetime:
    return utcnow() - timedelta(hours=h)
