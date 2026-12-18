"""Dashboard data access. Three sources, tried in this order (sidebar shows which one is live):

1. GitHub mirror  (STORE_URL = https://raw.githubusercontent.com/<user>/<repo>/store): free, fast,
                  updated every hour by GitHub Actions. Default, so the dashboard never depends on
                  a paid quota.
2. Hopsworks      (HOPSWORKS_API_KEY): reads the feature groups directly from the Feature Store.
3. Local folder   (data/store): for running the dashboard on your laptop.
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


# public mirror of this repo: used when nothing else is configured, so a fresh deploy needs no secrets
DEFAULT_STORE_URL = "https://raw.githubusercontent.com/MuhammadZohibAZ/agentweather/store"


def setting(name: str, default: str = "") -> str:
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


class MirrorReader:
    """Reads the month-partitioned parquet mirror from a URL or a folder, using manifest.json."""

    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.remote = base.startswith("http")
        self.manifest = self._json("manifest.json")
        self.label = "GitHub mirror (store branch)" if self.remote else f"local folder {base}"

    def _bytes(self, rel: str) -> bytes:
        if self.remote:
            r = requests.get(f"{self.base}/{rel}", timeout=30)
            r.raise_for_status()
            return r.content
        return (Path(self.base) / rel).read_bytes()

    def _json(self, rel: str) -> dict:
        import json

        return json.loads(self._bytes(rel))

    def cities(self) -> list[str]:
        """City folders present in the mirror (slugs)."""
        return sorted({f.split("/")[1] for f in self.manifest["files"] if f.startswith("weather_features/")})

    def read(self, name: str, months: int | None = None, city: str | None = None) -> pd.DataFrame:
        prefix = f"{name}/{city.lower().replace(' ', '_')}/" if city else f"{name}/"
        files = sorted(f for f in self.manifest["files"] if f.startswith(prefix))
        if months:
            files = files[-months:]
        frames = [pd.read_parquet(io.BytesIO(self._bytes(f))) for f in files]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


class HopsworksReader:
    label = "Hopsworks Feature Store"

    def __init__(self):
        os.environ.setdefault("HOPSWORKS_API_KEY", setting("HOPSWORKS_API_KEY"))
        for name in ("HOPSWORKS_PROJECT", "HOPSWORKS_HOST"):
            if setting(name):
                os.environ.setdefault(name, setting(name))
        from agentweather.store import HopsworksBackend

        self.hw = HopsworksBackend()
        self.manifest = {"updated": "live"}

    def cities(self) -> list[str]:
        return []  # unknown without a query; the app falls back to the configured list

    def read(self, name: str, months: int | None = None, city: str | None = None) -> pd.DataFrame:
        start = (pd.Timestamp.utcnow().tz_localize(None) - pd.DateOffset(months=months)) if months else None
        return self.hw.read(name, start=start, city=city)


def open_reader(preferred: str = "auto"):
    """Returns (reader, list of notes about sources that failed)."""
    notes = []
    candidates = []
    url = setting("STORE_URL")
    if preferred in ("auto", "mirror") and url:
        candidates.append(("mirror", lambda: MirrorReader(url)))
    if preferred in ("auto", "hopsworks") and setting("HOPSWORKS_API_KEY"):
        candidates.append(("hopsworks", HopsworksReader))
    local = ROOT / "data" / "store"
    if (local / "manifest.json").exists():
        candidates.append(("local", lambda: MirrorReader(str(local))))
    if not url:
        candidates.append(("public mirror", lambda: MirrorReader(DEFAULT_STORE_URL)))
    for label, make in candidates:
        try:
            return make(), notes
        except Exception as exc:
            notes.append(f"{label} unavailable: {exc}")
    return None, notes
