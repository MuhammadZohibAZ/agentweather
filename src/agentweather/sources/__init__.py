"""API clients. Each returns a DataFrame indexed by hourly naive-UTC timestamps, or an empty one on failure."""
from __future__ import annotations

import time

import requests

from .. import config


def get_json(url: str, params: dict, retries: int = 3, timeout: int = 30):
    """GET with retries and exponential backoff. Raises after the last attempt."""
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"{r.status_code}: {r.text[:200]}")
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # network blips, rate limits
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(config.redact(f"GET {url} failed after {retries} attempts: {last}")) from None
