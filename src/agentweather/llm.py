"""LLM client (Groq, OpenAI-compatible REST) with logging and a three-level fallback chain.

    1. primary model (GROQ_MODEL), up to 2 attempts
    2. fallback model (GROQ_FALLBACK_MODEL), 1 attempt
    3. second fallback model (GROQ_SECOND_FALLBACK_MODEL, different vendor), 1 attempt
    4. caller's deterministic template (the agents always have one), logged as status=fallback_template

Every attempt becomes one row in agent_call_log (prompt, response, latency, status, error);
failed attempts also go to agent_failure_log. The calling agent validates the JSON it gets back,
and an invalid answer counts as a failure (status=invalid_response).
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Callable

import requests

from . import config
from .store import utcnow

URL = "https://api.groq.com/openai/v1/chat/completions"


def _model_params(model: str) -> dict:
    """gpt-oss and qwen3 are reasoning models: hidden reasoning tokens count against max_tokens.
    At the default effort the Report Agent's JSON was cut off ("max completion tokens reached",
    7 of 14 calls on 2026-12-11). Low effort: same prompt, 319 tokens, 1.4 s, valid JSON."""
    if "gpt-oss" in model:
        return {"reasoning_effort": "low"}
    if "qwen3" in model:
        return {"reasoning_effort": "none"}
    return {}


def _record(agent: str, model: str, prompt: str, response: str, latency_ms: float, status: str,
            error: str = "", tokens: int = 0) -> dict:
    return {"call_id": uuid.uuid4().hex, "created_at": utcnow(), "agent": agent, "model": model,
            "prompt": prompt[:8000], "response": (response or "")[:8000], "latency_ms": float(latency_ms),
            "status": status, "error": config.redact(error)[:1000], "total_tokens": int(tokens)}


def call_json(agent: str, system: str, prompt: str, validate: Callable[[dict], bool],
              max_tokens: int = 1500) -> tuple[dict | None, list[dict]]:
    """Returns (parsed JSON or None, list of call-log records)."""
    records: list[dict] = []
    if not config.GROQ_API_KEY:
        records.append(_record(agent, "none", prompt, "", 0, "skipped_no_api_key", "GROQ_API_KEY not set"))
        return None, records
    plan = [config.GROQ_MODEL, config.GROQ_MODEL, config.GROQ_FALLBACK_MODEL, config.GROQ_SECOND_FALLBACK_MODEL]
    for i, model in enumerate(plan):
        t0 = time.time()
        text, tokens = "", 0
        try:
            r = requests.post(URL, timeout=45, headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
                              json={"model": model, "temperature": 0.4, "max_tokens": max_tokens,
                                    "response_format": {"type": "json_object"}, **_model_params(model),
                                    "messages": [{"role": "system", "content": system},
                                                 {"role": "user", "content": prompt}]})
            latency = (time.time() - t0) * 1000
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            body = r.json()
            text = body["choices"][0]["message"]["content"]
            tokens = body.get("usage", {}).get("total_tokens", 0)
            data = json.loads(text)
            if not validate(data):
                records.append(_record(agent, model, prompt, text, latency, "invalid_response",
                                       "JSON did not match the expected schema", tokens))
                continue
            records.append(_record(agent, model, prompt, text, latency, "success", "", tokens))
            return data, records
        except Exception as exc:
            records.append(_record(agent, model, prompt, text, (time.time() - t0) * 1000, "error", str(exc), tokens))
            time.sleep(1.5 * (i + 1))
    return None, records


def fallback_record(agent: str, prompt: str, response: str) -> dict:
    return _record(agent, "template", prompt, response, 0, "fallback_template")
