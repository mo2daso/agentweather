"""Optional Groq text generation, with validation and fully logged fallbacks."""
import json
import os
import re
import time
from decimal import Decimal

import requests


def number_tokens(text):
    # Compare numerical values in decoded prose, so "100%" matches "100.0%".
    return {Decimal(token.replace("−", "-")) for token in
            re.findall(r"[-+−]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?", text)}


def generate(ledger, agent, fallback, requester=requests.post, run_id=None):
    serialized = json.dumps(fallback, ensure_ascii=True)
    prompt = "Rewrite the supplied experimental weather text clearly. Keep dates, times, numbers and their units in the supplied format. Preserve facts and audience keys. Add no new numbers, advice, claims, URLs, or official-warning language. Return JSON with exactly the same keys. Input: " + serialized
    started = time.monotonic()
    key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", "").strip()
    response_text, status, error = "", "fallback_unconfigured", None
    result = fallback
    if key and model:
        try:
            response = requester("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                                 json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                                       "response_format": {"type": "json_object"}}, timeout=25)
            response.raise_for_status()
            response_text = response.json()["choices"][0]["message"]["content"]
            value = json.loads(response_text)
            if set(value) != set(fallback) or any(not isinstance(v, str) or len(v) > 4000 for v in value.values()):
                raise ValueError("LLM returned an invalid text schema")
            if any(not number_tokens(prose) <= number_tokens(fallback[field]) or "http" in prose.lower()
                   for field, prose in value.items()):
                raise ValueError("LLM introduced unsupported numbers or links")
            result, status = value, "success"
        except requests.HTTPError as exc:
            response = exc.response
            error = f"HTTP {response.status_code}" if response is not None else "HTTPError"
            if response is not None:
                try:
                    code = response.json()["error"]["code"]
                except (KeyError, TypeError, ValueError):
                    code = None
                if code in ("invalid_api_key", "model_not_found", "model_decommissioned", "rate_limit_exceeded",
                            "insufficient_quota", "organization_restricted", "model_permission_blocked_project",
                            "model_permission_blocked_org", "json_validate_failed"):
                    error += f" ({code})"
            status = "fallback_failure"
        except Exception as exc:
            # Do not persist HTTP headers or response bodies that may contain credentials.
            error, status = type(exc).__name__, "fallback_failure"
    call = {"run_id": run_id, "agent": agent, "prompt": prompt, "response": response_text, "latency_ms": round((time.monotonic()-started)*1000, 2),
            "status": status, "error": error, "model": model or "unconfigured"}
    ledger.log("llm_call", call)
    if error:
        ledger.log("failure", {"run_id": run_id, "agent": agent, "error": error, "action": "deterministic_fallback"})
    return result
