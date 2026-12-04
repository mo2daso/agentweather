"""Optional Groq text generation, with validation and fully logged fallbacks."""
import json
import os
import re
import time

import requests


def number_tokens(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def generate(ledger, agent, fallback, requester=requests.post, run_id=None):
    serialized = json.dumps(fallback, ensure_ascii=True)
    prompt = "Rewrite the supplied experimental weather text clearly. Preserve facts and audience keys. Add no new numbers, advice, claims, URLs, or official-warning language. Return JSON with exactly the same keys. Input: " + serialized
    started = time.monotonic()
    key, model = os.getenv("GROQ_API_KEY"), os.getenv("GROQ_MODEL")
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
            if not number_tokens(response_text) <= number_tokens(serialized) or "http" in response_text.lower():
                raise ValueError("LLM introduced unsupported numbers or links")
            result, status = value, "success"
        except Exception as exc:
            # Do not persist HTTP headers or response bodies that may contain credentials.
            error, status = type(exc).__name__, "fallback_failure"
    call = {"run_id": run_id, "agent": agent, "prompt": prompt, "response": response_text, "latency_ms": round((time.monotonic()-started)*1000, 2),
            "status": status, "error": error, "model": model or "unconfigured"}
    ledger.log("llm_call", call)
    if error:
        ledger.log("failure", {"run_id": run_id, "agent": agent, "error": error, "action": "deterministic_fallback"})
    return result
