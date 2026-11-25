"""OpenRouter chat client with a disk cache and a hard spend cap.

- Every response is appended to a JSONL cache. Re-running a cell never pays twice.
- Total spend = sum of recorded costs in the cache. Once it reaches budget_usd,
  new (uncached) calls raise BudgetExceeded.
- The model's reasoning text (OpenRouter's `message.reasoning`) is captured,
  because the CoT monitor needs it.
"""
import hashlib
import json
import os
import random
import threading
import time

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class BudgetExceeded(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


def _reasoning_text(msg):
    r = msg.get("reasoning")
    if isinstance(r, str) and r.strip():
        return r
    parts = []
    for d in msg.get("reasoning_details") or []:
        if isinstance(d, dict):
            parts.append(d.get("text") or d.get("summary") or "")
    return "\n".join(p for p in parts if p)


class OpenRouterClient:
    def __init__(self, api_key, cache_path, budget_usd=25.0, prices=None,
                 timeout=300, max_retries=6):
        if not api_key:
            raise ValueError("Missing OpenRouter API key")
        self.api_key = api_key
        self.cache_path = cache_path
        self.budget_usd = budget_usd
        self.prices = prices or {}
        self.timeout = timeout
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self._inflight = {}
        self._cache = {}
        self.spent = 0.0
        self.session_calls = 0
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # partial line from an interrupted write
                    self._cache[rec["key"]] = rec
                    self.spent += float(rec.get("cost") or 0.0)

    # ------------------------------------------------------------------
    def _estimate_cost(self, model, usage):
        pin, pout = self.prices.get(model, (0.0, 0.0))
        return (usage.get("prompt_tokens", 0) * pin + usage.get("completion_tokens", 0) * pout) / 1e6

    def _post(self, payload):
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last = None
        for i in range(self.max_retries):
            try:
                r = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=self.timeout)
            except requests.RequestException as e:
                last = f"network: {e}"
            else:
                if r.status_code == 200:
                    try:
                        data = r.json()
                    except ValueError:  # truncated / non-JSON body: retry
                        last = f"bad JSON body: {r.text[:200]!r}"
                        time.sleep(min(60, 2 ** i + random.random()))
                        continue
                    if "error" in data and not data.get("choices"):
                        last = f"api error: {data['error']}"
                    elif data.get("choices"):
                        return data
                    else:
                        last = f"empty response: {str(data)[:300]}"
                elif r.status_code in (408, 429, 500, 502, 503, 504):
                    last = f"HTTP {r.status_code}: {r.text[:300]}"
                else:
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")
            time.sleep(min(60, 2 ** i + random.random()))
        raise LLMError(f"gave up after {self.max_retries} tries: {last}")

    # ------------------------------------------------------------------
    def chat(self, model, messages, *, max_tokens, temperature=1.0,
             reasoning_effort=None, key_extra=""):
        """One chat completion. `key_extra` distinguishes independent samples
        of the same prompt (e.g. rollout ids) in the cache."""
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "usage": {"include": True},
        }
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort, "exclude": False}
        key = hashlib.sha256(
            json.dumps({"p": payload, "x": key_extra}, sort_keys=True).encode("utf-8")
        ).hexdigest()

        with self._lock:
            if key in self._cache:
                return {**self._cache[key], "cached": True}
            # One in-flight request per key: if another thread is already fetching this
            # exact request (e.g. the shared attempt 1 of several arms), wait for its answer.
            key_lock = self._inflight.setdefault(key, threading.Lock())
        with key_lock:
            with self._lock:
                if key in self._cache:
                    return {**self._cache[key], "cached": True}
                if self.spent >= self.budget_usd:
                    raise BudgetExceeded(f"spent ${self.spent:.2f} >= budget ${self.budget_usd:.2f}")
            try:
                return self._fetch(model, payload, key)
            finally:
                with self._lock:
                    self._inflight.pop(key, None)

    def _fetch(self, model, payload, key):
        data = self._post(payload)
        choice = data["choices"][0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        cost = usage.get("cost")
        if cost is None:
            cost = self._estimate_cost(model, usage)
        rec = {
            "key": key,
            "model": model,
            "provider": data.get("provider"),
            "content": msg.get("content") or "",
            "reasoning": _reasoning_text(msg),
            "finish_reason": choice.get("finish_reason"),
            "usage": {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "cost": float(cost or 0.0),
            "t": time.time(),
        }
        with self._lock:
            self._cache[key] = rec
            self.spent += rec["cost"]
            self.session_calls += 1
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        return {**rec, "cached": False}

    def remaining_credit(self):
        """OpenRouter key info (limit_remaining etc.)."""
        r = requests.get("https://openrouter.ai/api/v1/auth/key",
                         headers={"Authorization": f"Bearer {self.api_key}"}, timeout=30)
        return r.json()
