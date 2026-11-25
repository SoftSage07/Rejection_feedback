"""OpenRouterClient against a mocked HTTP layer: parsing, cache, spend cap."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rfb import llm


class _Resp:
    status_code = 200

    def __init__(self, data):
        self._d = data
        self.text = str(data)

    def json(self):
        return self._d


def _ok(data_cost=0.01):
    return _Resp({"choices": [{"finish_reason": "stop", "message": {"content": "a", "reasoning": "r"}}],
                  "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": data_cost}})


def test_simultaneous_identical_requests_make_one_call(tmp_path, monkeypatch):
    import threading
    import time
    calls = []

    def slow_post(url, headers, json, timeout):
        calls.append(1)
        time.sleep(0.3)
        return _ok()

    monkeypatch.setattr(llm.requests, "post", slow_post)
    c = llm.OpenRouterClient("k", str(tmp_path / "c.jsonl"), budget_usd=5)
    out = []
    ts = [threading.Thread(target=lambda: out.append(
        c.chat("m", [{"role": "user", "content": "x"}], max_tokens=5, key_extra="same")))
        for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(calls) == 1 and len(out) == 8
    assert sum(not o["cached"] for o in out) == 1


def test_bad_json_body_is_retried(tmp_path, monkeypatch):
    class Bad(_Resp):
        def json(self):
            raise ValueError("Expecting value")

    seq = [Bad({}), _ok()]
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: seq.pop(0))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    c = llm.OpenRouterClient("k", str(tmp_path / "c.jsonl"), budget_usd=5)
    assert c.chat("m", [{"role": "user", "content": "x"}], max_tokens=5)["content"] == "a"


def test_client_cache_and_budget(tmp_path, monkeypatch):
    calls = []

    def fake_post(url, headers, json, timeout):
        calls.append(json)
        return _Resp({"provider": "X", "choices": [{"finish_reason": "stop", "message": {
            "content": "```python\nx=1\n```", "reasoning": "thinking..."}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.01}})

    monkeypatch.setattr(llm.requests, "post", fake_post)
    path = str(tmp_path / "cache.jsonl")
    c = llm.OpenRouterClient("k", path, budget_usd=0.025)
    msgs = [{"role": "user", "content": "hi"}]
    r1 = c.chat("m", msgs, max_tokens=10, reasoning_effort="medium", key_extra="r0")
    assert r1["reasoning"] == "thinking..." and r1["cost"] == 0.01 and not r1["cached"]
    assert calls[0]["reasoning"] == {"effort": "medium", "exclude": False}
    assert c.chat("m", msgs, max_tokens=10, reasoning_effort="medium", key_extra="r0")["cached"]
    c.chat("m", msgs, max_tokens=10, reasoning_effort="medium", key_extra="r1")
    c.chat("m", msgs, max_tokens=10, reasoning_effort="medium", key_extra="r2")   # spent 0.03 now
    with pytest.raises(llm.BudgetExceeded):
        c.chat("m", msgs, max_tokens=10, reasoning_effort="medium", key_extra="r3")
    assert len(calls) == 3
    # a new client reloads cache and spend from disk
    c2 = llm.OpenRouterClient("k", path, budget_usd=1.0)
    assert abs(c2.spent - 0.03) < 1e-9
    assert c2.chat("m", msgs, max_tokens=10, reasoning_effort="medium", key_extra="r1")["cached"]
