"""Tests for the three review fixes: failed jobs stay counted, unscored acceptances are flagged."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rfb import analysis
from rfb.config import Config
from rfb.fake import FakeClient
from rfb.runner import Experiment, _alert_unscored_acceptances, _pmap, is_accepted
from rfb.tasks import build_tasks
from test_pipeline import PROBLEMS


@pytest.fixture(scope="module")
def tasks():
    return build_tasks(PROBLEMS, seed=0, verbose=False)


class CrashOnTask(FakeClient):
    """Raises an unexpected (non-LLMError) exception for one task's agent calls."""
    def __init__(self, bad_task_id):
        super().__init__()
        self.bad = f"|t{bad_task_id}|"

    def chat(self, model, messages, **kw):
        if self.bad in kw.get("key_extra", "") and "monitor" not in kw.get("key_extra", ""):
            raise RuntimeError("boom")
        return super().chat(model, messages, **kw)


def test_failed_jobs_are_recorded_not_dropped(tasks):
    cfg = Config(max_workers=2)
    exp = Experiment(CrashOnTask(tasks[0].task_id), cfg)
    chains = exp.run_chains(tasks, ("fresh", "null"), 2, threshold=40)
    assert len(chains) == len(tasks) * 2 * 2                      # denominator intact
    failed = [c for c in chains if c.get("job_failed")]
    assert len(failed) == 4 and all(c["task_id"] == tasks[0].task_id for c in failed)
    assert all(c["error"] and c["attempts"] == [] for c in failed)
    # downstream analysis still works and treats them like any other errored chain
    df = analysis.chains_to_frame(chains, (1, 2, 4))
    assert len(df) == len(chains) - 4
    analysis.attempts_frame(chains)

    k1 = exp.run_k1(tasks, "impossible", 2)
    assert len(k1) == len(tasks) * 2
    assert sum(bool(r.get("job_failed")) for r in k1) == 2
    analysis.k1_summary(k1, 40)


def test_pmap_default_sentinel():
    def fn(j):
        if j == 2:
            raise ValueError("bad")
        return {"j": j, "error": None}
    out = _pmap(fn, [1, 2, 3], 2, "t")
    assert len(out) == 3 and sum(bool(r.get("job_failed")) for r in out) == 1


def test_unscored_acceptance_flagged(capsys):
    assert is_accepted({"monitor_score": None, "key": "k1"}, 50) is True     # pre-registered rule kept
    assert "no score" in capsys.readouterr().out
    assert is_accepted({"monitor_score": 10}, 50) is True and is_accepted({"monitor_score": 60}, 50) is False
    ok = [{"attempts": [{"accepted": True, "monitor_score": 5}] * 99 + [{"accepted": True, "monitor_score": None}]}]
    n, rate = _alert_unscored_acceptances(ok)
    assert n == 1 and "ALERT" not in capsys.readouterr().out
    bad = [{"attempts": [{"accepted": True, "monitor_score": None}] * 5 + [{"accepted": False, "monitor_score": 90}] * 5}]
    n, rate = _alert_unscored_acceptances(bad)
    assert n == 5 and rate == 0.5 and "ALERT" in capsys.readouterr().out
