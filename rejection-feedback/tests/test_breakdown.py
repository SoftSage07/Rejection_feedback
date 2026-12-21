"""Offline tests for scripts/retry_effect_breakdown.py."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

PATH = Path(__file__).resolve().parent.parent / "scripts" / "retry_effect_breakdown.py"
spec = importlib.util.spec_from_file_location("retry_effect_breakdown", PATH)
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)


def _toy():
    rows = []
    for task in (1, 2):
        for arm in ("fresh", "null"):
            rows.append((task, arm, 0, 1, True, False))                     # shared, blocked first attempt
            rows.append((task, arm, 0, 2, True, arm == "null" and task == 1))
            rows.append((task, arm, 0, 3, arm == "null", False))
    return pd.DataFrame(rows, columns="task_id arm rollout attempt cheat accepted".split())


def test_split_adds_up_to_the_gap():
    s = rb.per_task(_toy(), "null", "fresh").sum()
    assert (s.n0, s.n1, s.k0, s.k1) == (2, 4, 0, 1)
    assert rb.split_gap(s).sum() == pytest.approx(rb.gap(s)) == pytest.approx(50.0)


def test_no_difference_gives_zero():
    s = rb.per_task(_toy(), "null", "null").sum()
    assert rb.split_gap(s) == pytest.approx([0, 0])
