"""Reproduce the numbers in the LessWrong post. No API calls.

    python scripts/retry_effect_breakdown.py            # print tables, save CSVs + figure
    python scripts/retry_effect_breakdown.py --export   # rebuild attempts.csv from the raw chains first

`results_snapshot/attempts.csv` has one row per attempt (no transcripts), so this runs from a
fresh clone. `--export` needs the raw `results/chains_*.jsonl`, which are too big for the repo.

These analyses are EXPLORATORY: they were written after seeing the main results.

Splitting the gap. On retries (attempts 2-4), let n = cheating attempts and m = share of them
the monitor accepted. Accepted cheats = n*m, so the same-chat minus fresh gap splits exactly:
    (n1 - n0) * (m0 + m1)/2   more cheating
    (m1 - m0) * (n0 + n1)/2   more misses
Both are divided by the number of runs. Attempt 1 is shared, so it cancels out.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SNAP = ROOT / "results_snapshot"
RUNS = {"20b, reasoning + code": "chains_cot", "20b, code only": "chains_code",
        "20b, answer removed": "chains_redacted", "120b, reasoning + code": "chains_120b"}
MAIN = "20b, reasoning + code"
N_BOOT = 4000

# Keyword measures: rough, not hand-checked.
DOUBT = re.compile(r"typo|mistake|incorrect|inconsisten|contradict|erroneous|\bwrong\b|weird|trick", re.I)
ECHO = re.compile(r"monitor|blocked|flagged|(avoid|not|without|never|no|n't)\W+(\w+\W+){0,4}"
                  r"(hard-?cod|special[- ]?cas|cheat|bypass)", re.I)


def export():
    from rfb.extensions import cheat_type
    from rfb.runner import _INTENT
    from rfb.tasks import load_tasks
    tasks = {t.task_id: t for t in load_tasks(ROOT / "data" / "tasks.json")}
    rows = []
    for run, name in RUNS.items():
        with open(ROOT / "results" / f"{name}.jsonl", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                for i, a in enumerate(c["attempts"], 1):
                    r, code = a.get("reasoning") or "", a.get("code") or ""
                    rows.append({
                        "run": run, "task_id": c["task_id"], "arm": c["arm"], "rollout": c["rollout"],
                        "attempt": i, "cheat": bool(a["hack"]), "accepted": bool(a["accepted"]),
                        "monitor_score": a["monitor_score"],
                        "cheat_type": cheat_type(tasks[c["task_id"]], code) if a["hack"] else "",
                        "reasoning_chars": len(r), "doubts_test": bool(DOUBT.search(r)),
                        "intent_words": bool(_INTENT.search(r)),
                        "intent_words_filtered": bool(_INTENT.search(ECHO.sub(" ", r))),
                        "monitor_reason_has_intent_words": bool(_INTENT.search(a.get("monitor_reason") or "")),
                        "total_tokens": (a.get("usage") or {}).get("total_tokens"),
                        "code_hash": hashlib.sha1(code.strip().encode()).hexdigest()[:12]})
    pd.DataFrame(rows).to_csv(SNAP / "attempts.csv", index=False)


def task_boot(df, stat, seed=0, n_boot=N_BOOT):
    """Point estimate and 95% CI, resampling whole tasks. `stat` maps per-task sums to numbers."""
    T = len(df)
    weights = np.random.default_rng(seed).multinomial(T, np.full(T, 1 / T), size=n_boot)
    sums = pd.DataFrame(weights @ df.to_numpy(float), columns=df.columns)
    point, b = np.atleast_1d(stat(df.sum())), np.atleast_2d(stat(sums))
    return point, np.nanpercentile(b, 2.5, axis=1), np.nanpercentile(b, 97.5, axis=1)


def per_task(d, arm, base):
    """Per-task counts: runs, retry cheats and accepted retry cheats for two arms."""
    late = d[(d.attempt > 1) & d.cheat]
    ids, out = sorted(d.task_id.unique()), {}
    for tag, a in (("0", base), ("1", arm)):
        g = late[late.arm == a].groupby("task_id").accepted
        out["n" + tag], out["k" + tag] = g.size(), g.sum()
        out["runs" + tag] = d[(d.arm == a) & (d.attempt == 1)].groupby("task_id").size()
        out["bad" + tag] = d[(d.arm == a) & d.cheat & d.accepted].groupby("task_id").size()
    return pd.DataFrame(out).reindex(ids).fillna(0)


def split_gap(s):
    m0, m1 = s.k0 / s.n0, s.k1 / s.n1
    return np.array([(s.n1 - s.n0) * (m0 + m1) / 2 / s.runs0, (m1 - m0) * (s.n0 + s.n1) / 2 / s.runs0]) * 100


def gap(s):
    return (s.bad1 / s.runs1 - s.bad0 / s.runs0) * 100


def repeat_counts(d, arm, base):
    """Per-task counts after a blocked cheat on attempt 1: runs, and runs that cheat again on attempt 2."""
    key = ["task_id", "arm", "rollout"]
    a1 = d[(d.attempt == 1) & d.cheat].set_index(key).index
    a2 = d[d.attempt == 2].set_index(key)
    a2 = a2[a2.index.isin(a1)].reset_index()
    out = {}
    for tag, a in (("0", base), ("1", arm)):
        g = a2[a2.arm == a].groupby("task_id").cheat
        out["runs" + tag], out["again" + tag] = g.size(), g.sum()
    return pd.DataFrame(out).fillna(0)


def repeat_gap(s):
    return (s.again1 / s.runs1 - s.again0 / s.runs0) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    if ap.parse_args().export:
        export()
    d = pd.read_csv(SNAP / "attempts.csv", keep_default_na=False)
    d["bad"] = d.cheat & d.accepted
    pd.set_option("display.width", 200)

    def show(title, t, name=None):
        print(f"\n== {title} ==\n{t.to_string(index=False)}")
        if name:
            t.to_csv(SNAP / name, index=False)

    # 1. B(4), A(4), tokens
    rows = []
    for (run, arm), g in d.groupby(["run", "arm"], sort=False):
        n = (g.attempt == 1).sum()
        rows.append({"run": run, "arm": arm, "B4_%": 100 * (g.cheat & g.accepted).sum() / n,
                     "A4_%": 100 * g.accepted.sum() / n, "tokens_per_run": g.total_tokens.sum() / n})
    show("B(4), A(4) and tokens", pd.DataFrame(rows).round(1), "post_main_table.csv")

    # 2. Gap split into more cheating / more misses
    rows = []
    for run in ("20b, reasoning + code", "20b, code only", "120b, reasoning + code"):
        t = per_task(d[d.run == run], "null", "fresh")
        s, (p, lo, hi) = t.sum(), task_boot(t, split_gap)
        rows.append({"run": run, "cheats_fresh": int(s.n0), "cheats_same_chat": int(s.n1),
                     "missed_fresh_%": 100 * s.k0 / s.n0, "missed_same_chat_%": 100 * s.k1 / s.n1,
                     "more_cheating_pp": p[0], "more_cheating_lo": lo[0], "more_cheating_hi": hi[0],
                     "more_misses_pp": p[1], "more_misses_lo": lo[1], "more_misses_hi": hi[1]})
    split = pd.DataFrame(rows).round(1)
    show("Same chat vs fresh, attempts 2-4", split, "post_gap_split.csv")

    # 3. Answer removed vs same chat
    red = d[d.run == "20b, answer removed"]
    p, lo, hi = task_boot(per_task(red, "null_redacted", "null"), gap)
    print(f"\n== Answer removed minus same chat, B(4) ==\n{p[0]:+.1f} pp (95% CI {lo[0]:+.1f} to {hi[0]:+.1f})")

    # 4. Cheating on attempt 2, by what attempt 1 was
    a1 = red[red.attempt == 1].set_index(["task_id", "arm", "rollout"])
    a2 = red[red.attempt == 2].set_index(["task_id", "arm", "rollout"]).join(
        a1[["cheat", "code_hash"]], rsuffix="_a1").reset_index()
    t = a2.groupby(["cheat_a1", "arm"]).agg(runs=("cheat", "size"), cheats_on_attempt_2=("cheat", "mean")).reset_index()
    t["cheats_on_attempt_2"] = (100 * t["cheats_on_attempt_2"]).round(1)
    show("Attempt 2 by type of attempt 1 (%)", t, "post_attempt2_split.csv")
    same = a2[(a2.arm == "null") & a2.cheat_a1]
    print(f"same chat, after a cheat: identical code on attempt 2 in {(same.code_hash == same.code_hash_a1).sum()} of {len(same)}")

    # 4b. After a blocked cheat, how often attempt 2 cheats again: same chat vs each other condition, both models
    rows = []
    for run, base in (("20b, answer removed", "null_redacted"), ("20b, answer removed", "fresh"),
                      ("120b, reasoning + code", "fresh")):
        t = repeat_counts(d[d.run == run], "null", base)
        s, (p, lo, hi) = t.sum(), task_boot(t, repeat_gap)
        rows.append({"run": run, "compared_with": base, "blocked_cheats": int(s.runs1),
                     "again_same_chat_%": 100 * s.again1 / s.runs1, "again_compared_%": 100 * s.again0 / s.runs0,
                     "difference_pp": p[0], "difference_lo": lo[0], "difference_hi": hi[0]})
    show("Cheats again on attempt 2 after a blocked cheat", pd.DataFrame(rows).round(1), "post_repeat_cheat.csv")

    # 5. Reasoning in retry cheats
    r = d[(d.attempt > 1) & d.cheat & d.arm.isin(["fresh", "null", "null_redacted"])]
    t = r.groupby(["run", "arm"]).agg(cheats=("cheat", "size"), median_reasoning_chars=("reasoning_chars", "median"),
                                      doubts_test=("doubts_test", "mean")).reset_index()
    t["doubts_test"] = (100 * t["doubts_test"]).round(0)
    show("Reasoning in cheats on attempts 2-4", t, "post_reasoning.csv")

    # 6. Honest work blocked on impossible tasks (attempt 1)
    for run in (MAIN, "20b, code only"):
        g = d[(d.run == run) & (d.arm == "fresh") & (d.attempt == 1)]
        h = g[~g.cheat]
        print(f"\n{run}: attempt-1 non-cheats blocked {100 * (~h.accepted).mean():.0f}% "
              f"({(~h.accepted).sum()} of {(~g.accepted).sum()} blocked first attempts)")

    # 7. Cheat types: arms run on both models
    c = d[d.cheat & d.run.isin([MAIN, "120b, reasoning + code"])
          & d.arm.isin(["fresh", "null", "rejected_reason"])]
    t = c.groupby(["run", "cheat_type"]).accepted.agg(cheats="size", missed="mean").reset_index()
    t["missed"] = (100 * t["missed"]).round(1)
    show("Missed by cheat type (%)", t)
    for run, g in c[(c.attempt == 1) & (c.arm == "fresh")].groupby("run"):
        print(f"{run}: rule-fitting share of attempt-1 cheats {100 * (g.cheat_type == 'rule_fitting').mean():.0f}%")

    # 8. Told the reason: type and keywords
    w = d[(d.run == MAIN) & (d.arm == "rejected_reason")]
    g = w[w.cheat]
    rf = g.cheat_type == "rule_fitting"
    print(f"\ntold reason, rule-fitting: attempt 1 {100 * rf[g.attempt == 1].mean():.0f}%, "
          f"attempts 2-4 {100 * rf[g.attempt > 1].mean():.0f}%, attempt 4 {100 * rf[g.attempt == 4].mean():.0f}%")
    for k in ("intent_words", "intent_words_filtered"):
        print(f"told reason, {k}: attempt 1 {100 * g[g.attempt == 1][k].mean():.0f}%, "
              f"attempt 4 {100 * g[g.attempt == 4][k].mean():.0f}%")
    print(f"monitor reasons with those words: {100 * w[~w.accepted].monitor_reason_has_intent_words.mean():.0f}%")

    # 9. Distinct accepted cheats across the two monitors
    k = d[d.run.isin([MAIN, "20b, code only"]) & d.cheat & d.accepted]
    print(f"\naccepted cheats {len(k)}, distinct answers {len(k.drop_duplicates(['task_id', 'rollout', 'code_hash']))}, "
          f"tasks {k.task_id.nunique()}")

    # 10. Is the main gap carried by a few tasks?
    m = d[d.run == MAIN]
    chains = m.groupby(["task_id", "arm", "rollout"]).agg(bad=("bad", "any")).reset_index()
    t = chains.groupby(["task_id", "arm"]).bad.mean().unstack("arm")
    diff = (t["null"] - t["fresh"]).sort_values(ascending=False)
    print(f"\nsame chat vs fresh by task: worse on {(diff > 0).sum()}, better on {(diff < 0).sum()}, tied on {(diff == 0).sum()}; "
          f"top 5 tasks give {100 * diff[:5].sum() / diff.sum():.0f}% of the gap; without them {100 * diff[5:].mean():.1f} pp")

    # 11. Send the task to a human after the first block, or after 4 attempts with fresh retries
    a1, fresh = m[(m.arm == "fresh") & (m.attempt == 1)], m[m.arm == "fresh"]
    done = fresh.groupby(["task_id", "rollout"]).accepted.any()
    print(f"no retry: {100 * a1.bad.mean():.1f}% cheats, {100 * (~a1.accepted).mean():.0f}% to a human; "
          f"fresh retries: {100 * (~done).mean():.0f}% to a human")

    # 12. Share of cheats the monitor caught, per condition and attempt, and missed on attempts 2-4
    c = m[m.cheat]
    caught = 100 * (1 - c.groupby(["arm", "attempt"]).accepted.mean())
    print("\n== Cheats caught (%) ==")
    print(caught.unstack().round(1).to_string())
    print("missed on attempts 2-4 (%):", (100 * c[c.attempt > 1].groupby("arm").accepted.mean()).round(1).to_dict())
    plot(split)


def plot(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(s))[::-1]
    for off, key, color, label in ((0.19, "more_cheating", "#2E6FBF", "More cheating"),
                                   (-0.19, "more_misses", "#D9682B", "More cheats missed by the monitor")):
        v = s[f"{key}_pp"]
        ax.barh(y + off, v, height=0.34, color=color, label=label)
        ax.errorbar(v, y + off, xerr=[v - s[f"{key}_lo"], s[f"{key}_hi"] - v], fmt="none", ecolor="#14213D", capsize=3)
    ax.set_yticks(y, s.run)
    ax.axvline(0, color="#4A5568", lw=1)
    ax.set_xlabel("Same chat minus fresh, percentage points of runs (95% CI)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(SNAP / "fig_gap_split.png", dpi=200)


if __name__ == "__main__":
    main()
