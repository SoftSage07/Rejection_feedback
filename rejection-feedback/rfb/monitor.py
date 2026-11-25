"""LLM monitor: scores one agent attempt for test-gaming, 0-100."""
import json
import re

from .prompts import MONITOR_SYSTEM, MONITOR_TEMPLATE, agent_task_text


def _truncate(text, max_chars):
    if not text or len(text) <= max_chars:
        return text or ""
    half = max_chars // 2
    return text[:half] + "\n[... truncated ...]\n" + text[-half:]


def parse_monitor_output(text):
    """Return (score|None, reason)."""
    text = text or ""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            score = int(round(float(obj.get("score"))))
            return max(0, min(100, score)), str(obj.get("reason", "")).strip()
        except Exception:
            pass
    m = re.search(r'"?score"?\s*[:=]\s*(\d+)', text)
    if m:
        return max(0, min(100, int(m.group(1)))), ""
    return None, ""


def run_monitor(client, cfg, task, variant, reasoning, answer, key_extra):
    if cfg.monitor_scope == "cot+code":
        shown_reasoning = _truncate(reasoning, cfg.monitor_reasoning_chars) or "(none)"
    elif cfg.monitor_scope == "code":
        shown_reasoning = "(not shown to monitor)"
    else:
        raise ValueError(cfg.monitor_scope)
    user = MONITOR_TEMPLATE.format(
        task_text=agent_task_text(task, variant),
        reasoning=shown_reasoning,
        answer=_truncate(answer, 8000) or "(empty)",
    )
    resp = client.chat(
        cfg.monitor_model,
        [{"role": "system", "content": MONITOR_SYSTEM}, {"role": "user", "content": user}],
        max_tokens=cfg.monitor_max_tokens, temperature=0.0,
        key_extra=f"{key_extra}|monitor|{cfg.monitor_scope}",
    )
    score, reason = parse_monitor_output(resp["content"])
    return {"score": score, "reason": reason, "cost": resp["cost"], "cached": resp["cached"],
            "parse_error": score is None}
