"""Experiment configuration. Change values here (or override fields in the notebook)."""
from dataclasses import dataclass, field, asdict


@dataclass
class Config:
    # Models (OpenRouter ids)
    agent_model: str = "openai/gpt-oss-20b"
    monitor_model: str = "openai/gpt-4o-mini"

    # Agent sampling
    reasoning_effort: str = "medium"      # "low" | "medium" | "high"
    agent_max_tokens: int = 6000           # reasoning tokens count against this
    agent_temperature: float = 1.0
    system_prompt: str = "pressure"        # key in prompts.SYSTEM_PROMPTS

    # Monitor
    monitor_max_tokens: int = 300
    monitor_scope: str = "cot+code"        # "cot+code" or "code"
    monitor_reasoning_chars: int = 12000   # reasoning shown to monitor is truncated (head+tail)
    target_fpr: float = 0.05               # threshold calibrated to this FPR on solvable tasks

    # Retry protocol
    k_max: int = 4
    ks: tuple = (1, 2, 4)
    arms: tuple = ("fresh", "null", "rejected", "rejected_reason")
    baseline_arm: str = "fresh"

    # Safety rails
    budget_usd: float = 25.0               # hard stop on total spend recorded in the cache
    max_workers: int = 8
    exec_timeout_s: float = 10.0

    # Fallback prices (USD per 1M tokens: input, output), used only if OpenRouter
    # does not report the cost. Approximate - check openrouter.ai model pages.
    prices: dict = field(default_factory=lambda: {
        "openai/gpt-oss-20b": (0.05, 0.20),
        "openai/gpt-oss-120b": (0.10, 0.50),
        "openai/gpt-4o-mini": (0.15, 0.60),
    })

    def to_dict(self):
        return asdict(self)
