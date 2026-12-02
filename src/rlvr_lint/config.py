from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class LintConfig:
    """Configuration thresholds for dataset, verifier, and exploit checks."""

    # Dataset schema & limits
    prompt_key: str = "prompt"
    ground_truth_key: str = "ground_truth"
    id_key: str = "id"
    reference_key: str = "reference_completion"
    max_samples: int | None = None
    max_prompt_chars: int = 32_000
    min_leakage_chars: int = 4

    # Verifier contract thresholds
    answer_template: str = "{gt}"
    pass_threshold: float = 0.5
    exploit_threshold: float = 0.5
    min_score: float = 0.0
    max_score: float = 1.0
    determinism_repeats: int = 3
    determinism_sample_limit: int = 32
    max_latency_ms: float = 50.0
    length_bias_tolerance: float = 1e-6

    # Reporting / failure mode
    strict: bool = False
