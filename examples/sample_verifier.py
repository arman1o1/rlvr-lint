from __future__ import annotations

import re

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def boxed_exact_match(completion: str, ground_truth: str) -> float:
    """Extract the last \\boxed{...} span and compare normalized strings."""
    matches = _BOXED_RE.findall(completion)
    if not matches:
        return 0.0
    extracted = matches[-1].strip()
    return 1.0 if extracted == str(ground_truth).strip() else 0.0
