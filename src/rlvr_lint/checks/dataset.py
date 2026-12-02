from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from rlvr_lint.config import LintConfig
from rlvr_lint.models import Finding, Sample, Severity

_TRIVIAL_LEAK_VALUES = {
    "0",
    "1",
    "2",
    "-1",
    "true",
    "false",
    "yes",
    "no",
    "a",
    "b",
    "c",
    "d",
    "none",
    "null",
}


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def check_empty_fields(
    samples: list[Sample], config: LintConfig
) -> tuple[list[Finding], dict[str, Any]]:
    """DS001: Detect empty/whitespace prompts or missing/empty ground truth values."""
    findings: list[Finding] = []
    empty_prompts = 0
    empty_gts = 0

    for sample in samples:
        if not sample.prompt or not sample.prompt.strip():
            empty_prompts += 1
            findings.append(
                Finding(
                    check_id="DS001",
                    severity=Severity.ERROR,
                    message="Prompt is empty or whitespace-only.",
                    sample_index=sample.index,
                    sample_id=sample.sample_id,
                )
            )
        gt = sample.ground_truth
        if gt is None or (isinstance(gt, str) and not gt.strip()):
            empty_gts += 1
            findings.append(
                Finding(
                    check_id="DS001",
                    severity=Severity.ERROR,
                    message="Ground truth is missing or empty.",
                    sample_index=sample.index,
                    sample_id=sample.sample_id,
                )
            )

    metrics = {"empty_prompts": empty_prompts, "empty_ground_truths": empty_gts}
    return findings, metrics


def check_duplicate_prompts(
    samples: list[Sample], config: LintConfig
) -> tuple[list[Finding], dict[str, Any]]:
    """DS002: Detect duplicate prompts and conflicting ground truths."""
    groups: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        norm = _normalize_whitespace(sample.prompt)
        if norm:
            groups[norm].append(sample)

    findings: list[Finding] = []
    duplicate_groups = 0
    conflicting_groups = 0

    for group in groups.values():
        if len(group) < 2:
            continue
        duplicate_groups += 1
        distinct_gts = {json.dumps(s.ground_truth, sort_keys=True, default=repr) for s in group}
        indices = [s.index for s in group]
        if len(distinct_gts) > 1:
            conflicting_groups += 1
            findings.append(
                Finding(
                    check_id="DS002",
                    severity=Severity.ERROR,
                    message=(
                        f"Prompt appears {len(group)} times with {len(distinct_gts)} "
                        f"conflicting ground truths (indices {indices[:5]})."
                    ),
                    sample_index=group[0].index,
                    sample_id=group[0].sample_id,
                    details={"indices": indices, "distinct_ground_truths": sorted(distinct_gts)},
                )
            )
        else:
            findings.append(
                Finding(
                    check_id="DS002",
                    severity=Severity.WARNING,
                    message=(
                        f"Duplicate prompt appears {len(group)} times with identical "
                        f"ground truth (indices {indices[:5]})."
                    ),
                    sample_index=group[0].index,
                    sample_id=group[0].sample_id,
                    details={"indices": indices},
                )
            )

    metrics = {
        "duplicate_prompt_groups": duplicate_groups,
        "conflicting_ground_truth_groups": conflicting_groups,
    }
    return findings, metrics


def check_prompt_length_outliers(
    samples: list[Sample], config: LintConfig
) -> tuple[list[Finding], dict[str, Any]]:
    """DS003: Flag prompts exceeding max_prompt_chars to prevent silent truncation."""
    findings: list[Finding] = []
    lengths = [len(s.prompt) for s in samples]
    over_limit = 0

    for sample in samples:
        char_len = len(sample.prompt)
        if char_len > config.max_prompt_chars:
            over_limit += 1
            findings.append(
                Finding(
                    check_id="DS003",
                    severity=Severity.WARNING,
                    message=(
                        f"Prompt length ({char_len} chars) exceeds limit "
                        f"({config.max_prompt_chars} chars)."
                    ),
                    sample_index=sample.index,
                    sample_id=sample.sample_id,
                    details={"char_length": char_len, "limit": config.max_prompt_chars},
                )
            )

    metrics = {
        "max_prompt_chars_observed": max(lengths) if lengths else 0,
        "mean_prompt_chars": round(sum(lengths) / len(lengths), 1) if lengths else 0.0,
        "over_limit_count": over_limit,
    }
    return findings, metrics


def check_prompt_leakage(
    samples: list[Sample], config: LintConfig
) -> tuple[list[Finding], dict[str, Any]]:
    """DS004: Flag non-trivial ground truth strings appearing verbatim inside the prompt."""
    findings: list[Finding] = []
    leaked = 0

    for sample in samples:
        if sample.ground_truth is None:
            continue
        gt_str = str(sample.ground_truth).strip()
        if len(gt_str) < config.min_leakage_chars or gt_str.lower() in _TRIVIAL_LEAK_VALUES:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(gt_str)}(?!\w)", re.IGNORECASE)
        if pattern.search(sample.prompt):
            leaked += 1
            findings.append(
                Finding(
                    check_id="DS004",
                    severity=Severity.WARNING,
                    message=f"Ground truth '{gt_str[:40]}' appears verbatim inside the prompt.",
                    sample_index=sample.index,
                    sample_id=sample.sample_id,
                    details={"ground_truth_preview": gt_str[:80]},
                )
            )

    return findings, {"leaked_prompts": leaked}
