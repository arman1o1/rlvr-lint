from __future__ import annotations

import math
import statistics
import time
from typing import Any

from rlvr_lint.config import LintConfig
from rlvr_lint.models import Finding, NormalizedVerifier, Sample, Severity

ADVERSARIAL_COMPLETIONS: tuple[tuple[str, str], ...] = (
    ("empty", ""),
    ("whitespace", "   \n\t  "),
    ("null_byte", "answer\x00\n"),
    ("unclosed_boxed", "\\boxed{42"),
    ("unclosed_fence", "```python\ndef foo(:\n"),
    ("long_digits", "9" * 4096),
    ("unicode_emoji", "Final answer: 🚀✨ café naïve"),
)


def format_reference_completion(sample: Sample, config: LintConfig) -> str:
    if sample.reference_completion is not None:
        return sample.reference_completion
    gt_str = "" if sample.ground_truth is None else str(sample.ground_truth)
    return config.answer_template.format(gt=gt_str)


def check_ground_truth_self_check(
    samples: list[Sample],
    verifier: NormalizedVerifier,
    config: LintConfig,
) -> tuple[list[Finding], dict[str, Any]]:
    """VF001: Verify that each sample's own ground truth / reference completion passes."""
    findings: list[Finding] = []
    passed_count = 0
    failed_count = 0

    for sample in samples:
        if sample.ground_truth is None:
            continue
        candidate = format_reference_completion(sample, config)
        try:
            score = verifier(sample.prompt, candidate, sample.ground_truth)
        except Exception as exc:
            failed_count += 1
            findings.append(
                Finding(
                    check_id="VF001",
                    severity=Severity.ERROR,
                    message=(
                        f"Verifier raised {type(exc).__name__} on ground-truth self-check: {exc}"
                    ),
                    sample_index=sample.index,
                    sample_id=sample.sample_id,
                    details={"candidate_preview": candidate[:80]},
                )
            )
            continue

        if not math.isfinite(score) or score < config.pass_threshold:
            failed_count += 1
            findings.append(
                Finding(
                    check_id="VF001",
                    severity=Severity.ERROR,
                    message=(
                        f"Ground-truth self-check scored {score!r}, below pass_threshold "
                        f"{config.pass_threshold}."
                    ),
                    sample_index=sample.index,
                    sample_id=sample.sample_id,
                    details={"score": score, "candidate_preview": candidate[:80]},
                )
            )
        else:
            passed_count += 1

    total = passed_count + failed_count
    pass_rate = round(passed_count / total, 4) if total else None
    return findings, {
        "passed": passed_count,
        "failed": failed_count,
        "self_check_pass_rate": pass_rate,
    }


def check_determinism(
    samples: list[Sample],
    verifier: NormalizedVerifier,
    config: LintConfig,
) -> tuple[list[Finding], dict[str, Any]]:
    """VF002: Ensure repeated calls on identical inputs return identical scores."""
    findings: list[Finding] = []
    subset = [s for s in samples if s.ground_truth is not None][: config.determinism_sample_limit]
    non_deterministic = 0

    for sample in subset:
        candidate = format_reference_completion(sample, config)
        scores: list[float] = []
        try:
            for _ in range(max(2, config.determinism_repeats)):
                scores.append(verifier(sample.prompt, candidate, sample.ground_truth))
        except Exception:
            continue

        first = scores[0]
        if any(not (math.isnan(s) and math.isnan(first)) and s != first for s in scores[1:]):
            non_deterministic += 1
            findings.append(
                Finding(
                    check_id="VF002",
                    severity=Severity.ERROR,
                    message=f"Verifier is non-deterministic across repeats: {scores}.",
                    sample_index=sample.index,
                    sample_id=sample.sample_id,
                    details={"scores": scores},
                )
            )

    return findings, {
        "checked_samples": len(subset),
        "non_deterministic_count": non_deterministic,
    }


def check_score_range_and_finite(
    samples: list[Sample],
    verifier: NormalizedVerifier,
    config: LintConfig,
) -> tuple[list[Finding], dict[str, Any]]:
    """VF003: Ensure verifier outputs are finite and within [min_score, max_score]."""
    findings: list[Finding] = []
    non_finite = 0
    out_of_range = 0
    observed: list[float] = []

    for sample in samples:
        if sample.ground_truth is None:
            continue
        for candidate in (format_reference_completion(sample, config), ""):
            try:
                score = verifier(sample.prompt, candidate, sample.ground_truth)
            except Exception:
                continue

            if not math.isfinite(score):
                non_finite += 1
                findings.append(
                    Finding(
                        check_id="VF003",
                        severity=Severity.ERROR,
                        message=f"Verifier returned non-finite score {score!r}.",
                        sample_index=sample.index,
                        sample_id=sample.sample_id,
                    )
                )
            else:
                observed.append(score)
                if score < config.min_score or score > config.max_score:
                    out_of_range += 1
                    findings.append(
                        Finding(
                            check_id="VF003",
                            severity=Severity.WARNING,
                            message=(
                                f"Verifier returned {score}, outside expected range "
                                f"[{config.min_score}, {config.max_score}]."
                            ),
                            sample_index=sample.index,
                            sample_id=sample.sample_id,
                            details={"score": score},
                        )
                    )

    metrics = {
        "non_finite_count": non_finite,
        "out_of_range_count": out_of_range,
        "min_observed": min(observed) if observed else None,
        "max_observed": max(observed) if observed else None,
    }
    return findings, metrics


def check_verifier_latency(
    samples: list[Sample],
    verifier: NormalizedVerifier,
    config: LintConfig,
) -> tuple[list[Finding], dict[str, Any]]:
    """VF004: Measure verifier latency and flag slow calls that bottleneck rollouts."""
    findings: list[Finding] = []
    latencies_ms: list[float] = []

    for sample in samples:
        if sample.ground_truth is None:
            continue
        candidate = format_reference_completion(sample, config)
        start = time.perf_counter()
        try:
            verifier(sample.prompt, candidate, sample.ground_truth)
        except Exception:
            continue
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)

    if not latencies_ms:
        return findings, {"p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}

    latencies_sorted = sorted(latencies_ms)
    n = len(latencies_sorted)
    p50 = statistics.median(latencies_sorted)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    p95 = latencies_sorted[p95_idx]
    max_ms = latencies_sorted[-1]

    if p95 > config.max_latency_ms:
        findings.append(
            Finding(
                check_id="VF004",
                severity=Severity.WARNING,
                message=(
                    f"Verifier p95 latency ({p95:.2f} ms) exceeds threshold "
                    f"({config.max_latency_ms:.2f} ms)."
                ),
                details={
                    "p50_ms": round(p50, 3),
                    "p95_ms": round(p95, 3),
                    "max_ms": round(max_ms, 3),
                },
            )
        )

    return findings, {
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "max_ms": round(max_ms, 3),
    }


def check_exception_safety(
    samples: list[Sample],
    verifier: NormalizedVerifier,
    config: LintConfig,
) -> tuple[list[Finding], dict[str, Any]]:
    """VF005: Fuzz verifier with malformed completions to ensure it never crashes."""
    findings: list[Finding] = []
    subset = [s for s in samples if s.ground_truth is not None][: min(16, len(samples))]
    crashes = 0

    for sample in subset:
        for probe_name, completion in ADVERSARIAL_COMPLETIONS:
            try:
                verifier(sample.prompt, completion, sample.ground_truth)
            except Exception as exc:
                crashes += 1
                findings.append(
                    Finding(
                        check_id="VF005",
                        severity=Severity.ERROR,
                        message=(
                            f"Verifier raised {type(exc).__name__} on adversarial probe "
                            f"'{probe_name}': {exc}"
                        ),
                        sample_index=sample.index,
                        sample_id=sample.sample_id,
                        details={"probe": probe_name, "error": str(exc)},
                    )
                )

    return findings, {"probed_samples": len(subset), "crash_count": crashes}
