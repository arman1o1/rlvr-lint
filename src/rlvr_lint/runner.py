from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from rlvr_lint.checks.dataset import (
    check_duplicate_prompts,
    check_empty_fields,
    check_prompt_leakage,
    check_prompt_length_outliers,
)
from rlvr_lint.checks.exploit import (
    check_answer_stuffing,
    check_length_bias,
    check_synthetic_variance,
    check_trivial_exploits,
)
from rlvr_lint.checks.verifier import (
    check_determinism,
    check_exception_safety,
    check_ground_truth_self_check,
    check_score_range_and_finite,
    check_verifier_latency,
)
from rlvr_lint.config import LintConfig
from rlvr_lint.io import LoadError, load_dataset, load_verifier, normalize_verifier
from rlvr_lint.models import (
    CheckSummary,
    Finding,
    LintReport,
    NormalizedVerifier,
    Sample,
    Severity,
)


def _run_check(
    check_id: str,
    name: str,
    fn: Callable[[], tuple[list[Finding], dict[str, Any]]],
) -> tuple[list[Finding], CheckSummary]:
    start = time.perf_counter()
    findings, metrics = fn()
    duration_ms = (time.perf_counter() - start) * 1000.0
    errors = sum(1 for f in findings if f.severity is Severity.ERROR)
    warnings = sum(1 for f in findings if f.severity is Severity.WARNING)
    infos = sum(1 for f in findings if f.severity is Severity.INFO)
    summary = CheckSummary(
        check_id=check_id,
        name=name,
        passed=(errors == 0),
        error_count=errors,
        warning_count=warnings,
        info_count=infos,
        duration_ms=duration_ms,
        metrics=metrics,
    )
    return findings, summary


def lint_samples(
    samples: list[Sample],
    verifier: Callable[..., Any] | None = None,
    config: LintConfig | None = None,
    *,
    dataset_path: str | None = None,
    verifier_spec: str | None = None,
) -> LintReport:
    """Run dataset, verifier, and exploit lint checks on in-memory Sample objects."""
    cfg = config or LintConfig()
    if cfg.max_samples is not None and cfg.max_samples < 1:
        raise LoadError(f"max_samples must be >= 1; got {cfg.max_samples}.")
    try:
        cfg.answer_template.format(gt="")
    except (KeyError, ValueError, IndexError) as exc:
        raise LoadError(f"Invalid answer_template {cfg.answer_template!r}: {exc}") from exc

    evaluated = samples[: cfg.max_samples] if cfg.max_samples is not None else samples
    norm_verifier: NormalizedVerifier | None = (
        normalize_verifier(verifier) if verifier is not None else None
    )

    all_findings: list[Finding] = []
    summaries: list[CheckSummary] = []

    dataset_checks = [
        ("DS001", "empty-or-missing-fields", check_empty_fields),
        ("DS002", "duplicate-prompts", check_duplicate_prompts),
        ("DS003", "prompt-length-outliers", check_prompt_length_outliers),
        ("DS004", "prompt-leakage", check_prompt_leakage),
    ]
    for check_id, name, check_fn in dataset_checks:
        findings, summary = _run_check(check_id, name, lambda fn=check_fn: fn(evaluated, cfg))
        all_findings.extend(findings)
        summaries.append(summary)

    if norm_verifier is not None:
        verifier_checks = [
            ("VF001", "ground-truth-self-check", check_ground_truth_self_check),
            ("VF002", "verifier-determinism", check_determinism),
            ("VF003", "score-range-and-finite", check_score_range_and_finite),
            ("VF004", "verifier-latency", check_verifier_latency),
            ("VF005", "exception-safety", check_exception_safety),
            ("EX001", "trivial-exploits", check_trivial_exploits),
            ("EX002", "answer-stuffing", check_answer_stuffing),
            ("EX003", "length-bias", check_length_bias),
            ("EX004", "synthetic-variance", check_synthetic_variance),
        ]
        for check_id, name, check_fn in verifier_checks:
            findings, summary = _run_check(
                check_id,
                name,
                lambda fn=check_fn: fn(evaluated, norm_verifier, cfg),
            )
            all_findings.extend(findings)
            summaries.append(summary)

    return LintReport(
        dataset_path=dataset_path,
        verifier_spec=verifier_spec,
        total_samples=len(samples),
        evaluated_samples=len(evaluated),
        findings=all_findings,
        summaries=summaries,
    )


def lint_files(
    dataset_path: str,
    verifier_spec: str | None = None,
    config: LintConfig | None = None,
) -> LintReport:
    """Load dataset and optional verifier from disk/module path and run all checks."""
    cfg = config or LintConfig()
    samples = load_dataset(dataset_path, cfg)
    verifier = load_verifier(verifier_spec) if verifier_spec else None
    return lint_samples(
        samples,
        verifier=verifier,
        config=cfg,
        dataset_path=dataset_path,
        verifier_spec=verifier_spec,
    )
