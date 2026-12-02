import math
import time

from rlvr_lint.checks.verifier import (
    check_determinism,
    check_exception_safety,
    check_ground_truth_self_check,
    check_score_range_and_finite,
    check_verifier_latency,
)
from rlvr_lint.config import LintConfig
from rlvr_lint.io import normalize_verifier
from rlvr_lint.models import Sample, Severity


def _good_verifier(prompt: str, completion: str, gt: str) -> float:
    return 1.0 if completion.strip() == f"\\boxed{{{gt}}}" else 0.0


def test_vf001_self_check_passes_with_template_and_fails_without() -> None:
    samples = [Sample(index=0, prompt="2+2?", ground_truth="4")]
    v = normalize_verifier(_good_verifier)

    findings_ok, metrics_ok = check_ground_truth_self_check(
        samples, v, LintConfig(answer_template="\\boxed{{{gt}}}")
    )
    assert not findings_ok
    assert metrics_ok["self_check_pass_rate"] == 1.0

    findings_fail, metrics_fail = check_ground_truth_self_check(
        samples, v, LintConfig(answer_template="{gt}")
    )
    assert len(findings_fail) == 1
    assert findings_fail[0].check_id == "VF001"
    assert metrics_fail["failed"] == 1


def test_vf002_detects_non_determinism() -> None:
    counter = {"n": 0}

    def flaky(completion: str, gt: str) -> float:
        counter["n"] += 1
        return float(counter["n"] % 2)

    samples = [Sample(index=0, prompt="q", ground_truth="4")]
    findings, metrics = check_determinism(samples, normalize_verifier(flaky), LintConfig())
    assert len(findings) == 1
    assert findings[0].severity is Severity.ERROR
    assert metrics["non_deterministic_count"] == 1


def test_vf003_flags_nan_and_out_of_range() -> None:
    def bad_scores(completion: str, gt: str) -> float:
        return math.nan if completion == "" else 2.5

    samples = [Sample(index=0, prompt="q", ground_truth="4")]
    findings, metrics = check_score_range_and_finite(
        samples, normalize_verifier(bad_scores), LintConfig()
    )
    assert metrics["non_finite_count"] == 1
    assert metrics["out_of_range_count"] == 1
    assert {f.severity for f in findings} == {Severity.ERROR, Severity.WARNING}


def test_vf004_flags_slow_verifier() -> None:
    def slow(completion: str, gt: str) -> float:
        time.sleep(0.01)
        return 1.0

    samples = [Sample(index=0, prompt="q", ground_truth="4")]
    findings, metrics = check_verifier_latency(
        samples, normalize_verifier(slow), LintConfig(max_latency_ms=1.0)
    )
    assert len(findings) == 1
    assert findings[0].check_id == "VF004"
    assert metrics["p95_ms"] >= 5.0


def test_vf005_catches_crashing_verifier() -> None:
    def fragile(completion: str, gt: str) -> float:
        if "\\boxed{" in completion and "}" not in completion:
            raise ValueError("unclosed brace")
        return 0.0

    samples = [Sample(index=0, prompt="q", ground_truth="4")]
    findings, metrics = check_exception_safety(samples, normalize_verifier(fragile), LintConfig())
    assert metrics["crash_count"] == 1
    assert findings[0].check_id == "VF005"
