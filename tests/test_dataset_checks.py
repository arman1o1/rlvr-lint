from rlvr_lint.checks.dataset import (
    check_duplicate_prompts,
    check_empty_fields,
    check_prompt_leakage,
    check_prompt_length_outliers,
)
from rlvr_lint.config import LintConfig
from rlvr_lint.models import Sample, Severity


def test_ds001_flags_empty_prompt_and_ground_truth() -> None:
    samples = [
        Sample(index=0, prompt="   ", ground_truth="42"),
        Sample(index=1, prompt="Solve x=1", ground_truth=None),
        Sample(index=2, prompt="Valid prompt", ground_truth="ok"),
    ]
    findings, metrics = check_empty_fields(samples, LintConfig())
    assert len(findings) == 2
    assert all(f.check_id == "DS001" and f.severity is Severity.ERROR for f in findings)
    assert metrics == {"empty_prompts": 1, "empty_ground_truths": 1}


def test_ds002_distinguishes_duplicate_and_conflicting_ground_truth() -> None:
    samples = [
        Sample(index=0, prompt="What is 2+2?", ground_truth="4"),
        Sample(index=1, prompt="What   is   2+2?", ground_truth="4"),
        Sample(index=2, prompt="What is 3+3?", ground_truth="6"),
        Sample(index=3, prompt="What is 3+3?", ground_truth="7"),
    ]
    findings, metrics = check_duplicate_prompts(samples, LintConfig())
    assert metrics["duplicate_prompt_groups"] == 2
    assert metrics["conflicting_ground_truth_groups"] == 1
    severities = {f.severity for f in findings}
    assert severities == {Severity.WARNING, Severity.ERROR}


def test_ds003_flags_prompt_over_limit() -> None:
    cfg = LintConfig(max_prompt_chars=20)
    samples = [
        Sample(index=0, prompt="short", ground_truth="1"),
        Sample(index=1, prompt="x" * 25, ground_truth="2"),
    ]
    findings, metrics = check_prompt_length_outliers(samples, cfg)
    assert len(findings) == 1
    assert findings[0].check_id == "DS003"
    assert metrics["over_limit_count"] == 1


def test_ds004_flags_nontrivial_leakage_and_ignores_short_digits() -> None:
    samples = [
        Sample(index=0, prompt="Hint: the capital is Canberra.", ground_truth="Canberra"),
        Sample(index=1, prompt="Compute 1 + 0.", ground_truth="1"),
    ]
    findings, metrics = check_prompt_leakage(samples, LintConfig())
    assert len(findings) == 1
    assert findings[0].sample_index == 0
    assert metrics["leaked_prompts"] == 1
