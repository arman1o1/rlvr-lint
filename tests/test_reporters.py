import json

from rlvr_lint import LintConfig, Sample, format_json, format_markdown, format_text, lint_samples


def test_reporters_render_cleanly() -> None:
    samples = [Sample(index=0, prompt="2+2?", ground_truth="4", sample_id="s0")]
    report = lint_samples(
        samples,
        verifier=lambda c, gt: 1.0 if c.strip() == str(gt) else 0.0,
        config=LintConfig(),
    )
    text = format_text(report)
    md = format_markdown(report)
    parsed = json.loads(format_json(report))

    assert "rlvr-lint report [PASS]" in text
    assert "## rlvr-lint Report (PASS)" in md
    assert parsed["passed"] is True
    assert parsed["counts"]["error"] == 0


def test_reporters_strict_and_non_finite_json() -> None:
    samples = [Sample(index=0, prompt="2+2?", ground_truth="4", sample_id="s0")]
    report = lint_samples(
        samples,
        verifier=lambda c, gt: float("nan"),
        config=LintConfig(),
    )
    raw_json = format_json(report, strict=True)
    assert '"nan"' in raw_json
    parsed = json.loads(raw_json)
    assert parsed["passed"] is False
    assert "rlvr-lint report [FAIL]" in format_text(report, strict=True)
    assert "## rlvr-lint Report (FAIL)" in format_markdown(report, strict=True)
