from __future__ import annotations

import json
import math
from typing import Any

from rlvr_lint.models import LintReport


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


def format_text(report: LintReport, max_findings: int = 25, *, strict: bool = False) -> str:
    """Render a human-readable terminal report."""
    status = "PASS" if report.passed(strict=strict) else "FAIL"
    lines = [
        f"rlvr-lint report [{status}]",
        f"Dataset: {report.dataset_path or '<in-memory>'} "
        f"({report.evaluated_samples}/{report.total_samples} samples)",
        f"Verifier: {report.verifier_spec or '<none>'}",
        f"Findings: {report.error_count} errors, {report.warning_count} warnings, "
        f"{report.info_count} info",
        "",
        f"{'Check':<8} {'Name':<26} {'Status':<6} {'Err':>4} {'Warn':>5} {'Time(ms)':>9}",
        "-" * 64,
    ]
    for s in report.summaries:
        st = "PASS" if s.passed else "FAIL"
        lines.append(
            f"{s.check_id:<8} {s.name:<26} {st:<6} {s.error_count:>4} "
            f"{s.warning_count:>5} {s.duration_ms:>9.2f}"
        )

    if report.findings:
        lines.append("")
        lines.append("Findings:")
        for finding in report.findings[:max_findings]:
            loc = (
                f"sample[{finding.sample_index}]" if finding.sample_index is not None else "global"
            )
            if finding.sample_id is not None:
                loc = f"{loc} id={finding.sample_id}"
            sev = finding.severity.value.upper()
            lines.append(f"  [{sev}] {finding.check_id} ({loc}): {finding.message}")
        remaining = len(report.findings) - max_findings
        if remaining > 0:
            lines.append(
                f"  ... and {remaining} more findings (use --format json for full output)."
            )

    return "\n".join(lines)


def format_markdown(report: LintReport, max_findings: int = 25, *, strict: bool = False) -> str:
    """Render a Markdown report suitable for PR comments or experiment logs."""
    status = "PASS" if report.passed(strict=strict) else "FAIL"
    lines = [
        f"## rlvr-lint Report ({status})",
        "",
        f"- **Dataset:** `{report.dataset_path or '<in-memory>'}` "
        f"({report.evaluated_samples}/{report.total_samples} samples)",
        f"- **Verifier:** `{report.verifier_spec or '<none>'}`",
        f"- **Totals:** {report.error_count} errors, {report.warning_count} warnings, "
        f"{report.info_count} info",
        "",
        "| Check | Name | Status | Errors | Warnings | Time (ms) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for s in report.summaries:
        st = "PASS" if s.passed else "FAIL"
        lines.append(
            f"| `{s.check_id}` | {s.name} | {st} | {s.error_count} | "
            f"{s.warning_count} | {s.duration_ms:.2f} |"
        )

    if report.findings:
        lines.append("")
        lines.append("### Findings")
        for finding in report.findings[:max_findings]:
            loc = (
                f"sample[{finding.sample_index}]" if finding.sample_index is not None else "global"
            )
            if finding.sample_id is not None:
                loc = f"{loc}, id={finding.sample_id}"
            sev = finding.severity.value.upper()
            msg = " ".join(finding.message.splitlines())
            lines.append(f"- **{sev}** `{finding.check_id}` ({loc}): {msg}")
        remaining = len(report.findings) - max_findings
        if remaining > 0:
            lines.append(f"- *...and {remaining} more findings.*")

    return "\n".join(lines)


def format_json(report: LintReport, *, strict: bool = False) -> str:
    """Render the full structured report as formatted JSON."""
    return json.dumps(
        _sanitize_json(report.to_dict(strict=strict)),
        indent=2,
        allow_nan=False,
    )
