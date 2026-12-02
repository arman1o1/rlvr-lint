from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    """Severity level for a lint finding."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass(slots=True)
class Sample:
    """Normalized representation of a single RLVR dataset example."""

    index: int
    prompt: str
    ground_truth: Any
    sample_id: str | None = None
    reference_completion: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Finding:
    """A single diagnostic emitted by a lint check."""

    check_id: str
    severity: Severity
    message: str
    sample_index: int | None = None
    sample_id: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "severity": self.severity.value,
            "message": self.message,
            "sample_index": self.sample_index,
            "sample_id": self.sample_id,
            "details": self.details,
        }


@dataclass(slots=True)
class CheckSummary:
    """Execution summary for a single check rule."""

    check_id: str
    name: str
    passed: bool
    error_count: int
    warning_count: int
    info_count: int
    duration_ms: float
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "name": self.name,
            "passed": self.passed,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "info_count": self.info_count,
            "duration_ms": round(self.duration_ms, 3),
            "metrics": self.metrics,
        }


@dataclass(slots=True)
class LintReport:
    """Complete output of an rlvr-lint run."""

    dataset_path: str | None
    verifier_spec: str | None
    total_samples: int
    evaluated_samples: int
    findings: list[Finding] = field(default_factory=list)
    summaries: list[CheckSummary] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity is Severity.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity is Severity.WARNING)

    @property
    def info_count(self) -> int:
        return sum(1 for f in self.findings if f.severity is Severity.INFO)

    def passed(self, strict: bool = False) -> bool:
        if self.error_count > 0:
            return False
        return not (strict and self.warning_count > 0)

    def to_dict(self, *, strict: bool = False) -> dict[str, Any]:
        return {
            "dataset_path": self.dataset_path,
            "verifier_spec": self.verifier_spec,
            "total_samples": self.total_samples,
            "evaluated_samples": self.evaluated_samples,
            "passed": self.passed(strict=strict),
            "counts": {
                "error": self.error_count,
                "warning": self.warning_count,
                "info": self.info_count,
            },
            "summaries": [s.to_dict() for s in self.summaries],
            "findings": [f.to_dict() for f in self.findings],
        }


NormalizedVerifier = Callable[[str, str, Any], float]
