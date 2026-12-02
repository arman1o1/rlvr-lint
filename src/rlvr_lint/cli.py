from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rlvr_lint.config import LintConfig
from rlvr_lint.io import LoadError
from rlvr_lint.reporters import format_json, format_markdown, format_text
from rlvr_lint.runner import lint_files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rlvr-lint",
        description="Pre-flight linter for RLVR/GRPO datasets and verifier functions.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser(
        "check", help="Run pre-flight checks on a dataset and optional verifier."
    )
    check.add_argument("dataset", help="Path to a .jsonl or .json dataset file.")
    check.add_argument(
        "--verifier",
        default=None,
        help="Verifier callable as 'module.path:func' or 'path/to/file.py:func'.",
    )
    check.add_argument("--prompt-key", default="prompt", help="JSON key for prompts.")
    check.add_argument("--gt-key", default="ground_truth", help="JSON key for ground truth.")
    check.add_argument("--id-key", default="id", help="JSON key for sample IDs.")
    check.add_argument(
        "--reference-key",
        default="reference_completion",
        help="JSON key for optional reference completions.",
    )
    check.add_argument(
        "--answer-template",
        default="{gt}",
        help="Template wrapping ground truth for self-checks (e.g. '\\boxed{{{gt}}}').",
    )
    check.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Evaluate only the first N samples.",
    )
    check.add_argument(
        "--pass-threshold",
        type=float,
        default=0.5,
        help="Minimum score required for ground-truth self-check to pass.",
    )
    check.add_argument(
        "--exploit-threshold",
        type=float,
        default=0.5,
        help="Score at or above which a trivial/stuffing probe is flagged as an exploit.",
    )
    check.add_argument(
        "--max-latency-ms",
        type=float,
        default=50.0,
        help="p95 latency budget in milliseconds per verifier call.",
    )
    check.add_argument(
        "--format",
        choices=("text", "markdown", "json"),
        default="text",
        help="Output report format.",
    )
    check.add_argument(
        "--output",
        default=None,
        help="Optional file path to write the rendered report.",
    )
    check.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any warnings are emitted.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "check":
        cfg = LintConfig(
            prompt_key=args.prompt_key,
            ground_truth_key=args.gt_key,
            id_key=args.id_key,
            reference_key=args.reference_key,
            answer_template=args.answer_template,
            max_samples=args.max_samples,
            pass_threshold=args.pass_threshold,
            exploit_threshold=args.exploit_threshold,
            max_latency_ms=args.max_latency_ms,
            strict=args.strict,
        )
        try:
            report = lint_files(args.dataset, verifier_spec=args.verifier, config=cfg)
        except LoadError as exc:
            print(f"rlvr-lint error: {exc}", file=sys.stderr)
            return 2

        if args.format == "json":
            rendered = format_json(report, strict=cfg.strict)
        elif args.format == "markdown":
            rendered = format_markdown(report, strict=cfg.strict)
        else:
            rendered = format_text(report, strict=cfg.strict)

        if args.output:
            try:
                Path(args.output).write_text(rendered + "\n", encoding="utf-8")
            except OSError as exc:
                print(f"rlvr-lint error: {exc}", file=sys.stderr)
                return 2
        else:
            print(rendered)

        return 0 if report.passed(strict=cfg.strict) else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
