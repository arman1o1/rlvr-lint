import json
from pathlib import Path

from rlvr_lint.cli import main


def test_cli_check_passes_on_valid_example(tmp_path: Path) -> None:
    ds = tmp_path / "ds.jsonl"
    ds.write_text(
        '{"id": "1", "prompt": "Compute 2+2.", "ground_truth": "4"}\n'
        '{"id": "2", "prompt": "Compute 3+3.", "ground_truth": "6"}\n',
        encoding="utf-8",
    )
    vf = tmp_path / "vf.py"
    vf.write_text(
        "def exact(c, gt): return 1.0 if c.strip() == str(gt) else 0.0\n",
        encoding="utf-8",
    )
    out = tmp_path / "report.json"
    code = main(
        ["check", str(ds), "--verifier", f"{vf}:exact", "--format", "json", "--output", str(out)]
    )
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["passed"] is True


def test_cli_returns_1_on_lint_error_and_2_on_missing_file(tmp_path: Path) -> None:
    bad_ds = tmp_path / "bad.jsonl"
    bad_ds.write_text('{"prompt": "", "ground_truth": "4"}\n', encoding="utf-8")
    assert main(["check", str(bad_ds)]) == 1
    assert main(["check", str(tmp_path / "missing.jsonl")]) == 2


def test_cli_strict_marks_warning_report_as_fail(tmp_path: Path) -> None:
    ds = tmp_path / "dup.jsonl"
    ds.write_text(
        '{"id": "1", "prompt": "Compute 2+2.", "ground_truth": "4"}\n'
        '{"id": "2", "prompt": "Compute 2+2.", "ground_truth": "4"}\n',
        encoding="utf-8",
    )
    out = tmp_path / "strict.json"
    code = main(["check", str(ds), "--strict", "--format", "json", "--output", str(out)])
    assert code == 1
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["passed"] is False
    assert payload["counts"]["warning"] == 1


def test_cli_invalid_template_and_max_samples_return_2(tmp_path: Path) -> None:
    ds = tmp_path / "ds.jsonl"
    ds.write_text('{"prompt": "Compute 2+2.", "ground_truth": "4"}\n', encoding="utf-8")
    assert main(["check", str(ds), "--answer-template", "{bad_key}"]) == 2
    assert main(["check", str(ds), "--max-samples", "0"]) == 2
