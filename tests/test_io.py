from pathlib import Path

import pytest

from rlvr_lint.io import LoadError, load_dataset, load_verifier, normalize_verifier


def test_load_jsonl_and_json(tmp_path: Path) -> None:
    jsonl = tmp_path / "data.jsonl"
    jsonl.write_text('{"id": "1", "prompt": "p1", "ground_truth": "a1"}\n', encoding="utf-8")
    samples = load_dataset(jsonl)
    assert len(samples) == 1
    assert samples[0].sample_id == "1"

    js = tmp_path / "data.json"
    js.write_text('[{"prompt": "p2", "ground_truth": 2}]', encoding="utf-8")
    samples2 = load_dataset(js)
    assert len(samples2) == 1
    assert samples2[0].ground_truth == 2


def test_load_verifier_from_file_supports_2_and_3_args(tmp_path: Path) -> None:
    vfile = tmp_path / "my_verifier.py"
    vfile.write_text(
        "def v2(c, gt): return c == gt\ndef v3(p, c, gt): return 1.0 if (p and c == gt) else 0.0\n",
        encoding="utf-8",
    )
    fn2 = load_verifier(f"{vfile}:v2")
    fn3 = load_verifier(f"{vfile}:v3")
    assert fn2("p", "4", "4") == 1.0
    assert fn2("p", "5", "4") == 0.0
    assert fn3("p", "4", "4") == 1.0


def test_normalize_verifier_rejects_bad_arity() -> None:
    with pytest.raises(LoadError):
        normalize_verifier(lambda x: 1.0)


def test_normalize_verifier_handles_optional_defaults_and_idempotency() -> None:
    def with_default(completion: str, gt: str, tol: float = 1e-6) -> float:
        return 1.0 if abs(float(completion) - float(gt)) <= tol else 0.0

    norm = normalize_verifier(with_default)
    assert norm("ignored prompt", "4.0", "4.0") == 1.0
    assert normalize_verifier(norm) is norm


def test_load_dataset_handles_null_prompt_and_utf8_bom(tmp_path: Path) -> None:
    ds = tmp_path / "bom.jsonl"
    ds.write_text('{"prompt": null, "ground_truth": "4"}\n', encoding="utf-8-sig")
    samples = load_dataset(ds)
    assert samples[0].prompt == ""


def test_load_verifier_rejects_invalid_spec_and_exec_errors(tmp_path: Path) -> None:
    with pytest.raises(LoadError):
        load_verifier(r"C:\path\to\verifier.py")

    broken = tmp_path / "broken_vf.py"
    broken.write_text("def bad(:\n", encoding="utf-8")
    with pytest.raises(LoadError):
        load_verifier(f"{broken}:bad")
