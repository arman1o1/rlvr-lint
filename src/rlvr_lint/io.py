from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rlvr_lint.config import LintConfig
from rlvr_lint.models import NormalizedVerifier, Sample


class LoadError(RuntimeError):
    """Raised when a dataset or verifier callable cannot be loaded."""


def load_dataset(path: str | Path, config: LintConfig | None = None) -> list[Sample]:
    """Load a JSONL or JSON array dataset into normalized Sample objects."""
    cfg = config or LintConfig()
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise LoadError(f"Dataset file not found: {dataset_path}")

    raw_rows: list[dict[str, Any]]
    suffix = dataset_path.suffix.lower()
    try:
        text = dataset_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise LoadError(f"Could not read dataset file {dataset_path}: {exc}") from exc

    try:
        if suffix == ".jsonl":
            raw_rows = []
            for line_no, line in enumerate(text.splitlines(), start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise LoadError(f"Line {line_no} in {dataset_path} is not a JSON object.")
                raw_rows.append(obj)
        elif suffix == ".json":
            parsed = json.loads(text)
            if not isinstance(parsed, list) or not all(isinstance(x, dict) for x in parsed):
                raise LoadError(f"{dataset_path} must contain a JSON array of objects.")
            raw_rows = parsed
        else:
            raise LoadError(f"Unsupported dataset format '{suffix}'. Expected '.jsonl' or '.json'.")
    except json.JSONDecodeError as exc:
        raise LoadError(f"Invalid JSON in {dataset_path}: {exc}") from exc

    samples: list[Sample] = []
    reserved = {cfg.prompt_key, cfg.ground_truth_key, cfg.id_key, cfg.reference_key}
    for idx, row in enumerate(raw_rows):
        prompt_val = row.get(cfg.prompt_key, "")
        if prompt_val is None:
            prompt = ""
        elif isinstance(prompt_val, str):
            prompt = prompt_val
        else:
            prompt = str(prompt_val)
        gt = row.get(cfg.ground_truth_key)
        raw_id = row.get(cfg.id_key)
        sample_id = str(raw_id) if raw_id is not None else None
        raw_ref = row.get(cfg.reference_key)
        ref_completion = str(raw_ref) if raw_ref is not None else None
        metadata = {k: v for k, v in row.items() if k not in reserved}
        samples.append(
            Sample(
                index=idx,
                prompt=prompt,
                ground_truth=gt,
                sample_id=sample_id,
                reference_completion=ref_completion,
                metadata=metadata,
            )
        )
    return samples


def normalize_verifier(fn: Callable[..., Any]) -> NormalizedVerifier:
    """Adapt a 2-arg (completion, ground_truth) or 3-arg (prompt, completion, ground_truth)
    verifier into a uniform (prompt, completion, ground_truth) -> float callable.
    """
    if getattr(fn, "_rlvr_lint_normalized", False):
        return fn  # type: ignore[return-value]

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError) as exc:
        raise LoadError(
            f"Could not inspect signature of verifier '{getattr(fn, '__name__', fn)}': {exc}"
        ) from exc

    required_kwonly = [
        p.name
        for p in sig.parameters.values()
        if p.kind == inspect.Parameter.KEYWORD_ONLY and p.default is inspect.Parameter.empty
    ]
    if required_kwonly:
        raise LoadError(
            f"Verifier '{getattr(fn, '__name__', fn)}' has unsupported required keyword-only "
            f"parameters: {required_kwonly}."
        )

    positional = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    required_pos = sum(1 for p in positional if p.default is inspect.Parameter.empty)
    max_pos = len(positional)

    if required_pos > 3 or (not has_varargs and max_pos < 2):
        raise LoadError(
            f"Verifier '{getattr(fn, '__name__', fn)}' must accept 2 args "
            f"(completion, ground_truth) or 3 args (prompt, completion, ground_truth); "
            f"got {required_pos} required / {max_pos} positional."
        )

    pass_three = required_pos == 3 or (required_pos < 2 and (has_varargs or max_pos >= 3))

    def _wrapped(prompt: str, completion: str, ground_truth: Any) -> float:
        raw = fn(prompt, completion, ground_truth) if pass_three else fn(completion, ground_truth)
        if isinstance(raw, bool):
            return 1.0 if raw else 0.0
        if isinstance(raw, (int, float)):
            return float(raw)
        raise TypeError(
            f"Verifier returned unsupported type {type(raw).__name__!r}; "
            "expected float, int, or bool."
        )

    _wrapped._rlvr_lint_normalized = True  # type: ignore[attr-defined]
    return _wrapped


def load_verifier(spec: str) -> NormalizedVerifier:
    """Load a verifier callable from 'module.path:func' or 'path/to/file.py:func'."""
    if ":" not in spec:
        raise LoadError(
            f"Invalid verifier spec '{spec}'. "
            "Expected 'module.path:func' or 'path/to/file.py:func'."
        )
    target, attr = spec.rsplit(":", 1)
    if not target or not attr or not attr.isidentifier():
        raise LoadError(
            f"Invalid verifier spec '{spec}'. "
            "Expected 'module.path:func' or 'path/to/file.py:func'."
        )

    target_path = Path(target)
    if target.endswith(".py") or target_path.is_file():
        if not target_path.is_file():
            raise LoadError(f"Verifier file not found: {target_path}")
        module_name = f"_rlvr_lint_user_verifier_{target_path.stem}"
        mod_spec = importlib.util.spec_from_file_location(module_name, target_path)
        if mod_spec is None or mod_spec.loader is None:
            raise LoadError(f"Could not load Python module from {target_path}")
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[module_name] = module
        try:
            mod_spec.loader.exec_module(module)
        except Exception as exc:
            sys.modules.pop(module_name, None)
            raise LoadError(f"Could not execute verifier file '{target_path}': {exc}") from exc
    else:
        try:
            module = importlib.import_module(target)
        except Exception as exc:
            raise LoadError(f"Could not import verifier module '{target}': {exc}") from exc

    fn = getattr(module, attr, None)
    if fn is None or not callable(fn):
        raise LoadError(f"Attribute '{attr}' in '{target}' is missing or not callable.")
    return normalize_verifier(fn)
