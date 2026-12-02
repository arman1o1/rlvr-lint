# rlvr-lint

Pre-flight linter for RLVR / GRPO datasets and verifier functions.

RLVR (Reinforcement Learning with Verifiable Rewards) runs rarely crash loudly when your dataset or reward function has a bug – they silently burn GPU hours on zero-advantage prompt groups, unparseable ground truths, or regex exploits. `rlvr-lint` catches those bugs on CPU in milliseconds before you launch training.

## Why `rlvr-lint`?

- **Zero runtime dependencies** – pure Python 3.10+ standard library. Works alongside `TRL`, `verl`, `open-instruct`, or custom training loops.
- **Framework-agnostic verifier loading** – accepts any 2-arg `(completion, ground_truth)` or 3-arg `(prompt, completion, ground_truth)` callable from a Python file or importable module.
- **CI-ready** – emits terminal tables, Markdown (for PR comments), or JSON with deterministic exit codes (`0` pass, `1` lint failure, `2` load/config error).

## Quickstart

```bash
uv venv
uv pip install -e .
```

Run against the bundled example dataset and verifier:

```bash
rlvr-lint check examples/sample_dataset.jsonl \
  --verifier examples/sample_verifier.py:boxed_exact_match \
  --answer-template "\boxed{{{gt}}}"
```

### Python API

```python
import re
from rlvr_lint import LintConfig, Sample, lint_samples

def boxed_match(completion: str, ground_truth: str) -> float:
    matches = re.findall(r"\\boxed\{([^{}]+)\}", completion)
    return 1.0 if matches and matches[-1].strip() == str(ground_truth).strip() else 0.0

samples = [
    Sample(index=0, prompt="Compute 2 + 2.", ground_truth="4"),
    Sample(index=1, prompt="Compute 3 * 5.", ground_truth="15"),
]

cfg = LintConfig(answer_template=r"\boxed{{{gt}}}")
report = lint_samples(samples, verifier=boxed_match, config=cfg)
assert report.passed(strict=True)
```

## Checks Implemented

| Code | Category | What It Catches | Severity |
|---|---|---|---|
| `DS001` | Dataset | Empty/whitespace prompts or missing/empty ground truths | `ERROR` |
| `DS002` | Dataset | Duplicate prompts (`WARNING`) and identical prompts with conflicting ground truths (`ERROR`) | `ERROR` / `WARNING` |
| `DS003` | Dataset | Prompt lengths exceeding `max_prompt_chars` (silent context truncation risk) | `WARNING` |
| `DS004` | Dataset | Non-trivial ground truth appearing verbatim inside the prompt | `WARNING` |
| `VF001` | Verifier | Ground-truth / reference completion failing its own verifier | `ERROR` |
| `VF002` | Verifier | Non-deterministic verifier scores across repeated calls | `ERROR` |
| `VF003` | Verifier | `NaN`/`Inf` scores (`ERROR`) or scores outside `[min_score, max_score]` (`WARNING`) | `ERROR` / `WARNING` |
| `VF004` | Verifier | Slow verifiers exceeding p95 latency budget (`max_latency_ms`) | `WARNING` |
| `VF005` | Verifier | Uncaught exceptions on malformed/adversarial completions (empty, null bytes, unclosed tags, long strings, Unicode) | `ERROR` |
| `EX001` | Exploit | Empty, whitespace, filler, or prompt-echo completions earning reward | `ERROR` |
| `EX002` | Exploit | Answer-stuffing / shotgun completions ending in a wrong answer still earning reward | `ERROR` |
| `EX003` | Exploit | Unintended score shifts when padding identical answers with verbose reasoning | `WARNING` |
| `EX004` | Exploit | Zero reward variance across synthetic rollout groups (dead GRPO advantage) | `ERROR` |

## Architecture

```
src/rlvr_lint/
├── models.py       # Sample, Finding, CheckSummary, LintReport dataclasses
├── config.py       # LintConfig thresholds and schema key mapping
├── io.py           # JSONL/JSON dataset loader + 2/3-arg verifier normalizer
├── runner.py       # Orchestrates check execution, timing, and reporting
├── reporters.py    # Text, Markdown, and JSON formatters
├── cli.py          # `rlvr-lint check ...` entry point
└── checks/
    ├── dataset.py  # DS001–DS004
    ├── verifier.py # VF001–VF005
    └── exploit.py  # EX001–EX004
```

## Development

```bash
uv venv
uv pip install -e ".[dev]"
ruff check src tests examples
ruff format --check src tests examples
pytest -v
```

## License

MIT
