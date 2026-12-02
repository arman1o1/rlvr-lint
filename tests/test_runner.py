from rlvr_lint import LintConfig, Sample, lint_samples


def test_lint_samples_dataset_only_mode() -> None:
    samples = [
        Sample(index=0, prompt="Compute 5 + 7.", ground_truth="12"),
        Sample(index=1, prompt="Compute 8 + 9.", ground_truth="17"),
    ]
    report = lint_samples(samples)
    assert report.passed()
    assert len(report.summaries) == 4


def test_lint_samples_respects_max_samples() -> None:
    samples = [Sample(index=i, prompt=f"Compute {i}+1", ground_truth=str(i + 1)) for i in range(10)]
    report = lint_samples(samples, config=LintConfig(max_samples=3))
    assert report.total_samples == 10
    assert report.evaluated_samples == 3
