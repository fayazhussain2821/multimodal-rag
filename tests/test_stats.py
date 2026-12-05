from __future__ import annotations

import pytest

from app.evaluation.compare_ablations import compare_reports, comparison_table
from app.evaluation.stats import bootstrap_ci, detected, paired_bootstrap, scores


def test_scores_per_metric() -> None:
    ranks = [1, 2, None, 4]
    assert scores(ranks, "hit@1") == [1.0, 0.0, 0.0, 0.0]
    assert scores(ranks, "hit@k") == [1.0, 1.0, 0.0, 1.0]
    assert scores(ranks, "mrr@k") == [1.0, 0.5, 0.0, 0.25]


def test_bootstrap_ci_contains_mean_and_is_reproducible() -> None:
    values = [1.0] * 20 + [0.0] * 10
    mean, lower, upper = bootstrap_ci(values, resamples=2000, seed=1)
    assert mean == pytest.approx(2 / 3)
    assert lower < mean < upper
    assert bootstrap_ci(values, resamples=2000, seed=1) == (mean, lower, upper)


def test_bootstrap_ci_of_constant_values_has_zero_width() -> None:
    assert bootstrap_ci([1.0] * 10, resamples=500) == (1.0, 1.0, 1.0)


def test_paired_bootstrap_detects_consistent_improvement() -> None:
    baseline = [0.0] * 30
    candidate = [1.0] * 20 + [0.0] * 10
    diff, lower, upper = paired_bootstrap(baseline, candidate, resamples=2000)
    assert diff == pytest.approx(2 / 3)
    assert detected(lower, upper)


def test_paired_bootstrap_does_not_detect_one_question_difference() -> None:
    baseline = [1.0] * 30 + [0.0] * 4
    candidate = [1.0] * 31 + [0.0] * 3
    _, lower, upper = paired_bootstrap(baseline, candidate, resamples=2000)
    assert not detected(lower, upper)


def test_paired_bootstrap_requires_equal_lengths() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 0.0])


def _report(model: str, ranks: dict[str, int | None]) -> dict:
    return {
        "cases_file": "cases.json",
        "setup": {"text_embedding_model": model},
        "per_case_rank": {"dense": ranks},
    }


def test_compare_reports_pairs_by_question_id() -> None:
    first = _report("a/minilm", {"q1": None, "q2": 3, "q3": 1})
    second = _report("b/bge", {"q3": 1, "q2": 1, "q1": 1})  # different key order
    (row,) = compare_reports(first, second)
    assert row["config"] == "dense"
    assert row["cases"] == 3
    assert row["hit@1"]["diff"] == pytest.approx(2 / 3, abs=1e-3)
    assert row["hit@k"]["diff"] == pytest.approx(1 / 3, abs=1e-3)
    assert "| dense |" in comparison_table([row], "minilm", "bge")


def test_compare_reports_rejects_different_case_files() -> None:
    other = _report("b", {"q1": 1}) | {"cases_file": "other.json"}
    with pytest.raises(ValueError):
        compare_reports(_report("a", {"q1": 1}), other)
