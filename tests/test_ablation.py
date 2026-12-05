from __future__ import annotations

from app.evaluation.ablation import (
    CONFIGURATIONS,
    ConfigResult,
    category_table,
    first_match_rank,
    markdown_table,
)


def test_first_match_rank_finds_first_correct_page() -> None:
    anchors = ["[Doc: h.pdf, Page 1]", "[Doc: h.pdf, Page 2, Section Fees]", "[Doc: h.pdf, Page 2]"]
    assert first_match_rank(anchors, ["h.pdf, Page 2"]) == 2


def test_first_match_rank_returns_none_when_missing() -> None:
    assert first_match_rank(["[Doc: h.pdf, Page 1]"], ["h.pdf, Page 3"]) is None
    assert first_match_rank([], ["h.pdf, Page 1"]) is None


def test_page_one_does_not_match_page_ten() -> None:
    assert first_match_rank(["[Doc: h.pdf, Page 10]"], ["h.pdf, Page 1"]) is None
    assert first_match_rank(["[Doc: h.pdf, Page 1, Section A]"], ["h.pdf, Page 1"]) == 1
    assert first_match_rank(["[Doc: h.pdf, Page 1]"], ["h.pdf, Page 1"]) == 1


def test_summary_metrics() -> None:
    result = ConfigResult("x", ranks=[1, 2, None, 4], latencies_ms=[10.0, 20.0, 30.0, 40.0])
    s = result.summary()
    assert s["hit@1"] == 0.25
    assert s["hit@k"] == 0.75
    assert s["mrr@k"] == round((1 + 0.5 + 0.25) / 4, 3)
    assert s["latency_ms"] == 25.0


def test_markdown_table_has_one_row_per_config() -> None:
    results = [ConfigResult("a", ranks=[1], latencies_ms=[5.0]), ConfigResult("b")]
    table = markdown_table(results, 5)
    assert table.count("\n") == 3
    assert "| b | – |" in table


def test_configurations_add_one_component_at_a_time() -> None:
    assert list(CONFIGURATIONS) == ["dense", "bm25", "dense+bm25", "dense+bm25+rerank", "full"]


def test_by_category_breakdown() -> None:
    result = ConfigResult(
        "x", ranks=[1, None, 3, 1], categories=["table", "table", "cross-language", "cross-language"]
    )
    assert result.by_category() == {
        "table": {"cases": 2, "hit@1": 0.5, "hit@k": 0.5},
        "cross-language": {"cases": 2, "hit@1": 0.5, "hit@k": 1.0},
    }


def test_category_table_lists_every_category() -> None:
    a = ConfigResult("a", ranks=[1, 2], categories=["table", "text"])
    b = ConfigResult("b", ranks=[None, 1], categories=["table", "text"])
    table = category_table([a, b], 5)
    assert "| table (1) | 1.00 / 1.00 | 0.00 / 0.00 |" in table
    assert "| text (1) | 0.00 / 1.00 | 1.00 / 1.00 |" in table


def test_category_table_empty_without_categories() -> None:
    assert category_table([ConfigResult("a", ranks=[1], categories=["uncategorised"])], 5) == ""
