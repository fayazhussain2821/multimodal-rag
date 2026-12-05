from __future__ import annotations

from app.evaluation.ablation import CONFIGURATIONS, ConfigResult, first_match_rank, markdown_table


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
