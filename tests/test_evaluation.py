from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.agent.context_builder import Citation, MultimodalContext
from app.agent.schemas import AgentResponse, QueryRoute
from app.evaluation.benchmark import (
    DEFAULT_THRESHOLDS,
    GOLDEN_CASES,
    BenchmarkCase,
    BenchmarkRunner,
    ClaimJudge,
    EvaluatedPipeline,
    LLMJudge,
    anchors_matched,
    answer_relevance,
    claim_is_supported,
    context_precision,
    context_recall,
    format_summary,
    groundedness,
    required_values_present,
    split_claims,
)
from app.core.config import Settings

CONTEXT = (
    "=== DOCUMENT PASSAGES ===\n\n"
    "--- D1 [Doc: report.pdf, Page 4, Section 1. Revenue] ---\n"
    "Revenue grew 12% in EMEA during the third quarter, driven by enterprise renewals.\n\n"
    "--- D2 [Doc: policy.pdf, Page 2] ---\n"
    "Discounts above 20% require director approval."
)


# =============================================================================
# Context precision and recall
# =============================================================================


@pytest.mark.parametrize(
    ("retrieved", "golden", "precision", "recall"),
    [
        (["a", "b"], ["a", "b"], 1.0, 1.0),
        (["a", "x"], ["a", "b"], 0.5, 0.5),
        (["x", "y"], ["a"], 0.0, 0.0),
        (["a"], ["a", "b"], 1.0, 0.5),
        ([], ["a"], 0.0, 0.0),
        (["a", "b"], [], None, None),
    ],
)
def test_context_metrics(
    retrieved: list[str], golden: list[str], precision: float | None, recall: float | None
) -> None:
    assert context_precision(retrieved, golden) == precision
    assert context_recall(retrieved, golden) == recall


def test_precision_and_recall_disagree_as_expected() -> None:
    # Citing one correct chunk out of one is perfectly precise but misses most of the evidence.
    assert context_precision(["a"], ["a", "b", "c"]) == 1.0
    assert context_recall(["a"], ["a", "b", "c"]) == pytest.approx(1 / 3)


# =============================================================================
# Groundedness
# =============================================================================


def test_split_claims_strips_citation_anchors() -> None:
    answer = "Revenue grew 12% [Doc: report.pdf, Page 4]. Costs fell [SQL: result 1]!"

    claims = split_claims(answer)

    assert claims == ["Revenue grew 12% .", "Costs fell !"]
    assert not any("Doc:" in claim for claim in claims)


async def test_grounded_answer_scores_high() -> None:
    answer = "Revenue grew 12% in EMEA during the third quarter. Discounts above 20% require director approval."

    assert await groundedness(answer, CONTEXT) == 1.0


async def test_invented_number_is_not_grounded() -> None:
    answer = "Revenue grew 12% in EMEA during the third quarter. Revenue grew 47% in APAC during the same quarter."

    assert await groundedness(answer, CONTEXT) == 0.5


async def test_unsupported_claim_is_detected() -> None:
    answer = "The company acquired a competitor in Berlin and relocated its headquarters."

    assert await groundedness(answer, CONTEXT) == 0.0


async def test_groundedness_edge_cases() -> None:
    assert await groundedness("", CONTEXT) is None
    assert await groundedness("Revenue grew.", "") == 0.0


@pytest.mark.parametrize(
    ("claim", "supported"),
    [
        ("Revenue grew 12% in EMEA during the third quarter", True),
        ("Revenue grew 13% in EMEA during the third quarter", False),  # number not in context
        ("Discounts above 20% require director approval", True),
        ("Vacation policy grants 25 days", False),
        ("Revenue grew", True),  # short claim, fully covered
    ],
)
def test_claim_support(claim: str, supported: bool) -> None:
    assert claim_is_supported(claim, CONTEXT) is supported


def test_number_normalisation_handles_formatting() -> None:
    assert claim_is_supported("Total was 1,234.50 dollars", "The total was 1234.5 dollars in revenue")


class ScriptedJudge:
    def __init__(self, verdicts: dict[str, bool]) -> None:
        self._verdicts = verdicts
        self.calls: list[str] = []

    async def supports(self, claim: str, context: str) -> bool:
        self.calls.append(claim)
        return self._verdicts.get(claim.strip(), False)


async def test_llm_judge_overrides_lexical_matching() -> None:
    # Paraphrase: lexically unsupported, but a judge can recognise it.
    answer = "European sales climbed by a tenth."
    judge = ScriptedJudge({"European sales climbed by a tenth.": True})

    assert await groundedness(answer, CONTEXT) == 0.0
    assert await groundedness(answer, CONTEXT, judge) == 1.0
    assert judge.calls == ["European sales climbed by a tenth."]


async def test_llm_judge_falls_back_when_the_model_fails() -> None:
    from app.agent.llm import LLMError
    from tests.test_agent import ScriptedLLM

    judge = LLMJudge(ScriptedLLM(parses=[LLMError("provider down")]))

    assert isinstance(judge, ClaimJudge)
    assert await judge.supports("Revenue grew 12% in EMEA during the third quarter", CONTEXT) is True


# =============================================================================
# Answer relevance and case-level checks
# =============================================================================


def test_answer_relevance_ranks_paraphrase_above_unrelated() -> None:
    reference = "Revenue grew 12% in EMEA during the third quarter."

    exact = answer_relevance("Revenue grew 12% in EMEA during the third quarter.", reference)
    partial = answer_relevance("Revenue grew in EMEA.", reference)
    unrelated = answer_relevance("The office moved to Berlin in 2021.", reference)

    assert exact == 1.0
    assert exact > partial > unrelated == 0.0


def test_answer_relevance_without_reference_is_not_applicable() -> None:
    assert answer_relevance("anything", "") is None
    assert answer_relevance("", "a reference") == 0.0


@pytest.mark.parametrize(
    ("citations", "golden", "expected"),
    [
        (["[Doc: report.pdf, Page 4]"], ["report.pdf"], True),
        (["[Doc: report.pdf, Page 4]", "[SQL: result 1]"], ["report.pdf", "SQL: result 1"], True),
        (["[Doc: other.pdf]"], ["report.pdf"], False),
        ([], ["report.pdf"], False),
        (["[Doc: report.pdf]"], [], None),
    ],
)
def test_anchor_matching(citations: list[str], golden: list[str], expected: bool | None) -> None:
    assert anchors_matched(citations, golden) is expected


def test_required_values() -> None:
    assert required_values_present("The total is 545.75 dollars", ["545.75"]) is True
    assert required_values_present("The total is 545 dollars", ["545.75"]) is False
    assert required_values_present("anything", []) is None


# =============================================================================
# Runner
# =============================================================================


class StubPipeline:
    """Returns canned responses so the scoring engine can be tested deterministically."""

    def __init__(self, responses: dict[str, tuple[AgentResponse, str]]) -> None:
        self._responses = responses
        self.questions: list[str] = []

    async def answer_with_context(self, query: str, *, tenant_id: str) -> tuple[AgentResponse, Any]:
        self.questions.append(query)
        response, context_text = self._responses[query]
        return response, MultimodalContext(
            query=query, text=context_text, images=[], citations=list(response.citations),
            char_count=len(context_text), estimated_tokens=len(context_text) // 4, token_budget=8000,
            truncated=False, dropped=[], warnings=[],
        )


def make_response(
    answer: str,
    *,
    route: QueryRoute = QueryRoute.DOC_SEARCH,
    chunk_ids: list[str] | None = None,
    anchors: list[str] | None = None,
    sql_results: dict[str, Any] | None = None,
) -> AgentResponse:
    ids = chunk_ids or []
    labels = anchors or [f"[Doc: chunk-{chunk_id}]" for chunk_id in ids]
    citations = [
        Citation(key=f"D{index}", kind="document", anchor=anchor, chunk_id=chunk_id)
        for index, (anchor, chunk_id) in enumerate(zip(labels, ids, strict=False), start=1)
    ]
    return AgentResponse(
        answer=answer, route_taken=route, citations=citations, sql_results=sql_results, execution_time_ms=4.2
    )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(DATA_DIR=tmp_path / "data")


def test_stub_pipeline_satisfies_protocol() -> None:
    assert isinstance(StubPipeline({}), EvaluatedPipeline)


async def test_runner_scores_a_good_case(settings: Settings) -> None:
    case = BenchmarkCase(
        id="doc-1",
        question="How did EMEA revenue change?",
        expected_route=QueryRoute.DOC_SEARCH,
        golden_chunk_ids=["c-rev"],
        golden_anchors=["report.pdf"],
        reference_answer="Revenue grew 12% in EMEA during the third quarter.",
        required_values=["12%"],
    )
    response = make_response(
        "Revenue grew 12% in EMEA during the third quarter [Doc: report.pdf, Page 4].",
        chunk_ids=["c-rev"],
        anchors=["[Doc: report.pdf, Page 4]"],
    )
    runner = BenchmarkRunner(StubPipeline({case.question: (response, CONTEXT)}), settings)

    result = await runner.run_case(case)

    assert result.scores.context_precision == 1.0
    assert result.scores.context_recall == 1.0
    assert result.scores.groundedness == 1.0
    assert result.scores.answer_relevance > 0.8
    assert (result.route_matched, result.anchors_matched, result.required_values_present) == (True, True, True)
    assert result.execution_time_ms == 4.2


async def test_runner_scores_a_hallucinated_case(settings: Settings) -> None:
    case = BenchmarkCase(
        id="doc-2",
        question="How did APAC revenue change?",
        expected_route=QueryRoute.DOC_SEARCH,
        golden_chunk_ids=["c-apac"],
        golden_anchors=["apac.pdf"],
        reference_answer="APAC revenue grew 18%.",
    )
    response = make_response(
        "APAC revenue grew 47% after the pricing change [Doc: report.pdf, Page 4].",
        chunk_ids=["c-rev"],
        anchors=["[Doc: report.pdf, Page 4]"],
    )
    runner = BenchmarkRunner(StubPipeline({case.question: (response, CONTEXT)}), settings)

    result = await runner.run_case(case)

    assert result.scores.context_precision == 0.0
    assert result.scores.groundedness == 0.0, "47% does not appear in the context"
    assert result.anchors_matched is False


async def test_runner_includes_sql_rows_in_the_grounding_context(settings: Settings) -> None:
    case = BenchmarkCase(
        id="sql-1",
        question="What is the total?",
        expected_route=QueryRoute.SQL_ANALYTICS,
        reference_answer="The total is 545.75.",
        required_values=["545.75"],
    )
    response = AgentResponse(
        answer="The total order amount is 545.75 [SQL: result 1].",
        route_taken=QueryRoute.SQL_ANALYTICS,
        sql_executed="SELECT SUM(amount) AS total FROM orders LIMIT 100",
        sql_results={"rows": [{"total": "545.75"}], "columns": ["total"]},
        execution_time_ms=4.2,
    )
    runner = BenchmarkRunner(StubPipeline({case.question: (response, "")}), settings)

    result = await runner.run_case(case)

    assert result.scores.groundedness == 1.0
    assert result.scores.context_precision is None  # no golden chunks for a pure SQL answer
    assert result.required_values_present is True


async def test_summary_aggregates_and_exports(settings: Settings) -> None:
    good = BenchmarkCase(
        id="good", question="q-good", golden_chunk_ids=["c1"],
        reference_answer="Revenue grew 12% in EMEA during the third quarter.",
    )
    bad = BenchmarkCase(
        id="bad", question="q-bad", golden_chunk_ids=["c9"], reference_answer="Something entirely different.",
    )
    pipeline = StubPipeline(
        {
            "q-good": (
                make_response(
                    "Revenue grew 12% in EMEA during the third quarter.", chunk_ids=["c1"], anchors=["[Doc: a.pdf]"]
                ),
                CONTEXT,
            ),
            "q-bad": (
                make_response("The company acquired a competitor in Berlin.", chunk_ids=["c2"], anchors=["[Doc: b.pdf]"]),
                CONTEXT,
            ),
        }
    )
    runner = BenchmarkRunner(pipeline, settings)

    summary = await runner.run([good, bad])
    path = runner.export(summary)

    assert summary.case_count == 2
    assert summary.averages["context_precision"] == 0.5
    assert summary.averages["groundedness"] == 0.5
    assert summary.thresholds == DEFAULT_THRESHOLDS
    assert summary.passed is False
    assert any("groundedness" in failure for failure in summary.failures)

    assert path == settings.DATA_DIR / "eval_results.json"
    exported = json.loads(path.read_text(encoding="utf-8"))
    assert exported["case_count"] == 2
    assert [case["case_id"] for case in exported["cases"]] == ["good", "bad"]
    assert exported["averages"]["answer_relevance"] is not None


async def test_summary_passes_when_thresholds_are_met(settings: Settings) -> None:
    case = BenchmarkCase(
        id="ok", question="q", golden_chunk_ids=["c1"],
        reference_answer="Revenue grew 12% in EMEA during the third quarter.",
        expected_route=QueryRoute.DOC_SEARCH,
    )
    pipeline = StubPipeline(
        {"q": (make_response("Revenue grew 12% in EMEA during the third quarter.", chunk_ids=["c1"]), CONTEXT)}
    )

    summary = await BenchmarkRunner(pipeline, settings).run([case])

    assert summary.passed is True
    assert summary.failures == []
    report = format_summary(summary)
    assert "PASSED" in report and "ok" in report


async def test_route_mismatch_fails_the_run(settings: Settings) -> None:
    case = BenchmarkCase(
        id="route", question="q", expected_route=QueryRoute.SQL_ANALYTICS,
        reference_answer="Revenue grew 12% in EMEA during the third quarter.",
    )
    pipeline = StubPipeline({"q": (make_response("Revenue grew 12% in EMEA during the third quarter."), CONTEXT)})

    summary = await BenchmarkRunner(pipeline, settings).run([case])

    assert summary.passed is False
    assert "routed to doc_search, expected sql_analytics" in summary.failures[0]


async def test_custom_thresholds(settings: Settings) -> None:
    case = BenchmarkCase(id="c", question="q", reference_answer="Revenue grew 12% in EMEA.")
    pipeline = StubPipeline({"q": (make_response("Revenue grew 12% in EMEA."), CONTEXT)})

    strict = await BenchmarkRunner(pipeline, settings, thresholds={"answer_relevance": 0.99}).run([case])

    assert strict.thresholds["answer_relevance"] == 0.99
    assert strict.passed is True  # the answer matches the reference exactly


def test_golden_cases_are_well_formed() -> None:
    assert len(GOLDEN_CASES) >= 3
    assert {case.modality for case in GOLDEN_CASES} == {"document", "tabular", "hybrid"}
    assert all(case.reference_answer for case in GOLDEN_CASES)
    assert len({case.id for case in GOLDEN_CASES}) == len(GOLDEN_CASES)
