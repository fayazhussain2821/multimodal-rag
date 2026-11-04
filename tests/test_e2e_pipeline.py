"""End-to-end pipeline test: ingest three modalities over HTTP, then query every route.

Nothing here is mocked except the two things that would cost money or download
gigabytes in CI: the embedding models (deterministic test embedders) and the LLM
(scripted responses). Docling, Pillow, DuckDB, Qdrant, BM25, the SQL sandbox,
the context builder and the FastAPI layer all run for real.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import pytest
from httpx import AsyncClient
from PIL import Image, ImageDraw

from app.agent.schemas import GeneratedSQL, QueryRoute
from app.core.config import Settings
from app.evaluation.benchmark import BenchmarkCase, BenchmarkRunner
from app.ingestion.doc_loader import PDFLoader
from tests.test_agent import ScriptedLLM
from tests.test_api import PREFIX, api_client, build_test_components, sse_events

TENANT = "acme"

FINANCIALS_CSV = b"""order_id,region,amount,ordered_on
1,EMEA,120.50,2024-07-05
2,APAC,80.00,2024-07-11
3,EMEA,300.00,2024-08-02
4,AMER,45.25,2024-08-19
"""
TOTAL_AMOUNT = "545.75"


def write_two_page_pdf(path: Path) -> None:
    """A born-digital two-page PDF: prose and a ruled table on page 1, a chart on page 2."""
    chart = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(chart)
    for index, height in enumerate([120, 200, 90, 250]):
        draw.rectangle([40 + index * 85, 280 - height, 100 + index * 85, 280], fill=(30, 90 + index * 40, 200))
    draw.line([30, 280, 380, 280], fill="black", width=3)
    buffer = io.BytesIO()
    chart.save(buffer, "JPEG", quality=90)
    jpeg = buffer.getvalue()

    def text(ops: list[str], x: int, y: int, size: int, value: str, font: str = "F1") -> None:
        escaped = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        ops.append(f"BT /{font} {size} Tf {x} {y} Td ({escaped}) Tj ET")

    page_one: list[str] = []
    text(page_one, 72, 740, 22, "Quarterly Operations Report", "F2")
    text(page_one, 72, 700, 15, "1. Revenue Overview", "F2")
    for offset, line in enumerate(
        [
            "Revenue grew twelve percent in EMEA during the third quarter of the fiscal year.",
            "Enterprise renewals drove the increase, with the manufacturing vertical contributing",
            "the largest share of new bookings recorded in the period.",
        ]
    ):
        text(page_one, 72, 675 - 14 * offset, 10, line)
    text(page_one, 72, 610, 15, "2. Regional Breakdown", "F2")
    rows = [["Region", "Revenue", "Growth"], ["EMEA", "4200", "12%"], ["APAC", "3100", "18%"], ["AMER", "5100", "7%"]]
    top, row_height, columns = 590, 22, [72, 212, 352, 492]
    page_one.append("0.5 w")
    for index in range(len(rows) + 1):
        page_one.append(f"{columns[0]} {top - index * row_height} m {columns[-1]} {top - index * row_height} l S")
    for x in columns:
        page_one.append(f"{x} {top} m {x} {top - len(rows) * row_height} l S")
    for row_index, row in enumerate(rows):
        for column_index, cell in enumerate(row):
            text(page_one, columns[column_index] + 6, top - (row_index + 1) * row_height + 7, 10, cell,
                 "F2" if row_index == 0 else "F1")

    page_two: list[str] = []
    text(page_two, 72, 740, 15, "3. Cost Discipline", "F2")
    for offset, line in enumerate(
        [
            "Cloud spend and headcount costs increased modestly across the APAC region.",
            "The discount policy allows reductions up to twenty percent without director approval.",
        ]
    ):
        text(page_two, 72, 715 - 14 * offset, 10, line)
    text(page_two, 72, 640, 15, "4. Growth Chart", "F2")
    page_two.append("q 300 0 0 225 72 390 cm /Im1 Do Q")
    text(page_two, 72, 370, 9, "Figure 1: Revenue by quarter.")

    streams = ["\n".join(page_one).encode("latin-1"), "\n".join(page_two).encode("latin-1")]
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> "
        b"/Contents 7 0 R >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R /F2 6 0 R >> "
        b"/XObject << /Im1 9 0 R >> >> /Contents 8 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Length " + str(len(streams[0])).encode() + b" >>\nstream\n" + streams[0] + b"\nendstream",
        b"<< /Length " + str(len(streams[1])).encode() + b" >>\nstream\n" + streams[1] + b"\nendstream",
        b"<< /Type /XObject /Subtype /Image /Width 400 /Height 300 /ColorSpace /DeviceRGB /BitsPerComponent 8 "
        b"/Filter /DCTDecode /Length " + str(len(jpeg)).encode() + b" >>\nstream\n" + jpeg + b"\nendstream",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    out.write("".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode())
    out.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(out.getvalue())


def diagram_png() -> bytes:
    """A standalone network-diagram asset (blue, so the colour-based test CLIP model can find it)."""
    image = Image.new("RGB", (320, 240), "white")
    draw = ImageDraw.Draw(image)
    nodes = [(60, 60), (260, 60), (160, 180)]
    for start in nodes:
        for end in nodes:
            draw.line([start, end], fill=(20, 40, 200), width=6)
    for x, y in nodes:
        draw.ellipse([x - 28, y - 28, x + 28, y + 28], fill=(10, 30, 240), outline="black")
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


async def ingest(client: AsyncClient, name: str, payload: bytes, content_type: str) -> dict[str, Any]:
    response = await client.post(
        f"{PREFIX}/ingest", files={"file": (name, payload, content_type)}, data={"tenant_id": TENANT}
    )
    assert response.status_code == 201, response.text
    return response.json()


@pytest.mark.docling
async def test_end_to_end_pipeline(tmp_path: Path) -> None:
    settings = Settings(
        DATA_DIR=tmp_path / "data", LLM_PROVIDER="none", RERANKER_ENABLED=False, PDF_DO_OCR=False,
        EMBEDDING_BATCH_SIZE=4,
    )
    pdf = tmp_path / "quarterly_report.pdf"
    write_two_page_pdf(pdf)

    llm = ScriptedLLM(
        # Routing is rule-based here (no credentials in CI), so the LLM is only asked for SQL and answers.
        parses=[
            GeneratedSQL(sql="SELECT round(sum(amount), 2) AS total_amount FROM orders"),  # step 4
            GeneratedSQL(sql="SELECT round(sum(amount), 2) AS total_amount FROM orders"),  # step 6, SQL half
        ],
        generations=[
            f"The total order amount is {TOTAL_AMOUNT} [SQL: result 1].",
            "Revenue grew twelve percent in EMEA during the third quarter "
            "[Doc: quarterly_report.pdf, Page 1, Section 1. Revenue Overview].",
            f"Orders total {TOTAL_AMOUNT} [SQL: result 1] and the discount policy allows reductions up to "
            "twenty percent without director approval [Doc: quarterly_report.pdf, Page 2, Section 3. Cost Discipline].",
            "Revenue grew twelve percent in EMEA during the third quarter.",
        ],
    )
    components = build_test_components(settings, llm=llm, pdf_loader=PDFLoader(settings))

    try:
        async with api_client(components) as client:
            # -- Step 1: a multi-page PDF with prose, a table and a figure --------------
            pdf_result = await ingest(client, "quarterly_report.pdf", pdf.read_bytes(), "application/pdf")
            assert pdf_result["modality"] == "document"
            assert pdf_result["chunks_created"] >= 4
            assert len(list(settings.EXTRACTED_DIR.glob("*/figure-*.png"))) == 1

            # -- Step 2: a financial CSV ------------------------------------------------
            csv_result = await ingest(client, "orders.csv", FINANCIALS_CSV, "text/csv")
            assert (csv_result["modality"], csv_result["tables_created"]) == ("tabular", 1)

            # -- Step 3: a standalone image asset --------------------------------------
            image_result = await ingest(client, "network_topology.png", diagram_png(), "image/png")
            assert (image_result["modality"], image_result["chunks_created"]) == ("image", 1)

            health = (await client.get(f"{PREFIX}/health")).json()
            assert health["status"] == "ok"
            assert health["analytics_database"]["tables"] == 1
            assert health["lexical_index"]["documents"] >= 6

            # -- Step 4: SQL analytics -------------------------------------------------
            sql_response = await client.post(
                f"{PREFIX}/query",
                json={"query": "What is the total order amount across all regions?", "tenant_id": TENANT},
            )
            sql_body = sql_response.json()
            assert sql_body["route_taken"] == QueryRoute.SQL_ANALYTICS.value
            assert sql_body["sql_executed"] == "SELECT ROUND(SUM(amount), 2) AS total_amount FROM orders LIMIT 100"
            assert sql_body["sql_results"]["columns"] == ["total_amount"]
            # DuckDB types the CSV column as DOUBLE, so the sum serialises as a JSON number.
            assert sql_body["sql_results"]["rows"] == [{"total_amount": pytest.approx(545.75)}]
            assert sql_body["sql_results"]["row_count"] == 1
            assert [citation["key"] for citation in sql_body["citations"]] == ["S1"]
            assert sql_body["citations"][0]["anchor"] == "[SQL: result 1]"
            assert TOTAL_AMOUNT in sql_body["answer"]

            # -- Step 5: qualitative document search -----------------------------------
            doc_response = await client.post(
                f"{PREFIX}/query",
                json={"query": "What does the report say about EMEA enterprise renewals?", "tenant_id": TENANT},
            )
            doc_body = doc_response.json()
            assert doc_body["route_taken"] == QueryRoute.DOC_SEARCH.value
            anchors = [citation["anchor"] for citation in doc_body["citations"]]
            assert any("quarterly_report.pdf" in anchor for anchor in anchors)
            grounded = next(
                citation for citation in doc_body["citations"] if "quarterly_report.pdf" in citation["anchor"]
            )
            assert grounded["page"] in (1, 2)
            assert grounded["chunk_id"]
            assert doc_body["sql_executed"] is None

            # -- Step 6: multi-hop across SQL and documents ----------------------------
            hybrid_response = await client.post(
                f"{PREFIX}/query",
                json={
                    "query": "What is the total order amount and what does the discount policy allow?",
                    "tenant_id": TENANT,
                },
            )
            hybrid_body = hybrid_response.json()
            assert hybrid_body["route_taken"] == QueryRoute.MULTI_HOP_HYBRID.value
            assert hybrid_body["sql_results"]["rows"] == [{"total_amount": pytest.approx(545.75)}]
            kinds = {citation["kind"] for citation in hybrid_body["citations"]}
            assert {"sql", "document"} <= kinds, "both engines must contribute evidence"
            # The router split the question: the SQL engine saw only the metric half.
            sql_prompt = llm.parse_calls[-1]["prompt"]
            assert sql_prompt.endswith("Question: What is the total order amount?")
            assert "discount policy" not in sql_prompt

            # -- Step 7: SSE streaming --------------------------------------------------
            async with client.stream(
                "POST",
                f"{PREFIX}/query",
                json={"query": "What does the report say about EMEA renewals?", "tenant_id": TENANT, "stream": True},
            ) as stream_response:
                assert stream_response.status_code == 200
                assert stream_response.headers["content-type"].startswith("text/event-stream")
                payload = "".join([chunk async for chunk in stream_response.aiter_text()])

            events = sse_events(payload)
            kinds = [event["event"] for event in events]
            assert kinds[0] == "route"
            assert kinds[-2:] == ["citations", "done"]
            assert kinds.count("token") >= 2
            streamed_answer = "".join(event["data"]["text"] for event in events if event["event"] == "token")
            done = next(event for event in events if event["event"] == "done")["data"]["response"]
            assert done["answer"] == streamed_answer
            assert done["route_taken"] == QueryRoute.DOC_SEARCH.value
            assert done["citations"]
    finally:
        await components.aclose()


@pytest.mark.docling
async def test_benchmark_runs_against_the_live_pipeline(tmp_path: Path) -> None:
    """The evaluation harness scores the real pipeline, not a stub."""
    settings = Settings(
        DATA_DIR=tmp_path / "data", LLM_PROVIDER="none", RERANKER_ENABLED=False, PDF_DO_OCR=False,
    )
    pdf = tmp_path / "quarterly_report.pdf"
    write_two_page_pdf(pdf)
    llm = ScriptedLLM(
        generations=[
            "Revenue grew twelve percent in EMEA during the third quarter "
            "[Doc: quarterly_report.pdf, Page 1, Section 1. Revenue Overview].",
            "The company acquired a competitor in Lisbon for 900 million euros.",
        ]
    )
    components = build_test_components(settings, llm=llm, pdf_loader=PDFLoader(settings))

    try:
        async with api_client(components) as client:
            await ingest(client, "quarterly_report.pdf", pdf.read_bytes(), "application/pdf")

        grounded_case = BenchmarkCase(
            id="doc-emea-growth",
            question="What does the report say about EMEA enterprise renewals?",
            expected_route=QueryRoute.DOC_SEARCH,
            golden_anchors=["quarterly_report.pdf"],
            reference_answer="Revenue grew twelve percent in EMEA during the third quarter.",
        )
        hallucinated_case = grounded_case.model_copy(update={"id": "doc-hallucination"})
        runner = BenchmarkRunner(components.orchestrator, settings)
        summary = await runner.run([grounded_case, hallucinated_case], tenant_id=TENANT)
        exported = runner.export(summary)
    finally:
        await components.aclose()

    grounded, hallucinated = summary.cases
    assert grounded.route_taken is QueryRoute.DOC_SEARCH
    assert grounded.anchors_matched is True
    assert grounded.scores.groundedness == 1.0
    assert grounded.scores.answer_relevance is not None and grounded.scores.answer_relevance > 0.7

    assert hallucinated.scores.groundedness == 0.0, "an invented acquisition must not score as grounded"
    assert summary.passed is False
    assert any("groundedness" in failure for failure in summary.failures)

    report = json.loads(exported.read_text(encoding="utf-8"))
    assert exported == settings.DATA_DIR / "eval_results.json"
    assert report["case_count"] == 2
    assert report["tenant_id"] == TENANT


async def test_tenant_isolation_end_to_end(tmp_path: Path) -> None:
    """Two tenants ingest data; neither sees the other's documents or tables."""
    settings = Settings(DATA_DIR=tmp_path / "data", LLM_PROVIDER="none", RERANKER_ENABLED=False)
    llm = ScriptedLLM(generations=["Answer from the acme corpus [Doc: acme.png]."])
    components = build_test_components(settings, llm=llm)

    try:
        async with api_client(components) as client:
            await client.post(
                f"{PREFIX}/ingest",
                files={"file": ("acme_network.png", diagram_png(), "image/png")},
                data={"tenant_id": "acme"},
            )
            await client.post(
                f"{PREFIX}/ingest",
                files={"file": ("globex_secret.csv", b"deal_id,value\n1,999\n", "text/csv")},
                data={"tenant_id": "globex"},
            )

            acme = (
                await client.post(
                    f"{PREFIX}/query",
                    json={
                        "query": "network diagram",
                        "tenant_id": "acme",
                        "query_image_base64": base64.b64encode(diagram_png()).decode(),
                    },
                )
            ).json()

        assert acme["retrieved_images"], "the tenant's own image must be retrievable"
        assert all("globex" not in json.dumps(citation) for citation in acme["citations"])
        assert components.bm25_index.count("acme") == 1
        assert components.bm25_index.count("globex") >= 1
        assert await components.vector_store.count("text_collection", tenant_id="acme") == 1
    finally:
        await components.aclose()
