from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.ui.api_client import (
    DEFAULT_BASE_URL,
    SUPPORTED_EXTENSIONS,
    ApiError,
    RagApiClient,
    StreamEvent,
    _parse_sse,
)

BASE_URL = "http://testserver:8090"


def client_with(handler: Callable[[httpx.Request], httpx.Response]) -> RagApiClient:
    transport = httpx.MockTransport(handler)
    return RagApiClient(BASE_URL, client=httpx.Client(transport=transport))


def sse_body(frames: list[tuple[str, dict[str, Any]]]) -> str:
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in frames)


# =============================================================================
# SSE parsing
# =============================================================================


def test_parse_sse_frames() -> None:
    payload = sse_body([("route", {"route": "doc_search"}), ("token", {"text": "Revenue "}), ("done", {"response": {}})])

    events = list(_parse_sse(iter(payload.splitlines())))

    assert [event.name for event in events] == ["route", "token", "done"]
    assert events[1].data == {"text": "Revenue "}


def test_parse_sse_tolerates_crlf_and_a_missing_trailing_blank_line() -> None:
    lines = ["event: token\r", 'data: {"text": "hi"}\r', "", "event: done\r", 'data: {"response": {"answer": "hi"}}\r']

    events = list(_parse_sse(iter(lines)))

    assert [event.name for event in events] == ["token", "done"]
    assert events[-1].data["response"]["answer"] == "hi"


def test_parse_sse_handles_unparseable_and_empty_payloads() -> None:
    events = list(_parse_sse(iter(["event: token", "data: not json", "", "event: done", "data:", ""])))

    assert events[0].data == {"raw": "not json"}
    assert events[1].data == {}


def test_parse_sse_ignores_stray_lines() -> None:
    events = list(_parse_sse(iter([": keep-alive comment", "event: token", 'data: {"text": "x"}', ""])))

    assert [event.name for event in events] == ["token"]


# =============================================================================
# Health and ingest
# =============================================================================


def test_health() -> None:
    client = client_with(lambda request: httpx.Response(200, json={"status": "ok", "llm": {"configured": False}}))

    health = client.health()

    assert health["status"] == "ok"
    assert health["llm"]["configured"] is False


def test_health_url_is_built_from_the_base_url() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(200, json={"status": "ok"})

    client_with(handler).health()

    assert captured["url"] == f"{BASE_URL}/api/v1/health"
    assert RagApiClient(f"{BASE_URL}/")._url("/health") == f"{BASE_URL}/api/v1/health"


def test_ingest_sends_the_file_and_tenant() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = request.content
        return httpx.Response(
            201,
            json={"status": "success", "doc_id": "abc", "filename": "orders.csv", "modality": "tabular",
                  "chunks_created": 2, "tables_created": 1, "warnings": []},
        )

    result = client_with(handler).ingest("orders.csv", b"a,b\n1,2\n", tenant_id="acme")

    assert result["modality"] == "tabular"
    assert captured["url"].endswith("/api/v1/ingest")
    assert b"orders.csv" in captured["body"]
    assert b"acme" in captured["body"]


def test_unsupported_file_error_is_readable() -> None:
    client = client_with(
        lambda request: httpx.Response(
            415, json={"error": {"type": "http_error", "message": "unsupported file type '.exe'", "detail": None}}
        )
    )

    with pytest.raises(ApiError, match="unsupported file type") as error:
        client.ingest("bad.exe", b"x")

    assert error.value.status_code == 415


def test_validation_error_names_the_offending_field() -> None:
    body = {
        "error": {
            "type": "validation_error",
            "message": "the request body or form is invalid",
            "detail": [{"loc": ["body", "chat_history", 0, "role"], "msg": "bad", "type": "literal_error"}],
        }
    }
    client = client_with(lambda request: httpx.Response(422, json=body))

    with pytest.raises(ApiError, match=r"invalid \(role\)"):
        client.query("hello")


def test_non_json_error_body() -> None:
    client = client_with(lambda request: httpx.Response(502, text="upstream exploded"))

    with pytest.raises(ApiError, match="HTTP 502: upstream exploded"):
        client.health()


def test_non_json_success_body() -> None:
    client = client_with(lambda request: httpx.Response(200, text="<html>not json</html>"))

    with pytest.raises(ApiError, match="non-JSON response"):
        client.health()


def test_unreachable_api_explains_how_to_start_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(ApiError, match="cannot reach the API") as error:
        client_with(handler).health()

    assert "uvicorn app.main:app" in str(error.value)
    assert error.value.status_code is None


# =============================================================================
# Streaming
# =============================================================================


def test_stream_query_yields_events_in_order() -> None:
    frames = [
        ("route", {"route": "doc_search", "classifier": "rules"}),
        ("token", {"text": "Revenue "}),
        ("token", {"text": "grew."}),
        ("citations", {"citations": [{"key": "D1", "anchor": "[Doc: report.pdf]"}]}),
        ("done", {"response": {"answer": "Revenue grew.", "route_taken": "doc_search"}}),
    ]
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, text=sse_body(frames), headers={"content-type": "text/event-stream"})

    events = list(client_with(handler).stream_query("How did revenue change?", tenant_id="acme"))

    assert [event.name for event in events] == ["route", "token", "token", "citations", "done"]
    assert "".join(e.data["text"] for e in events if e.name == "token") == "Revenue grew."
    assert captured["body"] == {"query": "How did revenue change?", "tenant_id": "acme", "stream": True}


def test_stream_query_reports_errors_before_any_tokens() -> None:
    client = client_with(
        lambda request: httpx.Response(400, json={"error": {"type": "invalid_request", "message": "bad tenant"}})
    )

    with pytest.raises(ApiError, match="bad tenant"):
        list(client.stream_query("hello"))


def test_stream_query_surfaces_a_connection_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiError, match="cannot reach the API"):
        list(client_with(handler).stream_query("hello"))


# =============================================================================
# The page's own logic
# =============================================================================


def test_token_stream_collects_answer_and_evidence() -> None:
    from app.ui.streamlit_app import token_stream

    class FakeClient:
        def stream_query(
            self, question: str, *, tenant_id: str, doc_ids: Sequence[str] | None = None
        ) -> Iterator[StreamEvent]:
            yield StreamEvent("route", {"route": "sql_analytics"})
            yield StreamEvent("sql", {"sql": "SELECT 1", "row_count": 1})
            yield StreamEvent("token", {"text": "The total "})
            yield StreamEvent("token", {"text": "is 42."})
            yield StreamEvent("citations", {"citations": [{"key": "S1"}]})
            yield StreamEvent("done", {"response": {"answer": "The total is 42.", "citations": [{"key": "S1"}]}})

    evidence: dict[str, Any] = {}
    tokens = list(token_stream(FakeClient(), "total?", evidence))  # type: ignore[arg-type]

    assert "".join(tokens) == "The total is 42."
    assert evidence["route"] == "sql_analytics"
    assert evidence["sql"]["sql"] == "SELECT 1"
    assert evidence["response"]["citations"] == [{"key": "S1"}]


def test_supported_extensions_match_the_api() -> None:
    from app.api.routes import SUPPORTED_EXTENSIONS as API_EXTENSIONS

    assert {f".{extension}" for extension in SUPPORTED_EXTENSIONS} == set(API_EXTENSIONS)


def test_default_base_url_points_at_localhost() -> None:
    assert DEFAULT_BASE_URL.startswith("http://127.0.0.1")


def test_api_address_can_be_set_by_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.ui.api_client import FALLBACK_BASE_URL, default_base_url

    monkeypatch.delenv("RAG_API_URL", raising=False)
    assert default_base_url() == FALLBACK_BASE_URL

    monkeypatch.setenv("RAG_API_URL", "http://127.0.0.1:9999/")
    assert default_base_url() == "http://127.0.0.1:9999"


# =============================================================================
# The rendered page (Streamlit's headless test harness runs the real script)
# =============================================================================


# AppTest resolves relative paths against this test file, so point at the script absolutely.
APP_FILE = str(Path(__file__).resolve().parents[1] / "app" / "ui" / "streamlit_app.py")


def patch_api(
    monkeypatch: pytest.MonkeyPatch,
    *,
    health: Any,
    events: list[StreamEvent] | None = None,
    documents: list[dict[str, Any]] | None = None,
    scopes: list[list[str] | None] | None = None,
) -> None:
    """Point the page's client at canned responses instead of a live server.

    ``scopes`` collects the ``doc_ids`` each question was sent with, so a test can assert
    that the picker's selection actually reaches the API.
    """

    def fake_health(self: RagApiClient) -> dict[str, Any]:
        if isinstance(health, Exception):
            raise health
        return health

    def fake_documents(self: RagApiClient, *, tenant_id: str = "default") -> list[dict[str, Any]]:
        return list(documents or [])

    def fake_stream(
        self: RagApiClient,
        question: str,
        *,
        tenant_id: str = "default",
        doc_ids: Sequence[str] | None = None,
    ) -> Iterator[StreamEvent]:
        if scopes is not None:
            scopes.append(list(doc_ids) if doc_ids else None)
        yield from (events or [])

    monkeypatch.setattr(RagApiClient, "health", fake_health)
    monkeypatch.setattr(RagApiClient, "documents", fake_documents)
    monkeypatch.setattr(RagApiClient, "stream_query", fake_stream)


def test_page_renders_both_columns_when_the_api_is_up(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    patch_api(
        monkeypatch,
        health={
            "status": "ok",
            "llm": {"configured": True, "provider": "anthropic", "model": "claude-opus-5"},
            "analytics_database": {"tables": 2},
            "lexical_index": {"documents": 7},
        },
    )
    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()

    assert not app.exception
    assert [heading.value for heading in app.subheader] == ["1 · Add your files", "2 · Ask a question", "Connection"]
    assert app.chat_input, "the question box must be present"
    assert any("claude-opus-5" in caption.value for caption in app.caption)
    assert not app.warning


def test_page_warns_when_no_api_key_is_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    patch_api(
        monkeypatch,
        health={"status": "ok", "llm": {"configured": False}, "analytics_database": {"tables": 0},
                "lexical_index": {"documents": 0}},
    )
    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()

    assert not app.exception
    assert any("No API key configured" in warning.value for warning in app.warning)


def test_page_shows_a_clear_error_when_the_api_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    patch_api(monkeypatch, health=ApiError("cannot reach the API at http://127.0.0.1:8090 (ConnectError)"))
    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()

    assert not app.exception
    assert any("cannot reach the API" in error.value for error in app.error)
    assert any("Connect to the API" in info.value for info in app.info)


def test_asking_a_question_streams_the_answer_and_its_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    response = {
        "answer": "Revenue grew 12%.",
        "route_taken": "sql_analytics",
        "sql_executed": "SELECT SUM(amount) AS total FROM orders LIMIT 100",
        "sql_results": {"rows": [{"total": 545.75}], "row_count": 1},
        "citations": [{"key": "S1", "anchor": "[SQL: result 1]", "score": None}],
        "retrieved_images": [],
        "warnings": [],
    }
    patch_api(
        monkeypatch,
        health={"status": "ok", "llm": {"configured": True, "provider": "anthropic", "model": "claude-opus-5"},
                "analytics_database": {"tables": 1}, "lexical_index": {"documents": 3}},
        events=[
            StreamEvent("route", {"route": "sql_analytics"}),
            StreamEvent("sql", {"sql": response["sql_executed"], "row_count": 1}),
            StreamEvent("token", {"text": "Revenue grew "}),
            StreamEvent("token", {"text": "12%."}),
            StreamEvent("citations", {"citations": response["citations"]}),
            StreamEvent("done", {"response": response}),
        ],
    )
    app = AppTest.from_file(APP_FILE, default_timeout=60)
    app.run()

    app.chat_input[0].set_value("What is the total?").run()

    assert not app.exception
    messages = app.session_state["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[1]["content"] == "Revenue grew 12%."
    assert messages[1]["evidence"]["route"] == "sql_analytics"
    assert messages[1]["evidence"]["response"]["citations"][0]["anchor"] == "[SQL: result 1]"
    assert any("SELECT SUM(amount)" in block.value for block in app.code)


HEALTH_OK = {
    "status": "ok",
    "llm": {"configured": True, "provider": "anthropic", "model": "claude-opus-5"},
    "analytics_database": {"tables": 0},
    "lexical_index": {"documents": 12},
}
# In the order the endpoint returns them: sorted by filename.
TWO_DOCUMENTS = [
    {"doc_id": "doc-b", "filename": "handbook.pdf", "modality": "document", "chunks": 9, "pages": 4},
    {"doc_id": "doc-a", "filename": "lecture.pdf", "modality": "document", "chunks": 11, "pages": 3},
]


def test_question_is_blocked_until_a_document_is_selected(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    patch_api(monkeypatch, health=HEALTH_OK, documents=TWO_DOCUMENTS)
    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()

    assert not app.exception
    assert len(app.checkbox) == 2, "every indexed document must be offered"
    assert not app.chat_input, "nothing is selected, so there is no scope to ask within"
    assert any("Tick at least one document" in info.value for info in app.info)


def test_question_is_scoped_to_the_selected_document(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    scopes: list[list[str] | None] = []
    patch_api(
        monkeypatch,
        health=HEALTH_OK,
        documents=TWO_DOCUMENTS,
        scopes=scopes,
        events=[StreamEvent("token", {"text": "Only from the lecture."}), StreamEvent("done", {"response": {}})],
    )
    app = AppTest.from_file(APP_FILE, default_timeout=60)
    app.run()

    app.checkbox[1].check().run()  # documents are listed alphabetically: handbook, lecture
    app.chat_input[0].set_value("what do the tasks say?").run()

    assert not app.exception
    assert scopes == [["doc-a"]], "only the ticked document may be searched"
    assert app.session_state["messages"][-1]["content"] == "Only from the lecture."


def test_select_all_then_new_chat_resets_the_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    patch_api(
        monkeypatch,
        health=HEALTH_OK,
        documents=TWO_DOCUMENTS,
        events=[StreamEvent("token", {"text": "ok"}), StreamEvent("done", {"response": {}})],
    )
    app = AppTest.from_file(APP_FILE, default_timeout=60)
    app.run()

    click(app, "Select all")
    assert [box.value for box in app.checkbox] == [True, True]
    app.chat_input[0].set_value("anything?").run()
    assert app.session_state["messages"], "a question was asked before the reset"

    click(app, "New chat")

    assert not app.exception
    assert app.session_state["messages"] == []
    assert [box.value for box in app.checkbox] == [False, False]
    assert not app.chat_input, "a new chat starts with nothing selected"


def click(app: Any, label: str) -> None:
    """Press the button with this label and rerun, failing clearly if it is missing."""
    for button in app.button:
        if button.label == label:
            button.click().run()
            return
    raise AssertionError(f"no {label!r} button; found {[button.label for button in app.button]}")


def test_pending_uploads_indexes_each_file_once() -> None:
    from dataclasses import dataclass

    from app.ui.streamlit_app import pending_uploads

    @dataclass
    class Upload:
        name: str
        size: int

    report, orders = Upload("report.pdf", 1000), Upload("orders.csv", 20)
    handled: set[str] = set()

    assert pending_uploads([report, orders], handled) == [report, orders]
    # Streamlit replays the same selection on every rerun: nothing should be indexed twice.
    assert pending_uploads([report, orders], handled) == []
    # A changed file of the same name is a different file and must be indexed again.
    assert pending_uploads([Upload("report.pdf", 2000)], handled) == [Upload("report.pdf", 2000)]
