"""Two-column web page for the RAG system: upload files on the left, ask questions on the right.

Run it alongside the API::

    uvicorn app.main:app --port 8090          # terminal 1
    streamlit run app/ui/streamlit_app.py     # terminal 2

All HTTP work lives in :mod:`app.ui.api_client`; this module only renders.
"""

from __future__ import annotations

import base64
import time
from collections.abc import Iterator, Sequence
from typing import Any

import streamlit as st

from app.ui.api_client import DEFAULT_TENANT_ID, SUPPORTED_EXTENSIONS, ApiError, RagApiClient, default_base_url

PAGE_TITLE = "Multimodal RAG"
MODALITY_ICONS = {"document": "📄", "tabular": "📊", "image": "🖼️"}


def get_client(base_url: str) -> RagApiClient:
    """One client per API address, cached across reruns."""
    return _cached_client(base_url)


@st.cache_resource(show_spinner=False)
def _cached_client(base_url: str) -> RagApiClient:
    return RagApiClient(base_url)


def render_sidebar() -> tuple[RagApiClient, dict[str, Any] | None]:
    with st.sidebar:
        st.subheader("Connection")
        base_url = st.text_input("API address", value=st.session_state.get("base_url", default_base_url()))
        st.session_state["base_url"] = base_url
        client = get_client(base_url)

        try:
            health = client.health()
        except ApiError as error:
            st.error(str(error))
            return client, None

        st.success("API connected")
        llm = health.get("llm", {})
        if llm.get("configured"):
            st.caption(f"Answers by {llm.get('provider')} · {llm.get('model')}")
        else:
            st.warning(
                "No API key configured, so answers are not generated — you will get the retrieved "
                "evidence instead. Add ANTHROPIC_API_KEY to the .env file next to the server and restart it."
            )
        database = health.get("analytics_database", {})
        st.caption(
            f"Tables: {database.get('tables', 0)} · "
            f"Indexed pieces: {health.get('lexical_index', {}).get('documents', 0)}"
        )
        if st.button("New chat", width="stretch", help="Start again on a different document"):
            start_new_chat()
            st.rerun()
    return client, health


def render_upload_section(client: RagApiClient) -> None:
    st.subheader("1 · Add your files")
    indexed_already: list[str] = st.session_state.get("indexed", [])
    box = st.expander(
        f"{len(indexed_already)} file(s) added in this session" if indexed_already else "Drop files here",
        expanded=not indexed_already,
    )
    box.caption("PDF, CSV, TSV, Parquet, PNG, JPG or WEBP. Files are indexed as soon as you add them.")
    uploads = box.file_uploader(
        "Drop files here",
        type=list(SUPPORTED_EXTENSIONS),
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    # Index as soon as a file is chosen: a separate button is easy to miss, and a file that
    # looks uploaded but was never indexed makes every later question return nothing.
    handled: set[str] = st.session_state.setdefault("handled_uploads", set())
    for upload in pending_uploads(uploads or [], handled):
        with st.status(f"Indexing {upload.name}…", expanded=True) as status:
            st.caption("PDFs are read page by page — a long one can take a few minutes.")
            started = time.perf_counter()
            try:
                result = client.ingest(upload.name, upload.getvalue(), tenant_id=DEFAULT_TENANT_ID)
            except ApiError as error:
                status.update(label=f"{upload.name} — {error}", state="error")
                continue
            elapsed = time.perf_counter() - started
            icon = MODALITY_ICONS.get(str(result.get("modality")), "📎")
            summary = f"{icon} {result['filename']} · {result['chunks_created']} piece(s) indexed"
            if result.get("tables_created"):
                summary += f" · {result['tables_created']} table(s)"
            status.update(label=f"{summary} · {elapsed:.0f}s", state="complete")
            st.session_state.setdefault("indexed", []).append(summary)
            # Select what was just added, so the next question is about this file and not
            # everything ever uploaded. The picker below reads these keys.
            if doc_id := str(result.get("doc_id") or ""):
                st.session_state[_pick_key(doc_id)] = True
            for warning in result.get("warnings", []):
                st.warning(warning)

    for entry in st.session_state.get("indexed", []):
        box.markdown(f"- {entry}")


def _pick_key(doc_id: str) -> str:
    return f"pick_{doc_id}"


def start_new_chat() -> None:
    """Forget the conversation and the current selection, ready for a different document."""
    st.session_state["messages"] = []
    for key in [key for key in st.session_state if key.startswith("pick_")]:
        st.session_state[key] = False


def render_document_picker(client: RagApiClient) -> tuple[list[dict[str, Any]], list[str]]:
    """Show everything indexed and return it with the ids that are ticked.

    Answers are scoped to the ticked documents: without this, a question about a file
    just added is answered from every file ever uploaded, which is rarely what is wanted.
    """
    try:
        documents = client.documents(tenant_id=DEFAULT_TENANT_ID)
    except ApiError as error:
        st.error(f"Could not list your documents: {error}")
        return [], []
    if not documents:
        return [], []

    st.subheader("2 · Choose what to search")
    doc_ids = [str(document.get("doc_id") or "") for document in documents]
    buttons = st.columns([1, 1, 5])
    # Assigning the widget keys (rather than a separate set) keeps the boxes and the
    # scope as one piece of state; Streamlit ignores a `value` for a key it already holds.
    if buttons[0].button("Select all", width="stretch"):
        for doc_id in doc_ids:
            st.session_state[_pick_key(doc_id)] = True
        st.rerun()
    if buttons[1].button("Clear", width="stretch"):
        for doc_id in doc_ids:
            st.session_state[_pick_key(doc_id)] = False
        st.rerun()

    for document in documents:
        doc_id = str(document.get("doc_id") or "")
        icon = MODALITY_ICONS.get(str(document.get("modality")), "📎")
        detail = f"{document.get('chunks', 0)} piece(s)"
        if pages := document.get("pages"):
            detail += f" · {pages} page(s)"
        st.checkbox(
            f"{icon} {document.get('filename') or doc_id} · {detail}",
            value=st.session_state.get(_pick_key(doc_id), False),
            key=_pick_key(doc_id),
        )

    selected = [doc_id for doc_id in doc_ids if st.session_state.get(_pick_key(doc_id))]
    st.caption(
        f"Searching {len(selected)} of {len(documents)} document(s)."
        if selected
        else "Nothing selected — tick a document to ask about it."
    )
    return documents, selected


def render_answer_section(
    client: RagApiClient, *, documents: list[dict[str, Any]], doc_ids: list[str], step: int = 2
) -> None:
    st.subheader(f"{step} · Ask a question")
    messages: list[dict[str, Any]] = st.session_state.setdefault("messages", [])

    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("evidence"):
                render_evidence(message["evidence"])

    if documents and not doc_ids:
        st.info("Tick at least one document above, then ask your question.")
        return

    question = st.chat_input("e.g. What does the report say about revenue?")
    if not question:
        return
    if not documents:
        st.info("No files indexed yet — add one above, or this will search an empty workspace.")

    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        evidence: dict[str, Any] = {}
        try:
            # The first question of a session loads the embedding models, which can take a
            # minute; without this the page looks frozen.
            with st.spinner("Searching your files… (the first question also loads the models)"):
                stream = token_stream(client, question, evidence, doc_ids=doc_ids)
                first = next(stream, "")
            answer = st.write_stream(_prepend(first, stream))
        except ApiError as error:
            st.error(str(error))
            messages.append({"role": "assistant", "content": f"⚠️ {error}"})
            return
        if evidence:
            render_evidence(evidence)
    messages.append({"role": "assistant", "content": answer or "", "evidence": evidence})


def pending_uploads(uploads: Sequence[Any], handled: set[str]) -> list[Any]:
    """Files not indexed yet this session. Streamlit replays every selected file on each
    rerun, so without this a file would be re-indexed on every interaction."""
    fresh = []
    for upload in uploads:
        fingerprint = f"{getattr(upload, 'name', '?')}:{getattr(upload, 'size', 0)}"
        if fingerprint not in handled:
            handled.add(fingerprint)
            fresh.append(upload)
    return fresh


def _prepend(first: str, rest: Iterator[str]) -> Iterator[str]:
    """Re-attach the token already pulled from the stream to show the spinner."""
    if first:
        yield first
    yield from rest


def token_stream(
    client: RagApiClient, question: str, evidence: dict[str, Any], *, doc_ids: Sequence[str] | None = None
) -> Iterator[str]:
    """Yield answer tokens for ``st.write_stream``, collecting the supporting evidence as it arrives."""
    for event in client.stream_query(question, tenant_id=DEFAULT_TENANT_ID, doc_ids=doc_ids):
        if event.name == "token":
            yield str(event.data.get("text", ""))
        elif event.name == "route":
            evidence["route"] = event.data.get("route")
        elif event.name == "sql":
            evidence["sql"] = event.data
        elif event.name == "done":
            evidence["response"] = event.data.get("response", {})


def render_evidence(evidence: dict[str, Any]) -> None:
    response: dict[str, Any] = evidence.get("response", {})
    citations: list[dict[str, Any]] = response.get("citations", [])
    images: list[dict[str, Any]] = response.get("retrieved_images", [])
    sql = response.get("sql_executed") or (evidence.get("sql") or {}).get("sql")
    results = response.get("sql_results") or {}

    # The response's route_taken is authoritative: the stream's early route event names the
    # route that was chosen, which is not always the one that produced the answer.
    if route := (response.get("route_taken") or evidence.get("route")):
        st.caption(f"Answered using: {str(route).replace('_', ' ')}")

    if citations:
        with st.expander(f"Sources ({len(citations)})", expanded=False):
            for citation in citations:
                line = f"**{citation.get('key', '?')}** {citation.get('anchor', '')}"
                if citation.get("score") is not None:
                    line += f" · relevance {citation['score']:.2f}"
                st.markdown(line)

    if sql:
        with st.expander("SQL that was run", expanded=False):
            st.code(sql, language="sql")
            rows = results.get("rows") or []
            if rows:
                st.dataframe(rows, width="stretch", hide_index=True)
            st.caption(f"{results.get('row_count', len(rows))} row(s)")

    if images:
        with st.expander(f"Images ({len(images)})", expanded=False):
            for image in images:
                try:
                    st.image(
                        base64.b64decode(image["data"]),
                        caption=f"{image.get('key', '')} · {image.get('caption', '')}",
                        width="stretch",
                    )
                except (KeyError, ValueError) as error:  # malformed payload must not break the page
                    st.caption(f"could not display image: {error}")

    for warning in response.get("warnings", []):
        if "credit balance is too low" in warning:
            st.error(
                "Your Anthropic account is out of credits, so the answer could not be written. "
                "Add credits at console.anthropic.com → Plans & Billing. The sources above were still found."
            )
        elif warning.startswith("generation failed"):
            st.error(warning)
        else:
            st.warning(warning)


def main() -> None:
    st.set_page_config(page_title=PAGE_TITLE, page_icon="🔎", layout="wide")
    st.title(PAGE_TITLE)
    st.caption("Ask questions about your own PDFs, spreadsheets and images. Every answer cites its sources.")

    client, health = render_sidebar()
    render_upload_section(client)
    st.divider()
    if health is None:
        st.info("Connect to the API to start asking questions.")
        return
    documents, doc_ids = render_document_picker(client)
    if documents:
        st.divider()
    # The picker is only shown once something is indexed, so the question is step 2 or 3.
    render_answer_section(client, documents=documents, doc_ids=doc_ids, step=3 if documents else 2)


if __name__ == "__main__":
    main()
