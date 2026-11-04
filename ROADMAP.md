# ROADMAP

Execution checklist. Consult before starting each phase; mark items `[x]` only after their tests pass.

- [x] Phase 1: Environment, dependencies, and settings (`pyproject.toml`, `app/core/config.py`)
- [x] Phase 2: Tri-modal ingestion engines (Docling PDF layout/image extraction, Pillow image loader, DuckDB CSV loader, SQL schema reflection)
- [x] Phase 3: Hybrid multimodal storage (Qdrant dense + CLIP visual collections, disk-backed BM25 index, RRF fusion)
- [x] Phase 4: Sandboxed Text-to-SQL subsystem (Sqlglot AST validation enforcing SELECT-only and LIMIT 100, DuckDB async runner with 3s timeout)
- [x] Phase 5: Cross-Encoder reranker (`bge-reranker-large`) and multimodal context builder (assembling SQL tables, text chunks, and base64 images)
- [x] Phase 6: Agentic query router (Pydantic classification for Text vs. Visual vs. SQL vs. Multi-hop fanout)
- [x] Phase 7: FastAPI serving layer (POST `/api/v1/ingest`, POST `/api/v1/query` with streaming citations)
- [x] Phase 8: End-to-end integration test suite
