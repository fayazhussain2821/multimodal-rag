"""Retrieval ablation: which parts of the hybrid search actually help?

The same golden questions are run against the same indexed corpus under several
retrieval configurations, switching components on one at a time:

* ``dense``                 – embedding search only
* ``bm25``                  – keyword search only
* ``dense+bm25``            – both, merged with Reciprocal Rank Fusion
* ``dense+bm25+rerank``     – fused, then rescored by the cross-encoder
* ``full``                  – the production default (adds CLIP visual search)

Only retrieval is measured, so no LLM or API key is needed. For each case we look
at the top ``k`` passages that would be handed to the generator (``RERANK_TOP_K``,
5 by default) and check whether the expected page appears among them:

* **hit@1**  – the right page is the very first passage
* **hit@k**  – the right page is anywhere in the top k (did the generator get the evidence at all?)
* **MRR@k**  – mean of 1/rank of the first correct passage (0 when it is missing); rewards ranking it high
* **latency** – median and 95th-percentile wall-clock time of one search, in milliseconds. One
  untimed warm-up search runs first, so model loading is not counted as query time.

hit@1 and hit@k come with 95% bootstrap intervals, and each step that adds a component is
compared with the step before it by a paired bootstrap on the same questions (see
``app.evaluation.stats``). With a few dozen questions, gaps of one or two questions are noise;
the comparison table marks which differences the data can actually resolve.

Cases without golden anchors (questions the corpus cannot answer) are skipped,
since there is no correct page to find.

Usage::

    # index the sample handbook into a separate workspace, then run every configuration
    python -m app.evaluation.ablation --ingest samples/musterstadt_handbook.pdf \\
        --cases samples/musterstadt_cases.json

    # later runs can reuse the index
    python -m app.evaluation.ablation --cases samples/musterstadt_cases.json

    # compare embedding models: each needs its own workspace, because an index built
    # with one model's vectors cannot be searched with another's
    TEXT_EMBEDDING_MODEL=BAAI/bge-m3 python -m app.evaluation.ablation --workspace ablation-bge-m3 \\
        --ingest samples/musterstadt_handbook.pdf --cases samples/musterstadt_cases.json

If the cases file gives each question a ``category`` (e.g. ``table``, ``cross-language``),
results are also broken down per category.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.agent.context_builder import _anchor
from app.core.config import Settings, get_settings
from app.core.files import atomic_write_bytes
from app.core.logging import configure_logging, get_logger
from app.evaluation.benchmark import BenchmarkCase
from app.evaluation.stats import bootstrap_ci, detected, format_interval, paired_bootstrap, scores
from app.retrieval.bm25_index import BM25Index
from app.retrieval.hybrid_search import HybridSearchCoordinator
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_store import VectorStore

logger = get_logger(__name__)

ABLATION_TENANT = "ablation"
DEFAULT_WORKSPACE = "ablation"
RESULTS_FILENAME = "ablation_results.json"

# name -> settings overrides. Order matters: each row adds one component to the one before it.
CONFIGURATIONS: dict[str, dict[str, Any]] = {
    "dense": {"RETRIEVAL_SOURCES": {"dense"}, "RERANKER_ENABLED": False},
    "bm25": {"RETRIEVAL_SOURCES": {"sparse"}, "RERANKER_ENABLED": False},
    "dense+bm25": {"RETRIEVAL_SOURCES": {"dense", "sparse"}, "RERANKER_ENABLED": False},
    "dense+bm25+rerank": {"RETRIEVAL_SOURCES": {"dense", "sparse"}, "RERANKER_ENABLED": True},
    "full": {"RETRIEVAL_SOURCES": {"dense", "sparse", "visual"}, "RERANKER_ENABLED": True},
}

# (baseline, candidate): what each step adds. Compared question by question.
COMPARISONS: list[tuple[str, str]] = [
    ("dense", "dense+bm25"),  # does adding BM25 help dense search?
    ("bm25", "dense+bm25"),  # does adding dense search help BM25?
    ("dense+bm25", "dense+bm25+rerank"),  # does the cross-encoder help?
    ("dense+bm25+rerank", "full"),  # does CLIP visual search help?
]


# =============================================================================
# Metrics (pure functions, unit-tested)
# =============================================================================


def first_match_rank(anchors: Sequence[str], golden_anchors: Sequence[str]) -> int | None:
    """1-based rank of the first retrieved anchor containing any golden anchor, or None if none does."""
    # A golden anchor must end where an anchor field ends, so "Page 1" does not match "Page 10".
    patterns = [re.compile(re.escape(golden) + r"(?=[,\]]|$)") for golden in golden_anchors]
    for rank, anchor in enumerate(anchors, start=1):
        if any(pattern.search(anchor) for pattern in patterns):
            return rank
    return None


@dataclass
class ConfigResult:
    name: str
    ranks: list[int | None] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)
    per_case: dict[str, int | None] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        n = len(self.ranks)
        if n == 0:
            return {"config": self.name, "cases": 0}
        result: dict[str, Any] = {"config": self.name, "cases": n}
        for metric in ("hit@1", "hit@k", "mrr@k"):
            mean, lower, upper = bootstrap_ci(scores(self.ranks, metric))
            result[metric] = round(mean, 3)
            result[f"{metric}_ci"] = [round(lower, 3), round(upper, 3)]
        latencies = sorted(self.latencies_ms)
        if latencies:
            result["latency_ms"] = round(_quantile(latencies, 0.5), 1)  # median
            result["latency_p95_ms"] = round(_quantile(latencies, 0.95), 1)
            result["latency_mean_ms"] = round(sum(latencies) / len(latencies), 1)
        return result


    def by_category(self) -> dict[str, dict[str, float | int]]:
        groups: dict[str, list[int | None]] = {}
        for category, rank in zip(self.categories, self.ranks, strict=True):
            groups.setdefault(category, []).append(rank)
        return {
            category: {
                "cases": len(ranks),
                "hit@1": round(sum(rank == 1 for rank in ranks) / len(ranks), 3),
                "hit@k": round(sum(rank is not None for rank in ranks) / len(ranks), 3),
            }
            for category, ranks in groups.items()
        }


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    position = q * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def compare_configurations(results: Sequence[ConfigResult]) -> list[dict[str, Any]]:
    """Paired bootstrap for every (baseline, candidate) pair in COMPARISONS that was run."""
    by_name = {result.name: result for result in results}
    rows = []
    for baseline, candidate in COMPARISONS:
        if baseline not in by_name or candidate not in by_name:
            continue
        row: dict[str, Any] = {"baseline": baseline, "candidate": candidate}
        for metric in ("hit@1", "hit@k", "mrr@k"):
            diff, lower, upper = paired_bootstrap(
                scores(by_name[baseline].ranks, metric), scores(by_name[candidate].ranks, metric)
            )
            row[metric] = {"diff": round(diff, 3), "ci": [round(lower, 3), round(upper, 3)], "detected": detected(lower, upper)}
        rows.append(row)
    return rows


def comparison_table(rows: Sequence[dict[str, Any]], k: int) -> str:
    if not rows:
        return ""
    lines = [
        "What each step adds (paired bootstrap, 95% interval; * = interval excludes 0)",
        "",
        f"| change | Δ hit@1 | Δ hit@{k} | Δ MRR@{k} |",
        "|---|---|---|---|",
    ]
    for row in rows:
        cells = []
        for metric in ("hit@1", "hit@k", "mrr@k"):
            cell = row[metric]
            cells.append(format_interval(cell["diff"], *cell["ci"], signed=True) + (" *" if cell["detected"] else ""))
        lines.append(f"| {row['baseline']} → {row['candidate']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def category_table(results: Sequence[ConfigResult], k: int) -> str:
    """hit@1 / hit@k per question category, one column per configuration."""
    categories = list(dict.fromkeys(category for result in results for category in result.categories))
    if len(categories) < 2:
        return ""
    lines = [
        "| category | " + " | ".join(result.name for result in results) + " |",
        "|---|" + "---|" * len(results),
    ]
    breakdowns = [result.by_category() for result in results]
    for category in categories:
        cells = []
        for breakdown in breakdowns:
            row = breakdown.get(category)
            cells.append("–" if row is None else f"{row['hit@1']:.2f} / {row['hit@k']:.2f}")
        count = breakdowns[0].get(category, {}).get("cases", 0)
        lines.append(f"| {category} ({count}) | " + " | ".join(cells) + " |")
    return f"hit@1 / hit@{k} by question category\n\n" + "\n".join(lines)


def markdown_table(results: Sequence[ConfigResult], k: int) -> str:
    lines = [
        f"| configuration | hit@1 [95% CI] | hit@{k} [95% CI] | MRR@{k} | median latency (ms) | p95 latency (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        s = result.summary()
        if not s.get("cases"):
            lines.append(f"| {result.name} | – | – | – | – | – |")
            continue
        lines.append(
            f"| {s['config']} | {format_interval(s['hit@1'], *s['hit@1_ci'])} | "
            f"{format_interval(s['hit@k'], *s['hit@k_ci'])} | {s['mrr@k']:.3f} | "
            f"{s.get('latency_ms', '–')} | {s.get('latency_p95_ms', '–')} |"
        )
    return "\n".join(lines)


# =============================================================================
# Runner
# =============================================================================


async def ingest_files(paths: Sequence[Path], settings: Settings, store: VectorStore, bm25: BM25Index) -> None:
    """Parse and index PDFs into the ablation tenant, replacing any earlier copy of each file."""
    from app.ingestion.doc_loader import PDFLoader

    loader = PDFLoader(settings)
    for path in paths:
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"only PDFs are supported for ablation ingestion, got {path}")
        chunks = await loader.load(path)
        doc_id = str(chunks[0].metadata.get("doc_id") or "") if chunks else ""
        if doc_id:
            await store.delete_document(tenant_id=ABLATION_TENANT, doc_id=doc_id)
            await bm25.delete_document(tenant_id=ABLATION_TENANT, doc_id=doc_id)
        await store.upsert_chunks(chunks, tenant_id=ABLATION_TENANT)
        await bm25.add_documents(chunks, tenant_id=ABLATION_TENANT)
        print(f"indexed {path.name}: {len(chunks)} chunks")  # noqa: T201 - CLI output


async def run_configuration(
    name: str,
    overrides: dict[str, Any],
    base: Settings,
    store: VectorStore,
    bm25: BM25Index,
    cases: Sequence[BenchmarkCase],
    categories: dict[str, str] | None = None,
) -> ConfigResult:
    settings = base.model_copy(update=overrides)
    coordinator = HybridSearchCoordinator(store, bm25, settings, reranker=CrossEncoderReranker(settings))
    result = ConfigResult(name)
    answerable = [case for case in cases if case.golden_anchors]
    if answerable:
        # Untimed warm-up: the first search loads models (e.g. the cross-encoder) that would
        # otherwise land in the first query's latency.
        await coordinator.search(answerable[0].question, tenant_id=ABLATION_TENANT)
    for case in answerable:
        started = time.perf_counter()
        search = await coordinator.search(case.question, tenant_id=ABLATION_TENANT)
        result.latencies_ms.append((time.perf_counter() - started) * 1000)
        anchors = [_anchor(item.hit) for item in search.reranked]
        rank = first_match_rank(anchors, case.golden_anchors)
        result.ranks.append(rank)
        result.categories.append((categories or {}).get(case.id, "uncategorised"))
        result.per_case[case.id] = rank
    return result


async def _main(arguments: argparse.Namespace) -> int:
    configure_logging("WARNING")
    # A separate workspace, so ablation runs never touch the documents you index through the app.
    # Built as a fresh Settings (not model_copy) so the paths derived from DATA_DIR follow it.
    settings = Settings(DATA_DIR=get_settings().DATA_DIR / arguments.workspace)
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)

    raw_cases = json.loads(Path(arguments.cases).read_text(encoding="utf-8"))
    cases = tuple(BenchmarkCase.model_validate(entry) for entry in raw_cases)
    categories = {entry["id"]: entry["category"] for entry in raw_cases if "category" in entry}
    store = VectorStore(settings)
    bm25 = BM25Index(settings)
    try:
        if arguments.ingest:
            await ingest_files([Path(p) for p in arguments.ingest], settings, store, bm25)

        selected = arguments.only or list(CONFIGURATIONS)
        results = []
        for name in selected:
            print(f"running {name} ...")  # noqa: T201 - CLI output
            results.append(
                await run_configuration(name, CONFIGURATIONS[name], settings, store, bm25, cases, categories)
            )
    finally:
        await store.close()

    k = settings.RERANK_TOP_K
    table = markdown_table(results, k)
    breakdown = category_table(results, k)
    comparisons = compare_configurations(results)
    steps = comparison_table(comparisons, k)
    # Record what produced these numbers: a result table without its models and device is not reproducible.
    setup = {
        "workspace": arguments.workspace,
        "text_embedding_model": settings.TEXT_EMBEDDING_MODEL,
        "reranker_model": settings.RERANKER_MODEL,
        "device": settings.EMBEDDING_DEVICE or "auto",
        "chunk_max_chars": settings.CHUNK_MAX_CHARS,
    }
    report = {
        "cases_file": arguments.cases,
        "top_k": k,
        "setup": setup,
        "summary": [result.summary() for result in results],
        "by_category": {result.name: result.by_category() for result in results},
        "comparisons": comparisons,
        "per_case_rank": {result.name: result.per_case for result in results},
    }
    output = Path(arguments.output) if arguments.output else settings.DATA_DIR / RESULTS_FILENAME
    atomic_write_bytes(output, json.dumps(report, indent=2).encode("utf-8"))
    print()  # noqa: T201
    print("setup: " + ", ".join(f"{key}={value}" for key, value in setup.items()))  # noqa: T201
    print()  # noqa: T201
    print(table)  # noqa: T201
    if steps:
        print()  # noqa: T201
        print(steps)  # noqa: T201
    if breakdown:
        print()  # noqa: T201
        print(breakdown)  # noqa: T201
    print(f"\nfull report: {output}")  # noqa: T201
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare retrieval configurations on a golden question set.")
    parser.add_argument("--cases", required=True, help="JSON file of BenchmarkCase objects")
    parser.add_argument("--ingest", nargs="*", help="PDF files to index into the ablation workspace first")
    parser.add_argument(
        "--workspace",
        default=DEFAULT_WORKSPACE,
        help="folder under DATA_DIR holding this run's index; use one per embedding model",
    )
    parser.add_argument("--only", nargs="*", choices=list(CONFIGURATIONS), help="run only these configurations")
    parser.add_argument("--output", help=f"where to write the JSON report (default: DATA_DIR/<workspace>/{RESULTS_FILENAME})")
    return asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
