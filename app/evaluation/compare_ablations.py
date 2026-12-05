"""Compare two saved ablation reports question by question, e.g. two embedding models.

Both reports must come from the same cases file. For every configuration present in
both, the per-question ranks are paired by question id and the difference
(second report minus first) gets a paired bootstrap interval.

Usage::

    python -m app.evaluation.compare_ablations \\
        results/ablation/2026-12-05-colab-t4/minilm.json \\
        results/ablation/2026-12-05-colab-t4/bge-m3.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.evaluation.stats import detected, format_interval, paired_bootstrap, scores

METRIC_LABELS = {"hit@1": "Δ hit@1", "hit@k": "Δ hit@k", "mrr@k": "Δ MRR@k"}


def _label(report: dict[str, Any], fallback: str) -> str:
    return str(report.get("setup", {}).get("text_embedding_model") or fallback).split("/")[-1]


def compare_reports(first: dict[str, Any], second: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per shared configuration with paired differences (second - first) for every metric."""
    if first.get("cases_file") != second.get("cases_file"):
        raise ValueError(f"reports use different case files: {first.get('cases_file')} vs {second.get('cases_file')}")
    rows = []
    for config, first_ranks in first["per_case_rank"].items():
        second_ranks = second["per_case_rank"].get(config)
        if second_ranks is None:
            continue
        ids = [case_id for case_id in first_ranks if case_id in second_ranks]
        row: dict[str, Any] = {"config": config, "cases": len(ids)}
        for metric in ("hit@1", "hit@k", "mrr@k"):
            a = scores([first_ranks[i] for i in ids], metric)
            b = scores([second_ranks[i] for i in ids], metric)
            diff, lower, upper = paired_bootstrap(a, b)
            row[metric] = {"diff": round(diff, 3), "ci": [round(lower, 3), round(upper, 3)], "detected": detected(lower, upper)}
        rows.append(row)
    return rows


def comparison_table(rows: list[dict[str, Any]], first_label: str, second_label: str) -> str:
    lines = [
        f"{second_label} minus {first_label} (paired bootstrap, 95% interval; * = interval excludes 0)",
        "",
        "| configuration | Δ hit@1 | Δ hit@5 | Δ MRR@5 |",
        "|---|---|---|---|",
    ]
    for row in rows:
        cells = []
        for metric in ("hit@1", "hit@k", "mrr@k"):
            cell = row[metric]
            star = " *" if cell["detected"] else ""
            cells.append(format_interval(cell["diff"], *cell["ci"], signed=True) + star)
        lines.append(f"| {row['config']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired comparison of two ablation reports.")
    parser.add_argument("first", help="baseline report (JSON from app.evaluation.ablation)")
    parser.add_argument("second", help="report to compare against the baseline")
    arguments = parser.parse_args()
    first = json.loads(Path(arguments.first).read_text(encoding="utf-8"))
    second = json.loads(Path(arguments.second).read_text(encoding="utf-8"))
    rows = compare_reports(first, second)
    print(comparison_table(rows, _label(first, arguments.first), _label(second, arguments.second)))  # noqa: T201
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
