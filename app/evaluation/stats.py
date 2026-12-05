"""Small-sample statistics for retrieval evaluation.

With a few dozen questions, one question moves hit@1 by several percentage points, so a
point estimate alone cannot say whether two configurations really differ. This module
turns per-question ranks into per-question scores and puts bootstrap intervals on them:

* :func:`bootstrap_ci` — interval on one configuration's mean score;
* :func:`paired_bootstrap` — interval on the *difference* between two configurations
  that answered the same questions. Resampling the same question indices for both keeps
  the pairing, which is far sharper than comparing two independent intervals.

A difference is "detected" when its 95% interval excludes zero. "Not detected" does not
mean "no difference" — only that this many questions cannot resolve it.

Pure Python (no numpy) and seeded, so results are reproducible and cheap to test.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

Rank = int | None
DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 0


def hit_at_1(rank: Rank) -> float:
    return 1.0 if rank == 1 else 0.0


def hit_at_k(rank: Rank) -> float:
    return 0.0 if rank is None else 1.0


def reciprocal_rank(rank: Rank) -> float:
    return 0.0 if rank is None else 1.0 / rank


METRICS: dict[str, Callable[[Rank], float]] = {
    "hit@1": hit_at_1,
    "hit@k": hit_at_k,
    "mrr@k": reciprocal_rank,
}


def scores(ranks: Sequence[Rank], metric: str) -> list[float]:
    """Per-question score for ``metric`` ("hit@1", "hit@k" or "mrr@k")."""
    function = METRICS[metric]
    return [function(rank) for rank in ranks]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile of an already sorted sequence, q in [0, 1]."""
    if not sorted_values:
        raise ValueError("no values")
    position = q * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def bootstrap_ci(
    values: Sequence[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """(mean, lower, upper) percentile-bootstrap interval for the mean of ``values``."""
    if not values:
        raise ValueError("no values")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(_mean([values[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    tail = (1 - confidence) / 2
    return _mean(values), _percentile(means, tail), _percentile(means, 1 - tail)


def paired_bootstrap(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """(difference, lower, upper) for mean(candidate) - mean(baseline) over the same questions."""
    if len(baseline) != len(candidate):
        raise ValueError("paired samples must have the same length")
    differences = [c - b for b, c in zip(baseline, candidate, strict=True)]
    return bootstrap_ci(differences, resamples=resamples, seed=seed, confidence=confidence)


def detected(lower: float, upper: float) -> bool:
    """Whether an interval on a difference excludes zero."""
    return lower > 0 or upper < 0


def format_interval(value: float, lower: float, upper: float, *, signed: bool = False) -> str:
    sign = "+" if signed else ""
    return f"{value:{sign}.3f} [{lower:{sign}.3f}, {upper:{sign}.3f}]"
