"""Scoring engine for max-diff-analyzer.

Two scoring methods are produced for every item:

* **Raw best-worst score** — ``(times_best - times_worst) / times_shown``.
  Range ``[-1, +1]``. Intuitive, robust, no distributional assumption.

* **Probability score** — softmax over raw scores, rescaled so all items sum
  to 1.0. Useful for share-of-preference-style reporting.

Per-respondent utilities are also computed (raw best-worst at the respondent
level) and are consumed downstream by segmentation.

We deliberately do not implement Hierarchical Bayes here. HB is the gold
standard for individual-level utilities in commercial MaxDiff stacks, but it
requires substantial infrastructure (PyMC / Stan), longer runtimes, and
domain-specific priors. The raw best-worst + softmax approach is what most
practitioners need for ranking and segmentation decisions; HB is on the
roadmap as a future extension.
"""

from __future__ import annotations

import math
from collections import defaultdict

from .models import Item, ItemUtility, MaxDiffTask, RespondentUtility


def _softmax(scores: dict[str, float]) -> dict[str, float]:
    """Numerically-stable softmax that returns a probability distribution."""
    if not scores:
        return {}
    max_v = max(scores.values())
    exps = {k: math.exp(v - max_v) for k, v in scores.items()}
    total = sum(exps.values()) or 1.0
    return {k: v / total for k, v in exps.items()}


def compute_item_utilities(items: list[Item], tasks: list[MaxDiffTask]) -> list[ItemUtility]:
    """Aggregate item-level utility scores across all respondents."""
    shown_counts: dict[str, int] = defaultdict(int)
    best_counts: dict[str, int] = defaultdict(int)
    worst_counts: dict[str, int] = defaultdict(int)

    for t in tasks:
        for iid in t.items_shown:
            shown_counts[iid] += 1
        best_counts[t.best] += 1
        worst_counts[t.worst] += 1

    raw_scores: dict[str, float] = {}
    for item in items:
        shown = shown_counts.get(item.item_id, 0)
        if shown == 0:
            raw_scores[item.item_id] = 0.0
        else:
            raw_scores[item.item_id] = (
                best_counts.get(item.item_id, 0) - worst_counts.get(item.item_id, 0)
            ) / shown

    prob_scores = _softmax(raw_scores)

    # Rank by raw score, descending. Stable tie-break by label.
    ranked = sorted(items, key=lambda it: (-raw_scores[it.item_id], it.label))
    rank_lookup = {it.item_id: i + 1 for i, it in enumerate(ranked)}

    return [
        ItemUtility(
            item_id=it.item_id,
            label=it.label,
            times_shown=shown_counts.get(it.item_id, 0),
            times_best=best_counts.get(it.item_id, 0),
            times_worst=worst_counts.get(it.item_id, 0),
            best_minus_worst=best_counts.get(it.item_id, 0) - worst_counts.get(it.item_id, 0),
            raw_score=round(raw_scores[it.item_id], 4),
            probability_score=round(prob_scores.get(it.item_id, 0.0), 4),
            rank=rank_lookup[it.item_id],
        )
        for it in items
    ]


def compute_respondent_utilities(
    items: list[Item], tasks: list[MaxDiffTask]
) -> list[RespondentUtility]:
    """Per-respondent best-worst utility profile across the full item set.

    For each respondent we compute the same (best - worst) / shown statistic
    but restricted to that respondent's own task history. Items never shown
    to a respondent receive a utility of 0.0 (neutral).
    """
    by_resp: dict[str, list[MaxDiffTask]] = defaultdict(list)
    for t in tasks:
        by_resp[t.respondent_id].append(t)

    item_ids = [it.item_id for it in items]
    results: list[RespondentUtility] = []
    for rid, rtasks in by_resp.items():
        shown: dict[str, int] = defaultdict(int)
        best: dict[str, int] = defaultdict(int)
        worst: dict[str, int] = defaultdict(int)
        for t in rtasks:
            for iid in t.items_shown:
                shown[iid] += 1
            best[t.best] += 1
            worst[t.worst] += 1

        utilities: dict[str, float] = {}
        for iid in item_ids:
            s = shown.get(iid, 0)
            utilities[iid] = 0.0 if s == 0 else round((best.get(iid, 0) - worst.get(iid, 0)) / s, 4)

        results.append(
            RespondentUtility(
                respondent_id=rid,
                n_tasks=len(rtasks),
                utilities=utilities,
            )
        )
    results.sort(key=lambda r: r.respondent_id)
    return results
