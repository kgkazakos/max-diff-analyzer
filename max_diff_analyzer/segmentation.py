"""Behavioural segmentation for max-diff-analyzer.

We use lightweight k-means (Lloyd's algorithm with k-means++ initialisation)
on respondent utility profiles. No scikit-learn dependency — keeps the install
footprint small and the core deterministic.

Choice of k:
* If the caller supplies ``k``, that is used.
* Otherwise we use a simple silhouette-style sweep across k=2..min(6, n//5)
  and pick the k that maximises mean within-cluster cohesion minus
  between-cluster proximity. Falls back to k=2 for small samples.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict

from .models import Item, ItemUtility, RespondentUtility, Segment


def _euclidean(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)))


def _vectorise(profile: RespondentUtility, item_order: list[str]) -> list[float]:
    return [profile.utilities.get(iid, 0.0) for iid in item_order]


def _kmeans_plus_plus_init(
    vectors: list[list[float]], k: int, rng: random.Random
) -> list[list[float]]:
    """Standard k-means++ seeding."""
    centers: list[list[float]] = [vectors[rng.randrange(len(vectors))]]
    while len(centers) < k:
        d2 = [min(_euclidean(v, c) ** 2 for c in centers) for v in vectors]
        total = sum(d2) or 1.0
        probs = [d / total for d in d2]
        cum = 0.0
        r = rng.random()
        chosen_idx = 0
        for i, p in enumerate(probs):
            cum += p
            if r <= cum:
                chosen_idx = i
                break
        centers.append(vectors[chosen_idx])
    return [list(c) for c in centers]


def _kmeans(
    vectors: list[list[float]],
    k: int,
    max_iter: int = 100,
    seed: int = 42,
) -> tuple[list[int], list[list[float]]]:
    """Run k-means. Returns (labels, centroids)."""
    rng = random.Random(seed)
    centers = _kmeans_plus_plus_init(vectors, k, rng)
    labels = [0] * len(vectors)
    dim = len(vectors[0])
    for _ in range(max_iter):
        new_labels: list[int] = []
        for v in vectors:
            best_c = 0
            best_d = float("inf")
            for ci, c in enumerate(centers):
                d = _euclidean(v, c)
                if d < best_d:
                    best_d = d
                    best_c = ci
            new_labels.append(best_c)
        if new_labels == labels:
            break
        labels = new_labels
        # Recompute centroids
        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for v, lbl in zip(vectors, labels, strict=True):
            counts[lbl] += 1
            for j in range(dim):
                sums[lbl][j] += v[j]
        for ci in range(k):
            if counts[ci] > 0:
                centers[ci] = [s / counts[ci] for s in sums[ci]]
    return labels, centers


def _mean_intracluster_distance(
    vectors: list[list[float]], labels: list[int], centers: list[list[float]]
) -> float:
    total = 0.0
    for v, lbl in zip(vectors, labels, strict=True):
        total += _euclidean(v, centers[lbl])
    return total / max(len(vectors), 1)


def _choose_k(vectors: list[list[float]], k_max: int) -> int:
    """Pick a reasonable k by minimising intracluster distance with a small penalty."""
    n = len(vectors)
    k_max = max(2, min(k_max, max(2, n // 5)))
    best_k = 2
    best_score = float("inf")
    for k in range(2, k_max + 1):
        labels, centers = _kmeans(vectors, k, seed=42)
        intra = _mean_intracluster_distance(vectors, labels, centers)
        # Penalise complexity gently
        score = intra + 0.05 * k
        if score < best_score:
            best_score = score
            best_k = k
    return best_k


def segment_respondents(
    items: list[Item],
    item_utilities: list[ItemUtility],
    respondent_utilities: list[RespondentUtility],
    k: int | None = None,
    seed: int = 42,
) -> list[Segment]:
    """Cluster respondents on their utility profiles and label segments.

    Parameters
    ----------
    items, item_utilities, respondent_utilities
        Outputs from the scoring stage.
    k : int | None
        Number of segments. If None, chosen automatically (range 2-6).
    seed : int
        Random seed for reproducibility.
    """
    if len(respondent_utilities) < 4:
        # Not enough respondents to segment — return one global segment.
        item_order = [it.item_id for it in items]
        centroid = {iu.item_id: iu.raw_score for iu in item_utilities}
        ranked = sorted(item_utilities, key=lambda x: -x.raw_score)
        return [
            Segment(
                segment_id=0,
                label="All respondents",
                size=len(respondent_utilities),
                share=1.0,
                centroid=centroid,
                top_items=[i.label for i in ranked[:3]],
                bottom_items=[i.label for i in ranked[-3:]][::-1],
                respondent_ids=[r.respondent_id for r in respondent_utilities],
            )
        ]

    item_order = [it.item_id for it in items]
    label_lookup = {it.item_id: it.label for it in items}
    vectors = [_vectorise(p, item_order) for p in respondent_utilities]

    if k is None:
        k = _choose_k(vectors, k_max=6)

    labels, centers = _kmeans(vectors, k=k, seed=seed)

    by_cluster: dict[int, list[str]] = defaultdict(list)
    for rid_profile, lbl in zip(respondent_utilities, labels, strict=True):
        by_cluster[lbl].append(rid_profile.respondent_id)

    segments: list[Segment] = []
    total = len(respondent_utilities)
    for ci in sorted(by_cluster.keys()):
        centroid_dict = {iid: round(centers[ci][i], 4) for i, iid in enumerate(item_order)}
        ranked_ids = sorted(item_order, key=lambda iid: -centroid_dict[iid])
        top = [label_lookup[i] for i in ranked_ids[:3]]
        bottom = [label_lookup[i] for i in ranked_ids[-3:]][::-1]
        top_label = top[0] if top else f"Segment {ci + 1}"
        segments.append(
            Segment(
                segment_id=ci,
                label=f"Segment {ci + 1}: prioritises {top_label}",
                size=len(by_cluster[ci]),
                share=round(len(by_cluster[ci]) / total, 4),
                centroid=centroid_dict,
                top_items=top,
                bottom_items=bottom,
                respondent_ids=sorted(by_cluster[ci]),
            )
        )
    # Sort segments by size descending for stable presentation
    segments.sort(key=lambda s: -s.size)
    for new_idx, s in enumerate(segments):
        s.segment_id = new_idx
    return segments
