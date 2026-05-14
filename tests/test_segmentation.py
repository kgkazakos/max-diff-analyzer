"""Tests for the segmentation module."""

from __future__ import annotations

from pathlib import Path

from max_diff_analyzer.parser import load_items, load_tasks
from max_diff_analyzer.scoring import (
    compute_item_utilities,
    compute_respondent_utilities,
)
from max_diff_analyzer.segmentation import segment_respondents

FIXTURES = Path(__file__).parent / "fixtures"


def _pipeline():
    items = load_items(FIXTURES / "items.csv")
    tasks = load_tasks(FIXTURES / "tasks.csv", valid_item_ids={i.item_id for i in items})
    iu = compute_item_utilities(items, tasks)
    ru = compute_respondent_utilities(items, tasks)
    return items, iu, ru


def test_segments_basic_shape() -> None:
    items, iu, ru = _pipeline()
    segments = segment_respondents(items, iu, ru, k=3)
    assert len(segments) == 3
    # Shares sum to ~1
    total = sum(s.share for s in segments)
    assert abs(total - 1.0) < 1e-3
    # Sizes sum to total respondents
    assert sum(s.size for s in segments) == len(ru)
    # Each segment has top and bottom items
    for s in segments:
        assert len(s.top_items) == 3
        assert len(s.bottom_items) == 3


def test_segments_auto_k() -> None:
    items, iu, ru = _pipeline()
    segments = segment_respondents(items, iu, ru, k=None)
    # auto-selected k in [2, 6] for our 8-respondent fixture
    assert 1 <= len(segments) <= 6


def test_segments_small_sample_fallback() -> None:
    """With < 4 respondents, segmentation collapses to one global segment."""
    from max_diff_analyzer.models import Item, MaxDiffTask
    from max_diff_analyzer.scoring import (
        compute_item_utilities,
        compute_respondent_utilities,
    )

    items = [Item("A", "A"), Item("B", "B"), Item("C", "C")]
    tasks = [
        MaxDiffTask("R1", "1", ["A", "B", "C"], best="A", worst="C"),
        MaxDiffTask("R2", "1", ["A", "B", "C"], best="A", worst="C"),
    ]
    iu = compute_item_utilities(items, tasks)
    ru = compute_respondent_utilities(items, tasks)
    segments = segment_respondents(items, iu, ru, k=3)
    assert len(segments) == 1
    assert segments[0].label == "All respondents"


def test_segments_deterministic_with_seed() -> None:
    items, iu, ru = _pipeline()
    a = segment_respondents(items, iu, ru, k=3, seed=42)
    b = segment_respondents(items, iu, ru, k=3, seed=42)
    assert [s.respondent_ids for s in a] == [s.respondent_ids for s in b]


def test_segments_centroid_keys_match_items() -> None:
    items, iu, ru = _pipeline()
    segments = segment_respondents(items, iu, ru, k=2)
    item_ids = {i.item_id for i in items}
    for s in segments:
        assert set(s.centroid.keys()) == item_ids
