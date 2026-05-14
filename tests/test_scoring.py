"""Tests for the scoring engine."""

from __future__ import annotations

from pathlib import Path

from max_diff_analyzer.parser import load_items, load_tasks
from max_diff_analyzer.scoring import (
    compute_item_utilities,
    compute_respondent_utilities,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _load():
    items = load_items(FIXTURES / "items.csv")
    tasks = load_tasks(FIXTURES / "tasks.csv", valid_item_ids={i.item_id for i in items})
    return items, tasks


def test_compute_item_utilities_basic() -> None:
    items, tasks = _load()
    utilities = compute_item_utilities(items, tasks)
    assert len(utilities) == len(items)
    # Probability scores must sum to 1
    total_prob = sum(u.probability_score for u in utilities)
    assert abs(total_prob - 1.0) < 1e-3
    # Every item must have at least one task where it was shown
    for u in utilities:
        assert u.times_shown > 0


def test_item_utilities_ranks_unique_and_complete() -> None:
    items, tasks = _load()
    utilities = compute_item_utilities(items, tasks)
    ranks = sorted(u.rank for u in utilities)
    assert ranks == list(range(1, len(items) + 1))


def test_item_utilities_score_range() -> None:
    items, tasks = _load()
    utilities = compute_item_utilities(items, tasks)
    for u in utilities:
        assert -1.0 <= u.raw_score <= 1.0
        assert 0.0 <= u.probability_score <= 1.0


def test_item_utilities_best_worst_consistency() -> None:
    """If item X is always picked best and never worst, its raw score is +1."""
    from max_diff_analyzer.models import Item, MaxDiffTask

    items = [Item("X", "X"), Item("Y", "Y"), Item("Z", "Z")]
    tasks = [
        MaxDiffTask("R1", "1", ["X", "Y", "Z"], best="X", worst="Z"),
        MaxDiffTask("R1", "2", ["X", "Y", "Z"], best="X", worst="Z"),
        MaxDiffTask("R2", "1", ["X", "Y", "Z"], best="X", worst="Z"),
    ]
    utilities = compute_item_utilities(items, tasks)
    by_id = {u.item_id: u for u in utilities}
    assert by_id["X"].raw_score == 1.0
    assert by_id["Z"].raw_score == -1.0
    assert by_id["X"].rank == 1
    assert by_id["Z"].rank == 3


def test_respondent_utilities_one_per_respondent() -> None:
    items, tasks = _load()
    rutils = compute_respondent_utilities(items, tasks)
    n_resp = len({t.respondent_id for t in tasks})
    assert len(rutils) == n_resp
    # Each respondent profile covers every item
    for r in rutils:
        assert set(r.utilities.keys()) == {i.item_id for i in items}


def test_respondent_utilities_never_shown_is_neutral() -> None:
    """Items never shown to a respondent receive utility 0.0."""
    from max_diff_analyzer.models import Item, MaxDiffTask

    items = [Item("A", "A"), Item("B", "B"), Item("C", "C"), Item("D", "D")]
    tasks = [
        MaxDiffTask("R1", "1", ["A", "B", "C"], best="A", worst="C"),
    ]
    rutils = compute_respondent_utilities(items, tasks)
    assert rutils[0].utilities["D"] == 0.0
