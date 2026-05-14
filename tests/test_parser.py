"""Tests for the input parser."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from max_diff_analyzer.parser import (
    MaxDiffInputError,
    load_items,
    load_json,
    load_tasks,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_load_items_happy_path() -> None:
    items = load_items(FIXTURES / "items.csv")
    assert len(items) == 8
    assert items[0].item_id == "A"
    assert items[0].label == "Free shipping"


def test_load_items_missing_file() -> None:
    with pytest.raises(MaxDiffInputError, match="not found"):
        load_items("/nonexistent/items.csv")


def test_load_items_missing_columns(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    p.write_text("id,name\nA,foo\n")
    with pytest.raises(MaxDiffInputError, match="item_id"):
        load_items(p)


def test_load_items_duplicate_id(tmp_path: Path) -> None:
    p = tmp_path / "dup.csv"
    p.write_text("item_id,label\nA,One\nA,Two\n")
    with pytest.raises(MaxDiffInputError, match="Duplicate"):
        load_items(p)


def test_load_tasks_happy_path() -> None:
    items = load_items(FIXTURES / "items.csv")
    tasks = load_tasks(FIXTURES / "tasks.csv", valid_item_ids={i.item_id for i in items})
    assert len(tasks) == 32
    assert tasks[0].respondent_id == "R001"
    assert tasks[0].items_shown == ["A", "B", "C", "D"]
    assert tasks[0].best == "D"
    assert tasks[0].worst == "B"


def test_load_tasks_best_not_in_shown(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    p.write_text(
        "respondent_id,task_id,items_shown,best,worst\nR1,1,A|B|C,Z,A\n"
    )
    with pytest.raises(MaxDiffInputError, match="best 'Z'"):
        load_tasks(p)


def test_load_tasks_best_equals_worst(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    p.write_text(
        "respondent_id,task_id,items_shown,best,worst\nR1,1,A|B|C,A,A\n"
    )
    with pytest.raises(MaxDiffInputError, match="cannot be the same"):
        load_tasks(p)


def test_load_tasks_unknown_id(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    p.write_text(
        "respondent_id,task_id,items_shown,best,worst\nR1,1,A|B|Z,A,Z\n"
    )
    with pytest.raises(MaxDiffInputError, match="unknown item_id"):
        load_tasks(p, valid_item_ids={"A", "B"})


def test_load_tasks_too_few_items(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    p.write_text(
        "respondent_id,task_id,items_shown,best,worst\nR1,1,A,A,A\n"
    )
    with pytest.raises(MaxDiffInputError, match="at least 2 items"):
        load_tasks(p)


def test_load_json_round_trip(tmp_path: Path) -> None:
    payload = {
        "items": [
            {"item_id": "A", "label": "Alpha"},
            {"item_id": "B", "label": "Beta"},
            {"item_id": "C", "label": "Gamma"},
        ],
        "tasks": [
            {
                "respondent_id": "R1",
                "task_id": "1",
                "items_shown": ["A", "B", "C"],
                "best": "A",
                "worst": "C",
            }
        ],
    }
    p = tmp_path / "payload.json"
    p.write_text(json.dumps(payload))
    items, tasks = load_json(p)
    assert len(items) == 3
    assert len(tasks) == 1
    assert tasks[0].best == "A"


def test_load_json_invalid_payload(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"items": []}))
    with pytest.raises(MaxDiffInputError, match="must contain"):
        load_json(p)
