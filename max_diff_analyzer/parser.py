"""Input parsing for max-diff-analyzer.

Supports two CSV formats:

1. **Items file** (required) — defines the full item set:

       item_id,label
       A,Free shipping
       B,Loyalty rewards
       ...

2. **Tasks file** (required) — one row per task per respondent:

       respondent_id,task_id,items_shown,best,worst
       R001,1,A|B|C|D,A,D
       R001,2,B|C|E|F,E,B
       ...

The ``items_shown`` column is a pipe-delimited list of item IDs that appeared in
that task. ``best`` and ``worst`` must be IDs that appear in ``items_shown``.

A combined JSON format is also accepted via :func:`load_json`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .models import Item, MaxDiffTask


class MaxDiffInputError(ValueError):
    """Raised when MaxDiff input data is malformed."""


def load_items(path: str | Path) -> list[Item]:
    """Load the items file (``item_id,label``)."""
    p = Path(path)
    if not p.exists():
        raise MaxDiffInputError(f"Items file not found: {path}")

    items: list[Item] = []
    seen: set[str] = set()
    with p.open() as f:
        reader = csv.DictReader(f)
        required = {"item_id", "label"}
        if not required.issubset({c.strip() for c in (reader.fieldnames or [])}):
            raise MaxDiffInputError(
                f"Items file must have columns 'item_id' and 'label'. Got: {reader.fieldnames}"
            )
        for row in reader:
            iid = (row.get("item_id") or "").strip()
            label = (row.get("label") or "").strip()
            if not iid or not label:
                continue
            if iid in seen:
                raise MaxDiffInputError(f"Duplicate item_id in items file: {iid}")
            seen.add(iid)
            items.append(Item(item_id=iid, label=label))
    if not items:
        raise MaxDiffInputError("Items file contained no valid rows.")
    return items


def load_tasks(path: str | Path, valid_item_ids: set[str] | None = None) -> list[MaxDiffTask]:
    """Load the tasks file. Validates structure and (optionally) IDs."""
    p = Path(path)
    if not p.exists():
        raise MaxDiffInputError(f"Tasks file not found: {path}")

    tasks: list[MaxDiffTask] = []
    with p.open() as f:
        reader = csv.DictReader(f)
        required = {"respondent_id", "task_id", "items_shown", "best", "worst"}
        if not required.issubset({c.strip() for c in (reader.fieldnames or [])}):
            raise MaxDiffInputError(
                f"Tasks file must have columns {sorted(required)}. Got: {reader.fieldnames}"
            )
        for line_idx, row in enumerate(reader, start=2):
            rid = (row.get("respondent_id") or "").strip()
            tid = (row.get("task_id") or "").strip()
            raw_shown = (row.get("items_shown") or "").strip()
            best = (row.get("best") or "").strip()
            worst = (row.get("worst") or "").strip()
            if not (rid and tid and raw_shown and best and worst):
                continue
            shown = [s.strip() for s in raw_shown.split("|") if s.strip()]
            if len(shown) < 2:
                raise MaxDiffInputError(
                    f"Line {line_idx}: items_shown must contain at least 2 items (got {shown})."
                )
            if best not in shown:
                raise MaxDiffInputError(
                    f"Line {line_idx}: best '{best}' not in items_shown {shown}."
                )
            if worst not in shown:
                raise MaxDiffInputError(
                    f"Line {line_idx}: worst '{worst}' not in items_shown {shown}."
                )
            if best == worst:
                raise MaxDiffInputError(
                    f"Line {line_idx}: best and worst cannot be the same item ({best})."
                )
            if valid_item_ids is not None:
                unknown = set(shown) - valid_item_ids
                if unknown:
                    raise MaxDiffInputError(
                        f"Line {line_idx}: unknown item_id(s) {sorted(unknown)} not in items file."
                    )
            tasks.append(
                MaxDiffTask(
                    respondent_id=rid,
                    task_id=tid,
                    items_shown=shown,
                    best=best,
                    worst=worst,
                )
            )
    if not tasks:
        raise MaxDiffInputError("Tasks file contained no valid rows.")
    return tasks


def load_json(path: str | Path) -> tuple[list[Item], list[MaxDiffTask]]:
    """Load a combined JSON file with ``items`` and ``tasks`` keys."""
    p = Path(path)
    if not p.exists():
        raise MaxDiffInputError(f"JSON file not found: {path}")
    data = json.loads(p.read_text())
    if "items" not in data or "tasks" not in data:
        raise MaxDiffInputError("JSON input must contain 'items' and 'tasks' keys.")
    items = [Item(item_id=i["item_id"], label=i["label"]) for i in data["items"]]
    valid_ids = {i.item_id for i in items}
    tasks: list[MaxDiffTask] = []
    for t in data["tasks"]:
        shown = list(t["items_shown"])
        if t["best"] not in shown or t["worst"] not in shown or t["best"] == t["worst"]:
            raise MaxDiffInputError(f"Invalid task: {t}")
        if not set(shown).issubset(valid_ids):
            raise MaxDiffInputError(f"Task references unknown item_id: {t}")
        tasks.append(
            MaxDiffTask(
                respondent_id=str(t["respondent_id"]),
                task_id=str(t["task_id"]),
                items_shown=shown,
                best=str(t["best"]),
                worst=str(t["worst"]),
            )
        )
    return items, tasks
