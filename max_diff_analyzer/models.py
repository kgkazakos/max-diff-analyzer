"""Core dataclasses for max-diff-analyzer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Item:
    """An item in a MaxDiff exercise (e.g. a feature, attribute, or concept)."""

    item_id: str
    label: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MaxDiffTask:
    """A single MaxDiff task: one respondent picking best & worst from a subset.

    Attributes
    ----------
    respondent_id : str
        Stable identifier for the respondent.
    task_id : str
        Identifier for the task within a respondent's sequence.
    items_shown : list[str]
        Item IDs shown in this task (typically 3-5 items).
    best : str
        Item ID picked as "most" / "best".
    worst : str
        Item ID picked as "least" / "worst".
    """

    respondent_id: str
    task_id: str
    items_shown: list[str]
    best: str
    worst: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ItemUtility:
    """Aggregate utility statistics for a single item across all respondents."""

    item_id: str
    label: str
    times_shown: int
    times_best: int
    times_worst: int
    best_minus_worst: int
    raw_score: float                 # (best - worst) / shown, range [-1, 1]
    probability_score: float         # softmax-rescaled probability share, sums to 1.0 across items
    rank: int
    llm_interpretation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RespondentUtility:
    """Per-respondent utility profile across the full item set."""

    respondent_id: str
    n_tasks: int
    utilities: dict[str, float]      # item_id -> individual raw score

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Segment:
    """A behavioural segment derived from respondent utility profiles."""

    segment_id: int
    label: str
    size: int
    share: float                     # share of respondents in this segment
    centroid: dict[str, float]       # item_id -> mean utility within segment
    top_items: list[str]             # top-ranked item labels for this segment
    bottom_items: list[str]          # bottom-ranked item labels for this segment
    respondent_ids: list[str] = field(default_factory=list)
    llm_persona_summary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MaxDiffReport:
    """Top-level analysis report for a MaxDiff exercise."""

    n_respondents: int
    n_tasks: int
    n_items: int
    items: list[ItemUtility]
    segments: list[Segment]
    respondent_utilities: list[RespondentUtility]
    warnings: list[str] = field(default_factory=list)
    llm_narrative: str | None = None
    llm_backend: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_respondents": self.n_respondents,
            "n_tasks": self.n_tasks,
            "n_items": self.n_items,
            "items": [i.to_dict() for i in self.items],
            "segments": [s.to_dict() for s in self.segments],
            "respondent_utilities": [r.to_dict() for r in self.respondent_utilities],
            "warnings": list(self.warnings),
            "llm_narrative": self.llm_narrative,
            "llm_backend": self.llm_backend,
        }
