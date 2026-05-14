"""max-diff-analyzer — LLM-assisted MaxDiff preference analysis."""

from .analyzer import analyse, analyse_files
from .models import (
    Item,
    ItemUtility,
    MaxDiffReport,
    MaxDiffTask,
    RespondentUtility,
    Segment,
)
from .parser import MaxDiffInputError, load_items, load_json, load_tasks
from .scoring import compute_item_utilities, compute_respondent_utilities
from .segmentation import segment_respondents

__version__ = "0.1.0"

__all__ = [
    "Item",
    "ItemUtility",
    "MaxDiffInputError",
    "MaxDiffReport",
    "MaxDiffTask",
    "RespondentUtility",
    "Segment",
    "analyse",
    "analyse_files",
    "compute_item_utilities",
    "compute_respondent_utilities",
    "load_items",
    "load_json",
    "load_tasks",
    "segment_respondents",
]
