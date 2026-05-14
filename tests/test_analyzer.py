"""Tests for the top-level analyser, including LLM patching."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from max_diff_analyzer.analyzer import analyse, analyse_files
from max_diff_analyzer.models import MaxDiffReport
from max_diff_analyzer.parser import load_items, load_tasks

FIXTURES = Path(__file__).parent / "fixtures"


def test_analyse_no_llm() -> None:
    items = load_items(FIXTURES / "items.csv")
    tasks = load_tasks(FIXTURES / "tasks.csv", valid_item_ids={i.item_id for i in items})
    report = analyse(items, tasks, use_llm=False)
    assert isinstance(report, MaxDiffReport)
    assert report.n_respondents == 8
    assert report.n_items == 8
    assert report.n_tasks == 32
    assert report.llm_narrative is None
    assert report.llm_backend is None
    for i in report.items:
        assert i.llm_interpretation is None


def test_analyse_files_no_llm() -> None:
    report = analyse_files(FIXTURES / "items.csv", FIXTURES / "tasks.csv", use_llm=False)
    assert report.n_respondents == 8


def test_analyse_warnings_small_sample() -> None:
    items = load_items(FIXTURES / "items.csv")
    tasks = load_tasks(FIXTURES / "tasks.csv", valid_item_ids={i.item_id for i in items})
    report = analyse(items, tasks, use_llm=False)
    # Our fixture has only 8 respondents — should trip the small-sample warning
    assert any("respondents" in w.lower() for w in report.warnings)


def test_analyse_with_llm_patched() -> None:
    """Verify the LLM enrichment path is wired correctly by patching the layer."""
    items = load_items(FIXTURES / "items.csv")
    tasks = load_tasks(FIXTURES / "tasks.csv", valid_item_ids={i.item_id for i in items})

    def fake_enrich_items(item_utils, study_context, backend):  # type: ignore[no-untyped-def]
        for iu in item_utils:
            iu.llm_interpretation = f"FAKE-INTERP-{iu.item_id}"
        return item_utils

    def fake_enrich_segments(segments, study_context, backend):  # type: ignore[no-untyped-def]
        for s in segments:
            s.llm_persona_summary = f"FAKE-PERSONA-{s.segment_id}"
        return segments

    def fake_enrich_narrative(report, study_context, backend):  # type: ignore[no-untyped-def]
        report.llm_narrative = "FAKE-NARRATIVE"
        report.llm_backend = backend
        return report

    def fake_check_credentials(backend):  # type: ignore[no-untyped-def]
        return None

    with (
        patch("max_diff_analyzer.llm_narrator.enrich_items", side_effect=fake_enrich_items),
        patch(
            "max_diff_analyzer.llm_narrator.enrich_segments", side_effect=fake_enrich_segments
        ),
        patch(
            "max_diff_analyzer.llm_narrator.enrich_narrative", side_effect=fake_enrich_narrative
        ),
        patch(
            "max_diff_analyzer.llm_narrator.check_credentials",
            side_effect=fake_check_credentials,
        ),
    ):
        report = analyse(items, tasks, use_llm=True, llm_backend="openai/gpt-5.5")

    assert report.llm_narrative == "FAKE-NARRATIVE"
    assert report.llm_backend == "openai/gpt-5.5"
    for iu in report.items:
        assert iu.llm_interpretation == f"FAKE-INTERP-{iu.item_id}"
    for s in report.segments:
        assert s.llm_persona_summary == f"FAKE-PERSONA-{s.segment_id}"


def test_report_to_dict_round_trip() -> None:
    report = analyse_files(FIXTURES / "items.csv", FIXTURES / "tasks.csv", use_llm=False)
    d = report.to_dict()
    assert d["n_respondents"] == 8
    assert isinstance(d["items"], list)
    assert isinstance(d["segments"], list)
    assert isinstance(d["respondent_utilities"], list)
    assert all("rank" in i for i in d["items"])
