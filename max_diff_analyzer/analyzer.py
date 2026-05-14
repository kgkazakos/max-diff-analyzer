"""Top-level analyser for max-diff-analyzer.

Public entry points:

* :func:`analyse` — given an items list + tasks list (already parsed),
  returns a fully-populated :class:`MaxDiffReport`.
* :func:`analyse_files` — convenience wrapper that loads from CSV.

LLM enrichment is on by default (``use_llm=True``) per the project standard:
all three supported backends are first-class. Pass ``use_llm=False`` to run
fully offline, or set ``llm_backend`` to override the default.
"""

from __future__ import annotations

from pathlib import Path

from .models import Item, MaxDiffReport, MaxDiffTask
from .parser import load_items, load_tasks
from .scoring import compute_item_utilities, compute_respondent_utilities
from .segmentation import segment_respondents


def _build_warnings(
    items: list[Item],
    tasks: list[MaxDiffTask],
) -> list[str]:
    warnings: list[str] = []
    n_resp = len({t.respondent_id for t in tasks})
    if n_resp < 30:
        warnings.append(
            f"Only {n_resp} respondents in the dataset. Utility scores will be noisy. "
            "Treat the ranking as directional, not definitive."
        )
    if len(items) < 5:
        warnings.append(
            f"Only {len(items)} items in the exercise. MaxDiff is most useful with "
            "8-30 items; with fewer than 5 a direct rank or rating may be cleaner."
        )
    if len(items) > 40:
        warnings.append(
            f"{len(items)} items is on the high side for MaxDiff. Respondent fatigue "
            "rises sharply past ~30 items; consider a sparse design and validate coverage."
        )
    # Check coverage — every item should appear in at least a few tasks
    shown: dict[str, int] = {it.item_id: 0 for it in items}
    for t in tasks:
        for iid in t.items_shown:
            if iid in shown:
                shown[iid] += 1
    under = [iid for iid, c in shown.items() if c < 5]
    if under:
        warnings.append(
            f"{len(under)} item(s) appear in fewer than 5 tasks: their scores are unreliable."
        )
    # Per-respondent task counts
    by_resp: dict[str, int] = {}
    for t in tasks:
        by_resp[t.respondent_id] = by_resp.get(t.respondent_id, 0) + 1
    light = [rid for rid, c in by_resp.items() if c < 5]
    if light:
        warnings.append(
            f"{len(light)} respondent(s) completed fewer than 5 tasks. "
            "Per-respondent utility profiles will be unstable for these."
        )
    return warnings


def analyse(
    items: list[Item],
    tasks: list[MaxDiffTask],
    *,
    use_llm: bool = True,
    llm_backend: str | None = None,
    study_context: str = "A MaxDiff preference exercise.",
    k_segments: int | None = None,
) -> MaxDiffReport:
    """Run the full pipeline: scoring, segmentation, optional LLM enrichment."""
    item_utilities = compute_item_utilities(items, tasks)
    respondent_utilities = compute_respondent_utilities(items, tasks)
    segments = segment_respondents(items, item_utilities, respondent_utilities, k=k_segments)
    warnings = _build_warnings(items, tasks)

    report = MaxDiffReport(
        n_respondents=len({t.respondent_id for t in tasks}),
        n_tasks=len(tasks),
        n_items=len(items),
        items=item_utilities,
        segments=segments,
        respondent_utilities=respondent_utilities,
        warnings=warnings,
    )

    if use_llm:
        # Import locally so callers that pass use_llm=False never need dspy installed
        # to be patchable. The module-level import in llm_narrator handles real availability.
        from . import llm_narrator

        backend = llm_backend or llm_narrator.DEFAULT_BACKEND
        cred_warning = llm_narrator.check_credentials(backend)
        if cred_warning:
            report.warnings.append(cred_warning)
        llm_narrator.enrich_items(report.items, study_context, backend=backend)
        llm_narrator.enrich_segments(report.segments, study_context, backend=backend)
        llm_narrator.enrich_narrative(report, study_context, backend=backend)
        report.llm_backend = backend

    return report


def analyse_files(
    items_path: str | Path,
    tasks_path: str | Path,
    *,
    use_llm: bool = True,
    llm_backend: str | None = None,
    study_context: str = "A MaxDiff preference exercise.",
    k_segments: int | None = None,
) -> MaxDiffReport:
    """Load CSVs and run :func:`analyse`."""
    items = load_items(items_path)
    valid_ids = {it.item_id for it in items}
    tasks = load_tasks(tasks_path, valid_item_ids=valid_ids)
    return analyse(
        items,
        tasks,
        use_llm=use_llm,
        llm_backend=llm_backend,
        study_context=study_context,
        k_segments=k_segments,
    )
