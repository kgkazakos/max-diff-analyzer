"""LLM enrichment layer for max-diff-analyzer.

Wraps DSPy ChainOfThought signatures for three things:

1. ``ItemInterpretation`` — a one-sentence interpretation of why each item
   sits where it does in the ranking.
2. ``SegmentPersona`` — a 2-3 sentence persona summary for each segment.
3. ``MaxDiffNarrative`` — an overall plain-language summary of the study.

Three backends are supported out-of-the-box. All run through ``litellm`` via
DSPy, so the exact provider syntax is:

    openai/gpt-5.5
    anthropic/claude-opus-4-7
    gemini/gemini-3.1-pro

Module-level imports are wrapped in a try/except so that the rule-based
pipeline keeps working if DSPy / litellm are not installed in some
constrained environment (e.g. offline CI without the extras). Tests patch
this module to exercise the LLM path without live API calls.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .models import ItemUtility, MaxDiffReport, Segment

try:  # pragma: no cover - import guard
    import dspy  # type: ignore

    _DSPY_AVAILABLE = True
except Exception:  # pragma: no cover
    dspy = None  # type: ignore
    _DSPY_AVAILABLE = False


SUPPORTED_BACKENDS = (
    "anthropic/claude-opus-4-7",
    "openai/gpt-5.5",
    "gemini/gemini-3.1-pro",
)
DEFAULT_BACKEND = "anthropic/claude-opus-4-7"


def _configure_dspy(backend: str) -> Any:
    """Configure a DSPy LM for the requested backend. Returns the LM object."""
    if not _DSPY_AVAILABLE:
        raise RuntimeError(
            "dspy is not installed. Install with `pip install max-diff-analyzer` "
            "(LLM deps are core) or pass --no-llm."
        )
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported LLM backend: {backend}. Choose from {list(SUPPORTED_BACKENDS)}."
        )
    # API keys are read from env by litellm: OPENAI_API_KEY / ANTHROPIC_API_KEY /
    # GOOGLE_API_KEY (or GEMINI_API_KEY). We do not log or store them.
    lm = dspy.LM(backend, temperature=0.2, max_tokens=600)
    dspy.configure(lm=lm)
    return lm


if _DSPY_AVAILABLE:  # pragma: no cover - heavy class definitions

    class _ItemInterpretationSig(dspy.Signature):
        """Explain why an item sits where it does in a MaxDiff ranking.

        Be concise (one sentence). Do not invent details about respondents that
        are not in the data. Speak as a UX researcher, not a marketer.
        """

        study_context: str = dspy.InputField(desc="Brief context on what was being tested.")
        item_label: str = dspy.InputField()
        rank: int = dspy.InputField()
        total_items: int = dspy.InputField()
        raw_score: float = dspy.InputField(desc="(best - worst) / shown, range [-1, 1]")
        probability_score: float = dspy.InputField(desc="softmax probability share")
        interpretation: str = dspy.OutputField(desc="One concise sentence.")

    class _SegmentPersonaSig(dspy.Signature):
        """Write a 2-3 sentence persona summary for a respondent segment.

        Ground the persona in the segment's top and bottom items. Use neutral,
        observational language. Do not invent demographics.
        """

        study_context: str = dspy.InputField()
        segment_label: str = dspy.InputField()
        size: int = dspy.InputField()
        share: float = dspy.InputField()
        top_items: list[str] = dspy.InputField()
        bottom_items: list[str] = dspy.InputField()
        persona: str = dspy.OutputField(desc="Two or three sentences.")

    class _NarrativeSig(dspy.Signature):
        """Write an executive plain-language summary of a MaxDiff study.

        Structure:
        1. One sentence on the strongest signal (top items).
        2. One sentence on the weakest signal (bottom items).
        3. One sentence on segmentation, if any segment shows meaningfully
           different preferences from the rest.
        4. One sentence flagging at most ONE caveat (e.g. small sample, narrow
           item set). Skip if nothing material to flag.

        No hype. No marketing. UX-research register.
        """

        study_context: str = dspy.InputField()
        n_respondents: int = dspy.InputField()
        n_items: int = dspy.InputField()
        top_items_json: str = dspy.InputField()
        bottom_items_json: str = dspy.InputField()
        segments_json: str = dspy.InputField()
        warnings_json: str = dspy.InputField()
        narrative: str = dspy.OutputField(desc="3-4 short paragraphs.")


def enrich_items(
    items: list[ItemUtility],
    study_context: str,
    backend: str = DEFAULT_BACKEND,
) -> list[ItemUtility]:
    """Add a one-line LLM interpretation to each item utility."""
    _configure_dspy(backend)
    if not _DSPY_AVAILABLE:  # pragma: no cover
        return items
    predictor = dspy.ChainOfThought(_ItemInterpretationSig)
    total = len(items)
    for it in items:
        try:
            result = predictor(
                study_context=study_context,
                item_label=it.label,
                rank=it.rank,
                total_items=total,
                raw_score=it.raw_score,
                probability_score=it.probability_score,
            )
            it.llm_interpretation = (getattr(result, "interpretation", "") or "").strip() or None
        except Exception as e:  # pragma: no cover - network / API failures
            it.llm_interpretation = f"[LLM enrichment failed: {type(e).__name__}]"
    return items


def enrich_segments(
    segments: list[Segment],
    study_context: str,
    backend: str = DEFAULT_BACKEND,
) -> list[Segment]:
    """Add a 2-3 sentence persona summary to each segment."""
    _configure_dspy(backend)
    if not _DSPY_AVAILABLE:  # pragma: no cover
        return segments
    predictor = dspy.ChainOfThought(_SegmentPersonaSig)
    for seg in segments:
        try:
            result = predictor(
                study_context=study_context,
                segment_label=seg.label,
                size=seg.size,
                share=seg.share,
                top_items=seg.top_items,
                bottom_items=seg.bottom_items,
            )
            seg.llm_persona_summary = (getattr(result, "persona", "") or "").strip() or None
        except Exception as e:  # pragma: no cover
            seg.llm_persona_summary = f"[LLM enrichment failed: {type(e).__name__}]"
    return segments


def enrich_narrative(
    report: MaxDiffReport,
    study_context: str,
    backend: str = DEFAULT_BACKEND,
) -> MaxDiffReport:
    """Generate a top-level plain-language narrative for the full report."""
    _configure_dspy(backend)
    if not _DSPY_AVAILABLE:  # pragma: no cover
        return report
    predictor = dspy.ChainOfThought(_NarrativeSig)

    ranked = sorted(report.items, key=lambda x: x.rank)
    top = [
        {"label": i.label, "raw_score": i.raw_score, "probability_score": i.probability_score}
        for i in ranked[:5]
    ]
    bottom = [
        {"label": i.label, "raw_score": i.raw_score, "probability_score": i.probability_score}
        for i in ranked[-5:][::-1]
    ]
    seg_payload = [
        {
            "label": s.label,
            "size": s.size,
            "share": s.share,
            "top_items": s.top_items,
            "bottom_items": s.bottom_items,
        }
        for s in report.segments
    ]
    try:
        result = predictor(
            study_context=study_context,
            n_respondents=report.n_respondents,
            n_items=report.n_items,
            top_items_json=json.dumps(top, ensure_ascii=False),
            bottom_items_json=json.dumps(bottom, ensure_ascii=False),
            segments_json=json.dumps(seg_payload, ensure_ascii=False),
            warnings_json=json.dumps(report.warnings, ensure_ascii=False),
        )
        report.llm_narrative = (getattr(result, "narrative", "") or "").strip() or None
        report.llm_backend = backend
    except Exception as e:  # pragma: no cover
        report.llm_narrative = f"[LLM enrichment failed: {type(e).__name__}]"
        report.llm_backend = backend
    return report


def check_credentials(backend: str) -> str | None:
    """Return a human-readable warning if the env var for a backend is missing."""
    expected = {
        "anthropic/claude-opus-4-7": "ANTHROPIC_API_KEY",
        "openai/gpt-5.5": "OPENAI_API_KEY",
        "gemini/gemini-3.1-pro": "GOOGLE_API_KEY",
    }
    env_var = expected.get(backend)
    if env_var and not os.environ.get(env_var):
        return (
            f"Backend '{backend}' is selected but {env_var} is not set. "
            "LLM enrichment will fail at request time."
        )
    return None
