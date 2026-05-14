"""Basic usage example for max-diff-analyzer.

Run with:
    python examples/basic_usage.py
"""

from __future__ import annotations

from pathlib import Path

from max_diff_analyzer import analyse_files

FIXTURES = Path(__file__).parent.parent / "tests" / "fixtures"


def main() -> None:
    # Run with no LLM enrichment — fully offline, zero API calls
    report = analyse_files(
        FIXTURES / "items.csv",
        FIXTURES / "tasks.csv",
        use_llm=False,
        study_context="E-commerce checkout feature preferences",
    )

    print(f"\nStudy: {report.n_respondents} respondents, "
          f"{report.n_items} items, {report.n_tasks} tasks\n")

    print("=== Item rankings ===")
    for it in sorted(report.items, key=lambda x: x.rank):
        print(
            f"  #{it.rank:>2}  {it.label:<32}"
            f"  raw={it.raw_score:+.3f}  prob={it.probability_score:.3f}"
        )

    print(f"\n=== Segments ({len(report.segments)}) ===")
    for s in report.segments:
        print(f"  {s.label}  ({s.size} respondents, {s.share:.0%})")
        print(f"    Top:    {', '.join(s.top_items)}")
        print(f"    Bottom: {', '.join(s.bottom_items)}")

    if report.warnings:
        print("\n=== Warnings ===")
        for w in report.warnings:
            print(f"  ! {w}")


if __name__ == "__main__":
    main()
