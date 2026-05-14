"""Command-line interface for max-diff-analyzer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from .analyzer import analyse_files
from .llm_narrator import DEFAULT_BACKEND, SUPPORTED_BACKENDS

console = Console()


@click.group()
@click.version_option()
def cli() -> None:
    """max-diff-analyzer — score, segment, and narrate MaxDiff studies."""


@cli.command()
@click.option(
    "--items",
    "items_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to items CSV (columns: item_id, label).",
)
@click.option(
    "--tasks",
    "tasks_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to tasks CSV (columns: respondent_id, task_id, items_shown, best, worst).",
)
@click.option(
    "--context",
    "study_context",
    type=str,
    default="A MaxDiff preference exercise.",
    show_default=True,
    help="One-line description of what the study is about. Used in LLM prompts.",
)
@click.option(
    "--k",
    "k_segments",
    type=int,
    default=None,
    help="Number of behavioural segments. Auto-selected if omitted.",
)
@click.option(
    "--llm-backend",
    type=click.Choice(list(SUPPORTED_BACKENDS), case_sensitive=False),
    default=DEFAULT_BACKEND,
    show_default=True,
    help="LLM backend for enrichment.",
)
@click.option(
    "--no-llm",
    "no_llm",
    is_flag=True,
    default=False,
    help="Skip LLM enrichment entirely.",
)
@click.option(
    "--json-output",
    "json_output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write the full report as JSON to this path.",
)
def analyse(
    items_path: Path,
    tasks_path: Path,
    study_context: str,
    k_segments: int | None,
    llm_backend: str,
    no_llm: bool,
    json_output: Path | None,
) -> None:
    """Score items, segment respondents, optionally enrich with an LLM narrative."""
    try:
        report = analyse_files(
            items_path,
            tasks_path,
            use_llm=not no_llm,
            llm_backend=llm_backend,
            study_context=study_context,
            k_segments=k_segments,
        )
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(2)

    _render_summary(report)

    if json_output is not None:
        json_output.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        console.print(f"\n[green]Wrote JSON report to[/green] {json_output}")


def _render_summary(report) -> None:  # type: ignore[no-untyped-def]
    console.rule("[bold cyan]MaxDiff Analysis Report[/bold cyan]")
    console.print(
        f"Respondents: [bold]{report.n_respondents}[/bold]   "
        f"Tasks: [bold]{report.n_tasks}[/bold]   "
        f"Items: [bold]{report.n_items}[/bold]   "
        f"Segments: [bold]{len(report.segments)}[/bold]"
    )
    if report.llm_backend:
        console.print(f"LLM backend: [magenta]{report.llm_backend}[/magenta]")

    table = Table(title="Item rankings", show_lines=False)
    table.add_column("Rank", justify="right", style="cyan", no_wrap=True)
    table.add_column("Item")
    table.add_column("Raw score", justify="right")
    table.add_column("Prob. share", justify="right")
    table.add_column("Shown / Best / Worst", justify="right")
    for it in sorted(report.items, key=lambda x: x.rank):
        table.add_row(
            str(it.rank),
            it.label,
            f"{it.raw_score:+.3f}",
            f"{it.probability_score:.3f}",
            f"{it.times_shown} / {it.times_best} / {it.times_worst}",
        )
    console.print(table)

    if report.segments:
        seg_table = Table(title="Behavioural segments", show_lines=True)
        seg_table.add_column("ID", justify="right", style="cyan")
        seg_table.add_column("Label")
        seg_table.add_column("Size", justify="right")
        seg_table.add_column("Share", justify="right")
        seg_table.add_column("Top items")
        seg_table.add_column("Bottom items")
        for s in report.segments:
            seg_table.add_row(
                str(s.segment_id),
                s.label,
                str(s.size),
                f"{s.share:.0%}",
                ", ".join(s.top_items),
                ", ".join(s.bottom_items),
            )
        console.print(seg_table)

    if report.llm_narrative:
        console.rule("[bold magenta]LLM narrative[/bold magenta]")
        console.print(report.llm_narrative)

    if report.warnings:
        console.rule("[bold yellow]Warnings[/bold yellow]")
        for w in report.warnings:
            console.print(f"[yellow]•[/yellow] {w}")


@cli.command()
def ui() -> None:
    """Launch the Streamlit UI."""
    import subprocess
    from importlib.resources import files

    app_path = files("max_diff_analyzer").joinpath("streamlit_app.py")
    subprocess.run(["streamlit", "run", str(app_path)], check=False)


if __name__ == "__main__":  # pragma: no cover
    cli()
