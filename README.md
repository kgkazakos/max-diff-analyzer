# max-diff-analyzer

**LLM-assisted MaxDiff preference analysis — scoring, segmentation, and narrative output.**

`max-diff-analyzer` turns raw MaxDiff (Maximum Difference Scaling, also called Best-Worst Scaling) survey exports into ranked item utilities, behavioural segments, and a plain-language research narrative. It runs fully offline by default, with optional LLM enrichment across three first-class backends.

Part of the **[CPR Orbital Series](https://github.com/kgkazakos)** — 40 open-source tools for AI-native product research infrastructure, shipping at a near-daily cadence through December 2026. Tool 25 of 40.

---

## What this is — and what it is not

**What this is:** A practitioner-grade analyser for MaxDiff studies. It scores items, identifies behavioural segments, and produces a research-ready summary. It is designed to drop into the moment between "data collected" and "insights briefed."

**What this is not:** A replacement for Hierarchical Bayes utility estimation (e.g. Sawtooth Lighthouse). HB remains the gold standard for individual-level utilities at scale. This tool uses a transparent best-worst counting method with softmax rescaling — fast, interpretable, and sufficient for ranking and segmentation decisions in most product research contexts. HB integration is on the roadmap.

---

## Features

- **Item-level utility scores** — raw best-worst scores in `[-1, +1]` and softmax-rescaled probability shares that sum to 1.0
- **Per-respondent utility profiles** — every respondent gets a utility vector across the full item set
- **Behavioural segmentation** — k-means clustering on respondent profiles, with auto-k selection (2–6) or manual override
- **Data quality warnings** — flags small samples, sparse item coverage, light respondents, and item counts outside the practical MaxDiff range
- **LLM enrichment (on by default)** — per-item interpretation, per-segment persona summary, and a top-level study narrative
- **Three first-class LLM backends** — `anthropic/claude-opus-4-7`, `openai/gpt-5.5`, `gemini/gemini-4-argon`
- **Streamlit UI** — drag-and-drop CSV uploads, interactive segment exploration, JSON/CSV export
- **CLI + library** — use it from a terminal, a notebook, or a CI pipeline (`--json-output` for machine-readable results)
- **Zero-API mode** — `--no-llm` runs the full analysis with no external calls

---

## Install

```bash
pip install git+https://github.com/kgkazakos/max-diff-analyzer.git
```

Or for local development:

```bash
git clone https://github.com/kgkazakos/max-diff-analyzer.git
cd max-diff-analyzer
pip install -e ".[dev]"
```

LLM dependencies (`dspy-ai`, `litellm`) are core dependencies, not optional extras.

---

## Quickstart

### 1. Prepare two CSVs

**`items.csv`** — the full item set:

```csv
item_id,label
A,Free shipping
B,Loyalty rewards
C,Faster delivery
D,Lower prices
...
```

**`tasks.csv`** — one row per respondent per task:

```csv
respondent_id,task_id,items_shown,best,worst
R001,1,A|B|C|D,D,B
R001,2,B|E|F|G,E,B
R002,1,A|B|C|D,A,B
...
```

`items_shown` is a pipe-delimited list of item IDs shown in that task. `best` and `worst` must both appear in `items_shown` and must differ.

### 2. Run the analyser

```bash
# Offline, zero API calls
maxdiff analyse --items items.csv --tasks tasks.csv --no-llm

# Default: LLM enrichment on, Claude Opus backend
maxdiff analyse --items items.csv --tasks tasks.csv \
  --context "E-commerce checkout feature preferences"

# Switch to GPT-5.5
maxdiff analyse --items items.csv --tasks tasks.csv \
  --llm-backend openai/gpt-5.5

# Switch to Gemini 4 Argon
maxdiff analyse --items items.csv --tasks tasks.csv \
  --llm-backend gemini/gemini-4-argon

# Force a specific number of segments
maxdiff analyse --items items.csv --tasks tasks.csv --k 4

# Machine-readable output
maxdiff analyse --items items.csv --tasks tasks.csv \
  --no-llm --json-output report.json
```

### 3. Or launch the UI

```bash
maxdiff ui
```

Opens a Streamlit app at `http://localhost:8501` with file uploads, ranked-item charts, segment cards, and one-click JSON/CSV export.

### 4. Or use it as a library

```python
from max_diff_analyzer import analyse_files

report = analyse_files(
    "items.csv",
    "tasks.csv",
    use_llm=True,
    llm_backend="anthropic/claude-opus-4-7",
    study_context="E-commerce checkout feature preferences",
    k_segments=None,  # auto-select
)

for item in sorted(report.items, key=lambda i: i.rank):
    print(f"#{item.rank}  {item.label:<30}  {item.probability_score:.3f}")

for seg in report.segments:
    print(f"{seg.label} — {seg.size} respondents")
    if seg.llm_persona_summary:
        print(f"  → {seg.llm_persona_summary}")

print(report.llm_narrative)
```

---

## API keys for LLM enrichment

Set the appropriate environment variable for your chosen backend:

| Backend                       | Env var               |
| ----------------------------- | --------------------- |
| `anthropic/claude-opus-4-7`   | `ANTHROPIC_API_KEY`   |
| `openai/gpt-5.5`              | `OPENAI_API_KEY`      |
| `gemini/gemini-4-argon`       | `GOOGLE_API_KEY`      |

If the env var is missing, the tool emits a warning at startup but still runs the rule-based analysis. Pass `--no-llm` to skip the LLM layer entirely.

---

## What you get back

The report has four parts:

1. **Item utilities** — every item with its rank, raw score, probability share, raw counts (shown / best / worst), and (if LLM is on) a one-sentence interpretation.
2. **Behavioural segments** — k-means clusters of respondents with similar utility profiles. Each segment has its size, share, top/bottom items, and (if LLM is on) a 2–3 sentence persona summary.
3. **Per-respondent utilities** — utility vector across the full item set for every respondent. Useful for downstream linking to other data (NPS, behavioural cohorts, etc.).
4. **Top-level narrative** — a short executive summary covering the strongest signal, the weakest signal, segmentation insight, and at most one caveat.

The full report serialises to JSON via `report.to_dict()` or `--json-output`.

---

## Methodology notes

**Why best-worst counting + softmax, not Hierarchical Bayes?**
Best-worst counting is the most transparent estimator in MaxDiff: every score is traceable back to raw counts a stakeholder can verify by hand. Softmax rescaling turns the raw `[-1, +1]` scores into a share-of-preference distribution that sums to 1, which is what most product teams actually want to look at. HB adds individual-level estimation precision but requires substantial infrastructure and longer runtimes; it lives on the roadmap for a future release.

**Why k-means on raw utilities, not latent class?**
Latent Class analysis is the textbook segmentation companion to MaxDiff, but it requires a probabilistic model and assumes a fixed mixture distribution. K-means on respondent utility vectors is faster, more transparent, and produces segments that are easy to brief. The trade-off is that k-means assumes spherical clusters in utility space — usually fine for product research where preferences cluster naturally, but worth knowing.

**Warnings, not gates.**
The tool flags small samples, sparse item coverage, and respondent task counts below five — but never refuses to run. Researchers know their context better than any heuristic.

---

## Architecture

```
max-diff-analyzer/
├── README.md
├── pyproject.toml
├── LICENSE
├── .github/workflows/ci.yml
├── max_diff_analyzer/
│   ├── __init__.py
│   ├── models.py              # Dataclasses
│   ├── parser.py              # CSV / JSON input
│   ├── scoring.py             # Best-worst counts + softmax
│   ├── segmentation.py        # k-means with k-means++ init
│   ├── llm_narrator.py        # DSPy ChainOfThought signatures
│   ├── analyzer.py            # Top-level pipeline
│   ├── cli.py                 # Click CLI
│   └── streamlit_app.py       # Streamlit UI
├── tests/
│   ├── fixtures/
│   │   ├── items.csv
│   │   └── tasks.csv
│   ├── test_parser.py
│   ├── test_scoring.py
│   ├── test_segmentation.py
│   ├── test_analyzer.py
│   ├── test_llm_narrator.py
│   └── test_cli.py
└── examples/
    └── basic_usage.py
```

---

## Part of the CPR Ecosystem

`max-diff-analyzer` is Tool 25 of the **CPR Orbital Series**, the first of S5 (Quant & mixed methods). It is designed to feed into and from other orbital tools:

- **[survey-cleaner](https://github.com/kgkazakos/survey-cleaner)** (Tool 4) — clean speeders and straight-liners out of your MaxDiff respondent set before scoring
- **[stat-narrator](https://github.com/kgkazakos/stat-narrator)** (Tool 12) — chain the JSON output here into a richer statistical narrative
- **[effect-sizer](https://github.com/kgkazakos/effect-sizer)** (Tool 16) — contextualise utility differences between segments with effect sizes
- **[segment-finder](https://github.com/kgkazakos/segment-finder)** (Tool 29, upcoming) — generalised behavioural segmentation across multiple data sources

Computational Product Research (CPR) is a working discipline for AI-native product research: instruments tested before fieldwork, transcripts cleaned at scale, evaluations benchmarked openly, and longitudinal signals tracked across waves.

---

## License

MIT © 2026 Kostas Kazakos
