"""Streamlit UI for max-diff-analyzer.

Single-page dashboard layout — all functionality visible in one view.
Launched via ``maxdiff ui`` or ``streamlit run max_diff_analyzer/streamlit_app.py``.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import streamlit as st

from .analyzer import analyse
from .llm_narrator import DEFAULT_BACKEND, SUPPORTED_BACKENDS, check_credentials
from .parser import MaxDiffInputError, load_items, load_tasks

st.set_page_config(page_title="MaxDiff Analyzer", page_icon="📊", layout="wide")

# --- Styling: compact, dense, readable, responsive ------------------------
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 1rem; max-width: 1400px; }
      h1 { margin-bottom: 0 !important; padding-bottom: 0 !important; }
      h2 { margin-top: 0.4rem !important; margin-bottom: 0.4rem !important; font-size: 1.1rem !important; }
      h3 { margin-top: 0.2rem !important; margin-bottom: 0.2rem !important; font-size: 1.0rem !important; }
      [data-testid="stMetricValue"] { font-size: 1.5rem !important; }
      [data-testid="stMetricLabel"] { font-size: 0.78rem !important; color: #666 !important; }
      .seg-card { border: 1px solid #e5e7eb; border-radius: 8px; padding: 10px 14px; margin-bottom: 8px; background: #fafbff; }
      .seg-card h4 { margin: 0 0 4px 0 !important; font-size: 0.95rem !important; }
      .seg-card .meta { color: #555; font-size: 0.8rem; margin-bottom: 4px; }
      .seg-card .items { font-size: 0.82rem; line-height: 1.35; }
      .seg-card blockquote { margin: 6px 0 0 0; padding: 6px 10px; border-left: 3px solid #c7d2fe;
                              background: #fff; font-size: 0.82rem; color: #444; }
      .narrative p { margin: 0.3rem 0 !important; font-size: 0.88rem !important; line-height: 1.45 !important; }
      .small { font-size: 0.82rem; color: #555; }

      /* ---- Responsive: collapse columns on narrow viewports ---- */
      /* Phones only — tablets keep the side-by-side layout */
      @media (max-width: 640px) {
        .block-container { padding-left: 0.75rem !important; padding-right: 0.75rem !important; max-width: 100% !important; }
        /* Streamlit's horizontal block becomes a vertical stack on mobile */
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 0.4rem !important; }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { flex: 1 0 100% !important; width: 100% !important; min-width: 0 !important; }
        h1 { font-size: 1.5rem !important; }
        [data-testid="stMetricValue"] { font-size: 1.1rem !important; }
        [data-testid="stMetricLabel"] { font-size: 0.7rem !important; }
        .seg-card { padding: 8px 10px; }
        .seg-card h4 { font-size: 0.9rem !important; }
        /* Stack pills vertically when they wrap to 2 lines */
        [data-testid="stPills"] [role="radiogroup"] { flex-wrap: wrap !important; gap: 4px !important; }
      }
      /* Tablets: lighter compaction without stacking the whole grid */
      @media (max-width: 900px) and (min-width: 641px) {
        .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
        [data-testid="stMetricValue"] { font-size: 1.2rem !important; }
        h1 { font-size: 1.8rem !important; }
      }
      /* Keep dataframes / charts horizontally scrollable rather than overflowing */
      [data-testid="stDataFrame"], [data-testid="stTable"] { overflow-x: auto !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _write_tmp(uploaded, suffix: str) -> Path:
    tmp = Path("/tmp/maxdiff_uploads")
    tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / f"upload_{uploaded.name}"
    p.write_bytes(uploaded.getvalue())
    return p


def _sample_dataset() -> dict[str, str]:
    items_csv = (
        "item_id,label\n"
        "A,Free shipping\nB,Loyalty rewards\nC,Faster delivery\nD,Lower prices\n"
        "E,Better return policy\nF,More product variety\n"
        "G,Personalised recommendations\nH,Live chat support\n"
    )
    rows = [
        ("R001", 1, "A|B|C|D", "D", "B"), ("R001", 2, "B|E|F|G", "E", "B"),
        ("R002", 1, "A|B|C|D", "A", "B"), ("R002", 2, "B|E|F|G", "F", "G"),
        ("R003", 1, "A|B|C|D", "C", "D"), ("R003", 2, "B|E|F|G", "G", "B"),
    ]
    header = "respondent_id,task_id,items_shown,best,worst\n"
    body = "\n".join(",".join(str(c) for c in r) for r in rows)
    return {"items": items_csv, "tasks": header + body + "\n"}


# --- Header --------------------------------------------------------------
header_l, header_r = st.columns([0.55, 0.45])
with header_l:
    st.markdown("# 📊 MaxDiff Analyzer")
    st.caption(
        "Score, segment, and narrate MaxDiff preference studies · "
        "Tool 25 · CPR Orbital Series"
    )
with header_r:
    st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)
    model_labels = {
        "anthropic/claude-opus-4-7": "Claude Opus 4.7",
        "openai/gpt-5.5": "GPT-5.5",
        "gemini/gemini-3.1-pro": "Gemini 3.1 Pro",
    }
    backend = st.pills(
        "LLM backend",
        options=list(SUPPORTED_BACKENDS),
        format_func=lambda b: model_labels.get(b, b),
        default=DEFAULT_BACKEND,
        key="backend_pick",
        label_visibility="visible",
    )
    if backend is None:
        backend = DEFAULT_BACKEND

# --- Controls strip ------------------------------------------------------
ctrl_a, ctrl_b, ctrl_c, ctrl_d = st.columns([0.28, 0.28, 0.22, 0.22])
with ctrl_a:
    items_file = st.file_uploader("Items CSV", type=["csv"], key="items_up")
with ctrl_b:
    tasks_file = st.file_uploader("Tasks CSV", type=["csv"], key="tasks_up")
with ctrl_c:
    study_context = st.text_input(
        "Study context",
        value="A MaxDiff preference exercise.",
        help="One line, used in LLM prompts.",
    )
with ctrl_d:
    k_seg = st.number_input("Segments (0=auto)", min_value=0, max_value=8, value=0)
    use_llm = st.toggle("LLM enrichment", value=True, key="use_llm_toggle")

cred_warning = check_credentials(backend) if use_llm else None

# --- Empty state ---------------------------------------------------------
if items_file is None or tasks_file is None:
    st.divider()
    st.info("Upload both an items CSV and a tasks CSV to begin.", icon="📂")
    with st.expander("Need a sample dataset to try?"):
        sample = _sample_dataset()
        col1, col2 = st.columns(2)
        col1.download_button(
            "sample_items.csv", data=sample["items"],
            file_name="sample_items.csv", mime="text/csv",
        )
        col2.download_button(
            "sample_tasks.csv", data=sample["tasks"],
            file_name="sample_tasks.csv", mime="text/csv",
        )
    st.stop()

# --- Load & analyse ------------------------------------------------------
items_path = _write_tmp(items_file, ".csv")
tasks_path = _write_tmp(tasks_file, ".csv")
try:
    items = load_items(items_path)
    tasks = load_tasks(tasks_path, valid_item_ids={i.item_id for i in items})
except MaxDiffInputError as e:
    st.error(f"Input error: {e}", icon="🚫")
    st.stop()

if cred_warning:
    st.warning(cred_warning, icon="🔑")

with st.spinner("Analysing…"):
    report = analyse(
        items, tasks,
        use_llm=use_llm,
        llm_backend=backend if use_llm else None,
        study_context=study_context,
        k_segments=None if k_seg == 0 else int(k_seg),
    )

# --- Metrics row ---------------------------------------------------------
st.divider()
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Respondents", report.n_respondents)
m2.metric("Items", report.n_items)
m3.metric("Tasks", report.n_tasks)
m4.metric("Segments", len(report.segments))
m5.metric("Warnings", len(report.warnings))

# --- Main dashboard ------------------------------------------------------
left, right = st.columns([0.55, 0.45])

# LEFT: rankings (chart + table)
with left:
    st.markdown("### 📈 Item rankings")
    ranked = sorted(report.items, key=lambda x: x.rank)
    try:
        import pandas as pd

        chart_df = pd.DataFrame({
            "Item": [i.label for i in ranked],
            "Probability share": [i.probability_score for i in ranked],
            "_order": list(range(len(ranked))),
        }).set_index("Item")
        st.bar_chart(chart_df["Probability share"], height=260, use_container_width=True)

        table_df = pd.DataFrame([
            {
                "#": i.rank,
                "Item": i.label,
                "Raw": f"{i.raw_score:+.3f}",
                "Prob.": f"{i.probability_score:.3f}",
                "B/W": f"{i.times_best}/{i.times_worst}",
            }
            for i in ranked
        ])
        st.dataframe(table_df, hide_index=True, use_container_width=True, height=210)
    except ImportError:
        for i in ranked:
            st.write(f"**#{i.rank}  {i.label}** — {i.raw_score:+.3f}")

# RIGHT: segments
with right:
    st.markdown("### 👥 Behavioural segments")
    if not report.segments:
        st.info("Too few respondents to segment.")
    for seg in report.segments:
        persona = (
            f"<blockquote>{seg.llm_persona_summary}</blockquote>"
            if seg.llm_persona_summary else ""
        )
        st.markdown(
            f"""
            <div class="seg-card">
              <h4>🟦 {seg.label}</h4>
              <div class="meta"><b>{seg.size}</b> respondents · <b>{seg.share:.0%}</b> of sample</div>
              <div class="items"><b>Top:</b> {', '.join(seg.top_items)}</div>
              <div class="items"><b>Bottom:</b> {', '.join(seg.bottom_items)}</div>
              {persona}
            </div>
            """,
            unsafe_allow_html=True,
        )

# --- Narrative + warnings + export (bottom strip) ------------------------
st.divider()
nar_col, warn_col = st.columns([0.62, 0.38])

with nar_col:
    st.markdown(f"### 📝 Research narrative  *<span class='small'>· {backend}</span>*",
                unsafe_allow_html=True)
    if report.llm_narrative:
        for para in report.llm_narrative.split("\n\n"):
            if para.strip():
                st.markdown(para.strip())
    else:
        st.info("LLM narrative disabled. Toggle 'LLM enrichment' above to generate one.",
                icon="ℹ️")

with warn_col:
    st.markdown("### ⚠️ Data quality & export")
    if report.warnings:
        for w in report.warnings:
            st.markdown(
                f"<div class='small' style='padding:4px 8px; "
                f"background:#fef3c7; border-left:3px solid #f59e0b; "
                f"border-radius:4px; margin-bottom:4px;'>⚠️ {w}</div>",
                unsafe_allow_html=True,
            )
    else:
        st.success("No warnings raised.", icon="✨")

    payload = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
    buf = io.StringIO()
    buf.write("rank,item,raw_score,probability_share,times_shown,times_best,times_worst\n")
    for i in sorted(report.items, key=lambda x: x.rank):
        buf.write(
            f"{i.rank},\"{i.label}\",{i.raw_score},"
            f"{i.probability_score},{i.times_shown},{i.times_best},{i.times_worst}\n"
        )
    dl1, dl2 = st.columns(2)
    dl1.download_button("📦 JSON", data=payload, file_name="maxdiff_report.json",
                        mime="application/json", use_container_width=True)
    dl2.download_button("📊 CSV", data=buf.getvalue(),
                        file_name="maxdiff_item_rankings.csv",
                        mime="text/csv", use_container_width=True)
