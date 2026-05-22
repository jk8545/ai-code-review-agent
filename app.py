"""
AI Code Review Agent — Streamlit Dashboard
==========================================
Entry point: `streamlit run app.py`

Architecture (executed per run):
  GitHub URL
    → GitPython clone       (agent/ingestion.py)
    → AST parsing           (agent/parser.py)
    → Smart chunking        (agent/chunker.py)
    → Groq review         (agent/reviewer.py)
    → Aggregation           (agent/pipeline.py)
    → This dashboard        (app.py)
"""

from __future__ import annotations

import os
import logging

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from dotenv import load_dotenv

from agent.pipeline import ReviewPipeline
from agent.reviewer import (
    SEVERITY_COLORS,
    SEVERITY_EMOJI,
    SEVERITY_ORDER,
    classify_confidence,
    needs_verification,
)
from utils.helpers import (
    comments_to_dataframe,
    generate_markdown_report,
    results_to_json,
)

load_dotenv()


def _render_comment_card(comment: dict, show_verify_banner: bool = False) -> None:
    severity = comment.get("severity", "info")
    confidence = comment.get("confidence", 50)
    verify = needs_verification(confidence)
    emoji = SEVERITY_EMOJI.get(severity, "⚪")

    title_suffix = " — ⚠️ *verify this*" if verify else ""
    expander_label = (
        f"{emoji} [{severity.upper()}] {comment.get('title', 'Issue')}  "
        f"| `{comment.get('file_path', '?')}` "
        f"| {confidence}%{title_suffix}"
    )

    with st.expander(expander_label, expanded=(severity == "critical")):
        left, right = st.columns([3, 1])

        with left:
            line_ref = f"Line `{comment['line']}`" if comment.get("line") else "N/A"
            st.markdown(
                f"**📍 Location:** `{comment.get('file_path', '—')}` — {line_ref}  \n"
                f"**🏷️ Category:** {comment.get('category', '—').title()}"
            )

            st.markdown("**📝 Description:**")
            st.info(comment.get("description", "—"))

            st.markdown("**💡 Suggestion:**")
            st.success(comment.get("suggestion", "—"))

        with right:
            st.markdown("**Confidence:**")
            st.progress(confidence / 100)
            st.markdown(f"**{confidence}%** — {classify_confidence(confidence)}")

            if verify:
                st.markdown(
                    '<span class="verify-badge">⚠️ verify this</span>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Low confidence. This may be a false positive — "
                    "check the code in context before acting."
                )
            else:
                st.markdown(
                    '<span class="confident-badge">✅ confident</span>',
                    unsafe_allow_html=True,
                )

            # Mini severity indicator
            sev_colour = SEVERITY_COLORS.get(severity, "#888")
            st.markdown(
                f"<div style='margin-top:8px;padding:4px 10px;background:{sev_colour}22;"
                f"border:1px solid {sev_colour};border-radius:6px;"
                f"color:{sev_colour};font-weight:700;font-size:12px;text-align:center'>"
                f"{emoji} {severity.upper()}</div>",
                unsafe_allow_html=True,
            )



logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

# ===========================================================================
# Page configuration
# ===========================================================================

st.set_page_config(
    page_title="AI Code Review Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com",
        "Report a bug": "https://github.com",
        "About": "AI Code Review Agent — powered by Groq",
    },
)

# ===========================================================================
# Custom CSS
# ===========================================================================

st.markdown(
    """
<style>
/* ── Global ─────────────────────────────────────────────── */
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"] { background: #161b22; }

/* ── Metric cards ───────────────────────────────────────── */
[data-testid="metric-container"] {
    background: #1c2128;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 12px 16px;
}

/* ── Severity chips ──────────────────────────────────────── */
.chip-critical { background:#7f1d1d;color:#fca5a5;padding:2px 8px;border-radius:12px;font-size:11px;font-weight:600; }
.chip-high     { background:#7c2d12;color:#fdba74;padding:2px 8px;border-radius:12px;font-size:11px;font-weight:600; }
.chip-medium   { background:#713f12;color:#fde047;padding:2px 8px;border-radius:12px;font-size:11px;font-weight:600; }
.chip-low      { background:#14532d;color:#86efac;padding:2px 8px;border-radius:12px;font-size:11px;font-weight:600; }
.chip-info     { background:#1e3a5f;color:#93c5fd;padding:2px 8px;border-radius:12px;font-size:11px;font-weight:600; }

/* ── Verify label ────────────────────────────────────────── */
.verify-badge {
    background: linear-gradient(135deg,#ea580c,#dc2626);
    color: #fff;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: .4px;
}
.confident-badge {
    background: linear-gradient(135deg,#16a34a,#15803d);
    color: #fff;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: .4px;
}

/* ── Comment cards ───────────────────────────────────────── */
.comment-card {
    background: #1c2128;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 10px;
}
.comment-card.critical { border-left: 4px solid #ef4444; }
.comment-card.high     { border-left: 4px solid #f97316; }
.comment-card.medium   { border-left: 4px solid #eab308; }
.comment-card.low      { border-left: 4px solid #22c55e; }
.comment-card.info     { border-left: 4px solid #3b82f6; }

/* ── Progress bar colour override ───────────────────────── */
.stProgress > div > div > div > div { background: linear-gradient(90deg,#667eea,#764ba2); }
</style>
""",
    unsafe_allow_html=True,
)

# ===========================================================================
# Sidebar
# ===========================================================================

with st.sidebar:
    st.markdown("## 🤖 AI Code Review Agent")
    st.caption("Autonomous code review powered by Groq")
    st.divider()

    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        placeholder="gsk_…",
        help="Required. Get yours at console.groq.com",
    )

    st.divider()
    st.markdown("**⚙️ Pipeline Settings**")

    max_files = st.slider(
        "Max files to review",
        min_value=3,
        max_value=50,
        value=15,
        help="Larger repos → set lower to stay within API budget.",
    )

    rate_delay = st.slider(
        "Delay between API calls (s)",
        min_value=0.1,
        max_value=3.0,
        value=0.6,
        step=0.1,
        help="Increase if you hit rate limits.",
    )

    st.divider()
    st.markdown("**🐙 GitHub PR Integration** *(optional)*")
    with st.expander("Configure"):
        gh_token = st.text_input(
            "GitHub Token",
            type="password",
            value=os.getenv("GITHUB_TOKEN", ""),
            placeholder="ghp_…",
        )
        pr_number = st.number_input("PR Number", min_value=1, value=1, step=1)
        post_to_pr = st.checkbox("Post review to PR after analysis")

    st.divider()
    st.markdown(
        """
**Confidence Thresholds**
| Score | Meaning |
|-------|---------|
| 90–100 | Definite issue |
| 70–89 | Very likely |
| 50–69 | Possible |
| 30–49 | Uncertain |
| < 60 | ⚠️ *verify this* |
"""
    )
    st.divider()
    st.caption("Built with ❤️ using Groq + Streamlit")


# ===========================================================================
# Header
# ===========================================================================

st.title("🤖 AI Code Review Agent")
st.markdown(
    "Autonomous code analysis · AST-powered parsing · "
    "Confidence-rated comments · Epistemic humility built-in"
)

st.divider()

# ===========================================================================
# Input Row
# ===========================================================================

col_url, col_btn = st.columns([5, 1])
with col_url:
    repo_url = st.text_input(
        "GitHub Repository URL",
        placeholder="https://github.com/username/repository",
        label_visibility="collapsed",
    )
with col_btn:
    run_btn = st.button("🚀 Review", type="primary", use_container_width=True)

# Example repos
with st.expander("💡 Quick-start: try a sample repo"):
    ec1, ec2, ec3, ec4 = st.columns(4)
    examples = {
        "requests": "https://github.com/psf/requests",
        "flask": "https://github.com/pallets/flask",
        "fastapi": "https://github.com/tiangolo/fastapi",
        "httpx": "https://github.com/encode/httpx",
    }
    for col, (label, url) in zip([ec1, ec2, ec3, ec4], examples.items()):
        if col.button(label, use_container_width=True):
            st.session_state["_example_url"] = url
            st.rerun()

if "_example_url" in st.session_state:
    repo_url = st.session_state.pop("_example_url")

# ===========================================================================
# Session state bootstrap
# ===========================================================================

if "review_results" not in st.session_state:
    st.session_state["review_results"] = None


# ===========================================================================
# Pipeline execution
# ===========================================================================

if run_btn:
    if not repo_url.strip():
        st.warning("Please enter a GitHub repository URL.")
    elif not api_key.strip():
        st.error("❌ A Groq API key is required. Enter it in the sidebar.")
    else:
        st.session_state["review_results"] = None   # Clear stale results

        progress_bar = st.progress(0.0)
        status = st.empty()

        def on_progress(msg: str, pct: float | None = None) -> None:
            status.markdown(f"**{msg}**")
            if pct is not None:
                progress_bar.progress(float(min(pct, 1.0)))

        with st.spinner(""):
            try:
                pipeline = ReviewPipeline(api_key=api_key.strip())
                results = pipeline.run(
                    repo_url=repo_url.strip(),
                    progress_callback=on_progress,
                    max_files=max_files,
                    rate_limit_delay=rate_delay,
                )
                st.session_state["review_results"] = results
                progress_bar.progress(1.0)
                status.success("✅ Review complete!")

            except Exception as exc:
                st.error(f"❌ Pipeline error: {exc}")
                st.exception(exc)


# ===========================================================================
# Results display
# ===========================================================================

results = st.session_state.get("review_results")

if results:
    stats = results.get("stats", {})
    all_comments: list[dict] = results.get("all_comments", [])
    files_reviewed: list[dict] = results.get("files_reviewed", [])
    meta = results.get("repo_metadata", {})
    errors = results.get("errors", [])

    # ── Repo banner ────────────────────────────────────────────────────
    st.markdown(
        f"**🔗 Repo:** `{results.get('repo_url', '—')}`  "
        f"**Branch:** `{meta.get('branch', '?')}`  "
        f"**Commit:** `{meta.get('commit', '?')}`  "
        f"**Author:** {meta.get('author', '?')}"
    )

    if errors:
        for err in errors:
            st.error(f"⚠️ {err.get('stage', 'error').title()}: {err.get('error', '')}")

    st.divider()

    # ── KPI metrics ────────────────────────────────────────────────────
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Files Reviewed", stats.get("total_files", 0))
    m2.metric("Files with Issues", stats.get("files_with_issues", 0))
    m3.metric("Total Comments", stats.get("total_comments", 0))

    avg = stats.get("avg_quality_score", 0)
    colour = "🟢" if avg >= 75 else ("🟡" if avg >= 55 else "🔴")
    m4.metric("Avg Quality Score", f"{colour} {avg}/100")

    m5.metric("High-Confidence Issues", stats.get("high_confidence_count", 0))
    m6.metric("⚠️ Needs Verification", stats.get("needs_verification_count", 0))

    st.divider()

    # ── Tabs ───────────────────────────────────────────────────────────
    tab_dash, tab_comments, tab_verify, tab_report = st.tabs(
        ["📊 Dashboard", "💬 All Comments", "⚠️ Verify These", "📄 Export Report"]
    )

    # ==================================================================
    # TAB 1 — Dashboard
    # ==================================================================
    with tab_dash:
        row1_col1, row1_col2 = st.columns(2)

        with row1_col1:
            sev_data = stats.get("severity_counts", {})
            if any(sev_data.values()):
                colours = [SEVERITY_COLORS.get(k, "#888") for k in sev_data]
                fig = px.bar(
                    x=list(sev_data.keys()),
                    y=list(sev_data.values()),
                    color=list(sev_data.keys()),
                    color_discrete_map=SEVERITY_COLORS,
                    title="Issues by Severity",
                    labels={"x": "Severity", "y": "Count", "color": "Severity"},
                    template="plotly_dark",
                )
                fig.update_layout(showlegend=False, height=320, margin=dict(t=40, b=20))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No severity data yet.")

        with row1_col2:
            cat_data = stats.get("category_counts", {})
            if cat_data:
                fig = px.pie(
                    values=list(cat_data.values()),
                    names=[k.title() for k in cat_data],
                    title="Issues by Category",
                    hole=0.45,
                    template="plotly_dark",
                    color_discrete_sequence=px.colors.qualitative.Set3,
                )
                fig.update_layout(height=320, margin=dict(t=40, b=20))
                st.plotly_chart(fig, use_container_width=True)

        row2_col1, row2_col2 = st.columns(2)

        with row2_col1:
            conf_data = stats.get("confidence_buckets", {})
            if conf_data:
                fig = px.bar(
                    x=list(conf_data.keys()),
                    y=list(conf_data.values()),
                    title="Confidence Score Distribution",
                    template="plotly_dark",
                    color=list(conf_data.values()),
                    color_continuous_scale="RdYlGn",
                    labels={"x": "Bucket", "y": "Comments"},
                )
                fig.update_layout(
                    showlegend=False, height=320,
                    coloraxis_showscale=False, margin=dict(t=40, b=20)
                )
                st.plotly_chart(fig, use_container_width=True)

        with row2_col2:
            scored = [
                {"File": f["path"].split("/")[-1], "Score": f["overall_score"]}
                for f in files_reviewed
                if f.get("overall_score") is not None
            ]
            if scored:
                df_scores = pd.DataFrame(scored).sort_values("Score")
                fig = px.bar(
                    df_scores,
                    x="Score",
                    y="File",
                    orientation="h",
                    title="Per-File Quality Scores (lower = more issues)",
                    template="plotly_dark",
                    color="Score",
                    color_continuous_scale="RdYlGn",
                    range_color=[0, 100],
                )
                fig.update_layout(
                    height=320, coloraxis_showscale=False, margin=dict(t=40, b=20)
                )
                st.plotly_chart(fig, use_container_width=True)

        # ── File summary table ─────────────────────────────────────────
        if files_reviewed:
            st.markdown("#### 📁 File Summary")
            summary_rows = []
            for f in sorted(
                files_reviewed,
                key=lambda x: x.get("overall_score") or 100,
            ):
                summary_rows.append(
                    {
                        "File": f["path"],
                        "Score": f.get("overall_score", "—"),
                        "Comments": len(f.get("comments", [])),
                        "Chunks": f.get("chunks_processed", 0),
                        "Error": "⚠️ " + f["error"][:40] if f.get("error") else "—",
                    }
                )
            st.dataframe(
                pd.DataFrame(summary_rows),
                use_container_width=True,
                height=220,
            )

    # ==================================================================
    # TAB 2 — All Comments
    # ==================================================================
    with tab_comments:
        if not all_comments:
            st.info("No comments were generated. The codebase may be very clean, or all files were skipped.")
        else:
            # ── Filters ───────────────────────────────────────────────
            fc1, fc2, fc3 = st.columns(3)

            available_severities = sorted(
                set(c.get("severity", "info") for c in all_comments),
                key=lambda s: SEVERITY_ORDER.get(s, 9),
            )
            available_categories = sorted(
                set(c.get("category", "other") for c in all_comments)
            )

            with fc1:
                sev_filter = st.multiselect(
                    "Severity",
                    available_severities,
                    default=available_severities,
                )
            with fc2:
                cat_filter = st.multiselect(
                    "Category",
                    available_categories,
                    default=available_categories,
                )
            with fc3:
                min_conf = st.slider("Min confidence %", 0, 100, 0, key="min_conf_all")

            sort_key = st.selectbox(
                "Sort by",
                [
                    "Severity → Confidence",
                    "Confidence (High→Low)",
                    "Confidence (Low→High)",
                    "File",
                ],
                key="sort_all",
            )

            # Apply
            filtered = [
                c for c in all_comments
                if c.get("severity", "info") in sev_filter
                and c.get("category", "other") in cat_filter
                and c.get("confidence", 0) >= min_conf
            ]

            if sort_key == "Severity → Confidence":
                filtered.sort(
                    key=lambda c: (
                        SEVERITY_ORDER.get(c.get("severity", "info"), 9),
                        -c.get("confidence", 0),
                    )
                )
            elif sort_key == "Confidence (High→Low)":
                filtered.sort(key=lambda c: -c.get("confidence", 0))
            elif sort_key == "Confidence (Low→High)":
                filtered.sort(key=lambda c: c.get("confidence", 0))
            else:
                filtered.sort(key=lambda c: c.get("file_path", ""))

            st.markdown(
                f"Showing **{len(filtered)}** of **{len(all_comments)}** comments"
            )

            # ── Comment cards ──────────────────────────────────────────
            for c in filtered:
                _render_comment_card(c)

            # ── Table view ─────────────────────────────────────────────
            with st.expander("📊 Table / Spreadsheet View"):
                df = comments_to_dataframe(filtered)
                if not df.empty:
                    st.dataframe(df, use_container_width=True, height=380)

    # ==================================================================
    # TAB 3 — Verify These
    # ==================================================================
    with tab_verify:
        low_conf = [c for c in all_comments if needs_verification(c.get("confidence", 100))]

        if not low_conf:
            st.success(
                "✅ Great news — every comment has confidence ≥ 60%. "
                "No manual verification needed."
            )
        else:
            st.warning(
                f"**{len(low_conf)} comment(s)** have confidence below 60% and should be "
                "reviewed manually before acting on them. The AI flagged potential issues, "
                "but available context may justify the code."
            )
            st.markdown(
                """
> **How to use this tab:**
> 1. Read each comment's description carefully.
> 2. Navigate to the flagged file and line in your editor.
> 3. Decide whether the concern applies given the full context.
> 4. Mark resolved or dismiss as false positive.
"""
            )

            for c in sorted(low_conf, key=lambda x: x.get("confidence", 0)):
                _render_comment_card(c, show_verify_banner=True)

    # ==================================================================
    # TAB 4 — Export Report
    # ==================================================================
    with tab_report:
        st.markdown("### 📄 Download Review Results")

        dl1, dl2 = st.columns(2)

        with dl1:
            md_report = generate_markdown_report(results)
            st.download_button(
                label="⬇️ Download Markdown Report",
                data=md_report,
                file_name="code_review_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
            st.caption("Human-readable report with all comments, tables, and stats.")

        with dl2:
            json_data = results_to_json(results)
            st.download_button(
                label="⬇️ Download Raw JSON",
                data=json_data,
                file_name="code_review_results.json",
                mime="application/json",
                use_container_width=True,
            )
            st.caption("Machine-readable data for further processing or integration.")

        # ── Report preview ─────────────────────────────────────────────
        with st.expander("📖 Preview Markdown Report"):
            st.markdown(md_report[:8000])
            if len(md_report) > 8000:
                st.caption("_(preview truncated — download for full report)_")

    # ==================================================================
    # GitHub PR post (bonus)
    # ==================================================================
    if post_to_pr and gh_token and pr_number:
        st.divider()
        if st.button("📤 Post Review to GitHub PR", type="secondary"):
            from agent.github_api import post_review_to_pr

            with st.spinner("Posting to GitHub…"):
                ok, msg = post_review_to_pr(
                    github_token=gh_token,
                    repo_url=results.get("repo_url", ""),
                    pr_number=int(pr_number),
                    comments=all_comments[:20],
                    stats=stats,
                )
            if ok:
                st.success(f"✅ {msg}")
            else:
                st.error(f"❌ {msg}")

# ===========================================================================
# Welcome screen (no results yet)
# ===========================================================================
else:
    st.markdown(
        """
## How the agent works

```
GitHub URL
  ↓ GitPython clone (shallow)
  ↓ Python file discovery
  ↓ AST parsing — functions, classes, imports, complexity
  ↓ Smart chunking at function/class boundaries
  ↓ Groq review — structured JSON output
  ↓ Aggregation & statistics
  ↓ This dashboard
```

### Features
- 🎯 **Confidence-rated comments** (0–100%) on every issue
- ⚠️ **"Verify this"** label for low-confidence comments (<60%)
- 🔍 **Filter** by severity, category, minimum confidence
- 📊 **Visual charts**: severity distribution, category pie, confidence histogram, per-file scores
- ⬇️ **Export** full Markdown or JSON reports
- 🐙 **Post to GitHub PR** (bonus — configure in sidebar)

---

**Get started:** Enter a GitHub repository URL above and click **Review**. ✨
"""
    )

    with st.expander("🔍 Example comment output"):
        st.json(
            {
                "title": "Bare except clause catches all exceptions including SystemExit",
                "severity": "medium",
                "category": "bug",
                "description": "A bare `except:` clause intercepts every exception, including "
                               "KeyboardInterrupt and SystemExit. This can prevent the process "
                               "from responding to signals and makes debugging very difficult.",
                "suggestion": "Replace `except:` with `except Exception:` or a specific exception "
                               "type such as `except (ValueError, IOError):`",
                "confidence": 92,
                "line": 47,
            }
        )


# ===========================================================================
# Comment card renderer (defined after usage so it can be referenced above)
# ===========================================================================
