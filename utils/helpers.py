"""
Utility Helpers
===============
Functions used by the Streamlit UI for report generation, data formatting,
and export.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# DataFrame conversion
# ---------------------------------------------------------------------------

_SEVERITY_SORT = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


def comments_to_dataframe(comments: list[dict]) -> pd.DataFrame:
    """
    Convert a flat list of comment dicts into a sorted DataFrame for display.

    Columns returned
    ----------------
    File | Line | Severity | Category | Title | Description | Suggestion |
    Confidence | Verification Status
    """
    if not comments:
        return pd.DataFrame()

    rows = []
    for c in comments:
        conf = c.get("confidence", 50)
        rows.append(
            {
                "File": c.get("file_path", "—"),
                "Line": c.get("line") or "—",
                "Severity": c.get("severity", "info").title(),
                "Category": c.get("category", "other").title(),
                "Title": c.get("title", ""),
                "Description": c.get("description", ""),
                "Suggestion": c.get("suggestion", ""),
                "Confidence %": conf,
                "Status": "⚠️ Verify" if conf < 60 else "✅ Confident",
            }
        )

    df = pd.DataFrame(rows)
    df["_sev_order"] = df["Severity"].str.lower().map(
        lambda s: _SEVERITY_SORT.get(s, 9)
    )
    df = df.sort_values(["_sev_order", "Confidence %"], ascending=[True, False])
    return df.drop(columns=["_sev_order"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def generate_markdown_report(results: dict) -> str:
    """Generate a comprehensive Markdown report from *results*."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    repo_url = results.get("repo_url", "Unknown")
    meta = results.get("repo_metadata", {})
    stats = results.get("stats", {})
    files = results.get("files_reviewed", [])
    all_comments = results.get("all_comments", [])

    lines: list[str] = []

    # ── Header ─────────────────────────────────────────────────────────
    lines += [
        "# 🤖 AI Code Review Report",
        "",
        f"**Repository:** {repo_url}  ",
        f"**Branch:** `{meta.get('branch', '?')}` | "
        f"**Commit:** `{meta.get('commit', '?')}`  ",
        f"**Generated:** {now}  ",
        "",
        "---",
        "",
    ]

    # ── Executive Summary ───────────────────────────────────────────────
    lines += [
        "## Executive Summary",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Files reviewed | {stats.get('total_files', 0)} |",
        f"| Files with issues | {stats.get('files_with_issues', 0)} |",
        f"| Total comments | {stats.get('total_comments', 0)} |",
        f"| Average quality score | {stats.get('avg_quality_score', 0)}/100 |",
        f"| High-confidence issues | {stats.get('high_confidence_count', 0)} |",
        f"| Needs verification | {stats.get('needs_verification_count', 0)} |",
        "",
    ]

    # Severity table
    sev = stats.get("severity_counts", {})
    lines += [
        "### Issues by Severity",
        "",
        "| Severity | Count |",
        "|----------|-------|",
    ]
    for s in ("critical", "high", "medium", "low", "info"):
        if sev.get(s, 0):
            lines.append(f"| {s.title()} | {sev[s]} |")
    lines.append("")

    # Category table
    cat = stats.get("category_counts", {})
    if cat:
        lines += [
            "### Issues by Category",
            "",
            "| Category | Count |",
            "|----------|-------|",
        ]
        for c, n in sorted(cat.items(), key=lambda x: -x[1]):
            lines.append(f"| {c.title()} | {n} |")
        lines.append("")

    lines += ["---", ""]

    # ── Per-file detailed comments ──────────────────────────────────────
    lines += ["## Detailed Review Comments", ""]

    for file_result in files:
        file_comments = file_result.get("comments", [])
        if not file_comments:
            continue

        score = file_result.get("overall_score")
        score_str = f"  *(Quality score: {score}/100)*" if score is not None else ""
        lines += [
            f"### 📄 `{file_result['path']}`{score_str}",
            "",
        ]

        if file_result.get("summary"):
            lines += [f"> {file_result['summary']}", ""]

        if file_result.get("error"):
            lines += [f"> ⚠️ Parse error: `{file_result['error']}`", ""]

        # Sort: severity asc, confidence desc
        sorted_comments = sorted(
            file_comments,
            key=lambda c: (
                _SEVERITY_SORT.get(c.get("severity", "info"), 9),
                -c.get("confidence", 0),
            ),
        )

        for c in sorted_comments:
            conf = c.get("confidence", 50)
            verify = " ⚠️ *verify this*" if conf < 60 else ""
            line_ref = f"Line {c['line']}" if c.get("line") else "N/A"
            sev_label = c.get("severity", "info").upper()
            emoji = {
                "CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡",
                "LOW": "🟢", "INFO": "🔵",
            }.get(sev_label, "⚪")

            lines += [
                f"#### {emoji} [{sev_label}] {c.get('title', 'Issue')}",
                "",
                f"| Field | Value |",
                f"|-------|-------|",
                f"| Location | {line_ref} |",
                f"| Category | {c.get('category', '—').title()} |",
                f"| Confidence | **{conf}%**{verify} |",
                "",
                f"**Description:** {c.get('description', '')}",
                "",
                f"**Suggestion:** {c.get('suggestion', '')}",
                "",
            ]

        lines.append("")

    lines += ["---", ""]

    # ── Low-confidence section ──────────────────────────────────────────
    low_conf = [c for c in all_comments if c.get("confidence", 100) < 60]
    if low_conf:
        lines += [
            "## ⚠️ Comments Requiring Manual Verification",
            "",
            "_These comments have confidence < 60%. "
            "The AI flagged potential issues but context may justify the code. "
            "Please verify manually before acting on them._",
            "",
        ]
        for c in low_conf:
            conf = c.get("confidence", 0)
            lines.append(
                f"- **{c.get('title', 'Issue')}** in `{c.get('file_path', '?')}` "
                f"(confidence: {conf}%, severity: {c.get('severity', '?')})"
            )
        lines.append("")

    lines += [
        "---",
        "",
        "*Report generated by the AI Code Review Agent.*",
    ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------------


def results_to_json(results: dict) -> str:
    """Serialise *results* to a pretty-printed JSON string."""

    def default_serialiser(obj: Any) -> Any:
        if hasattr(obj, "isoformat"):
            return obj.isoformat()
        return str(obj)

    return json.dumps(results, indent=2, default=default_serialiser, ensure_ascii=False)
