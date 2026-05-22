"""
GitHub API Integration (Bonus Feature)
=======================================
Posts AI-generated review comments directly to a GitHub Pull Request.

Requires:
  - A GitHub personal access token with `repo` scope
  - PyGithub installed  (`pip install PyGithub`)

The PR comment is formatted as a structured Markdown summary grouped
by severity, with the 'verify this' label surfaced inline.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# URL helpers
# ---------------------------------------------------------------------------


def extract_repo_info(github_url: str) -> tuple[str, str]:
    """
    Extract ``(owner, repo_name)`` from a GitHub URL.

    Handles:
      https://github.com/owner/repo
      https://github.com/owner/repo.git
      git@github.com:owner/repo.git
    """
    pattern = r"github\.com[:/]([^/\s]+)/([^/\s\.]+?)(?:\.git)?/?$"
    match = re.search(pattern, github_url.strip())
    if not match:
        raise ValueError(f"Cannot parse GitHub owner/repo from: {github_url!r}")
    return match.group(1), match.group(2)


# ---------------------------------------------------------------------------
# PR comment formatter
# ---------------------------------------------------------------------------

_SEVERITY_BADGE = {
    "critical": "🔴 CRITICAL",
    "high": "🟠 HIGH",
    "medium": "🟡 MEDIUM",
    "low": "🟢 LOW",
    "info": "🔵 INFO",
}


def format_pr_comment(comments: list[dict], repo_url: str, stats: dict) -> str:
    """Build the Markdown body for the PR issue comment."""
    lines: list[str] = []

    lines += [
        "## 🤖 AI Code Review — Automated Report",
        "",
        f"**Repository:** {repo_url}  ",
        f"**Files reviewed:** {stats.get('total_files', '?')}  ",
        f"**Total comments:** {stats.get('total_comments', '?')}  ",
        f"**Avg quality score:** {stats.get('avg_quality_score', '?')}/100  ",
        "",
        "---",
        "",
        "### Issues by Severity",
        "",
    ]

    for sev in ("critical", "high", "medium", "low", "info"):
        count = stats.get("severity_counts", {}).get(sev, 0)
        if count:
            lines.append(f"| {_SEVERITY_BADGE[sev]} | {count} issue(s) |")

    lines += ["", "---", "", "### Top Issues", ""]

    # Show up to 15 comments, ordered by severity then confidence descending
    sorted_comments = sorted(
        comments,
        key=lambda c: (
            {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}.get(
                c.get("severity", "info"), 4
            ),
            -(c.get("confidence", 0)),
        ),
    )[:15]

    for c in sorted_comments:
        sev = c.get("severity", "info")
        conf = c.get("confidence", 50)
        verify = " ⚠️ *verify this*" if conf < 60 else ""
        file_ref = c.get("file_path", "?")
        line_ref = f"line {c['line']}" if c.get("line") else "N/A"

        lines += [
            f"#### {_SEVERITY_BADGE.get(sev, sev.upper())} — {c.get('title', 'Issue')}",
            f"> **File:** `{file_ref}` | **{line_ref}** | "
            f"Confidence: **{conf}%**{verify}",
            "",
            c.get("description", ""),
            "",
            f"**Suggested fix:** {c.get('suggestion', 'See description.')}",
            "",
            "---",
            "",
        ]

    verify_count = stats.get("needs_verification_count", 0)
    if verify_count:
        lines += [
            f"> ⚠️ **{verify_count} comment(s) require manual verification** "
            f"(confidence < 60%). These are marked with *verify this*.",
            "",
        ]

    lines += [
        "_This review was generated automatically by the [AI Code Review Agent](https://github.com)._",
    ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Post to PR
# ---------------------------------------------------------------------------


def post_review_to_pr(
    github_token: str,
    repo_url: str,
    pr_number: int,
    comments: list[dict],
    stats: dict,
) -> tuple[bool, str]:
    """
    Post a review comment to the given PR.

    Returns
    -------
    (success: bool, message: str)
    """
    try:
        from github import Github, GithubException  # type: ignore[import]
    except ImportError:
        msg = "PyGithub is not installed. Run: pip install PyGithub"
        logger.error(msg)
        return False, msg

    try:
        owner, repo_name = extract_repo_info(repo_url)
    except ValueError as exc:
        return False, str(exc)

    try:
        g = Github(github_token)
        repo = g.get_repo(f"{owner}/{repo_name}")
        pr = repo.get_pull(pr_number)

        body = format_pr_comment(comments, repo_url, stats)
        issue_comment = pr.create_issue_comment(body)

        msg = f"Posted review to PR #{pr_number} (comment id {issue_comment.id})"
        logger.info(msg)
        return True, msg

    except Exception as exc:
        msg = f"Failed to post PR comment: {exc}"
        logger.error(msg)
        return False, msg
