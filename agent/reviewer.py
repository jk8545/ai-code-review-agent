"""
LLM Reviewer Module
===================
Sends code chunks to Groq and returns structured review comments.

Key design decisions
---------------------
* The system prompt is tightly constrained to return ONLY valid JSON —
  no prose, no fences, no explanations outside the schema.
* Confidence scores are first-class citizens: the LLM rates its own certainty
  on every comment, enabling the "verify this" UX.
* Retry logic with exponential back-off handles transient API errors.
* Helper functions (classify_confidence, needs_verification) are re-used
  in the Streamlit UI to keep logic in one place.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Optional

from groq import Groq

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "mixtral-8x7b-32768"

# ---------------------------------------------------------------------------
# Confidence helpers
# ---------------------------------------------------------------------------

CONFIDENCE_BUCKETS = {
    "Very High (90-100)": (90, 100),
    "High (70-89)": (70, 89),
    "Moderate (50-69)": (50, 69),
    "Low (30-49)": (30, 49),
    "Very Low (0-29)": (0, 29),
}

SEVERITY_ORDER = {
    "critical": 0,
    "high": 1,
    "medium": 2,
    "low": 3,
    "info": 4,
}

SEVERITY_COLORS = {
    "critical": "#EF4444",
    "high": "#F97316",
    "medium": "#EAB308",
    "low": "#22C55E",
    "info": "#3B82F6",
}

SEVERITY_EMOJI = {
    "critical": "🔴",
    "high": "🟠",
    "medium": "🟡",
    "low": "🟢",
    "info": "🔵",
}


def classify_confidence(score: int) -> str:
    for label, (lo, hi) in CONFIDENCE_BUCKETS.items():
        if lo <= score <= hi:
            return label
    return "Unknown"


def needs_verification(score: int) -> bool:
    """True when confidence is below 60 — the 'verify this' threshold."""
    return score < 60


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM = """You are a senior software engineer conducting a thorough code review.
Your job is to find REAL issues — bugs, security vulnerabilities, performance problems,
poor style, missing error handling, and documentation gaps.

STRICT OUTPUT RULES:
1. Reply with ONLY a JSON object. Zero prose before or after it.
2. Do NOT wrap the JSON in markdown fences (```).
3. The JSON must be valid and parsable.
4. The `confidence` field (0–100) reflects YOUR certainty that the issue is real:
     90-100 → definite bug / critical flaw
     70-89  → very likely issue
     50-69  → possible issue worth mentioning
     30-49  → uncertain — code might be correct in context
     0-29   → speculative — mention only if potentially high impact
5. Do NOT invent issues. If the code looks fine, return an empty `comments` array.
6. Be concise in `title` (≤ 10 words). Be specific in `description` and `suggestion`.
7. Severity must be exactly one of: critical, high, medium, low, info
8. Category must be exactly one of: bug, security, performance, style, maintainability, documentation"""

_SCHEMA_EXAMPLE = """{
  "comments": [
    {
      "line": 42,
      "severity": "high",
      "category": "security",
      "title": "SQL query built by string concatenation",
      "description": "Concatenating user input into a SQL string allows SQL injection attacks.",
      "suggestion": "Use parameterised queries: cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,))",
      "confidence": 95
    }
  ],
  "summary": "The file contains one critical security issue and several style problems.",
  "overall_score": 62
}"""

_USER_TEMPLATE = """Review the following Python code and return a JSON object matching this schema:
{schema}

File: {file_path}
Lines in chunk: {start_line}–{end_line}
Chunk type: {chunk_type}{chunk_name_part}

AST context (pre-computed):
{ast_context}

Source code:
```python
{code}
```

Return ONLY the JSON object. No other text."""


def _build_prompt(
    code: str,
    file_path: str,
    start_line: int,
    end_line: int,
    chunk_type: str,
    chunk_name: str,
    ast_context: str,
) -> str:
    name_part = f" ({chunk_name})" if chunk_name else ""
    return _USER_TEMPLATE.format(
        schema=_SCHEMA_EXAMPLE,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        chunk_type=chunk_type,
        chunk_name_part=name_part,
        ast_context=ast_context,
        code=code,
    )


# ---------------------------------------------------------------------------
# JSON repair helpers
# ---------------------------------------------------------------------------

def _strip_fences(text: str) -> str:
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text, flags=re.IGNORECASE)
    return text.strip()


def _safe_int(value, default: int = 50, lo: int = 0, hi: int = 100) -> int:
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return default


def _normalize_comment(comment: dict, file_path: str, start: int, end: int) -> dict:
    """Ensure every comment has all required fields with correct types."""
    severity = str(comment.get("severity", "info")).lower()
    if severity not in SEVERITY_ORDER:
        severity = "info"

    category = str(comment.get("category", "style")).lower()
    valid_categories = {"bug", "security", "performance", "style", "maintainability", "documentation"}
    if category not in valid_categories:
        category = "style"

    return {
        "line": comment.get("line"),           # None is fine
        "severity": severity,
        "category": category,
        "title": str(comment.get("title", "Issue"))[:120],
        "description": str(comment.get("description", "")),
        "suggestion": str(comment.get("suggestion", "")),
        "confidence": _safe_int(comment.get("confidence", 50)),
        "file_path": file_path,
        "chunk_start": start,
        "chunk_end": end,
    }


# ---------------------------------------------------------------------------
# Core reviewer
# ---------------------------------------------------------------------------

def review_chunk(
    client: Groq,
    code: str,
    file_path: str,
    start_line: int,
    end_line: int,
    ast_context: str,
    chunk_type: str = "lines",
    chunk_name: str = "",
    model: str = DEFAULT_MODEL,
    max_retries: int = 3,
) -> Optional[dict]:
    """
    Send *code* to Groq and return a parsed review dict.

    Returns None on unrecoverable error (logged internally).
    """
    if not code.strip():
        return None

    prompt = _build_prompt(
        code=code,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        chunk_type=chunk_type,
        chunk_name=chunk_name,
        ast_context=ast_context,
    )

    for attempt in range(1, max_retries + 1):
        try:
            message = client.chat.completions.create(
                model=model,
                max_tokens=2048,
                system=_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = message.choices[0].message.content

            # Parse
            cleaned = _strip_fences(raw)
            try:
                data = json.loads(cleaned)
            except json.JSONDecodeError:
                # Sometimes the model emits trailing commas or comments; try
                # extracting the first {...} block via regex as a last resort.
                match = re.search(r"\{.*\}", cleaned, re.DOTALL)
                if match:
                    data = json.loads(match.group())
                else:
                    raise

            # Normalise
            raw_comments = data.get("comments", [])
            if not isinstance(raw_comments, list):
                raw_comments = []

            normalised_comments = [
                _normalize_comment(c, file_path, start_line, end_line)
                for c in raw_comments
                if isinstance(c, dict)
            ]

            return {
                "comments": normalised_comments,
                "summary": str(data.get("summary", ""))[:500],
                "overall_score": _safe_int(data.get("overall_score", 70)),
            }

        except Exception as exc:
            # Handle rate limit and API errors generically
            if "rate_limit" in str(exc).lower() or "429" in str(exc):
                wait = 2 ** attempt
                logger.warning("Rate limited — waiting %ds (attempt %d/%d)", wait, attempt, max_retries)
                time.sleep(wait)
            else:
                logger.error("API error reviewing %s: %s", file_path, exc)
                if attempt < max_retries:
                    time.sleep(1)
                else:
                    return None

    return None
