"""
Pipeline Orchestrator
=====================
Coordinates all stages of the agentic code review workflow:

  1. Ingest   — clone the repository via GitPython
  2. Discover — enumerate Python files
  3. Parse    — extract AST metadata per file
  4. Chunk    — split large files at function/class boundaries
  5. Review   — send each chunk to the LLM, collect structured comments
  6. Aggregate — compute cross-file statistics

The pipeline is designed to be run in a Streamlit context: it accepts an
optional *progress_callback* so the UI can show real-time updates.

Usage
-----
>>> pipeline = ReviewPipeline(api_key="gsk_…")
>>> results = pipeline.run("https://github.com/owner/repo")
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional

from groq import Groq

from .ingestion import clone_repository, get_python_files, cleanup_repository
from .parser import parse_python_file, format_ast_context
from .chunker import chunk_file
from .reviewer import review_chunk, SEVERITY_ORDER, CONFIDENCE_BUCKETS

logger = logging.getLogger(__name__)

ProgressFn = Callable[[str, Optional[float]], None]


class ReviewPipeline:
    """End-to-end code review pipeline."""

    def __init__(self, api_key: str, model: str = "mixtral-8x7b-32768"):
        self.client = Groq(api_key=api_key)
        self.model = model
        self._repo_path: Optional[str] = None

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(
        self,
        repo_url: str,
        progress_callback: Optional[ProgressFn] = None,
        max_files: int = 20,
        rate_limit_delay: float = 0.5,
    ) -> dict:
        """
        Run the full pipeline and return an aggregated results dict.

        The dict structure::

            {
                "repo_url":       str,
                "repo_metadata":  dict,
                "files_reviewed": list[dict],   # one entry per file
                "all_comments":   list[dict],   # flat list of all comments
                "errors":         list[dict],
                "stats":          dict,
            }
        """

        results: dict = {
            "repo_url": repo_url,
            "repo_metadata": {},
            "files_reviewed": [],
            "all_comments": [],
            "errors": [],
            "stats": {},
        }

        def log(msg: str, pct: Optional[float] = None) -> None:
            logger.info(msg)
            if progress_callback:
                progress_callback(msg, pct)

        # ── Stage 1: Clone ─────────────────────────────────────────────
        log("🔄 Cloning repository…", 0.04)
        try:
            self._repo_path, metadata = clone_repository(repo_url)
            results["repo_metadata"] = metadata
            log(
                f"✅ Cloned — branch `{metadata.get('branch', '?')}` "
                f"@ commit `{metadata.get('commit', '?')}`",
                0.10,
            )
        except Exception as exc:
            results["errors"].append({"stage": "ingestion", "error": str(exc)})
            log(f"❌ Clone failed: {exc}", 1.0)
            return results

        try:
            # ── Stage 2: Discover ──────────────────────────────────────
            log("🔍 Discovering Python files…", 0.13)
            py_files = get_python_files(self._repo_path, max_files=max_files)

            if not py_files:
                log("⚠️ No Python files found in this repository.", 1.0)
                return results

            log(f"📁 {len(py_files)} Python file(s) queued for review", 0.17)

            # ── Stage 3–5: Parse → Chunk → Review (per file) ──────────
            n = len(py_files)
            for idx, file_info in enumerate(py_files):
                pct = 0.17 + 0.73 * ((idx) / n)
                log(
                    f"🔎 [{idx + 1}/{n}] {file_info['relative_path']}",
                    pct,
                )

                file_result = self._process_file(
                    file_info["path"],
                    file_info["relative_path"],
                    rate_limit_delay=rate_limit_delay,
                )

                if file_result is not None:
                    results["files_reviewed"].append(file_result)
                    results["all_comments"].extend(file_result.get("comments", []))

            # ── Stage 6: Stats ─────────────────────────────────────────
            log("📊 Aggregating statistics…", 0.93)
            results["stats"] = self._compute_stats(results)
            log("✅ Review complete!", 1.0)

        finally:
            if self._repo_path:
                cleanup_repository(self._repo_path)
                self._repo_path = None

        return results

    # ------------------------------------------------------------------
    # Per-file processing
    # ------------------------------------------------------------------

    def _process_file(
        self,
        abs_path: str,
        rel_path: str,
        rate_limit_delay: float,
    ) -> Optional[dict]:
        """
        Parse + chunk + review a single file.

        Returns None for empty or unreadable files.
        """
        file_result: dict = {
            "path": rel_path,
            "comments": [],
            "summaries": [],
            "overall_score": None,
            "chunks_processed": 0,
            "error": None,
        }

        try:
            with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
                source = fh.read()

            if not source.strip():
                return None

            # Parse AST
            file_ast = parse_python_file(abs_path)
            ast_context = format_ast_context(file_ast)

            if file_ast.has_syntax_error:
                file_result["error"] = f"Syntax error: {file_ast.syntax_error_msg}"
                # Continue — the LLM can still review syntactically broken code

            # Chunk
            chunks = chunk_file(abs_path, source)
            file_result["chunks_processed"] = len(chunks)

            scores: list[int] = []

            for chunk in chunks:
                if rate_limit_delay > 0:
                    time.sleep(rate_limit_delay)

                result = review_chunk(
                    client=self.client,
                    code=chunk["content"],
                    file_path=rel_path,
                    start_line=chunk["start_line"],
                    end_line=chunk["end_line"],
                    ast_context=ast_context,
                    chunk_type=chunk.get("type", "lines"),
                    chunk_name=chunk.get("name", ""),
                    model=self.model,
                )

                if result is None:
                    continue

                file_result["comments"].extend(result.get("comments", []))

                if result.get("summary"):
                    file_result["summaries"].append(result["summary"])

                if result.get("overall_score") is not None:
                    scores.append(result["overall_score"])

            # Aggregate per-file score and summary
            file_result["overall_score"] = (
                round(sum(scores) / len(scores)) if scores else None
            )
            file_result["summary"] = (
                " ".join(file_result["summaries"][:2])
                if file_result["summaries"]
                else ""
            )
            del file_result["summaries"]  # Clean up intermediate key

        except Exception as exc:
            logger.error("Error processing %s: %s", rel_path, exc, exc_info=True)
            file_result["error"] = str(exc)

        return file_result

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_stats(results: dict) -> dict:
        all_comments = results["all_comments"]
        files_reviewed = results["files_reviewed"]

        severity_counts: dict[str, int] = {
            "critical": 0,
            "high": 0,
            "medium": 0,
            "low": 0,
            "info": 0,
        }
        category_counts: dict[str, int] = {}
        confidence_buckets: dict[str, int] = {k: 0 for k in CONFIDENCE_BUCKETS}

        for c in all_comments:
            sev = c.get("severity", "info")
            if sev in severity_counts:
                severity_counts[sev] += 1

            cat = c.get("category", "other")
            category_counts[cat] = category_counts.get(cat, 0) + 1

            conf = c.get("confidence", 50)
            for label, (lo, hi) in CONFIDENCE_BUCKETS.items():
                if lo <= conf <= hi:
                    confidence_buckets[label] += 1
                    break

        # Average quality score across files that have one
        scored_files = [
            f["overall_score"]
            for f in files_reviewed
            if f.get("overall_score") is not None
        ]
        avg_score = round(sum(scored_files) / len(scored_files), 1) if scored_files else 0.0

        # Files with issues vs clean files
        files_with_issues = sum(
            1 for f in files_reviewed if f.get("comments")
        )

        return {
            "total_files": len(files_reviewed),
            "files_with_issues": files_with_issues,
            "total_comments": len(all_comments),
            "severity_counts": severity_counts,
            "category_counts": category_counts,
            "confidence_buckets": confidence_buckets,
            "avg_quality_score": avg_score,
            "needs_verification_count": sum(
                1 for c in all_comments if c.get("confidence", 100) < 60
            ),
            "high_confidence_count": sum(
                1 for c in all_comments if c.get("confidence", 0) >= 70
            ),
        }
