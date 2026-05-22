"""
Chunker Module
==============
Splits Python source files into reviewable chunks.

Strategy (in order):
  1. If the whole file fits in MAX_CHUNK_CHARS — one chunk, no splitting.
  2. Split at top-level function / class boundaries (AST-aware).
  3. Fall back to line-based splitting when AST is unavailable.

Each chunk includes a small "preamble" (first N lines of the file) so the
LLM always has import / module-level context available.

Returned structure per chunk
-----------------------------
{
    "content":    str,   # Source text to send to the LLM
    "start_line": int,   # 1-based line number where chunk starts in the file
    "end_line":   int,   # 1-based line number where chunk ends
    "type":       str,   # "full_file" | "function" | "class" | "lines"
    "name":       str,   # Function / class name, or "" for line chunks
}
"""

from __future__ import annotations

import ast
import logging
from typing import Generator

logger = logging.getLogger(__name__)

MAX_CHUNK_CHARS = 3_500   # Characters per chunk sent to the LLM
PREAMBLE_LINES = 20       # Module-level lines prepended to every chunk


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def chunk_file(file_path: str, source: str, max_chars: int = MAX_CHUNK_CHARS) -> list[dict]:
    """
    Split *source* into a list of chunks suitable for LLM review.

    Parameters
    ----------
    file_path : str
        Used only for logging; not written to chunks.
    source : str
        Full source code of the file.
    max_chars : int
        Maximum character budget per chunk.

    Returns
    -------
    list[dict]   — at least one chunk, never empty.
    """
    if not source.strip():
        return []

    # Fast path: small file → single chunk
    if len(source) <= max_chars:
        n_lines = source.count("\n") + 1
        return [
            {
                "content": source,
                "start_line": 1,
                "end_line": n_lines,
                "type": "full_file",
                "name": "",
            }
        ]

    lines = source.splitlines()
    preamble = _build_preamble(lines)

    chunks = _ast_chunks(source, lines, preamble, max_chars)
    if chunks:
        return chunks

    # Fallback: line-based splitting
    logger.debug("Falling back to line-based chunking for %s", file_path)
    return list(_line_chunks(lines, 1, max_chars))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_preamble(lines: list[str]) -> str:
    """Return the first PREAMBLE_LINES lines as a string."""
    head = lines[:PREAMBLE_LINES]
    return "\n".join(head) + ("\n" if head else "")


def _ast_chunks(
    source: str,
    lines: list[str],
    preamble: str,
    max_chars: int,
) -> list[dict]:
    """
    Try to split the file at top-level AST node boundaries.

    Returns [] if the file cannot be parsed or has no top-level nodes.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    top_nodes = [
        n
        for n in ast.iter_child_nodes(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]

    if not top_nodes:
        return []

    chunks: list[dict] = []

    for node in top_nodes:
        start = node.lineno - 1                          # 0-based
        end = getattr(node, "end_lineno", node.lineno)  # 1-based inclusive
        node_lines = lines[start:end]
        node_source = "\n".join(node_lines)

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            chunk_type = "function"
        else:
            chunk_type = "class"

        # If this top-level node alone exceeds the budget, sub-split it
        if len(preamble) + len(node_source) > max_chars:
            sub = list(_line_chunks(node_lines, node.lineno, max_chars - len(preamble)))
            for s in sub:
                s["type"] = chunk_type
                s["name"] = node.name
                # Prepend preamble (if it doesn't already appear)
                if preamble and not s["content"].startswith(preamble):
                    s["content"] = preamble + "# ...\n" + s["content"]
            chunks.extend(sub)
        else:
            content = preamble + "# ...\n" + node_source if preamble else node_source
            chunks.append(
                {
                    "content": content,
                    "start_line": node.lineno,
                    "end_line": end,
                    "type": chunk_type,
                    "name": node.name,
                }
            )

    return chunks


def _line_chunks(
    lines: list[str],
    base_line: int,
    max_chars: int,
) -> Generator[dict, None, None]:
    """
    Yield chunks of up to *max_chars* characters built line-by-line.

    *base_line* is the 1-based line number of ``lines[0]`` in the original file.
    """
    current: list[str] = []
    current_start = base_line
    current_size = 0

    for i, line in enumerate(lines):
        line_size = len(line) + 1  # +1 for newline
        if current and current_size + line_size > max_chars:
            yield {
                "content": "\n".join(current),
                "start_line": current_start,
                "end_line": current_start + len(current) - 1,
                "type": "lines",
                "name": "",
            }
            current_start += len(current)
            current = [line]
            current_size = line_size
        else:
            current.append(line)
            current_size += line_size

    if current:
        yield {
            "content": "\n".join(current),
            "start_line": current_start,
            "end_line": current_start + len(current) - 1,
            "type": "lines",
            "name": "",
        }
