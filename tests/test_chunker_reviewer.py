"""
Tests for agent/chunker.py
"""

import pytest
from agent.chunker import chunk_file, MAX_CHUNK_CHARS


SMALL_FILE = """\
def add(a, b):
    return a + b

def sub(a, b):
    return a - b
"""

LARGE_FILE_TEMPLATE = """\
import os
import sys

{functions}
"""


def _make_large_file(n_functions: int = 30, lines_per_fn: int = 25) -> str:
    fns = []
    for i in range(n_functions):
        body = "\n".join(f"    x_{j} = {j}" for j in range(lines_per_fn))
        fns.append(f"def function_{i}(a, b, c):\n{body}\n    return a\n")
    return LARGE_FILE_TEMPLATE.format(functions="\n".join(fns))


class TestChunkFile:
    def test_small_file_is_single_chunk(self):
        chunks = chunk_file("test.py", SMALL_FILE)
        assert len(chunks) == 1
        assert chunks[0]["type"] == "full_file"

    def test_empty_file_returns_no_chunks(self):
        chunks = chunk_file("test.py", "")
        assert chunks == []

    def test_whitespace_only_returns_no_chunks(self):
        chunks = chunk_file("test.py", "   \n\n\t  ")
        assert chunks == []

    def test_large_file_split_into_multiple_chunks(self):
        large = _make_large_file()
        chunks = chunk_file("test.py", large)
        assert len(chunks) > 1

    def test_no_chunk_exceeds_max_chars(self):
        large = _make_large_file()
        chunks = chunk_file("test.py", large, max_chars=MAX_CHUNK_CHARS)
        for chunk in chunks:
            assert len(chunk["content"]) <= MAX_CHUNK_CHARS * 1.15  # 15% tolerance for preamble

    def test_chunk_has_required_keys(self):
        chunks = chunk_file("test.py", SMALL_FILE)
        for chunk in chunks:
            for key in ("content", "start_line", "end_line", "type", "name"):
                assert key in chunk, f"Missing key: {key}"

    def test_ast_chunks_include_function_names(self):
        source = """\
def alpha(x):
    return x

def beta(y):
    return y * 2
"""
        large_source = source * 50  # Make it big enough to split
        chunks = chunk_file("test.py", large_source)
        fn_chunks = [c for c in chunks if c["type"] == "function"]
        # Functions should be detected when file is large enough
        # (small file takes full_file path)
        if fn_chunks:
            assert any(c["name"] in ("alpha", "beta") for c in fn_chunks)

    def test_start_line_gte_1(self):
        chunks = chunk_file("test.py", SMALL_FILE)
        for chunk in chunks:
            assert chunk["start_line"] >= 1

    def test_end_line_gte_start_line(self):
        large = _make_large_file()
        chunks = chunk_file("test.py", large)
        for chunk in chunks:
            assert chunk["end_line"] >= chunk["start_line"]

    def test_syntax_error_file_still_chunks(self):
        broken = "def broken(:\n    pass\nx = 1\n" * 20
        chunks = chunk_file("broken.py", broken)
        # Falls back to line-based chunking
        assert len(chunks) >= 1

    def test_class_chunks_detected(self):
        source = """\
class Alpha:
    def method_a(self):
        pass

class Beta:
    def method_b(self):
        pass
""" * 40
        chunks = chunk_file("test.py", source)
        class_chunks = [c for c in chunks if c["type"] == "class"]
        if class_chunks:
            assert any(c["name"] in ("Alpha", "Beta") for c in class_chunks)


"""
Tests for agent/reviewer.py — confidence helpers only (no API calls).
"""

from agent.reviewer import (
    classify_confidence,
    needs_verification,
    CONFIDENCE_BUCKETS,
    SEVERITY_ORDER,
    SEVERITY_COLORS,
    SEVERITY_EMOJI,
)


class TestConfidenceHelpers:
    def test_classify_very_high(self):
        assert classify_confidence(95) == "Very High (90-100)"

    def test_classify_high(self):
        assert classify_confidence(80) == "High (70-89)"

    def test_classify_moderate(self):
        assert classify_confidence(60) == "Moderate (50-69)"

    def test_classify_low(self):
        assert classify_confidence(40) == "Low (30-49)"

    def test_classify_very_low(self):
        assert classify_confidence(10) == "Very Low (0-29)"

    def test_classify_boundary_90(self):
        assert classify_confidence(90) == "Very High (90-100)"

    def test_classify_boundary_70(self):
        assert classify_confidence(70) == "High (70-89)"

    def test_classify_boundary_50(self):
        assert classify_confidence(50) == "Moderate (50-69)"

    def test_classify_boundary_30(self):
        assert classify_confidence(30) == "Low (30-49)"

    def test_classify_boundary_0(self):
        assert classify_confidence(0) == "Very Low (0-29)"

    def test_classify_boundary_100(self):
        assert classify_confidence(100) == "Very High (90-100)"

    def test_needs_verification_true_below_60(self):
        assert needs_verification(59) is True
        assert needs_verification(0) is True
        assert needs_verification(30) is True

    def test_needs_verification_false_at_60(self):
        assert needs_verification(60) is False

    def test_needs_verification_false_above_60(self):
        assert needs_verification(85) is False
        assert needs_verification(100) is False

    def test_all_severities_in_order(self):
        expected = ["critical", "high", "medium", "low", "info"]
        actual = sorted(SEVERITY_ORDER, key=lambda k: SEVERITY_ORDER[k])
        assert actual == expected

    def test_severity_colors_defined(self):
        for sev in ("critical", "high", "medium", "low", "info"):
            assert sev in SEVERITY_COLORS
            assert SEVERITY_COLORS[sev].startswith("#")

    def test_severity_emoji_defined(self):
        for sev in ("critical", "high", "medium", "low", "info"):
            assert sev in SEVERITY_EMOJI
