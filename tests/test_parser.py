"""
Tests for agent/parser.py
"""

import pytest
from agent.parser import parse_python_file, format_ast_context


SIMPLE_MODULE = """\
import os
from pathlib import Path

CONSTANT = 42

class MyClass(object):
    \"\"\"A simple class.\"\"\"

    def __init__(self, value):
        self.value = value

    def get_value(self):
        return self.value


def top_level(x, y):
    \"\"\"Add two numbers.\"\"\"
    return x + y


def no_docstring_fn(a):
    return a * 2
"""

COMPLEX_MODULE = """\
def complex_func(a, b):
    if a > 0:
        if b > 0:
            return a + b
        elif b < 0:
            return a - b
        else:
            return a
    elif a < 0:
        for i in range(10):
            if i % 2 == 0:
                pass
    else:
        while True:
            break
    return 0
"""

SYNTAX_ERROR_MODULE = """\
def broken(:
    pass
"""

ASYNC_MODULE = """\
import asyncio

async def fetch_data(url: str) -> dict:
    \"\"\"Fetch data from URL.\"\"\"
    await asyncio.sleep(1)
    return {}

async def process(items):
    for item in items:
        await asyncio.sleep(0)
"""


class TestParsePythonFile:
    def _write(self, tmp_path, source: str):
        p = tmp_path / "test_module.py"
        p.write_text(source)
        return str(p)

    def test_basic_imports(self, tmp_path):
        path = self._write(tmp_path, SIMPLE_MODULE)
        result = parse_python_file(path)
        assert any("import os" in imp for imp in result.imports)
        assert any("pathlib" in imp for imp in result.imports)

    def test_detects_class(self, tmp_path):
        path = self._write(tmp_path, SIMPLE_MODULE)
        result = parse_python_file(path)
        class_names = [c.name for c in result.classes]
        assert "MyClass" in class_names

    def test_class_has_docstring(self, tmp_path):
        path = self._write(tmp_path, SIMPLE_MODULE)
        result = parse_python_file(path)
        cls = next(c for c in result.classes if c.name == "MyClass")
        assert cls.has_docstring is True

    def test_class_base(self, tmp_path):
        path = self._write(tmp_path, SIMPLE_MODULE)
        result = parse_python_file(path)
        cls = next(c for c in result.classes if c.name == "MyClass")
        assert "object" in cls.bases

    def test_class_methods(self, tmp_path):
        path = self._write(tmp_path, SIMPLE_MODULE)
        result = parse_python_file(path)
        cls = next(c for c in result.classes if c.name == "MyClass")
        assert "__init__" in cls.methods
        assert "get_value" in cls.methods

    def test_top_level_function(self, tmp_path):
        path = self._write(tmp_path, SIMPLE_MODULE)
        result = parse_python_file(path)
        fn_names = [f.name for f in result.functions]
        assert "top_level" in fn_names

    def test_function_docstring(self, tmp_path):
        path = self._write(tmp_path, SIMPLE_MODULE)
        result = parse_python_file(path)
        fn = next(f for f in result.functions if f.name == "top_level")
        assert fn.has_docstring is True

    def test_missing_docstring_detected(self, tmp_path):
        path = self._write(tmp_path, SIMPLE_MODULE)
        result = parse_python_file(path)
        assert "no_docstring_fn()" in result.missing_docstrings

    def test_function_args(self, tmp_path):
        path = self._write(tmp_path, SIMPLE_MODULE)
        result = parse_python_file(path)
        fn = next(f for f in result.functions if f.name == "top_level")
        assert "x" in fn.args
        assert "y" in fn.args

    def test_complexity_increases_with_branches(self, tmp_path):
        path = self._write(tmp_path, COMPLEX_MODULE)
        result = parse_python_file(path)
        fn = next(f for f in result.functions if f.name == "complex_func")
        assert fn.complexity > 5  # Many branches

    def test_simple_function_low_complexity(self, tmp_path):
        path = self._write(tmp_path, SIMPLE_MODULE)
        result = parse_python_file(path)
        fn = next(f for f in result.functions if f.name == "top_level")
        assert fn.complexity == 1  # No branches

    def test_syntax_error_handled(self, tmp_path):
        path = self._write(tmp_path, SYNTAX_ERROR_MODULE)
        result = parse_python_file(path)
        assert result.has_syntax_error is True
        assert result.syntax_error_msg is not None

    def test_async_function_detected(self, tmp_path):
        path = self._write(tmp_path, ASYNC_MODULE)
        result = parse_python_file(path)
        async_fns = [f for f in result.functions if f.is_async]
        names = [f.name for f in async_fns]
        assert "fetch_data" in names
        assert "process" in names

    def test_total_lines_counted(self, tmp_path):
        path = self._write(tmp_path, SIMPLE_MODULE)
        result = parse_python_file(path)
        expected = SIMPLE_MODULE.count("\n") + 1
        assert result.total_lines == expected

    def test_avg_complexity_computed(self, tmp_path):
        path = self._write(tmp_path, SIMPLE_MODULE)
        result = parse_python_file(path)
        assert result.avg_complexity >= 0


class TestFormatAstContext:
    def test_returns_string(self, tmp_path):
        p = tmp_path / "m.py"
        p.write_text(SIMPLE_MODULE)
        file_ast = parse_python_file(str(p))
        ctx = format_ast_context(file_ast)
        assert isinstance(ctx, str)
        assert len(ctx) > 0

    def test_includes_class_name(self, tmp_path):
        p = tmp_path / "m.py"
        p.write_text(SIMPLE_MODULE)
        file_ast = parse_python_file(str(p))
        ctx = format_ast_context(file_ast)
        assert "MyClass" in ctx

    def test_includes_function_name(self, tmp_path):
        p = tmp_path / "m.py"
        p.write_text(SIMPLE_MODULE)
        file_ast = parse_python_file(str(p))
        ctx = format_ast_context(file_ast)
        assert "top_level" in ctx

    def test_syntax_error_flagged_in_context(self, tmp_path):
        p = tmp_path / "m.py"
        p.write_text(SYNTAX_ERROR_MODULE)
        file_ast = parse_python_file(str(p))
        ctx = format_ast_context(file_ast)
        assert "SYNTAX ERROR" in ctx
