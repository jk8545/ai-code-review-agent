"""
AST Parser Module
=================
Parses Python source files using the built-in `ast` module.

Extracts:
  - All imports (import / from … import)
  - Top-level and class-level functions (sync and async)
  - Classes (with bases and method lists)
  - Cyclomatic complexity per function
  - Docstring presence
  - Missing-docstring warnings

The parsed data is passed to the LLM reviewer as structured context so it
does not have to re-derive the file structure from raw text.
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class FunctionInfo:
    name: str
    line_start: int
    line_end: int
    args: list[str]
    decorators: list[str]
    is_async: bool
    has_docstring: bool
    complexity: int          # Simple cyclomatic complexity estimate
    is_method: bool = False  # True when defined inside a class


@dataclass
class ClassInfo:
    name: str
    line_start: int
    line_end: int
    bases: list[str]
    methods: list[str]
    has_docstring: bool


@dataclass
class FileAST:
    file_path: str
    imports: list[str]
    functions: list[FunctionInfo]
    classes: list[ClassInfo]
    total_lines: int
    has_syntax_error: bool
    syntax_error_msg: Optional[str]
    avg_complexity: float
    missing_docstrings: list[str]    # Names of functions without docstrings


# ---------------------------------------------------------------------------
# Complexity counter
# ---------------------------------------------------------------------------


def _cyclomatic_complexity(node: ast.AST) -> int:
    """
    Approximate cyclomatic complexity of a function/method node.

    Counts:
      +1 base
      +1 for each: if, elif, while, for, except, with, assert, comprehension
      +1 for each extra condition in BoolOp (and/or)
    """
    score = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (
                ast.If,
                ast.While,
                ast.For,
                ast.AsyncFor,
                ast.ExceptHandler,
                ast.With,
                ast.AsyncWith,
                ast.Assert,
                ast.comprehension,
            ),
        ):
            score += 1
        elif isinstance(child, ast.BoolOp):
            score += len(child.values) - 1
        elif isinstance(child, ast.IfExp):   # Ternary
            score += 1
    return score


# ---------------------------------------------------------------------------
# Node extractors
# ---------------------------------------------------------------------------


def _decorator_name(dec: ast.expr) -> str:
    if isinstance(dec, ast.Name):
        return dec.id
    if isinstance(dec, ast.Attribute):
        base = dec.value.id if isinstance(dec.value, ast.Name) else "?"
        return f"{base}.{dec.attr}"
    if isinstance(dec, ast.Call):
        return _decorator_name(dec.func)
    return "?"


def _base_name(base: ast.expr) -> str:
    if isinstance(base, ast.Name):
        return base.id
    if isinstance(base, ast.Attribute):
        root = base.value.id if isinstance(base.value, ast.Name) else "?"
        return f"{root}.{base.attr}"
    return "?"


def _extract_function(node: ast.FunctionDef | ast.AsyncFunctionDef, is_method: bool = False) -> FunctionInfo:
    args: list[str] = []

    # Positional-only (Python 3.8+)
    for a in getattr(node.args, "posonlyargs", []):
        args.append(a.arg)

    for a in node.args.args:
        args.append(a.arg)

    if node.args.vararg:
        args.append(f"*{node.args.vararg.arg}")

    for a in node.args.kwonlyargs:
        args.append(a.arg)

    if node.args.kwarg:
        args.append(f"**{node.args.kwarg.arg}")

    decorators = [_decorator_name(d) for d in node.decorator_list]
    has_docstring = bool(ast.get_docstring(node))
    complexity = _cyclomatic_complexity(node)
    end_line: int = getattr(node, "end_lineno", node.lineno)

    return FunctionInfo(
        name=node.name,
        line_start=node.lineno,
        line_end=end_line,
        args=args,
        decorators=decorators,
        is_async=isinstance(node, ast.AsyncFunctionDef),
        has_docstring=has_docstring,
        complexity=complexity,
        is_method=is_method,
    )


def _extract_class(node: ast.ClassDef) -> ClassInfo:
    bases = [_base_name(b) for b in node.bases]
    methods = [
        child.name
        for child in ast.iter_child_nodes(node)
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    has_docstring = bool(ast.get_docstring(node))
    end_line: int = getattr(node, "end_lineno", node.lineno)

    return ClassInfo(
        name=node.name,
        line_start=node.lineno,
        line_end=end_line,
        bases=bases,
        methods=methods,
        has_docstring=has_docstring,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_python_file(file_path: str) -> FileAST:
    """
    Parse a Python source file and return a :class:`FileAST`.

    On syntax error the returned object has ``has_syntax_error=True`` and
    ``syntax_error_msg`` populated; all other collections are empty.
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
            source = fh.read()
    except OSError as exc:
        logger.error("Cannot open %s: %s", file_path, exc)
        return _empty_ast(file_path, str(exc))

    total_lines = source.count("\n") + 1

    try:
        tree = ast.parse(source, filename=file_path)
    except SyntaxError as exc:
        logger.warning("Syntax error in %s: %s", file_path, exc)
        return _empty_ast(file_path, str(exc), total_lines=total_lines, has_error=True)

    # --- Imports ---
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name
                imports.append(f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else ""))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            names_str = ", ".join(
                (a.asname or a.name) for a in node.names
            )
            imports.append(f"from {module} import {names_str}")

    # --- Top-level functions and classes ---
    functions: list[FunctionInfo] = []
    classes: list[ClassInfo] = []

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(_extract_function(node, is_method=False))
        elif isinstance(node, ast.ClassDef):
            cls_info = _extract_class(node)
            classes.append(cls_info)
            # Extract methods too (as FunctionInfo)
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions.append(_extract_function(child, is_method=True))

    # --- Stats ---
    avg_complexity = (
        sum(f.complexity for f in functions) / len(functions)
        if functions else 0.0
    )

    missing_docstrings = [
        f"{f.name}()" for f in functions if not f.has_docstring and not f.name.startswith("_")
    ]

    return FileAST(
        file_path=file_path,
        imports=imports,
        functions=functions,
        classes=classes,
        total_lines=total_lines,
        has_syntax_error=False,
        syntax_error_msg=None,
        avg_complexity=round(avg_complexity, 2),
        missing_docstrings=missing_docstrings,
    )


def _empty_ast(
    file_path: str,
    error_msg: str,
    total_lines: int = 0,
    has_error: bool = False,
) -> FileAST:
    return FileAST(
        file_path=file_path,
        imports=[],
        functions=[],
        classes=[],
        total_lines=total_lines,
        has_syntax_error=has_error,
        syntax_error_msg=error_msg if has_error else None,
        avg_complexity=0.0,
        missing_docstrings=[],
    )


# ---------------------------------------------------------------------------
# LLM context formatter
# ---------------------------------------------------------------------------


def format_ast_context(file_ast: FileAST) -> str:
    """
    Render :class:`FileAST` as a compact plain-text block suitable for
    inclusion in the LLM prompt.
    """
    lines: list[str] = []
    lines.append(f"Total lines: {file_ast.total_lines}")
    lines.append(f"Avg cyclomatic complexity: {file_ast.avg_complexity:.1f}")

    if file_ast.has_syntax_error:
        lines.append(f"⚠ SYNTAX ERROR: {file_ast.syntax_error_msg}")

    # Imports (capped)
    if file_ast.imports:
        shown = file_ast.imports[:8]
        lines.append(f"\nImports ({len(file_ast.imports)} total, showing {len(shown)}):")
        for imp in shown:
            lines.append(f"  {imp}")

    # Classes
    if file_ast.classes:
        lines.append(f"\nClasses ({len(file_ast.classes)}):")
        for cls in file_ast.classes:
            doc_flag = "" if cls.has_docstring else " [no docstring]"
            bases = f"({', '.join(cls.bases)})" if cls.bases else ""
            lines.append(f"  class {cls.name}{bases}  [line {cls.line_start}]{doc_flag}")
            if cls.methods:
                lines.append(f"    methods: {', '.join(cls.methods[:6])}" + (" …" if len(cls.methods) > 6 else ""))

    # Functions
    if file_ast.functions:
        top_level = [f for f in file_ast.functions if not f.is_method]
        methods = [f for f in file_ast.functions if f.is_method]

        if top_level:
            lines.append(f"\nTop-level functions ({len(top_level)}):")
            for fn in top_level:
                prefix = "async " if fn.is_async else ""
                doc_flag = "" if fn.has_docstring else " [no docstring]"
                lines.append(
                    f"  {prefix}def {fn.name}({', '.join(fn.args)})  "
                    f"[line {fn.line_start}–{fn.line_end}, complexity={fn.complexity}]{doc_flag}"
                )

        if methods:
            lines.append(f"\nMethods across all classes ({len(methods)}):")
            for fn in methods[:10]:
                prefix = "async " if fn.is_async else ""
                doc_flag = "" if fn.has_docstring else " [no docstring]"
                lines.append(
                    f"  {prefix}def {fn.name}({', '.join(fn.args[:4])})  "
                    f"[line {fn.line_start}, complexity={fn.complexity}]{doc_flag}"
                )
            if len(methods) > 10:
                lines.append(f"  … and {len(methods) - 10} more methods")

    # Missing docstrings summary
    if file_ast.missing_docstrings:
        lines.append(f"\nPublic functions missing docstrings ({len(file_ast.missing_docstrings)}):")
        lines.append("  " + ", ".join(file_ast.missing_docstrings[:8]))

    return "\n".join(lines)
