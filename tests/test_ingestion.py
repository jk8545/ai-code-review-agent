"""
Tests for agent/ingestion.py
"""

import os
import pytest
from unittest.mock import MagicMock, patch

from agent.ingestion import (
    validate_github_url,
    get_python_files,
    SKIP_DIRS,
    MAX_FILE_SIZE_BYTES,
)


class TestValidateGithubUrl:
    def test_valid_https_url(self):
        assert validate_github_url("https://github.com/psf/requests") is True

    def test_valid_https_url_with_git_suffix(self):
        assert validate_github_url("https://github.com/psf/requests.git") is True

    def test_valid_http_url(self):
        assert validate_github_url("http://github.com/owner/repo") is True

    def test_invalid_empty_string(self):
        assert validate_github_url("") is False

    def test_invalid_none(self):
        assert validate_github_url(None) is False  # type: ignore

    def test_invalid_gitlab_url(self):
        assert validate_github_url("https://gitlab.com/owner/repo") is False

    def test_invalid_missing_repo(self):
        assert validate_github_url("https://github.com/owneronly") is False

    def test_invalid_not_a_url(self):
        assert validate_github_url("just-a-string") is False

    def test_trailing_whitespace_stripped(self):
        assert validate_github_url("  https://github.com/psf/requests  ") is True


class TestGetPythonFiles:
    def test_discovers_py_files(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1")
        (tmp_path / "b.py").write_text("y = 2")
        (tmp_path / "c.txt").write_text("not python")

        files = get_python_files(str(tmp_path))
        paths = [f["relative_path"] for f in files]
        assert "a.py" in paths
        assert "b.py" in paths
        assert "c.txt" not in paths

    def test_skips_pycache(self, tmp_path):
        cache_dir = tmp_path / "__pycache__"
        cache_dir.mkdir()
        (cache_dir / "cached.py").write_text("x = 1")
        (tmp_path / "real.py").write_text("y = 2")

        files = get_python_files(str(tmp_path))
        relative_paths = [f["relative_path"] for f in files]
        assert not any("__pycache__" in p for p in relative_paths)
        assert "real.py" in relative_paths

    def test_skips_empty_files(self, tmp_path):
        (tmp_path / "empty.py").write_text("")
        (tmp_path / "nonempty.py").write_text("x = 1")

        files = get_python_files(str(tmp_path))
        paths = [f["relative_path"] for f in files]
        assert "empty.py" not in paths
        assert "nonempty.py" in paths

    def test_skips_oversized_files(self, tmp_path):
        big = tmp_path / "big.py"
        big.write_text("x = 1\n" * 30_000)  # Well over 150 KB
        (tmp_path / "small.py").write_text("y = 1")

        files = get_python_files(str(tmp_path))
        paths = [f["relative_path"] for f in files]
        assert "big.py" not in paths
        assert "small.py" in paths

    def test_respects_max_files_limit(self, tmp_path):
        for i in range(10):
            (tmp_path / f"file{i}.py").write_text(f"x = {i}")

        files = get_python_files(str(tmp_path), max_files=5)
        assert len(files) <= 5

    def test_returns_dict_with_required_keys(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1")
        files = get_python_files(str(tmp_path))
        assert files
        for key in ("path", "relative_path", "size"):
            assert key in files[0]

    def test_sorted_by_size_ascending(self, tmp_path):
        (tmp_path / "small.py").write_text("x = 1")
        (tmp_path / "large.py").write_text("x = 1\n" * 100)

        files = get_python_files(str(tmp_path))
        sizes = [f["size"] for f in files]
        assert sizes == sorted(sizes)
