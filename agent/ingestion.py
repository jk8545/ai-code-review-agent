"""
Ingestion Module
================
Handles GitHub repository cloning, validation, and Python file discovery.
Uses GitPython for all Git operations with proper error handling.
"""

import git
import os
import shutil
import tempfile
import logging
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Directories to skip during file discovery
SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    "env", "dist", "build", ".tox", "migrations", "site-packages",
    ".mypy_cache", ".pytest_cache", "htmlcov", ".eggs", "*.egg-info",
    "docs", "doc", "examples", "example", "fixtures", "test_data",
}

MAX_FILE_SIZE_BYTES = 150_000   # 150 KB — skip anything larger
MAX_FILES_DEFAULT = 30


def validate_github_url(url: str) -> bool:
    """
    Return True if *url* is a plausible GitHub repository URL.

    Accepts:
      https://github.com/owner/repo
      https://github.com/owner/repo.git
      http://github.com/owner/repo
    """
    if not url or not isinstance(url, str):
        return False
    url = url.strip()
    try:
        parsed = urlparse(url)
        valid_scheme = parsed.scheme in ("http", "https")
        valid_host = "github.com" in parsed.netloc
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        valid_path = len(parts) >= 2
        return valid_scheme and valid_host and valid_path
    except Exception:
        return False


def clone_repository(url: str, target_dir: str | None = None) -> tuple[str, dict]:
    """
    Shallow-clone *url* into *target_dir* (or a fresh temp dir).

    Returns
    -------
    (repo_path: str, metadata: dict)

    Raises
    ------
    ValueError   — bad URL
    RuntimeError — git operation failed
    """
    url = url.strip().rstrip("/")
    if not validate_github_url(url):
        raise ValueError(f"Invalid GitHub repository URL: {url!r}")

    if target_dir is None:
        target_dir = tempfile.mkdtemp(prefix="ai_code_review_")

    logger.info("Cloning %s → %s", url, target_dir)

    try:
        repo = git.Repo.clone_from(
            url,
            target_dir,
            depth=1,                       # Shallow clone — much faster
            multi_options=["--no-tags"],   # Skip tag fetching
        )

        head_commit = repo.head.commit
        try:
            branch = repo.active_branch.name
        except TypeError:
            branch = "HEAD"                # Detached HEAD

        metadata = {
            "url": url,
            "path": target_dir,
            "branch": branch,
            "commit": head_commit.hexsha[:8],
            "commit_message": head_commit.message.strip()[:120],
            "author": str(head_commit.author),
            "committed_date": head_commit.committed_datetime.isoformat(),
        }

        logger.info("Cloned successfully — commit %s", metadata["commit"])
        return target_dir, metadata

    except git.GitCommandError as exc:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise RuntimeError(f"Git clone failed: {exc}") from exc
    except Exception as exc:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise RuntimeError(f"Unexpected error during clone: {exc}") from exc


def get_python_files(repo_path: str, max_files: int = MAX_FILES_DEFAULT) -> list[dict]:
    """
    Recursively discover Python files inside *repo_path*.

    Returns a list of dicts sorted by file size (smallest first so the agent
    delivers fast feedback early):
        {
            "path":          absolute path (str),
            "relative_path": path relative to repo root (str),
            "size":          file size in bytes (int),
        }

    Skips:
      - Files inside SKIP_DIRS
      - Empty files
      - Files exceeding MAX_FILE_SIZE_BYTES
    """
    root = Path(repo_path)
    discovered: list[dict] = []

    for py_file in root.rglob("*.py"):
        # Skip files inside excluded directories
        if any(skip in py_file.parts for skip in SKIP_DIRS):
            continue

        try:
            size = py_file.stat().st_size
        except OSError:
            continue

        if size == 0:
            continue
        if size > MAX_FILE_SIZE_BYTES:
            logger.debug("Skipping oversized file (%d B): %s", size, py_file)
            continue

        discovered.append(
            {
                "path": str(py_file),
                "relative_path": str(py_file.relative_to(root)),
                "size": size,
            }
        )

        if len(discovered) >= max_files:
            logger.warning("File limit (%d) reached — stopping discovery.", max_files)
            break

    # Smallest files first → faster time-to-first-result
    discovered.sort(key=lambda f: f["size"])

    logger.info("Discovered %d Python files for review.", len(discovered))
    return discovered


def cleanup_repository(repo_path: str) -> None:
    """Remove the cloned repository from disk."""
    if repo_path and os.path.isdir(repo_path):
        shutil.rmtree(repo_path, ignore_errors=True)
        logger.info("Cleaned up temporary directory: %s", repo_path)
