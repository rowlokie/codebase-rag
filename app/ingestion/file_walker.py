"""Walk a cloned repository and collect source files."""

import logging
from pathlib import Path

from app.config import settings
from app.models.schemas import FileInfo

logger = logging.getLogger(__name__)

# Map file extension → language name
EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
}

# Max file size to process (skip huge generated files)
MAX_FILE_SIZE = 500_000  # 500 KB


def walk_repository(repo_path: Path) -> list[FileInfo]:
    """
    Recursively walk a cloned repository and return a list of FileInfo
    for all supported source files.
    """
    files: list[FileInfo] = []
    skip_dirs = set(settings.skip_dirs)
    supported_exts = set(settings.supported_extensions)

    for file_path in repo_path.rglob("*"):
        # Skip directories in the exclusion list
        if any(part in skip_dirs for part in file_path.parts):
            continue

        if not file_path.is_file():
            continue

        ext = file_path.suffix.lower()
        if ext not in supported_exts:
            continue

        # Skip very large files
        try:
            size = file_path.stat().st_size
        except OSError:
            continue

        if size > MAX_FILE_SIZE:
            logger.debug(f"Skipping oversized file: {file_path} ({size} bytes)")
            continue

        if size == 0:
            continue

        # Read content
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            logger.warning(f"Could not read {file_path}: {e}")
            continue

        language = EXTENSION_LANGUAGE_MAP.get(ext, "unknown")
        relative = file_path.relative_to(repo_path)

        files.append(FileInfo(
            path=str(file_path),
            relative_path=str(relative).replace("\\", "/"),
            language=language,
            content=content,
            size=size,
        ))

    logger.info(f"Found {len(files)} source files in {repo_path}")
    return files
