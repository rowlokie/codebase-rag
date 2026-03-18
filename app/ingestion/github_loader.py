"""Clone or download a GitHub repository."""

import logging
import re
import shutil
from pathlib import Path

from git import Repo, GitCommandError

from app.config import settings

logger = logging.getLogger(__name__)


def extract_repo_name(repo_url: str) -> str:
    """Extract 'owner/repo' from a GitHub URL."""
    # Handle both HTTPS and SSH URLs
    match = re.search(r"github\.com[/:](.+?)(?:\.git)?$", repo_url.rstrip("/"))
    if match:
        return match.group(1).replace("/", "_")
    raise ValueError(f"Could not extract repo name from URL: {repo_url}")


def clone_repo(repo_url: str, branch: str = "main") -> Path:
    """
    Clone a GitHub repository to the local clone directory.
    If already cloned, pulls latest changes instead.

    Returns the path to the cloned repo.
    """
    repo_name = extract_repo_name(repo_url)
    target_dir = settings.clone_dir / repo_name

    if target_dir.exists() and (target_dir / ".git").exists():
        logger.info(f"Repo already cloned at {target_dir}, pulling latest...")
        try:
            repo = Repo(target_dir)
            repo.remotes.origin.pull()
        except GitCommandError as e:
            logger.warning(f"Pull failed, re-cloning: {e}")
            shutil.rmtree(target_dir)
            _do_clone(repo_url, target_dir, branch)
    else:
        target_dir.mkdir(parents=True, exist_ok=True)
        _do_clone(repo_url, target_dir, branch)

    return target_dir


def _do_clone(repo_url: str, target_dir: Path, branch: str) -> None:
    """Perform the actual git clone."""
    logger.info(f"Cloning {repo_url} (branch={branch}) → {target_dir}")
    try:
        Repo.clone_from(
            repo_url,
            str(target_dir),
            branch=branch,
            depth=1,  # shallow clone for speed
            single_branch=True,
        )
    except GitCommandError as e:
        # If the specified branch doesn't exist, try 'master'
        if "not found" in str(e).lower() or "Remote branch" in str(e):
            logger.warning(f"Branch '{branch}' not found, trying 'master'...")
            Repo.clone_from(
                repo_url,
                str(target_dir),
                branch="master",
                depth=1,
                single_branch=True,
            )
        else:
            raise
    logger.info(f"Successfully cloned to {target_dir}")
