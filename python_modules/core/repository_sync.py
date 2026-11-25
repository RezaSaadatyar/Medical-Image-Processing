# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Update a clean checkout without discarding local work."""

import subprocess
from pathlib import Path

# ==================== 01. Safe Repository Synchronisation ====================
def sync_repository(root: Path, branch: str = "main") -> bool:
    """Fast-forward only on the named branch with a clean tracked worktree."""
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(root), *args], check=True,
            capture_output=True, text=True,
        ).stdout.strip()

    if git("branch", "--show-current") != branch:
        print("Repository sync skipped: not on", branch)
        return False
    if git("status", "--porcelain", "--untracked-files=no"):
        print("Repository sync deferred: tracked local edits are present.")
        return False
    try:
        git("fetch", "origin", branch)
        git("merge", "--ff-only", f"origin/{branch}")
    except subprocess.CalledProcessError as exc:
        print("Repository sync deferred:", exc.stderr.strip())
        return False
    print("Repository revision:", git("rev-parse", "--short", "HEAD"))
    return True
