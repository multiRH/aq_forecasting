"""Claude Code ``SessionStart`` hook: report recent changes of the platform repo mrh_services.

aq_forecasting and the platform (``multiRH/mrh_services``: MLflow server, forecaster,
dashboard) share a contract: the station data and model I/O schemas, model names,
aliases and tags. This hook runs ``git fetch`` in a local clone of mrh_services (by
default next to this repository; override with ``MRH_SERVICES_DIR``) and prints its
``origin/main`` commits of the last days that touch the shared files, plus the
aq_forecasting commit the platform pinned its contract to. The output becomes context
of the Claude Code session.

Only ``git fetch`` runs in the clone: it updates ``origin/*`` refs and never touches the
checked-out branch or files, so the clone can be someone's working copy. The hook never
fails a session: errors are printed as one line and the exit code is 0.

Run by hand::

    uv run python scripts/platform_status.py [--days 14]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

REMOTE_BRANCH = "origin/main"
# Paths of mrh_services that depend on aq_forecasting (contract, forecaster, aq project).
SHARED_PATHS = (
    "contracts/aq_forecasting",
    "projects/aq",
    "src/mrh_services/forecasting",
    "docs",
)
PIN_FILE = "contracts/aq_forecasting/SOURCE.json"


def default_clone() -> Path:
    """The mrh_services clone: ``MRH_SERVICES_DIR`` or a sibling of this repository."""
    configured = os.environ.get("MRH_SERVICES_DIR")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[2] / "mrh_services"


def git(clone: Path, *args: str, timeout: float = 30) -> str:
    """Run git in ``clone`` and return its output (raises on failure)."""
    result = subprocess.run(
        ["git", "-C", str(clone), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=timeout,
    )
    return result.stdout.strip()


def report(clone: Path, days: int = 14, fetch: bool = True) -> str:
    """Text describing recent shared-file changes of mrh_services' main branch."""
    if not (clone / ".git").exists():
        return (
            f"mrh_services: no clone at {clone} (set MRH_SERVICES_DIR); check "
            "https://github.com/multiRH/mrh_services before changing the model contract."
        )
    lines = [f"mrh_services ({clone}), {REMOTE_BRANCH}:"]
    if fetch:
        try:
            git(clone, "fetch", "--quiet", "origin")
        except (OSError, subprocess.SubprocessError) as error:
            lines.append(f"- fetch failed ({type(error).__name__}); showing the last fetched state")
    head = git(clone, "log", "-1", "--format=%h %cs %s", REMOTE_BRANCH)
    lines.append(f"- head: {head}")
    changes = git(
        clone,
        "log",
        f"--since={days}.days",
        "--format=%h %cs %s",
        REMOTE_BRANCH,
        "--",
        *SHARED_PATHS,
    )
    if changes:
        lines.append(f"- changes to shared files in the last {days} days:")
        lines.extend(f"  {line}" for line in changes.splitlines()[:15])
    else:
        lines.append(f"- no changes to shared files in the last {days} days")
    try:
        pin = json.loads(git(clone, "show", f"{REMOTE_BRANCH}:{PIN_FILE}"))
        lines.append(
            f"- contract pinned to aq_forecasting {pin.get('commit', '?')[:7]} "
            f"(version {pin.get('package_version', '?')})"
        )
    except (subprocess.SubprocessError, ValueError):
        lines.append(f"- no pinned contract ({PIN_FILE}) on {REMOTE_BRANCH} yet")
    lines.append(
        "Read files with `git -C <clone> show origin/main:<path>`; never edit, commit or "
        "push there (handoff notes go to .tmp/)."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print the report; always exit 0 so a session never fails on it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=14, help="look-back period in days")
    parser.add_argument("--clone", type=Path, default=None, help="mrh_services clone")
    parser.add_argument("--no-fetch", action="store_true", help="do not run git fetch")
    args = parser.parse_args(argv)
    try:
        print(report(args.clone or default_clone(), args.days, fetch=not args.no_fetch))
    except Exception as error:  # boundary: a hook must not break the session
        print(f"mrh_services status unavailable: {type(error).__name__}: {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
