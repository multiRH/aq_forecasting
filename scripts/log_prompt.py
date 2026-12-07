"""Claude Code ``UserPromptSubmit`` hook: version every prompt under ``.claude/prompts/``.

Claude Code passes the hook a JSON object on stdin (``prompt``, ``session_id``,
``cwd``, ...). The prompt is appended to ``.claude/prompts/<UTC date>.md`` with
its time, git branch and session, so prompts are committed with the work they
produced. The hook never blocks a prompt: any error is reported on stderr and
the exit code is 0.

Registered in ``.claude/settings.json``; run by hand with::

    echo '{"prompt": "hello", "session_id": "abc"}' | uv run python scripts/log_prompt.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

PROMPTS_DIR = Path(".claude") / "prompts"
FENCE = "~~~~"


def current_branch(cwd: Path) -> str:
    """Return the git branch of ``cwd``, or ``unknown``."""
    try:
        result = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "detached"


def format_entry(prompt: str, when: datetime, branch: str, session: str) -> str:
    """Return the Markdown entry for one prompt."""
    fence = FENCE
    while fence in prompt:
        fence += "~"
    return (
        f"## {when:%H:%M:%S}Z · `{branch}` · session `{session[:8] or 'unknown'}`\n\n"
        f"{fence}text\n{prompt.rstrip()}\n{fence}\n"
    )


def append_prompt(payload: dict, root: Path, now: datetime | None = None) -> Path | None:
    """Append the prompt of a hook payload to the day's file; return the file path."""
    prompt = str(payload.get("prompt") or "").strip()
    if not prompt:
        return None
    when = now or datetime.now(UTC)
    path = root / PROMPTS_DIR / f"{when:%Y-%m-%d}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Separate entries with a leading blank line, so the file always ends with a
    # single newline (what the end-of-file-fixer hook expects).
    header = "\n" if path.exists() else f"# Prompts {when:%Y-%m-%d}\n\n"
    entry = format_entry(prompt, when, current_branch(root), str(payload.get("session_id", "")))
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(header + entry)
    return path


def main(stdin_text: str | None = None) -> int:
    """Read the hook payload from stdin and log the prompt; never fail the prompt."""
    try:
        payload = json.loads(sys.stdin.read() if stdin_text is None else stdin_text)
        root = Path(payload.get("cwd") or ".")
        append_prompt(payload, root)
    except Exception as error:  # a logging hook must never block the user
        print(f"log_prompt: {error}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
