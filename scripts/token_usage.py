"""Sum Claude Code token usage for a git branch, for the CHANGELOG entry of a PR.

Claude Code keeps one JSONL transcript per session under
``~/.claude/projects/<project-folder>/`` (or ``$CLAUDE_CONFIG_DIR/projects``).
Every assistant entry records the git branch it ran on and the token usage of
that API request. This script sums those entries for the given branch and
prints a Markdown line ready to paste into ``CHANGELOG.md``.

Usage::

    uv run python scripts/token_usage.py                 # current branch
    uv run python scripts/token_usage.py --branch feat/x # another branch

The transcripts stay on this machine; nothing is sent anywhere. Cost is not
computed (prices change); take it from ``/cost`` or the Claude Console.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ACTIVE_GAP_SECONDS = 30 * 60
TOKEN_FIELDS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)


@dataclass
class Usage:
    """Token totals for one branch."""

    requests: int = 0
    tokens: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TOKEN_FIELDS, 0))
    models: set[str] = field(default_factory=set)
    sessions: set[str] = field(default_factory=set)
    active_seconds: float = 0.0

    @property
    def total(self) -> int:
        """All tokens, cached ones included."""
        return sum(self.tokens.values())


def project_folder_name(repo_root: Path) -> str:
    """Return the folder name Claude Code uses for a project path."""
    return re.sub(r"[^A-Za-z0-9]", "-", str(repo_root))


def default_transcripts_dir(repo_root: Path) -> Path:
    """Return the transcript folder of this repository."""
    config_dir = os.environ.get("CLAUDE_CONFIG_DIR")
    base = Path(config_dir) if config_dir else Path.home() / ".claude"
    return base / "projects" / project_folder_name(repo_root)


def iter_entries(transcripts_dir: Path) -> Iterator[dict]:
    """Yield every JSON entry of every transcript (subagent transcripts included)."""
    for path in sorted(transcripts_dir.rglob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def summarize(entries: Iterable[dict], branch: str) -> Usage:
    """Sum token usage of the assistant entries recorded on ``branch``.

    A response streamed in several entries shares one message id; it is counted once.
    """
    usage = Usage()
    seen: set[str] = set()
    timestamps: list[datetime] = []
    for entry in entries:
        if entry.get("type") != "assistant" or entry.get("gitBranch") != branch:
            continue
        message = entry.get("message") or {}
        tokens = message.get("usage")
        if not tokens:
            continue
        key = message.get("id") or entry.get("requestId") or entry.get("uuid")
        if key in seen:
            continue
        seen.add(key)
        usage.requests += 1
        for name in TOKEN_FIELDS:
            usage.tokens[name] += int(tokens.get(name) or 0)
        if message.get("model"):
            usage.models.add(message["model"])
        if entry.get("sessionId"):
            usage.sessions.add(entry["sessionId"])
        if entry.get("timestamp"):
            timestamps.append(datetime.fromisoformat(entry["timestamp"].replace("Z", "+00:00")))
    timestamps.sort()
    usage.active_seconds = sum(
        gap
        for gap in (
            (later - earlier).total_seconds()
            for earlier, later in zip(timestamps, timestamps[1:], strict=False)
        )
        if gap <= ACTIVE_GAP_SECONDS
    )
    return usage


def format_markdown(usage: Usage, branch: str) -> str:
    """Return the CHANGELOG line for the branch."""
    if usage.requests == 0:
        return f"- AI assistant: no Claude Code usage recorded on `{branch}`."
    t = usage.tokens
    models = ", ".join(sorted(usage.models)) or "unknown model"
    hours = usage.active_seconds / 3600
    return (
        f"- AI assistant: Claude Code ({models}), {usage.requests} requests in "
        f"{len(usage.sessions)} session(s), ~{hours:.1f} h active. "
        f"Tokens: {t['input_tokens']:,} input, {t['cache_creation_input_tokens']:,} cache write, "
        f"{t['cache_read_input_tokens']:,} cache read, {t['output_tokens']:,} output "
        f"({usage.total:,} total)."
    )


def git(*args: str) -> str:
    """Run a git command and return its stripped output."""
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    """Print the token usage line for a branch."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--branch", help="git branch (default: current branch)")
    parser.add_argument("--transcripts-dir", type=Path, help="override the transcript folder")
    args = parser.parse_args(argv)

    branch = args.branch or git("branch", "--show-current")
    transcripts_dir = args.transcripts_dir or default_transcripts_dir(
        Path(git("rev-parse", "--show-toplevel"))
    )
    if not transcripts_dir.is_dir():
        print(f"No Claude Code transcripts found in {transcripts_dir}", file=sys.stderr)
        return 1
    print(format_markdown(summarize(iter_entries(transcripts_dir), branch), branch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
