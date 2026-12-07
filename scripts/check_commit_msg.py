"""Commit-msg hook: require Conventional Commits subjects.

Accepted: ``<type>(<optional scope>)!: <description>``, for example
``feat(data): add gap-free windowing`` or ``docs: fix typo``.
Merge, revert, ``fixup!`` and ``squash!`` messages written by git are accepted as-is.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TYPES = (
    "build",
    "chore",
    "ci",
    "docs",
    "feat",
    "fix",
    "perf",
    "refactor",
    "revert",
    "style",
    "test",
)

SUBJECT_PATTERN = re.compile(rf"^({'|'.join(TYPES)})(\([\w./-]+\))?!?: \S.*$")
AUTO_PREFIXES = ("Merge ", 'Revert "', "fixup! ", "squash! ", "amend! ")
MAX_SUBJECT_LENGTH = 100


def subject_line(message: str) -> str:
    """Return the first non-empty, non-comment line of a commit message."""
    for line in message.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return ""


def check_message(message: str) -> str | None:
    """Return an error text if the message is not a Conventional Commit, else None."""
    subject = subject_line(message)
    if not subject:
        return "Commit message is empty."
    if subject.startswith(AUTO_PREFIXES):
        return None
    if len(subject) > MAX_SUBJECT_LENGTH:
        return f"Subject is {len(subject)} characters; keep it under {MAX_SUBJECT_LENGTH}."
    if not SUBJECT_PATTERN.match(subject):
        return (
            f"Subject {subject!r} is not a Conventional Commit.\n"
            f"Use '<type>(<scope>): <description>' with type one of: {', '.join(TYPES)}."
        )
    return None


def main(argv: list[str] | None = None) -> int:
    """Check the commit message file given as the first argument."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: check_commit_msg.py <commit-msg-file>", file=sys.stderr)
        return 2
    error = check_message(Path(args[0]).read_text(encoding="utf-8"))
    if error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
