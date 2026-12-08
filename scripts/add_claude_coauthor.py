"""Prepare-commit-msg hook: credit Claude on commits made from Claude Code.

Claude Code sets ``CLAUDECODE=1`` in the shells it starts. When a commit is made
from such a shell, this hook appends the trailer
``Co-Authored-By: Claude <noreply@anthropic.com>`` (once) so GitHub lists Claude
as a co-author. Commits made from any other terminal are left unchanged.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path

TRAILER = "Co-Authored-By: Claude <noreply@anthropic.com>"
TRAILER_LINE = re.compile(r"^[A-Za-z][\w-]*: \S")


def is_claude_code(env: Mapping[str, str]) -> bool:
    """Return True if the environment belongs to a Claude Code shell."""
    return env.get("CLAUDECODE") == "1"


def add_trailer(message: str, trailer: str = TRAILER) -> str:
    """Return the message with the trailer appended to its trailer block.

    Comment lines (``#``) that git adds in editor mode stay at the end. A message
    that already contains the trailer (case-insensitive) is returned unchanged.
    """
    if trailer.lower() in message.lower():
        return message
    lines = message.splitlines()
    cut = next((i for i, line in enumerate(lines) if line.startswith("#")), len(lines))
    body, comments = lines[:cut], lines[cut:]
    while body and not body[-1].strip():
        body.pop()
    if not body:
        return message

    last_paragraph: list[str] = []
    for line in reversed(body):
        if not line.strip():
            break
        last_paragraph.insert(0, line)
    has_trailer_block = len(last_paragraph) < len(body) and all(
        TRAILER_LINE.match(line) for line in last_paragraph
    )
    body += [trailer] if has_trailer_block else ["", trailer]

    result = "\n".join(body) + "\n"
    if comments:
        result += "\n" + "\n".join(comments) + "\n"
    return result


def main(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    """Add the trailer to the commit message file when running under Claude Code."""
    args = sys.argv[1:] if argv is None else argv
    environment = os.environ if env is None else env
    if not args:
        print("usage: add_claude_coauthor.py <commit-msg-file> [source] [sha]", file=sys.stderr)
        return 2
    if not is_claude_code(environment):
        return 0
    path = Path(args[0])
    message = path.read_text(encoding="utf-8")
    updated = add_trailer(message)
    if updated != message:
        path.write_text(updated, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
