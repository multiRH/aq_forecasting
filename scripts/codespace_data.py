"""Pack station CSV files into a Codespaces secret value, and unpack it in the Codespace.

Real station data must not live in any git repository. A small time window of it is
stored as a GitHub Codespaces secret (`AQ_TEST_DATA`): an xz-compressed tar of
`{station}.csv` files, base64-encoded so it fits in one secret (GitHub's limit is 48 KB).
Codespaces export the secret as an environment variable; `.devcontainer/restore-test-data.sh`
calls `unpack` to write the files to `data/air/consolidated/`.

Standard library only: `unpack` runs in the dev container before `uv sync`.

Usage:
    python scripts/codespace_data.py pack data/air/consolidated/UTEC.csv \
        --start 2025-07-05 --end 2025-08-10 | gh secret set AQ_TEST_DATA --user --app codespaces \
        --repos multiRH/aq_forecasting
    python scripts/codespace_data.py unpack data/air/consolidated   # reads $AQ_TEST_DATA
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import sys
import tarfile
from pathlib import Path

SECRET_NAME = "AQ_TEST_DATA"
MAX_SECRET_CHARS = 48_000  # GitHub: "Secrets are limited to 48 KB in size."


def select_window(text: str, start: str, end: str) -> str:
    """Keep the header and the rows whose timestamp (first column) is in [start, end).

    Args:
        text: CSV content; the first column is an ISO timestamp, so strings compare by time.
        start: First timestamp to keep, e.g. ``2025-07-05``.
        end: First timestamp to drop, e.g. ``2025-08-10``.

    Returns:
        The header line followed by the selected rows.
    """
    header, *rows = text.splitlines()
    kept = [row for row in rows if start <= row.split(";", 1)[0] < end]
    return "\n".join([header, *kept]) + "\n"


def pack(files: dict[str, str]) -> str:
    """Return ``files`` (name → CSV text) as base64 of an xz-compressed tar."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz", preset=9) as tar:
        for name, text in sorted(files.items()):
            data = text.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def unpack(value: str, target: Path) -> list[str]:
    """Write the ``{station}.csv`` files of a packed value to ``target``.

    Args:
        value: The secret value produced by :func:`pack`.
        target: Folder to write to; created if missing.

    Returns:
        The names of the written files.

    Raises:
        ValueError: The value holds something other than plain ``*.csv`` files.
    """
    target.mkdir(parents=True, exist_ok=True)
    written = []
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(value)), mode="r:xz") as tar:
        for member in tar.getmembers():
            name = member.name
            if not member.isfile() or "/" in name or "\\" in name or not name.endswith(".csv"):
                raise ValueError(f"Unexpected entry in {SECRET_NAME}: {name!r}")
            (target / name).write_bytes(tar.extractfile(member).read())
            written.append(name)
    return written


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_pack = sub.add_parser("pack", help="print the secret value for the given CSV files")
    p_pack.add_argument("files", nargs="+", type=Path)
    p_pack.add_argument("--start", required=True, help="first timestamp kept, e.g. 2025-07-05")
    p_pack.add_argument("--end", required=True, help="first timestamp dropped, e.g. 2025-08-10")
    p_unpack = sub.add_parser("unpack", help=f"write the files in ${SECRET_NAME} to a folder")
    p_unpack.add_argument("target", type=Path)
    args = parser.parse_args(argv)

    if args.command == "pack":
        files = {
            path.name: select_window(path.read_text("utf-8"), args.start, args.end)
            for path in args.files
        }
        value = pack(files)
        rows = sum(text.count("\n") - 1 for text in files.values())
        print(f"{rows} rows, {len(value)} characters", file=sys.stderr)
        if len(value) > MAX_SECRET_CHARS:
            print(
                f"Too large for one secret (max {MAX_SECRET_CHARS}): shorten the window.",
                file=sys.stderr,
            )
            return 1
        print(value)
        return 0

    value = os.environ.get(SECRET_NAME, "").strip()
    if not value:
        print(f"{SECRET_NAME} is not set.", file=sys.stderr)
        return 1
    written = unpack(value, args.target)
    print(f"Test data from {SECRET_NAME} written to {args.target}: {' '.join(written)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
