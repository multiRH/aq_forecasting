#!/usr/bin/env bash
# Runs once when the Codespace (dev container) is created: tools, dependencies, hooks.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m pip install --user --quiet --upgrade uv
export PATH="$HOME/.local/bin:$PATH"
uv sync --all-groups --locked
uv run pre-commit install
uv run pre-commit install-hooks
bash .devcontainer/restore-test-data.sh
echo "Ready. Try: uv run pytest   or see docs/dev/codespaces.md"
