#!/usr/bin/env bash
# Writes the real test subset to data/air/consolidated/ (git-ignored). The data is in no
# git repository: it comes from the Codespaces secret AQ_TEST_DATA (see
# docs/dev/codespaces.md), which GitHub exports as an environment variable. Runs at
# creation and at every start and does nothing when the files are already there: data/
# lives in /workspaces, which persists until the Codespace is deleted. Without the secret
# the tests still run (synthetic data); only the pipeline run on real data is unavailable.
set -uo pipefail
cd "$(dirname "$0")/.."

target=data/air/consolidated
if compgen -G "$target/*.csv" >/dev/null; then
    echo "Test data present in $target: $(ls "$target" | tr '\n' ' ')"
    exit 0
fi
if [ -z "${AQ_TEST_DATA:-}" ]; then
    echo "The Codespaces secret AQ_TEST_DATA is not set: no real test data." >&2
    echo "The tests still run (synthetic data). See docs/dev/codespaces.md to add it," >&2
    echo "then restart the Codespace." >&2
    exit 0
fi
python3 scripts/codespace_data.py unpack "$target" || echo "Could not unpack AQ_TEST_DATA." >&2
exit 0
