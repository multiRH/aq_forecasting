#!/usr/bin/env bash
# Copies the real test subset from the private repo multiRH/aq_forecasting-data into
# data/air/consolidated/ (git-ignored). Runs at creation and at every start, and does
# nothing when the files are already there: data/ lives in /workspaces, which persists
# until the Codespace is deleted. Without access to the private repo, the tests still run
# (they use synthetic data); only the pipeline run on real data is unavailable.
set -uo pipefail
cd "$(dirname "$0")/.."

repo=${AQ_DATA_REPO:-multiRH/aq_forecasting-data}
target=data/air/consolidated
if compgen -G "$target/*.csv" >/dev/null; then
    echo "Test data present in $target: $(ls "$target" | tr '\n' ' ')"
    exit 0
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if gh repo clone "$repo" "$tmp" -- --depth 1 --quiet 2>/dev/null; then
    mkdir -p "$target"
    cp "$tmp"/air/consolidated/*.csv "$target"/
    echo "Test data copied from $repo to $target: $(ls "$target" | tr '\n' ' ')"
else
    echo "No access to the private repo $repo: no real test data." >&2
    echo "The tests still run (synthetic data). Ask a maintainer for access, or copy" >&2
    echo "{station}.csv files into $target yourself." >&2
fi
exit 0
