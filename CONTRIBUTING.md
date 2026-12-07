# Contributing

Thank you for helping. This guide covers the development set-up and the rules
every change follows. By contributing you agree that your work is released under
the [MIT License](https://github.com/multiRH/aq_forecasting/blob/main/LICENSE).

## Set-up

Requirements: [uv](https://docs.astral.sh/uv/) and git. uv installs Python 3.12.

```bash
git clone git@github.com:multiRH/aq_forecasting.git
cd aq_forecasting
uv sync --all-groups          # runtime, dev and docs dependencies
uv run pre-commit install     # installs the pre-commit, commit-msg and prepare-commit-msg hooks
```

## Workflow

1. Branch from `main` (`feat/...`, `fix/...`, `docs/...`, `chore/...`). Pushing to `main`
   directly is not allowed.
2. Commit with [Conventional Commits](https://www.conventionalcommits.org/) subjects,
   e.g. `feat(data): add gap-free windowing`, and sign off (`git commit -s`).
3. The local hooks run the **same checks as CI**:

   ```bash
   uv run pre-commit run --all-files
   ```

   Single tools: `uv run ruff check . --fix`, `uv run ruff format .`, `uv run pytest`,
   `uv run pytest tests/test_package.py::test_main_prints_greeting` (one test),
   `uv run mkdocs serve` (user guide), `uv run mkdocs serve -f mkdocs.dev.yml` (developer docs).
4. Add tests for every new function and a regression test for every bug fix.

## Before opening a pull request

Update, in the same PR:

- [ ] `.gitignore`: new generated files, data or secrets are ignored.
- [ ] `CLAUDE.md`: commands, architecture and status are current.
- [ ] `README.md`: install, usage and status are current.
- [ ] `CHANGELOG.md`: entry under **[Unreleased]** plus a row in **Development metrics**
      (commits and the output of `uv run python scripts/token_usage.py`).
- [ ] `docs/`: user guide and developer docs reflect the change.

The pull-request template repeats this checklist. A maintainer reviews and merges.

## AI-assisted work

Commits made from Claude Code are credited to Claude automatically with a
`Co-Authored-By` trailer (see [CONTRIBUTORS.md](https://github.com/multiRH/aq_forecasting/blob/main/CONTRIBUTORS.md)). You remain
responsible for reviewing what you commit.
