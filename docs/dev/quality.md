# Quality gates

## Local hooks mirror CI

`.pre-commit-config.yaml` is the single definition of the checks. Locally they
run on every commit, or all at once with:

```bash
uv run pre-commit run --all-files
```

The CI workflow (`.github/workflows/ci.yml`) runs the same hooks, split into jobs:

| Job | Runs |
| --- | --- |
| `lint` | every hook except `pytest` and `docs` (file checks, `uv lock --check`, ruff), and the PR-title check |
| `test (ubuntu-latest)`, `test (windows-latest)` | the `pytest` hook |
| `docs` | the `docs` hook (strict build of the documentation site) |

These four job names are the required status checks of the `protect-main`
ruleset on `main`. Renaming a job blocks every PR until the ruleset is updated.

| Hook | Stage | Check |
| --- | --- | --- |
| pre-commit-hooks | commit | whitespace, end of file, LF endings, YAML/TOML syntax, merge markers, large files, private keys |
| `uv-lock` | commit | `uv.lock` matches `pyproject.toml` |
| `ruff-check`, `ruff-format` | commit | lint (with fixes) and formatting; versions from `uv.lock` |
| `pytest` | commit | full test suite with coverage |
| `docs` | commit | the MkDocs site builds with `--strict` |
| `conventional-commit` | commit-msg | subject is a Conventional Commit (CI checks the PR title) |
| `claude-coauthor` | prepare-commit-msg | adds `Co-Authored-By: Claude` to commits made from Claude Code |

Useful commands:

```bash
uv run pytest tests/test_package.py              # one file
uv run pytest -k coauthor                        # by name
uv run pytest -m safety                          # release-blocking invariant tests
uv run pre-commit run ruff-check --all-files     # one hook
```

Lint exemption: the modules moved from `aq_edge` and the notebooks are excluded from
ruff (`[tool.ruff]` in `pyproject.toml`) so they stay byte-for-byte as moved; remove
a module from the exemption when it is refactored. Known bugs are pinned by
`xfail(strict=True)` tests, which fail once the bug is fixed so the marker gets removed.

## Documentation publishing

One MkDocs site (`mkdocs.yml`, MkDocs' built-in `readthedocs` theme) with two
sections: the **user guide** for non-programmers (`docs/index.md`, `docs/user/`) and
the **developer** pages with the API reference (`docs/dev/`, mkdocstrings).
`.github/workflows/pages.yml` publishes it to GitHub Pages on every push to `main`
that touches the docs, the code or the root Markdown files:
<https://multirh.github.io/aq_forecasting/>. The README has a short version of the
user guide; keep both in step.

Preview locally with `uv run mkdocs serve`. Mermaid diagrams are drawn by mermaid.js
(`extra_javascript`); griffe's checks for unknown parameters and missing types are
off while the moved legacy docstrings are kept as moved.

## Pull requests

Before opening a PR, update `.gitignore`, `CLAUDE.md`, `README.md` and
`CHANGELOG.md` (with the Development metrics row). The PR template holds the
checklist.
