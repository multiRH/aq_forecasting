# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

Every pull request adds its changes under **[Unreleased]** and one line to
**Development metrics**, with the PR number, the number of commits and the AI
token usage printed by `uv run python scripts/token_usage.py` (run it on the PR
branch). Add the cost reported by `/cost` in Claude Code if you track it.

## [Unreleased]

### Added
- Project files: MIT `LICENSE`, `CITATION.cff`, `CONTRIBUTORS.md`, `CONTRIBUTING.md`,
  `DISCLAIMER.md`, this changelog and a pull-request template.
- Documentation: user guide for GitHub Pages (`mkdocs.yml`, `docs/user/`) and developer
  documentation with API reference for Read the Docs (`mkdocs.dev.yml`, `docs/dev/`,
  `.readthedocs.yaml`).
- Quality gates: pre-commit hooks (ruff, formatting, file checks, `uv.lock` check, pytest,
  strict docs builds, Conventional Commits) mirrored by the GitHub Actions CI workflow;
  Pages deployment workflow.
- Scripts: `check_commit_msg.py`, `add_claude_coauthor.py` (adds the Claude co-author
  trailer to commits made from Claude Code), `token_usage.py` (token usage per branch).
- Tests for the package entry point, `setup_project.py`, the scripts and the metadata files.

### Changed
- `.gitignore` covers secrets, `.temp/`, data, run outputs, caches and doc builds.
- `.claude/settings.local.json` is no longer tracked (personal settings).
- `pyproject.toml`: description, licence, URLs, `dev` and `docs` dependency groups,
  ruff, pytest and coverage settings.

### Development metrics
| PR | Commits | AI assistant usage |
| --- | --- | --- |
| _(this PR)_ | 1 | Claude Code (claude-opus-5-5): see the PR description |

## [0.1.0] - 2026-12-07

### Added
- Initial `uv` project scaffold (`setup_project.py`).
