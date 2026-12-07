# Usage

## Command line

```bash
uv run aq-forecasting
```

The console script calls `aq_forecasting.main()`. It is a placeholder until the
pipeline is ported; the planned commands are listed in
[Architecture](architecture.md#target-design).

## Python

```python
import aq_forecasting

aq_forecasting.main()
print(aq_forecasting.__version__)
```

## Development scripts

| Command | Purpose |
| --- | --- |
| `uv run python scripts/token_usage.py [--branch B]` | Claude Code token usage on a branch, as a CHANGELOG line |
| `uv run python scripts/check_commit_msg.py FILE` | Conventional Commits check (commit-msg hook) |
| `uv run python scripts/add_claude_coauthor.py FILE` | Adds the Claude co-author trailer under Claude Code (prepare-commit-msg hook) |
| `python setup_project.py REMOTE_URL` | Bootstraps a new project like this one (already done here) |
