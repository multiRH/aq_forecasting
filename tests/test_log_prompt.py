import json
from datetime import UTC, datetime

from scripts import log_prompt

WHEN = datetime(2026, 12, 7, 14, 30, 5, tzinfo=UTC)


def test_append_prompt_creates_daily_file_with_header(tmp_path, monkeypatch):
    monkeypatch.setattr(log_prompt, "current_branch", lambda root: "feat/x")
    path = log_prompt.append_prompt({"prompt": "hello", "session_id": "abcdef123"}, tmp_path, WHEN)
    log_prompt.append_prompt({"prompt": "again", "session_id": "abcdef123"}, tmp_path, WHEN)
    text = path.read_text(encoding="utf-8")
    assert path == tmp_path / ".claude" / "prompts" / "2026-12-07.md"
    assert text.startswith("# Prompts 2026-12-07\n\n## 14:30:05Z · `feat/x` · session `abcdef12`")
    assert text.count("# Prompts") == 1 and "hello" in text and "again" in text
    assert "~~~~\n\n## 14:30:05Z" in text  # entries separated by one blank line
    assert text.endswith("~~~~\n") and not text.endswith("\n\n")


def test_empty_prompt_is_skipped(tmp_path):
    assert log_prompt.append_prompt({"prompt": "  "}, tmp_path, WHEN) is None


def test_fence_is_longer_than_any_fence_in_the_prompt():
    entry = log_prompt.format_entry("a ~~~~ b", WHEN, "main", "s")
    assert "~~~~~text\na ~~~~ b\n~~~~~\n" in entry


def test_main_never_fails(tmp_path, capsys):
    assert log_prompt.main("not json") == 0
    assert "log_prompt:" in capsys.readouterr().err
    payload = json.dumps({"prompt": "hi", "session_id": "s", "cwd": str(tmp_path)})
    assert log_prompt.main(payload) == 0
    assert list((tmp_path / ".claude" / "prompts").glob("*.md"))


def test_current_branch_outside_git(tmp_path):
    assert log_prompt.current_branch(tmp_path) in {"unknown", "detached"}
