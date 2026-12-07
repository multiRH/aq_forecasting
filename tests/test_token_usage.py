import json
from pathlib import Path

from scripts import token_usage as tu


def entry(branch, msg_id, output, ts, session="s1", model="claude-test"):
    return {
        "type": "assistant",
        "gitBranch": branch,
        "sessionId": session,
        "timestamp": ts,
        "message": {
            "id": msg_id,
            "model": model,
            "usage": {
                "input_tokens": 1,
                "cache_creation_input_tokens": 10,
                "cache_read_input_tokens": 100,
                "output_tokens": output,
            },
        },
    }


ENTRIES = [
    entry("feat/x", "m1", 5, "2026-12-07T10:00:00Z"),
    entry("feat/x", "m1", 5, "2026-12-07T10:00:01Z"),  # same message streamed twice
    entry("feat/x", "m2", 7, "2026-12-07T10:10:00Z", session="s2"),
    entry("feat/x", "m3", 1, "2026-12-07T14:00:00Z"),  # after a long break
    entry("main", "m4", 99, "2026-12-07T10:05:00Z"),
    {"type": "user", "gitBranch": "feat/x", "message": {"content": "hi"}},
]


def test_summarize_counts_each_message_once_per_branch():
    usage = tu.summarize(ENTRIES, "feat/x")
    assert usage.requests == 3
    assert usage.tokens == {
        "input_tokens": 3,
        "cache_creation_input_tokens": 30,
        "cache_read_input_tokens": 300,
        "output_tokens": 13,
    }
    assert usage.total == 346
    assert usage.sessions == {"s1", "s2"}
    assert usage.models == {"claude-test"}


def test_active_time_skips_long_breaks():
    usage = tu.summarize(ENTRIES, "feat/x")
    assert usage.active_seconds == 600  # 10:00:00 -> 10:00:01 -> 10:10:00; 4h gap ignored


def test_format_markdown():
    line = tu.format_markdown(tu.summarize(ENTRIES, "feat/x"), "feat/x")
    assert line.startswith("- AI assistant: Claude Code (claude-test), 3 requests in 2 session(s)")
    assert "13 output" in line and "346 total" in line
    assert "no Claude Code usage" in tu.format_markdown(tu.Usage(), "x")


def test_project_folder_name_matches_claude_code():
    assert tu.project_folder_name(Path("D:/dly_code/mrh/aq_forecasting")) == (
        "D--dly-code-mrh-aq-forecasting"
    )


def test_default_transcripts_dir_honours_config_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    assert tu.default_transcripts_dir(Path("/repo")) == tmp_path / "projects" / "-repo"


def test_iter_entries_reads_nested_jsonl_and_skips_bad_lines(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.jsonl").write_text(json.dumps(ENTRIES[0]) + "\n\nnot json\n", encoding="utf-8")
    (tmp_path / "sub" / "b.jsonl").write_text(json.dumps(ENTRIES[2]) + "\n", encoding="utf-8")
    assert len(list(tu.iter_entries(tmp_path))) == 2


def test_main_prints_line(tmp_path, capsys):
    (tmp_path / "t.jsonl").write_text("\n".join(json.dumps(e) for e in ENTRIES), encoding="utf-8")
    assert tu.main(["--branch", "main", "--transcripts-dir", str(tmp_path)]) == 0
    assert "1 requests" in capsys.readouterr().out


def test_main_missing_dir(tmp_path):
    assert tu.main(["--branch", "x", "--transcripts-dir", str(tmp_path / "nope")]) == 1
