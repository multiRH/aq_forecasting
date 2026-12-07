import pytest

from scripts import check_commit_msg as ccm


@pytest.mark.parametrize(
    "message",
    [
        "feat: add windowing",
        "fix(data): drop windows that cross gaps",
        "refactor(forecast)!: rename latest_window\n\nBody text.",
        "# comment line\ndocs: update README",
        "Merge branch 'main' into feat/x",
        'Revert "feat: add windowing"',
        "fixup! feat: add windowing",
    ],
)
def test_valid_messages(message):
    assert ccm.check_message(message) is None


@pytest.mark.parametrize(
    "message",
    ["", "# only comments", "Add windowing", "feature: add x", "feat:missing space", "feat: "],
)
def test_invalid_messages(message):
    assert ccm.check_message(message) is not None


def test_subject_too_long():
    assert "characters" in ccm.check_message("feat: " + "x" * 120)


def test_main_reads_file(tmp_path):
    good = tmp_path / "good"
    good.write_text("chore: set up tooling\n", encoding="utf-8")
    bad = tmp_path / "bad"
    bad.write_text("set up tooling\n", encoding="utf-8")
    assert ccm.main([str(good)]) == 0
    assert ccm.main([str(bad)]) == 1
    assert ccm.main([]) == 2
