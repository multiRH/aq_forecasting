from scripts import add_claude_coauthor as hook

TRAILER = hook.TRAILER


def test_detects_claude_code_environment():
    assert hook.is_claude_code({"CLAUDECODE": "1"})
    assert not hook.is_claude_code({})
    assert not hook.is_claude_code({"CLAUDECODE": "0"})


def test_adds_trailer_after_subject():
    assert hook.add_trailer("feat: x\n") == f"feat: x\n\n{TRAILER}\n"


def test_joins_existing_trailer_block():
    message = "feat: x\n\nBody.\n\nSigned-off-by: A <a@example.org>\n"
    assert hook.add_trailer(message) == (
        f"feat: x\n\nBody.\n\nSigned-off-by: A <a@example.org>\n{TRAILER}\n"
    )


def test_body_that_looks_like_a_trailer_is_not_a_trailer_block():
    # A single paragraph is the subject, never a trailer block.
    assert hook.add_trailer("fix: a: b\n") == f"fix: a: b\n\n{TRAILER}\n"


def test_keeps_comments_at_the_end():
    message = "feat: x\n# Please enter the commit message\n# Lines starting with '#'\n"
    result = hook.add_trailer(message)
    assert result.startswith(f"feat: x\n\n{TRAILER}\n\n# Please")


def test_does_not_duplicate_trailer():
    message = f"feat: x\n\n{TRAILER.lower()}\n"
    assert hook.add_trailer(message) == message


def test_empty_message_unchanged():
    assert hook.add_trailer("# only comments\n") == "# only comments\n"


def test_main_only_changes_file_under_claude_code(tmp_path):
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_text("feat: x\n", encoding="utf-8")
    assert hook.main([str(path)], env={}) == 0
    assert path.read_text(encoding="utf-8") == "feat: x\n"
    assert hook.main([str(path), "message"], env={"CLAUDECODE": "1"}) == 0
    assert path.read_text(encoding="utf-8").endswith(f"{TRAILER}\n")
    assert hook.main([], env={"CLAUDECODE": "1"}) == 2
