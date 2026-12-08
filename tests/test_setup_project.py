from types import SimpleNamespace

import pytest

import setup_project


@pytest.fixture
def fake_run(monkeypatch):
    calls = []
    results = {}

    def run(cmd):
        calls.append(cmd)
        return SimpleNamespace(returncode=results.get(cmd[1] if len(cmd) > 1 else cmd[0], 0))

    monkeypatch.setattr(setup_project.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(setup_project.subprocess, "run", run)
    return calls, results


def test_run_resolves_executable_and_succeeds(fake_run):
    calls, _ = fake_run
    assert setup_project.run("git", "status") is True
    assert calls == [["/bin/git", "status"]]


def test_run_exits_on_failure_when_checked(fake_run):
    _, results = fake_run
    results["push"] = 1
    with pytest.raises(SystemExit, match="Command failed"):
        setup_project.run("git", "push")


def test_run_warns_on_failure_when_unchecked(fake_run, capsys):
    _, results = fake_run
    results["push"] = 1
    assert setup_project.run("git", "push", check=False) is False
    assert "continuing" in capsys.readouterr().out


def test_run_exits_when_command_missing(monkeypatch):
    monkeypatch.setattr(setup_project.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="Command not found"):
        setup_project.run("nope")


def test_main_requires_remote_url(monkeypatch):
    monkeypatch.setattr(setup_project.sys, "argv", ["setup_project.py"])
    with pytest.raises(SystemExit):
        setup_project.main()


def test_main_runs_steps_in_order(fake_run, monkeypatch):
    calls, _ = fake_run
    monkeypatch.setattr(setup_project.sys, "argv", ["setup_project.py", "git@example.org:r.git"])
    setup_project.main()
    commands = [" ".join(c[1:3]) for c in calls]
    assert commands[0] == "init"
    assert commands[1].startswith("add ")
    assert "commit -m" in commands
    assert calls[-1] == ["/bin/claude", "/init"]
    assert commands.index("commit -m") < commands.index("push -u")
