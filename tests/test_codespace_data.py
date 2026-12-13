"""Tests for scripts/codespace_data.py (packing test data into a Codespaces secret)."""

import base64
import io
import tarfile

import pytest

from scripts import codespace_data as cd

CSV = (
    "Timestamp;ICA;TEM;HUM;CO2;VOC\n"
    "2025-07-04 23:50:00+00:00;2;20.0;50.0;600;100\n"
    "2025-07-05 00:00:00+00:00;2;21.0;51.0;610;110\n"
    "2025-08-09 23:50:00+00:00;2;22.0;52.0;620;120\n"
    "2025-08-10 00:00:00+00:00;2;23.0;53.0;630;130\n"
)


def test_select_window_keeps_header_and_rows_in_range():
    lines = cd.select_window(CSV, "2025-07-05", "2025-08-10").splitlines()
    assert lines[0].startswith("Timestamp")
    assert [line[:10] for line in lines[1:]] == ["2025-07-05", "2025-08-09"]


def test_pack_then_unpack_round_trip(tmp_path):
    value = cd.pack({"STA.csv": CSV})
    assert cd.unpack(value, tmp_path / "out") == ["STA.csv"]
    assert (tmp_path / "out" / "STA.csv").read_text("utf-8") == CSV


def test_unpack_rejects_paths_and_other_files(tmp_path):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz") as tar:
        info = tarfile.TarInfo("../evil.csv")
        tar.addfile(info, io.BytesIO(b""))
    with pytest.raises(ValueError, match="Unexpected entry"):
        cd.unpack(base64.b64encode(buffer.getvalue()).decode(), tmp_path)
    assert not (tmp_path.parent / "evil.csv").exists()


def test_main_pack_and_unpack(tmp_path, monkeypatch, capsys):
    source = tmp_path / "STA.csv"
    source.write_text(CSV, encoding="utf-8")
    assert cd.main(["pack", str(source), "--start", "2025-07-05", "--end", "2025-08-10"]) == 0
    value = capsys.readouterr().out.strip()
    monkeypatch.setenv(cd.SECRET_NAME, value)
    assert cd.main(["unpack", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "STA.csv").read_text("utf-8").count("\n") == 3


def test_main_pack_refuses_values_too_large_for_a_secret(tmp_path, monkeypatch, capsys):
    source = tmp_path / "STA.csv"
    source.write_text(CSV, encoding="utf-8")
    monkeypatch.setattr(cd, "MAX_SECRET_CHARS", 10)
    assert cd.main(["pack", str(source), "--start", "2025", "--end", "2026"]) == 1
    assert "Too large" in capsys.readouterr().err


def test_main_unpack_without_secret_fails(tmp_path, monkeypatch):
    monkeypatch.delenv(cd.SECRET_NAME, raising=False)
    assert cd.main(["unpack", str(tmp_path)]) == 1
