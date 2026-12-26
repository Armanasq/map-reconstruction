"""The run command and the data list: they must agree with the records and folders they speak about."""
import json
import re
from pathlib import Path

import pytest

from labs.commands import CHAPTERS
from labs.run import agree, compare, duration, seconds, value
from recon3d import datafiles

ROOT = Path(__file__).resolve().parents[1]


def test_every_chapter_has_a_command_whose_module_exists():
    assert list(CHAPTERS) == list(range(1, 43))
    for row in CHAPTERS.values():
        for call in row["short"] + row["full"]:
            module = call.split()[0]
            assert (ROOT / (module.replace(".", "/") + ".py")).exists(), module


def test_every_published_value_and_time_can_be_read(monkeypatch):
    monkeypatch.chdir(ROOT)
    for n, row in CHAPTERS.items():
        for mode, ref, keys in (("smoke", row["ref"], row["keys"]), ("full", row["full_ref"], row["full_keys"])):
            if ref is None:
                assert row["note"], n
                continue
            record = json.loads(Path(ref.format(m=mode)).read_text())
            assert keys, n
            for path, *_ in keys:
                float(value(record, path))
        assert seconds(row, "full") is not None or row["note"], n


def test_a_key_with_slashes_and_a_list_index():
    assert value({"a/b": [{"c": 3}], "a": 1}, "a/b/0/c") == 3
    with pytest.raises(KeyError):
        value({"a": 1}, "b")


def test_compare_sees_a_wrong_value(tmp_path, capsys):
    ref, out = tmp_path / "ref.json", tmp_path / "out.json"
    ref.write_text('{"x": 2.0}')
    row = dict(out=str(out), ref=str(ref), keys=[("x", "a value", 1, "m", 1e-6)], note="")
    assert not compare(row, "smoke")  # nothing written yet
    out.write_text('{"x": 2.000001}')
    assert compare(row, "smoke")
    out.write_text('{"x": 2.1}')
    assert not compare(row, "smoke") and "DIFFERS" in capsys.readouterr().out
    assert agree(0.0, 0.0, 1e-6) and not agree(1e-3, 0.0, 1e-6)


def test_durations():
    assert [duration(s) for s in (None, 0.3, 59, 600, 7200)] == ["", "< 1 s", "59 s", "10 min", "2.0 h"]


def test_the_data_list_is_complete_and_sees_a_damaged_file(tmp_path):
    files = datafiles.files()
    assert len({f["path"] for f in files}) == len(files)
    for f in files:
        assert re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) and f["bytes"] > 0 and f["use"]
        assert f["chapters"] and set(f["chapters"]) <= set(range(1, 43))
    (tmp_path / "a").write_bytes(b"abc")
    entry = dict(path="a", bytes=3, sha256="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")  # FIPS 180-2, B.1
    assert datafiles.state(entry, tmp_path, hashes=True) == "whole"
    (tmp_path / "a").write_bytes(b"abd")
    assert datafiles.state(entry, tmp_path) == "whole" and datafiles.state(entry, tmp_path, hashes=True) == "other content"
    (tmp_path / "a").write_bytes(b"ab")
    assert datafiles.state(entry, tmp_path).startswith("size")
    assert datafiles.state(dict(entry, path="b"), tmp_path) == "missing"
