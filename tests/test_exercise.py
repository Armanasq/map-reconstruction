"""recon3d/exercise.py: what counts as agreement."""
from recon3d.exercise import compare


def test_a_number_that_is_missing_or_not_a_number_does_not_agree(capsys):
    row = lambda mine: [("x", mine, 1.0, 0.1, "m")]
    assert compare(row(1.05)) and compare(row(0.95)) and not compare(row(1.2))
    assert not compare(row(None)) and not compare(row(float("nan")))
    capsys.readouterr()
    assert not compare(row(1.0) + row(None))
    out = capsys.readouterr().out
    assert "1 agree, 0 differ, 1 not run" in out and "DIFFER" not in out
    assert "1 of 2 differ" in (compare(row(1.0) + row(2.0)), capsys.readouterr().out)[1]
