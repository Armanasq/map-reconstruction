"""Printed tables folded for phones (docs/tools/fold.py): against tables folded by hand, and the rule that nothing is lost."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "tools"))
import fold  # noqa: E402


def test_folds_under_a_heading_as_by_hand():
    rows = ["method      median     90 %     99 %      max",
            "nearest    12.5 cm  30.1 cm  41.0 cm  77.7 cm",
            "plane       3.4 cm   9.9 cm  12.0 cm  15.5 cm"]
    assert fold.fold(rows, 28) == ["method    median     90 %",
                                   "nearest  12.5 cm  30.1 cm",
                                   "plane     3.4 cm   9.9 cm",
                                   "",
                                   "method      99 %      max",
                                   "nearest  41.0 cm  77.7 cm",
                                   "plane    12.0 cm  15.5 cm"]


def test_no_number_loses_its_name():
    rows = ["range   width of the beam at an angle of", "           30 degrees      60 degrees", "   5       3.0 cm          9.1 cm", "  10       6.0 cm         18.1 cm"]
    assert fold.fold(rows, 24) is None                                  # the name over both columns has no gap to cut at
    rows = ["          images  points miss(px) path(cm)", "quadratic     39   7,855     0.44      0.7", "linear        78   8,120     0.45      0.6"]
    out = fold.fold(rows, 30)
    assert out is None or all(l.index("0.7") > l.index("quadratic") + 9 and "path(cm)" in "".join(out[:3]) for l in out if "0.7" in l)


def test_rows_with_equal_first_words_keep_a_second_column():
    rows = ["image  planes   best plane   with parabola", "  300      64         4.4%            3.3%", "  300     192         3.4%            2.8%"]
    blocks = "\n".join(fold.fold(rows, 30)).split("\n\n")
    assert len(blocks) == 2 and all("64" in b and "192" in b for b in blocks)


def test_without_a_heading_a_row_goes_on_below_itself():
    rows = ["one pose           median 35.2 mm from the survey, 58% within 5 cm", "a pose per return  median 15.8 mm from the survey, 93% within 5 cm"]
    assert fold.fold(rows, 40) == ["one pose", "    median 35.2 mm from the survey,", "    58% within 5 cm",
                                   "a pose per return", "    median 15.8 mm from the survey,", "    93% within 5 cm"]


def test_a_table_that_fits_is_left_alone():
    rows = ["a  1", "b  2"]
    assert fold.fold(rows) == rows


def test_a_path_is_divided_and_a_long_word_gives_up():
    rows = ["  2.7 MB  processed/trajectory/of/the/colmap/run.txt", " 11.4 MB  processed/a.txt"]
    out = fold.fold(rows, 30)
    assert max(map(len, out)) <= 30 and "".join("".join(out).split()) == "".join("".join(rows).split())
    assert fold.fold(["x  " + "y" * 60, "z  " + "y" * 60], 30) is None


def test_a_long_name_alone_over_its_column_goes_on_two_lines():
    rows = ["band   weight just behind the wall, share of the readings", "   1            0.61", "   2            0.77"]
    out = fold.fold(rows, 30)
    assert max(map(len, out)) <= 30 and out[0].startswith("band  weight just behind") and " ".join(" ".join(out[:-2]).split()) == " ".join(rows[0].split())
    assert [l.split() for l in out[-2:]] == [["1", "0.61"], ["2", "0.77"]]


def test_the_words_of_a_label_stay_together():
    rows = ["                     end off by     up residual     points", "levelled once        2.9   0.15   1.90      1.5     12,000", "levelled twice       2.8   0.14   1.80      1.4     12,000"]
    assert all("levelled  " not in l for l in fold.fold(rows, 40))


def test_two_columns_under_one_name_stay_together():
    rows = ["walk              VILENS-SLAM        HBA          COLMAP", "keble-02           0.06 0.063     0.11 0.113     0.05 0.047", "keble-03           0.14 0.141     0.12 0.121     0.05 0.045"]
    out = "\n".join(fold.fold(rows, 40)); blocks = out.split("\n\n")
    for name, pair in (("VILENS-SLAM", "0.06 0.063"), ("HBA", "0.11 0.113"), ("COLMAP", "0.05 0.047")):
        assert any(name in b and pair in b for b in blocks), out
