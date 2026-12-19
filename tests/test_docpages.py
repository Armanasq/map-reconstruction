"""ChapterDoc: a chapter split into pages reads and writes back as one text."""
import shutil
from pathlib import Path
import pytest
from recon3d.docpages import ChapterDoc

DOCS = Path(__file__).resolve().parents[1] / "docs"


def chapters():
    return sorted(p.name for p in DOCS.glob("[0-9][0-9]-*") if p.is_dir())


@pytest.mark.parametrize("slug", chapters())
def test_round_trip_is_identity(tmp_path, slug):
    shutil.copytree(DOCS / slug, tmp_path / slug)
    before = {p.name: p.read_bytes() for p in (tmp_path / slug).glob("*.qmd")}
    d = ChapterDoc(slug, tmp_path); d.write_text(d.read_text())
    assert {p.name: p.read_bytes() for p in (tmp_path / slug).glob("*.qmd")} == before


def test_fill_touches_only_the_page_with_the_marker(tmp_path):
    (tmp_path / "99-x").mkdir()
    (tmp_path / "99-x/a.qmd").write_text("one\n")
    (tmp_path / "99-x/b.qmd").write_text("x\n<!-- generated:t -->\nold\n<!-- /generated:t -->\ny")
    d = ChapterDoc("99-x", tmp_path)
    d.write_text(d.read_text().replace("old", "new"))
    assert (tmp_path / "99-x/a.qmd").read_text() == "one\n"
    assert (tmp_path / "99-x/b.qmd").read_text() == "x\n<!-- generated:t -->\nnew\n<!-- /generated:t -->\ny"


def test_a_lost_separator_is_refused(tmp_path):
    (tmp_path / "99-x").mkdir(); (tmp_path / "99-x/a.qmd").write_text("a"); (tmp_path / "99-x/b.qmd").write_text("b")
    d = ChapterDoc("99-x", tmp_path)
    with pytest.raises(ValueError):
        d.write_text(d.read_text().replace("<!-- page:b.qmd -->\n", ""))
