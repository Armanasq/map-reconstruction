"""A chapter's text, spread over one page per section, read and written as one document.

The chart scripts of the labs fill blocks marked <!-- generated:NAME --> ... <!-- /generated:NAME --> in their
chapter. Since the course moved to one page per section (docs/NN-slug/*.qmd), a block can sit in any page.
ChapterDoc joins the pages with a separator line per page; write_text splits on those lines again, so a script that
replaces text between markers writes every page back in place.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEP = "<!-- page:{} -->"


class ChapterDoc:
    def __init__(self, slug, docs=ROOT / "docs"):
        self.dir = Path(docs) / slug
        if not self.dir.is_dir():
            raise FileNotFoundError(self.dir)

    def pages(self):
        return sorted(self.dir.glob("*.qmd"))

    def read_text(self):
        return "\n".join(SEP.format(p.name) + "\n" + p.read_text() for p in self.pages())

    def write_text(self, text):
        parts = re.split(r"^<!-- page:([^ ]+) -->\n", text, flags=re.M)
        names = [p.name for p in self.pages()]
        got = parts[1::2]
        if parts[0] or got != names:
            raise ValueError(f"page separators changed: {got} against {names}")
        for name, body in zip(got, parts[2::2]):
            body = body[:-1] if body.endswith("\n") and name != got[-1] else body
            if (self.dir / name).read_text() != body:
                (self.dir / name).write_text(body)

    def __str__(self):
        return str(self.dir)
