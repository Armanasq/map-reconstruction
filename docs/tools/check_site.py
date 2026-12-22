"""Check the rendered site: run after `quarto render` in docs/.

    python docs/tools/check_site.py docs

S1 every URL the course has published keeps a page: /, /setup/, /toc/ and /NN-slug/ for every chapter folder
S2 every internal href and src resolves to a file, and an anchor on another page exists there
S3 every old in-page anchor listed in assets/redirects.json leads to a page (and anchor) that exists
S4 no page shows a reference that Quarto could not resolve (?@name)
Exit status 1 if any check fails.
"""
import json, re, sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse, unquote

D = Path(sys.argv[1] if len(sys.argv) > 1 else "docs"); SITE = D / "_site"; ok = True
ROOT = urlparse(re.search(r"site-url: *(\S+)", (D / "_quarto.yml").read_text())[1]).path
chapters = sorted(p.name for p in SITE.glob("[0-9][0-9]-*") if p.is_dir())
miss = [s for s in ["", "setup", "toc"] + chapters if not (SITE / s / "index.html").exists()]
print("S1", "PASS" if not miss else "FAIL", len(chapters), "chapters", miss); ok &= not miss


class Page(HTMLParser):
    def __init__(self):
        super().__init__(); self.refs = []; self.ids = set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.add(a["id"])
        self.refs += [a[k] for k in ("href", "src") if a.get(k)]


pages = {}
for f in SITE.rglob("*.html"):
    pages[f.resolve()] = p = Page(); p.feed(f.read_text(errors="replace"))
bad = []
for f, p in pages.items():
    for r in p.refs:
        u = urlparse(r)
        if u.scheme or r.startswith(("mailto:", "data:", "javascript:", "//")) or not (u.path or u.fragment):
            continue
        # 404.html is served at any depth, so Quarto writes its links from the root of the site
        t = (SITE / unquote(u.path)[len(ROOT):]).resolve() if u.path.startswith(ROOT) else (f.parent / unquote(u.path)).resolve() if u.path else f
        if t.is_dir():
            t = t / "index.html"
        if not t.exists():
            bad.append((str(f.relative_to(SITE.resolve())), r))
        elif u.fragment and t in pages and u.fragment not in pages[t].ids and not u.fragment.startswith(("fn", "ref-", "quarto")):
            bad.append((str(f.relative_to(SITE.resolve())), r))
print("S2", "PASS" if not bad else "FAIL", len(pages), "pages", bad[:20]); ok &= not bad
red = json.loads((D / "assets/redirects.json").read_text()); rb = []
for slug, m in red.items():
    if slug not in chapters:
        continue                      # chapter not published yet
    for anchor, to in m.items():
        path, _, frag = to.partition("#"); t = (SITE / slug / path).resolve()
        if t not in pages or (frag and frag not in pages[t].ids):
            rb.append((slug, anchor, to))
print("S3", "PASS" if not rb else "FAIL", sum(len(m) for s, m in red.items() if s in chapters), "anchors", rb[:20]); ok &= not rb
lost = sorted({str(f.relative_to(SITE.resolve())) for f in pages if re.search(r"\?@[a-z]+-", f.read_text(errors="replace"))})
print("S4", "PASS" if not lost else "FAIL", len(lost), "pages with an unresolved reference", lost[:10]); ok &= not lost
sys.exit(0 if ok else 1)
