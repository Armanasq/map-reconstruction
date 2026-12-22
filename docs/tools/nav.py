"""Give every rendered page the course navigator. Quarto runs this after rendering (project.post-render in _quarto.yml).

Quarto writes the whole sidebar tree (about 500 links, 160 KB) into every page and the Coursebook template hides it. This script reads
that tree, takes it out, and puts in its place a navigator that holds what a reader on this page needs: the stage of the
pipeline, the chapter with its neighbours, the chapter's pages with the headings of this one, and the list of all chapters.
It is plain HTML, so it works without JavaScript; assets/nav.js adds progress, resuming and the small-screen panel.
Running it twice changes nothing. Standard library only.
"""
import html, os, re, sys
from html.parser import HTMLParser
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]; SITE = DOCS / "_site"

# The stages of a reconstruction, in the order data flows through them, and the chapters that build each one.
STAGES = [("Data", "read, calibrate and time the sensors"), ("Poses", "where the sensor was"), ("Map", "points in one frame"),
          ("Surface", "geometry from points"), ("Score", "how far from the truth")]
STAGE_OF = {}
for n in range(1, 43):
    STAGE_OF[n] = ((6 <= n <= 11 and [0]) or (n in (12, 13, 41, 42) and [4]) or (n in (14, 15, 38) and [2]) or (16 <= n <= 25 and [3])
                   or (26 <= n <= 33 and [1]) or (34 <= n <= 36 and [3]) or (n == 37 and [2, 3]) or (n == 39 and [1, 2])
                   or (n == 40 and [0, 1, 2, 3, 4]) or [])
FIRST = [10, 26, 14, 16, 12]                                   # where each stage's link leads


class Tree(HTMLParser):
    """The sidebar as [part, [chapter, href, [page, href] ...] ...]; depth is the nesting of <ul>."""
    def __init__(self):
        super().__init__(); self.depth = 0; self.href = None; self.grab = False; self.items = []; self.text = ""

    def handle_starttag(self, tag, attrs):
        a = dict(attrs); c = a.get("class") or ""
        if tag == "ul":
            self.depth += 1
        if tag in ("a", "button") and "sidebar-item-text" in c:
            self.href = a.get("href")
        if tag == "span" and "menu-text" in c:
            self.grab, self.text = True, ""

    def handle_data(self, d):
        if self.grab:
            self.text += d

    def handle_endtag(self, tag):
        if tag == "ul":
            self.depth -= 1
        if tag == "span" and self.grab:
            self.grab = False; self.items.append((self.depth, " ".join(self.text.split()), self.href))


def element(t, start, tag="nav"):
    """End index of the element that opens at start, counting nested elements of the same name."""
    d = 0
    for m in re.compile(rf"<(/?){tag}\b").finditer(t, start):
        d += -1 if m[1] else 1
        if d == 0:
            return t.index(">", m.start()) + 1
    raise ValueError(f"unclosed <{tag}>")


def course(sidebar):
    p = Tree(); p.feed(sidebar); parts, top = [], []
    for depth, text, href in p.items:
        if depth == 1 and href:
            top.append((text, href))
        elif depth == 1:
            parts.append((text, []))
        elif depth == 2:
            parts[-1][1].append((text, href, []))
        else:
            parts[-1][1][-1][2].append((text, href))
    return top, parts


esc = lambda s: html.escape(s, quote=True)
MINOR = {"exercises": "Exercises", "references": "References", "state-of-this-chapter": "State", "run-it-yourself": "Run it"}


def navigator(top, parts, here, toc):
    chapters = [(part, c) for part, cs in parts for c in cs]
    folder = here.split("/")[0]; k = next((i for i, (_, c) in enumerate(chapters) if c[1].split("/")[-2] == folder), None)
    num = int(folder[:2]) if k is not None else None
    crumb, o = [], ['<div class="cn" id="cn"><nav aria-label="Course">', '<a class="cn-back" hidden></a>']
    if k is not None:
        part, (name, href, pages) = chapters[k]; on = STAGE_OF[num]
        o.append('<ol class="cn-pipe" aria-label="Stages of a reconstruction, in the order data flows">')
        for i, (s, note) in enumerate(STAGES):
            target = next(c[1] for _, c in chapters if c[1].split("/")[-2].startswith(f"{FIRST[i]:02d}-"))
            o.append(f'<li{" class=on" if i in on else ""}><a href="{esc(target)}" title="{esc(note)}">{s}'
                     + ('<span class="visually-hidden"> (this chapter)</span>' if i in on else "") + "</a></li>")
        o.append("</ol>")
        if not on:
            o.append('<p class="cn-note">Foundations, used by every stage</p>')
        near = lambda j, word, arrow: (f'<a class="cn-step" href="{esc(chapters[j][1][1])}" aria-label="{word} chapter: {esc(chapters[j][1][0])}" '
                                       f'title="{esc(chapters[j][1][0])}">{arrow}</a>' if 0 <= j < len(chapters) else '<span class="cn-step"></span>')
        cur = here.endswith("/index.html")
        n_, title = name.split(". ", 1)
        o.append(f'<div class="cn-chap">{near(k - 1, "Previous", "&larr;")}<a class="cn-title" href="{esc(href)}"{" aria-current=page" if cur else ""}>'
                 f'<span class="cn-n">{n_}</span> {esc(title)}</a>{near(k + 1, "Next", "&rarr;")}</div>')
        if cur and toc:
            o.append(toc)
        o.append('<ul class="cn-pages">'); minor = []; file = here.split("/")[-1]; label = None
        for text, h in pages:
            f = h.split("/")[-1]; stem = f[:-5]; is_here = f == file
            label = text if is_here else label
            attr = ' aria-current="page"' if is_here else ""
            if stem in MINOR:
                minor.append(f'<a href="{esc(h)}"{attr}>{MINOR[stem]}</a>'); minor += [toc] if is_here and toc else []; continue
            m = re.match(r"(\d+\.\d+)\s+(.*)", text)
            if m:
                tag, words = m[1], m[2]
            else:                                              # by file name: titles are free to change
                tag = "Look" if stem.startswith("02-") else "Build" if stem.startswith("00-") else "Lab" if stem.startswith("lab") or stem == "the-lab" else "Test" if re.match(r"01-\D", stem) else ""
                words = re.sub(r"^(Hands-on|Engineering|Lab): *", "", text); words = words[0].upper() + words[1:]
            shown = f'<span class="cn-n">{tag}</span> {esc(words)}'
            o.append(f'<li><a href="{esc(h)}"{attr}>{shown}</a>{toc if is_here else ""}</li>')
        o.append("</ul>")
        if minor:
            o.append('<p class="cn-minor">' + " ".join(minor) + "</p>")
        crumb = [(part, None), (f"{n_}. {title}", href if not cur else None)] + ([(label, None)] if label else [])
    elif toc:
        o.append(toc)
    o.append(f'<details class="cn-all"{"" if k is not None else " open"}><summary>All chapters</summary><ul class="cn-top">')
    o += [f'<li><a href="{esc(h)}">{esc(t_)}</a></li>' for t_, h in top]
    o.append("</ul>")
    for part, cs in parts:
        o.append(f'<h2 class="cn-part">{esc(part)}</h2><ul>')
        for name, h, _ in cs:
            n_, title = name.split(". ", 1); same = k is not None and h == chapters[k][1][1]
            o.append(f'<li{" class=cur" if same else ""} data-ch="{esc(h.split("/")[-2])}"><a href="{esc(h)}"><span class="cn-n">{n_}</span> {esc(title)}</a></li>')
        o.append("</ul>")
    o.append("</details></nav></div>")
    trail = '<nav class="cn-crumb" aria-label="Breadcrumb"><ol>' + "".join(
        "<li>" + (f'<a href="{esc(h)}">{esc(t_)}</a>' if h else f"<span>{esc(t_)}</span>") + "</li>" for t_, h in crumb) + "</ol></nav>" if crumb else ""
    pages_n = len([1 for _ in chapters[k][1][2]]) + 1 if k is not None else 0
    return "\n".join(o), trail, pages_n


def describe(t):
    """An image without a text alternative gets its caption's first sentence. A written one (fig-alt) is better and stays."""
    def fix(m):
        fig = m[0]; cap = re.search(r"<figcaption[^>]*>(.*?)</figcaption>", fig, re.S)
        if not cap:
            return fig
        words = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", cap[1])).split()); words = esc(re.split(r"(?<=[a-z\)])\. ", words)[0][:220])
        return re.sub(r"<img (?![^>]*\balt=\"[^\"]+\")", lambda k: f'<img alt="{words}" ', re.sub(r'(<img [^>]*?) alt=""', r"\1", fig))
    return re.sub(r"<figure\b(?:(?!<figure\b).)*?</figure>", fix, t, flags=re.S)


def rewrite(path):
    t = path.read_text(encoding="utf-8")
    if 'id="cn"' in t or '<nav id="quarto-sidebar"' not in t:
        return False
    i = t.index('<nav id="quarto-sidebar"'); j = element(t, i); side = t[i:j]
    toc = ""
    m = re.search(r'<nav id="TOC"[^>]*>', t)
    if m:
        e = element(t, m.start()); toc = t[m.start():e]
        if m.start() > j or e < i:                             # outside the sidebar: take it out of the page as well
            t = t[:m.start()] + t[e:]; i = t.index('<nav id="quarto-sidebar"'); j = element(t, i); side = t[i:j]
        toc = re.sub(r'<h2 id="toc-title">.*?</h2>', "", toc)
    here = path.relative_to(SITE).as_posix()
    top, parts = course(side)
    nav, trail, n = navigator(top, parts, here, toc)
    tools = re.search(r'<div class="sidebar-tools-main">.*?</div>', side, re.S)
    # kept hidden: the template's script moves the colour switch and the search box from here into the page head
    keep = '<nav id="quarto-sidebar" hidden aria-hidden="true">' + (tools[0] if tools else "") + '<div id="quarto-search" title="Search"></div></nav>'
    t = t[:i] + keep + nav + t[j:]
    root = "../" * here.count("/")
    head = f'<link rel="stylesheet" href="{root}assets/nav.css"><script>document.documentElement.classList.add("cn-js")</script>'
    t = t.replace("</head>", head + "</head>", 1)
    t = t.replace('<nav class="cb-head-nav" aria-label="Course">', trail + '<nav class="cb-head-nav" aria-label="Tools">', 1)
    t = t.replace('<header class="cb-head"', '<header class="cb-head" data-pages="%d"' % n, 1)
    t = t.replace("</body>", f'<script src="{root}assets/nav.js" data-root="{root}"></script></body>', 1)
    path.write_text(describe(t), encoding="utf-8")
    return True


def main():
    given = [Path(p) for p in (sys.argv[1:] or os.environ.get("QUARTO_PROJECT_OUTPUT_FILES", "").split("\n")) if p]
    files = [(p if p.is_absolute() else Path.cwd() / p) for p in given] or list(SITE.rglob("*.html"))
    done = sum(rewrite(f.resolve()) for f in files if f.suffix == ".html" and "site_libs" not in f.parts)
    print(f"navigator: {done} of {len(files)} pages")


if __name__ == "__main__":
    main()
