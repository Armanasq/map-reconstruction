"""Give every rendered page the course navigator. Quarto runs this after rendering (project.post-render in _quarto.yml).

Quarto writes the whole sidebar tree (about 500 links, 160 KB) into every page and the Coursebook template hides it. This script reads
that tree, takes it out, and puts in its place a navigator that holds what a reader on this page needs: the chapter, its pages
with the headings of this one, the neighbouring chapters, and the list of all chapters. The same pass builds the links at the
page end and the footer, turns every "Chapter 12" and "Section 18.4" in the text into a link, keeps numbers with their units,
lets table columns follow their contents, and gives each page a title of its own for browser tabs and the search.
It is plain HTML, so it works without JavaScript; assets/nav.js adds progress, resuming and the small-screen panel.
Running it twice changes nothing. Standard library only.
"""
import html, json, os, re, sys, urllib.parse
from html.parser import HTMLParser
from pathlib import Path

import fold                                                        # printed tables folded for a phone
import phone                                                       # charts laid out again for a phone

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
MINOR = ("exercises", "references", "state-of-this-chapter", "run-it-yourself")
stem = lambda h: h.split("/")[-1][:-5]
folder = lambda h: h.split("/")[-2]


def find(parts, here):
    """The chapters in order, and the position of this page's chapter among them (None outside the chapters)."""
    chapters = [c for _, cs in parts for c in cs]
    return chapters, next((i for i, c in enumerate(chapters) if folder(c[1]) == here.split("/")[0]), None)


def entry(text, h, attr="", more=""):
    """One row of the list: a section with its number, or a page known by its name."""
    m = re.match(r"(\d+\.\d+)\s+(.*)", text)
    inner = f'<span class="cn-n">{m[1]}</span> <span>{esc(m[2])}</span>' if m else f"<span>{esc(text)}</span>"
    return f'<li{"" if m else " class=cn-named"}><a href="{esc(h)}"{attr}>{inner}</a>{more}</li>'


def short_name(label, n):
    """What the head of a phone says about this page: a name that is never cut. A title that does not fit beside its number is left out."""
    m = re.match(r"(\d+\.\d+)\s+(.*)", label or ""); word = (label or "").split(":")[0]
    words = (m[1], m[2]) if m else (f"Chapter {n}", "") if not label else (f"Chapter {n}", {"Run the lab": "Run"}.get(word, word))
    return f'<span class="cn-short" aria-hidden="true"><span>{esc(words[0])}</span>' + (f" <span>{esc(words[1])}</span>" if words[1] else "") + "</span>"


def contents(toc, t):
    """The headings of this page, and between them the benches, which are what a reader does on it. Quarto's script would mark a
    heading as current 200 px before it is reached; without the class it looks for, assets/nav.js does that."""
    toc = re.sub(r'<h2 id="toc-title">.*?</h2>', "", toc); toc = re.sub(r'<div class="toc-actions">.*?</div>', "", toc, flags=re.S)
    toc = re.sub(r'<nav id="TOC"[^>]*>', '<nav id="TOC" role="doc-toc" aria-label="On this page">', toc).replace(' class="collapse"', "").replace("nav-link active", "nav-link")
    for m in re.finditer(r'<section class="bench"[^>]*?aria-labelledby="([^"]+)"[^>]*>\s*<h3[^>]*>(.*?)</h3>', t, re.S):
        row = f'<li class="cn-bench"><a href="#{m[1]}" class="nav-link" data-scroll-target="#{m[1]}">{re.sub(r"<[^>]+>", "", m[2])}</a></li>'
        toc = toc or '<nav id="TOC" role="doc-toc" aria-label="On this page"><ul></ul></nav>'
        before = [a for a in re.finditer(r'<li[^>]*><a href="#([^"]+)"[^>]*>.*?</a>(</li>)?', toc, re.S) if 0 <= t.find(f' id="{a[1]}"') < m.start()]      # an entry with entries of its own has no </li> here
        at = before[-1].end() if before else toc.index("<ul", 1); at = at if before and before[-1][2] else toc.index(">", at) + 1
        toc = toc[:at] + row + toc[at:]
    return toc


def navigator(top, parts, here, toc):
    chapters, k = find(parts, here); phone = ""; crumb, o = [], ['<div class="cn" id="cn"><nav aria-label="Course">', '<a class="cn-back" hidden></a>',
                '<p class="cn-quick">' + " ".join(f'<a href="{esc(h)}">{esc(t_)}</a>' for t_, h in top[:5]) + "</p>"]  # the reference pages are in the full list below
    if k is not None:
        name, href, pages = chapters[k]; cur = here.endswith("/index.html"); n_, title = name.split(". ", 1)
        o.append(f'<a class="cn-title" href="{esc(href)}"{" aria-current=page" if cur else ""}><span class="cn-n">{n_}</span> <span>{esc(title)}</span></a>'
                 '<p class="cn-count" hidden></p>')
        main, minor, label = [], [], None
        for text, h in pages:
            is_here = h.split("/")[-1] == here.split("/")[-1]; label = text if is_here else label
            (minor if stem(h) in MINOR else main).append(entry(text, h, ' aria-current="page"' if is_here else "", toc if is_here else ""))
        o.append('<ul class="cn-pages">' + "\n".join(main) + "</ul>")
        if minor:
            o.append('<ul class="cn-pages cn-minor">' + "\n".join(minor) + "</ul>")
        near = [(w, chapters[q]) for w, q in (("Previous", k - 1), ("Next", k + 1)) if 0 <= q < len(chapters)]
        o.append('<ul class="cn-pages cn-near">' + "".join(
            f'<li class="cn-named"><a href="{esc(c[1])}"><span><span class="cn-word">{w} chapter</span> {esc(c[0])}</span></a></li>' for w, c in near) + "</ul>")
        crumb = [(name, None if cur else href)] + ([(label, None)] if label else []); phone = short_name(label, n_)
    elif toc:
        o.append('<h2 class="cn-part">On this page</h2>' + toc)
    o.append(f'<details class="cn-all"{"" if k is not None else " open"}><summary>All chapters</summary><ul class="cn-top">')
    o += [f'<li><a href="{esc(h)}"{" aria-current=page" if h.split("../")[-1] == here else ""}>{esc(t_)}</a></li>' for t_, h in top]
    o.append("</ul>")
    for part, cs in parts:
        o.append(f'<h2 class="cn-part">{esc(part)}</h2><ul>')
        for name, h, pages in cs:
            n_, title = name.split(". ", 1); same = k is not None and h == chapters[k][1]
            count = 1 + sum(stem(q) not in ("references", "state-of-this-chapter") for _, q in pages)
            o.append(f'<li{" class=cur" if same else ""} data-ch="{esc(folder(h))}" data-n="{count}"><a href="{esc(h)}"><span class="cn-n">{n_}</span> <span>{esc(title)}</span></a></li>')
        o.append("</ul>")
    o.append("</details></nav></div>")
    trail = '<nav class="cn-crumb" aria-label="Breadcrumb"><ol>' + "".join(
        "<li>" + (f'<a href="{esc(h)}">{esc(t_)}</a>' if h else f"<span>{esc(t_)}</span>") + "</li>" for t_, h in crumb) + f"</ol>{phone}</nav>" if crumb else ""
    return "\n".join(o), trail


def pipeline(num, chapters):
    """On a chapter's first page: which stage of a reconstruction it belongs to."""
    on = STAGE_OF[num]; o = []
    for i, (s, note) in enumerate(STAGES):
        target = next(c[1] for c in chapters if folder(c[1]).startswith(f"{FIRST[i]:02d}-"))
        o.append(f'<li{" class=on" if i in on else ""}><a href="{esc(target)}">{s}</a><span>{esc(note)}</span></li>')
    words = " and ".join(STAGES[i][0].lower() for i in on) if len(on) < 5 else "all five"
    say = f'This chapter works on the stage{"s" if len(on) > 1 else ""}: {words}' if on else "This chapter is a foundation that every stage uses"
    return f'<div class="cn-pipe"><p>{say}</p><ol aria-label="Stages of a reconstruction, in the order data flows">' + "".join(o) + "</ol></div>"


def page_end(parts, here):
    """Links to the page before and after, in reading order; where the chapter changes, they name the chapter."""
    chapters, k = find(parts, here)
    order = []
    for name, h, pages in chapters:
        order.append((name, h, name, True)); order += [(text, q, name, False) for text, q in pages]
    at = next((i for i, x in enumerate(order) if x[1].split("../")[-1] == here or (k is not None and x[1].split("/")[-2:] == here.split("/"))), None)
    if at is None:
        return ""
    o = []
    for word, cls, q in (("Previous", "prev", at - 1), ("Next", "next", at + 1)):
        if not 0 <= q < len(order):
            continue
        text, h, name, first = order[q]; other = name != order[at][2]
        small = f"{word} chapter" if other and first else f"{word}: end of Chapter {name.split('.')[0]}" if other else word
        o.append(f'<a class="cn-{cls}" rel="{cls}" href="{esc(h)}"><span class="cn-word">{small}</span><span class="cn-to">{esc(text)}</span></a>')
    return '<nav class="page-navigation" aria-label="Page">' + "".join(o) + "</nav>"


SKIP = {"a", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "code", "script", "style", "svg", "button", "summary", "label", "option", "title", "textarea"}
UNIT = r"(?:mm²|cm²|km²|m²|cm³|m³|nm|µm|mm|cm|dm|km|m|ns|µs|ms|s|min|h|dB|Hz|kHz|MHz|GHz|kB|MB|GB|TB|KiB|MiB|GiB|rad|mrad|px|pixels|kg|W|V|K|%|°|°/s|m/s|points|returns|sweeps)"
REF = re.compile(r"\b(Chapter|Section)[ \u00a0\n](\d{1,2})(?:\.(\d{1,2}))?(?![\d.]*\d)")
OUTSIDE = re.compile(r"(?i)(handbook|textbook|manual|szeliski|bishop|hartley|barfoot|thrun|et al\.|paper|thesis|specification|dissertation)[^.;]{0,60}$")


def text_pass(t, here, targets, missing):
    """Everything done to running text inside <main>: links for chapter and section numbers, and spaces that must not break."""
    i, j = t.find("<main"), t.find("</main>")
    if i < 0:
        return t
    figures, seen = set(), set()

    def name(m):                                               # captions get an address, so that a mention can lead to its figure
        k = re.match(r"\s*(?:<[^>]+>\s*)*Figure(?:&nbsp;|\s)(\d+(?:\.\d+)?)", m[2])
        if not k or k[1] in figures:
            return m[0]
        figures.add(k[1]); return f'<figcaption id="figure-{k[1]}"{re.sub(r" id=.[^ >]*", "", m[1])}>{m[2]}'
    t = re.sub(r"<figcaption([^>]*)>(.{0,200})", name, t, flags=re.S); j = t.find("</main>"); open_ = set()
    out, depth, cited = [], {}, 0; own = here.split("/")[0][:2]; before = ""
    for piece in re.split(r"(<!--.*?-->|<[^>]+>)", t[i:j], flags=re.S):
        if piece.startswith("<"):
            m = re.match(r"<(/?)([a-zA-Z][\w-]*)", piece)
            if m and m[2].lower() in SKIP and not piece.endswith("/>"):
                depth[m[2].lower()] = depth.get(m[2].lower(), 0) + (-1 if m[1] else 1)
            if m and m[2] == "figcaption":
                (open_.discard if m[1] else open_.add)("figcaption")
            if m and m[2] == "span":
                cited = cited + 1 if (cited and not m[1]) or 'class="citation"' in piece else max(0, cited - bool(m[1])) if cited else 0
            if m and m[2].lower() in ("p", "li", "td", "div"):
                before = ""
            out.append(piece); continue
        if re.match(r"\s*\\[(\[]", piece):                          # a formula: its spaces are its own
            out.append(piece); before += piece; continue
        if out[-1:] == ["</span>"] and out[-2:-1] and re.search(r"\\\)$", out[-2]):
            piece = re.sub(rf"^ (?={UNIT}(?![\w]))", "\u00a0", piece)      # the unit after a formula stays with it
        if depth.get("a") and not any(v > 0 for k, v in depth.items() if k != "a"):
            piece = re.sub(r"\b(Chapter|Section|Figure|Table|Equation)[ \n](?=\d)", "\\1\u00a0", piece)
        if not piece.strip() or any(v > 0 for v in depth.values()):
            out.append(piece); before += piece; continue

        def link(m):
            words = m[0].replace(" ", "\u00a0").replace("\n", "\u00a0"); n = int(m[2])
            if m[1] == "Section" and (not m[3] or here.endswith("/references.html")) or cited or OUTSIDE.search((before + piece[:m.start()])[-90:]):
                return words
            h = targets.get((n, int(m[3])) if m[3] else n)
            if not h:
                missing.append((here, m[0])); return words
            return words if h == here or (not m[3] and f"{n:02d}" == own) else f'<a class="cn-ref" href="{"../" * here.count("/")}{h}">{words}</a>'
        done = REF.sub(link, piece)
        done = re.sub(rf"(?<![\w.])([\d.,]*\d) (?={UNIT}(?![\w]))", "\\1\u00a0", done)
        done = re.sub(r"(?<=\S) ± (?=[\d.])", "\u00a0±\u00a0", done)
        done = re.sub(r"\b(Figure|Table|Eq\.|Eqs\.|Step|Listing) (?=\d)", "\\1\u00a0", done)
        done = re.sub(r"\bFigure\u00a0(\d+(?:\.\d+)?)(?![\d.]*\d)", lambda m: f'<a class="cn-ref" href="#figure-{m[1]}">{m[0]}</a>' if m[1] in figures and "figcaption" not in open_ else m[0], done)
        out.append(done); before += piece
    return t[:i] + "".join(out) + t[j:]


def tables(t):
    """Columns as wide as their contents ask (Quarto fixes them by the dashes in the source), and a true minus sign."""
    def fix(m):
        x = re.sub(r"<colgroup>.*?</colgroup>", "", m[0], flags=re.S)
        x = re.sub(r"(<td[^>]*>\s*)-(?=\d)", "\\1\u2212", x)
        rows = [re.findall(r"<t([dh])\b([^>]*)>(.*?)</t\1>", r_, re.S) for r_ in re.findall(r"<tr[^>]*>(.*?)</tr>", x, re.S)]; body = [r_ for r_ in rows if r_ and r_[0][0] == "d"]
        if body and "colspan" not in x and "rowspan" not in x and len({len(r_) for r_ in rows if r_}) == 1:      # columns of numbers end under each other
            plain = lambda c: html.unescape(re.sub(r"<[^>]+>", "", c)).strip(); one = r"[-\u2212+±<>≈~≤≥]?\s*\d[\d,. \u00a0\u202f]*(?:[eE][-\u2212+]?\d+)?\s*(?:%|°|[A-Za-zµ°/²³]{1,5})?"; number = re.compile(rf"^{one}(?:\s*(?:,|/|±|to|·|×|→)\s*{one})*$")
            column = [[w for w in (plain(r_[c][2]) for r_ in body) if w not in ("", "-", "\u2013", "\u2212", "\u2014", "n/a", "none")] for c in range(len(body[0]))]      # cells with nothing to say do not count
            right = [c > 0 and bool(w) and sum(bool(number.match(x_)) for x_ in w) >= .7 * len(w) for c, w in enumerate(column)]
            at = [0]

            def cell(m):
                c = at[0] % len(right); at[0] += 1
                kept = re.sub(r' (?:class|style)="[^"]*"', "", m[2])
                return f'<t{m[1]} class="num"{kept}>' if right[c] else m[0]
            x = re.sub(r"<t([dh])\b([^>]*)>", cell, x)
        return x.replace("<table", '<table data-long="1"', 1) if x.count("<tr") > 13 else x
    return re.sub(r"<table\b(?:(?!<table\b).)*?</table>", fix, t, flags=re.S)


def describe(t):
    """An image without a text alternative gets its caption's first sentence. A written one (fig-alt) is better and stays."""
    def fix(m):
        fig = m[0]; cap = re.search(r"<figcaption[^>]*>(.*?)</figcaption>", fig, re.S)
        if not cap:
            return fig
        words = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", cap[1])).split()); words = esc(re.split(r"(?<=[a-z\)])\. ", words)[0][:220])
        return re.sub(r"<img (?![^>]*\balt=\"[^\"]+\")", lambda k: f'<img alt="{words}" ', re.sub(r'(<img [^>]*?) alt=""', r"\1", fig))
    return re.sub(r"<figure\b(?:(?!<figure\b).)*?</figure>", fix, t, flags=re.S)


def flows(t):
    """A flowchart that is one line of steps becomes a list of boxes: text that wraps, scales and can be read aloud.
    A branching one that is too wide to read from left to right is drawn from top to bottom."""
    def fix(m):
        src = html.unescape(m[1]); label, order, nexts, prevs = {}, [], {}, {}
        lines = [l.strip() for l in src.strip().split("\n") if l.strip() and not l.strip().startswith("%%")]; plain = "subgraph" not in src and "&" not in re.sub(r'".*?"', "", src)
        node = r'(\w+)(?:\s*(?:\[\[|\[\(|\(\[|\{\{|\[|\(|\{)\s*"?(.*?)"?\s*(?:\]\]|\)\]|\]\)|\}\}|\]|\)|\})(?=\s*(?:--|==|-\.|$|;)))?'
        for l in lines[1:]:
            parts = re.split(r"\s*(?:-->|==>|-\.->|---)\s*", l.rstrip(";")); ids = []
            for q in parts:
                k = re.fullmatch(node, q)
                if not k:
                    plain = plain and l.startswith(("style", "classDef", "class ", "linkStyle", "accTitle", "accDescr")); break
                ids.append(k[1]); order += [k[1]] if k[1] not in order else []
                if k[2]:
                    label[k[1]] = k[2]
            for x, y in zip(ids, ids[1:]):
                nexts.setdefault(x, []).append(y); prevs.setdefault(y, []).append(x)
        first = [x for x in order if x not in prevs]
        if plain and len(first) == 1 and len(order) > 3 and all(len(v) == 1 for v in [*nexts.values(), *prevs.values()]) and sum(map(len, nexts.values())) == len(order) - 1:
            path = [first[0]]
            while path[-1] in nexts:
                path.append(nexts[path[-1]][0])
            if len(path) == len(order):
                say = lambda x: [esc(html.unescape(w)) for w in re.split(r"\s*<br\s*/?>\s*", label.get(x, x))]      # a label's second line stays one: joined, "images" and "3 cameras" made one phrase

                def lines(ws):                                 # the name, then what is said about it; a sentence broken to fit a small box is one line again
                    out = ws[:2]
                    for w in ws[2:]:
                        if out[-1].endswith((",", "-", ":")) or w[:1].islower():
                            out[-1] += " " + w
                        else:
                            out.append(w)
                    return "<br>".join(out)
                return '<ol class="cn-flow">' + "".join(f"<li>{lines(say(x))}</li>" for x in path) + "</ol>"
        return m[0].replace("flowchart LR", "flowchart TB", 1) if len(order) >= 6 else m[0]
    return re.sub(r'<pre class="mermaid[^"]*"[^>]*>(.*?)</pre>', fix, t, flags=re.S)


def long_code(t):
    """A block with a line that no box holds (a command, a string) wraps; all others keep their lines and scroll."""
    def fix(m):
        n = max(len(html.unescape(re.sub(r"<[^>]+>", "", l))) for l in m[2].split("\n"))
        return m[1].replace('class="', 'class="cn-wrap ', 1) + m[2] if n > 96 else m[0]
    return re.sub(r'(<pre class="sourceCode[^"]*"[^>]*>)(.*?</pre>)', fix, t, flags=re.S)


def columns(lines):
    """Which printed lines are rows of a table, whose columns must stay under each other. The others are sentences and may wrap."""
    gaps = [{e for m in re.finditer(r"(?<=\S) {2,}(?=\S)", l) for e in (("end", m.start()), ("start", m.end()))} for l in lines]
    shape = [re.sub(r"[-+]?\d[\d,.]*|\b(?:inf|nan)\b", "0", re.sub(r"\s+", " ", l.strip()).replace("[ ", "[").replace("( ", "(")) for l in lines]; many = [len(re.findall(r"(?<=\S) {2,}(?=\S)", l)) > 1 for l in lines]; own = [False] * len(lines)
    after = [s.partition(": ")[2] for s in shape]; often = lambda i, j, w: w[i] == w[j] and "0" in w[i] and w[i].count(" ") > 1 and w.count(w[i]) > 2      # three lines or more with the same words and other numbers, or behind other names
    for i, l in enumerate(lines):
        near = [j for j in (i - 1, i + 1) if 0 <= j < len(lines) and lines[j].strip()]
        spaces = lambda j: [k for k, ch in enumerate(lines[j]) if ch == " "]
        own[i] = bool(l.strip()) and (bool(re.search("[\u2500-\u259f|]", l)) and bool(near)                                    # rules and bars
            or bool(re.match(r"\s*\[\s*(\[|[-\d.])", l)) and any(re.match(r"\s*\[", lines[j]) for j in near)                     # the rows of an array
            or any(gaps[i] & gaps[j] or (many[i] and many[j]) or (shape[i] == shape[j] and spaces(i) == spaces(j) and len(spaces(i)) > 1) or often(i, j, shape) or often(i, j, after)
                   or (gaps[j] and re.search(r"^ {8,}|\S {3,}\S", l)) for j in near))                                        # names above columns seldom stand over them exactly
    return own


def outputs(t):
    """What a cell printed, line by line: a sentence wraps with its second line set in, a row of a table keeps its columns and scrolls."""
    def fix(m):
        lines = m[2].split("\n")
        while lines and not lines[-1].strip():
            lines.pop()
        if "<span" in m[2]:
            return m[0]
        text = [html.unescape(re.sub(r"<[^>]+>", "", l)) for l in lines]; own = columns(text); out, i = "", 0
        while i < len(lines):
            j = i + 1
            while j < len(lines) and own[j] == own[i]:
                j += 1
            rows = "".join(f'<span class="cn-l{" cn-row" if own[i] else ""}">{l}\n</span>' for l in lines[i:j])
            small = fold.fold(text[i:j]) if own[i] and max(len(l.rstrip()) for l in text[i:j]) > fold.WIDTH else None      # the same rows for a phone; the style sheet shows one of the two
            out += rows if small is None else f'<span class="cn-asis">{rows}</span><span class="cn-fold">' + "".join(f'<span class="cn-l cn-row">{html.escape(l, False)}\n</span>' for l in small) + "</span>"
            i = j
        return m[1] + out + m[3]
    return re.sub(r'(<div class="cell-output[^"]*"[^>]*>\s*<pre[^>]*><code>)(.*?)(</code></pre>)', fix, t, flags=re.S)


def narrative(t):
    """"Barfoot (2024)" is one link: Pandoc links the year alone, four digits for a thumb to hit."""
    return re.sub(r'(<span class="citation" data-cites="[^" ]+">)([^<>()]+ \()(<a [^>]*role="doc-biblioref"[^>]*>)([^<]*)</a>([^<>()]*\))(</span>)', r"\1\3\2\4\5</a>\6", t)


def plates(t):
    """A picture of the page's own plates opens at full size, as the pictures of the cells do."""
    return re.sub(r'(<figure class="plate">.*?</figure>)', lambda m: re.sub(r'<img\b[^>]*?src="([^"]+)"[^>]*>', lambda k: f'<a class="cn-full" href="{k[1]}" title="Open at full size">{k[0]}</a>', m[1]) if "<a" not in m[1].split("<figcaption")[0] else m[1], t, flags=re.S)


def cited(here, t):
    """The works a page cites stand under a heading of their own; on the page they followed the last sentence without a break.
    The page of a chapter's references has that word as its title."""
    i = t.find('<div id="refs"')
    return t if i < 0 or here.endswith("/references.html") or re.search(r"</h[23]>\s*$", t[max(0, i - 200):i]) else t[:i] + '<h2 class="cn-refs">References</h2>' + t[i:]


def targets_of(parts):
    """Chapter 18 -> its first page; Section 18.4 -> that page. Paths from the site's root."""
    out = {}; clean = lambda h: h.split("../")[-1]
    for name, h, pages in (c for _, cs in parts for c in cs):
        n = int(name.split(".")[0]); full = lambda q: folder(h) + "/" + q.split("/")[-1]; out[n] = full(h)
        for text, q in pages:
            m = re.match(r"(\d+)\.(\d+)\s", text)
            if m:
                out[int(m[1]), int(m[2])] = full(q)
    return out


def rewrite(path, missing):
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
    toc = contents(toc, t); here = path.relative_to(SITE).as_posix()
    top, parts = course(side); chapters, k = find(parts, here)
    nav, trail = navigator(top, parts, here, toc)
    tools = re.search(r'<div class="sidebar-tools-main">.*?</div>', side, re.S)
    # kept hidden: the template's script moves the colour switch and the search box from here into the page head
    keep = '<nav id="quarto-sidebar" hidden aria-hidden="true">' + (tools[0] if tools else "") + '<div id="quarto-search" title="Search"></div></nav>'
    t = t[:i] + keep + nav + t[j:]
    root = "../" * here.count("/")
    if here == "404.html":                                     # served for a missing address at any depth, so its paths start at the site's root
        root = re.search(r'href="(/[^"]*?)site_libs/', t)[1]

    # the page end: one box, the width of the article
    m = re.search(r'<nav class="page-navigation"[^>]*>', t)
    if m:
        t = t[:m.start()] + page_end(parts, here) + t[element(t, m.start()):]
    m = re.search(r'<footer class="footer">.*?</footer>', t, re.S)
    if m:
        source = re.search(r'href="(https://github\.com/[^"]+/blob/[^"]+\.qmd)"', t); say = re.search(r'<div class="nav-footer-left">\s*(.*?)\s*</div>', m[0], re.S)
        title = html.unescape(re.sub(r"<[^>]+>", "", (re.search(r"<title>(.*?)</title>", t, re.S) or ["", here])[1])).strip()
        repo = source[1].split("/blob/")[0] if source else ""
        ask = f'{repo}/issues/new?' + urllib.parse.urlencode({"title": f"{here}: ", "body": f"Page: {title}\n\nWhat is wrong:\n"})
        t = t[:m.start()] + '<footer class="footer"><div class="nav-footer">' + (
            f'<p class="cn-links"><a href="{esc(source[1])}">View source</a> <a href="{esc(ask)}">Report an issue</a></p>' if source else "") + (say[1] if say else "") + "</div></footer>" + t[m.end():]

    if k is not None:
        n_, title = chapters[k][0].split(". ", 1)
        if here.endswith("/index.html"):
            t = t.replace('<h1 class="title">', '<h1 class="title" data-chapter="1">', 1)
            e = element(t, t.index('<header id="title-block-header"'), "header"); t = t[:e] + pipeline(int(n_), chapters) + t[e:]
        else:                                                  # the chapter above the title: a reader from a search engine starts here
            t = re.sub(r'<p class="subtitle lead">.*?</p>', "", t, count=1, flags=re.S)
            t = t.replace('<h1 class="title">', f'<p class="cn-over"><a href="{esc(chapters[k][1])}">Chapter {n_}: {esc(title)}</a></p><h1 class="title">', 1)
        t = re.sub(r"<title>.*?</title>", lambda _: f"<title>{esc(page_name(parts, here))} | 3D Map Reconstruction</title>", t, count=1, flags=re.S)

    # scripts are set aside while the text is worked on: a bench keeps its steps, with their markup, in one
    held = []
    t = re.sub(r"<script\b[^>]*>.*?</script>", lambda m: held.append(m[0]) or f"<script data-held={len(held) - 1}></script>", t, flags=re.S)
    t = narrative(outputs(cited(here, long_code(plates(flows(phone.phones(t))))))); t = describe(tables(text_pass(t, here, targets_of(parts), missing)))
    t = re.sub(r"<code>(?=[^<]*[ -])([^<\n]{3,22})</code>", r'<code class="cn-keep">\1</code>', t)          # a short expression stays in one piece
    t = re.sub(r"<script data-held=(\d+)></script>", lambda m: held[int(m[1])], t)
    head = f'<link rel="stylesheet" href="{root}assets/nav.css"><script>document.documentElement.classList.add("cn-js")</script>'
    t = t.replace("</head>", head + "</head>", 1)
    t = t.replace('<nav class="cb-head-nav" aria-label="Course">', trail + '<nav class="cb-head-nav" aria-label="Tools">', 1).replace(">Road map</a>", ">Course map</a>", 1)
    if here == "toc/index.html":
        t = re.sub(r'(<nav class="cb-head-nav"[^>]*><a )', r'\1aria-current="page" ', t, count=1)
    t = t.replace("</body>", f'<script defer src="{root}assets/nav.js" data-root="{root}"></script></body>', 1)
    path.write_text(t, encoding="utf-8")
    return True


def page_name(parts, here):
    """A name that is not shared by 42 pages: "Exercises, Chapter 18: Truncated signed distance fusion"."""
    chapters, k = find(parts, here); name, _, pages = chapters[k]; n_, title = name.split(". ", 1)
    text = next((x for x, h in pages if h.split("/")[-1] == here.split("/")[-1]), None)
    return f"Chapter {n_}: {title}" if text is None else text if re.match(r"\d+\.\d+ ", text) else f"{text}, Chapter {n_}: {title}"


GREEK = dict(zip("alpha beta gamma delta epsilon varepsilon theta kappa lambda mu nu pi rho sigma tau phi varphi chi psi omega Delta Sigma Omega Phi Lambda times cdot leq geq le ge approx pm infty top circ in".split(),
                 "α β γ δ ε ε θ κ λ μ ν π ρ σ τ φ φ χ ψ ω Δ Σ Ω Φ Λ × · ≤ ≥ ≤ ≥ ≈ ± ∞ ᵀ ° ∈".split()))


def readable(tex):
    """A short formula as a person would type it, a long one as an ellipsis: a snippet of the search has room for neither source."""
    x = re.sub(r"\\(?:mathbf|mathrm|text|hat|bar|tilde|mathbb|mathcal|boldsymbol|operatorname)\s*\{?(\w+)\}?", r"\1", tex); x = re.sub(r"\\([A-Za-z]+)", lambda m: GREEK.get(m[1], m[0]), x); x = re.sub(r"\\[,;! ]", " ", x)
    x = re.sub(r"\^\{?([^{}]*)\}?", lambda m: m[1] if m[1] in ("°", "ᵀ") else "^" + m[1], x); x = re.sub(r"[{}]", "", x).strip()
    return x if len(x) <= 16 and "\\" not in x and "\n" not in x else "…"


def search_index(names):
    """The search shows and matches the page's own name, and not the words of the page head."""
    f = SITE / "search.json"
    if not f.exists():
        return
    rows = json.loads(f.read_text(encoding="utf-8"))
    rows = [r_ for r_ in rows if r_.get("section") not in ("Sections", "Notes", "References")]
    for r_ in rows:
        r_["title"] = names.get(r_["href"].split("#")[0], r_["title"])
        r_["text"] = re.sub(r"^\s*3D Map Reconstruction\s*(Road map|Course map)\s*", "", r_["text"])
        r_["text"] = re.sub(r"\s*Back to top\s*$", "", r_["text"])
        r_["text"] = re.sub(r"\\\((.*?)\\\)|\\\[(.*?)\\\]", lambda m: readable(m[1] or m[2] or ""), r_["text"], flags=re.S)
        if r_["section"] and r_["text"].startswith(r_["section"]):          # the heading stands above the snippet already
            r_["text"] = r_["text"][len(r_["section"]):]
        r_["text"] = re.sub(r"\n\s*\n+", "\n", r_["text"]).strip()
    f.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


def main():
    given = [Path(p) for p in (sys.argv[1:] or os.environ.get("QUARTO_PROJECT_OUTPUT_FILES", "").split("\n")) if p]
    files = [(p if p.is_absolute() else Path.cwd() / p) for p in given] or list(SITE.rglob("*.html"))
    import numbering                                           # one number for every figure of a chapter, before links are made from them
    numbering.main(SITE)
    missing, done = [], 0
    for f in files:
        if f.suffix == ".html" and "site_libs" not in f.parts:
            done += rewrite(f.resolve(), missing)
    names = {}
    for f in SITE.rglob("*.html"):
        if "site_libs" not in f.parts:
            m = re.search(r"<title>(.*?)</title>", f.read_text(encoding="utf-8"), re.S)
            if m and " | 3D Map Reconstruction" in m[1]:
                names[f.relative_to(SITE).as_posix()] = html.unescape(m[1]).split(" | 3D")[0]
    search_index(names)
    for f in SITE.glob("site_libs/quarto-nav/quarto-nav.js"):   # Quarto's script stops at a link inside a drawing, whose href is an object
        s = f.read_text(encoding="utf-8")
        new = s.replace("if (links[i].href) {", 'if (links[i].href && typeof links[i].href === "string") {')
        if new == s and 'typeof links[i].href' not in s:
            sys.exit("navigator: quarto-nav.js has changed, the guard for links in drawings does not apply")
        f.write_text(new, encoding="utf-8")
    print(f"navigator: {done} of {len(files)} pages")
    for page, what in sorted(set(missing)):
        print(f"navigator: {page}: {what} has no page to link to")


if __name__ == "__main__":
    main()
