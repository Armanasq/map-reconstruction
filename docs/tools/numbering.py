"""One number for every figure of a chapter, and for every table with a caption.

    python docs/tools/numbering.py SITE            rewrites the pages under SITE (docs/_site after a render), before tools/nav.py
    python docs/tools/numbering.py SITE --check    writes nothing; exit 1 if two figures of a chapter share a number, one has none of the chapter's,
                                                   or the numbers do not rise from page to page
    python docs/tools/numbering.py --test          the check on made-up pages: right, shared, foreign, out of order

Figures that carry their number in the text ("Figure 7.2.") keep it. A figure drawn by a cell is numbered by Quarto from 1 on
every page; it gets the number after the figure before it, in the order of the pages in _quarto.yml, and every link to it says so.
A cell figure put in front of a numbered one therefore asks for new numbers by hand behind it, and --check says which.
Tables are counted the same way, on their own. Running it again changes nothing.
"""
import re, sys
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
CELL = re.compile(r'(<figcaption[^>]*quarto-float-(?:fig|tbl)[^>]*\bid="((?:fig|tbl)-[\w-]+?)-caption-[^"]*"[^>]*>\s*)(Figure|Table)(?:&nbsp;|\s)([\d.]+)')
HAND = re.compile(r"<figcaption(?![^>]*quarto-float)[^>]*>\s*(?:<[^>]+>\s*)*Figure(?:&nbsp;|\s)(\d+)\.(\d+)")

RANGE = re.compile(r"<(?:b|strong)>\s*Figures(?:&nbsp;|\s)(\d+\.\d+)(?:&nbsp;|\s)to(?:&nbsp;|\s)(\d+)\.(\d+)")            # one caption for several pictures

TABLE = re.compile(r"<(?:fig)?caption[^>]*>\s*(?:<[^>]+>\s*)*Table(?:&nbsp;|\s)(\d+(?:\.\d+)?)")

DONE = re.compile(r'<figcaption id="figure-(\d+)\.(\d+)"')                                                                # a page tools/nav.py has been over: its cells keep their numbers

SHOWN = re.compile(r"<figcaption[^>]*>\s*(?:<[^>]+>\s*)*Figure(?:&nbsp;|\s)(\d+(?:\.\d+)?)")                              # what a reader sees, whatever the ids are


def chapters():
    """{chapter number: its pages in reading order}"""
    out = {}
    for p in re.findall(r'^\s*(?:- |- href: |href: |file: )"?((\d\d)-[^"\s]+)\.qmd', (DOCS / "_quarto.yml").read_text(), re.M):
        out.setdefault(int(p[1]), []); out[int(p[1])] += [p[0]] if p[0] not in out[int(p[1])] else []
    return out


def number(chapter, texts):
    """The pages of one chapter with their cell figures numbered, each after the figure before it."""
    k = n = 0; out = []                                          # figures, tables
    for t in texts:
        new = {}
        for m in sorted([*CELL.finditer(t), *HAND.finditer(t), *RANGE.finditer(t), *DONE.finditer(t)], key=lambda m: m.start()):
            if m.re is CELL and m[3] == "Table":
                n += 1; new[m[2]] = f"{chapter}.{n}"
            elif m.re is CELL:
                k += 1; new[m[2]] = f"{chapter}.{k}"
            elif int(m[m.re.groups - 1]) == chapter:
                k = max(k, int(m[m.re.groups]))
        t = CELL.sub(lambda m: f"{m[1]}{m[3]}&nbsp;{new[m[2]]}", t)
        out.append(re.sub(r'(<a [^>]*href="#((?:fig|tbl)-[\w-]+)"[^>]*class="quarto-xref"[^>]*>|<a [^>]*class="quarto-xref"[^>]*href="#((?:fig|tbl)-[\w-]+)"[^>]*>)(<span>)?(Figure|Table)(?:&nbsp;|\s)[\d.]+',
                          lambda m: f"{m[1]}{m[4] or ''}{m[5]}&nbsp;{new[m[2] or m[3]]}" if (m[2] or m[3]) in new else m[0], t))
    return out


def faults(chapter, texts):
    """What is wrong with the numbers a reader sees on the pages of one chapter, and how many there are."""
    seen = []
    for t in texts:
        for m in sorted([*SHOWN.finditer(t), *RANGE.finditer(t)], key=lambda m: m.start()):
            seen += [m[1].rstrip("."), f"{m[2]}.{m[3]}"] if m.re is RANGE else [m[1].rstrip(".")]
    wrong = [f"{k} shared" for k in sorted({k for k in seen if seen.count(k) > 1})] + [f"{k} is not of this chapter" for k in seen if not k.startswith(f"{chapter}.")]
    tab = [k for t in texts for k in TABLE.findall(t)]; want = [f"{chapter}.{i + 1}" for i in range(len(tab))]
    wrong += [f"tables {', '.join(tab)} instead of 1 to {len(tab)} of the chapter"] if tab != want else []
    last = [int(k.split(".")[-1]) for k in seen]
    wrong += [f"{b} after {a}" for a, b, x, y in zip(seen, seen[1:], last, last[1:]) if y < x]
    bare = sum(t.count('quarto-float-fig"') + t.count("quarto-float-fig ") for t in texts) if not seen else 0      # captions, but no number found: the pattern is out of date
    return wrong + ([f"{bare} captions of cells without a number"] if bare else []), len(seen)


def main(site, check=False):
    bad = n = 0
    for c, pages in chapters().items():
        files = [f for p in pages if (f := Path(site) / f"{p}.html").exists()]; old = [f.read_text(encoding="utf-8") for f in files]
        if check:
            wrong, seen = faults(c, old); n += seen; bad += bool(wrong)
            if wrong:
                print(f"FAIL chapter {c}: {', '.join(wrong)}")
            continue
        for f, a, b in zip(files, old, number(c, old)):
            if a != b:
                f.write_text(b, encoding="utf-8"); n += 1
    print(f"{n} figures, " + ("numbers clash or are out of order" if bad else "every number once and in order") if check else f"{n} pages renumbered"); return bad > 0


def test():
    hand = lambda n: f"<figcaption><b>Figure {n}.</b> words</figcaption>"
    cell = lambda name, n: f'<figcaption class="quarto-float-caption quarto-float-fig" id="{name}-caption-1">Figure&nbsp;{n}: words</figcaption>'
    link = lambda name, n: f'<a href="#{name}" class="quarto-xref"><span>Figure&nbsp;{n}</span></a>'
    pages = [cell("fig-a", 1) + link("fig-a", 1), hand("6.2") + cell("fig-b", 1), "<b>Figures 6.4 to 6.5.</b>", cell("fig-c", 1)]; new = number(6, pages); every = "".join(new)
    ok = [("cells take the numbers between", [k for k in SHOWN.findall(every)] == ["6.1", "6.2", "6.3", "6.6"]), ("a cell after a page that is finished", "Figure&nbsp;6.2" in number(6, ['<figcaption id="figure-6.1" class="quarto-float-fig">Figure&nbsp;6.1</figcaption>', cell("fig-a", 1)])[1]), ("the link says the same", "<span>Figure&nbsp;6.1</span>" in new[0]),
          ("again changes nothing", number(6, new) == new), ("right order passes", faults(6, new) == ([], 6)), ("6.3 before 6.2 fails", faults(6, [hand("6.3"), hand("6.2")])[0] == ["6.2 after 6.3"]),
          ("a shared number fails", bool(faults(6, [hand("6.1"), hand("6.1")])[0])), ("another chapter's fails", bool(faults(6, [hand("5.1")])[0])),
          ("tables have a count of their own", "Table&nbsp;6.1: words" in "".join(number(6, [hand("6.1") + cell("fig-a", 1).replace("fig-", "tbl-").replace("-fig", "-tbl").replace("Figure", "Table")]))),
          ("a table numbered by the page fails", bool(faults(6, [cell("fig-a", 1).replace("fig", "tbl").replace("tblcaption", "figcaption").replace("Figure", "Table")])[0])),
          ("a hand number a cell already has fails", bool(faults(6, number(6, [cell("fig-a", 1), hand("6.1")]))[0]))]
    [print("PASS" if x else "FAIL", n) for n, x in ok]; return not all(x for _, x in ok)


if __name__ == "__main__":
    sys.exit(test() if "--test" in sys.argv else main(sys.argv[1], "--check" in sys.argv))
