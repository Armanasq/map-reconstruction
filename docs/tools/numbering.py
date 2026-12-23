"""One number for every figure of a chapter.

    python docs/tools/numbering.py SITE            rewrites the pages under SITE (docs/_site after a render), before tools/nav.py
    python docs/tools/numbering.py SITE --check    writes nothing; exit 1 if two figures of a chapter share a number or one has none of the chapter's

Figures that carry their number in the text ("Figure 7.2.") keep it. A figure drawn by a cell is numbered by Quarto from 1 on
every page; it gets the chapter's next free number, in the order of the pages in _quarto.yml, and every link to it says so.
Running it again changes nothing.
"""
import re, sys
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
CELL = re.compile(r'(<figcaption[^>]*quarto-float-fig[^>]*\bid="(fig-[\w-]+?)-caption-[^"]*"[^>]*>\s*)Figure(?:&nbsp;|\s)([\d.]+)')
HAND = re.compile(r"<figcaption(?![^>]*quarto-float)[^>]*>\s*(?:<[^>]+>\s*)*Figure(?:&nbsp;|\s)(\d+)\.(\d+)")

RANGE = re.compile(r"<(?:b|strong)>\s*Figures(?:&nbsp;|\s)[\d.]+(?:&nbsp;|\s)to(?:&nbsp;|\s)(\d+)\.(\d+)")            # one caption for several pictures


def chapters():
    """{chapter number: its pages in reading order}"""
    out = {}
    for p in re.findall(r'^\s*(?:- |- href: |href: |file: )"?((\d\d)-[^"\s]+)\.qmd', (DOCS / "_quarto.yml").read_text(), re.M):
        out.setdefault(int(p[1]), []); out[int(p[1])] += [p[0]] if p[0] not in out[int(p[1])] else []
    return out


def number(chapter, texts):
    """The pages of one chapter with their cell figures numbered; hand-made numbers first."""
    k = max([int(b) for t in texts for a, b in HAND.findall(t) + RANGE.findall(t) if int(a) == chapter], default=0); out = []
    for t in texts:
        new = {}
        for m in CELL.finditer(t):
            k += 1; new[m[2]] = f"{chapter}.{k}"
        t = CELL.sub(lambda m: f"{m[1]}Figure&nbsp;{new[m[2]]}", t)
        out.append(re.sub(r'(<a [^>]*href="#(fig-[\w-]+)"[^>]*class="quarto-xref"[^>]*>|<a [^>]*class="quarto-xref"[^>]*href="#(fig-[\w-]+)"[^>]*>)(<span>)?Figure(?:&nbsp;|\s)[\d.]+',
                          lambda m: f"{m[1]}{m[4] or ''}Figure&nbsp;{new[m[2] or m[3]]}" if (m[2] or m[3]) in new else m[0], t))
    return out


def main(site, check=False):
    bad = n = 0
    for c, pages in chapters().items():
        files = [f for p in pages if (f := Path(site) / f"{p}.html").exists()]; old = [f.read_text(encoding="utf-8") for f in files]; new = number(c, old)
        if check:
            new = old; seen = [k for t in old for k in [f"{a}.{b}" for a, b in HAND.findall(t)] + [m[3] for m in CELL.finditer(t)]]; n += len(seen)
            wrong = sorted({k for k in seen if seen.count(k) > 1 or not k.startswith(f"{c}.")}); bad += bool(wrong)
            print(f"FAIL chapter {c}: {', '.join(wrong)}" if wrong else "", end="\n" if wrong else "")
        for f, a, b in zip(files, old, new):
            if a != b:
                f.write_text(b, encoding="utf-8"); n += 1
    print(f"{n} figures, " + ("numbers clash" if bad else "every number once") if check else f"{n} pages renumbered"); return bad > 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], "--check" in sys.argv))
