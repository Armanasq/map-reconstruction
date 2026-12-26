"""The notation and glossary page agrees with the chapters. Run from anywhere: python docs/tools/check_notation.py [page.qmd]
N1 every link on the page leads to a page and an anchor that exist in the sources; N2 every section named in a row of
symbols contains that symbol, in a formula or as a name in code; N3 every term of the glossary occurs in the text of at
least one chapter; N4 the terms are in alphabetical order and none occurs twice.
A glossary term may be written in brackets with a second word for the search, <!-- also: word|word -->, if the chapters
use another form of it. The search ignores case and accepts a plural."""
import pathlib, re, sys
DOCS = pathlib.Path(__file__).resolve().parents[1]
PAGE = pathlib.Path(sys.argv[1]).resolve() if sys.argv[1:] else DOCS / "toc/notation.qmd"
HERE = DOCS / "toc"                                                # links are written for this folder, also for a copy elsewhere
FENCE = re.compile(r"(?ms)^[ ]*(`{3,}).*?^[ ]*\1[ ]*$")
MATH = re.compile(r"(?s)\$\$(.*?)\$\$|(?<![\\$])\$([^$\n]+?)\$")
STYLE = re.compile(r"\\(?:mathbf|boldsymbol|mathrm|mathcal|text|operatorname|bm|left|right|big|Big|!|,|;|:)(?![A-Za-z])|\\[,;:!]|[\s{}]")
LINK = re.compile(r"\]\(([^)\s]+)\)")
bad = []


def plain(formula):
    """A formula without spaces, braces and type faces, so that \\mathbf T_{WB} and T_{WB} are equal."""
    return STYLE.sub("", re.sub(r"\\q?quad|~", ";", formula))


def auto(heading):
    """The anchor pandoc gives a heading that has none of its own."""
    t = re.sub(r"\]\([^)]*\)|[`*\[]", "", heading).lower()
    return re.sub(r"^[^a-z]+", "", re.sub(r"\s+", "-", re.sub(r"[^\w\s.-]", "", t).strip()))


def anchors(path):
    text = FENCE.sub("", path.read_text())
    ids = set(re.findall(r"\{#([\w:.-]+)", path.read_text())) | set(re.findall(r'\bid="([^"]+)"', text))
    return ids | {auto(h) for h in re.findall(r"(?m)^#{1,6} +([^{\n]+?) *$", text)}


def symbols(path):
    """Every formula of a page, and its code, without spaces and type faces."""
    text = path.read_text()
    return [plain(a or b) for a, b in MATH.findall(FENCE.sub("", text))], "\n".join(re.findall(r"`[^`\n]+`", text) + [m.group(0) for m in FENCE.finditer(text)])


def holds(symbol, formulas):
    """The symbol stands in a formula and is no part of a longer name: d is not in \\delta, T not in T_{BL}."""
    s, start = re.escape(symbol), r"(?<![A-Za-z\\])" if symbol[0].isalpha() else ""
    end = r"(?![A-Za-z])" if symbol[-1].isalpha() and "\\" in symbol else ""
    return any(re.search(start + s + end, f) for f in formulas)


text = PAGE.read_text(); body = FENCE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
own, seen = anchors(PAGE), {}
for n, line in enumerate(body.split("\n"), 1):
    for target in LINK.findall(line):
        if target.startswith("http"): continue
        file, _, anchor = target.partition("#")
        path = (HERE / file).resolve() if file else PAGE
        if not path.is_file(): bad.append(f"N1 line {n}: {file} does not exist"); continue
        if anchor and anchor not in (own if path == PAGE else seen.setdefault(path, anchors(path))): bad.append(f"N1 line {n}: {file} has no #{anchor}")

rows, columns = 0, []
for n, line in enumerate(body.split("\n"), 1):
    if not line.startswith("|"): columns = []; continue
    cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
    if not columns: columns = cells; continue
    if columns[0] != "Symbol" or set("".join(cells)) <= set(":-"): continue
    names = [plain(a or b) for a, b in MATH.findall(cells[0])]
    code = re.findall(r"`([^`]+)`", cells[0]); targets = [t.partition("#")[0] for t in LINK.findall(line)]
    rows += 1
    if not names + code: bad.append(f"N2 line {n}: the row has no symbol")
    if not targets: bad.append(f"N2 line {n}: {cells[0]} names no section")
    for t in dict.fromkeys(targets):
        path = (HERE / t).resolve()
        if not path.is_file(): continue                            # N1 has said so
        formulas, source = symbols(path)
        for s in names:
            if not holds(s, formulas): bad.append(f"N2 line {n}: {s} is not in {t}")
        for s in code:
            if s not in source: bad.append(f"N2 line {n}: `{s}` is not in {t}")

chapters = [p for p in sorted(DOCS.glob("[0-9][0-9]-*/*.qmd")) if "26-a-streaming" not in str(p) and p.name != "references.qmd"]
prose = re.sub(r"\s+", " ", " ".join(LINK.sub("]", FENCE.sub("", p.read_text())) for p in chapters)).lower()
terms = [(n, *m) for n, line in enumerate(body.split("\n"), 1) for m in re.findall(r"^\[([^\]]+)\]\{#g-[\w-]+\}(?:\s*<!-- also: (.*?) -->)?", line)]
key = lambda t: re.sub(r"[^a-z0-9 ]", "", t.lower().replace("-", " "))
for n, term, also in terms:
    words = also.split("|") if also else [term]
    if not any(re.search(rf"\b{re.escape(w.lower())}(?:s|es)?\b", prose) for w in words): bad.append(f"N3 line {n}: no chapter uses '{term}'")
for (_, a, _), (n, b, _) in zip(terms, terms[1:]):
    if key(b) < key(a): bad.append(f"N4 line {n}: '{b}' stands after '{a}'")
for t in {key(t) for _, t, _ in terms}:
    if sum(key(u) == t for _, u, _ in terms) > 1: bad.append(f"N4 '{t}' occurs twice")
if not rows or not terms: bad.append("nothing to check: no row of symbols or no term found")
print("\n".join(bad)); print(f"{len(LINK.findall(body))} links, {rows} rows of symbols, {len(terms)} terms: {'FAIL, ' + str(len(bad)) + ' faults' if bad else 'PASS'}")
sys.exit(bool(bad))
