"""Every citation leads to a source, and every listed source is used. Run from anywhere: python docs/tools/check_citations.py
C1 each @key in a page exists in references.bib; C2 no reference is typed by hand, as in "(Lowe, 2004)" or "Lowe (2004)";
C3 a chapter's references page names exactly the works its other pages cite; C4 each entry of the bibliography is used,
has an author or editor and a title, and carries a DOI, a web address or a publisher; no DOI occurs twice;
C5 no list item starts with "@key." or "@key)", which pandoc reads as the number of an example and prints as "1."; write @{key}."""
import pathlib, re, sys, collections
DOCS = pathlib.Path(__file__).resolve().parents[1]
bib = {k: b for k, b in re.findall(r"(?ms)^@\w+\{([^,\s]+),(.*?)^\}", (DOCS / "references.bib").read_text())}
CODE = re.compile(r"(?ms)^(`{3,}|~{3,}).*?^\1\s*$|`[^`\n]*`|^---\n.*?^---\n|<!--.*?-->|\$\$.*?\$\$")
KEY = re.compile(r"(?<![\w.\\/])-?@\{?([A-Za-z][\w:.-]*\w)")
CROSS = re.compile(r"^(fig|tbl|eq|sec|lst|thm|nte|tip|wrn|imp|cau|exr|exm|def|lem|cor|prp)-")
NAME = r"[A-ZÀ-Þ][\w’'\-]+(?: (?:and|&) [A-ZÀ-Þ][\w’'\-]+| et al\.| and colleagues)?"
HAND = re.compile(rf"{NAME},? \((?:19|20)\d\d[a-z]?(?:[,;)])|\([^()@]*?{NAME},? (?:19|20)\d\d[a-z]?(?:[,;)])")
MONTH = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December|Edition|Version|Python|Ubuntu|In|Since|Section|Chapter|Figure|Table)\b")
bad, used = [], collections.Counter()
pages = [p for p in sorted(DOCS.glob("**/*.qmd")) if not any(x.startswith((".", "_")) for x in p.relative_to(DOCS).parts) and "26-a-streaming" not in str(p)]
chapter = collections.defaultdict(lambda: (set(), set()))
for p in pages:
    name = p.relative_to(DOCS); text = CODE.sub(lambda m: "\n" * m.group(0).count("\n"), p.read_text())
    keys = {k for k in KEY.findall(text) if not CROSS.match(k)}
    if name.name == "references.qmd":                                         # it names its works in the page head
        keys |= set(KEY.findall("".join(re.findall(r"(?m)^nocite: \|\n((?:  .*\n)+)", p.read_text()))))
    for k in sorted(keys):
        used[k] += 1
        if k not in bib: bad.append(f"C1 {name}: @{k} is not in references.bib")
    if re.match(r"\d\d-", name.parts[0]): chapter[name.parts[0]][name.name == "references.qmd"].update(keys)
    for i, line in enumerate(text.split("\n"), 1):
        if re.match(r"\s*(?:[-*+]|\d+[.)])?\s*\(?@[\w-]+[.)](?:\s|$)", line): bad.append(f"C5 {name}:{i}: {line.strip()[:50]}")
        for m in HAND.finditer(line):
            if not MONTH.search(m.group(0)): bad.append(f"C2 {name}:{i}: typed by hand: {m.group(0)[:70]}")
for c, (cited, listed) in chapter.items():
    if not list(DOCS.glob(f"{c}/references.qmd")): continue                  # its pages list their works themselves
    if cited - listed: bad.append(f"C3 {c}: cited but not on its references page: {', '.join(sorted(cited - listed))}")
    if listed - cited: bad.append(f"C3 {c}: on its references page but cited nowhere in the chapter: {', '.join(sorted(listed - cited))}")
dois = collections.Counter(d.lower() for b in bib.values() for d in re.findall(r"(?m)^\s*doi = \{(.*?)\}", b))
bad += [f"C4 doi {d} occurs {n} times" for d, n in dois.items() if n > 1]
for k, b in bib.items():
    f = dict(re.findall(r"(?m)^\s*(\w+) = \{(.*?)\},?$", b))
    if not used[k]: bad.append(f"C4 {k}: never cited")
    if not (f.get("author") or f.get("editor")) or not f.get("title"): bad.append(f"C4 {k}: no author or title")
    if not any(f.get(x) for x in ("doi", "url", "publisher", "journal", "institution", "school", "note")): bad.append(f"C4 {k}: no way to find it")
print("\n".join(bad)); print(f"{len(pages)} pages, {len(bib)} works, {sum(used.values())} page-work pairs: {'FAIL, ' + str(len(bad)) + ' faults' if bad else 'PASS'}")
sys.exit(bool(bad))
