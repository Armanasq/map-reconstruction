"""Would a page run for a reader who types only what they can see?  python docs/tools/check_visible.py  (from any folder)

Joins the visible Python of every page with code cells (hidden cells left out, gap versions of exercises skipped) and lists the names used
at the top level or inside functions that nothing visible defines. Static: it proves names, not results. Exit 1 if any.
"""
import ast, builtins, re, sys
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]


def visible(src):
    cells = []
    for m in re.finditer(r"^```(\{python\}|python)([^\n]*)\n(.*?)^```", src, re.S | re.M):
        body = m[3]
        if re.search(r"^#\| (include: false|echo: false)", body, re.M):
            continue
        if m[1] == "python" and (re.search(r"^import|^from", body, re.M) is None or "..." in body or ">>>" in body):
            continue                                                   # shown for reading or with gaps, not to be run
        cells.append(re.sub(r"^\s*#\|.*$", "", body, flags=re.M))
    return cells


def undefined(code):
    tree = ast.parse(code); made = set(dir(builtins)) | {"__file__", "__name__"}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            made.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            made.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            made |= {(a.asname or a.name).split(".")[0] for a in n.names}
        elif isinstance(n, ast.arg):
            made.add(n.arg)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            made.add(n.name)
    return sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id not in made})


bad = pages = 0
for p in sorted(DOCS.glob("[0-9][0-9]-*/*.qmd")):
    src = p.read_text()
    if "```{python}" not in src:
        continue
    pages += 1
    try:
        u = undefined("\n".join(visible(src)))
    except SyntaxError as e:
        u = [f"does not parse: {e}"]
    if u:
        bad += 1; print(p.relative_to(DOCS), u)
print(f"{pages} pages with code, {bad} with names a reader never sees defined"); sys.exit(bad > 0)
