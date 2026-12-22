"""Every page with code must carry its stored outputs, made from the text as it stands: the site is built where there is no data.

    python docs/tools/check_freeze.py          (before a push; also the first step of the site workflow)
"""
import hashlib, json, re, sys
from pathlib import Path

D = Path(__file__).resolve().parents[1]; bad = []; n = 0
off = re.findall(r'"!([^"]+)"', (D / "_quarto.yml").read_text())
for p in sorted(D.glob("[0-9s]*/*.qmd")):
    r = p.relative_to(D); t = p.read_bytes()
    if not re.search(rb"^```\{python", t, re.M) or any(r.match(x) for x in off):
        continue
    n += 1; f = D / "_freeze" / r.with_suffix("") / "execute-results/html.json"
    if not f.exists():
        bad.append(f"{r}: no stored outputs, render it")
    elif json.loads(f.read_text())["hash"] != hashlib.md5(t).hexdigest():
        bad.append(f"{r}: changed after its outputs were stored")
print(f"{n} pages with code:", "all outputs stored and current" if not bad else "\n  ".join(["FAIL"] + bad)); sys.exit(bool(bad))
