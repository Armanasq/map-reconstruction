"""Build a guided walkthrough:  python docs/tools/walk.py docs/NN-chapter/walk/name.py  ->  docs/NN-chapter/_walk-name.html

The source defines TITLE, FILE (what the reader builds), SETUP (code run first), NEEDS (browser packages) and STEPS. Each step has
  title, say (HTML; \\( \\) for maths), start (code with ... gaps), solution, checks, hints, wrong [(code, part of the hint)],
  show, look, draw, done, ask (question, options, right one, why), file (what the reader's file holds after this step)
Nothing shown as a result is typed: solutions are run here and their output recorded. Every wrong version is run too and must be
refused with its own hint, so the page never tells a reader about a mistake it cannot recognise.
"""
import html, importlib.util, json, sys
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(DOCS / "assets/bench")); sys.path.insert(0, str(DOCS.parent))
import core                                                              # noqa: E402


def main(src):
    src = Path(src).resolve(); spec = importlib.util.spec_from_file_location("walk", src); w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
    data = getattr(w, "DATA", None); ns = {}
    if data:
        ns["DATA"] = (src.parent.parent / data).read_bytes()
    exec(w.SETUP, ns); steps, problems = [], []
    for k, s in enumerate(w.STEPS, 1):
        r0 = core.run(s, s["start"], dict(ns))
        if r0["ok"] and not s.get("ready"):
            problems.append(f"{k}: the starting code already passes")
        for bad, part in s.get("wrong", []):
            r = core.run(s, bad, dict(ns))
            if r["ok"] or part not in r["say"]:
                problems.append(f"{k}: wrong version not recognised ({part!r}): ok={r['ok']} say={r['say']!r}\n{bad}")
        r = core.run(s, s["solution"], ns)
        if not r["ok"]:
            problems.append(f"{k}: the solution fails: {r['say']}")
        steps.append({**{q: s[q] for q in ("title", "say", "start", "solution", "checks", "hints", "show", "look", "draw", "done", "ask", "file") if q in s}, "expect": r})
    print(f"{src.name}: {len(steps)} steps, {sum(len(s.get('wrong', [])) for s in w.STEPS)} wrong versions tried")
    if problems:
        print("\n".join(problems)); sys.exit(1)
    e = html.escape; o = [f'<section class="bench" data-needs="{" ".join(getattr(w, "NEEDS", ["numpy"]))}" data-data="{data or ""}" aria-labelledby="{src.stem}-t">',
                          f'<h3 id="{src.stem}-t" class="bench-title anchored">{w.TITLE}</h3>', f'<p class="bench-intro">{w.INTRO}</p>', "<ol class='bench-plain'>"]
    for s in steps:                                                       # works, and prints, without JavaScript
        x = s["expect"]
        o.append(f"<li><h4>{s['title']}</h4><div class='say'>{s['say']}</div><pre><code>{e(s['start'])}</code></pre>"
                 f"<details><summary>One solution, and what it prints</summary><pre><code>{e(s['solution'])}</code></pre><pre>{e(x['out'])}</pre><p>{s.get('done', '')}</p></details></li>")
    o.append("</ol>")
    blob = dict(id=src.stem, file=w.FILE, setup=w.SETUP, steps=steps)
    o.append('<script type="application/json">' + json.dumps(blob, separators=(",", ":")).replace("</", "<\\/") + "</script></section>")
    out = src.parent.parent / f"_walk-{src.stem}.html"; out.write_text("```{=html}\n" + "\n".join(x for x in "\n".join(o).split("\n") if x.strip() or True) + "\n```\n"); print(out.name, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    [main(a) for a in sys.argv[1:]]
