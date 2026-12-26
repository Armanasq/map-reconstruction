"""The tables of toc/run.qmd and toc/data.qmd, from labs/commands.py, the run records in results/ and configs/data.json.

    python docs/tools/reference_tables.py            write them
    python docs/tools/reference_tables.py --check    say whether the pages agree with their sources (exit code 1 if not)
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.commands import CHAPTERS  # noqa: E402
from labs.run import duration, seconds, value  # noqa: E402

FOLDER = {int(p.name[:2]): p.name for p in sorted((ROOT / "docs").glob("[0-9][0-9]-*")) if p.is_dir() and "26-a-" not in p.name}


def number(x):
    if float(x).is_integer() and abs(x) < 1e6:
        return f"{int(x):,}"
    return f"{x:.0f}" if abs(x) >= 100 else f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}" if abs(x) >= 1 else f"{x:.3f}".rstrip("0")


def expected(row):
    if not row["full_ref"]:
        return ""
    record, parts = json.loads((ROOT / row["full_ref"].format(m="full")).read_text()), []
    for path, what, factor, unit, _ in row["full_keys"]:
        v = f"{number(value(record, path) * factor)}{'' if unit in ('°', '') else ' '}{unit}".replace("-", "−", 1)
        parts.append(f"{what} **{v}**".replace("-0.5 expected", "−0.5 expected"))
    text = "; ".join(parts)
    return text[0].upper() + text[1:]


def memory(row):
    name = row["time"][1] if isinstance(row["time"], tuple) else row["time"]
    p = ROOT / (name or "none").format(m="full")
    if not p.exists():
        return ""
    m = json.loads(p.read_text())["memory"]
    return f"{max(m.get('peak_self_bytes') or 0, m.get('peak_largest_child_bytes') or 0) / 1e9:.1f} GB"


def run_table():
    out = ["::: {.cn-rows .cn-run}", "| Command | It computes | Short run | `--full` | Memory | Result of `--full` |", "|:--|:--|--:|--:|--:|:--|"]
    for n, r in CHAPTERS.items():
        out.append(f"| `python -m labs.run {n}` | [{r['title']}](../{FOLDER[n]}/index.qmd) | {duration(seconds(r, 'smoke'))} | "
                   f"{duration(seconds(r, 'full'))} | {memory(r)} | {expected(r)} |")
    return "\n".join([*out, ":::"])


def ranges(numbers):
    out, numbers = [], sorted(numbers)
    for n in numbers:
        if out and out[-1][1] == n - 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}, {b}" if b == a + 1 else f"{a}–{b}" for a, b in out)


def size(b):
    return f"{b / 1e9:.2f} GB" if b >= 1e9 else f"{b / 1e6:.1f} MB" if b >= 1e5 else f"{b / 1e3:.1f} kB"


SITES = {"calibration": "Calibration", "ground_truth_map": "Surveys", "novel_view": "Benchmark images",
         "keble-college-04": "Keble College 04, the walk of most chapters", "keble-college-0": "Keble College 02, 03 and 05",
         "observatory-quarter": "Observatory Quarter 01 and 02", "sequences": "Blenheim Palace and Christ Church"}


def data_tables():
    files, groups = json.loads((ROOT / "configs/data.json").read_text())["files"], {k: [] for k in SITES}
    for f in files:
        key = next(k for k in SITES if f["path"].startswith(k) or f["path"].startswith("sequences/") and k in f["path"])
        groups[key].append(f)
    out = []
    for key, title in SITES.items():
        g = groups[key]
        prefix = {"calibration": "calibration/", "ground_truth_map": "ground_truth_map/", "keble-college-04": "sequences/2024-03-12-keble-college-04/",
                  "novel_view": "novel_view_synthesis_benchmark/training_data/"}.get(key, "sequences/")
        out += [f"### {title}", "", f"{'One file' if len(g) == 1 else f'{len(g)} files'}, {size(sum(f['bytes'] for f in g))}, below `{prefix}`", "",
                "::: {.cn-rows .cn-data}", "| File | Size | Contents | Chapters |", "|:--|--:|:--|:--|"]
        out += [f"| `{f['path'][len(prefix):]}` | {size(f['bytes'])} | {f['use']} | {ranges(f['chapters'])} |" for f in g] + [":::", ""]
    return "\n".join(out).rstrip()


def checksums():
    files = json.loads((ROOT / "configs/data.json").read_text())["files"]
    return "```text\n" + "\n".join(f"{f['sha256']}  {f['path']}" for f in files) + "\n```"


TABLES = {"toc/run.qmd": {"run-table": run_table}, "toc/data.qmd": {"data-tables": data_tables, "checksums": checksums}}


def main():
    stale = []
    for page, tables in TABLES.items():
        path = ROOT / "docs" / page
        old = new = path.read_text()
        for name, make in tables.items():
            new, n = re.subn(rf"(<!-- generated:{name} -->\n).*?(<!-- /generated:{name} -->)", lambda m: m[1] + make() + "\n" + m[2], new, flags=re.S)
            assert n == 1, (page, name)
        if new != old:
            stale.append(page)
            if "--check" not in sys.argv:
                path.write_text(new)
    print(("differs from its sources: " if "--check" in sys.argv else "written: ") + ", ".join(stale) if stale else "both pages agree with their sources")
    return bool(stale) and "--check" in sys.argv


if __name__ == "__main__":
    raise SystemExit(main())
