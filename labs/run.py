"""Run one chapter's main lab and compare what it writes with the published record.

    python -m labs.run 18            the short run: real data, small amount
    python -m labs.run 18 --full     the published run
    python -m labs.run 18 --check    compare files that are already there, run nothing
    python -m labs.run --list        every chapter with its runtime

Exit code 0 means that every value compared agrees. A lab may itself end with an error code because one of the chapter's
acceptance checks fails, as it did in the published run; the comparison below decides whether yours went the same way.
Uses the standard library only, so that it starts in the GPU environment as well.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from labs.commands import CHAPTERS
from recon3d.datafiles import files, state


def value(record, path):
    """record["a"]["b/c"][0] for the path "a/b/c/0": keys may contain slashes, numbers index lists."""
    if isinstance(record, list):
        head, _, rest = path.partition("/")
        return value(record[int(head)], rest) if rest else record[int(head)]
    if path in record:
        return record[path]
    for key in sorted(record, key=len, reverse=True):
        if path.startswith(key + "/"):
            try:
                return value(record[key], path[len(key) + 1:])
            except (KeyError, IndexError, ValueError, TypeError):
                pass
    raise KeyError(path)


def seconds(row, mode):
    """Published runtime, or None where there is no record of it."""
    name = row["time"]
    if isinstance(name, tuple):
        name = name[mode == "full"]
    name = name and name.format(m=mode)
    if name and Path(name).exists():
        return json.loads(Path(name).read_text())["time"]["elapsed_s"]
    return row["measured"].get(mode)


def agree(mine, book, tol):
    return abs(mine - book) <= tol * max(abs(book), 1e-12)


def compare(row, mode):
    out, ref, keys = (row["out"], row["ref"], row["keys"]) if mode == "smoke" else (row["full_out"], row["full_ref"], row["full_keys"])
    out = Path(out.format(m=mode))
    if not out.exists():
        print(f"{out} was not written")
        return False
    mine = json.loads(out.read_text())
    if ref is None:
        print(f"{out} written. {row['note'][0].upper()}{row['note'][1:]}")
        return True
    book, same = json.loads(Path(ref.format(m=mode)).read_text()), True
    for path, what, factor, unit, tol in keys:
        a, b = value(mine, path), value(book, path)
        ok = agree(a, b, tol)
        same &= ok
        print(f"  {'agrees' if ok else 'DIFFERS'}  {what}: {a * factor:.6g} {unit}, published {b * factor:.6g} {unit}")
    return same


def missing(row, mode):
    return [(p.format(m=mode), how) for p, how in row["needs"] if not Path(p.format(m=mode)).exists()]


def duration(s):
    return "" if s is None else "< 1 s" if s < 1 else f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("chapter", type=int, nargs="?")
    for flag in ("full", "check", "list"):
        a.add_argument("--" + flag, action="store_true")
    a = a.parse_args()
    if a.list or a.chapter is None:
        for n, r in CHAPTERS.items():
            print(f"{n:>3}  {duration(seconds(r, 'smoke')):>7} {duration(seconds(r, 'full')):>7}  {r['title']}")
        return 0
    row, mode = CHAPTERS[a.chapter], "full" if a.full else "smoke"
    if not a.check:
        absent = missing(row, mode)
        for path, how in absent:
            print(f"{path} is missing. It comes from: {how}")
        root = os.environ.setdefault("SPIRES_ROOT", "data/spires")
        for f in files(a.chapter):
            s = state(f, root)
            if s != "whole" and not f.get("optional"):
                print(f"{s}: {root}/{f['path']}")
                absent.append(f) if s != "missing" else print("  the chapter's pages read it, the lab may not")
        if absent:
            return 2
        Path((row["out"] if mode == "smoke" else row["full_out"]).format(m=mode)).parent.mkdir(parents=True, exist_ok=True)
        begin = time.time()
        for call in row["short"] if mode == "smoke" else row["full"]:
            print("$ python -W error -m", call, flush=True)
            code = subprocess.run([sys.executable, "-W", "error", "-m", *call.split()]).returncode
            if code:
                print(f"ended with code {code}")
        print(f"\n{duration(time.time() - begin)}, published {duration(seconds(row, mode)) or 'without a time'}")
    return 0 if compare(row, mode) else 1


if __name__ == "__main__":
    raise SystemExit(main())
