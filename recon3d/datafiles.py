"""The dataset files of the course: which are here, whether they are whole, and the command that fetches the rest.

    python -m recon3d.datafiles                 every file of configs/data.json, by size
    python -m recon3d.datafiles --chapter 7     only what Chapter 7 reads
    python -m recon3d.datafiles --hash          compare the SHA-256 as well (reads every byte)

configs/data.json holds path, size and SHA-256. Both agree with the publisher's own listing of the files.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

LIST = Path(__file__).resolve().parents[1] / "configs/data.json"


def files(chapter=None):
    return [f for f in json.loads(LIST.read_text())["files"] if chapter is None or chapter in f["chapters"]]


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def state(entry, root, hashes=False):
    """'whole', 'missing', 'size 12 of 34' or 'other content' for one entry below root."""
    path = Path(root) / entry["path"]
    if not path.exists():
        return "missing"
    size = path.stat().st_size
    if size != entry["bytes"]:
        return f"size {size:,} of {entry['bytes']:,}"
    return "other content" if hashes and sha256(path) != entry["sha256"] else "whole"


def fetch(entries, root):
    if not entries:
        return ""
    head = f"hf download {json.loads(LIST.read_text())['dataset']} --repo-type dataset --local-dir {root}"
    return " \\\n    ".join([head, *(e["path"] for e in entries)])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--chapter", type=int)
    a.add_argument("--hash", action="store_true")
    a.add_argument("--root", default=os.environ.get("SPIRES_ROOT", "data/spires"))
    a = a.parse_args()
    entries = files(a.chapter)
    found = [(e, state(e, a.root, a.hash)) for e in entries]
    for e, s in found:
        print(f"{s:<14} {e['bytes'] / 1e6:>9,.1f} MB  {e['path']}{'  (optional)' if e.get('optional') else ''}")
    bad = [e for e, s in found if s != "whole" and not (e.get("optional") and s == "missing")]
    print(f"{sum(s == 'whole' for _, s in found)} of {len(found)} files are whole")
    if bad:
        print(f"\n{sum(e['bytes'] for e in bad) / 1e9:.1f} GB to fetch:\n\n{fetch(bad, a.root)}")
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
