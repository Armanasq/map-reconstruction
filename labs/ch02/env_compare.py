"""Section 2.1: what the dependency list resolves to today, against the lock file.

    micromamba create -n probe --dry-run --json -f configs/environment.yml > solve.json
    python -m labs.ch02.env_compare solve.json OUT.json

The dry run solves the environment without installing anything. Writes, for every package in either environment, its
version in each, and prints the packages whose versions differ among those the course imports directly.
"""
import json
import re
import sys
from pathlib import Path

LOCK = Path(__file__).resolve().parents[2] / "configs/conda-linux-64.lock"
WATCH = ("python", "numpy", "scipy", "scikit-image", "open3d", "openvdb", "pillow", "matplotlib", "eigen", "tbb",
         "pybind11", "gxx", "cmake")


def lock_versions(path=LOCK):
    out = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"https://\S+/(?:linux-64|noarch)/(.+)-([^-]+)-([^-]+)\.(?:conda|tar\.bz2)", line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


def main(solve, out):
    yml = {p["name"]: p["version"] for p in json.loads(Path(solve).read_text())["actions"]["LINK"]}
    lock = lock_versions()
    both = set(yml) & set(lock)
    differ = sorted(p for p in both if yml[p] != lock[p])
    res = dict(packages_yml=len(yml), packages_lock=len(lock), common=len(both), same_version=len(both) - len(differ),
               only_yml=sorted(set(yml) - set(lock)), only_lock=sorted(set(lock) - set(yml)),
               watched={p: dict(yml=yml.get(p), lock=lock.get(p)) for p in WATCH})
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(res, indent=1))
    print(f"yml {len(yml)} packages, lock {len(lock)}, common {len(both)}, same version {len(both) - len(differ)}")
    for p in WATCH:
        print(f"  {p:14s} yml {str(yml.get(p)):12s} lock {lock.get(p)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
