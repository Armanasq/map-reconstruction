"""Run records: what produced a run's outputs, written next to them as run.json.

    with RunRecord(run_dir, config={"voxel": 0.05}, inputs=[path_a, path_b]) as rec:
        ...                       # the run; rec.extra["..."] = ... adds fields
    # run_dir/run.json now holds:
    #   code     git commit of the repository and whether the working tree had uncommitted changes ("" and null if git
    #            could not be asked, for example in a downloaded archive)
    #   config   the configuration and a SHA-256 of its canonical JSON form (key order does not matter)
    #   inputs   size and SHA-256 of each input file, its path relative to the data folder or the repository
    #   machine  OS, Python, CPU model and count, memory, GPUs and the versions of the main packages
    #   time     start and end (UTC) and elapsed seconds
    #   memory   peak resident memory of this process and of its largest child process
    #   status   "ok", or the exception that ended the run
The host name is left out on purpose: run records are published with the results.
"""
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PACKAGES = ("numpy", "scipy", "scikit-image", "open3d", "openvdb", "vdbfusion")
REPO = Path(__file__).resolve().parents[1]


def sha256_file(path, chunk=1 << 23):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def public_path(p):
    """Path as published: relative to the dataset root or the repository, else as given if it is relative and stays
    below the working folder, else the bare file name. Never absolute."""
    given = Path(p); p = given.resolve()
    for root, tag in ((Path(os.environ.get("SPIRES_ROOT", REPO / "data/spires")).expanduser().resolve(), "data"), (REPO, "")):
        try:
            return str(Path(tag) / p.relative_to(root)) if tag else str(p.relative_to(root))
        except ValueError:
            pass
    return str(given) if not given.is_absolute() and ".." not in given.parts else p.name


def _git(*args):
    """What git prints, or None if it could not answer: an empty answer to `git status` means a clean tree, no answer does not."""
    try:
        r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def machine():
    cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor()
    mem = next((int(l.split()[1]) * 1024 for l in Path("/proc/meminfo").read_text().splitlines()
                if l.startswith("MemTotal")), None) if Path("/proc/meminfo").exists() else None
    try:
        gpus = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=10).stdout.split("\n")
    except (OSError, subprocess.TimeoutExpired):
        gpus = []
    pk = {}
    for p in PACKAGES:
        try:
            pk[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return dict(os=platform.platform(), python=sys.version.split()[0], cpu=cpu, cpu_count=os.cpu_count(),
                memory_bytes=mem, gpus=[g.strip() for g in gpus if g.strip()], packages=pk)


class RunRecord:
    def __init__(self, run_dir, config=None, inputs=()):
        self.dir = Path(run_dir); self.config = config or {}; self.inputs = [Path(p) for p in inputs]; self.extra = {}

    def __enter__(self):
        self.t0 = time.time(); self.dir.mkdir(parents=True, exist_ok=True)
        changes = _git("status", "--porcelain")
        self.rec: dict = dict(code=dict(commit=_git("rev-parse", "HEAD") or "", dirty=None if changes is None else bool(changes)),
                        config=dict(values=self.config, sha256=config_hash(self.config)),
                        inputs=[dict(path=public_path(p), bytes=p.stat().st_size, sha256=sha256_file(p)) for p in self.inputs],
                        machine=machine())
        return self

    def __exit__(self, kind, value, tb):
        t1 = time.time()
        kb = lambda who: resource.getrusage(who).ru_maxrss * 1024           # Linux reports kilobytes
        self.rec.update(time=dict(start=datetime.fromtimestamp(self.t0, timezone.utc).isoformat(timespec="seconds"),
                                  end=datetime.fromtimestamp(t1, timezone.utc).isoformat(timespec="seconds"),
                                  elapsed_s=round(t1 - self.t0, 3)),
                        memory=dict(peak_self_bytes=kb(resource.RUSAGE_SELF), peak_largest_child_bytes=kb(resource.RUSAGE_CHILDREN)),
                        status="ok" if kind is None else f"{kind.__name__}: {value}", extra=self.extra)
        (self.dir / "run.json").write_text(json.dumps(self.rec, indent=1))
        return False                                                        # never swallow the run's exception
