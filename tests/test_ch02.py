"""Known-answer tests for Chapter 2: run records, the sphere lab and the file exports. No dataset needed.

    python -m pytest tests            or            python tests/test_ch02.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recon3d import runrec                                         # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def test_sha256_published_vector():
    # FIPS 180-2, appendix B.1: SHA-256("abc")
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(b"abc")
    assert runrec.sha256_file(f.name, chunk=2) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_config_hash_ignores_key_order_only():
    a = runrec.config_hash({"voxel": 0.05, "tau": 0.15})
    assert a == runrec.config_hash({"tau": 0.15, "voxel": 0.05})
    assert a != runrec.config_hash({"voxel": 0.05, "tau": 0.16}) and a != runrec.config_hash({"voxel": 0.05})


def test_record_contents():
    d = Path(tempfile.mkdtemp())
    inp = d / "input.bin"; inp.write_bytes(bytes(range(256)) * 4)          # 1,024 bytes
    with runrec.RunRecord(d, config={"k": 1}, inputs=[inp]) as rec:
        x = np.ones(300 * 2**20 // 8)                                     # 300 MiB that must show in the peak
        rec.extra["checksum"] = float(x.sum())
    r = json.loads((d / "run.json").read_text())
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    assert r["code"]["commit"] == head and isinstance(r["code"]["dirty"], bool)
    assert r["inputs"][0]["bytes"] == 1024 and r["inputs"][0]["path"] == "input.bin"   # never an absolute path
    assert r["memory"]["peak_self_bytes"] >= 300 * 2**20
    assert r["status"] == "ok" and r["extra"]["checksum"] == 300 * 2**20 / 8
    assert r["time"]["elapsed_s"] >= 0 and r["config"]["sha256"] == runrec.config_hash({"k": 1})
    assert platform_free_of_hostname(r)


def platform_free_of_hostname(r):
    import socket
    return socket.gethostname() not in json.dumps(r)


def test_failed_run_is_recorded():
    d = Path(tempfile.mkdtemp())
    try:
        with runrec.RunRecord(d):
            raise ValueError("deliberate")
    except ValueError:
        pass
    assert json.loads((d / "run.json").read_text())["status"] == "ValueError: deliberate"



def test_public_path_never_leaks_the_machine_layout():
    assert runrec.public_path("/somewhere/outside/x.npz") == "x.npz"
    assert runrec.public_path("runs/ch01/fig/x.npz") == "runs/ch01/fig/x.npz"
    assert runrec.public_path("../outside/x.npz") == "x.npz"
    assert runrec.public_path(REPO / "labs/ch02/sphere.py") == "labs/ch02/sphere.py"


def test_sphere_smoke_meets_its_criteria_and_meshing_floor():
    from labs.ch02 import sphere
    r = sphere.run(0.05, 5_000)
    assert r["S1"] and r["S2"] and r["S3"]
    assert r["floor"]["median_abs_m"] <= r["predicted_bound_m"]          # meshing alone stays under v^2 / (8R)
    assert abs(r["shifted"]["fit_err_m"] - r["mesh"]["fit_err_m"]) < 1e-9       # a free-centre fit cannot see a shift


def test_glb_writer_follows_the_spec():
    from labs.ch02.export import glb_check, write_glb
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float); f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    n = v - v.mean(0); n /= np.linalg.norm(n, axis=1, keepdims=True)
    p = Path(tempfile.mkdtemp()) / "t.glb"; write_glb(p, v, n, f)
    r = glb_check(p, 4, 4)
    assert r["PASS"] and r["file_bytes"] % 4 == 0 and r["file_bytes"] == r["declared_length"]


def test_a_record_without_git_does_not_claim_a_clean_tree(monkeypatch, tmp_path):
    monkeypatch.setattr(runrec, "REPO", tmp_path); monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))      # no repository here
    with runrec.RunRecord(tmp_path / "run"):
        pass
    assert json.loads((tmp_path / "run/run.json").read_text())["code"] == dict(commit="", dirty=None)


def test_public_path_reads_the_data_root_as_the_data_module_does(monkeypatch):
    monkeypatch.setenv("SPIRES_ROOT", "~/no-such-data")                    # recon3d.spires expands the tilde
    assert runrec.public_path(Path("~/no-such-data/sequences/x.zip").expanduser()) == "data/sequences/x.zip"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and not f.__code__.co_argcount]   # the rest need pytest
    for n, f in tests:
        f(); print("PASS", n)
    print(f"{len(tests)} passed")
