"""Write the Chapter 10 tables into docs/10-the-oxford-spires-dataset/.

    python labs/ch10/chart.py RUNS_CH10

RUNS_CH10 holds inventory/full/inventory.json.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from labs.ch01.chart import put                                     # noqa: E402
from labs.ch10.inventory import TABLE3                              # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d.docpages import ChapterDoc  # noqa: E402
DOC = ChapterDoc("10-the-oxford-spires-dataset")
# raw/imu.csv of these two was downloaded after the inventory was taken
IMU_LATER = ("2024-03-12-keble-college-03", "2024-03-13-observatory-quarter-01")
SHORT = lambda k: k[11:].replace("-college", "").replace("observatory-quarter", "obs. quarter").replace("-palace", "").replace("christ-church", "christ church").replace("-", " ").title()


def sequences(d):
    out = "| Sequence | duration (min) | path (m) | raw files here |\n|---|---:|---:|---|\n"
    for k, v in d["sequences"].items():
        raw = ", ".join(x for x, f in (("LiDAR", "lidar"), ("images", "cameras")) if f in v) + (", IMU" if "raw/imu.csv" in v["files"] or k in IMU_LATER else "")
        out += f"| {SHORT(k)} | {v['duration_s'] / 60:.1f} | {v['path_m']:.0f} | {raw or 'none'} |\n"
    return out.rstrip("\n")


def ate(d):
    out = "| Sequence | VILENS-SLAM | HBA | COLMAP | free scale |\n|---|---:|---:|---:|---:|\n"
    for k, v in d["sequences"].items():
        p = TABLE3[k]; a = v["ate"]
        cell = lambda e, i: f"{a[e]['rms_m']:.3f} ({p[i]:.2f})" if e in a and p[i] is not None else "–"
        out += f"| {SHORT(k)} | {cell('vilens-slam', 1)} | {cell('hba', 2)} | {cell('colmap', 3)} | " + (f"{a['colmap_sim3']['rms_m']:.3f}" if "colmap_sim3" in a else "–") + " |\n"
    return out.rstrip("\n")


def sizes(d):
    v = d["sequences"]["2024-03-12-keble-college-04"]["files"]
    gb = lambda b: f"{b / 1e9:.1f} GB" if b >= 1e9 else f"{b / 1e6:.1f} MB" if b >= 5e4 else f"{b / 1e3:.0f} kB"
    rows = [(f, gb(b)) for f, b in sorted(v.items(), key=lambda x: -x[1])]
    return "| File (Keble College 04) | size |\n|---|---:|\n" + "\n".join(f"| `{f}` | {s} |" for f, s in rows)


if __name__ == "__main__":
    d = json.loads((Path(sys.argv[1]) / "inventory/full/inventory.json").read_text()); doc = DOC.read_text()
    doc = put(doc, "sequence-table", sequences(d)); doc = put(doc, "ate-table", ate(d)); doc = put(doc, "size-table", sizes(d))
    DOC.write_text(doc); print("updated", DOC)
