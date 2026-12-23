"""Chapter 7: why the scan of k1 prefers a larger k1 than Kalibr's. Are the college's edges curved?

    python -m labs.ch07.diag_scan OUT_DIR [--smoke]

lines.py scans k1 and records how straight the straightest quarter of the edge chains is. The score keeps falling above
Kalibr's value. Test: replace every chain by an exactly straight edge at the same place and add the chain's own
residuals back in shuffled order. That keeps the size of the residuals and removes any curvature. Rule, written before
the full run: if the shuffled copies also have their lowest score at the upper end of the scan, curved edges are not
needed to explain the fall. Known answer: without residuals the copies are straight at dk1 = 0, to 1e-6 px.
Writes diag_scan.json. The rule was used first in an independent review of the chapter, on cam0.
"""
import json, sys, zipfile
from pathlib import Path
import numpy as np
from labs.ch07.lines import chains, straight
from recon3d.camera import Fisheye, image_array
from recon3d.spires import ROOT, seq_dir

DK = np.round(np.arange(-0.03, 0.0301, 0.01), 3)


def straightened(cam, uv):
    """The pixels moved to the nearest straight edge: their rays laid into the plane that fits them best."""
    r = cam.unproject(uv); n = np.linalg.svd(r, full_matrices=False)[2][-1]; r = r - np.outer(r @ n, n)
    return cam.project(r / np.linalg.norm(r, axis=1)[:, None])


def main(out, smoke=False):
    out = Path(out) / ("smoke" if smoke else "full"); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(0)
    z = zipfile.ZipFile(seq_dir("kb04") / "raw/images.zip"); res = dict(dk1=DK.tolist())
    for c in range(3):
        cam = Fisheye.from_yaml(ROOT / f"calibration/cam{c}.yaml")
        names = sorted(x for x in z.namelist() if x.startswith(f"cam{c}/") and x.endswith(".jpg")); m = 2 if smoke else 30
        found = [q for i in np.linspace(0, len(names) - 1, m + 2).astype(int)[1:-1] for q in chains(image_array(z.read(names[i])) / 255 @ [0.299, 0.587, 0.114], cam)]
        line = [straightened(cam, q) for q in found]; copy = [s + (q - s)[rng.permutation(len(q))] for q, s in zip(found, line)]
        score = lambda Q: [float(np.percentile([straight(cam.with_k(cam.k + [d, 0, 0, 0]), q) for q in Q], 25)) for d in DK]
        r = dict(chains=len(found), known_answer_px=float(max(straight(cam, q) for q in line)), real=score(found), shuffled=score(copy))
        r["shuffled_lowest_at"] = float(DK[np.argmin(r["shuffled"])]); r["real_lowest_at"] = float(DK[np.argmin(r["real"])])
        if r["known_answer_px"] > 1e-6:
            raise SystemExit(f"cam{c}: the straightened edges are {r['known_answer_px']} px off a line")
        res[f"cam{c}"] = r
    (out / "diag_scan.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
