"""Second cause test for the full run's trajectory error (after diag_ate.py refuted accumulated drift): the full run
uses one frame every 2 s, the smoke run one every 0.5 s, and the smoke's 60 s gave an ATE of 0.080 m where 60 s
windows of the full run give a median of 0.25 m.

    python -W error -m labs.ch33.diag_spacing OUT_DIR

Rule, written before this script ran. H2 (frame spacing): the smoke run's 60 s reconstructed again from every 4th of
its frames (2 s apart, same code and settings) has an ATE above 0.2 m, more than 2.5 times the 0.080 m of the 0.5 s
reconstruction. Refuted if its ATE is below 0.12 m.
Result (runs/ch33/diag_spacing/diag_spacing.json): H2 refuted. The 30 frames 2 s apart gave an ATE of 0.069 m over
30 poses (84 of 90 images registered), as low as the 0.5 s reconstruction. The cause of the full run's larger error
was not found by these two tests.
"""
import json, sys
from pathlib import Path
from scipy.spatial import cKDTree
from recon3d import spires as SP
from recon3d.pcd import read_pcd, xyz
from labs.ch33 import sfm as S


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    img = S.Images(); fr = S.frames(img, True)[::4]
    models = S.build(out, img, fr)
    tree = cKDTree(xyz(read_pcd(SP.tls_path("kb04"))).astype("float64"))
    res, S2, S3, traj, pts, _ = S.evaluate(models, fr, 3 * len(fr), tree)
    r = dict(frames=len(fr), models=res["models"], trajectory=traj, points=pts, S2=S2, S3=S3)
    r["H2_supported"] = bool(traj["ate_m"] > 0.2); r["H2_refuted"] = bool(traj["ate_m"] < 0.12)
    print(r); (out / "diag_spacing.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
