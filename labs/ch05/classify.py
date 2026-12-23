"""Chapter 5 lab: label the laser survey around Keble College 04 as planar, edge, thin or vegetated.

    python -m labs.ch05.classify CH01_RUN OUT_DIR [--smoke]

CH01_RUN holds tls.npz (the survey around the sequence, 4 cm voxels, with colour) and fig/ (the façade frame of
Figure 1.2). The labels (recon3d.geom.label) come from the eigenvalues of the 32 nearest neighbours within 25 cm. Three
thresholds are chosen on one synthetic scene and tested on another; the real survey has no reference labels, so two
other signals stand in for them (only the colour of R2 is independent).

Synthetic scenes sample surfaces at 2,500 points per m^2 with 2 mm noise and keep the first point in each 4 cm voxel,
as tls.npz was made. Labelled: planar (farther than 0.3 m from any border or edge), edge (within 4 cm of a dihedral
edge line), thin (cylinders and a wire), vegetated (points and small random leaves in a ball). Points in between are
not scored. Training scene: dihedrals of 90 and 120 degrees, cylinders of radius 1.5 and 4 cm, two balls of 0.6 m.
Test scene: 100 and 135 degrees, radius 2.5 and 3 cm, balls of 0.5 and 0.8 m, another seed.

Checks, written before running:
 T1 on the test scene every class has a recall of at least 0.85 with the thresholds chosen on the training scene.
 R1 (real; agreement only, since the cells are chosen as flat from the same points the labels use) survey points inside the flat façade cells of Chapter 3 (0.5 m cells,
    survey plane RMS < 4 mm, normal within 10 degrees of the façade normal), more than 10 cm from the cell border, are
    at least 90 % planar.
 R2 (real, colour is not used by the labels) the excess-green index ExG = 2g - r - b of normalised colour has a median
    at least 0.05 higher on points labelled vegetated than on points labelled planar.
Reported: label shares over the whole survey, the chosen thresholds, the confusion matrix on both synthetic scenes.
Added after the first full run: a profile of what the survey's edge class holds (its s3, and the share of its normals
within 25 degrees of vertical).
Writes labels.npz (uint8 per point of tls.npz, in its order), classify.json and figure data.
SMOKE (--smoke): the synthetic part unchanged, the survey within 15 m of the doorway of Figure 1.2.

Result of the first full run: R1 and R2 pass, T1 FAILS (test recall of thin 0.651). Cause, measured afterwards on both
scenes: on the training scene every thin threshold of the grid (2 to 5 cm) gives the same score, because the 1.5 cm
cylinder (cross-section sd 1.1 cm) passes all of them and the 4 cm cylinder fails the elongation rule at all of them
(s1 / s2 = 1.74: 32 neighbours on a fat cylinder span only a short length of it). max() kept the first of the tied
values, 2 cm. The test scene's 3 cm cylinder has a cross-section sd of 2.25 cm (r / sqrt(2) = 2.12 cm) and is labelled
edge. With 3 cm the test recall of thin would be 1.0, but choosing it after seeing the test scene is tuning on the
test, so the thresholds stay as chosen and T1 stays failed.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from recon3d import geom
from recon3d.runrec import RunRecord

VOX, DENS, NOISE = 0.04, 2500, 0.002


def voxel_first(p, v=VOX):
    k = np.floor(p / v).astype(np.int64); _, i = np.unique(k, axis=0, return_index=True)
    return np.sort(i)


def patch(rng, origin, e1, e2, w, h):
    n = rng.poisson(DENS * w * h); uv = rng.uniform(0, 1, (n, 2)) * [w, h]
    return origin + uv[:, :1] * e1 + uv[:, 1:] * e2


def scene(rng, angles, radii, balls):
    P, L, off = [], [], 0.0
    def add(p, lab):
        P.append(p); L.append(lab)
    # a free plane 3 x 3 m: planar beyond 0.3 m of its border
    p = patch(rng, np.array([off, 0, 0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 3, 3)
    inner = np.all((p[:, :2] - [off, 0] > 0.3) & (p[:, :2] - [off, 0] < 2.7), 1)
    add(p, np.where(inner, 1, -1)); off += 5
    for a in angles:                                                           # dihedral, edge along y at (off, *, 0)
        t = np.radians(a); d2 = np.array([np.cos(np.pi - t), 0, np.sin(np.pi - t)])
        for e in (np.array([1.0, 0, 0]), d2):
            p = patch(rng, np.array([off, 0, 0]), e, np.array([0, 1.0, 0]), 2, 3)
            s = (p - [off, 0, 0]) @ e; y = p[:, 1]
            lab = np.where((s < 0.04) & (y > 0.3) & (y < 2.7), 2, np.where((s > 0.3) & (s < 1.7) & (y > 0.3) & (y < 2.7), 1, -1))
            add(p, lab)
        off += 5
    for r in radii + [0.005]:                                                   # cylinders and a wire, 2 m tall
        n = rng.poisson(DENS * 2 * np.pi * max(r, 0.02) * 2); th = rng.uniform(0, 2 * np.pi, n); z = rng.uniform(0, 2, n)
        add(np.c_[off + r * np.cos(th), r * np.sin(th), z], np.where((z > 0.3) & (z < 1.7), 3, -1)); off += 2
    for R in balls:                                                             # vegetation: scattered points and leaves
        c = np.array([off, 0, 1.5]); n = int(DENS * 1.2 * 4 * np.pi * R ** 2)
        v = rng.normal(size=(n, 3)); v *= (R * rng.uniform(0, 1, (n, 1)) ** (1 / 3)) / np.linalg.norm(v, axis=1, keepdims=True)
        leaves = []
        for _ in range(int(60 * R ** 3 / 0.125)):
            q = rng.normal(size=(2, 3)); q /= np.linalg.norm(q, axis=1, keepdims=True)
            leaves.append(patch(rng, c + rng.normal(size=3) * R / 2, q[0], q[1], 0.06, 0.06))
        p = np.r_[c + v, np.concatenate(leaves)]; add(p, np.where(np.linalg.norm(p - c, axis=1) < R * 0.8, 4, -1)); off += 2 * R + 2
    p = np.concatenate(P); lab = np.concatenate(L); p = p + rng.normal(0, NOISE, p.shape)
    i = voxel_first(p); return p[i], lab[i]


def recalls(pred, lab):
    cm = np.zeros((4, 5), int)
    for t in range(1, 5):
        for q in range(5):
            cm[t - 1, q] = int(((lab == t) & (pred == q)).sum())
    return cm, cm[np.arange(4), np.arange(1, 5)] / np.maximum(cm.sum(1), 1)


def main(ch01, out, smoke):
    ch01 = Path(ch01); out = Path(out) / ("smoke" if smoke else "full")
    grid = dict(flat=[0.004, 0.006, 0.008, 0.012], thin=[0.02, 0.03, 0.04, 0.05], scatter=[0.15, 0.2, 0.25, 0.3, 0.4])
    cfg = dict(k=geom.K, radius=geom.RADIUS, min_n=geom.MIN_N, voxel=VOX, density=DENS, noise=NOISE, grid=grid, smoke=smoke)
    with RunRecord(out, cfg, [ch01 / "tls.npz"]) as rec:
        res = {}
        feats = {}
        for name, seed, ang, rad, balls in (("train", 1, [90, 120], [0.015, 0.04], [0.6, 0.6]), ("test", 2, [100, 135], [0.025, 0.03], [0.5, 0.8])):
            p, lab = scene(np.random.default_rng(seed), ang, rad, balls); tree = cKDTree(p)
            lam, _, n = geom.local_pca(p, tree); feats[name] = (lam, n, lab); res[f"{name}_points"] = int(len(p))
        best = max(itertools.product(*grid.values()), key=lambda th: recalls(geom.label(feats["train"][0], feats["train"][1], *th), feats["train"][2])[1].mean())
        th = dict(zip(grid, best)); res["thresholds"] = th
        for name in ("train", "test"):
            cm, rc = recalls(geom.label(feats[name][0], feats[name][1], **th), feats[name][2])
            res[name] = dict(confusion_rows_true_planar_edge_thin_veg_cols_pred_0to4=cm.tolist(), recall=dict(zip(["planar", "edge", "thin", "vegetated"], rc.tolist())))
        T1 = dict(recall=res["test"]["recall"], PASS=bool(min(res["test"]["recall"].values()) >= 0.85))

        from labs.ch01.facade import to_frame
        t = np.load(ch01 / "tls.npz"); off = t["offset"]; x = t["xyz"].astype(np.float64); rgb = t["rgb"].astype(np.float64)
        fr = to_frame(x + off, off)
        sel = np.ones(len(x), bool) if not smoke else (np.linalg.norm(fr, axis=1) < 15)
        tree = cKDTree(x[sel]); lam, nrm, n = geom.local_pca(x[sel], tree)
        lab = np.zeros(len(x), np.uint8); lab[sel] = geom.label(lam, n, **th)
        res["survey_points"] = int(sel.sum())
        res["shares"] = {geom.NAMES[c]: float((lab[sel] == c).mean()) for c in range(5)}
        le = lab[sel]; s3 = np.sqrt(lam[:, 2]); up = np.abs(nrm[:, 2]) > np.cos(np.radians(25))
        res["edge_profile"] = dict(s3_p25_mm=float(np.percentile(s3[le == 2], 25) * 1e3), s3_p50_mm=float(np.median(s3[le == 2]) * 1e3),
                                   share_s3_below_8mm=float((s3[le == 2] < 0.008).mean()), share_normal_vertical=float(up[le == 2].mean()),
                                   planar_share_normal_vertical=float(up[le == 1].mean()))
        # R1: Chapter 3's flat cells, rebuilt from the survey with the same rule
        box = sel & (np.abs(fr[:, 0]) < 4) & (fr[:, 2] > 0) & (fr[:, 2] < 8.5) & (fr[:, 1] > -1.5) & (fr[:, 1] < 4)
        idx = np.nonzero(box)[0]; sv = fr[idx]; inside = []; ncell = 0
        for a0 in np.arange(-4, 4, 0.5):
            for h0 in np.arange(0, 8.5, 0.5):
                m = (sv[:, 0] >= a0) & (sv[:, 0] < a0 + 0.5) & (sv[:, 2] >= h0) & (sv[:, 2] < h0 + 0.5)
                if m.sum() < 100:
                    continue
                q = sv[m] - sv[m].mean(0); nn = np.linalg.svd(q, full_matrices=False)[2][-1]; nn *= np.sign(nn[1])
                if np.sqrt(np.mean((q @ nn) ** 2)) < 0.004 and nn[1] > np.cos(np.radians(10)):
                    ncell += 1
                    mi = m & (sv[:, 0] > a0 + 0.1) & (sv[:, 0] < a0 + 0.4) & (sv[:, 2] > h0 + 0.1) & (sv[:, 2] < h0 + 0.4)
                    inside.append(idx[mi])
        inside = np.concatenate(inside) if inside else np.array([], int)
        r1 = {geom.NAMES[c]: float((lab[inside] == c).mean()) for c in range(5)} if len(inside) else {}
        R1 = dict(cells=ncell, points=int(len(inside)), shares=r1, PASS=bool(len(inside) and r1["planar"] >= 0.9))
        s = rgb / np.maximum(rgb.sum(1, keepdims=True), 1); exg = 2 * s[:, 1] - s[:, 0] - s[:, 2]
        med = {geom.NAMES[c]: float(np.median(exg[sel & (lab == c)])) if (sel & (lab == c)).any() else None for c in range(1, 5)}
        R2 = dict(median_exg=med, PASS=bool(med["vegetated"] is not None and med["vegetated"] - med["planar"] >= 0.05))
        res.update(T1=T1, R1=R1, R2=R2, PASS=bool(T1["PASS"] and R1["PASS"] and R2["PASS"])); rec.extra["PASS"] = res["PASS"]
        (out / "classify.json").write_text(json.dumps(res, indent=1))
        np.savez_compressed(out / "labels.npz", label=lab, offset=off)
        # figure data: the façade box in its own frame, and a top-down subsample
        fb = sel & (np.abs(fr[:, 0]) < 12) & (fr[:, 1] > -3) & (fr[:, 1] < 1.0) & (fr[:, 2] > -0.5) & (fr[:, 2] < 14)
        rng = np.random.default_rng(0); allp = np.nonzero(sel)[0]; sub = rng.choice(allp, min(len(allp), 1_500_000), replace=False)
        np.savez_compressed(out / "figure.npz", facade=np.c_[fr[fb], lab[fb]].astype(np.float32), top=np.c_[x[sub], lab[sub]].astype(np.float32))
    print(json.dumps({k: v for k, v in res.items() if k not in ("train", "test")}, indent=1)); print(json.dumps(res["test"]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--smoke" in sys.argv)
