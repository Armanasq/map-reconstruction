"""Registration without a starting guess: FPFH features, mutual matches, RANSAC. Written on Chapter 27's build page, Step 6."""
import numpy as np
from scipy.spatial import cKDTree

from recon3d.register import kabsch, transform


def features(P, cell=0.5, fine=0.2):
    """Points thinned to `cell` (Open3D's voxel filter) and their 33-number FPFH descriptors."""
    import open3d as o3d
    near = lambda r, n: o3d.geometry.KDTreeSearchParamHybrid(radius=r, max_nn=n)
    c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(fine).voxel_down_sample(cell)
    c.estimate_normals(near(1.0, 30))
    f = o3d.pipelines.registration.compute_fpfh_feature(c, near(5 * cell, 100))
    return np.asarray(c.points), np.asarray(f.data).T


def mutual_pairs(fs, ft):
    """Rows (i, j) of descriptors that are each other's nearest neighbour."""
    a = cKDTree(ft).query(fs)[1]; b = cKDTree(fs).query(ft)[1]; i = np.nonzero(b[a] == np.arange(len(a)))[0]
    return i, a[i]


def kabsch_batch(P, Q):
    """kabsch for a stack of point sets, P and Q (batch, n, 3). Returns R (batch, 3, 3) and t (batch, 3)."""
    p, q = P.mean(1, keepdims=True), Q.mean(1, keepdims=True)
    U, _, Vt = np.linalg.svd(np.swapaxes(P - p, 1, 2) @ (Q - q)); V, Ut = np.swapaxes(Vt, 1, 2), np.swapaxes(U, 1, 2)
    D = np.zeros(U.shape); D[:, 0, 0] = D[:, 1, 1] = 1; D[:, 2, 2] = np.sign(np.linalg.det(V @ Ut)); R = V @ D @ Ut
    return R, q[:, 0] - np.einsum("bij,bj->bi", R, p[:, 0])


def draws_needed(share, sure=0.99):
    """How many triples to draw so that one of them is all right with probability `sure`, if `share` of the pairs is right."""
    return int(np.ceil(np.log(1 - sure) / np.log(1 - share ** 3)))


def ransac(P, Q, seed=0, samples=100_000, batch=5_000, within=0.75, refits=50):
    """The rigid motion most of the matched rows agree on, and how many they are.

    The best triple's motion is refitted on the pairs within reach of it, those pairs are counted again, and so on until
    their set stays the same. Each round lowers sum min(d^2, within^2), so it cannot go in circles. refits=1 is the earlier
    behaviour: one refit, on the pairs that the triple happened to reach."""
    rng, best, most = np.random.default_rng(seed), None, -1
    for _ in range(samples // batch):
        k = rng.integers(0, len(P), (batch, 3)); A, B = P[k], Q[k]
        a = np.linalg.norm(A - A[:, [1, 2, 0]], axis=2); b = np.linalg.norm(B - B[:, [1, 2, 0]], axis=2)
        ok = np.all(np.minimum(a, b) >= 0.9 * np.maximum(a, b), axis=1) & (a.min(1) > 1e-6)
        if not ok.any():
            continue
        R, t = kabsch_batch(A[ok], B[ok]); r = np.einsum("bij,nj->bni", R, P) + t[:, None] - Q[None]
        n = (np.einsum("bni,bni->bn", r, r) < within ** 2).sum(1); j = int(np.argmax(n))
        if n[j] > most:
            most, best = int(n[j]), (R[j], t[j])
    if most < 3:
        raise ValueError("no motion explains three matches")
    inliers = np.linalg.norm(P @ best[0].T + best[1] - Q, axis=1) < within
    for _ in range(refits):
        T = kabsch(P[inliers], Q[inliers]); before = inliers
        inliers = np.linalg.norm(transform(T, P) - Q, axis=1) < within
        if (inliers == before).all():
            break
    return T, int(before.sum())


def coarse(source, target, seed=0):
    """A rough pose, target from source, with no guess at all. Good to about 10 cm on the course's sweeps; refine it with icp."""
    (ps, fs), (pt, ft) = features(source), features(target); i, j = mutual_pairs(fs, ft)
    return ransac(ps[i], pt[j], seed)[0]
