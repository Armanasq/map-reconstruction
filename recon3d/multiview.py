"""Geometry of two and more views, written in Chapters 32 and 33.

Measurements are unit bearings, not pixels: b = Fisheye.unproject(uv), one row per ray, in
the frame of the camera that saw it (x right, y down, z forward).

Every pose T is a 4 x 4 "camera from world": x_camera = R x_world + t. The camera centre in
the world is then -R^T t. For a pair, the first camera's frame serves as the world, and T
takes its coordinates to the second camera's. Angles are radians.
"""
import io
import re
import zipfile

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from recon3d import spires as SP
from recon3d.camera import Fisheye
from recon3d.register import difference, exp, transform


# ---------------------------------------------------------------- directions
def unit(v):
    """Each row divided by its length."""
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def angle(a, b):
    """Angle between matching rows of a and b. Accurate near 0, where arccos is not."""
    return 2 * np.arcsin(np.clip(np.linalg.norm(unit(a) - unit(b), axis=-1) / 2, 0, 1))


def skew(v):
    """[v]x of one vector (3,) or of every row (n, 3): skew(v) @ w equals cross(v, w)."""
    x, y, z = np.moveaxis(np.asarray(v, float), -1, 0)
    o = np.zeros_like(x)
    rows = np.stack([o, -z, y, z, o, -x, -y, x, o], -1)
    return rows.reshape(*x.shape, 3, 3)


# ---------------------------------------------------------------- two views (Section 32.2)
def essential(T):
    """E of a pair with x2 = R x1 + t, so that b2^T E b1 = 0 for every true match."""
    return skew(T[:3, 3]) @ T[:3, :3]


def epipolar_error(E, b1, b2):
    """Angle of each ray from the epipolar plane of its partner, mean of both sides."""
    n2, n1 = b1 @ E.T, b2 @ E
    s = np.abs(np.sum(b2 * n2, 1))
    s2, s1 = s / np.linalg.norm(n2, axis=1), s / np.linalg.norm(n1, axis=1)
    return (np.arcsin(np.minimum(s1, 1)) + np.arcsin(np.minimum(s2, 1))) / 2


def eight_point(b1, b2):
    """E from eight or more matches, by linear least squares; singular values (1, 1, 0)."""
    if len(b1) < 8:
        raise ValueError(f"eight matches are needed, got {len(b1)}")
    A = np.einsum("ni,nj->nij", b2, b1).reshape(len(b1), 9)
    E = np.linalg.svd(A, full_matrices=len(b1) < 9)[2][-1].reshape(3, 3)
    U, _, Vt = np.linalg.svd(E)
    return U @ np.diag([1.0, 1.0, 0.0]) @ Vt


def four_poses(E):
    """The four poses (R, t) with |t| = 1 that have this E, up to its sign."""
    U, _, Vt = np.linalg.svd(E)
    U, Vt = U * np.sign(np.linalg.det(U)), Vt * np.sign(np.linalg.det(Vt))
    W = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    out = []
    for R in (U @ W @ Vt, U @ W.T @ Vt):
        for t in (U[:, 2], -U[:, 2]):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, t
            out.append(T)
    return out


def relative_pose(E, b1, b2):
    """The one of the four poses with most points in front of both cameras, and a mask."""
    I, best = np.eye(4), None
    for T in four_poses(E):
        X = triangulate([I, T], [b1, b2])
        front = in_front(I, X, b1) & in_front(T, X, b2)
        if best is None or front.sum() > best[1].sum():
            best = T, front
    return best


# ---------------------------------------------------------------- points (Section 32.3)
def triangulate(poses, bearings):
    """Points (n, 3) from v >= 2 views: poses (v, 4, 4), bearings (v, n, 3). Linear."""
    A = [skew(b) @ T[:3] for T, b in zip(poses, bearings)]
    x = np.linalg.svd(np.concatenate(A, 1))[2][:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return x[:, :3] / x[:, 3:]


def in_front(T, X, b):
    """True where the point lies along its bearing and not on the backward half of it."""
    return np.sum(transform(T, X) * b, 1) > 0


def centre(T):
    """Camera centre in the world."""
    return -T[:3, :3].T @ T[:3, 3]


def pose_gap(A, B):
    """Metres between the camera centres and degrees between the orientations of two
    camera-from-world poses."""
    return difference(np.linalg.inv(A), np.linalg.inv(B))


def ray_angle(Ta, Tb, X):
    """Angle at each point between the rays to the two camera centres."""
    return angle(X - centre(Ta), X - centre(Tb))


# ---------------------------------------------------------------- pose (Section 32.4)
def pose_linear(X, b):
    """Pose from six or more points X (n, 3) and their bearings, by linear least squares.

    The points must not lie in one plane: then the equations have more than one solution.
    """
    if len(X) < 6:
        raise ValueError(f"six points are needed, got {len(X)}")
    m = X.mean(0)
    s = np.sqrt(3) / np.linalg.norm(X - m, axis=1).mean()
    Xh = np.c_[(X - m) * s, np.ones(len(X))]
    A = np.einsum("nij,nk->nijk", skew(b), Xh).reshape(-1, 12)
    P = np.linalg.svd(A, full_matrices=False)[2][-1].reshape(3, 4)
    P = np.c_[P[:, :3] * s, P[:, 3] - P[:, :3] @ m * s]
    P = P * np.sign(np.linalg.det(P[:, :3]))
    U, d, Vt = np.linalg.svd(P[:, :3])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = U @ Vt, P[:, 3] / d.mean()
    return T


def bearing_system(T, X, b):
    """Residuals (n, 3) of unit(R X + t) - b, and their derivatives with respect to a
    small motion on the left of T (n, 3, 6) and to the point (n, 3, 3)."""
    Y = transform(T, X) if T.ndim == 2 else np.einsum("nij,nj->ni", T[:, :3, :3], X)
    if T.ndim == 3:
        Y = Y + T[:, :3, 3]
    d = np.linalg.norm(Y, axis=1)
    y = Y / d[:, None]
    across = (np.eye(3) - y[:, :, None] * y[:, None, :]) / d[:, None, None]
    Jpose = np.concatenate([-across @ skew(Y), across], 2)
    return y - b, Jpose, across @ T[..., :3, :3]


def pose_refine(T, X, b, iterations=20, tolerance=1e-10):
    """Gauss-Newton on the angle between each bearing and its point. Returns T and the
    6 x 6 normal matrix; its inverse times the variance of a bearing is the covariance."""
    for _ in range(iterations):
        r, J, _ = bearing_system(T, X, b)
        H = np.einsum("nki,nkj->ij", J, J)
        x = np.linalg.solve(H, -np.einsum("nki,nk->i", J, r))
        T = exp(x) @ T
        if np.linalg.norm(x) < tolerance:
            break
    return T, H


# ---------------------------------------------------------------- RANSAC (Section 32.5)
def draws_needed(share, size, confidence=0.99):
    """Draws of `size` that contain, with this confidence, one without a wrong match."""
    clean = share**size
    if clean >= 1:
        return 1
    return int(np.ceil(np.log(1 - confidence) / np.log1p(-clean))) if clean > 0 else np.inf


def ransac(n, size, fit, error, threshold, rng, confidence=0.9999, most=2000, least=50):
    """The model of a small sample that explains most of the n data.

    fit(rows) returns a model, error(model) the error of all n data. Stops when the share
    of agreeing data found so far would have needed no more draws. Returns the model, the
    mask of the data that agree with it, and the number of draws. Refine it on the mask.
    """
    best, agree, draws, stop = None, np.zeros(n, bool), 0, most
    while draws < min(max(stop, least), most):
        model = fit(rng.choice(n, size, replace=False))
        ok = error(model) < threshold
        draws += 1
        if ok.sum() > agree.sum():
            best, agree = model, ok
            stop = draws_needed(ok.mean(), size, confidence)
    return best, agree, draws


def find_essential(b1, b2, threshold, rng):
    """Eight-point in RANSAC, refitted on the matches that agree. Returns E, mask, draws."""
    _, ok, draws = ransac(
        len(b1), 8, lambda s: eight_point(b1[s], b2[s]),
        lambda E: epipolar_error(E, b1, b2), threshold, rng,
    )
    if ok.sum() < 16:
        raise ValueError(f"only {ok.sum()} of {len(b1)} matches agree on a motion")
    E = eight_point(b1[ok], b2[ok])
    return E, epipolar_error(E, b1, b2) < threshold, draws


def pose_from_sample(X, b):
    """A pose from six points: linear, then five Gauss-Newton steps on the same points.
    The linear pose alone is too rough to recognise the points that agree with it."""
    T = pose_linear(X, b)
    try:
        return pose_refine(T, X, b, iterations=5)[0]
    except np.linalg.LinAlgError:
        return T


def find_pose(X, b, threshold, rng, most=500):
    """Pose of a camera from points and bearings with wrong pairs among them, by RANSAC,
    refined on the points that agree. Returns T, mask, draws."""
    T, ok, draws = ransac(
        len(X), 6, lambda s: pose_from_sample(X[s], b[s]),
        lambda T: angle(transform(T, X), b), threshold, rng, most=most,
    )
    for _ in range(3):
        if ok.sum() < 12:
            raise ValueError(f"only {ok.sum()} of {len(X)} points agree on a pose")
        T, _ = pose_refine(T, X[ok], b[ok])
        ok = angle(transform(T, X), b) < threshold
    return T, ok, draws


# ---------------------------------------------------------------- many views (Chapter 33)
def ba_blocks(T, X, cam, pt, b, huber=np.inf):
    """The normal equations of bundle adjustment in blocks. Observation k is bearing b[k]
    of point pt[k] in camera cam[k]. Returns the cost, U (c, 6, 6), V (p, 3, 3),
    W (c, p, 6, 3) and the gradients gc (c, 6) and gp (p, 3)."""
    r, Jc, Jp = bearing_system(T[cam], X[pt], b)
    e = np.linalg.norm(r, axis=1)
    w = np.minimum(1, huber / np.maximum(e, 1e-300))
    m = np.minimum(e, huber)
    cost = np.sum(m * (2 * e - m))
    U, V = np.zeros((len(T), 6, 6)), np.zeros((len(X), 3, 3))
    W = np.zeros((len(T), len(X), 6, 3))
    gc, gp = np.zeros((len(T), 6)), np.zeros((len(X), 3))
    np.add.at(U, cam, np.einsum("n,nki,nkj->nij", w, Jc, Jc))
    np.add.at(V, pt, np.einsum("n,nki,nkj->nij", w, Jp, Jp))
    np.add.at(W, (cam, pt), np.einsum("n,nki,nkj->nij", w, Jc, Jp))
    np.add.at(gc, cam, np.einsum("n,nki,nk->ni", w, Jc, r))
    np.add.at(gp, pt, np.einsum("n,nki,nk->ni", w, Jp, r))
    return cost, U, V, W, gc, gp


def solve_points_first(U, V, W, gc, gp):
    """The step of the block system, with the points eliminated (Schur complement)."""
    c = len(U)
    WVi = np.einsum("cpij,pjk->cpik", W, np.linalg.inv(V))
    S = -np.einsum("cpik,dpjk->cidj", WVi, W)
    S[range(c), :, range(c), :] += U
    rhs = -gc + np.einsum("cpij,pj->ci", WVi, gp)
    dc = np.linalg.solve(S.reshape(6 * c, 6 * c), rhs.ravel()).reshape(c, 6)
    dp = np.linalg.solve(V, (-gp - np.einsum("cpij,ci->pj", W, dc))[..., None])[..., 0]
    return dc, dp


def bundle_adjust(T, X, cam, pt, b, held=1, huber=np.inf, iterations=30, tolerance=1e-9):
    """Levenberg-Marquardt over all poses T (c, 4, 4) and points X (p, 3). The first `held`
    poses do not move. Returns poses, points and the cost after every accepted step."""
    T, X, lam = T.copy(), X.copy(), 1e-4
    cost, U, V, W, gc, gp = ba_blocks(T, X, cam, pt, b, huber)
    history = [cost]
    for _ in range(iterations):
        D = np.einsum("nii->ni", U), np.einsum("nii->ni", V)
        Ud, Vd = U.copy(), V.copy()
        np.einsum("nii->ni", Ud)[:] += lam * D[0]
        np.einsum("nii->ni", Vd)[:] += lam * D[1] + 1e-15
        h = held
        dc, dp = solve_points_first(Ud[h:], Vd, W[h:], gc[h:], gp)
        Tn = T.copy()
        Tn[h:] = [exp(x) @ P for x, P in zip(dc, T[h:])]
        new = ba_blocks(Tn, X + dp, cam, pt, b, huber)
        if new[0] < cost:
            gain = (cost - new[0]) / cost if cost > 0 else 0
            T, X, lam = Tn, X + dp, lam / 10
            cost, U, V, W, gc, gp = new
            history.append(cost)
            if gain < tolerance:
                break
        else:
            lam *= 10
            if lam > 1e8:
                break
    return T, X, history


def join_tracks(matches, counts):
    """Chains of matches that follow one feature through several images.

    matches[(i, j)] holds the matched rows (m, 2) of images i and j, counts[i] the number
    of features of image i. Returns (n, 3): image, feature, track. A track that visits one
    image twice contradicts itself and is dropped.
    """
    first = np.r_[0, np.cumsum(counts)]
    a = np.concatenate([first[i] + m[:, 0] for (i, j), m in matches.items()])
    b = np.concatenate([first[j] + m[:, 1] for (i, j), m in matches.items()])
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(first[-1], first[-1]))
    label = connected_components(graph, directed=False)[1]
    node = np.unique(np.r_[a, b])
    image = np.searchsorted(first, node, side="right") - 1
    rows = np.c_[image, node - first[image], label[node]]
    visits = np.unique(rows[:, [2, 0]], axis=0, return_counts=True)
    twice = np.unique(visits[0][visits[1] > 1, 0])
    rows = rows[~np.isin(rows[:, 2], twice)]
    rows[:, 2] = np.unique(rows[:, 2], return_inverse=True)[1]
    return rows


def new_points(T, rows, b, X, threshold, least_angle=np.radians(1.5)):
    """Triangulates the tracks without a point that two posed images see from far enough
    apart. T and X hold NaN where nothing is known yet. Returns the completed X."""
    X, posed = X.copy(), np.isfinite(T[rows[:, 0], 0, 0])
    open_ = posed & np.isnan(X[rows[:, 2], 0])
    k = np.flatnonzero(open_)
    k = k[np.lexsort((rows[k, 0], rows[k, 2]))]
    t, start, n = np.unique(rows[k, 2], return_index=True, return_counts=True)
    t, i, j = t[n > 1], k[start[n > 1]], k[start[n > 1] + n[n > 1] - 1]
    Ti, Tj = T[rows[i, 0]], T[rows[j, 0]]
    A = np.concatenate([skew(b[i]) @ Ti[:, :3], skew(b[j]) @ Tj[:, :3]], 1)
    x = np.linalg.svd(A)[2][:, -1] if len(t) else np.zeros((0, 4))
    with np.errstate(divide="ignore", invalid="ignore"):
        P = x[:, :3] / x[:, 3:]
        ci, cj = (-np.einsum("nji,nj->ni", M[:, :3, :3], M[:, :3, 3]) for M in (Ti, Tj))
        ok = angle(P - ci, P - cj) > least_angle
        for M, r in ((Ti, i), (Tj, j)):
            y = np.einsum("nij,nj->ni", M[:, :3, :3], P) + M[:, :3, 3]
            ok &= angle(y, b[r]) < threshold
    X[t[ok]] = P[ok]
    return X


def reconstruct(bearings, matches, seed_pair, threshold, rng, say=lambda *_: None):
    """Incremental structure from motion. bearings[i] are the rays of image i, matches the
    pairs that agree with an essential matrix. Starts from seed_pair, whose first image
    fixes the frame and whose baseline is the unit of length. Returns the poses (NaN for
    images that never found enough points), the points (NaN likewise), and the
    observations in use: rows (image, feature, track) and their bearings."""
    rows = join_tracks(matches, [len(b) for b in bearings])
    b = np.concatenate([bearings[i][rows[rows[:, 0] == i, 1]] for i in range(len(bearings))])
    rows = np.concatenate([rows[rows[:, 0] == i] for i in range(len(bearings))])
    T = np.full((len(bearings), 4, 4), np.nan)
    X = np.full((rows[:, 2].max() + 1, 3), np.nan)
    i, j = seed_pair
    m = matches[seed_pair]
    E = eight_point(bearings[i][m[:, 0]], bearings[j][m[:, 1]])
    T[i], T[j] = np.eye(4), relative_pose(E, bearings[i][m[:, 0]], bearings[j][m[:, 1]])[0]
    X = new_points(T, rows, b, X, threshold)
    tried = set()
    while True:
        known = np.isfinite(X[rows[:, 2], 0])
        waiting = [c for c in range(len(T)) if np.isnan(T[c, 0, 0]) and c not in tried]
        votes = [np.sum(known & (rows[:, 0] == c)) for c in waiting]
        if not waiting or max(votes) < 20:
            break
        c = waiting[int(np.argmax(votes))]
        k = np.flatnonzero(known & (rows[:, 0] == c))
        try:
            T[c], ok, _ = find_pose(X[rows[k, 2]], b[k], threshold, rng)
        except (ValueError, np.linalg.LinAlgError):
            tried.add(c)
            continue
        drop = np.zeros(len(rows), bool)
        drop[k[~ok]] = True
        rows, b = rows[~drop], b[~drop]
        X = new_points(T, rows, b, X, threshold)
        T, X, rows, b, cost = _adjust_known(T, X, rows, b, threshold, held=i)
        say(c, int(ok.sum()), int(np.isfinite(X[:, 0]).sum()), cost)
        tried = set()
    use = np.isfinite(X[rows[:, 2], 0]) & np.isfinite(T[rows[:, 0], 0, 0])
    return T, X, rows[use], b[use]


def _adjust_known(T, X, rows, b, threshold, held):
    """Bundle adjustment of what is known, then removal of observations that miss their
    point by more than the threshold and of points left with fewer than two."""
    use = np.isfinite(X[rows[:, 2], 0]) & np.isfinite(T[rows[:, 0], 0, 0])
    cams = np.unique(rows[use, 0])
    cams = np.r_[held, cams[cams != held]]
    pts, pt = np.unique(rows[use, 2], return_inverse=True)
    place = np.full(len(T), -1)
    place[cams] = np.arange(len(cams))
    cam = place[rows[use, 0]]
    Tn, Xn, history = bundle_adjust(
        T[cams], X[pts], cam, pt, b[use], huber=threshold / 2, iterations=8, tolerance=1e-4
    )
    T, X = T.copy(), X.copy()
    T[cams], X[pts] = Tn, Xn
    y = np.einsum("nij,nj->ni", Tn[cam, :3, :3], Xn[pt]) + Tn[cam, :3, 3]
    bad = angle(y, b[use]) > threshold
    keep = np.ones(len(rows), bool)
    keep[np.flatnonzero(use)[bad]] = False
    left = np.bincount(pt[~bad], minlength=len(pts))
    X[pts[left < 2]] = np.nan
    return T, X, rows[keep], b[keep], history[-1]


def similarity(P, Q, scale=True):
    """s, R, t that bring s R p + t closest to q in the least-squares sense."""
    p, q = P.mean(0), Q.mean(0)
    U, d, Vt = np.linalg.svd((Q - q).T @ (P - p) / len(P))
    D = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U * D @ Vt
    s = float(d @ D / np.mean(np.sum((P - p) ** 2, 1))) if scale else 1.0
    return s, R, q - s * R @ p


# ---------------------------------------------------------------- images of the walk
def __getattr__(name):
    """CAMS, the three calibrated cameras, is read from the dataset when it is first asked
    for, so that the geometry above can be imported and tested without the data."""
    if name != "CAMS":
        raise AttributeError(name)
    files = [SP.ROOT / f"calibration/cam{c}.yaml" for c in range(3)]
    globals()["CAMS"] = [Fisheye.from_yaml(f) for f in files]
    return CAMS


class Images:
    """The three cameras' JPEGs, read from raw/images.zip without unpacking it."""

    def __init__(self, key="kb04"):
        self.z = zipfile.ZipFile(SP.seq_dir(key) / "raw/images.zip")
        names = sorted(n for n in self.z.namelist() if n.endswith(".jpg"))
        self.names = [[n for n in names if n.startswith(f"cam{c}/")] for c in range(3)]
        stamp = lambda n: float(re.search(r"(\d+\.\d+)\.jpg$", n)[1])
        self.t = [np.array([stamp(n) for n in group]) for group in self.names]

    def nearest(self, c, t):
        return int(np.argmin(np.abs(self.t[c] - t)))

    def gray(self, c, i):
        data = self.z.read(self.names[c][i])
        return np.asarray(Image.open(io.BytesIO(data)).convert("L"))


def camera_pose(c, t, ts, T_world_base):
    """Camera c from world at time t, from the reference trajectory and the calibration."""
    base = SP.interp(ts, T_world_base, [t])[0]
    return SP.T_CAM_LIDAR[c] @ np.linalg.inv(base @ SP.T_BASE_LIDAR)


_extractor = None


def sift(gray, most=8000, threads=4):
    """SIFT keypoints (n, 2) and unit descriptors (n, 128), by COLMAP. Half a pixel is
    taken off: COLMAP counts from the corner of the first pixel, the calibration from its
    centre."""
    global _extractor
    import pycolmap
    if _extractor is None:
        o = pycolmap.FeatureExtractionOptions()
        o.sift.max_num_features, o.num_threads = most, threads
        _extractor = pycolmap.FeatureExtractor.create(o, pycolmap.Device.cpu)
    k, d = _extractor.extract_from_uint8_array(np.ascontiguousarray(gray))
    uv = np.array([(p.x, p.y) for p in k], float).reshape(-1, 2) - 0.5
    return uv, unit(np.asarray(d.data, np.float32) + 1e-12)


def match(d1, d2, ratio=0.8):
    """Rows (i, j) of mutual nearest descriptors that pass the ratio test. The descriptors
    are unit vectors, so the largest dot product is the smallest distance."""
    s = d1 @ d2.T
    i, first, back = np.arange(len(d1)), s.argmax(1), s.argmax(0)
    best = s[i, first]
    s[i, first] = -1
    near, second = (np.sqrt(np.maximum(2 - 2 * v, 0)) for v in (best, s.max(1)))
    ok = (near < ratio * second) & (back[first] == i)
    return np.c_[i[ok], first[ok]]
