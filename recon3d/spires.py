"""Oxford Spires access: paths, calibration, trajectories, raw sweeps, and per-point de-skewing.

Data root: environment variable SPIRES_ROOT (the dataset's Hugging Face layout: sequences/, ground_truth_map/).
Calibration: configs/sensor.yaml of the official dataset tools: T_base_lidar = (t = [0, 0, 0.124] m, q_xyzw = [0, 0, 1, 0]),
a 180 deg rotation about z. Its negative control (identity rotation) puts returns ~0.7 m off the survey (results/survey).
"""
import os, re, zipfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .pcd import read_pcd, xyz

ROOT = Path(os.environ.get("SPIRES_ROOT", "data/spires")).expanduser()
SEQ = {"kb02": "2024-03-12-keble-college-02", "kb03": "2024-03-12-keble-college-03", "kb04": "2024-03-12-keble-college-04",
       "kb05": "2024-03-12-keble-college-05", "cc02": "2024-03-18-christ-church-02", "oq01": "2024-03-13-observatory-quarter-01",
       "bl02": "2024-03-14-blenheim-palace-02"}
SITE = {"kb": "keble-college", "cc": "christ-church", "oq": "observatory-quarter", "bl": "blenheim-palace"}
T_BASE_LIDAR = np.eye(4)
T_BASE_LIDAR[:3, :3] = Rotation.from_quat([0, 0, 1, 0]).as_matrix()
T_BASE_LIDAR[:3, 3] = [0, 0, 0.124]


def _t(v):
    T = np.eye(4); T[:3, :3] = Rotation.from_quat(v[3:]).as_matrix(); T[:3, 3] = v[:3]; return T


# config/sensor.yaml of the official dataset tools (github.com/ori-drs/oxford_spires_dataset), t_xyz then q_xyzw.
# T_a_b maps points of frame b into frame a.
T_CAM0_LIDAR = _t([0.00035060884033447846, -0.079574053851818, -0.053826061545697405,
                   0.5034725628949727, 0.5003337192107279, -0.4947539264483171, 0.5013981452864594])
T_CAM0_IMU = _t([-0.0008544600980918986, 0.005115741648037186, -0.06898747851173177,
                 0.0042909719518877815, -0.7085293318962699, 0.705668106144218, 0.0005453193252705428])
T_CAM1_LIDAR = _t([3.388762063794015e-05, -0.07994358595369325, -0.05600121569499821,
                   0.005222551021921984, 0.7078744176660065, -0.7063115244548896, 0.0032502610734581453])
T_CAM2_LIDAR = _t([-0.0006070783260079121, -0.07992015242752262, -0.054798558347406996,
                   0.7066174394729171, -0.001174547005383393, 0.0015977924498378243, 0.7075930057111628])
T_CAM_LIDAR = [T_CAM0_LIDAR, T_CAM1_LIDAR, T_CAM2_LIDAR]
T_BASE_IMU = T_BASE_LIDAR @ np.linalg.inv(T_CAM0_LIDAR) @ T_CAM0_IMU


def seq_dir(key):
    return ROOT / "sequences" / SEQ[key]


def tls_path(key):
    """The site's 1 cm survey. Observatory Quarter publishes it without colour under another name; its header's
    VIEWPOINT rotation is not applied (tested in Chapter 40: the reference poses lie 1.67 m from the survey as stored)."""
    d = ROOT / "ground_truth_map" / SITE[key[:2]]
    for name in ("merged-cloud-1cm.pcd", "merged-clouds-1cm-no-colour.pcd"):
        if (d / name).exists():
            return d / name
    return d / "merged-cloud-1cm.pcd"


def tum(path):
    """TUM trajectory -> (t [s], T [N,4,4]). Quaternions are x, y, z, w (scalar last). The times must increase: interp
    looks them up by bisection and would return wrong poses or NaN from an unsorted file without an error."""
    x = np.loadtxt(path, ndmin=2)
    if not (np.diff(x[:, 0]) > 0).all():
        raise ValueError(f"{Path(path).name}: the times do not increase from line to line")
    T = np.tile(np.eye(4), (len(x), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(x[:, 4:8]).as_matrix()
    T[:, :3, 3] = x[:, 1:4]
    return x[:, 0], T


def interp(ts, T, tq, max_gap=0.15, keep_exact=False):
    """Poses at times tq: slerp rotation, linear translation. NaN outside the trajectory or across gaps > max_gap s.

    A time that is itself in ts needs no interpolation, yet by default it also gives NaN when the gap before it is longer
    than max_gap (the time is looked up in the interval that ends at it; the first pose, in the one that starts there). keep_exact=True returns the stored pose there.
    The default stays as the published runs used it; it cost Chapter 39 137 of its 2,944 clouds, whose stamps are pose stamps."""
    tq = np.atleast_1d(np.asarray(tq, float))
    j = np.clip(np.searchsorted(ts, tq), 1, len(ts) - 1); i = j - 1
    ok = (tq >= ts[0]) & (tq <= ts[-1]) & ((ts[j] - ts[i] <= max_gap) | (keep_exact & ((tq == ts[i]) | (tq == ts[j]))))
    w = np.clip((tq - ts[i]) / np.maximum(ts[j] - ts[i], 1e-12), 0, 1)
    R0 = Rotation.from_matrix(T[i, :3, :3]); R1 = Rotation.from_matrix(T[j, :3, :3])
    R = R0 * Rotation.from_rotvec((R0.inv() * R1).as_rotvec() * w[:, None])
    out = np.tile(np.eye(4), (len(tq), 1, 1))
    out[:, :3, :3] = R.as_matrix(); out[:, :3, 3] = (1 - w)[:, None] * T[i, :3, 3] + w[:, None] * T[j, :3, 3]
    out[~ok] = np.nan
    return out


def imu(key):
    """The raw IMU: times (n,) in s, specific force (n, 3) in m/s^2 and angular rate (n, 3) in rad/s, in the IMU's axes."""
    x = np.loadtxt(seq_dir(key) / "raw/imu.csv", delimiter=",", skiprows=1)
    return x[:, 0] + 1e-9 * x[:, 1], x[:, 2:5], x[:, 5:8]


class Sweeps:
    """Raw LiDAR sweeps of one sequence, read from raw/lidar-clouds.zip without extracting it."""

    def __init__(self, key):
        self.z = zipfile.ZipFile(seq_dir(key) / "raw/lidar-clouds.zip")
        self.names = sorted(n for n in self.z.namelist() if n.endswith(".pcd"))
        self.t = np.array([float(re.search(r"(\d+\.\d+)\.pcd$", n).group(1)) for n in self.names])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return read_pcd(self.z.read(self.names[i]))


def deskew(a, ts, T, T_bl=T_BASE_LIDAR, rmin=1.0, rmax=60.0, single_pose=False):
    """World points of one sweep, each transformed with the pose at its own timestamp (exact per-point interpolation).

    Returns dict: p (N,3) world points, o (N,3) per-point sensor origins, r range, ring, t, keep (mask into the sweep).
    single_pose=True uses the sweep's median time for every point (the no-de-skew control).
    """
    p = xyz(a); t = a["timestamp"].astype(np.float64); r = np.linalg.norm(p, axis=1)
    keep = np.isfinite(r) & (r >= rmin) & (r <= rmax)
    tq = np.full(keep.sum(), np.median(t[keep])) if single_pose else t[keep]
    G = interp(ts, T, tq) @ T_bl
    w = np.einsum("nij,nj->ni", G[:, :3, :3], p[keep]) + G[:, :3, 3]
    ok = np.isfinite(w[:, 0]); idx = np.nonzero(keep)[0][ok]
    return dict(p=w[ok], o=G[ok, :3, 3], r=r[idx], ring=a["ring"][idx].astype(np.int16), t=t[idx], keep=idx)


def sweep_in_lidar_frame(sweeps, i, ts, T):
    """Sweep i as one rigid cloud: (n, 3) points in the LiDAR frame at the sweep's median time, and that LiDAR pose
    (world from LiDAR). Repeated dual returns are dropped and the motion within the sweep is removed with the trajectory
    (ts, T). Returns (None, None) where the trajectory does not cover the sweep."""
    a = sweeps[i]; d = deskew(a[~dual_duplicate_mask(a)], ts, T)
    if len(d["p"]) == 0:
        return None, None
    G = interp(ts, T, [np.median(d["t"])])[0] @ T_BASE_LIDAR
    if not np.isfinite(G).all():
        return None, None
    return (d["p"] - G[:3, 3]) @ G[:3, :3], G


def dual_duplicate_mask(a, az_tol_deg=0.05):
    """True for the second copy of an identical dual-return pair (same ring, same azimuth, same range).

    Pairs are found by (ring, azimuth), not by timestamp: the two echoes of one firing carry timestamps ~166.65 us apart
    (results/survey/survey_dual_returns.json). Differing pairs are both kept.
    """
    p = xyz(a); ring = a["ring"].astype(np.int64); r = np.linalg.norm(p, axis=1)
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360
    o = np.lexsort((az, ring)); dup = np.zeros(len(a), bool)
    same = (ring[o][1:] == ring[o][:-1]) & (np.diff(az[o]) < az_tol_deg) & (np.abs(np.diff(r[o])) < 1e-4)
    dup[o[1:][same]] = True
    return dup
