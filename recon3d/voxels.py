"""Voxels as integers: packing three indices into one number, and the voxels a ray crosses. Written in Chapter 17."""
import numpy as np


def pack(k):
    """One 64-bit key per row of integer indices (n, 3); sorting the keys sorts the rows. Indices from -2**20 to 2**20 - 1;
    any other index would silently share its key with another voxel, so it is refused."""
    k = np.asarray(k).astype(np.int64, casting="safe") + (1 << 20)   # 32-bit indices would lose the first one in the shift
    if len(k) and not (0 <= k.min() and k.max() < 1 << 21):
        raise ValueError("voxel index outside -2**20 to 2**20 - 1")
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def unpack(key):
    return np.stack([(key >> 42) & 0x1FFFFF, (key >> 21) & 0x1FFFFF, key & 0x1FFFFF], 1) - (1 << 20)


def ray_keys(O, P, size):
    """Integer voxel keys each ray from O to P crosses, after OctoMap's computeRayKeys. Returns (keys, ray index)."""
    O = np.asarray(O, np.float64); P = np.asarray(P, np.float64)
    ko, ke = np.floor(O / size).astype(np.int64), np.floor(P / size).astype(np.int64)
    d = P - O; length = np.linalg.norm(d, axis=1); act = np.nonzero(np.any(ko != ke, 1))[0]
    out_k, out_r = [ko[act]], [act]
    d = d[act] / length[act, None]; step = np.sign(d).astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        border = (ko[act] + 0.5) * size + step * size * 0.5
        tmax = np.where(step != 0, (border - O[act]) / d, np.inf); tdel = np.where(step != 0, size / np.abs(d), np.inf)
    cur, ke, L, r = ko[act].copy(), ke[act], length[act], act
    while len(r):
        t0, t1, t2 = tmax[:, 0], tmax[:, 1], tmax[:, 2]
        dim = np.where(t0 < t1, np.where(t0 < t2, 0, 2), np.where(t1 < t2, 1, 2)); i = np.arange(len(r))
        cur[i, dim] += step[i, dim]; tmax[i, dim] += tdel[i, dim]
        done = np.all(cur == ke, 1) | (tmax.min(1) > L)
        keep = ~done; out_k.append(cur[keep]); out_r.append(r[keep])
        cur, ke, L, r, tmax, tdel, step = cur[keep], ke[keep], L[keep], r[keep], tmax[keep], tdel[keep], step[keep]
    return np.concatenate(out_k), np.concatenate(out_r)
