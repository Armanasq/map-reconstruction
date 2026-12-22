"""Binary PCD reader for the Oxford Spires data.

  read_pcd(src, memmap=True) -> numpy structured array (one record per point)
      src: a path (memory-mapped unless memmap=False) or the file's bytes (e.g. a zip member).
  xyz(a) -> float64 (N, 3) array of the x, y, z fields.
  pcd_header(buf) -> (data_offset, dtype, n_points), parsed from the header bytes.

The record type honours COUNT: a field with COUNT c > 1 becomes a (c,) sub-array, and each '_' padding field is named
'_pad<i>'. A reader that ignores COUNT reads the wrong bytes without raising an error, so byte accounting is checked, with if/raise rather than assert:
data bytes == POINTS x record size, exactly. One allowance, measured on the raw Spires LiDAR files: each ends with zero
bytes whose count, added to the header's, is a multiple of 4,096 B (4,096 exactly on all 6,828 sweeps of Keble College
04, Chapter 11). Trailing bytes pass only if all are zero and header + trailing bytes is a multiple of 4,096. Any other
surplus or deficit fails.
"""
import numpy as np

_KIND = {"F": "f", "U": "u", "I": "i"}


def _require(ok, msg):
    """Validation that guards data: an if/raise, so that python -O cannot remove it as it removes assert."""
    if not ok:
        raise ValueError(msg)


def pcd_header(buf):
    """buf: bytes covering at least the whole header. Returns (offset of the first data byte, record dtype, POINTS)."""
    key = b"DATA binary\n"
    h = buf.find(key)
    _require(h >= 0, "not a binary PCD (no 'DATA binary' line in the header)")
    off = h + len(key)
    hd = {}
    for line in buf[:off].decode("ascii", errors="strict").splitlines():
        if line.strip() and not line.startswith("#"):
            k, *v = line.split()
            hd[k] = v
    _require(all(k in hd for k in ("FIELDS", "SIZE", "TYPE", "POINTS")), "the header lacks FIELDS, SIZE, TYPE or POINTS")
    f, sz, ty = hd["FIELDS"], [int(x) for x in hd["SIZE"]], hd["TYPE"]
    cn = [int(x) for x in hd.get("COUNT", ["1"] * len(f))]
    _require(len(f) == len(sz) == len(ty) == len(cn), "FIELDS/SIZE/TYPE/COUNT lengths differ")
    _require(set(ty) <= set(_KIND), f"TYPE other than {', '.join(_KIND)}")
    dt = np.dtype([(f"_pad{i}" if n == "_" else n, _KIND[t] + str(s), (c,) if c > 1 else ())
                   for i, (n, s, t, c) in enumerate(zip(f, sz, ty, cn))])
    _require(dt.itemsize == sum(s * c for s, c in zip(sz, cn)), "record size != sum(SIZE x COUNT)")
    n = int(hd["POINTS"][0])
    if "WIDTH" in hd and "HEIGHT" in hd:
        _require(int(hd["WIDTH"][0]) * int(hd["HEIGHT"][0]) == n, "WIDTH x HEIGHT != POINTS")
    return off, dt, n


def _accounting(off, n, itemsize, total, tail, src):
    extra = total - off - n * itemsize
    if extra == 0:
        return
    _require(extra > 0 and (off + extra) % 4096 == 0 and tail is not None and tail.count(0) == len(tail) == extra, \
        f"byte accounting: {total - off} data bytes != {n} x {itemsize} (extra {extra}; not the zero padding to 4,096) ({src})")


def read_pcd(src, memmap=True):
    if isinstance(src, (bytes, bytearray, memoryview)):
        buf = bytes(src)
        off, dt, n = pcd_header(buf)
        _accounting(off, n, dt.itemsize, len(buf), buf[off + n * dt.itemsize:], "bytes")
        return np.frombuffer(buf, dtype=dt, count=n, offset=off)
    with open(src, "rb") as fh:
        head = fh.read(1 << 16)
        fh.seek(0, 2); size = fh.tell()
        off, dt, n = pcd_header(head)
        end = off + n * dt.itemsize
        tail = None
        if 0 < size - end <= 1 << 16:
            fh.seek(end); tail = fh.read()
    _accounting(off, n, dt.itemsize, size, tail, src)
    if memmap:
        return np.memmap(src, mode="r", offset=off, dtype=dt, shape=(n,))
    with open(src, "rb") as fh:
        fh.seek(off)
        return np.frombuffer(fh.read(), dtype=dt, count=n)


def xyz(a):
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
