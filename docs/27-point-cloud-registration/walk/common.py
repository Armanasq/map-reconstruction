DATA = "data/pair.bin"
SETUP = """import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
_raw = np.frombuffer(DATA, "<f4").astype(float); _a, _b = int(_raw[0]), int(_raw[1])
T_true = _raw[2:18].reshape(4, 4); source = _raw[18:18 + 3 * _a].reshape(-1, 3); target = _raw[18 + 3 * _a:].reshape(-1, 3)
def error(T):
    D = np.linalg.inv(T_true) @ T
    return np.linalg.norm(D[:3, 3]), np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
def top(A, name, colour, n=450):
    A = A[(A[:, 2] > 1.5) & (A[:, 2] < 6) & (np.abs(A[:, :2]).max(1) < 40)]
    return dict(xy=A[np.random.default_rng(0).permutation(len(A))[:n], :2].round(1), name=name, colour=colour)
def move(T, P):
    return P @ T[:3, :3].T + T[:3, 3]
def scene(T):
    return dict(layers=[top(target, 'target', 'target'), top(move(T, source), 'source, moved', 'source')], x='x (m)', y='y (m)', equal=True)
def _map(code, names, k=8):
    '''The reader's loop with the same sweeps in the frame of a map, where the pose is large: the error at its end, or 0 if it does not start from np.eye(4).'''
    G = np.array([[0, -1, 0, 30.], [1, 0, 0, 20.], [0, 0, 1, 0], [0, 0, 0, 1]]); used = []
    class Np:
        def __getattr__(self, name): return getattr(np, name)
        def eye(self, n, *a): return (used.append(1), G.copy())[1] if n == 4 else np.eye(n, *a)
    e = dict(names); e.update(np=Np(), print=lambda *a, **q: None, error=lambda T: (0.0, 0.0), source=source[::k], target=move(G, target))
    e["tree"] = cKDTree(e["target"])
    if "N" in e: e["N"] = N @ G[:3, :3].T
    exec(code, e)
    return error(np.linalg.inv(G) @ e["T"])[0] if used else 0.0
"""
import importlib.util
from pathlib import Path
_s = importlib.util.spec_from_file_location("k", Path(__file__).with_name("kabsch.py")); _k = importlib.util.module_from_spec(_s); _s.loader.exec_module(_k)
KABSCH = _k.FULL
