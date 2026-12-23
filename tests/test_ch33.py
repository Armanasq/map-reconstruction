import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from recon3d import spires

if not (spires.ROOT / "calibration/cam0.yaml").exists():
    pytest.skip("labs.ch33.sfm reads the dataset's calibration", allow_module_level=True)
S = pytest.importorskip("labs.ch33.sfm", reason="needs pycolmap")


def test_umeyama_recovers_a_known_similarity():
    g = np.random.default_rng(0); X = g.normal(size=(50, 3))
    R = Rotation.from_rotvec([0.3, -0.2, 0.9]).as_matrix(); t = np.array([1.0, -2.0, 0.5])
    s, Re, te = S.umeyama(X, 4.7 * X @ R.T + t, True)
    assert abs(s - 4.7) < 1e-12 and np.abs(Re - R).max() < 1e-12 and np.abs(te - t).max() < 1e-12


def test_umeyama_without_scale_keeps_unit_scale():
    g = np.random.default_rng(1); X = g.normal(size=(30, 3)); R = Rotation.from_rotvec([0, 0, 1.0]).as_matrix()
    s, Re, _ = S.umeyama(X, X @ R.T, False)
    assert s == 1.0 and np.abs(Re - R).max() < 1e-12
