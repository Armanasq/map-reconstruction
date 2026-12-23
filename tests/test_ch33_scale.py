"""The score of a reconstruction must not depend on the unit it is written in (labs/ch33/diag_lever.py)."""
import numpy as np
import pytest

from recon3d import spires

if not (spires.ROOT / "calibration/cam0.yaml").exists():
    pytest.skip("labs.ch33.sfm reads the dataset's calibration", allow_module_level=True)
S = pytest.importorskip("labs.ch33.sfm", reason="needs pycolmap")
SP = S.SP


def test_perfect_camera_path_in_another_unit_scores_zero():
    path = SP.seq_dir(S.KEY) / "processed/trajectory/gt-tum.txt"
    if not path.exists():
        pytest.skip("needs the dataset")
    ts, T = SP.tum(path)
    t = np.linspace(ts[0] + 60, ts[0] + 300, 100)
    camera = np.linalg.inv(S.T_CAM_BASE[0])
    C = (SP.interp(ts, T, t) @ camera)[:, :3, 3] / 11.73
    score, (s, _, _) = S.ate(t, C, True, camera[:3, 3])
    assert score["poses"] > 50 and score["ate_m"] < 1e-9 and abs(s - 11.73) < 1e-9
    assert S.ate(t, C, True)[0]["ate_m"] > 1e-3  # the camera's path is not the base's
