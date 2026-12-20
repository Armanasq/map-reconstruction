import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("the sweep runs on a CUDA device", allow_module_level=True)
from labs.ch34 import mvs


def test_sweep_zncc_and_fusion_on_a_synthetic_plane():
    V1, V2, V3 = mvs.v_checks()
    assert V1["PASS"] and V2["PASS"] and V3["PASS"]
