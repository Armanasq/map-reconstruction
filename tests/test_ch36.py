import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gsplat")
if not torch.cuda.is_available():
    pytest.skip("gsplat rasterises on a CUDA device", allow_module_level=True)
from labs.ch36 import splat


def test_one_gaussian_against_the_closed_form():
    G1, G2 = splat.g_checks()
    assert G1["b"]["PASS"] and G2["PASS"] and not G1["PASS"]      # G1 as first written fails by gsplat's 1/255 cut-off
