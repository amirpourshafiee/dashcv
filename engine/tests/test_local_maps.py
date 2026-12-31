"""The local maps that AdaLAM gives with its matches; match growing starts from them."""
import numpy as np
import pytest
from slanted import axis_squeeze, planar_matches, turn

from dashengine import adalam, native


@pytest.mark.parametrize("version", [adalam.consensus, adalam.consensus_py])
def test_local_maps_recover_a_known_affine_map(version):
    A = turn(0.2) @ axis_squeeze(0.5, 1.6)
    conf, maps = version(**planar_matches(A))
    assert len(maps) >= 3 and (conf > 0).sum() > 100
    assert np.abs(np.median(maps[:, 4:8], 0) - A.ravel()).max() < 0.03
    assert np.linalg.norm((maps[:, :2] - 300) @ A.T + 300 - maps[:, 2:4], axis=1).max() < 5


@pytest.mark.skipif(native.core is None, reason="C++ extension not built")
def test_local_maps_agree_between_cpp_and_python():
    s = planar_matches(axis_squeeze(1.0, 1.5), seed=3)
    (c, a), (d, b) = adalam.consensus(**s), adalam.consensus_py(**s)
    assert a.shape == b.shape
    np.testing.assert_allclose(a[:, :8], b[:, :8], atol=2e-3, rtol=1e-4)
    np.testing.assert_allclose(a[:, 8], b[:, 8], rtol=0.02)


def test_no_matches_give_no_maps():
    e = np.zeros((0, 2), np.float32)
    conf, maps = adalam.consensus(e, e, np.zeros(0, int), np.zeros(0), np.zeros(0, bool), (9, 9), (9, 9))
    assert conf.shape == (0,) and maps.shape == (0, 9)
