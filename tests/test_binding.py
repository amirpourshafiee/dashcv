import threading

import numpy as np
import pytest

import dashcv
import scene3d


@pytest.fixture(scope="module")
def photos():
    rng = np.random.default_rng(1)
    t = scene3d.texture(900, 700, rng)
    return t[:600, :800].astype(np.uint8), t[40:640, 60:860].astype(np.uint8)  # the second is moved by exactly (60, 40)


def test_moved_photo(photos):
    a, b, m, info = dashcv.Matcher().match(*photos)
    d = a.xy[m[:, 0]] - b.xy[m[:, 1]]
    assert len(m) > 500 and (np.abs(d - [60, 40]).max(1) < 1).mean() > 0.99
    assert abs(info["rotation"]) < 0.05 and len(info["ratios"]) == len(m)
    assert a.descriptors.shape == (len(a), 128) and a.descriptors.dtype == np.int8


def test_same_as_public_dashcv(photos):
    """The SDK must give what the published benchmark numbers were measured with. Both compiled on this machine by the same compiler family."""
    dashengine = pytest.importorskip("dashengine")
    if dashengine.core is None:
        pytest.skip("dashcv has no C++ core here")
    turned = np.ascontiguousarray(np.rot90(photos[1]))
    for kw in ({}, dict(fast=1), dict(consistent=0), dict(saddles=1, max_keypoints=16384), dict(max_keypoints=1000)):
        for second in (photos[1], turned):
            a, b, m, info = dashcv.Matcher(**kw).match(photos[0], second)
            opt = {k: bool(v) if k != "max_keypoints" else v for k, v in {"consistent": 1, **kw}.items()}
            x, y, old = dashengine.DashPairMatcher(**opt).match(photos[0], second)
            # Not bit for bit: the SDK hides its internal functions, so GCC inlines more and rounds differently. On ARM that moves about 1 keypoint
            # in 1000 across the threshold. The public code compiled with that flag gives the SDK's numbers exactly.
            for n, was in zip((len(a), len(b)), old["n_keypoints"]):
                assert abs(n - was) <= 0.002 * was
            assert abs(np.degrees(info["rotation"]) - old["rotation_deg"]) < 0.1
            new, ref = np.concatenate([a.xy[m[:, 0]], b.xy[m[:, 1]]], 1), np.concatenate([x, y], 1)
            assert shared(new, ref) > 0.99 and shared(ref, new) > 0.99, kw


def shared(p, q):
    """The share of matches p that q has too, within 0.05 pixels in both photos."""
    return np.mean([(np.abs(q - r).max(1) < 0.05).any() for r in p])


def test_features_outlive_the_matcher_and_memory_is_freed(photos):
    m = dashcv.Matcher(max_keypoints=500)
    f, g = m.extract(photos[0]), m.extract(photos[1])
    del m
    assert len(dashcv.Matcher().match_features(f, g)[0]) > 50
    for _ in range(200):
        dashcv.Matcher(max_keypoints=10).extract(photos[0][:64, :64])


def test_mistakes(photos):
    with pytest.raises(TypeError):
        dashcv.Matcher(keypoints=5)
    with pytest.raises(dashcv.Error):
        dashcv.Matcher(ratio=2)
    with pytest.raises(dashcv.Error, match="model"):
        dashcv.Matcher(model=b"nonsense")
    m = dashcv.Matcher()
    for bad in (photos[0].astype(float), np.zeros((5, 5, 3), np.uint8)):
        with pytest.raises(ValueError):
            m.extract(bad)
    with pytest.raises(dashcv.Error, match="image"):
        m.extract(np.zeros((10, 10), np.uint8))
    assert len(m.extract(photos[0][::2, ::2]))  # an array with gaps is copied


def test_many_threads(photos):
    want, got = dashcv.Matcher().match(*photos)[2], [None] * 4

    def work(i):
        got[i] = dashcv.Matcher(threads=1 + i).match(*photos)[2]

    ts = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    [t.start() for t in ts], [t.join() for t in ts]
    assert all(np.array_equal(want, g) for g in got)


def test_versions_agree():
    import pathlib
    import re

    root = pathlib.Path(__file__).parents[1]
    assert re.search(r'^version = "(.*)"', (root / "pyproject.toml").read_text(), re.M)[1] == dashcv.version()
    assert f"## {dashcv.version()}" in (root / "CHANGELOG.md").read_text()
