"""The mode for devices without a graphics or neural chip: fast matching, growing from what the first look found. And the detector's single pass over a level."""
import ctypes
import re
from pathlib import Path

import numpy as np
import pytest

import dashcv
import scene3d
from test_accurate import pairs

EMBEDDED = dict(fast=1, grow=1, adaptive=1, votes=1024)


def points(config, a, b, rotation=None):
    m = dashcv.Matcher(**config).match(a, b, rotation)
    return np.concatenate(m[3]["points"], 1), np.asarray(m[3]["origin"])


def test_growing_from_the_first_look_finds_the_true_places():
    """pairs()['slanted'] is the first photo pressed together along x to 0.55."""
    a, b = pairs()["slanted"]
    p, origin = points(EMBEDDED, a, b)
    q, _ = points({**EMBEDDED, "adaptive": 0}, a, b)  # judges the matches a second time
    fit = lambda m: np.abs(np.c_[m[:, :2], np.ones(len(m))] @ np.linalg.lstsq(np.c_[q[:, :2], np.ones(len(q))], q[:, 2:], rcond=None)[0] - m[:, 2:]).max(1)
    assert (origin == 2).sum() > 100
    assert len(p) > 0.9 * len(q) and (fit(p) < 2).mean() > (fit(q) < 2).mean() - 0.02


def test_the_helper_sets_the_mode():
    c = dashcv._Config()
    assert dashcv._lib.dashsdk_config_init(c, ctypes.sizeof(c)) == 0 and dashcv._lib.dashsdk_config_embedded(ctypes.byref(c)) == 0
    assert {k: getattr(c, k) for k in EMBEDDED} == EMBEDDED and c.max_keypoints == 8192
    with pytest.raises(dashcv.Error):
        dashcv.Matcher(adaptive=-1)


@pytest.mark.parametrize("size", [(560, 760), (333, 457), (201, 77), (64, 64), (33, 32)])
def test_keypoints_do_not_depend_on_threads(size):
    """Rows where two threads meet are done afterwards; none may be missed or come twice."""
    a = scene3d.texture(760, 560, np.random.default_rng(1)).astype(np.uint8)[: size[0], : size[1]].copy()
    one, *others = (dashcv.Matcher(threads=t, saddles=1).extract(a) for t in (1, 2, 3, 7, 64))
    assert len(one) > size[0] * size[1] / 500
    for f in others:
        assert np.array_equal(one.keypoints, f.keypoints) and np.array_equal(one.descriptors, f.descriptors)


def test_the_strongest_features_come_first():
    a, b = pairs()["slanted"]
    m = dashcv.Matcher(saddles=1, max_keypoints=4000)
    f, g, n, info = m.match(a, b)
    e = m.extract(a)
    for k in (f.keypoints, g.keypoints, e.keypoints):
        saddle = k["kind"] == 2
        assert (np.diff(saddle.astype(int)) >= 0).all() and not saddle.all()  # saddles behind every blob
        assert (np.diff(k["response"][~saddle]) <= 0).all() and (np.diff(k["response"][saddle]) <= 0).all()
    assert np.array_equal(e.xy, f.xy) and np.array_equal(e.descriptors, f.descriptors)
    assert np.array_equal(f.xy[n[:, 0]], info["points"][0]) and np.array_equal(g.xy[n[:, 1]], info["points"][1])  # numbers point to the right places
    assert np.array_equal(dashcv.Matcher(max_keypoints=300).extract(a).xy, dashcv.Matcher().extract(a).xy[:300])


@pytest.mark.parametrize("turned", [False, True])
def test_an_index_finds_the_photo_of_the_same_place(turned):
    rng = np.random.default_rng(3)
    big = [scene3d.texture(420, 320, rng).astype(np.uint8) for _ in range(15)]
    m, x = dashcv.Matcher(), dashcv.Index()
    look = m.extract_any_rotation if turned else m.extract
    crop = lambda im: np.ascontiguousarray(im)
    assert [x.add(look(crop(b[:280, :360]))) for b in big] == list(range(15)) and len(x) == 15
    for i, b in enumerate(big):
        q = crop(np.rot90(b[30:310, 40:400])) if turned else crop(b[30:310, 40:400])
        found = x.find(look(q))
        assert found[0][0] == i and (len(found) == 1 or found[0][1] > 3 * found[1][1])
        assert all(p < i for p, _ in x.find(look(q), before=i))


def test_viewpoint_correction_is_gone():
    root = Path(__file__).resolve().parents[1]
    with pytest.raises(TypeError):
        dashcv.Matcher(views=1)
    for f in [*(root / "src").glob("*"), *(root / "core").glob("*.?pp"), *(root / "include").rglob("*.h*"), *(root / "engine/src/dashengine").glob("*.py")]:
        assert not re.search("viewpoint|asift|correct_views", f.read_text(encoding="utf8"), re.I), f.name
