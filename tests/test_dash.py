import cv2
import numpy as np
import pytest

import dashcv
from dashcv import DASH, DashPairMatcher, adalam, kinds, match, native

BACKENDS = ["python"] + ["native"] * (native.core is not None)
needs_core = pytest.mark.skipif(native.core is None, reason="the C++ core is not built")


@pytest.fixture(scope="module")
def img():
    r = np.random.default_rng(0)
    im = np.full((420, 560), 110, np.uint8)
    for _ in range(350):
        c, s, g = tuple(int(v) for v in r.integers(0, 560, 2)), int(r.integers(3, 22)), int(r.integers(0, 255))
        if r.random() < 0.5:
            cv2.circle(im, c, s, g, -1, cv2.LINE_AA)
        else:
            cv2.fillPoly(im, [np.int32(c + r.normal(0, s, (4, 2)))], g, cv2.LINE_AA)
    return cv2.GaussianBlur(im, (0, 0), 0.8)


def turned(img, angle, scale):
    M = cv2.getRotationMatrix2D((280, 210), angle, scale)
    M[:, 2] += [70, 90]
    return cv2.warpAffine(img, M, (700, 600), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT), M


def errors(p, q, M):
    return np.linalg.norm(p @ M[:, :2].T + M[:, 2] - q, axis=1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_output_contract(img, backend):
    k, t, d = DASH(500, backend=backend).detect_and_compute(img)
    assert k.shape == (len(d), 5) and d.dtype == np.int8 and d.shape[1] == 128 and len(t) == len(d) and 100 < len(d) <= 500
    assert (k[:, 0] >= 0).all() and (k[:, 0] < 560).all() and (k[:, 1] < 420).all() and np.isfinite(k).all()


@pytest.mark.parametrize("n", [1, 50, 300])
def test_budget_is_a_hard_cap(img, n):
    assert len(DASH(n).detect_and_compute(img)[0]) == n


def test_results_do_not_depend_on_the_number_of_threads(img):
    a, b = (DashPairMatcher(600, threads=n, consistent=True).match(img, turned(img, 20, 1.0)[0]) for n in (1, 3))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sign, kind", [(1, 1), (-1, 0)])
def test_finds_a_blob_with_the_right_place_size_and_sign(backend, sign, kind):
    y, x = np.mgrid[:160, :200]
    g = np.exp(-((x - 90.3) ** 2 + (y - 70.6) ** 2) / (2 * 6.0**2))
    k, t = DASH(0, upright=True, backend=backend).detect((128 + sign * 100 * g).astype(np.uint8))
    i = k[:, 4].argmax()
    assert np.hypot(k[i, 0] - 90.3, k[i, 1] - 70.6) < 0.25 and abs(k[i, 2] / 6.0 - 1) < 0.15 and t[i] == kind


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_flat_photo_gives_nothing(backend):
    flat = np.full((100, 100), 77, np.uint8)
    k, _, d = DASH(backend=backend).detect_and_compute(flat)
    assert len(k) == 0 and d.shape == (0, 128)
    assert len(DashPairMatcher(consistent=True, backend=backend).match(flat, flat)[0]) == 0


def test_descriptors_are_finite_on_hard_steps():
    """Regression: with -ffast-math the square root of very small numbers was NaN."""
    r = np.random.default_rng(1)
    im = (cv2.resize(r.random((20, 20)).astype(np.float32), (300, 300), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8) * 255
    f = DASH(0, threshold=0.002)
    d = f.describe(*f.detect(im))
    assert len(d) > 50 and np.isfinite(d).all() and np.allclose(np.linalg.norm(d, axis=1), 1, atol=1e-3)


@pytest.mark.parametrize("consistent", [False, True])
@pytest.mark.parametrize("angle, scale", [(0, 1.0), (30, 0.7), (90, 1.0), (180, 1.4)])
def test_matches_survive_rotation_and_zoom(img, angle, scale, consistent):
    b, M = turned(img, angle, scale)
    p, q, info = DashPairMatcher(1500, consistent=consistent).match(img, b)
    assert len(p) > 60 and (errors(p, q, M) < 3).mean() > 0.9
    assert abs((info["rotation_deg"] + angle + 180) % 360 - 180) < 3  # image y points down, so OpenCV's angle has the other sign


@needs_core
@pytest.mark.parametrize("consistent", [False, True])
def test_the_python_version_agrees_with_the_core(img, consistent):
    b, M = turned(img, 25, 1.0)
    (p, q, _), (r, s, _) = (DashPairMatcher(500, backend=x, consistent=consistent).match(img, b) for x in ("native", "python"))
    near = np.linalg.norm(p[:, None] - r[None], axis=2).min(1) < 0.1
    assert abs(len(p) - len(r)) < 0.1 * len(p) and near.mean() > 0.9


@needs_core
def test_both_matchers_find_the_same_neighbours():
    r = np.random.default_rng(3)
    a = r.normal(size=(300, 128))
    b = np.concatenate([a[:200] + r.normal(0, 0.4, (200, 128)), r.normal(size=(90, 128))])
    a, b = (np.rint(512 * v / np.linalg.norm(v, axis=1, keepdims=True)).clip(-127, 127).astype(np.int8) for v in (a, b))
    ka, kb = np.arange(300) % 2, np.arange(290) % 2
    x, y = kinds.match_kinds(a, b, 0.9, ka, kb), kinds.match_kinds_py(a, b, 0.9, ka, kb)
    assert len(x[0]) > 150 and np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and np.allclose(x[2], y[2], atol=1e-4)
    x, y = adalam.nearest(a, b, ka, kb), adalam.nearest_py(a, b, ka, kb)
    assert np.array_equal(x[0], y[0]) and np.array_equal(x[2], y[2])


def test_only_equal_kinds_are_matched(img):
    k, t, d = DASH(400).detect_and_compute(img)
    m, r = match(d, d, t, 1 - t)
    assert (t[m[:, 0]] == (1 - t)[m[:, 1]]).all() and len(m) == len(r)


def test_saddles_fill_the_budget_only_where_blobs_run_out(img):
    few, more = (DashPairMatcher(4000, saddles=s).match(img, img, angle=0.0)[2]["n_keypoints"][0] for s in (False, True))
    assert more > few
    a, b = (DashPairMatcher(100, saddles=s).match(img, img, angle=0.0)[0] for s in (False, True))
    assert np.array_equal(a, b)


def test_bad_input_is_refused(img):
    with pytest.raises(ValueError):
        DashPairMatcher(backend="gpu")
    with pytest.raises(TypeError):
        DASH(100, no_such_setting=1)
    if native.core is not None:
        with pytest.raises(ValueError):
            DASH().detect_and_compute(np.zeros((10, 10), np.uint8))


def test_the_model_is_the_one_that_was_scored():
    m = np.load(dashcv.DEFAULT_MODEL)
    assert m["proj"].shape == (128, 384) and set(m) == {"support", "pool", "cart", "mag_power", "mean", "proj"}
