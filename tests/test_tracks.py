"""Fewer matches, chosen so that the photos stay tied together."""
import numpy as np
import pytest

pytest.importorskip("pycolmap")
import scene3d
from dash_colmap import core, tracks


def test_labels():
    a, b = np.array([0, 1, 5, 7, 3]), np.array([1, 2, 6, 5, 3])
    assert tracks.labels(9, a, b).tolist() == [0, 0, 0, 3, 4, 5, 5, 5, 8]
    n = 3000  # a long chain, in a shuffled order
    o = np.random.default_rng(0).permutation(n)
    assert (tracks.labels(n, o[:-1], o[1:]) == 0).all()


def many(photos=6, n=2000, seed=0):
    """Point i is the same place in every photo that sees it: 0..299 are seen by all, the rest by two neighbours."""
    rng = np.random.default_rng(seed)
    points = {f"{k}": rng.uniform(0, [640, 480], (n, 2)) for k in range(photos)}
    m = {}
    for k in range(photos):
        for j in range(k + 1, photos):
            own = np.arange(300) if j > k + 1 else np.r_[np.arange(300), 300 + k * 250 + np.arange(250)]
            m[f"{k}", f"{j}"] = np.stack([own, own], 1)
    return points, m, {k: (480, 640) for k in points}


def test_keeps_long_tracks_first():
    points, m, shapes = many()
    out = tracks.thin(points, m, shapes, 200)
    assert set(out) == set(m)
    for p, x in out.items():
        assert {tuple(r) for r in x} <= {tuple(r) for r in m[p]} and len(x) >= tracks.LEAST
        assert (x[:, 0] < 300).mean() > 0.95
    assert sum(map(len, out.values())) < 0.9 * sum(map(len, m.values()))


def test_spread_over_the_photo():
    points, m, shapes = many()
    for k in points:  # most of the long tracks crowd into a corner
        points[k][:250] = points[k][:250] / 10
    out = tracks.thin(points, m, shapes, 100)
    used = np.unique(np.concatenate([x[:, 0] for (a, _), x in out.items() if a == "0"]))
    xy = points["0"][used]
    assert (xy[:, 0] > 100).sum() > 30


def test_everything_stays_if_there_is_room_and_weak_pairs_keep_some():
    points, m, shapes = many()
    assert all((tracks.thin(points, m, shapes, 5000)[p] == m[p]).all() for p in m)
    m["0", "5"] = np.stack([1900 + np.arange(80)] * 2, 1)
    assert len(tracks.thin(points, m, shapes, 50)["0", "5"]) >= tracks.LEAST
    assert tracks.thin(points, {}, shapes, 50) == {}


def test_a_track_with_two_points_in_a_photo_comes_last():
    points = {k: np.random.default_rng(1).uniform(0, 50, (20, 2)) for k in "abc"}
    m = {("a", "b"): np.array([[0, 0], [1, 1], [2, 2]]), ("b", "c"): np.array([[0, 0], [1, 1], [2, 2]]), ("a", "c"): np.array([[1, 0], [2, 2]])}  # 0 and 1 of a are joined through c
    tracks.LEAST, least = 0, tracks.LEAST
    try:
        out = tracks.thin(points, m, {k: (50, 50) for k in "abc"}, 1)
    finally:
        tracks.LEAST = least
    assert out["a", "b"].tolist() == [[2, 2]]


def test_reads_large_jpegs_quickly_and_alike(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    a = scene3d.texture(3200, 2400, np.random.default_rng(2)).astype(np.uint8)
    rgb = np.stack([a] * 3, 2)
    Image.fromarray(rgb).save(tmp_path / "a.jpg", quality=95)
    x, scale = core.read_gray(tmp_path / "a.jpg", 1000)
    assert core._read_jpeg(tmp_path / "a.jpg", 1000) is not None and x.shape == (750, 1000) and scale == (3.2, 3.2)
    keep, core.Image = core.Image, None
    try:
        y, other = core.read_gray(tmp_path / "a.jpg", 1000)
    finally:
        core.Image = keep
    d = x.astype(int) - y
    assert other == scale and np.abs(d).mean() < 1 and abs(d.mean()) < 0.2
    assert core._read_jpeg(tmp_path / "a.jpg", 1700) is None and core._read_jpeg(tmp_path / "a.jpg", 0) is None  # not twice as large; full size asked for
