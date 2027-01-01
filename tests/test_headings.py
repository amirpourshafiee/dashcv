"""Photos described once at their own heading must give what matching every pair directly gives."""
import collections

import numpy as np
import pytest

pytest.importorskip("pycolmap")
import dashcv
import scene3d
from dash_colmap import core, headings


def direct(photos, pairs):
    m = dashcv.Matcher()
    return {p: m.match(photos[p[0]], photos[p[1]])[2] for p in pairs}


def counts(found, pairs):
    return np.array([len(found[p]) for p in pairs])


@pytest.fixture(scope="module")
def flight():
    """Back and forth over the scene, every second line upside down."""
    rng = np.random.default_rng(3)
    t = scene3d.texture(1500, 1100, rng).astype(np.uint8)
    out = {}
    for line in range(3):
        for i in range(4):
            c = t[250 * line : 250 * line + 480, 230 * i : 230 * i + 640]
            out[f"{line}{i}"] = np.ascontiguousarray(c[::-1, ::-1] if line % 2 else c)
    return out


def test_flight_lines_in_both_directions(flight):
    pairs = [(a, b) for a, b in core.exhaustive_pairs(flight) if abs(int(a[0]) - int(b[0])) <= 1 and abs(int(a[1]) - int(b[1])) <= 1]
    feats, found, n = headings.match_all(dashcv.Matcher(), flight, sorted(flight), pairs)
    want, got = counts(direct(flight, pairs), pairs), counts(found, pairs)
    assert set(feats) == set(flight) and set(found) == set(pairs)
    assert n.get("direct", 0) <= 2 and n["glances"] <= len(flight) + 6 and n["groups"] == 1  # small copies, about one pair per photo
    assert got.sum() > 0.97 * want.sum() and (got > 0.8 * want).all()
    for (a, b), m in found.items():  # the numbers belong to the features that are returned
        x, y = feats[a].xy[m[:, 0]], feats[b].xy[m[:, 1]]
        assert headings.apart(headings.turned(x, y), 0 if int(a[0]) % 2 == int(b[0]) % 2 else np.pi) < 0.05


def test_compass(flight):
    """Headings from the drone are used if they fit the photos, whatever direction they count from, and ignored if they do not."""
    pairs = [(a, b) for a, b in core.exhaustive_pairs(flight) if abs(int(a[0]) - int(b[0])) <= 1 and abs(int(a[1]) - int(b[1])) <= 1]
    want = counts(direct(flight, pairs), pairs)
    right = {n: 0.7 + np.pi * (int(n[0]) % 2) for n in flight}
    _, found, n = headings.match_all(dashcv.Matcher(), flight, sorted(flight), pairs, known=right)
    assert n["compass"] == 1 and "groups" not in n and n.get("direct", 0) == 0 and counts(found, pairs).sum() > 0.95 * want.sum()
    _, found, n = headings.match_all(dashcv.Matcher(), flight, sorted(flight), pairs, known={n: 1.0 * i for i, n in enumerate(sorted(flight))})
    assert "compass" not in n and counts(found, pairs).sum() > 0.97 * want.sum()
    one = {**right, "11": right["11"] + 2.0}  # a single wrong note
    _, found, n = headings.match_all(dashcv.Matcher(), flight, sorted(flight), pairs, known=one)
    assert counts(found, pairs).sum() > 0.9 * want.sum()


def test_reads_the_compass_from_photos(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b'xx drone:FlightYawDegree="+10.0" drone:GimbalYawDegree="-149.39" yy')
    (tmp_path / "b.jpg").write_bytes(b'xx drone:FlightYawDegree="+20.0" drone:GimbalYawDegree="+30.61" yy')
    k = headings.from_photos(tmp_path, ["a.jpg", "b.jpg"])
    assert np.allclose([k["a.jpg"], k["b.jpg"]], np.radians([149.39, -30.61]))
    (tmp_path / "c.jpg").write_bytes(b"<Camera:Yaw>205.5</Camera:Yaw>")
    (tmp_path / "d.jpg").write_bytes(b"<Camera:Yaw>25.5</Camera:Yaw>")
    assert np.allclose(np.degrees(list(headings.from_photos(tmp_path, ["c.jpg", "d.jpg"]).values())), [-205.5, -25.5])
    assert headings.from_photos(tmp_path, ["a.jpg", "c.jpg"]) == {}  # not the same kind of note
    (tmp_path / "e.jpg").write_bytes(b"no note")
    assert headings.from_photos(tmp_path, ["a.jpg", "e.jpg"]) == {} == headings.from_photos(tmp_path, [])


def circling(n=16, tilt=45):
    """A camera that circles the scene and looks at its middle from the side. Going round once, its picture turns by less than a full circle, so
    headings cannot add up."""
    rng = np.random.default_rng(0)
    tex = scene3d.texture(1400, 1400, rng)
    plane, scene3d.PLANES = scene3d.PLANES, [((0, 0, 0), (1, 0, 0), (0, 1, 0), (7, 7))]
    try:
        out = {}
        for i in range(n):
            t, e = 2 * np.pi * i / n, np.radians(tilt)
            c = 6 * np.array([np.cos(t) * np.cos(e), np.sin(t) * np.cos(e), -np.sin(e)])
            z = -c / np.linalg.norm(c)
            x = np.cross([0, 0, 1.0], z)
            x /= np.linalg.norm(x)
            R = np.stack([x, np.cross(z, x), z])
            out[f"{i:02d}"] = scene3d.render(R, -R @ c, [tex], rng)
        return out
    finally:
        scene3d.PLANES = plane


def test_circling_camera_where_headings_do_not_add_up():
    photos = circling()
    names = sorted(photos)
    pairs = [(names[i], names[j]) for i in range(16) for j in range(i + 1, 16) if min(j - i, 16 - j + i) <= 3]
    want = direct(photos, pairs)
    _, found, n = headings.match_all(dashcv.Matcher(), photos, names, pairs)
    a, b = counts(want, pairs), counts(found, pairs)
    print(n, a.tolist(), b.tolist())
    assert b.sum() > 0.9 * a.sum()
    assert all(y >= headings.FEW for x, y in zip(a, b) if x >= 2 * headings.FEW)  # no good pair is lost


def test_separate_places_and_unrelated_photos(flight):
    rng = np.random.default_rng(9)
    other = scene3d.texture(1000, 520, rng).astype(np.uint8)
    photos = {**{k: flight[k] for k in ("00", "01", "10")}, "x": np.ascontiguousarray(other[:480, :640]), "y": np.ascontiguousarray(np.rot90(other[20:500, 200:840])), "z": np.full((480, 640), 90, np.uint8)}
    pairs = core.exhaustive_pairs(photos)
    feats, found, n = headings.match_all(dashcv.Matcher(), photos, sorted(photos), pairs)
    assert n["groups"] == 3 and set(found) == set(pairs) and len(feats["z"]) == 0
    assert len(found["x", "y"]) > 300 and len(found["00", "10"]) > 300 and len(found["00", "x"]) < 30


def test_a_wrong_heading_is_repaired(flight, monkeypatch):
    """Even if one photo gets a wrong rotation at first, its pairs come out right."""
    real, calls = dashcv.Matcher.match, collections.Counter()

    def lies(self, a, b, rotation=None):
        x, y, m, i = real(self, a, b, rotation)
        calls["n"] += 1
        if calls["n"] == 2:
            i = {**i, "rotation": i["rotation"] + 2.0}
        return x, y, m, i

    monkeypatch.setattr(dashcv.Matcher, "match", lies)
    pairs = [(a, b) for a, b in core.exhaustive_pairs(flight) if abs(int(a[0]) - int(b[0])) <= 1 and abs(int(a[1]) - int(b[1])) <= 1]
    _, found, n = headings.match_all(dashcv.Matcher(), flight, sorted(flight), pairs)
    monkeypatch.undo()
    want, got = counts(direct(flight, pairs), pairs), counts(found, pairs)
    assert n["again"] > 0 and got.sum() > 0.95 * want.sum() and (got > 0.7 * want).all()


def test_shrink_agrees_with_colmap():
    import pycolmap

    a = scene3d.texture(903, 677, np.random.default_rng(2)).astype(np.uint8)
    b = pycolmap.Bitmap.from_array(a)
    b.rescale(400, 300)
    assert np.abs(core.shrink(a, 400, 300).astype(int) - np.asarray(b.to_array()).reshape(300, 400)).max() <= 1  # odd size: exactly its filter
    a = a[:676, :900]
    b = pycolmap.Bitmap.from_array(a)
    b.rescale(300, 225)
    d = core.shrink(a, 300, 225).astype(int) - np.asarray(b.to_array()).reshape(225, 300)
    assert np.abs(d).mean() < 2 and abs(d.mean()) < 0.1  # halved first
    x = np.tile(np.arange(800) * 0.25, (600, 1)).astype(np.uint8)  # a ramp stays in place: no shift of the coordinates
    assert np.abs(core.shrink(x, 200, 150)[75, 10:190] - ((np.arange(200) + 0.5) * 4 - 0.5)[10:190] * 0.25).max() < 1.1
