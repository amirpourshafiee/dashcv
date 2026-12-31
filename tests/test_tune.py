import json

import numpy as np
import pytest

pytest.importorskip("pycolmap")
import dash_tune
import scene3d
from dash_tune import core
from dash_tune.__main__ import main


def test_measures():
    assert core.auc([0, 0]) == 100 and core.auc([5, 180]) == 0 and core.auc([2.5]) == 50 and core.auc([]) == 0
    p = core.Pair("a", "b", np.eye(3), np.array([1.0, 0, 0]))
    assert core.pose_error(np.eye(3), np.array([2.0, 0, 0]), p) < 1e-3 and abs(core.pose_error(np.eye(3), np.array([0, 1.0, 0]), p) - 90) < 1e-3
    assert core.pose_error(np.eye(3), np.array([-1.0, 0, 0]), p) > 179
    d, lo, hi = core.difference([1] * 30, [2] * 30)
    assert d == pytest.approx(20) and lo == pytest.approx(20) and hi == pytest.approx(20)


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    d = tmp_path_factory.mktemp("tune")
    return d, scene3d.build(d, n=14, step=1.2)


def test_halves_share_no_photo(scene):
    a, b = core.choose_pairs(scene[1], high=1)
    names = [{n for p in x for n in (p.a, p.b)} for x in (a, b)]
    assert a and b and not names[0] & names[1]


def test_tunes_and_reports(scene, tmp_path, monkeypatch, capsys):
    images, ref = scene
    monkeypatch.setattr(core, "STEPS", [("max_keypoints", [300]), ("grow", [1])])
    monkeypatch.setattr(core, "FEWEST", 5)
    ref.write(tmp_path)
    assert main(["--images", str(images), "--reference", str(tmp_path), "--pairs", "12", "--out", str(tmp_path / "r")]) == 0
    r = json.loads((tmp_path / "r.json").read_text())
    assert len(r["tried"]) == 3 and r["check"]["default"]["auc5"] > 70  # exact poses, clean photos
    assert r["recommended"] in (r["tuned"], core.DEFAULT) and r["verdict"] in (tmp_path / "r.md").read_text()
    slow = core.tune(images, ref, 5, max_ms=0.01, say=lambda s: None)
    assert "not met" in slow["verdict"]


def test_keeps_defaults_when_the_gain_does_not_hold(scene, monkeypatch):
    """A setting that only looks better on the first half must not be recommended."""
    images, ref = scene
    monkeypatch.setattr(core, "STEPS", [("fast", [1])])
    monkeypatch.setattr(core, "FEWEST", 5)
    first = {(p.a, p.b) for p in core.choose_pairs(ref, 10)[0]}
    fake = lambda images, ref, pairs, c, *a, **k: (np.full(len(pairs), 1.0 if c["fast"] and (pairs[0].a, pairs[0].b) in first else 2.0), 10.0)
    monkeypatch.setattr(core, "score", fake)
    r = core.tune(images, ref, 10, say=lambda s: None)
    assert r["tuned"]["fast"] == 1 and r["recommended"] == core.DEFAULT and "did not hold" in r["verdict"]


def test_too_few_photos(scene):
    with pytest.raises(ValueError, match="Add photos"):
        dash_tune.tune(scene[0], scene[1], most=3)
