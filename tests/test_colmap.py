import numpy as np
import pytest

pycolmap = pytest.importorskip("pycolmap")
import dash_colmap
import scene3d
from dash_colmap import core
from dash_colmap.__main__ import main


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    d = tmp_path_factory.mktemp("scene")
    return d, scene3d.build(d, n=6)


def poses_agree(model, ref, degrees, share):
    """Largest rotation error between pairs of cameras, and the camera places after alignment as a share of the path length."""
    assert model.num_reg_images() == ref.num_reg_images()
    a = {i.name: i.cam_from_world() for i in model.images.values()}
    b = {i.name: i.cam_from_world() for i in ref.images.values()}
    names = sorted(a)
    for n in names[1:]:
        x, y = (np.asarray((p[n] * p[names[0]].inverse()).rotation.matrix()) for p in (a, b))
        assert np.degrees(np.arccos(np.clip((np.trace(x.T @ y) - 1) / 2, -1, 1))) < degrees
    p, q = (np.array([-np.asarray(c[n].rotation.matrix()).T @ np.asarray(c[n].translation) for n in names]) for c in (a, b))
    p0, q0 = p - p.mean(0), q - q.mean(0)
    U, S, V = np.linalg.svd(q0.T @ p0)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ V))])
    fit = (np.trace(np.diag(S) @ D) / (p0**2).sum()) * p0 @ (U @ D @ V).T
    assert np.abs(fit - q0).max() < share * np.ptp(q, axis=0).max()


def test_reconstructs_a_known_scene(scene, tmp_path):
    images, ref = scene
    r = dash_colmap.run(tmp_path / "a.db", images, camera_model="SIMPLE_PINHOLE", single_camera=True)
    assert r["photos"] == 6 and r["pairs"] == 15 and r["verified_pairs"] >= 12 and r["verified_matches"] > 0.9 * r["matches"]
    (tmp_path / "out").mkdir()
    model = pycolmap.incremental_mapping(tmp_path / "a.db", images, tmp_path / "out")[0]
    poses_agree(model, ref, 0.3, 0.01)
    assert abs(next(iter(model.cameras.values())).params[0] / scene3d.F - 1) < 0.01


def test_photos_turned_by_any_angle(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    ref = scene3d.build(images, n=5, roll=[0, 1.6, 3.1, -1.2, 0.7])
    r = dash_colmap.run(tmp_path / "a.db", images, rotation="any", camera_model="SIMPLE_PINHOLE", single_camera=True)
    upright = dash_colmap.run(tmp_path / "b.db", images, camera_model="SIMPLE_PINHOLE", single_camera=True)
    assert r["verified_pairs"] >= 8 and r["verified_matches"] > 5 * upright["verified_matches"]  # why the option exists
    (tmp_path / "out").mkdir()
    poses_agree(pycolmap.incremental_mapping(tmp_path / "a.db", images, tmp_path / "out")[0], ref, 0.5, 0.02)


def test_half_size_photos_keep_their_coordinates(scene, tmp_path):
    images, ref = scene
    dash_colmap.run(tmp_path / "a.db", images, max_size=320)
    db = pycolmap.Database.open(tmp_path / "a.db")
    ids = {i.name: i.image_id for i in db.read_all_images()}
    k = np.asarray(db.read_keypoints(ids["photo_000.png"]))[:, :2]
    k2 = np.asarray(db.read_keypoints(ids["photo_001.png"]))[:, :2]
    m = np.asarray(db.read_matches(ids["photo_000.png"], ids["photo_001.png"]))
    db.close()
    assert k[:, 0].max() > 500 and k[:, 1].max() > 380
    a, b = (next(i for i in ref.images.values() if i.name == n).cam_from_world() for n in ("photo_000.png", "photo_001.png"))
    rel = b * a.inverse()
    E = np.asarray(pycolmap.essential_matrix_from_pose(rel))
    ray = lambda p: np.c_[(p - [scene3d.W / 2, scene3d.H / 2]) / scene3d.F, np.ones(len(p))]
    x, y = ray(k[m[:, 0]]), ray(k2[m[:, 1]])
    line = x @ E.T
    assert np.median(np.abs((line * y).sum(1)) / np.linalg.norm(line[:, :2], axis=1)) * scene3d.F < 0.6  # pixels from the true epipolar line


def test_pair_lists(tmp_path):
    n = [f"{i}.jpg" for i in range(6)]
    assert len(core.exhaustive_pairs(n)) == 15
    s = core.sequential_pairs(n, overlap=2)
    assert ("0.jpg", "1.jpg") in s and ("0.jpg", "2.jpg") in s and ("0.jpg", "3.jpg") not in s
    assert ("0.jpg", "4.jpg") in core.sequential_pairs(n, overlap=3)
    f = tmp_path / "pairs.txt"
    f.write_text("# my pairs\n0.jpg 1.jpg\n\nmy photo.jpg 2.jpg\n3.jpg 3.jpg\n")
    assert core.read_pairs(f, [*n, "my photo.jpg"]) == [("0.jpg", "1.jpg"), ("my photo.jpg", "2.jpg")]
    f.write_text("0.jpg nothere.jpg\n")
    with pytest.raises(ValueError, match="line 1"):
        core.read_pairs(f, n)


def test_never_replaces_work_unasked(scene, tmp_path, capsys):
    images, _ = scene
    pairs = [("photo_000.png", "photo_001.png")]
    r = dash_colmap.run(tmp_path / "a.db", images, pairs)
    with pytest.raises(RuntimeError, match="overwrite"):
        dash_colmap.run(tmp_path / "a.db", images, pairs)
    assert dash_colmap.run(tmp_path / "a.db", images, pairs, overwrite=True)["matches"] == r["matches"]
    assert main(["--database", str(tmp_path / "a.db"), "--images", str(images)]) == 1 and "overwrite" in capsys.readouterr().err
    assert main(["--database", str(tmp_path / "x.db"), "--images", str(tmp_path / "none")]) == 1 and not (tmp_path / "x.db").exists()


def test_refuses_points_that_belong_to_one_pair(scene, tmp_path):
    with pytest.raises(ValueError, match="several pairs share"):
        dash_colmap.run(tmp_path / "x.db", scene[0], grow=1)
    assert not (tmp_path / "x.db").exists()


def test_command_line_with_mapping(scene, tmp_path, capsys):
    images, _ = scene
    assert main(["--database", str(tmp_path / "a.db"), "--images", str(images), "--pairs", "sequential", "--overlap", "3", "--single-camera", "--map", str(tmp_path / "out")]) == 0
    assert "6 of 6 photos" in capsys.readouterr().out and (tmp_path / "out" / "0" / "images.bin").exists()
