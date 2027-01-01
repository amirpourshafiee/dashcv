"""The quick import must leave the same database as COLMAP's own, or step aside."""
import sqlite3

import numpy as np
import pytest

pycolmap = pytest.importorskip("pycolmap")
Image = pytest.importorskip("PIL.Image")
import scene3d
from dash_colmap import core, importing
from PIL import TiffImagePlugin

R = TiffImagePlugin.IFDRational
SINGLE, AUTO = pycolmap.CameraMode.SINGLE, pycolmap.CameraMode.AUTO


def photo(path, i=0, size=(640, 480), focal=8.8, gps=True, south_west=False, orientation=1, below=False, model="FC6310"):
    e = Image.Exif()
    e[271], e[272], e[274] = "DJI", model, orientation
    lens = e.get_ifd(0x8769)
    if focal:
        lens[0x920A], lens[0xA405] = R(int(focal * 100), 100), int(focal * 2.7)
    if gps:
        g = e.get_ifd(0x8825)
        g[1], g[2] = "S" if south_west else "N", (R(37), R(31), R(12345 + 71 * i, 1000))
        g[3], g[4] = "W" if south_west else "E", (R(122), R(2), R(54321 + 37 * i, 1000))
        g[5], g[6] = b"\1" if below else b"\0", R(123456 + 13 * i, 1000)
    a = scene3d.texture(*size, np.random.default_rng(i)).astype(np.uint8)
    Image.fromarray(a).convert("RGB").save(path, exif=e, quality=92)


def database(path, fill):
    path.unlink(missing_ok=True)
    pycolmap.Database.open(path).close()
    used = fill(path)
    c = sqlite3.connect(path)
    out = {t: c.execute(f"select * from {t}").fetchall() for (t,) in c.execute("select name from sqlite_master where type='table'")}
    c.close()
    return used, out


def both(tmp_path, folder, mode):
    o = pycolmap.ImageReaderOptions()
    o.camera_model = "OPENCV"
    used, a = database(tmp_path / "a.db", lambda p: importing.quick(p, folder, mode, o))
    _, b = database(tmp_path / "b.db", lambda p: pycolmap.import_images(p, folder, mode, options=o))
    assert not (tmp_path / "a.db.trial").exists()
    return used, a, b


@pytest.mark.parametrize("mode", [SINGLE, AUTO])
@pytest.mark.parametrize("notes", [dict(), dict(south_west=True), dict(gps=False), dict(orientation=6), dict(focal=0)])
def test_same_database(tmp_path, mode, notes):
    d = tmp_path / "photos"
    d.mkdir()
    for i in range(5):
        photo(d / f"p{i}.JPG", i, **notes)
    (d / "LICENSE").write_text("not a photo")
    used, a, b = both(tmp_path, d, mode)
    if used:
        assert a == b and len(a["images"]) == 5
    else:
        assert a["images"] == a["cameras"] == a["rigs"] == []
    assert used or notes.get("focal") == 0  # without a focal length COLMAP may give every photo its own camera


def test_flight_across_sea_level(tmp_path):
    d = tmp_path / "photos"
    d.mkdir()
    for i in range(6):
        photo(d / f"p{i}.jpg", i, below=i in (3, 5))
    used, a, b = both(tmp_path, d, AUTO)
    assert used and a == b


@pytest.mark.parametrize("odd", ["zoom", "size", "png", "damaged", "gps", "camera", "folder", "few"])
def test_steps_aside(tmp_path, odd):
    d = tmp_path / "photos"
    d.mkdir()
    for i in range(2 if odd == "few" else 4):
        photo(d / f"p{i}.jpg", i)
    if odd == "png":
        Image.open(d / "p3.jpg").save(d / "p4.png")
    elif odd == "damaged":
        (d / "p3.jpg").write_bytes(b"this is no photo")
    elif odd == "folder":
        (d / "sub").mkdir()
        photo(d / "sub" / "p5.jpg", 5)
    elif odd != "few":
        photo(d / "p3.jpg", 3, **{"zoom": dict(focal=20), "size": dict(size=(480, 640)), "gps": dict(gps=False), "camera": dict(model="other")}[odd])
    used, a, _ = both(tmp_path, d, SINGLE)
    assert not used and a["images"] == a["cameras"] == []


def test_photo_that_breaks_off(tmp_path):
    """Its notes are fine, its picture is not. The other photos are matched, as before."""
    d = tmp_path / "photos"
    d.mkdir()
    for i in range(4):
        photo(d / f"p{i}.jpg", 0)
    whole = (d / "p3.jpg").read_bytes()
    (d / "p3.jpg").write_bytes(whole[: len(whole) // 3])
    keep, importing.Image = importing.Image, None
    try:
        want = core.run(tmp_path / "old.db", d)
    finally:
        importing.Image = keep
    assert core.run(tmp_path / "new.db", d) == want
