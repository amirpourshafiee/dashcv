"""The video reads its numbers from the writeup and from modes.json: check that they are still where it looks."""
import importlib.util
import json
import pathlib

import numpy as np
import pytest

pytest.importorskip("PIL")
cv2 = pytest.importorskip("cv2")
ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(pathlib.Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if not (ROOT / "paper/video.py").exists():  # the source package leaves paper/ out
    pytest.skip("no paper/ here", allow_module_level=True)
video, modes = load("paper/video.py"), load("benchmark/release/modes.py")


def test_the_tables_of_the_writeup_are_found():
    assert video.number(video.table("| method | keypoints | AUC@5 |")["DASH"][1]) == 87.2
    assert video.number(video.table("| method | HardMatch")["DASH, embedded"][1]) == 9.5
    assert video.number(video.table("| method | Pixel 4 phone")["DASH, embedded"][0]) == 166
    assert video.number(video.table("| method | time per pair |")["DASH, default, processor"][0]) == 48


def test_every_recorded_mode_is_one_the_script_measures():
    recorded = json.loads((ROOT / "benchmark/release/modes.json").read_text())
    for size in recorded["sizes"].values():
        assert list(size) == list(modes.MODES)


def test_a_mode_can_be_measured(tmp_path):
    photo = np.random.default_rng(0).integers(0, 255, (300, 500), np.uint8)
    cv2.imwrite(str(tmp_path / "a.png"), cv2.GaussianBlur(photo, (0, 0), 2))
    a = modes.load(str(tmp_path / "a.png"), 320, 240)
    assert a.shape == (240, 320)
    r = modes.measure(a, a, {}, None, runs=1)
    assert r["ms"] > 0 and 0 < r["matches"] <= r["keypoints"]
