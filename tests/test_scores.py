"""The accuracy column of the README has to follow from the stored pose errors."""
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("scores", ROOT / "benchmark/scores.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def test_auc_by_hand():
    assert S.auc([0, 0]) == pytest.approx(100, abs=1e-9)
    assert S.auc([10, 20]) == 0
    assert S.auc([2.5]) == pytest.approx(75)  # rises to 1 at 2.5 degrees, then stays


def test_the_readme_table_is_right():
    text, t = (ROOT / "README.md").read_text(), S.table()
    rows = {"**DASH**, 16384 keypoints": "DASH, 16384 keypoints", "**DASH**, 8192 keypoints": "DASH (8192 keypoints)", "ALIKED + LightGlue, 2048 keypoints": "ALIKED (2048) + LightGlue",
            "XFeat + LighterGlue, 4096 keypoints": "XFeat (4096) + LighterGlue", **{x: x for x in ("DSP-SIFT (COLMAP)", "RootSIFT (OpenCV)", "AKAZE (OpenCV)", "SURF (OpenCV)", "ORB (OpenCV)")}}
    for shown, name in rows.items():
        assert float(re.search(re.escape(shown) + r" \| ([\d.]+) \|", text).group(1)) == pytest.approx(t[name], abs=0.051), name


def test_the_readme_shows_the_larger_budgets_the_writeup_shows():
    """ALIKED at 4096 and 8192 keypoints and DASH with all options must not drop out of the short table."""
    readme, writeup = (ROOT / "README.md").read_text(), (ROOT / "docs/writeup.md").read_text()
    for row, cells, value in ((r"\*\*DASH\*\*, all options on, 16384 keypoints", r"\*\*DASH\*\*, grow and saddles \| 16384", "89.8"),
                              (r"ALIKED \+ LightGlue, 8192 keypoints", r"ALIKED \+ LightGlue \| 8192", "89.4"),
                              (r"ALIKED \+ LightGlue, 4096 keypoints", r"ALIKED \+ LightGlue \| 4096", "88.5")):
        assert re.search(rf"^\| {row} \| {value} \|", readme, re.M), row
        assert re.search(rf"^\| {cells} \| {value} \|", writeup, re.M), cells
