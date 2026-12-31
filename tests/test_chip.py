"""The graphics chip's kernels, compiled as C++ (DASHSDK_CHIP=emulated): the same points and nearly the same matches as the processor's version. On a Mac apps/speedtest/tools/mac_check.py does this on the chip itself."""
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE = """
import sys; sys.path[:0] = [r"%s", r"%s"]
import numpy as np, dashcv, scene3d
rng = np.random.default_rng(4); a = scene3d.texture(760, 560, rng).astype(np.uint8); x, y = np.meshgrid(np.arange(456), np.arange(560)); u = x / 0.6; i = np.minimum(u.astype(int), 758); f = u - i
b = (a[y, i] * (1 - f) + a[y, i + 1] * f).astype(np.uint8)  # the same picture, pressed together from the side
near = lambda p, q, t: np.mean([np.abs(q - r).max(1).min() < t for r in p])
for c in ({}, dict(grow=1), dict(grow=1, saddles=1, max_keypoints=16384), dict(max_keypoints=500, grow=1)):
    p, q = (dashcv.Matcher(gpu=g, **c) for g in (0, 1)); r, s = p.match(a, b), q.match(a, b); again = q.match(a, b)
    assert len(r[0]) > 400 and abs(len(r[0]) - len(s[0])) <= 0.01 * len(r[0]) and near(r[0].xy, s[0].xy, 0.1) > 0.98, c
    P, Q, R = (np.concatenate(m[3]["points"], 1) for m in (r, s, again)); print(c, len(P), len(Q), near(P, Q, 1), near(Q, P, 1))
    assert len(P) > 50 and abs(len(P) - len(Q)) <= 0.05 * len(P) and min(near(P, Q, 1), near(Q, P, 1)) > 0.6 and np.array_equal(Q, R), c
    f, g = p.extract(a), q.extract(a); assert abs(len(f) - len(g)) <= 0.01 * len(f)
tiny = q.match(a[:40, :36].copy(), b[:33, :50].copy()); print("fine")
""" % (ROOT / "python", ROOT / "tests")


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("cmake") or not shutil.which("ninja"), reason="builds the emulated chip on Linux")
def test_the_chip_finds_what_the_processor_finds():
    d = ROOT / "build" / "emulated"
    subprocess.run(["cmake", "-S", ROOT, "-B", d, "-G", "Ninja", "-DDASHSDK_CHIP=emulated", "-DDASHSDK_TOOLS=OFF", "-DDASHSDK_TESTS=OFF"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["cmake", "--build", d], check=True, stdout=subprocess.DEVNULL)
    r = subprocess.run([sys.executable, "-c", CODE], env={**os.environ, "DASHSDK_LIBRARY": str(d / "libdashsdk.so")}, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().endswith("fine"), r.stdout + r.stderr


def test_without_a_chip_there_is_an_error_and_no_silent_fallback():
    import dashcv

    if sys.platform == "darwin" or "emulated" in os.environ.get("DASHSDK_LIBRARY", ""):
        pytest.skip("this build has a chip")
    with pytest.raises(dashcv.Error, match="graphics chip"):
        dashcv.Matcher(gpu=1)
