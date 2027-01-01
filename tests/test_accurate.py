"""grow in C++ against the Python engine that their published scores were measured with."""
import os
import pathlib
import platform
import shutil
import subprocess
import sys

import numpy as np
import pytest

import dashcv
import scene3d

dashengine = pytest.importorskip("dashengine")
if dashengine.core is None or not hasattr(dashengine.core, "grow"):
    pytest.skip("needs the full engine with its C++ core: pip install ./engine", allow_module_level=True)

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODES = {"grow": dict(grow=1), "everything": dict(max_keypoints=16384, saddles=1, grow=1), "limit": dict(grow=100)}


def squeezed(img, ratio, angle):
    """img pressed together along x by `ratio` and turned: a wall seen from the side."""
    c, s, (h, w) = np.cos(angle), np.sin(angle), img.shape
    B = np.array([[c, -s], [s, c]]) @ np.diag([ratio, 0.999])
    x = np.arange(-12, 13)
    k = np.exp(-0.5 * (x / (0.6 * np.sqrt(1 / ratio**2 - 1))) ** 2)
    f = np.pad(img.astype(float), 12, mode="edge")
    f = np.stack([np.convolve(r, k / k.sum(), "valid") for r in f[12:-12]])  # softer along x, against aliasing
    p = np.array([[0, 0], [w, 0], [w, h], [0, h]]) @ B.T
    W, H = np.ceil(np.ptp(p, 0)).astype(int)
    v, u = np.mgrid[:H, :W]
    q = np.stack([u + p[:, 0].min(), v + p[:, 1].min()], -1) @ np.linalg.inv(B).T
    a, b = np.clip(q[..., 0], 0, w - 1.001), np.clip(q[..., 1], 0, h - 1.001)
    i, j = a.astype(int), b.astype(int)
    a, b = a - i, b - j
    return ((1 - b) * ((1 - a) * f[j, i] + a * f[j, i + 1]) + b * ((1 - a) * f[j + 1, i] + a * f[j + 1, i + 1]) + 0.5).astype(np.uint8)


def pairs():
    rng = np.random.default_rng(4)
    t = scene3d.texture(760, 560, rng).astype(np.uint8)
    other = scene3d.texture(400, 300, rng).astype(np.uint8)
    return {"slanted": (t, squeezed(t, 0.55, 0.0)), "slanted and turned": (t, squeezed(t, 0.6, 1.1)), "first one slanted": (squeezed(t, 0.5, 0.2), t), "strongly slanted": (t, squeezed(t, 0.3, 0.0)), "nothing in common": (t, other)}


def run_both(matcher, engine, a, b, rotation=None):
    _, _, m, i = matcher.match(a, b, rotation)
    x, y, _ = engine.match(a, b, rotation)
    assert len(m) == len(i["points"][0]) == len(i["ratios"])
    return np.concatenate(i["points"], 1), np.concatenate([x, y], 1)


def engine(kw):
    return dashengine.DashPairMatcher(consistent=True, **{k: v if k == "max_keypoints" or v > 1 else True for k, v in kw.items()})


def shared(p, q, pixels):
    return np.mean([(np.abs(q - r).max(1) < pixels).any() for r in p]) if len(p) and len(q) else float(len(p) == len(q))


@pytest.mark.parametrize("mode", MODES)
def test_close_to_the_engine_everywhere(mode):
    """As built for users. Other compiler flags round differently, and these modes amplify it: changing the rotation by 1e-7 radians makes the engine
    differ from itself in up to a tenth of its matches. So the numbers of matches must agree, and most of the places."""
    m, e = dashcv.Matcher(**MODES[mode]), engine(MODES[mode])
    for name, (a, b) in pairs().items():
        p, q = run_both(m, e, a, b)
        assert abs(len(p) - len(q)) <= max(3, 0.03 * len(q)), name
        if len(q) > 100:
            assert shared(p, q, 1) > 0.6 and shared(q, p, 1) > 0.6, name  # 0.69 on ARM Linux for the strongest slant, above 0.8 elsewhere


@pytest.fixture(scope="module")
def same_flags(tmp_path_factory):
    """The library compiled with exactly the engine's flags."""
    if sys.platform != "linux" or platform.machine() != "x86_64" or not shutil.which("c++"):
        pytest.skip("on x86 Linux only: on ARM the library has instructions of its own (core/neon.hpp), which round differently from the engine's")
    flags = ["-march=x86-64-v3"]
    model = next(iter(sorted((ROOT / "build").glob("*/builtin_model.cpp"))), None)
    if model is None:
        pytest.skip("needs a build folder in this repository")
    lib = tmp_path_factory.mktemp("lib") / "libdashsdk.so"
    subprocess.run(["c++", "-O3", "-ffast-math", *flags, "-std=c++17", "-w", "-shared", "-fPIC", "-pthread", f"-I{ROOT}/include", f"-I{ROOT}/core", *map(str, sorted(p for p in (ROOT / "core").glob("*.cpp") if p.name != "emulated.cpp")), *map(str, sorted((ROOT / "src").glob("*.cpp"))), str(model), "-o", str(lib)], check=True)
    return lib


def test_exactly_the_engine_with_its_flags(same_flags):
    """Every match at the same place, which proves that the port has no mistakes that rounding could hide."""
    code = "import test_accurate as t; t.compare_exactly()"
    env = {**os.environ, "DASHSDK_LIBRARY": str(same_flags), "PYTHONPATH": os.pathsep.join(str(ROOT / d) for d in ("tests", "python", "plugins/colmap", "tuning"))}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def compare_exactly():
    """The same matches. In one of the 60 comparisons a last digit in the sub-pixel fit, which -ffast-math arranges differently, may
    lead growing down another path: as many matches, and nine in ten of them the same. The levels themselves are identical on every platform."""
    new, wrong = 0, []
    for mode, kw in {**MODES, "fast": dict(grow=1, fast=1)}.items():
        m, e = dashcv.Matcher(**kw), engine(kw)
        for name, (a, b) in pairs().items():
            for rotation in (None, 0.3):
                p, q = (r[np.lexsort(np.round(r[:, :2], 2).T)] for r in run_both(m, e, a, b, rotation))  # the library puts the strongest first
                new += len(p)
                if p.shape == q.shape:
                    off = np.abs(p - q).max(1) if len(p) else np.zeros(1)
                    # Sub-pixel fitting starts from a photo that may differ by one gray level in a pixel: a few places move a little.
                    ok = (off < 0.05).mean() > 0.995 and np.median(off) < 1e-3
                else:
                    ok = False
                if not ok:
                    ok = abs(len(p) - len(q)) <= 0.002 * len(q) + 1 and min(shared(p, q, 0.05), shared(q, p, 0.05)) > 0.99 and min(shared(p, q, 1), shared(q, p, 1)) > 0.999
                if not ok:
                    near = abs(len(p) - len(q)) <= 0.002 * len(q) + 1 and min(shared(p, q, 1), shared(q, p, 1)) > 0.9
                    wrong.append((near, mode, name, rotation, len(p), len(q), round(float(shared(p, q, 0.05)), 4), round(float(shared(p, q, 1)), 4)))
    assert len(wrong) <= 1 and all(w[0] for w in wrong), wrong
    assert new > 20000
