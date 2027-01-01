"""Checks an installed copy of dashcv: python scripts/check_install.py [--python-only]. It needs nothing but the package and NumPy."""
import sys
from pathlib import Path

import numpy as np

import dashengine
from dashengine import DASH, MODEL_3D, DashPairMatcher, match, native


def photo(seed=0, h=420, w=560):
    """Soft discs of many sizes."""
    r, im = np.random.default_rng(seed), np.full((h, w), 110.0)
    y, x = np.mgrid[:h, :w]
    for _ in range(400):
        cx, cy, s, g = r.uniform(0, w), r.uniform(0, h), r.uniform(3, 18), r.uniform(-90, 90)
        im += g * np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s)))
    return im.clip(0, 255).astype(np.uint8)


def check(**kw):
    a = photo()
    p, q, _ = DashPairMatcher(1000, threads=2, **kw).match(a, a[13:, 24:].copy(), angle=0.0)
    good = np.linalg.norm(p - q - [24, 13], axis=1) < 1
    assert len(p) > 100 and good.mean() > 0.95, (kw, len(p), good.mean())
    return len(p)


def check_no_views():
    """Viewpoint correction was removed (docs/writeup.md of the repository): nothing of it may come back into a package."""
    try:
        DashPairMatcher(1000, views=True)
    except TypeError:
        pass
    else:
        raise AssertionError("views=True is accepted")
    here = Path(dashengine.__file__).parent
    assert not list(here.glob("views*")) and not hasattr(native.core, "sum_taps") and not any(b"ASIFT" in f.read_bytes() for f in here.glob("*.py"))


def check_grow(**kw):
    """Match growing has to add matches and place them to a tenth of a pixel."""
    a = photo()
    b = a[13:, 24:].copy()
    n = [DashPairMatcher(1000, threads=2, consistent=True, saddles=True, grow=g, **kw).match(a, b, angle=0.0)[:2] for g in (False, True)]
    off = np.linalg.norm(n[1][0] - n[1][1] - [24, 13], axis=1)
    assert len(n[1][0]) >= len(n[0][0]) and np.median(off) < 0.1 and (off < 1).mean() > 0.95, (len(n[0][0]), len(n[1][0]), np.median(off))
    return len(n[1][0])


where = Path(dashengine.__file__).resolve()
assert "site-packages" in where.parts, f"this is not an installed copy: {where}"
if "--python-only" in sys.argv:
    assert native.core is None
else:
    assert native.core is not None, "the C++ core is missing"
    print("C++ core", native.core.match_kernels(), check(), check(consistent=True), check(model=MODEL_3D, pool=3), "match growing", check_grow(),
          "fast", native.core.fast_kernels(), check(fast=True), check(consistent=True, fast=True))
print("Python version", check(backend="python"), check(backend="python", model=MODEL_3D, pool=3), "match growing", check_grow(backend="python"), "fast", check(backend="python", fast=True))
check_no_views()
f = DASH(500).detect_and_compute(photo())
assert len(match(f[2], f[2], f[1], f[1])[0]) > 100
extra = {"cv2", "torch", "scipy"} & set(sys.modules)
assert not extra, extra
print("ok", dashengine.__version__, sys.version.split()[0], "NumPy", np.__version__)
