"""Checks an installed copy of dashcv: python scripts/check_install.py. Needs only the package and NumPy."""
from pathlib import Path

import numpy as np

import dashcv

assert "site-packages" in Path(dashcv.__file__).parts, f"this is not an installed copy: {dashcv.__file__}"
rng = np.random.default_rng(0)
photo, (y, x) = np.full((420, 560), 110.0), np.mgrid[:420, :560]
for _ in range(400):  # soft discs of many sizes
    cx, cy, s, g = rng.uniform(0, 560), rng.uniform(0, 420), rng.uniform(3, 18), rng.uniform(-90, 90)
    photo += g * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
photo = photo.clip(0, 255).astype(np.uint8)
moved = photo[13:, 24:].copy()
for settings in ({}, dict(preset="embedded")):
    p, q = dashcv.match(photo, moved, **settings)
    good = np.linalg.norm(p - q - [24, 13], axis=1) < 1
    assert len(p) > 100 and good.mean() > 0.95, (settings, len(p), good.mean())
    print(settings or "defaults", len(p), "matches,", f"{good.mean():.1%} within 1 px")
print("ok", dashcv.__version__, dashcv.build_info())
