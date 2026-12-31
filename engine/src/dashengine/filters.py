"""The few image operations DASH needs, in NumPy, so that it depends on no image library.

DASH used OpenCV for these before. Its results change between versions, and its pip packages overwrite each other."""
from __future__ import annotations

import numpy as np


def blur(img, k):
    """img (float32) filtered with the 1D kernel k along x, then along y. Borders are repeated."""
    r = len(k) // 2
    for axis in (1, 0):
        img = np.moveaxis(img, axis, 0)  # filter along the first axis
        p, n = np.concatenate([np.repeat(img[:1], r, 0), img, np.repeat(img[-1:], r, 0)]), len(img)
        out = k[r] * p[r:r + n]
        for i in range(r):  # the kernels here are symmetric
            out += k[i] * (p[i:i + n] + p[2 * r - i:2 * r - i + n])
        img = np.moveaxis(out, 0, axis)
    return np.ascontiguousarray(img)


def neighbour_max(v, centre=True):
    """Largest value in the 3 x 3 neighbourhood, with or without the pixel itself. Pixels outside the image do not count."""
    p = np.pad(v, 1, constant_values=-np.inf)
    h, w = v.shape
    out = v.copy() if centre else np.full_like(v, -np.inf)
    for y in range(3):
        for x in range(3):
            if (y, x) != (1, 1):
                np.maximum(out, p[y:y + h, x:x + w], out=out)
    return out
