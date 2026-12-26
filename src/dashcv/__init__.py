"""DASH: a local feature without a neural network (det-Hessian detector, multi-support descriptor, partitioned matcher).

It runs on a CPU, in C++ or, where that is not built, in NumPy."""
import os

import numpy as np

from .native import core
from .native import threads as _threads
from . import pure
from .layout import LAYOUTS

__version__ = "0.2.0"
HERE = os.path.dirname(__file__)
DEFAULT_MODEL = os.path.join(HERE, "model.npz")
LAST = 1e-3  # response weight that ranks every saddle point behind every blob


def _module(backend):
    """The implementation behind a backend name: each has Extractor and match_pair."""
    if backend == "native" and core is None:
        raise ImportError("the C++ extension is not built; run scripts/build_native.sh, or reinstall with pip")
    if backend not in ("native", "python"):
        raise ValueError(f"backend must be native or python, not {backend!r}")
    return core if backend == "native" else pure


class DASH:
    """detect_and_compute(gray uint8) -> (keypoints [n x 5: x, y, sigma, angle, response], kind [n], int8 descriptors)."""

    def __init__(self, max_keypoints=0, model=DEFAULT_MODEL, backend=None, **kw):
        """max_keypoints=0 keeps everything above the threshold.
        backend: "native" (C++), "python", or None for C++ when it is built, else Python.
        Other keywords set fields of Params (native/dash.hpp)."""
        self.backend = backend or ("python" if core is None else "native")
        self.e = _module(self.backend).Extractor()
        p = self.e.params
        p.max_keypoints = max_keypoints
        if model is not None and not isinstance(model, dict):
            model = dict(np.load(model))
        if model:
            for k, v in model.items():
                if k.startswith("p_"):
                    setattr(p, k[2:], type(getattr(p, k[2:]))(v))
            self.e.set_model([float(s) for s in model["support"]], model["pool"], int(model["cart"]), float(model["mag_power"]), model.get("mean"), model.get("proj"))
        for k, v in kw.items():
            if not hasattr(p, k):
                raise TypeError(f"unknown setting {k!r}")
            setattr(p, k, v)

    def detect_and_compute(self, img):
        return self.e.detect_and_compute(np.ascontiguousarray(img))

    def detect(self, img):
        return self.e.detect(np.ascontiguousarray(img))

    def describe(self, k, t):
        return self.e.describe(k, t)

    def timing(self):
        return self.e.timing()


def match(d1, d2, kind1=None, kind2=None, ratio=0.9, norm2=512.0**2, threads=1):
    """Mutual nearest neighbours with Lowe's ratio test, for vectors of one shared norm. Returns (m x 2 indices, m ratios)."""
    from .kinds import match_kinds

    a, b, r = match_kinds(d1, d2, ratio, kind1, kind2, norm2, threads)
    return np.stack([a, b], 1), r


class DashPairMatcher:
    """Matches two photos directly. The rotation between them is found once per pair, so photos may be turned by any angle.

    angle=None finds it by voting: the strongest `votes` keypoints are matched with per-keypoint orientations, and the most common
    angle difference wins. angle=<radians> uses a known rotation (from gravity, say); angle=0 assumes upright photos.
    consistent=True keeps the matches that agree with their neighbours (AdaLAM, see adalam.py) instead of those that pass the ratio test.
    saddles=True fills the rest of max_keypoints with saddle points of the brightness where a photo has too few blobs. Where the blobs fill it, nothing changes.
    """

    def __init__(self, max_keypoints=8192, model=DEFAULT_MODEL, ratio=0.8, votes=2048, threshold=0.004, threads=None, backend=None, consistent=False, saddles=False):
        kw = dict(model=model, threshold=threshold, threads=threads or _threads(), backend=backend, **(dict(saddles=True, saddle_weight=LAST) if saddles else {}))
        self.a, self.b, self.ratio, self.votes, self.consistent = DASH(max_keypoints, **kw), DASH(max_keypoints, **kw), ratio, votes, consistent

    def match(self, img0, img1, angle=None):
        """gray uint8 images -> (matched points in img0, in img1, info)."""
        f = _module(self.a.backend).match_pair
        f0, f1, i, j, r, ang, share, _ = f(self.a.e, self.b.e, np.ascontiguousarray(img0), np.ascontiguousarray(img1), self.ratio, self.votes, angle, self.consistent)
        return f0[0][i, :2], f1[0][j, :2], dict(rotation_deg=float(np.degrees(ang)), vote_share=float(share), ratios=r, n_keypoints=(len(f0[0]), len(f1[0])))
