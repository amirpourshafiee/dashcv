"""Matching among keypoints of equal kind (dark blob, bright blob, saddle). It needs NumPy only."""

from __future__ import annotations

import numpy as np

from .native import core, threads


def match_kinds(a, b, ratio, kind_a=None, kind_b=None, norm2=0.0, n_threads=None):
    """Mutual matches restricted to keypoints of equal kind. norm2 > 0 says every descriptor has that squared norm.
    Returns (indices in a, indices in b, distance ratios)."""
    if core is None:
        return match_kinds_py(a, b, ratio, kind_a, kind_b, norm2)
    return core.match_ratio(a, b, ratio, True, kind_a, kind_b, norm2, n_threads or threads())


def distances_py(x, y, norm2=0.0):
    """Squared distances between the rows of x and of y."""
    na, nb = (norm2, norm2) if norm2 > 0 else ((x * x).sum(1)[:, None], (y * y).sum(1)[None])
    return np.maximum(na + nb - 2 * (x @ y.T), 0)


def match_kinds_py(a, b, ratio, kind_a=None, kind_b=None, norm2=0.0):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ka, kb = (np.zeros(len(a), int), np.zeros(len(b), int)) if kind_a is None or kind_b is None else (np.asarray(kind_a), np.asarray(kind_b))
    I, J, R = [], [], []
    for g in np.unique(ka):
        p, q = np.nonzero(ka == g)[0], np.nonzero(kb == g)[0]
        if len(p) == 0 or len(q) < 2:
            continue
        d = distances_py(a[p], b[q], norm2)
        j = d.argmin(1)
        two = np.sqrt(np.partition(d, 1, axis=1)[:, :2])
        ok = (d.argmin(0)[j] == np.arange(len(p))) & (two[:, 0] < ratio * two[:, 1])
        I.append(p[ok])
        J.append(q[j[ok]])
        R.append(two[ok, 0] / two[ok, 1])
    if not I:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32)
    I, J, R = map(np.concatenate, (I, J, R))
    o = np.argsort(I)
    return I[o], J[o], R[o].astype(np.float32)
