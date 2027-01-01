"""Test photos: a texture, and the same seen at a slant, with the exact map between them."""
import cv2
import numpy as np


def texture(h=420, w=560, seed=0):
    r = np.random.default_rng(seed)
    g = sum(cv2.resize(r.normal(size=(h // s, w // s)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * a for s, a in ((3, 0.6), (6, 1), (14, 1.3), (30, 1.5)))
    return np.clip(128 + 30 * g, 0, 255).astype(np.uint8)


def turn(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def axis_squeeze(theta, ratio):
    q = turn(theta)
    return q @ np.diag([1, 1 / ratio]) @ q.T


def tilted(img, theta, ratio, rotate=0.0):
    """img squeezed by `ratio` along the direction theta + 90 degrees, then turned. Returns the photo and the 2x3 map from img to it."""
    B, (h, w) = turn(rotate) @ axis_squeeze(theta, ratio), img.shape
    c = np.array([[0, 0], [w, 0], [w, h], [0, h]]) @ B.T
    M = np.c_[B, -c.min(0)]
    soft = cv2.GaussianBlur(img, (0, 0), 0.6 * np.sqrt(ratio**2 - 1)) if ratio > 1 else img  # against aliasing
    return cv2.warpAffine(soft, M, tuple(int(np.ceil(v)) for v in np.ptp(c, 0)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), M


def correct(x, y, M, tol=3.0):
    return np.linalg.norm(x @ M[:, :2].T + M[:, 2] - y, axis=1) < tol


def planar_matches(A, n=300, seed=0, wrong=0.3):
    r = np.random.default_rng(seed)
    p = r.uniform(0, 600, (n, 2)).astype(np.float32)
    q = ((p - 300) @ A.T + 300 + r.normal(0, 0.3, (n, 2))).astype(np.float32)
    bad = r.random(n) < wrong
    q[bad] = r.uniform(0, 600, (bad.sum(), 2))
    ratio = np.where(bad, r.uniform(0.7, 1, n), r.uniform(0.3, 0.9, n)).astype(np.float32)
    return dict(k0=p, k1=q, nn=np.arange(n, dtype=np.int32), ratio=ratio, mutual=np.ones(n, bool), size0=(600, 600), size1=(600, 600))
