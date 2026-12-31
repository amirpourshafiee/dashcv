"""Turns what `views` and `grow` find in single pairs of photos into keypoints that all pairs share, which is what COLMAP needs.

1. join: a point that is not a keypoint becomes the keypoint it lies on, if there is one within SNAP pixels, else a new one shared by all pairs that find
   a point there.
2. adjust: growing measures, for each match, where exactly the second photo shows what the first photo's keypoint shows. Every pair measures against its
   own keypoint, so the answers for one keypoint differ. The best single position for each keypoint follows from all of them together by least squares,
   as in Dusmanu et al., "Multi-view optimization of local feature geometry" (ECCV 2020), here with one local affine map per match.
"""
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

SNAP = 1.0  # pixels of the photo as matched
NEIGHBOURS = 10  # matches that define the local map around a match
DETECTED, MEASURED = 0.5, 0.1  # typical error in pixels of a detected keypoint, and of a position measured by growing
FURTHEST = 2.0  # pixels a keypoint may move


def join(keypoints, pairs, matches):
    """keypoints: {photo: n x 2}. matches: {(photo a, photo b): (m x 2 numbers with -1, points a, points b)}.

    -> keypoints with the new ones appended, and per pair (numbers a, numbers b, wanted a, wanted b): the places at which the pair sees the two points."""
    out, extra = {}, {p: [np.zeros((0, 2))] for p in keypoints}
    trees = {p: cKDTree(k) if len(k) else None for p, k in keypoints.items()}
    waiting = {p: [] for p in keypoints}
    for pair in pairs:
        n, xa, xb = matches[pair]
        num = [n[:, 0].astype(np.int64).copy(), n[:, 1].astype(np.int64).copy()]
        for s, x in enumerate((xa, xb)):
            free = np.nonzero(num[s] < 0)[0]
            if len(free) and trees[pair[s]] is not None:
                d, i = trees[pair[s]].query(x[free], distance_upper_bound=SNAP)
                hit = np.isfinite(d)
                num[s][free[hit]] = i[hit]
                free = free[~hit]
            if len(free):
                waiting[pair[s]].append((pair, s, free, x[free]))
        out[pair] = [num[0], num[1], np.asarray(xa, float), np.asarray(xb, float)]
    for p, w in waiting.items():
        if not w:
            continue
        x = np.concatenate([v[3] for v in w])
        near = cKDTree(x).query_pairs(SNAP / 2, output_type="ndarray")
        order = np.arange(len(x))
        owner = order.copy()
        lower = np.full(len(x), len(x))
        np.minimum.at(lower, near[:, 1], near[:, 0])  # the first point found near a place stands for it
        first = lower == len(x)
        has = ~first & first[np.minimum(lower, len(x) - 1)]
        owner[has] = lower[has]
        ids, at = np.unique(owner, return_inverse=True)
        extra[p].append(x[ids])
        at, k = at + len(keypoints[p]), 0
        for pair, s, free, _ in w:
            out[pair][s][free] = at[k : k + len(free)]
            k += len(free)
    # One pair can now name the same two keypoints twice, or give one keypoint two partners. The first match, which is the surest kind, stays.
    for pair, (a, b, xa, xb) in out.items():
        keep = np.zeros(len(a), bool)
        i = np.unique(a, return_index=True)[1]
        keep[i] = True
        j = np.nonzero(keep)[0]
        keep = np.zeros(len(a), bool)
        keep[j[np.unique(b[j], return_index=True)[1]]] = True
        out[pair] = [v[keep] for v in (a, b, xa, xb)]
    return {p: np.concatenate([np.asarray(k, float), *extra[p]]) for p, k in keypoints.items()}, out


def local_maps(xa, xb):
    """The affine map from photo a to photo b around every match, from its nearest matches. m x 2 x 2; the least trustworthy ones become NaN."""
    m, k = len(xa), min(NEIGHBOURS, len(xa))
    if k < 6:
        return np.full((m, 2, 2), np.nan)
    i = cKDTree(xa).query(xa, k=k)[1]
    P, Q = xa[i] - xa[i].mean(1, keepdims=True), xb[i] - xb[i].mean(1, keepdims=True)
    S = np.einsum("nki,nkj->nij", P, P)
    det = np.linalg.det(S)
    ok = det > 1e-3 * (np.trace(S, axis1=1, axis2=2) / 2) ** 2  # neighbours on a line say nothing about the other direction
    A = np.full((m, 2, 2), np.nan)
    A[ok] = np.einsum("nki,nkj->nij", Q[ok], P[ok]) @ np.linalg.inv(S[ok])
    left = np.linalg.norm(Q - np.einsum("nij,nkj->nki", A, P), axis=2)
    with np.errstate(invalid="ignore"):
        A[~((np.median(left, 1) < 2) & (np.abs(np.linalg.det(A) - 1) < 3) & (np.linalg.det(A) > 0.05))] = np.nan
    return A


def adjust(keypoints, joined, rounds=4):
    """The best single position of every keypoint. joined: only matches that passed geometric verification. -> ({photo: n x 2}, statistics)"""
    names = sorted(keypoints)
    start = dict(zip(names, np.cumsum([0, *(len(keypoints[p]) for p in names)])))
    n = sum(len(k) for k in keypoints.values())
    I, J, M, D = [], [], [], []
    for (p, q), (a, b, xa, xb) in joined.items():
        if len(a) < 6:
            continue
        ka, kb = keypoints[p][a], keypoints[q][b]
        A = local_maps(ka, kb)
        moved = (np.abs(xb - kb).max(1) > 0) | (np.abs(xa - ka).max(1) > 0)  # unmoved: growing had no confidence in this one
        ok = moved & np.isfinite(A[:, 0, 0])
        I.append(start[p] + a[ok]), J.append(start[q] + b[ok]), M.append(A[ok])
        # what p shows at xa, q shows at xb: (e_b - (xb - kb)) = A (e_a - (xa - ka))
        D.append((xb - kb)[ok] - np.einsum("nij,nj->ni", A[ok], (xa - ka)[ok]))
    if not I or not sum(map(len, I)):
        return keypoints, dict(measurements=0, moved=0.0)
    I, J, M, D = map(np.concatenate, (I, J, M, D))
    m, r = len(I), np.arange(len(I))
    row = np.concatenate([2 * r, 2 * r, 2 * r + 1, 2 * r + 1, 2 * r, 2 * r + 1])
    col = np.concatenate([2 * I, 2 * I + 1, 2 * I, 2 * I + 1, 2 * J, 2 * J + 1])
    G = csr_matrix((np.concatenate([-M[:, 0, 0], -M[:, 0, 1], -M[:, 1, 0], -M[:, 1, 1], np.ones(m), np.ones(m)]), (row, col)), (2 * m, 2 * n))
    prior, w, e = (MEASURED / DETECTED) ** 2, np.ones(m), np.zeros(2 * n)
    for _ in range(rounds):  # a measurement that disagrees with the others counts less each round
        W = np.repeat(w, 2)
        H = G.T @ diags(W) @ G + prior * diags(np.ones(2 * n))
        e = cg(H, G.T @ (W * D.ravel()), x0=e, rtol=1e-4, maxiter=200, M=diags(1 / H.diagonal()))[0]
        left = np.linalg.norm((G @ e - D.ravel()).reshape(-1, 2), axis=1)
        w = 1 / np.maximum(1, left / (2 * MEASURED)) ** 2
    e = e.reshape(-1, 2)
    e[np.linalg.norm(e, axis=1) > FURTHEST] = 0  # too far to be the same point
    used = np.zeros(n, bool)
    used[I], used[J] = True, True
    return {p: keypoints[p] + e[start[p] : start[p] + len(keypoints[p])] for p in names}, dict(measurements=m, moved=float(np.median(np.linalg.norm(e[used], axis=1))), left=float(np.median(left)))
