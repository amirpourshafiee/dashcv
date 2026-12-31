"""Hands over fewer matches: those that tie the most photos together.

DASH finds many more matches than mapping needs, and mapping takes longer with every one. A place that five photos see holds the photos together better than five
places seen by two each. So matches are joined into tracks (the same place in several photos), and each photo keeps its points on the longest tracks, spread over the picture.
"""
import numpy as np

CELLS = 8  # the longer side of a photo is cut into this many cells
LEAST = 60  # matches that a pair keeps, if it has them


def labels(n, a, b):
    """The smallest number of each connected group of 0..n-1, where a[i] and b[i] are connected."""
    root = np.arange(n)
    while True:
        x, y = root[a], root[b]
        low = np.minimum(x, y)
        new = root.copy()
        np.minimum.at(new, x, low)
        np.minimum.at(new, y, low)
        while True:
            jump = new[new]
            if (jump == new).all():
                break
            new = jump
        if (new == root).all():
            return root
        root = new


def thin(points, matches, shapes, per_photo):
    """points: {photo: n x 2}. matches: {pair of photos: m x 2 keypoint numbers}. shapes: {photo: (height, width)}. -> matches, fewer.

    A photo gets about per_photo points of its own choice, and those that other photos chose for it."""
    names = sorted(points)
    start = dict(zip(names, np.cumsum([0] + [len(points[n]) for n in names])))
    total = sum(len(points[n]) for n in names)
    if not matches or not total:
        return dict(matches)
    ends = {p: (m[:, 0].astype(np.int64) + start[p[0]], m[:, 1].astype(np.int64) + start[p[1]]) for p, m in matches.items()}
    track = labels(total, np.concatenate([e[0] for e in ends.values()]), np.concatenate([e[1] for e in ends.values()]))
    photo = np.repeat(np.arange(len(names)), [len(points[n]) for n in names])
    size = np.bincount(track, minlength=total)
    # a track with two points in one photo holds a wrong match somewhere: it counts for less
    key = np.unique(track.astype(np.int64) * len(names) + photo)
    photos_in = np.bincount(key // len(names), minlength=total)
    worth = np.where(size == photos_in, photos_in, np.minimum(photos_in, 2) - 0.5)
    keep = np.zeros(total, bool)  # by track
    for n in names:
        i = np.arange(start[n], start[n] + len(points[n]))
        i = i[size[track[i]] > 1]
        if not len(i):
            continue
        cell = max(shapes[n]) / CELLS
        c = (points[n][i - start[n]] // cell).astype(np.int64)
        c = c[:, 1] * 1000 + c[:, 0]
        order = np.lexsort((i, -worth[track[i]], c))  # within each cell the longest tracks first
        first = np.r_[True, np.diff(c[order]) != 0]
        place = np.arange(len(order)) - np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
        chosen = order[np.lexsort((-worth[track[i[order]]], place))[:per_photo]]  # then one from each cell in turn
        keep[track[i[chosen]]] = True
    for a, _ in ends.values():  # a pair with few long tracks still keeps some matches
        t = track[a]
        lack = min(LEAST, len(t)) - int(keep[t].sum())
        if lack > 0:
            rest = t[~keep[t]]
            keep[rest[np.argsort(-worth[rest], kind="stable")[:lack]]] = True
    return {p: matches[p][keep[track[a]]] for p, (a, _) in ends.items()}
