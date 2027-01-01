"""Needs photos and a COLMAP model of them whose camera poses are trusted. Settings are judged by relative camera pose, as in DASH's own benchmarks."""
import dataclasses
import itertools
import pathlib
import time

import numpy as np
import pycolmap

import dashcv
from dash_colmap.core import read_gray, to_colmap

DEFAULT = dict(max_keypoints=8192, threshold=0.004, saddles=0, consistent=1, ratio=0.8, fast=0, grow=0)
STEPS = [("max_keypoints", [4096, 16384]), ("threshold", [0.002, 0.008]), ("saddles", [1]), ("consistent", [0]), ("fast", [1]), ("grow", [1])]  # tried in this order
FEWEST = 20  # pairs in each half: fewer cannot show anything


@dataclasses.dataclass
class Pair:
    a: str
    b: str
    R: np.ndarray  # second camera from first
    t: np.ndarray


def load_reference(folder):
    r = pycolmap.Reconstruction(folder)
    if r.num_reg_images() < 4:
        raise ValueError(f"{folder}: the reference model has {r.num_reg_images()} photos; it needs at least 4")
    return r


def choose_pairs(ref, most=200, low=0.1, high=0.7, seed=0):
    """Two lists of pairs that share no photo: one to tune on, one to check on. The photos are split at the middle of their name order, so that
    for a flight or a video the two halves show different places. Pairs share between `low` and `high` of their 3D points: neither trivial nor hopeless."""
    im = sorted((i for i in ref.images.values() if i.has_pose), key=lambda i: i.name)
    seen = {i.name: {p.point3D_id for p in i.points2D if p.has_point3D()} for i in im}
    rng, out = np.random.default_rng(seed), []
    for half in (im[: len(im) // 2], im[len(im) // 2 :]):
        ps = []
        for a, b in itertools.combinations(half, 2):
            few = min(len(seen[a.name]), len(seen[b.name]))
            if few >= 20 and low <= len(seen[a.name] & seen[b.name]) / few <= high:
                rel = b.cam_from_world() * a.cam_from_world().inverse()
                if np.linalg.norm(rel.translation) > 0:
                    ps.append(Pair(a.name, b.name, rel.rotation.matrix(), np.asarray(rel.translation)))
        rng.shuffle(ps)
        out.append(ps[:most])
    return out


def pose_error(R, t, pair):
    """Degrees: the larger of the rotation error and the error of the direction of movement. The sign of the direction counts."""
    ang = lambda c: float(np.degrees(np.arccos(np.clip(c, -1, 1))))
    n = np.linalg.norm(t) * np.linalg.norm(pair.t)
    return max(ang((np.trace(R.T @ pair.R) - 1) / 2), ang(t @ pair.t / n) if n > 0 else 180.0)


def auc(errors, limit=5.0):
    """Area under the curve of the share of pairs with a smaller error, up to `limit` degrees, 0 to 100."""
    return float(100 * np.mean(np.maximum(0, 1 - np.asarray(errors) / limit))) if len(errors) else 0.0


def score(images, ref, pairs, config, max_size=1600, max_error=1.0, threads=0, cache=None):
    """-> (pose error of every pair, median milliseconds of matching per pair)"""
    m, cache = dashcv.Matcher(threads=threads, **config), {} if cache is None else cache
    cam = {i.name: i.camera for i in ref.images.values()}
    get = lambda n: cache[n] if n in cache else cache.setdefault(n, read_gray(pathlib.Path(images) / n, max_size))
    err, ms = [], []
    opt = pycolmap.RANSACOptions()
    opt.max_error, opt.random_seed = max_error, 0
    for p in pairs:
        (x, sx), (y, sy) = get(p.a), get(p.b)
        t0 = time.perf_counter()
        _, _, k, info = m.match(x, y)
        ms.append(1000 * (time.perf_counter() - t0))
        r = pycolmap.estimate_essential_matrix(to_colmap(info["points"][0], sx).astype(float), to_colmap(info["points"][1], sy).astype(float), cam[p.a], cam[p.b], opt) if len(k) >= 8 else None
        q = r and r["cam2_from_cam1"]
        err.append(pose_error(q.rotation.matrix(), np.asarray(q.translation), p) if q else 180.0)
    return np.array(err), float(np.median(ms))


def difference(new, old, n=2000, seed=0):
    """AUC@5 of new less old on the same pairs, with a 95% interval from resampling pairs."""
    gain = 100 * (np.maximum(0, 1 - np.asarray(new) / 5) - np.maximum(0, 1 - np.asarray(old) / 5))
    means = gain[np.random.default_rng(seed).integers(0, len(gain), (n, len(gain)))].mean(1)
    return float(gain.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def tune(images, reference, most=200, max_ms=None, max_size=1600, threads=0, say=print):
    """Changes one setting at a time and keeps what helps on the first half, then compares the result with the defaults once on the second half."""
    ref = reference if isinstance(reference, pycolmap.Reconstruction) else load_reference(reference)
    first, second = choose_pairs(ref, most)
    if min(len(first), len(second)) < FEWEST:
        raise ValueError(f"only {len(first)} and {len(second)} usable pairs in the two halves; each needs {FEWEST}. Add photos.")
    cache, tried = {}, []

    def trial(c):
        e, ms = score(images, ref, first, c, max_size, threads=threads, cache=cache)
        tried.append(dict(config=c, auc5=auc(e), ms=ms))
        say(f"AUC@5 {auc(e):5.1f}  {ms:6.0f} ms  " + (", ".join(f"{k}={v}" for k, v in c.items() if v != DEFAULT[k]) or "defaults"))
        return tried[-1]

    ok = lambda t: max_ms is None or t["ms"] <= max_ms
    best = trial(dict(DEFAULT))
    for name, values in STEPS:
        for v in values:
            t = trial({**best["config"], name: v})
            if (ok(t), t["auc5"] if ok(t) else -t["ms"]) > (ok(best), best["auc5"] if ok(best) else -best["ms"]):  # in time first, then more accurate; if nothing is in time, the fastest
                best = t
    old, old_ms = score(images, ref, second, DEFAULT, max_size, threads=threads, cache=cache)
    new, new_ms = (old, old_ms) if best["config"] == DEFAULT else score(images, ref, second, best["config"], max_size, threads=threads, cache=cache)
    d, lo, hi = difference(new, old)
    in_time = lambda ms: max_ms is None or ms <= max_ms
    if best["config"] == DEFAULT:
        verdict, use = "The defaults were best.", DEFAULT
    elif not in_time(old_ms) and in_time(new_ms):
        verdict, use = "The new settings meet the time limit, which the defaults miss. The accuracy difference is the price or bonus.", best["config"]
    elif lo > 0:
        verdict, use = "The new settings are better on photos they were not tuned on.", best["config"]
    else:
        verdict, use = "The gain did not hold up on photos the settings were not tuned on (the interval includes zero or less). Keep the defaults.", DEFAULT
    if not in_time(old_ms if use is DEFAULT else new_ms):
        verdict += f" The time limit of {max_ms:g} ms is not met."
    return dict(recommended=dict(use), verdict=verdict, tuned=best["config"], pairs=dict(tune=len(first), check=len(second)), tried=tried,
                check=dict(default=dict(auc5=auc(old), ms=old_ms), tuned=dict(auc5=auc(new), ms=new_ms), difference=d, interval=[lo, hi]), library=dashcv.build_info())


def report(r):
    c = r["check"]
    rows = "\n".join(f"| {', '.join(f'{k}={v}' for k, v in t['config'].items() if v != DEFAULT[k]) or 'defaults'} | {t['auc5']:.1f} | {t['ms']:.0f} |" for t in r["tried"])
    return f"""# DASH tuning report

**{r['verdict']}**

Settings to use: `{r['recommended']}`

AUC@5 is the area under the curve of relative camera pose error up to 5 degrees, 0 to 100, higher is better. Times are matching only, median per pair.

## Check, on {r['pairs']['check']} pairs that played no part in tuning

| settings | AUC@5 | ms |
|---|---|---|
| defaults | {c['default']['auc5']:.1f} | {c['default']['ms']:.0f} |
| tuned | {c['tuned']['auc5']:.1f} | {c['tuned']['ms']:.0f} |

Difference {c['difference']:+.1f}, 95% interval {c['interval'][0]:+.1f} to {c['interval'][1]:+.1f}. Pairs share photos with each other, so the true interval is somewhat wider.

## Tuning, on {r['pairs']['tune']} other pairs

| settings | AUC@5 | ms |
|---|---|---|
{rows}

Library: {r['library']}
"""
