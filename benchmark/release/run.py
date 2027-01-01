"""Scores the installed `dashcv` package on public benchmarks.

    python benchmark/release/run.py unseen DATA             DATA holds data/{hardmatch,W*BS,tum}; pairs: experiments/unseen/results/pairs.json
    python benchmark/release/run.py eth3d  ROOT             ROOT holds pairs_calibrated.txt and images/ (see engine/src/ssbench/eth3d.py)

Appends one line per pair and setting to benchmark/release/*.jsonl and can be stopped and started again.
"""
import json
import os
import pathlib
import sys
import time

import cv2
import numpy as np

import dashcv

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SETTINGS = {
    "default": {},
    "16384": dict(max_keypoints=16384),
    "everything": dict(max_keypoints=16384, saddles=1, grow=1),
    "embedded": dict(preset="embedded"),
}


def done(path):
    return {(q["setting"], q["pair"]) for q in map(json.loads, open(path))} if path.exists() else set()


def pairs_of_unseen(data):
    os.environ["UNSEEN"] = str(data)
    sys.path.insert(0, str(ROOT / "experiments/unseen"))
    import bench  # the scoring that every other method in that test went through

    for i, p in enumerate(json.load(open(ROOT / "experiments/unseen/results/pairs.json"))):
        # bench.score takes points with the centre of the first pixel at 0.5
        yield f"{p['set']}:{i}", data / p["a"], data / p["b"], lambda x, y, p=p: dict(set=p["set"], **bench.score(p, x + 0.5, y + 0.5))


def pairs_of_eth3d(root):
    sys.path.insert(0, str(ROOT / "engine/src"))
    from ssbench.bench_xfeat import poselib_error

    for i, line in enumerate((root / "pairs_calibrated.txt").read_text().splitlines()):
        a, b, *v = line.split()
        v = np.array(v, float)
        K0, K1, T = v[:9].reshape(3, 3), v[9:18].reshape(3, 3), v[18:].reshape(4, 4)

        def score(x, y, i=i, K0=K0, K1=K1, T=T):
            errors = []
            for seed in range(3):  # the estimator depends on the order of the matches: three orders
                o = np.random.default_rng(seed * 100003 + i).permutation(len(x))
                errors.append([round(float(poselib_error(T, x[o], y[o], K0, K1, th, (1000, 10000))), 4) for th in (0.5, 1.0)])
            return dict(set="ETH3D", errors=errors)

        yield f"{a} {b}", root / "images" / a, root / "images" / b, score


def main():
    what, folder, *only = sys.argv[1:]
    out = HERE / f"{what}.jsonl"
    seen = done(out)
    matchers = {n: dashcv.Matcher(**k) for n, k in SETTINGS.items() if not only or n in only}
    pairs = pairs_of_unseen if what == "unseen" else pairs_of_eth3d
    for pair, a, b, score in pairs(pathlib.Path(folder)):
        x, y = cv2.imread(str(a), 0), cv2.imread(str(b), 0)
        for name, m in matchers.items():
            if (name, pair) in seen:
                continue
            t = time.perf_counter()
            p, q = m.match(x, y)[3]["points"]
            s = time.perf_counter() - t
            line = dict(setting=name, pair=pair, seconds=round(s, 4), matches=len(p), **score(np.asarray(p, float), np.asarray(q, float)))
            with open(out, "a") as f:
                f.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
