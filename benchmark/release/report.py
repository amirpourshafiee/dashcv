"""Prints the tables of benchmark/README from the recorded scores: python benchmark/release/report.py"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def auc(errors, t=5.0):
    e = np.sort(np.asarray(errors, float))
    r = np.arange(1, len(e) + 1) / len(e)
    k = np.searchsorted(e, t)
    x, y = np.r_[0, e[:k], t], np.r_[0, r[:k], r[k - 1] if k else 0]
    return 100 * float(((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2).sum() / t)


def load(name):
    f = HERE / f"{name}.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def main():
    rows = load("unseen")
    for which in ("HardMatch", "WxBS", "TUM"):
        print(which)
        for s in dict.fromkeys(q["setting"] for q in rows):
            X = [q for q in rows if q["setting"] == s and q["set"] == which]
            if not X:
                continue
            if which == "TUM":  # the best of the four inlier limits, as every method in that test got
                E = np.array([q["errors"] for q in X])
                v = max(auc(E[:, i]) for i in range(E.shape[1]))
            else:
                v = 100 * np.mean([q["score"] for q in X])
            print(f"  {s:12} {v:5.1f}   {len(X)} pairs, {np.median([q['seconds'] for q in X]):.3f} s")
    rows = load("eth3d")
    if rows:
        print("ETH3D")
        for s in dict.fromkeys(q["setting"] for q in rows):
            X = [q for q in rows if q["setting"] == s]
            E = np.array([q["errors"] for q in X])  # pairs x 3 match orders x (0.5 px, 1 px)
            v = [np.mean([auc(E[:, o, t]) for o in range(3)]) for t in (0, 1)]
            print(f"  {s:12} {v[0]:5.1f} at 0.5 px, {v[1]:5.1f} at 1 px   {len(X)} pairs, {np.median([q['seconds'] for q in X]):.3f} s")


if __name__ == "__main__":
    main()
