"""python stages.py DATA     Where the time goes on this processor: the engine's one look in fast mode, 20 pairs of the iPhone app, 2 threads."""
import json, pathlib, sys, time, numpy as np
from PIL import Image; from dashengine import native; from dashengine import DashPairMatcher
D = pathlib.Path(sys.argv[1]); P = json.load(open(D / "pairs.json")); I = [[np.array(Image.open(D / (p[k] + ".png")).convert("L")) for k in "ab"] for p in P]
m = DashPairMatcher(threads=2, consistent=True, fast=True); m.match(*I[0], angle=0.0); R = []
for g in I:
    best = None
    for _ in range(3):
        t = time.perf_counter(); m.match(*g, angle=0.0); t = 1000 * (time.perf_counter() - t); q = [m.a.timing(), m.b.timing()]; s = {k: q[0][k] + q[1][k] for k in q[0]}; s["all"] = t; best = s if best is None or t < best["all"] else best
    best["matching and the rest"] = best["all"] - sum(v for k, v in best.items() if k != "all"); R.append(best)
print({k: round(float(np.mean([r[k] for r in R])), 1) for k in R[0]}, "ms per pair,", native.core.match_kernels()[0], native.core.fast_kernels()[0])
