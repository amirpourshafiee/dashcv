"""DASHSDK_LIBRARY=libdashsdk.dylib python mac_check.py DATA     On a Mac: DASH on the graphics chip next to the processor, on the app's photos. Writes mac.json with times and matches."""
import json, os, sys, time, pathlib, numpy as np
from PIL import Image
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "python")); import dashcv
D = pathlib.Path(sys.argv[1]); P = json.load(open(D / "pairs.json")); print(dashcv.build_info()); out = {}
def gray(n): p = np.asarray(Image.open(D / (n + ".png")).convert("RGB")).astype(int); return ((4899 * p[..., 0] + 9617 * p[..., 1] + 1868 * p[..., 2] + 8192) >> 14).astype(np.uint8)
I = [(gray(p["a"]), gray(p["b"])) for p in P]; MODES = {"one look": {}, "embedded": dict(fast=1, grow=1, adaptive=1, votes=1024), "everything on": dict(grow=1, saddles=1, max_keypoints=16384)}
for name, c in MODES.items():
    if os.environ.get("ONLY", name) != name: continue
    for chip in map(int, os.environ.get("CHIP", "01")):
        t = time.time(); m = dashcv.Matcher(gpu=chip, **c); opened = time.time() - t; m.match(*I[0]); T, X = [], []
        for i in I: t = time.time(); r = m.match(*i); T.append(1000 * (time.time() - t)); X.append(np.hstack([np.asarray(v, float).reshape(-1, 2) for v in r[3]["points"]]).tolist())
        out[f"{name}, {'chip' if chip else 'processor'}"] = dict(ms=T, points=X, open=opened); print(f"{name:14} {'chip' if chip else 'processor':10} {np.median(T):7.1f} ms   opened in {opened:.2f} s   matches {[len(x) for x in X]}")
if "ONLY" not in os.environ: json.dump(out, open("mac.json", "w"))
