"""python arm.py DATA NEW OLD     Speed on an ARM processor, on the 20 pairs of the iPhone app: two checkouts of this repository, each with build/native made there. Runs them in turn, pair by pair.
python arm.py DATA CHECKOUT loop     Something for a profiler to look at."""
import json, os, pathlib, subprocess, sys, time, numpy as np
EMBEDDED = dict(grow=1, fast=1, adaptive=1, votes=1024)
MODES = {"one look": {}, "one look, fast": dict(fast=1), "embedded": EMBEDDED, "embedded, known rotation": EMBEDDED}
def serve(root):  # one process per checkout; answers each line "threads mode pair" with milliseconds
    sys.path.insert(0, root + "/python"); import dashcv; from PIL import Image; D = pathlib.Path(sys.argv[1]); P = json.load(open(D / "pairs.json"))
    I = [[np.array(Image.open(D / (p[k] + ".png")).convert("L")) for k in "ab"] for p in P]; M = {}; print(len(I), dashcv.build_info(), flush=True)
    for l in sys.stdin:
        n, m, i = l.strip().split("|"); key = n, m
        if key not in M: M[key] = dashcv.Matcher(threads=int(n), **MODES[m]); M[key].match(*I[0])
        t = time.time(); k = len(M[key].match(*I[int(i)], rotation=0.0 if "known" in m else None)[3]["points"][0]); print(1000 * (time.time() - t), k, flush=True)
if len(sys.argv) == 4 and sys.argv[3] == "loop":  # the embedded mode alone for a while, for a profiler
    sys.path.insert(0, sys.argv[2] + "/python"); import dashcv; from PIL import Image; D = pathlib.Path(sys.argv[1]); I = [[np.array(Image.open(D / (p[k] + ".png")).convert("L")) for k in "ab"] for p in json.load(open(D / "pairs.json"))]; m = dashcv.Matcher(threads=1, **MODES["embedded"])
    for _ in range(3): [m.match(*i) for i in I]
    sys.exit()
if len(sys.argv) == 3: serve(sys.argv[2]); sys.exit()
W = {k: subprocess.Popen([sys.executable, __file__, sys.argv[1], r], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for k, r in dict(new=sys.argv[2], old=sys.argv[3]).items()}
N = [w.stdout.readline().split(" ", 1) for w in W.values()]; print(N[0][1].strip(), "|", os.cpu_count(), "cores"); T = {}
for i in range(int(N[0][0])):
    for n in (1, 2):
        for _ in range(3):
            for m in MODES:
                for k, w in W.items():
                    print(f"{n}|{m}|{i}", file=w.stdin, flush=True); T.setdefault((n, m, k), {}).setdefault(i, []).append(float(w.stdout.readline().split()[0]))
for k, v in T.items(): b = [min(x) for x in v.values()]; print(f"{k[0]} threads, {k[1]:24} {k[2]}: middle {np.median(b):7.1f} ms, mean {np.mean(b):7.1f}")
