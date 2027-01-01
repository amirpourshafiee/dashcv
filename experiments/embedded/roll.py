"""EMBEDDED=folder python roll.py     Two questions of 2026-12-30, on the 273 pairs of README.md (already seen): what does giving DASH the cameras' true turn do to accuracy and time, and how accurate is ORB with 1000 points?
The turn about the viewing direction is the best that a motion sensor could tell. It is not always how far the picture of an object is turned, when the camera also moved around it."""
import importlib.util, json, pathlib, sys, time, numpy as np, cv2, dashcv
sys.path = [d for d in sys.path if pathlib.Path(d or ".").resolve() != pathlib.Path(__file__).resolve().parent]  # score.py looks for the one in ../phone2
spec = importlib.util.spec_from_file_location("embedded_score", pathlib.Path(__file__).with_name("score.py")); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
S = M.S; OUT = M.HERE / "results/roll.json"; E = dict(grow=1, fast=1, adaptive=1, votes=1024); m = dashcv.Matcher(threads=2, **E); gray = lambda i: cv2.cvtColor(i, cv2.COLOR_BGR2GRAY); real = cv2.ORB_create
def turn(p): R = np.array(p["R"]); return float(np.arctan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1]))
cv2.ORB_create = lambda n, **k: real(1000, **k); orb = M.matcher("ORB"); cv2.ORB_create = real
F = {"embedded": lambda a, b, p: m.match(gray(a), gray(b))[3]["points"], "embedded, turn given": lambda a, b, p: m.match(gray(a), gray(b), rotation=turn(p))[3]["points"], "embedded, 0 given": lambda a, b, p: m.match(gray(a), gray(b), rotation=0.)[3]["points"], "ORB 1000": lambda a, b, p: orb(a, b)}
R = {k: [] for k in F}
for i, p in enumerate(S.P):
    I = [cv2.imread(str(S.U / "data" / p[k])) for k in "ab"]
    for k, f in F.items():
        T = []
        for _ in range(3 if i == 0 else 2): t = time.time(); x, y = f(*I, p); T.append(1000 * (time.time() - t))
        R[k].append(dict(ms=round(min(T), 2), matches=len(x), errors=S.errors(p, x, y)))
json.dump(R, open(OUT, "w")); g = np.random.default_rng(0)
for s in M.SETS:
    ids = [i for i, p in enumerate(S.P) if p["set"] == s]; base = np.array([R["embedded"][i]["errors"] for i in ids]); big = np.array([abs(np.degrees(turn(S.P[i]))) for i in ids]); print(s, f"middle turn {np.median(big):.0f} degrees"); groups = {}
    for n, i in enumerate(ids): groups.setdefault(S.P[i]["group"] if s == "phone" else i, []).append(n)
    U = list(groups.values()); draws = [np.concatenate([U[j] for j in g.integers(len(U), size=len(U))]) for _ in range(2000)]
    for k in F: e = np.array([R[k][i]["errors"] for i in ids]); d = [S.best(e[q]) - S.best(base[q]) for q in draws]; print(f"  {k:22} AUC@5 {S.best(e):5.1f}  minus embedded {S.best(e) - S.best(base):+5.1f} [{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]  mean {np.mean([R[k][i]['ms'] for i in ids]):5.1f} ms, matches {np.mean([R[k][i]['matches'] for i in ids]):.0f}")
print("mean over all pairs", {k: round(float(np.mean([r["ms"] for r in v])), 1) for k, v in R.items()})
