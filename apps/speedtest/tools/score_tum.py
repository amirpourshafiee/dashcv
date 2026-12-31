"""UNSEEN=folder python score_tum.py MODELS [RESULTS.json]     How accurate is each thing that the app times? On the 148 indoor pairs of experiments/unseen, by the same score.
With RESULTS.json, as the app writes it, scores the matches that the phone itself found, on the pairs that the app carries."""
import sys, os, json, time, pathlib, numpy as np, cv2
R = pathlib.Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R / "experiments/unseen"), str(R / "python")]; import bench as B
P = [p for p in json.load(open(B.RES / "pairs.json")) if p["set"] == "TUM"]
def show(name, rows, s):
    E = np.array(rows); a = [B.auc(E[:, i], 5) for i in range(4)]; i = int(np.argmax(a)); print(f"{name:34} {len(E):4} pairs   AUC@5 {a[i]:5.1f}   within 5 degrees {100 * (E[:, i] < 5).mean():3.0f}%   {1000 * np.mean(s):6.0f} ms", flush=True)
if len(sys.argv) > 2:
    for r in json.load(open(sys.argv[2]))["methods"]: show(r["name"], [B.score(P[k["pair"]], *np.array(k["points"], float).reshape(-1, 4)[:, [0, 1, 2, 3]].reshape(-1, 2, 2).transpose(1, 0, 2) + .5)["errors"] for k in r["pairs"]], [k["ms"] / 1000 for k in r["pairs"]])
    sys.exit()
import onnxruntime as o, dashcv; so = o.SessionOptions(); so.intra_op_num_threads = 2; S = {f: o.InferenceSession(f"{sys.argv[1]}/{f}.onnx", so, providers=["CPUExecutionProvider"]) for f in ("xfeat", "lighterglue", "nearest")}
def xfeat(n, how):
    def f(a, b):
        F = []
        for i in (a, b): k, d, s = S["xfeat"].run(None, dict(image=i.astype(np.float32).mean(2)[None, None])); g = s[:n] > 0; F.append((k[:n][g], d[:n][g]))
        (k, d), (l, e) = F; j = S[how].run(None, dict(pa=k, da=d, pb=l, db=e) if how != "nearest" else dict(da=d, db=e))[0]; return k[j >= 0], l[j[j >= 0]]
    return f
def dash(**c):
    m = dashcv.Matcher(threads=2, **c); g = lambda i: cv2.cvtColor(i, cv2.COLOR_BGR2GRAY); return lambda a, b: m.match(g(a), g(b))[3]["points"]
T = {"DASH, one look": dash(), "DASH, embedded": dash(fast=1, grow=1, adaptive=1, votes=1024), "DASH, everything on": dash(grow=1, saddles=1, max_keypoints=16384), "XFeat + nearest, 4096": xfeat(4096, "nearest"), "XFeat + LighterGlue, 1024": xfeat(1024, "lighterglue"), "XFeat + LighterGlue, 2048": xfeat(2048, "lighterglue"), "XFeat + LighterGlue, 4096": xfeat(4096, "lighterglue")}
I = [[cv2.imread(str(B.U / p[k])) for k in "ab"] for p in P]
for n, f in T.items():
    E, s = [], []; f(*I[0])
    for p, i in zip(P, I): t = time.time(); x, y = f(*i); s.append(time.time() - t); E.append(B.score(p, np.asarray(x) + .5, np.asarray(y) + .5)["errors"])
    show(n, E, s)
