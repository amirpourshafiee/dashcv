"""PHONE2=folder python score.py run METHOD | report | phone RESULTS.json     By the rule in README.md. PHONE2: data/, and the models as models/ (640 x 480) and models_upright/ (480 x 640)."""
import os, sys, json, time, pathlib, collections, numpy as np, cv2
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "python")]; HERE = pathlib.Path(__file__).parent; U = pathlib.Path(os.environ["PHONE2"]); LIMITS = (.5, 1, 2, 4)
P = json.load(open(HERE / "results/pairs.json")); FILE = HERE / "results/scores.jsonl"
METHODS = ["DASH, one look", "DASH, views", "DASH, everything on", "DASH, one look, chip", "DASH, views, chip", "DASH, everything on, chip", "XFeat quick", "XFeat + LighterGlue 1024", "XFeat + LighterGlue 2048", "XFeat + LighterGlue 4096", "SIFT", "LoMa-B check", "LoMa-B, full", "LoMa-B64, light", "LoMa-B64, small", "LoMa-B64, tiny", "LoMa-B64, micro", "LoMa-B64, nano", "LoMa-B64, pico"]
# name: network, points, layers, longer side for finding points, side for describing them. "full" is the authors' default with 4096 points.
LOMA = {"LoMa-B check": ("LoMaB", 4096, 9, 1024, 784), "LoMa-B, full": ("LoMaB", 4096, 9, 1024, 784), "LoMa-B64, light": ("LoMaB64", 2048, 9, 1024, 784), "LoMa-B64, small": ("LoMaB64", 1024, 9, 640, 448), "LoMa-B64, tiny": ("LoMaB64", 512, 3, 512, 336), "LoMa-B64, micro": ("LoMaB64", 512, 3, 320, 224),
    "LoMa-B64, nano": ("LoMaB64", 512, 3, 224, 160), "LoMa-B64, pico": ("LoMaB64", 512, 3, 160, 112)}  # nano and pico were added after the others were scored, to find where DASH's speed starts to count
def errors(p, x, y):  # x, y: pixels, first pixel's centre at 0
    import poselib; k = p["K"]; K = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]]); R, t = np.array(p["R"]), np.array(p["t"]); cam = dict(model="PINHOLE", width=p["size"][0], height=p["size"][1], params=k); x, y = np.asarray(x, float).reshape(-1, 2), np.asarray(y, float).reshape(-1, 2); out = []
    if p["bend"] and len(x): x, y = (cv2.undistortPoints(q.reshape(-1, 1, 2), K, np.array(p["bend"]), P=K).reshape(-1, 2) for q in (x, y))
    c = lambda v: np.degrees(np.arccos(np.clip(v, -1, 1)))
    for lim in LIMITS:
        e = 180.
        if len(x) >= 8: T, _ = poselib.estimate_relative_pose(x, y, cam, cam, dict(max_epipolar_error=lim, max_iterations=10000, min_iterations=1000), {}); e = float(np.nan_to_num(max(c((np.trace(T.R @ R.T) - 1) / 2), c(T.t @ t / np.linalg.norm(T.t) / np.linalg.norm(t))), nan=180))
        out.append(round(e, 3))
    return out
def matcher(name):
    if name.startswith("DASH"):
        import dashcv; chip = ", chip" in name; name = name.replace(", chip", ""); c = {"DASH, one look": {}, "DASH, views": dict(views=1), "DASH, everything on": dict(views=1, grow=1, saddles=1, max_keypoints=16384)}[name]; m = dashcv.Matcher(threads=2, gpu=int(chip), **c); g = lambda i: cv2.cvtColor(i, cv2.COLOR_BGR2GRAY); return lambda a, b: m.match(g(a), g(b))[3]["points"]
    if name.startswith("XFeat"):
        import onnxruntime as o; so = o.SessionOptions(); so.intra_op_num_threads = 2; how = "nearest" if "quick" in name else "lighterglue"; n = 4096 if "quick" in name else int(name.split()[-1])
        S = {w: {f: o.InferenceSession(str(U / d / (f + ".onnx")), so, providers=["CPUExecutionProvider"]) for f in ("xfeat", how)} for w, d in ((640, "models"), (480, "models_upright"))}
        def f(a, b):
            s = S[a.shape[1]]; F = []
            for i in (a, b): k, d, q = s["xfeat"].run(None, dict(image=i.astype(np.float32).mean(2)[None, None])); g = q[:n] > 0; F.append((k[:n][g], d[:n][g]))
            (k, d), (l, e) = F
            if min(len(k), len(l)) < 8: return k[:0], l[:0]
            j = s[how].run(None, dict(da=d, db=e) if how == "nearest" else dict(pa=k, da=d, pb=l, db=e))[0]; return k[j >= 0], l[j[j >= 0]]
        return f
    if name == "SIFT":
        s = cv2.SIFT_create(8192); root = lambda d: np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9)); cv2.setNumThreads(2)
        def f(a, b):
            (k, d), (l, e) = (s.detectAndCompute(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), None) for i in (a, b)); q = root(d) @ root(e).T; j = q.argmax(1); o = np.sort(q, 1)[:, -2:]; ok = (q.argmax(0)[j] == np.arange(len(j))) & (np.sqrt(np.maximum(2 - 2 * o[:, 1], 0)) < .8 * np.sqrt(np.maximum(2 - 2 * o[:, 0], 0))); return np.array([k[i].pt for i in np.where(ok)[0]]), np.array([l[j[i]].pt for i in np.where(ok)[0]])
        return f
    sys.path.insert(0, os.environ["LOMA"]); import torch, loma; from dataclasses import replace; torch.set_num_threads(2); net, points, layers, find, side = LOMA[name]; m = loma.LoMa(replace(getattr(loma, net)(), compile=False, num_keypoints=points, n_layers=layers))
    m._detector.resize = find; describe = m._descriptor.describe_keypoints_from_path; m._descriptor.describe_keypoints_from_path = lambda path, k: describe(path, k, H=side, W=side)
    def f(a, b): cv2.imwrite("/tmp/la.png", a); cv2.imwrite("/tmp/lb.png", b); x, y = m.match("/tmp/la.png", "/tmp/lb.png")[:2]; return np.asarray(x) - .5, np.asarray(y) - .5
    return f
def run(name):
    done = {(r["method"], r["i"]) for r in map(json.loads, open(FILE))} if FILE.exists() else set(); todo = range(len(P))
    if "check" in name: todo = [i for s in ("phone", "hall") for i in np.random.default_rng(1).permutation([i for i, p in enumerate(P) if p["set"] == s])[:40].tolist()]
    f = matcher(name); warm = False
    for i in todo:
        if (name, i) in done: continue
        I = [cv2.imread(str(U / "data" / P[i][k])) for k in "ab"]
        if not warm: f(*I); warm = True
        t = time.time(); x, y = f(*I); s = time.time() - t; open(FILE, "a").write(json.dumps(dict(method=name, i=i, set=P[i]["set"], group=P[i]["group"], seconds=round(s, 4), matches=len(x), errors=errors(P[i], x, y))) + "\n")
def auc(e, t): e = np.sort(np.asarray(e)); r = np.arange(1, len(e) + 1) / len(e); k = np.searchsorted(e, t); x = np.r_[0, e[:k], t]; y = np.r_[0, r[:k], r[k - 1] if k else 0]; return 100 * float(((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2).sum() / t)
best = lambda E: max(auc(E[:, i], 5) for i in range(4))
def report():
    L = list(map(json.loads, open(FILE))); g = np.random.default_rng(0)
    for s in ("phone", "hall"):
        T = {m: {r["i"]: r for r in L if r["method"] == m and r["set"] == s} for m in METHODS}; ids = [i for i, p in enumerate(P) if p["set"] == s]; units = collections.defaultdict(list)
        for n, i in enumerate(ids): units[P[i]["group"] if s == "phone" else i].append(n)
        units = list(units.values()); draws = [np.concatenate([units[j] for j in g.integers(len(units), size=len(units))]) for _ in range(2000)]; print(f"\n{s}: {len(ids)} pairs"); E = {m: np.array([T[m][i]["errors"] for i in ids]) for m in METHODS if all(i in T[m] for i in ids)}
        for m in METHODS:
            if m not in E:
                if T[m]: e = np.array([r["errors"] for r in T[m].values()]); print(f"  {m:26} {len(e)} pairs only: AUC@5 {best(e):5.1f}, within 5 degrees {100 * max((e < 5).mean(0)):.0f}%")
                continue
            d = {r: [best(E[r][k]) - best(E[m][k]) for k in draws] if r != m else None for r in ("DASH, one look", "DASH, views")}
            print(f"  {m:26} AUC@5 {best(E[m]):5.1f}   within 5 degrees {100 * max((E[m] < 5).mean(0)):3.0f}%   {1000 * np.median([T[m][i]['seconds'] for i in ids]):6.0f} ms" + "".join(f"   {r[6:]} minus it {best(E[r]) - best(E[m]):+5.1f} [{np.percentile(v, 2.5):+.1f}, {np.percentile(v, 97.5):+.1f}]" for r, v in d.items() if v))
if __name__ == "__main__":
    if sys.argv[1] == "run": run(sys.argv[2])
    elif sys.argv[1] == "report": report()
