"""python bench.py pairs | run METHOD SET | report     By the rule in README.md. UNSEEN: folder with data/ (HardMatch, WxBS, TUM), the clones of LoMa and RoMaV2, and COLMAP's two ALIKED files one level up."""
import sys, os, json, time, pathlib, random, collections
import numpy as np, cv2
ROOT = pathlib.Path(__file__).resolve().parents[2]; U = pathlib.Path(os.environ["UNSEEN"]); RES = pathlib.Path(__file__).parent / "results"
CAM = {"rgbd_dataset_freiburg1_room": ([517.3, 516.5, 318.6, 255.3], [.2624, -.9531, -.0054, .0026, 1.1633]), "rgbd_dataset_freiburg2_desk": ([520.9, 521.0, 325.1, 249.7], [.2312, -.7849, -.0033, -.0001, .9172]), "rgbd_dataset_freiburg3_long_office_household": ([535.4, 539.2, 320.1, 247.6], [0.] * 5)}
LIMITS = (.5, 1, 2, 4)
def quat(q): x, y, z, w = q; return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def tum(seq):
    d = U / "data/tum" / seq; rd = lambda f: [l.split() for l in open(d / f) if l[0] != "#"]; rgb, dep, gt = rd("rgb.txt"), rd("depth.txt"), np.array(rd("groundtruth.txt"), float); td = np.array([float(x[0]) for x in dep]); F = []; last = -9e9
    for t, f in rgb:
        t = float(t); i, j = abs(td - t).argmin(), abs(gt[:, 0] - t).argmin()
        if t - last < 1 or abs(td[i] - t) > .02 or abs(gt[j, 0] - t) > .01: continue
        last = t; F.append((f, dep[i][1], quat(gt[j, 4:] / np.linalg.norm(gt[j, 4:])), gt[j, 1:4]))
    k, _ = CAM[seq]; g = np.stack(np.meshgrid(np.arange(8, 640, 16), np.arange(8, 480, 16)), -1).reshape(-1, 2); ray = np.c_[(g[:, 0] - k[2]) / k[0], (g[:, 1] - k[3]) / k[1], np.ones(len(g))]
    Z = [cv2.imread(str(d / x[1]), -1) / 5000. for x in F]; P = [(ray * z[g[:, 1], g[:, 0]][:, None]) @ x[2].T + x[3] for x, z in zip(F, Z)]; ok = [z[g[:, 1], g[:, 0]] > 0 for z in Z]
    def seen(a, b):  # which points of a does b see, and at what angle
        Y = (P[a] - F[b][3]) @ F[b][2]; z = Y[:, 2]; u = np.where(z > .1, Y[:, 0] / np.maximum(z, .1) * k[0] + k[2], -1); v = np.where(z > .1, Y[:, 1] / np.maximum(z, .1) * k[1] + k[3], -1); m = ok[a] & (u >= 0) & (u < 640) & (v >= 0) & (v < 480); w = np.zeros(len(z)); w[m] = Z[b][v[m].astype(int), u[m].astype(int)]
        m &= (w > 0) & (abs(w - z) < .05 * z); x, y = F[a][3] - P[a][m], F[b][3] - P[a][m]; return m.sum() / max(1, ok[a].sum()), np.degrees(np.arccos(np.clip((x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1), -1, 1)))
    out = []
    for a in range(len(F)):
        for b in range(a + 1, len(F)):
            if np.linalg.norm(F[a][3] - F[b][3]) < .3: continue
            s, e = seen(a, b)
            if s < .2 or np.median(e) < 20 or seen(b, a)[0] < .2: continue
            R = F[b][2].T @ F[a][2]; out.append(dict(set="TUM", group=seq, a=f"data/tum/{seq}/{F[a][0]}", b=f"data/tum/{seq}/{F[b][0]}", angle=round(float(np.median(e)), 1), overlap=round(float(s), 2), R=R.tolist(), t=(F[b][2].T @ (F[a][3] - F[b][3])).tolist()))
    print(seq, len(F), "frames", len(out), "pairs that qualify"); return out
def pairs():
    P = []; H = sorted(p.parent for p in (U / "data/hardmatch").rglob("corresp_lr.txt")); cats = sorted({p.parent.parent for p in H}); r = random.Random(1337); c = cats.copy(); r.shuffle(c); val = set(c[:10]); assert len(cats) == 100
    T = [p for p in H if p.parent.parent not in val]; print("HardMatch test pairs", len(T)); kind = lambda p: (p / "categories.txt").read_text().split() if (p / "categories.txt").exists() else ["unknown"]; T = [p for p in T if "dynamic" not in kind(p) and len(np.fromstring((p / "corresp_lr.txt").read_text(), sep=" ")) >= 32]; print("static", len(T))
    for i in np.random.default_rng(0).permutation(len(T))[:200]: p = T[i]; P.append(dict(set="HardMatch", group=" ".join(kind(p)), a=str((p / "A_lr.jpg").relative_to(U)), b=str((p / "B_lr.jpg").relative_to(U))))
    for f in sorted((U / "data").glob("W*BS/*/corrs.txt")):
        if f.parent.name in ("kyiv_dolltheater2", "petrzin"): continue
        a = next(f.parent.glob("01.*")); P.append(dict(set="WxBS", group=f.parents[1].name, a=str(a.relative_to(U)), b=str(a.with_name("02" + a.suffix).relative_to(U))))
    for s in CAM: Q = tum(s); P += [Q[i] for i in np.random.default_rng(0).permutation(len(Q))[:50]]
    json.dump(P, open(RES / "pairs.json", "w")); print(collections.Counter(p["set"] for p in P), collections.Counter(p["group"] for p in P if p["set"] != "HardMatch"))
def matcher(name):
    """-> f(path a, path b) giving points a, points b, with the centre of the first pixel at 0.5"""
    rgb = lambda p: cv2.imread(p)[..., ::-1]; gray = lambda p: cv2.imread(p, 0)
    if name.startswith("DASH"):
        sys.path.insert(0, str(ROOT / "python")); import dashcv; m = dashcv.Matcher(views=1) if name == "DASH" else dashcv.Matcher(views=1, grow=1, saddles=1, max_keypoints=16384)
        def f(a, b): x, y = m.match(gray(a), gray(b))[3]["points"]; return x + .5, y + .5
    elif name == "SIFT":
        s = cv2.SIFT_create(8192, contrastThreshold=.01)
        def f(a, b):
            (k, d), (l, e) = (s.detectAndCompute(gray(p), None) for p in (a, b))
            if d is None or e is None or min(len(d), len(e)) < 2: return np.zeros((0, 2)), np.zeros((0, 2))
            d, e = (np.sqrt(q / np.maximum(q.sum(1, keepdims=True), 1e-9)) for q in (d, e)); M = d @ e.T; o = np.argpartition(-M, 1, 1)[:, :2]; v = np.take_along_axis(M, o, 1); s1 = v.max(1); n = o[np.arange(len(o)), v.argmax(1)]; g = (2 - 2 * s1 < .64 * (2 - 2 * v.min(1))) & (M.argmax(0)[n] == np.arange(len(n))); xy = lambda q: np.array([p.pt for p in q]); return xy(k)[g] + .5, xy(l)[n[g]] + .5
    elif name == "ALIKED + LightGlue":
        import onnxruntime as o; so = o.SessionOptions(); so.intra_op_num_threads = 2; E, L = (o.InferenceSession(str(U.parent / x), so, providers=["CPUExecutionProvider"]) for x in ("aliked-n16rot.onnx", "aliked-lightglue.onnx"))
        def ex(p):
            i = rgb(p); h, w = i.shape[:2]; x = np.pad(i, ((0, -h % 32), (0, -w % 32), (0, 0)), mode="edge").transpose(2, 0, 1)[None].astype(np.float32) / 255; k, d, s = E.run(None, dict(image=x, max_keypoints=np.array(4096, np.int64), min_score=np.array(.2, np.float32))); g = s[0] >= .2; k = (k[0][g] + 1) / 2 * (np.array(x.shape[:1:-1], np.float32) - 1); q = (k[:, 0] < w) & (k[:, 1] < h); return k[q], d[0][g][q], np.array([[w, h]], np.float32)
        def f(a, b):
            x, y = ex(a), ex(b)
            if not len(x[0]) or not len(y[0]): return np.zeros((0, 2)), np.zeros((0, 2))  # nothing found, on a heat picture; the network would crash
            m, s = L.run(None, dict(kpts0=x[0][None], kpts1=y[0][None], desc0=x[1][None], desc1=y[1][None], image_size0=x[2], image_size1=y[2])); g = (m > -1) & (s > .1); return x[0][g] + .5, y[0][m[g]] + .5
    elif name == "XFeat + LighterGlue":
        os.environ["SSBENCH_XFEAT_DIR"] = str(U.parent / "xfeat"); sys.path.insert(0, str(ROOT / "engine/src")); import torch; torch.set_num_threads(2); torch.set_grad_enabled(False); from ssbench import xfeat as X; e = X.XFeatExtractor(4096)
        def f(a, b): x, y = X.match_lighterglue(*(e.extract(np.ascontiguousarray(rgb(p))) for p in (a, b))); return np.asarray(x) + .5, np.asarray(y) + .5
    elif name.startswith("LoMa"):
        sys.path.insert(0, str(U / "davnords_LoMa/src")); import torch; from dataclasses import replace; torch.set_num_threads(2); from loma import LoMa, LoMaB, LoMaB64; f = LoMa(replace(LoMaB64() if "B64" in name else LoMaB(), compile=False, num_keypoints=2048 if "2048" in name else 4096)).match
    else:
        sys.path.insert(0, str(U / "Parskatt_RoMaV2/src")); import torch; from PIL import Image; torch.set_num_threads(2); from romav2 import RoMaV2; m = RoMaV2(RoMaV2.Cfg(compile=False))
        def f(a, b): x = m.sample(m.match(a, b), 5000)[0]; (w, h), (u, v) = Image.open(a).size, Image.open(b).size; k, l = m.to_pixel_coordinates(x, h, w, v, u); return k.numpy(), l.numpy()
    return f
def far(F, p):
    x, y = np.c_[p[:, :2], np.ones(len(p))], np.c_[p[:, 2:], np.ones(len(p))]; l, m = x @ F.T, y @ F; return np.sqrt(((y * l).sum(1)) ** 2 * (1 / (l[:, 0] ** 2 + l[:, 1] ** 2) + 1 / (m[:, 0] ** 2 + m[:, 1] ** 2)) + 1e-8)
def marked(p):
    """The points that people marked, read from the data set (they are not stored here: each pair has its own licence)."""
    d = (U / p["a"]).parent; f = d / "corrs.txt" if (d / "corrs.txt").exists() else d / "corresp_lr.txt"
    return np.fromstring(f.read_text(), sep=" ").reshape(-1, 4)
def score(p, x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if p["set"] != "TUM":
        try: F, _ = cv2.findFundamentalMat(x, y, cv2.USAC_MAGSAC, .25, .999, 100000)
        except cv2.error: F = None
        if F is None or F.shape != (3, 3): F = np.array([[0, 0, 0], [0, 0, -1.], [0, 1, 0]])
        e = far(F, marked(p)); return dict(score=float(np.mean([(e <= t).mean() for t in range(11)])))
    import poselib; k, d = CAM[p["group"]]; K = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]]); E = []; cam = dict(model="PINHOLE", width=640, height=480, params=k); R, t = np.array(p["R"]), np.array(p["t"]); un = lambda q: cv2.undistortPoints((q - .5).reshape(-1, 1, 2), K, np.array(d), P=K).reshape(-1, 2)
    for lim in LIMITS:
        e = 180.
        if len(x) >= 8: T, _ = poselib.estimate_relative_pose(un(x), un(y), cam, cam, dict(max_epipolar_error=lim, max_iterations=10000, min_iterations=1000), {}); c = lambda v: np.degrees(np.arccos(np.clip(v, -1, 1))); e = max(c((np.trace(T.R @ R.T) - 1) / 2), c(T.t @ t / np.linalg.norm(T.t) / np.linalg.norm(t))); e = float(np.nan_to_num(e, nan=180))
        E.append(round(e, 3))
    return dict(errors=E)
def run(name, which):
    f = RES / "scores.jsonl"; done = {(q["method"], q["a"]+q["b"]) for q in map(json.loads, open(f))} if f.exists() else set(); P = [p for p in json.load(open(RES / "pairs.json")) if p["set"] == which]; P = P[:60] if name == "RoMa v2" and which == "HardMatch" else P; P = [p for p in P if (name, p["a"]+p["b"]) not in done]
    if not P: return
    m = matcher(name); m(str(U / P[0]["a"]), str(U / P[0]["b"]))  # once to warm up
    for p in P:
        [open(U / p[k], "rb").read() for k in "ab"]; t = time.time(); x, y = m(str(U / p["a"]), str(U / p["b"])); s = time.time() - t
        open(f, "a").write(json.dumps(dict(method=name, set=which, group=p["group"], a=p["a"], b=p["b"], seconds=round(s, 3), matches=len(x), **score(p, x, y))) + "\n")
def auc(e, t): e = np.sort(np.asarray(e)); r = np.arange(1, len(e) + 1) / len(e); k = np.searchsorted(e, t); x = np.r_[0, e[:k], t]; y = np.r_[0, r[:k], r[k - 1] if k else 0]; return 100 * float(((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2).sum() / t)
def report():
    L = [json.loads(l) for l in open(RES / "scores.jsonl")]; order = [p["a"] + p["b"] for p in json.load(open(RES / "pairs.json"))]; g = np.random.default_rng(0)
    for which in ("HardMatch", "WxBS", "TUM", "HardMatch, first 60"):
        T = {}; keep = [k for k in order if any(q["set"] == which[:9].strip(",") and q["a"] + q["b"] == k for q in L)][: 60 if "60" in which else None]
        for m in dict.fromkeys(q["method"] for q in L):
            D = {q["a"] + q["b"]: q for q in L if q["method"] == m}
            if not all(k in D for k in keep): continue
            X = [D[k] for k in keep]
            if which == "TUM":
                E = np.array([q["errors"] for q in X]); a = [auc(E[:, i], 5) for i in range(4)]; i = int(np.argmax(a)); T[m] = dict(v=E[:, i], main=a[i], note=f"AUC@10 {auc(E[:, i], 10):5.1f}  within 5 degrees {100 * (E[:, i] < 5).mean():3.0f}%  limit {LIMITS[i]}", f=lambda v: auc(v, 5))
            else: v = np.array([100 * q["score"] for q in X]); T[m] = dict(v=v, main=v.mean(), note=f"pairs above 50: {100 * (v > 50).mean():3.0f}%", f=np.mean)
            T[m]["s"] = np.mean([q["seconds"] for q in X])
        print(f"\n{which}: {len(keep)} pairs, {'AUC@5' if which == 'TUM' else 'mAA@10px'}")
        for m, t in sorted(T.items(), key=lambda x: -x[1]["main"]):
            B = [t["f"](t["v"][k]) - T["DASH"]["f"](T["DASH"]["v"][k]) for k in (g.integers(len(keep), size=len(keep)) for _ in range(2000))]
            print(f"  {m:22} {t['main']:5.1f}   {t['note']}   {t['s']:6.2f} s" + ("" if m == "DASH" else f"   minus DASH {t['main'] - T['DASH']['main']:+5.1f} [{np.percentile(B, 2.5):+.1f}, {np.percentile(B, 97.5):+.1f}], {t['s'] / T['DASH']['s']:.0f} times DASH's time"))
if __name__ == "__main__":
    if sys.argv[1] == "pairs": pairs()
    elif sys.argv[1] == "run": run(*sys.argv[2:])
    elif sys.argv[1] == "report": report()
