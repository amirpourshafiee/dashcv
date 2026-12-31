"""python run_xfeat.py run | report     XFeat on the difficult pairs, by the rule in xfeat.md. After score.py run. XFEAT: clone of github.com/verlab/accelerated_features."""
import os, sys, pathlib
os.environ["SSBENCH_XFEAT_DIR"] = os.environ["XFEAT"]; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "engine/src"))
from score import *
F = RES / "xfeat.jsonl"
def photo(r, I, s, n):
    """distortion removed, 1600 pixels, saved and read as in score.py"""
    c = r.cameras[I[n].camera_id]; fo, cx, cy, k1 = c.params; a = cv2.imread(str(OUT / s / "im" / n)); a = cv2.undistort(a, np.array([[fo, 0, cx - .5], [0, fo, cy - .5], [0, 0, 1.]]), np.array([k1, 0, 0, 0]))
    k = 1600 / max(a.shape[:2]); a = cv2.imdecode(cv2.imencode(".jpg", cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), [1, 98])[1], 1); return a, dict(model="SIMPLE_PINHOLE", width=a.shape[1], height=a.shape[0], params=[float(v) * k for v in c.params[:3]])
def back(q, k, h, w): return [q, np.c_[w - 1 - q[:, 1], q[:, 0]], np.c_[w - 1 - q[:, 0], h - 1 - q[:, 1]], np.c_[q[:, 1], h - 1 - q[:, 0]]][k]  # from the photo turned k times to the photo
def pose(x, y, cam, lim):
    if len(x) < 8: return None, 0
    T, i = poselib.estimate_relative_pose(x.astype(float), y.astype(float), *cam, dict(max_epipolar_error=lim, max_iterations=10000, min_iterations=1000), {}); return T, i["num_inliers"]
def main():
    import torch; torch.set_num_threads(2); torch.set_grad_enabled(False)
    from ssbench import xfeat as X
    sparse, dense = X.XFeatExtractor(4096), X.XFeatExtractor(10000, True); how = {"LighterGlue": (sparse, X.match_lighterglue), "nearest": (sparse, X.match_mnn), "nearest 0.82": (sparse, lambda f, g: X.match_mnn(f, g, .82)), "star": (dense, X.match_star)}
    done = {(q["scene"], q["a"], q["b"]) for q in map(json.loads, open(F))} if F.exists() else set(); dash = dashcv.Matcher(views=1); warm = np.random.default_rng(0).integers(0, 255, (1067, 1600, 3), np.uint8)
    for e, m in how.values(): f = e.extract(warm); m(f, f)
    P = [p for p in json.load(open(RES / "pairs.json"))["pairs"] if p["kind"] == "hard"]
    for s in dict.fromkeys(p["scene"] for p in P):
        r, I = load(OUT / s / "sift"); im = {}
        for p in P:
            a, b = p["a"], p["b"]
            if p["scene"] != s or (s, a, b) in done: continue
            for n in (a, b): im.setdefault(n, photo(r, I, s, n))
            (A, ca), (B, cb) = im[a], im[b]; g = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (A, B)]; h, w = B.shape[:2]; R = rel(I, a, b); out = []; t = time.time(); x = dash.match(*g)[3]["points"]; sec = time.time() - t; found = {"DASH, views, again": [(x[0] + .5, x[1] + .5, sec, 0, 0)]}
            for z in (1600, 1200):
                k = z / 1600; small = lambda v: cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else v; a2, b2 = small(A), small(B); h2, w2 = b2.shape[:2]; fa, fb = {}, {}
                for name, (e, m) in how.items():
                    for turn in range(4 if s in DRONE else 1):
                        q = np.ascontiguousarray(np.rot90(b2, turn)[..., ::-1])
                        if e not in fa: t = time.time(); fa[e] = e.extract(np.ascontiguousarray(a2[..., ::-1])), time.time() - t
                        if (e, turn) not in fb: t = time.time(); fb[e, turn] = e.extract(q), time.time() - t
                        t = time.time(); u, v = m(fa[e][0], fb[e, turn][0]); sm = time.time() - t; found.setdefault(f"XFeat {name} {z}", []).append(((np.asarray(u) + .5) / k, (back(np.asarray(v), turn, h2, w2) + .5) / k, fa[e][1] * (turn == 0) + fb[e, turn][1] + sm, turn, sm))
            for name, tries in found.items():
                best = max(tries, key=lambda q: pose(q[0], q[1], (ca, cb), 2.)[1]) if len(tries) > 1 else tries[0]
                for label, q, sec in ((name, tries[0], tries[0][2]),) + (((name + ", turned", best, sum(q[2] for q in tries)),) if len(tries) > 1 else ()):
                    E = []
                    for lim in LIMITS: T, _ = pose(q[0], q[1], (ca, cb), lim); E.append(180. if T is None else round(float(np.nan_to_num(differ((T.R, T.t), R), nan=180)), 3))
                    out.append(dict(p, method=label, errors=E, matches=len(q[0]), seconds=round(sec, 3), matching=round(q[4], 3), turn=q[3]))
            open(F, "a").write("".join(json.dumps(q) + "\n" for q in out))
        print(s, flush=True)
if __name__ == "__main__" and sys.argv[1] == "run": main()
def table(sets, title):
    L = [q for q in map(json.loads, open(F)) if q["scene"] in sets]; old = [dict(q) for q in map(json.loads, open(RES / "scores.jsonl")) if q["kind"] == "hard" and q["scene"] in sets and q["method"] == "DASH, views"]
    M = {"DASH, views": old}; by = collections.defaultdict(list); [by[q["method"]].append(q) for q in L]; again = by.pop("DASH, views, again")
    for m in [m for m in by if not m.endswith("turned")]: t = {(q["scene"], q["a"], q["b"]): q for q in by.get(m + ", turned", [])}; M[m] = [t.get((q["scene"], q["a"], q["b"]), q) for q in by[m]]
    T = {}
    for m, X in M.items(): E = np.array([q["errors"] for q in X]); a = [auc(E[:, i]) for i in range(4)]; i = int(np.argmax(a)); T[m] = dict(auc5=a[i], auc10=auc(E[:, i], 10), ok=100 * (E[:, i] < 5).mean(), e=E[:, i], s=[q["scene"] for q in X], limit=LIMITS[i], sec=np.mean([q["seconds"] for q in (again if m.startswith("DASH") else X)]), match=np.mean([q.get("matching", 0) for q in X]))
    print(f"\n{title}: {len(old)} pairs"); [print(f"{m:24} AUC@5 {t['auc5']:5.1f}  AUC@10 {t['auc10']:5.1f}  under 5 deg {t['ok']:5.1f}%  limit {t['limit']}  {t['sec']:6.2f} s/pair, matching alone {t['match']:.2f}") for m, t in sorted(T.items(), key=lambda x: -x[1]["auc5"])]
    b = max((m for m in T if m != "DASH, views"), key=lambda m: T[m]["auc5"]); keys = lambda X: [(q["scene"], q["a"], q["b"]) for q in X]; assert keys(old) == keys(M[b]), "pairs in another order"; d = interval(T, "DASH, views", b); print("DASH minus", b, "%.1f [%.1f, %.1f]" % d, " time ratio DASH / XFeat %.2f" % (T["DASH, views"]["sec"] / T[b]["sec"])); return T, b, d
if __name__ == "__main__" and sys.argv[1] == "report":
    hand = [s for s in SCENES if s not in DRONE]; T, b, d = table(hand, "hand-held, judged"); q = T["DASH, views"]["sec"] / T[b]["sec"]; print("1 clear lead:", d[0] >= 5 and d[1] > 0 and q <= 1, "  2 speed case:", d[0] >= -3 and q <= .5)
    for s in dict.fromkeys(T[b]["s"]): k = np.array(T[b]["s"]) != s; print("  without", s, "%.1f" % (auc(T["DASH, views"]["e"][k]) - auc(T[b]["e"][k])), " there alone %.1f %.1f" % (auc(T["DASH, views"]["e"][~k]), auc(T[b]["e"][~k])), (~k).sum())
    table(list(DRONE), "drone flights, XFeat turned"); table(list(SCENES), "all, XFeat turned on the flights")
