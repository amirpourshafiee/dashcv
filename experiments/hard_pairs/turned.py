"""python turned.py     Not part of the rule, added after its result was known. ALIKED with LightGlue on the difficult drone pairs, with the second photo tried at four turns and the turn with the most matches kept.
Drones fly to and fro, so photos are upside down to each other, and LightGlue was not trained for that. After score.py run."""
from score import *
al = Aliked(); size = lambda q: np.array([q[2]], np.float32); f = RES / "turned.jsonl"; done = {(q["scene"], q["a"], q["b"]) for q in map(json.loads, open(f))} if f.exists() else set()
for s in DRONE:
    r, I = load(OUT / s / "sift"); F = {}
    def photo(n):  # as in score.py: distortion removed, 1600 pixels
        c = r.cameras[I[n].camera_id]; fo, cx, cy, k1 = c.params; a = cv2.imread(str(OUT / s / "im" / n)); a = cv2.undistort(a, np.array([[fo, 0, cx - .5], [0, fo, cy - .5], [0, 0, 1.]]), np.array([k1, 0, 0, 0]))
        k = 1600 / max(a.shape[:2]); return cv2.imdecode(cv2.imencode(".jpg", cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), [1, 98])[1], 1)
    def feats(n, k):
        if (n, k) not in F: a = photo(n); t = time.time(); F[n, k] = al.extract(np.rot90(a, k)[..., ::-1].copy(), 2048), time.time() - t, a.shape
        return F[n, k]
    for p in json.load(open(RES / "pairs.json"))["pairs"]:
        if p["scene"] != s or p["kind"] != "hard" or (s, p["a"], p["b"]) in done: continue
        A, sec, sh_a = feats(p["a"], 0); best = None
        for k in range(4):
            B, t1, (h, w, _) = feats(p["b"], k); t = time.time(); m, sc = al.m.run(None, dict(kpts0=A[0][None], kpts1=B[0][None], desc0=A[1][None], desc1=B[1][None], image_size0=size(A), image_size1=size(B))); sec += t1 + time.time() - t; ok = (m > -1) & (sc > .1)
            if best is None or ok.sum() > len(best[0]):
                q = B[0][m[ok]]; q = [q, np.c_[w - 1 - q[:, 1], q[:, 0]], np.c_[w - 1 - q[:, 0], h - 1 - q[:, 1]], np.c_[q[:, 1], h - 1 - q[:, 0]]][k]; best = A[0][ok] + .5, q + .5, k
        cam = []
        for n, sh2 in ((p["a"], sh_a), (p["b"], (h, w))): c = r.cameras[I[n].camera_id]; z = sh2[1] / c.width; cam.append(dict(model="SIMPLE_PINHOLE", width=sh2[1], height=sh2[0], params=[float(v) * z for v in c.params[:3]]))
        E = []
        for lim in LIMITS:
            e = 180.
            if len(best[0]) >= 8: T, _ = poselib.estimate_relative_pose(best[0].astype(float), best[1].astype(float), *cam, dict(max_epipolar_error=lim, max_iterations=10000, min_iterations=1000), {}); e = float(np.nan_to_num(differ((T.R, T.t), rel(I, p["a"], p["b"])), nan=180))
            E.append(round(e, 3))
        open(f, "a").write(json.dumps(dict(p, method="ALIKED 2048 + LightGlue, four turns", turn=best[2], errors=E, matches=len(best[0]), seconds=round(sec, 2))) + "\n")
L = [json.loads(l) for l in open(f)]
for s in (*DRONE, None): X = [x for x in L if s in (None, x["scene"])]; E = np.array([x["errors"] for x in X]); a = [auc(E[:, i]) for i in range(4)]; print(s or "all three flights", len(X), "AUC@5 %.1f" % max(a), "seconds %.1f" % np.mean([x["seconds"] for x in X]), "turns", dict(collections.Counter(x["turn"] for x in X)))
