"""python score.py pairs | run | report     After reference.py. pairs: chooses the pairs. run: matches and poses, one line per pair and method in results/scores.jsonl. report: the table and the verdict."""
from reference import *
import collections, poselib, dashcv
SIZES = {1600: "s", 2400: "l"}; LIMITS = (.5, 1, 2, 4); RES = pathlib.Path(__file__).parent / "results"; ang = lambda c: np.degrees(np.arccos(np.clip(c, -1, 1)))
def load(path): r = pycolmap.Reconstruction(str(path)); return r, {i.name: i for i in r.images.values() if i.has_pose}
def rel(I, a, b): T = I[b].cam_from_world() * I[a].cam_from_world().inverse(); return T.rotation.matrix(), T.translation
def differ(x, y): return max(ang((np.trace(x[0] @ y[0].T) - 1) / 2), ang(x[1] @ y[1] / np.linalg.norm(x[1]) / np.linalg.norm(y[1])))
def seen(r, I):
    """names, for every photo which 3D points are visible, and the unit rays from the points to the photo"""
    names = sorted(I); ids = list(r.points3D); X = np.array([r.points3D[i].xyz for i in ids]); col = {i: n for n, i in enumerate(ids)}; row = {I[n].image_id: k for k, n in enumerate(names)}
    C = np.array([I[n].projection_center() for n in names]); D = C[:, None] - X[None]; D /= np.linalg.norm(D, axis=2, keepdims=True); O = np.zeros((len(names), len(ids)), bool)
    for i in ids:
        for e in r.points3D[i].track.elements: O[row[e.image_id], col[i]] = True
    V = np.zeros_like(O)
    for k, n in enumerate(names):
        cam = r.cameras[I[n].camera_id]; T = I[n].cam_from_world(); Y = X @ T.rotation.matrix().T + T.translation; f, cx, cy = cam.params[:3]
        p = Y[:, :2] / np.maximum(Y[:, 2:], 1e-9); inside = (Y[:, 2] > 0) & (np.abs(p[:, 0] * f + cx - cam.width / 2) < cam.width / 2) & (np.abs(p[:, 1] * f + cy - cam.height / 2) < cam.height / 2)
        V[k] = inside & (O & (np.einsum("npk,pk->np", D, D[k]) > np.cos(np.radians(30)))).any(0)
    return names, V, D
def choose():
    P = []; info = {}
    for s in SCENES:
        w = OUT / s
        if not (w / "done.json").exists(): info[s] = "no reference"; continue
        q = json.loads((w / "done.json").read_text())
        if not (q["sift"][0] and q["dash"][0]): info[s] = "no reference"; continue
        r, I = load(w / "sift"); _, J = load(w / "dash"); names, V, D = seen(r, I); c = collections.Counter(); hard, easy = [], []
        for i, a in enumerate(names):
            for j in range(i + 1, len(names)):
                b = names[j]; both = V[i] & V[j]; n = both.sum(); lap = n / max(1, V[i].sum(), V[j].sum())
                if n < 30 or lap < .1: continue
                angle = float(np.median(ang((D[i][both] * D[j][both]).sum(1)))); kind = "hard" if angle >= 20 else "easy" if angle >= 5 else None
                if not kind: continue
                c[kind] += 1
                if a not in J or b not in J or differ(rel(I, a, b), rel(J, a, b)) > 1: c[kind + ", references disagree"] += 1; continue
                (hard if kind == "hard" else easy).append(dict(scene=s, a=a, b=b, angle=round(angle, 1), overlap=round(float(lap), 3), kind=kind))
        g = np.random.default_rng(0)
        for L, m in ((hard, 20), (easy, 10)): P += [L[k] for k in sorted(g.permutation(len(L))[:m])]
        info[s] = dict(q, **c)
    RES.mkdir(exist_ok=True); (RES / "pairs.json").write_text(json.dumps(dict(sets=info, pairs=P), indent=0)); print(json.dumps(info, indent=0)); n = collections.Counter(p["kind"] for p in P); print(n, len({p["scene"] for p in P if p["kind"] == "hard"}), "sets with difficult pairs")
class Aliked:
    """ALIKED N16ROT and LightGlue, the model files of COLMAP's release, with COLMAP's thresholds"""
    def __init__(self):
        import onnxruntime as o; so = o.SessionOptions(); so.intra_op_num_threads = 2; self.e, self.m = (o.InferenceSession(str(H / f), so, providers=["CPUExecutionProvider"]) for f in ("aliked-n16rot.onnx", "aliked-lightglue.onnx"))
    def extract(self, rgb, n):
        h, w = rgb.shape[:2]; H2, W2 = -h % 32, -w % 32; x = np.pad(rgb, ((0, H2), (0, W2), (0, 0)), mode="edge").transpose(2, 0, 1)[None].astype(np.float32) / 255
        k, d, s = self.e.run(None, dict(image=x, max_keypoints=np.array(n, np.int64), min_score=np.array(.2, np.float32))); g = s[0] >= .2; k = (k[0][g] + 1) / 2 * (np.array(x.shape[:1:-1], np.float32) - 1); g2 = (k[:, 0] < w) & (k[:, 1] < h)
        return k[g2], d[0][g][g2], (w, h)  # the network gives places from -1 to 1
def main(scene, kind):
    data = json.load(open(RES / "pairs.json"))["pairs"]; f = RES / "scores.jsonl"; done = {(q["scene"], q["kind"]) for q in map(json.loads, open(f))} if f.exists() else set(); al = Aliked(); dash = {m: dashcv.Matcher(**c) for m, c in {"DASH, views": dict(views=1), "DASH": {}, "DASH, views, 16384": dict(views=1, max_keypoints=16384)}.items()}
    for s in dict.fromkeys(p["scene"] for p in data if p["scene"] == scene and p["kind"] == kind):
        if (s, kind) in done: continue
        P = [p for p in data if p["scene"] == s and p["kind"] == kind]; names = sorted({n for p in P for n in (p["a"], p["b"])}); w = OUT / s; r, I = load(w / "sift"); K = {}; im = {}
        for z, t in SIZES.items(): shutil.rmtree(w / t, ignore_errors=True); (w / t).mkdir()
        for n in names:
            c = r.cameras[I[n].camera_id]; fo, cx, cy, k1 = c.params; M = np.array([[fo, 0, cx], [0, fo, cy], [0, 0, 1.]]); a = cv2.imread(str(w / "im" / n)); a = cv2.undistort(a, M - [[0, 0, .5], [0, 0, .5], [0, 0, 0]], np.array([k1, 0, 0, 0]))
            k = 1600 / max(a.shape[:2]); b = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); cv2.imwrite(str(w / "l" / n), a, [1, 98]); cv2.imwrite(str(w / "s" / n), b, [1, 98])
            im[n] = cv2.imread(str(w / "s" / n)); K[n] = np.array([fo * k, cx * k, cy * k]), b.shape
        found = {}  # method -> pair -> points a, points b (1600-pixel scale, first pixel centre 0.5), seconds
        for z, t in SIZES.items():
            for pre in ("NORMAL", "HIGH", "ULTRA"):
                t0 = time.time(); kp, M = openmvg_matches(w / t, names, [(p["a"], p["b"]) for p in P], w / "mvg", pre); sec = (time.time() - t0) / len(P); k = 1600 / z
                for p in P:
                    a, b = p["a"], p["b"]; m = M[a, b] if (a, b) in M else M[b, a][:, ::-1] if (b, a) in M else np.zeros((0, 2), int)
                    found.setdefault(f"OpenMVG {pre} {z}", {})[a, b] = (kp[a][m[:, 0], :2] + .5) * k, (kp[b][m[:, 1], :2] + .5) * k, sec
        shutil.rmtree(w / "mvg")
        for n0 in (2048, 4096):
            F = {}; te = {}
            for n in names: t0 = time.time(); F[n] = al.extract(im[n][..., ::-1], n0); te[n] = time.time() - t0
            for p in P:
                a, b = F[p["a"]], F[p["b"]]; t0 = time.time(); size = lambda q: np.array([q[2]], np.float32)
                m, sc = al.m.run(None, dict(kpts0=a[0][None], kpts1=b[0][None], desc0=a[1][None], desc1=b[1][None], image_size0=size(a), image_size1=size(b))); ok = (m > -1) & (sc > .1); sec = time.time() - t0 + te[p["a"]] + te[p["b"]]
                found.setdefault(f"ALIKED {n0} + LightGlue", {})[p["a"], p["b"]] = a[0][ok] + .5, b[0][m[ok]] + .5, sec
        gray = {n: cv2.cvtColor(im[n], cv2.COLOR_BGR2GRAY) for n in names}
        for name, d in dash.items():
            for p in P: t0 = time.time(); x = d.match(gray[p["a"]], gray[p["b"]])[3]["points"]; found.setdefault(name, {})[p["a"], p["b"]] = x[0] + .5, x[1] + .5, time.time() - t0
        with open(f, "a") as out:
            for m, Q in found.items():
                for p in P:
                    xa, xb, sec = Q[p["a"], p["b"]]; R = rel(I, p["a"], p["b"]); E = []; cam = [dict(model="SIMPLE_PINHOLE", width=K[n][1][1], height=K[n][1][0], params=list(K[n][0])) for n in (p["a"], p["b"])]
                    for lim in LIMITS:
                        e = 180.
                        if len(xa) >= 8: T, _ = poselib.estimate_relative_pose(xa.astype(float), xb.astype(float), *cam, dict(max_epipolar_error=lim, max_iterations=10000, min_iterations=1000), {}); e = float(np.nan_to_num(differ((T.R, T.t), R), nan=180))
                        E.append(round(e, 3))
                    out.write(json.dumps(dict(p, method=m, errors=E, matches=len(xa), seconds=round(sec, 3))) + "\n")
        print(s, len(P), flush=True)
def auc(e, t=5): e = np.sort(np.asarray(e)); r = np.arange(1, len(e) + 1) / len(e); k = np.searchsorted(e, t); x = np.r_[0, e[:k], t]; y = np.r_[0, r[:k], r[k - 1] if k else 0]; return 100 * float(((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2).sum() / t)
def report(kind="hard", sets=None):
    L = [json.loads(l) for l in open(RES / "scores.jsonl")]; L = [x for x in L if x["kind"] == kind and (sets is None or x["scene"] in sets)]
    if not L: return {}
    T = {}
    for m in dict.fromkeys(x["method"] for x in L):
        X = [x for x in L if x["method"] == m]; E = np.array([x["errors"] for x in X]); a = [auc(E[:, i]) for i in range(4)]; i = int(np.argmax(a)); T[m] = dict(auc5=a[i], auc10=auc(E[:, i], 10), solved=100 * float((E[:, i] < 5).mean()), limit=LIMITS[i], seconds=float(np.mean([x["seconds"] for x in X])), matches=float(np.median([x["matches"] for x in X])), e=E[:, i], s=[x["scene"] for x in X])
    print(f"\n{kind}{'' if sets is None else ', ' + str(sets)}: {len(E)} pairs, {len(set(T[m]['s']))} sets"); [print(f"{m:26} AUC@5 {t['auc5']:5.1f}  AUC@10 {t['auc10']:5.1f}  under 5 deg {t['solved']:5.1f}%  limit {t['limit']}  {t['seconds']:6.2f} s/pair  {t['matches']:.0f} matches") for m, t in sorted(T.items(), key=lambda x: -x[1]["auc5"])]
    return T
def interval(T, a, b, n=4000):
    S = np.array(T[a]["s"]); G = [np.flatnonzero(S == s) for s in dict.fromkeys(S)]; g = np.random.default_rng(0); D = []
    for _ in range(n): k = np.concatenate([G[i] for i in g.integers(len(G), size=len(G))]); D.append(auc(T[a]["e"][k]) - auc(T[b]["e"][k]))
    return T[a]["auc5"] - T[b]["auc5"], *np.percentile(D, (2.5, 97.5))
if __name__ == "__main__":
    if sys.argv[1] == "pairs": choose()
    elif sys.argv[1] == "run" and len(sys.argv) == 4: main(*sys.argv[2:])
    elif sys.argv[1] == "run":  # a process for each set, because the network's memory only grows
        [subprocess.run([sys.executable, __file__, "run", s, k], check=True) for k in ("hard", "easy") for s in SCENES]
    else:
        T = report(); best = lambda p: max((m for m in T if m.startswith(p)), key=lambda m: T[m]["auc5"])
        for r in ("OpenMVG", "ALIKED"): print("DASH, views minus", best(r), "%.1f [%.1f, %.1f]" % interval(T, "DASH, views", best(r)))
        report("easy"); report("hard", list(DRONE)); report("hard", [s for s in SCENES if s not in DRONE])
