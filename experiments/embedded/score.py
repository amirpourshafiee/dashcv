"""EMBEDDED=folder LOMA=.../src python score.py run METHOD | times | report     By the rule in README.md, with the code and scores of ../phone2/score.py."""
import collections, json, os, pathlib, sys, time, numpy as np, cv2
os.environ["PHONE2"] = os.environ["EMBEDDED"]; HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE.parent / "phone2")); import score as S
S.P = json.load(open(HERE / "results/pairs.json")); S.FILE = HERE / "results/scores.jsonl"; SETS = ("phone", "rooms"); old = S.matcher; OURS = "DASH, embedded"
METHODS = [OURS, "DASH, views", "DASH, one look", "DASH, everything on", "ORB", "SIFT", "XFeat quick", "XFeat + LighterGlue 1024", "XFeat + LighterGlue 2048", "LoMa-B64, pico", "LoMa-B64, nano", "LoMa-B64, micro"]
def matcher(name):
    gray = lambda i: cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)
    if name == OURS: import dashcv; m = dashcv.Matcher(threads=2, fast=1, grow=1, views=1, adaptive=1); return lambda a, b: m.match(gray(a), gray(b))[3]["points"]
    if name == "ORB":  # as in the engine's ETH3D test: as many points as DASH may use, ratio 0.9
        o = cv2.ORB_create(8192, fastThreshold=5); bf = cv2.BFMatcher(cv2.NORM_HAMMING); cv2.setNumThreads(2)
        def f(a, b):
            (k, d), (l, e) = (o.detectAndCompute(gray(i), None) for i in (a, b))
            if d is None or e is None or min(len(k), len(l)) < 8: return np.zeros((0, 2)), np.zeros((0, 2))
            back = {m.queryIdx: m.trainIdx for m in bf.match(e, d)}; g = [q[0] for q in bf.knnMatch(d, e, k=2) if len(q) == 2 and q[0].distance < .9 * q[1].distance and back.get(q[0].trainIdx) == q[0].queryIdx]; return np.array([k[m.queryIdx].pt for m in g]).reshape(-1, 2), np.array([l[m.trainIdx].pt for m in g]).reshape(-1, 2)
        return f
    return old(name)
S.matcher = matcher
def run(name):
    if "check" not in name: return S.run(name)
    done = {(r["method"], r["i"]) for r in map(json.loads, open(S.FILE))} if S.FILE.exists() else set(); f = matcher(name)
    for i in [i for s in SETS for i in np.random.default_rng(1).permutation([i for i, p in enumerate(S.P) if p["set"] == s])[:40].tolist()]:
        if (name, i) in done: continue
        x, y = f(*(cv2.imread(str(S.U / "data" / S.P[i][k])) for k in "ab")); open(S.FILE, "a").write(json.dumps(dict(method=name, i=i, set=S.P[i]["set"], group=S.P[i]["group"], seconds=0, matches=len(x), errors=S.errors(S.P[i], x, y))) + "\n")
def times():
    """Every method on every pair, side by side, nothing else running. The better of two runs per pair."""
    M = {m: matcher(m) for m in METHODS}; T = {m: [] for m in METHODS}
    for i, p in enumerate(S.P):
        I = [cv2.imread(str(S.U / "data" / p[k])) for k in "ab"]
        for m, f in M.items():
            if i == 0: f(*I)
            q = []
            for _ in range(2): t = time.time(); f(*I); q.append(1000 * (time.time() - t))
            T[m].append(round(min(q), 2))
        json.dump(T, open(HERE / "results/times.json", "w"))
def report():
    L = [json.loads(l) for l in open(S.FILE)]; T = json.load(open(HERE / "results/times.json")) if (HERE / "results/times.json").exists() else {}; g = np.random.default_rng(0)
    for s in SETS:
        ids = [i for i, p in enumerate(S.P) if p["set"] == s]; c = np.array([r["errors"] for r in L if r["method"] == "LoMa-B check" and r["set"] == s]); print(f"\n{s}: {len(ids)} pairs. Truth check, LoMa-B: {100 * max((c < 5).mean(0)):.0f}% of {len(c)} cameras within 5 degrees" if len(c) else s)
        E = {m: np.array([q[i] for i in ids]) for m in METHODS for q in [{r["i"]: r["errors"] for r in L if r["method"] == m}] if all(i in q for i in ids)}; units = collections.defaultdict(list)
        for n, i in enumerate(ids): units[S.P[i]["group"] if s == "phone" else i].append(n)
        units = list(units.values()); draws = [np.concatenate([units[j] for j in g.integers(len(units), size=len(units))]) for _ in range(2000)]; base = {OURS: [S.best(E[OURS][k]) for k in draws]}
        for m in E:
            d = [a - S.best(E[m][k]) for a, k in zip(base[OURS], draws)]; t = np.array(T[m])[ids] if len(T.get(m, [])) == len(S.P) else np.array([np.nan])
            print(f"  {m:26} AUC@5 {S.best(E[m]):5.1f}   within 5 degrees {100 * max((E[m] < 5).mean(0)):3.0f}%   mean {t.mean():6.0f} ms, middle {np.median(t):6.0f}" + (f"   embedded minus it {S.best(E[OURS]) - S.best(E[m]):+5.1f} [{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]" if m != OURS else ""))
    if T and len(T[OURS]) == len(S.P): print("\nmean time over all pairs:", {m: round(float(np.mean(t))) for m, t in T.items()})
if __name__ == "__main__": run(sys.argv[2]) if sys.argv[1] == "run" else times() if sys.argv[1] == "times" else report()
