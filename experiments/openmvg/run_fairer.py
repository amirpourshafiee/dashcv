"""python run_fairer.py check | time [RUNS] | map | report     By the rule in fairer.md. FLIGHTS and OPENMVG as in run_openmvg.py, which must have been run."""
from run_openmvg import *
import re, collections, dashcv
RES = pathlib.Path(__file__).parent / "results/fairer.jsonl"; SIZE = {1600: W / "small", 2736: W / "half"}; POINTS = (3800, 8192)
def log(**r): print(json.dumps(r), flush=True); open(RES, "a").write(json.dumps(r) + "\n")
def yaw(n): return np.radians(float(re.search(rb'GimbalYawDegree="([-+0-9.]+)"', open(PHOTOS / n, "rb").read(300000))[1]))
def pgm(p):
    b = p.read_bytes(); m = re.match(rb"P5\s(\d+) (\d+)\s255\s", b); return np.frombuffer(b, np.uint8, offset=m.end()).reshape(int(m[2]), int(m[1]))
def dash_run(size, points):
    d = SIZE[size]; [p.read_bytes() for p in d.iterdir()]; t = time.time(); m = dashcv.Matcher(max_keypoints=points); t0 = time.time()
    f = {n: m.extract(pgm(d / (n[:-4] + ".pgm")), -yaw(n)) for n in names}; t1 = time.time(); M = {p: m.match_features(f[p[0]], f[p[1]])[0] for p in pairs}; t2 = time.time()
    return dict(seconds=round(t2 - t, 1), steps=[round(t1 - t0, 1), round(t2 - t1, 1)]), f, M
def mvg_run(size):
    d = SIZE[size]; [p.read_bytes() for p in d.iterdir()]; m = W / f"m-fair-{size}"; shutil.rmtree(m, ignore_errors=True); m.mkdir(); sh("SfMInit_ImageListing", "-i", d, "-o", m, "-f", FOCAL * size / 5472); v = views(m); s = m / "sfm_data.json"
    (m / "pairs.txt").write_text("".join(f"{min(v[a[:-4]], v[b[:-4]])} {max(v[a[:-4]], v[b[:-4]])}\n" for a, b in pairs))
    t = [sh("ComputeFeatures", "-i", s, "-o", m, "-m", "SIFT", "-n", 2), sh("ComputeMatches", "-i", s, "-p", m / "pairs.txt", "-o", m / "putative.bin"), sh("GeometricFilter", "-i", s, "-m", m / "putative.bin", "-g", "f", "-o", m / "matches.f.bin")]
    return dict(seconds=round(sum(t), 1), steps=[round(x, 1) for x in t]), m
def check():
    """Does the compass give the rotation that direct matching finds?"""
    m = dashcv.Matcher(); e = []
    for a, b in pairs[::40]:
        _, _, x, i = m.match(*(pgm(SIZE[1600] / (n[:-4] + ".pgm")) for n in (a, b))); d = lambda q: float(np.degrees(np.remainder(q + np.pi, 2 * np.pi) - np.pi))
        if len(x) >= 50: e.append((d(i["rotation"] - (yaw(b) - yaw(a))), d(i["rotation"] + (yaw(b) - yaw(a))), d(i["rotation"])))
    e = np.array(e); print(len(e), "pairs; off by, one sign:", np.percentile(abs(e[:, 0]), (50, 90, 100)).round(1), "other sign:", np.percentile(abs(e[:, 1]), (50, 90, 100)).round(1), "photos turned more than 90 degrees to each other:", int((abs(e[:, 2]) > 90).sum()))
if __name__ == "__main__" and sys.argv[1] == "check": check()
def fill(db, K, M):
    db.unlink(missing_ok=True); r = pycolmap.ImageReaderOptions(); r.camera_model = "OPENCV"; pycolmap.Database.open(db).close(); pycolmap.import_images(db, folder(True), pycolmap.CameraMode.SINGLE, image_names=names, options=r)
    D = pycolmap.Database.open(db); ids = {i.name: i.image_id for i in D.read_all_images()}; n = 0; pf = []
    for q in names: D.write_keypoints(ids[q], K[q])
    for (a, b), x in M.items():
        if len(x) >= 15: D.write_matches(ids[a], ids[b], x.astype(np.uint32)); pf.append(f"{a} {b}\n"); n += len(x)
    D.close(); (W / "pf.txt").write_text("".join(pf)); o = pycolmap.TwoViewGeometryOptions(); o.ransac.random_seed = 0; pycolmap.verify_matches(db, W / "pf.txt", o); return len(pf), n
def mvg_points(size, m):
    sh("ConvertMatches", "-m", m / "matches.f.bin", "-o", m / "matches.f.txt"); k = 5472 / size; v = {i: s + ".JPG" for s, i in views(m).items()}; K = {}
    for n in names: x = np.loadtxt(m / f"{n[:-4]}.feat", dtype=np.float32, ndmin=2)[:, :3]; K[n] = np.concatenate([(x[:, :2] + .5) * k, x[:, 2:] * k, 0 * x[:, 2:]], 1).astype(np.float32)
    q = np.array((m / "matches.f.txt").read_text().split(), np.int64); M = {}; i = 0
    while i < len(q): a, b, c = q[i:i + 3]; M[v[a], v[b]] = q[i + 3:i + 3 + 2 * c].reshape(-1, 2); i += 3 + 2 * c
    return K, M
if __name__ == "__main__" and sys.argv[1] == "time":
    for i in range(int(sys.argv[2])):
        for size in SIZE:
            r, m = mvg_run(size); log(kind="time", what=f"OpenMVG {size}", **r)
            if i == 0: K, M = mvg_points(size, m); q = fill(W / f"fair-OpenMVG {size}.db", K, M); log(kind="matches", what=f"OpenMVG {size}", points=round(np.mean([len(x) for x in K.values()])), pairs=q[0], matches=q[1])
            for p in POINTS:
                r, f, M = dash_run(size, p); what = f"DASH {size}, {p}"; log(kind="time", what=what, **r)
                if i == 0:
                    k = 5472 / size; K = {n: np.concatenate([(x.xy + .5) * k, x.keypoints["scale"][:, None] * k, 0 * x.xy[:, :1]], 1).astype(np.float32) for n, x in f.items()}
                    q = fill(W / f"fair-{what}.db", K, M); log(kind="matches", what=what, points=round(np.mean([len(x) for x in K.values()])), pairs=q[0], matches=q[1])
if __name__ == "__main__" and sys.argv[1] == "map":
    for db in sorted(W.glob("fair-*.db")):
        what = db.stem[5:]; have = {q["seed"] for q in map(json.loads, open(RES)) if q["kind"] == "map" and q["what"] == what}
        for seed in range(3):
            if seed in have: continue
            out = W / "fair-map"; shutil.rmtree(out, ignore_errors=True); out.mkdir(); t = time.time(); o = pycolmap.IncrementalPipelineOptions(); o.random_seed = seed; o.ba_refine_principal_point = False
            r = max(pycolmap.incremental_mapping(db, folder(True), out, o).values(), key=lambda x: x.num_reg_images()); C = {i.name: i.projection_center() for i in r.images.values() if i.has_pose}
            log(kind="map", what=what, seed=seed, placed=len(C), of=len(names), points=r.num_points3D(), position_m=round(score(C), 5), seconds=round(time.time() - t))
if __name__ == "__main__" and sys.argv[1] == "report":
    L = [json.loads(l) for l in open(RES)]; T = {}
    for w in dict.fromkeys(q["what"] for q in L):
        s = [q["seconds"] for q in L if q["kind"] == "time" and q["what"] == w]; m = [q for q in L if q["kind"] == "map" and q["what"] == w]
        T[w] = np.median(s), 100 * np.mean([q["position_m"] for q in m]), min(q["placed"] for q in m); print(f"{w:18} {T[w][0]:6.1f} s  {sorted(s)}   {T[w][1]:.2f} cm  {[round(100 * q['position_m'], 2) for q in m]}  placed {T[w][2]} of {len(names)}")
    for v in [w for w in T if w.startswith("OpenMVG")]: ok = [w for w in T if w.startswith("DASH") and T[w][0] <= T[v][0] and T[w][1] <= T[v][1] + .4 and T[w][2] == len(names)]; print("at least as good as", v + ":", ok or "none")
