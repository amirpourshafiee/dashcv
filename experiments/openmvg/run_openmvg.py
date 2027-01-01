"""python run_openmvg.py time|map [RUNS]   Set FLIGHTS (folder with the flights) and OPENMVG (folder with OpenMVG's programs).
time: DASH, OpenMVG at 1600 pixels and, once, OpenMVG on the full photos, in turn. map: reconstructs from the last matches of each.
LIMIT=n uses only the first n photos, to try the script."""
import sys, os, subprocess, pathlib, time, json, shutil
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/colmap_accurate"))
from lab import *
BIN = pathlib.Path(os.environ["OPENMVG"]); LIMIT = int(os.environ.get("LIMIT", 0)); PHOTOS = F / "odm_data_helenenschacht/images"
W = F / ("work-openmvg" + (f"-{LIMIT}" if LIMIT else "")); W.mkdir(exist_ok=True)
LOG = (W if LIMIT else pathlib.Path(__file__).parent / "results") / "runs.jsonl"
pos = gps(PHOTOS)
if LIMIT: pos = {k: pos[k] for k in sorted(pos)[:LIMIT]}
names = sorted(pos); pairs = near_pairs(pos, 10); FOCAL = 3648.0  # pixels, 8.8 mm lens on a 13.2 mm sensor
def log(**r): print(json.dumps(r), flush=True); open(LOG, "a").write(json.dumps(r) + "\n")
def sh(tool, *a):
    t = time.time(); p = subprocess.run([str(BIN / f"openMVG_main_{tool}"), *map(str, a)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    open(W / "openmvg.log", "a").write(p.stdout)
    if p.returncode: raise RuntimeError(p.stdout[-2000:])
    return time.time() - t
def folder(full):
    """The photos for OpenMVG: hard links to the full ones, or grey uncompressed ones of 1600 pixels, made with the plugin's filter."""
    d = W / ("full" if full else "small"); d.mkdir(exist_ok=True)
    for n in names:
        if full: (d / n).exists() or os.link(PHOTOS / n, d / n)
        elif not (d / (n[:-4] + ".pgm")).exists():
            a, _ = core.read_gray(PHOTOS / n, 1600); open(d / (n[:-4] + ".pgm"), "wb").write(b"P5\n%d %d\n255\n" % (a.shape[1], a.shape[0]) + a.tobytes())
    return d
def views(m): return {pathlib.Path(v["value"]["ptr_wrapper"]["data"]["filename"]).stem: v["value"]["ptr_wrapper"]["data"]["id_view"] for v in json.load(open(m / "sfm_data.json"))["views"]}
def openmvg(full):
    d = folder(full); m = W / ("m-full" if full else "m-small"); shutil.rmtree(m, ignore_errors=True); m.mkdir()
    for p in d.iterdir(): p.read_bytes()  # from memory, not disk
    sh("SfMInit_ImageListing", "-i", d, "-o", m, "-f", FOCAL * (1 if full else 1600 / 5472)); v = views(m)
    (m / "pairs.txt").write_text("".join(f"{min(v[a[:-4]], v[b[:-4]])} {max(v[a[:-4]], v[b[:-4]])}\n" for a, b in pairs)); s = m / "sfm_data.json"
    t = [sh("ComputeFeatures", "-i", s, "-o", m, "-m", "SIFT", "-n", 2), sh("ComputeMatches", "-i", s, "-p", m / "pairs.txt", "-o", m / "putative.bin"), sh("GeometricFilter", "-i", s, "-m", m / "putative.bin", "-g", "f", "-o", m / "matches.f.bin")]
    k = sum(sum(1 for _ in open(m / f"{pathlib.Path(n).stem}.feat")) for n in names)
    log(kind="time", what="OpenMVG, " + ("full photos" if full else "1600 pixels"), photos=len(names), pairs=len(pairs), seconds=round(sum(t), 1), steps=[round(x, 1) for x in t], keypoints=k)
def dash():
    for n in names: (PHOTOS / n).read_bytes()
    db = W / "dash.db"; db.unlink(missing_ok=True); t = time.time()
    r = core.run(db, folder(True), pairs, rotation="any", camera_model="OPENCV", single_camera=True)
    log(kind="time", what="DASH", seconds=round(time.time() - t, 1), **{k: v for k, v in r.items()})
if __name__ == "__main__" and sys.argv[1] == "time":
    folder(False); folder(True)
    for i in range(int(sys.argv[2])): dash(); openmvg(False)
    openmvg(True)
def read_openmvg(full):
    """Keypoints and matches in COLMAP's form: photo names, pixels of the full photo."""
    m = W / ("m-full" if full else "m-small"); sh("ConvertMatches", "-m", m / "matches.f.bin", "-o", m / "matches.f.txt")
    k = 1 if full else 5472 / 1600; K = {n: np.loadtxt(m / f"{n[:-4]}.feat", dtype=np.float32, ndmin=2)[:, :3] for n in names}
    K = {n: np.concatenate([(x[:, :2] + .5) * k, x[:, 2:] * k, 0 * x[:, 2:]], 1).astype(np.float32) for n, x in K.items()}; name = {i: s + ".JPG" for s, i in views(m).items()}
    t = np.fromstring((m / "matches.f.txt").read_text(), sep=" ", dtype=np.int64); M = {}; i = 0
    while i < len(t): a, b, n = t[i:i + 3]; M[name[a], name[b]] = t[i + 3:i + 3 + 2 * n].reshape(-1, 2).astype(np.uint32); i += 3 + 2 * n
    return K, M
def score(C): n = sorted(C); P = np.array([C[i] for i in n]); Q = np.array([pos[i] for i in n]); c, R, t = align(P, Q); return float(np.sqrt((((c * P @ R.T + t) - Q) ** 2).sum(1).mean()))
def colmap_map(what, db):
    for seed in range(3):
        out = W / f"{db.stem}-{seed}"; shutil.rmtree(out, ignore_errors=True); out.mkdir(); t = time.time()
        o = pycolmap.IncrementalPipelineOptions(); o.random_seed = seed; o.ba_refine_principal_point = False
        m = max(pycolmap.incremental_mapping(db, folder(True), out, o).values(), key=lambda r: r.num_reg_images()); C = {i.name: i.projection_center() for i in m.images.values() if i.has_pose}
        log(kind="map", mapper="COLMAP", what=what, seed=seed, placed=len(C), of=len(names), points=m.num_points3D(), track=round(m.compute_mean_track_length(), 2), position_m=score(C), seconds=round(time.time() - t))
def openmvg_map(what, m, matches):
    out = m / "sfm"; shutil.rmtree(out, ignore_errors=True); out.mkdir()
    t = sh("SfM", "-i", m / "sfm_data.json", "-m", m, "-M", matches, "-o", out, "-s", "INCREMENTAL")
    sh("ConvertSfM_DataFormat", "-i", out / "sfm_data.bin", "-o", out / "s.json", "-V", "-I", "-E"); d = json.load(open(out / "s.json")); v = {i: s + ".JPG" for s, i in views(m).items()}
    e = {x["value"]["ptr_wrapper"]["data"]["id_view"]: x["value"]["ptr_wrapper"]["data"]["id_pose"] for x in d["views"]}; c = {x["key"]: x["value"]["center"] for x in d["extrinsics"]}; C = {v[i]: np.array(c[p]) for i, p in e.items() if p in c}
    log(kind="map", mapper="OpenMVG", what=what, placed=len(C), of=len(names), position_m=score(C), seconds=round(t))
def read_db(db):
    d = pycolmap.Database.open(db); ids = {i.name: i.image_id for i in d.read_all_images()}; K = {n: np.asarray(d.read_keypoints(i)) for n, i in ids.items()}; M = {}
    for a, b in pairs:
        if d.exists_two_view_geometry(ids[a], ids[b]):
            g = np.asarray(d.read_two_view_geometry(ids[a], ids[b]).inlier_matches)
            if len(g): M[a, b] = g
    d.close(); return K, M
if __name__ == "__main__" and sys.argv[1] == "map":
    for full in (False, True):
        what = "OpenMVG, " + ("full photos" if full else "1600 pixels"); K, M = read_openmvg(full); db = W / ("mvg-full.db" if full else "mvg-small.db"); db.unlink(missing_ok=True)
        r = pycolmap.ImageReaderOptions(); r.camera_model = "OPENCV"; pycolmap.Database.open(db).close(); pycolmap.import_images(db, folder(True), pycolmap.CameraMode.SINGLE, image_names=names, options=r)
        d = pycolmap.Database.open(db); ids = {i.name: i.image_id for i in d.read_all_images()}
        for n in names: d.write_keypoints(ids[n], K[n])
        for (a, b), x in M.items(): d.write_matches(ids[a], ids[b], x)
        d.close(); pf = W / "pf.txt"; pf.write_text("".join(f"{a} {b}\n" for a, b in M)); o = pycolmap.TwoViewGeometryOptions(); o.ransac.random_seed = 0; pycolmap.verify_matches(db, pf, o)
        log(kind="matches", what=what, pairs=len(M), after_openmvg_filter=sum(map(len, M.values())), after_colmap_check=sum(map(len, read_db(db)[1].values())))
        openmvg_map(what, W / ("m-full" if full else "m-small"), W / ("m-full" if full else "m-small") / "matches.f.bin"); colmap_map(what, db)
    K, M = read_db(W / "dash.db"); src = W / "m-small"; m = W / "m-dash"; shutil.rmtree(m, ignore_errors=True); m.mkdir()  # DASH's points in OpenMVG's files
    [shutil.copy(src / f, m / f) for f in ("sfm_data.json", "image_describer.json")]; v = views(m); k = 1600 / 5472
    for n in names: np.savetxt(m / f"{n[:-4]}.feat", np.concatenate([K[n][:, :2] * k - .5, K[n][:, 2:3] * k, 0 * K[n][:, :1]], 1), fmt="%.4f"); shutil.copy(src / f"{n[:-4]}.desc", m)
    with open(m / "matches.f.txt", "w") as f:
        for (a, b), x in M.items():
            i, j = v[a[:-4]], v[b[:-4]]; i, j, x = (i, j, x) if i < j else (j, i, x[:, ::-1]); f.write(f"{i} {j}\n{len(x)}\n"); np.savetxt(f, x, fmt="%d")
    openmvg_map("DASH", m, m / "matches.f.txt"); colmap_map("DASH", W / "dash.db")
