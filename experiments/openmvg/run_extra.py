"""python run_extra.py   Not part of the rule, added after its result was known. DASH with about as many points as OpenMVG finds, and OpenMVG on photos of half size. Run run_openmvg.py first."""
from run_openmvg import *
n = 3800; db = W / f"dash-{n}.db"; db.unlink(missing_ok=True); [(PHOTOS / p).read_bytes() for p in names]; t = time.time()
r = core.run(db, folder(True), pairs, rotation="any", camera_model="OPENCV", single_camera=True, max_keypoints=n); log(kind="time", what=f"DASH, {n} points", seconds=round(time.time() - t, 1), **r)
d = W / "half"; m = W / "m-half"; d.mkdir(exist_ok=True); shutil.rmtree(m, ignore_errors=True); m.mkdir()
for p in names:
    a, _ = core.read_gray(PHOTOS / p, 2736); open(d / (p[:-4] + ".pgm"), "wb").write(b"P5\n%d %d\n255\n" % (a.shape[1], a.shape[0]) + a.tobytes())
sh("SfMInit_ImageListing", "-i", d, "-o", m, "-f", FOCAL / 2); v = views(m); s = m / "sfm_data.json"
(m / "pairs.txt").write_text("".join(f"{min(v[a[:-4]], v[b[:-4]])} {max(v[a[:-4]], v[b[:-4]])}\n" for a, b in pairs))
t = [sh("ComputeFeatures", "-i", s, "-o", m, "-m", "SIFT", "-n", 2), sh("ComputeMatches", "-i", s, "-p", m / "pairs.txt", "-o", m / "putative.bin"), sh("GeometricFilter", "-i", s, "-m", m / "putative.bin", "-g", "f", "-o", m / "matches.f.bin")]
log(kind="time", what="OpenMVG, half size", seconds=round(sum(t), 1), steps=[round(x, 1) for x in t])
colmap_map(f"DASH, {n} points", db)
sh("ConvertMatches", "-m", m / "matches.f.bin", "-o", m / "matches.f.txt"); name = {i: q + ".JPG" for q, i in v.items()}; q = [int(x) for x in (m / "matches.f.txt").read_text().split()]; M = {}; i = 0
while i < len(q): a, b, c = q[i:i + 3]; M[name[a], name[b]] = np.array(q[i + 3:i + 3 + 2 * c], np.uint32).reshape(-1, 2); i += 3 + 2 * c
db = W / "mvg-half.db"; db.unlink(missing_ok=True); r = pycolmap.ImageReaderOptions(); r.camera_model = "OPENCV"; pycolmap.Database.open(db).close(); pycolmap.import_images(db, folder(True), pycolmap.CameraMode.SINGLE, image_names=names, options=r)
D = pycolmap.Database.open(db); ids = {i.name: i.image_id for i in D.read_all_images()}
for p in names:
    x = np.loadtxt(m / f"{p[:-4]}.feat", dtype=np.float32, ndmin=2)[:, :3]; D.write_keypoints(ids[p], np.concatenate([(x[:, :2] + .5) * 2, x[:, 2:] * 2, 0 * x[:, 2:]], 1).astype(np.float32))
for (a, b), x in M.items(): D.write_matches(ids[a], ids[b], x)
D.close(); pf = W / "pf.txt"; pf.write_text("".join(f"{a} {b}\n" for a, b in M)); o = pycolmap.TwoViewGeometryOptions(); o.ransac.random_seed = 0; pycolmap.verify_matches(db, pf, o)
log(kind="matches", what="OpenMVG, half size", pairs=len(M), after_openmvg_filter=sum(map(len, M.values())), after_colmap_check=sum(map(len, read_db(db)[1].values()))); colmap_map("OpenMVG, half size", db)
