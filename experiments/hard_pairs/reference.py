"""python reference.py [SCENE ...]   Camera positions of every photo set, worked out twice: from OpenMVG's SIFT matches and from DASH's, both with COLMAP's mapper. No method is scored here.
HARD: folder with ph/<place>/*.jpg (Poly Haven) and the drone flights. OPENMVG: folder with OpenMVG's programs."""
import sys, os, subprocess, pathlib, json, shutil, time
import numpy as np, cv2, pycolmap
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "plugins/colmap"), str(ROOT / "python"), str(ROOT / "experiments/colmap_accurate")]
from dash_colmap import core
H = pathlib.Path(os.environ["HARD"]); BIN = pathlib.Path(os.environ["OPENMVG"]); OUT = H / "ref"
DRONE = {"wietrznia": H / "odm_wietrznia/images", "sheffield_park_3": H.parent / "fly/drone_dataset_sheffield_park_3", "brighton_beach": H.parent / "fly/drone_dataset_brighton_beach/images"}
PLACES = sorted(p for p in (H / "ph").iterdir()); np.random.default_rng(0).shuffle(PLACES); SCENES = {**DRONE, **{p.name: p for p in PLACES[:30]}}  # the first 30 of the shuffled places
def sh(tool, *a):
    p = subprocess.run([str(BIN / f"openMVG_main_{tool}"), *map(str, a)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode: raise RuntimeError(p.stdout[-1500:])
def photos(scene):
    """Copies of at most 2400 pixels, without EXIF: ref/<scene>/im"""
    d = OUT / scene / "im"
    if not d.exists():
        t = d.with_name("im-part"); shutil.rmtree(t, ignore_errors=True); t.mkdir(parents=True)
        for p in sorted(SCENES[scene].iterdir()):
            a = cv2.imread(str(p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) if p.suffix.lower() in (".jpg", ".jpeg") else None
            if a is None: continue
            k = 2400 / max(a.shape[:2]); a = cv2.resize(a, (round(a.shape[1] * k), round(a.shape[0] * k)), interpolation=cv2.INTER_AREA) if k < 1 else a; cv2.imwrite(str(t / (p.stem + ".jpg")), a, [1, 95])
        t.rename(d)
    return d
def pairs_of(scene, names):
    if scene in DRONE:
        from lab import gps, near_pairs
        return [tuple(pathlib.Path(x).stem + ".jpg" for x in p) for p in near_pairs(gps(SCENES[scene]), 20)]
    return [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
def new_db(db, d, names, own):
    """own: every photo has its own focal length, because Poly Haven's photographers zoom. Drones have one camera."""
    db.unlink(missing_ok=True); o = pycolmap.ImageReaderOptions(); o.camera_model = "SIMPLE_RADIAL"; pycolmap.Database.open(db).close(); g = {}
    for n in names: g.setdefault(cv2.imread(str(d / n), 0).shape, []).append(n)
    for v in g.values(): pycolmap.import_images(db, d, pycolmap.CameraMode.PER_IMAGE if own else pycolmap.CameraMode.SINGLE, image_names=v, options=o)
def openmvg_matches(d, names, pairs, m, preset="HIGH"):
    shutil.rmtree(m, ignore_errors=True); m.mkdir(parents=True); sh("SfMInit_ImageListing", "-i", d, "-o", m, "-f", 2000)
    v = {pathlib.Path(x["value"]["ptr_wrapper"]["data"]["filename"]).stem: x["value"]["ptr_wrapper"]["data"]["id_view"] for x in json.load(open(m / "sfm_data.json"))["views"]}
    (m / "pairs.txt").write_text("".join("%d %d\n" % tuple(sorted((v[a[:-4]], v[b[:-4]]))) for a, b in pairs)); s = m / "sfm_data.json"
    sh("ComputeFeatures", "-i", s, "-o", m, "-m", "SIFT", "-p", preset, "-n", 2); sh("ComputeMatches", "-i", s, "-p", m / "pairs.txt", "-o", m / "p.txt"); name = {i: k + ".jpg" for k, i in v.items()}
    q = np.array((m / "p.txt").read_text().split(), np.int64); M = {}; i = 0
    while i < len(q): a, b, c = q[i:i + 3]; M[name[a], name[b]] = q[i + 3:i + 3 + 2 * c].reshape(-1, 2).astype(np.uint32); i += 3 + 2 * c
    return {n: np.loadtxt(m / f"{n[:-4]}.feat", dtype=np.float32, ndmin=2)[:, :4] for n in names}, M
def largest(db, d, out):
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True); o = pycolmap.IncrementalPipelineOptions(); o.random_seed = 0; r = pycolmap.incremental_mapping(db, d, out / "all", o) if (out / "all").mkdir() is None else 0
    if not r: return 0, 0
    r = max(r.values(), key=lambda x: x.num_reg_images()); r.write(str(out)); shutil.rmtree(out / "all"); return r.num_reg_images(), r.compute_mean_reprojection_error()
def run(scene):
    if (OUT / scene).exists(): return  # taken by another process
    d = photos(scene); names = sorted(p.name for p in d.iterdir()); pairs = pairs_of(scene, names); w = OUT / scene; t = time.time()
    if (w / "done.json").exists(): return
    K, M = openmvg_matches(d, names, pairs, w / "mvg"); db = w / "openmvg.db"; new_db(db, d, names, scene not in DRONE); D = pycolmap.Database.open(db); ids = {i.name: i.image_id for i in D.read_all_images()}
    for n in names: D.write_keypoints(ids[n], np.concatenate([K[n][:, :2] + .5, K[n][:, 2:]], 1).astype(np.float32))
    for (a, b), x in M.items(): D.write_matches(ids[a], ids[b], x)
    D.close(); pf = w / "pf.txt"; pf.write_text("".join(f"{a} {b}\n" for a, b in M)); o = pycolmap.TwoViewGeometryOptions(); o.ransac.random_seed = 0; pycolmap.verify_matches(db, pf, o)
    r1 = largest(db, d, w / "sift"); db2 = w / "dash.db"; new_db(db2, d, names, scene not in DRONE); core.run(db2, d, pairs, rotation="any" if scene in DRONE else "upright", camera_model="SIMPLE_RADIAL", single_camera=False); r2 = largest(db2, d, w / "dash")
    shutil.rmtree(w / "mvg"); q = dict(scene=scene, photos=len(names), sift=r1, dash=r2, seconds=round(time.time() - t)); (w / "done.json").write_text(json.dumps(q)); print(json.dumps(q), flush=True)
def again(scene):
    """The same matches with a camera for every photo. For sets that were matched when this script still gave a whole set one camera."""
    w = OUT / scene; d = photos(scene); t = time.time(); r = {}; names = sorted(p.name for p in d.iterdir()); (w / "done.json").unlink(missing_ok=True)
    for old, out in (("openmvg.db", "sift"), ("dash.db", "dash")):
        (w / old).rename(w / "old.db"); new_db(w / old, d, names, True); A, B = pycolmap.Database.open(w / "old.db"), pycolmap.Database.open(w / old); i, j = ({x.name: x.image_id for x in D.read_all_images()} for D in (A, B)); pf = []
        for n in names: B.write_keypoints(j[n], A.read_keypoints(i[n]))
        for a, b in pairs_of(scene, names):
            if A.exists_matches(i[a], i[b]): B.write_matches(j[a], j[b], A.read_matches(i[a], i[b])); pf.append(f"{a} {b}\n")
        A.close(); B.close(); (w / "old.db").unlink(); (w / "pf.txt").write_text("".join(pf)); o = pycolmap.TwoViewGeometryOptions(); o.ransac.random_seed = 0; pycolmap.verify_matches(w / old, w / "pf.txt", o); r[out] = largest(w / old, d, w / out)
    q = dict(scene=scene, photos=len(names), **r, seconds=round(time.time() - t), own_cameras=True); (w / "done.json").write_text(json.dumps(q)); print(json.dumps(q), flush=True)
if __name__ == "__main__":
    f = again if sys.argv[1:2] == ["again"] else run
    for s in sys.argv[2 if f is again else 1:] or SCENES:
        try: f(s)
        except Exception as e: print(s, "FAILED", repr(e)[:400], flush=True)
