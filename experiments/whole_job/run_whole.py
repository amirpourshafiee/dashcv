"""python run_whole.py run [RUNS] | report     By the rule in README.md. FLIGHTS: folder of the flights. WATERBURY: its photos. OPENMVG: folder with OpenMVG's programs.
ONLY=1: the first flight alone. LOG=quick_import.jsonl: the runs after the plugin stopped decoding photos to add them."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from choose_thin import *
from dash_colmap import importing
LOG = pathlib.Path(__file__).parent / "results" / os.environ.get("LOG", "whole.jsonl"); BIN = pathlib.Path(os.environ["OPENMVG"]); SETS = {"helenenschacht": F / "odm_data_helenenschacht/images", "waterbury": pathlib.Path(os.environ["WATERBURY"])}
def sh(tool, *a):
    p = subprocess.run([str(BIN / f"openMVG_main_{tool}"), *map(str, a)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode: raise RuntimeError(p.stdout[-1500:])
def dash(d, names, pairs, db, pf):
    r = subprocess.run([sys.executable, "-m", "dash_colmap", "--database", db, "--images", d, "--pairs", pf, "--rotation", "any", "--thin", "500", "--single-camera", "--camera-model", "OPENCV"], env={**os.environ, "PYTHONPATH": f"{ROOT}/python:{ROOT}/plugins/colmap"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode: raise RuntimeError(r.stdout[-1500:])
def openmvg(size):
    def f(d, names, pairs, db, pf):
        s = W / "mvg-photos"; m = W / "mvg"; [shutil.rmtree(x, ignore_errors=True) or x.mkdir() for x in (s, m)]; scale = {}
        def small(n): a, scale[n] = core.read_gray(d / n, size or max(dims[n]) // 2); open(s / (pathlib.Path(n).stem + ".pgm"), "wb").write(b"P5\n%d %d\n255\n" % a.shape[::-1] + a.tobytes())
        with ThreadPoolExecutor(2) as e: list(e.map(small, names))
        sh("SfMInit_ImageListing", "-i", s, "-o", m, "-f", 1000); v = {pathlib.Path(x["value"]["ptr_wrapper"]["data"]["filename"]).stem: x["value"]["ptr_wrapper"]["data"]["id_view"] for x in json.load(open(m / "sfm_data.json"))["views"]}; S = lambda n: v[pathlib.Path(n).stem]
        (m / "pairs.txt").write_text("".join("%d %d\n" % tuple(sorted((S(a), S(b)))) for a, b in pairs)); j = m / "sfm_data.json"
        sh("ComputeFeatures", "-i", j, "-o", m, "-m", "SIFT", "-n", 2); sh("ComputeMatches", "-i", j, "-p", m / "pairs.txt", "-o", m / "putative.bin"); sh("GeometricFilter", "-i", j, "-m", m / "putative.bin", "-g", "f", "-o", m / "f.txt")
        o = pycolmap.ImageReaderOptions(); o.camera_model = "OPENCV"; pycolmap.Database.open(db).close(); importing.quick(db, d, pycolmap.CameraMode.SINGLE, o) or pycolmap.import_images(db, d, pycolmap.CameraMode.SINGLE, image_names=names, options=o); D = pycolmap.Database.open(db); ids = {i.name: i.image_id for i in D.read_all_images()}; name = {S(n): n for n in names}
        for n in names: x = np.fromstring((m / f"{pathlib.Path(n).stem}.feat").read_text(), sep=" ", dtype=np.float32).reshape(-1, 4); k = np.array(scale[n]); D.write_keypoints(ids[n], np.concatenate([(x[:, :2] + .5) * k, x[:, 2:3] * k.mean(), 0 * x[:, :1]], 1).astype(np.float32))
        q = np.fromstring((m / "f.txt").read_text(), sep=" ", dtype=np.int64); i = 0; L = []
        while i < len(q): a, b, c = q[i:i + 3]; D.write_matches(ids[name[a]], ids[name[b]], q[i + 3:i + 3 + 2 * c].reshape(-1, 2).astype(np.uint32)); L.append(f"{name[a]} {name[b]}\n"); i += 3 + 2 * c
        D.close(); g = W / "f-pairs.txt"; g.write_text("".join(L)); pycolmap.verify_matches(db, g)
    return f
HOW = {"DASH": dash, "OpenMVG 1600": openmvg(1600), "OpenMVG half size": openmvg(0)}
if __name__ == "__main__" and sys.argv[1] == "run":
    from PIL import Image
    done = {(q["flight"], q["what"], q["seed"]) for q in map(json.loads, open(LOG))} if LOG.exists() else set()
    for seed in range(int(sys.argv[2])):
        for flight, d in list(SETS.items())[: int(os.environ.get("ONLY", 2))]:
            pos = gps(d); names = sorted(pos); dims = {n: Image.open(d / n).size for n in names}; pairs = near_pairs(pos, 10); pf = W / "pairs.txt"; pf.write_text("".join(f"{a} {b}\n" for a, b in pairs))
            for what, f in HOW.items():
                if (flight, what, seed) in done: continue
                [(d / n).read_bytes() for n in names]; db = W / "whole.db"; db.unlink(missing_ok=True); t = time.time(); f(d, names, pairs, db, pf); t1 = time.time()
                out = W / "whole"; shutil.rmtree(out, ignore_errors=True); out.mkdir(); o = pycolmap.IncrementalPipelineOptions(); o.random_seed = seed; o.ba_refine_principal_point = False; m = max(pycolmap.incremental_mapping(db, d, out, o).values(), key=lambda x: x.num_reg_images()); t2 = time.time()
                C = {i.name: i.projection_center() for i in m.images.values() if i.has_pose}; D = pycolmap.Database.open(db); q = dict(flight=flight, what=what, seed=seed, total=round(t2 - t, 1), matching=round(t1 - t, 1), mapping=round(t2 - t1, 1), placed=len(C), of=len(names), pairs=D.num_verified_image_pairs(), matches=D.num_inlier_matches(), points=m.num_points3D(), track=round(m.compute_mean_track_length(), 2), error_cm=round(100 * off(C, pos), 2)); D.close(); print(json.dumps(q), flush=True); open(LOG, "a").write(json.dumps(q) + "\n")
if __name__ == "__main__" and sys.argv[1] == "report":
    L = [json.loads(l) for l in open(LOG)]; wins = 0
    for flight in sorted({q["flight"] for q in L}):
        T = {}
        for what in HOW: X = [q for q in L if q["flight"] == flight and q["what"] == what]; T[what] = float(np.median([q["total"] for q in X])), float(np.mean([q["error_cm"] for q in X])), min(q["placed"] for q in X); print(f"{flight:15} {what:18} {T[what][0]:6.1f} s  {sorted(q['total'] for q in X)}  matching {np.median([q['matching'] for q in X]):.0f} mapping {np.median([q['mapping'] for q in X]):.0f}  {T[what][1]:.2f} cm {[q['error_cm'] for q in X]}  placed {T[what][2]} of {X[0]['of']}")
        for what in list(HOW)[1:]: a, b = T["DASH"], T[what]; ok = a[0] <= b[0] and a[1] <= b[1] + max(.4, .05 * b[1]) and a[2] >= b[2]; wins += ok; print("   DASH against", what + ":", "wins" if ok else "does not win")
    print(wins, "wins")
