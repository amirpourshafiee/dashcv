"""python choose_thin.py     How many matches does mapping need? On three flights that the test does not use. FLIGHTS: folder of the flights."""
import sys, os, pathlib, time, json, shutil
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "experiments/colmap_accurate")]
from lab import *
LOG = pathlib.Path(__file__).parent / "results/choose_thin.jsonl"; W = F / "work-whole"; W.mkdir(exist_ok=True)
SETS = {"caliterra": F / "odm_data_caliterra/images", "aukerman": F / "odm_data_aukerman/images", "sheffield_park_3": F / "sheffield3"}  # the last: only its photos
def off(C, D): n = sorted(set(C) & set(D)); P, Q = (np.array([X[i] for i in n]) for X in (C, D)); c, R, t = align(P, Q); return float(np.linalg.norm(c * P @ R.T + t - Q, axis=1).mean())
if __name__ == "__main__":
    for name in sys.argv[1:] or SETS:
        d = SETS[name]
        pos = gps(d); pairs = [p for p in near_pairs(pos, 10)]; full = None
        for thin, fast in ((0, 0), (1000, 0), (500, 0), (500, 1), (250, 0)):

            db = W / "choose.db"; db.unlink(missing_ok=True); t = time.time(); r = core.run(db, d, pairs, rotation="any", camera_model="OPENCV", single_camera=True, thin=thin, fast=fast); t1 = time.time() - t
            for seed in range(2 if thin == 0 else 1):
                out = W / "choose"; shutil.rmtree(out, ignore_errors=True); out.mkdir(); t = time.time(); o = pycolmap.IncrementalPipelineOptions(); o.random_seed = seed; o.ba_refine_principal_point = False
                m = max(pycolmap.incremental_mapping(db, d, out, o).values(), key=lambda x: x.num_reg_images()); C = {i.name: i.projection_center() for i in m.images.values() if i.has_pose}
                scale = 1.0
                if full is None:  # in metres, by the photos' GPS
                    n = sorted(set(C) & set(pos)); c, R, s = align(np.array([C[i] for i in n]), np.array([pos[i] for i in n])); full = {i: c * R @ C[i] + s for i in C}
                q = dict(flight=name, thin=thin, fast=fast, seed=seed, matching=round(t1, 1), mapping=round(time.time() - t, 1), placed=len(C), of=len(pos), matches=r["matches"], verified_pairs=r["verified_pairs"], points=m.num_points3D(), track=round(m.compute_mean_track_length(), 2), compass=r["compass"], from_all_matches_m=round(off(C, full), 3), from_gps_m=round(off(C, pos), 3)); print(json.dumps(q), flush=True); open(LOG, "a").write(json.dumps(q) + "\n")
