"""EMBEDDED=folder python pairs.py     Makes results/pairs.json by the rule in README.md: phone videos (WildRGB-D) and indoor recordings (TUM RGB-D) that no earlier test or tuning used."""
import collections, json, os, pathlib, sys, numpy as np
os.environ["PHONE2"] = os.environ["EMBEDDED"]; HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE.parent / "phone2")); import pairs as before
U = before.U; ROOMS = {"freiburg3_cabinet": ([535.4, 539.2, 320.1, 247.6], None), "freiburg3_large_cabinet": ([535.4, 539.2, 320.1, 247.6], None), "freiburg3_teddy": ([535.4, 539.2, 320.1, 247.6], None), "freiburg2_large_no_loop": (before.HALL, before.HALL_BEND), "freiburg2_large_with_loop": (before.HALL, before.HALL_BEND)}
g = np.random.default_rng(0); out = []; none = 0; old = {(p["group"]) for p in json.load(open(HERE.parent / "phone2/results/pairs.json"))}
for d in sorted((U / "wildfull").glob("*/scenes/*")):
    m = json.load(open(d / "metadata")); K = m["K"]; k = [K[0], K[4], K[6], K[7]]; pose = {int(float(l[0])): np.array(l[1:17], float).reshape(4, 4) for l in map(str.split, open(d / "cam_poses.txt")) if l}; name = d.parts[-3] + "/" + d.name; assert name not in old
    F = [(str(f.relative_to(U)), str((d / "depth" / f.name).relative_to(U)), pose[int(f.stem)][:3, :3], pose[int(f.stem)][:3, 3]) for f in sorted((d / "rgb").glob("*.png"))]; Q = before.qualify(F, k, 1000., .1); none += not Q
    for i in g.permutation(len(Q))[:2]: out.append(dict(set="phone", group=name, size=[m["w"], m["h"]], bend=None, **Q[i]))
print("phone videos without any pair that qualifies", none)
for s, (k, bend) in ROOMS.items():
    d = U / "tum" / ("rgbd_dataset_" + s); rd = lambda f: [l.split() for l in open(d / f) if l[0] != "#"]; dep, gt = rd("depth.txt"), np.array(rd("groundtruth.txt"), float); td = np.array([float(x[0]) for x in dep]); F, last = [], -9e9
    for t, f in rd("rgb.txt"):
        t = float(t); i, j = abs(td - t).argmin(), abs(gt[:, 0] - t).argmin()
        if t - last < 1 or abs(td[i] - t) > .02 or abs(gt[j, 0] - t) > .01: continue
        last = t; r = d.relative_to(U); F.append((f"{r}/{f}", f"{r}/{dep[i][1]}", before.quat(gt[j, 4:] / np.linalg.norm(gt[j, 4:])), gt[j, 1:4]))
    Q = before.qualify(F, k, 5000., .3); print(s, len(F), "photos", len(Q), "pairs that qualify")
    for i in g.permutation(len(Q))[:40]: out.append(dict(set="rooms", group=s, size=[640, 480], bend=bend, **Q[i]))
json.dump(out, open(HERE / "results/pairs.json", "w")); print(collections.Counter(p["set"] for p in out))
