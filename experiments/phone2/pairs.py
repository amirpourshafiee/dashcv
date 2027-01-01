"""PHONE2=folder python pairs.py     Makes results/pairs.json by the rule in README.md: phone videos (WildRGB-D) and a robot in a hall (TUM RGB-D, freiburg2_pioneer_*)."""
import os, sys, json, pathlib, collections, numpy as np, cv2
U = pathlib.Path(os.environ["PHONE2"]) / "data"; OUT = pathlib.Path(__file__).parent / "results/pairs.json"
HALL = [520.9, 521.0, 325.1, 249.7]; HALL_BEND = [.2312, -.7849, -.0033, -.0001, .9172]
def quat(q): x, y, z, w = q; return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def qualify(F, k, scale, least):
    """F: photo, depth, rotation and place of each camera (camera to world). Pairs in which each photo sees at least 20% of the other, from 20 to 50 degrees apart."""
    Z = [cv2.imread(str(U / x[1]), -1) / scale for x in F]; h, w = Z[0].shape; g = np.stack(np.meshgrid(np.arange(8, w, 16), np.arange(8, h, 16)), -1).reshape(-1, 2); ray = np.c_[(g[:, 0] - k[2]) / k[0], (g[:, 1] - k[3]) / k[1], np.ones(len(g))]
    P = [(ray * z[g[:, 1], g[:, 0]][:, None]) @ x[2].T + x[3] for x, z in zip(F, Z)]; ok = [z[g[:, 1], g[:, 0]] > 0 for z in Z]
    def seen(a, b):
        Y = (P[a] - F[b][3]) @ F[b][2]; z = Y[:, 2]; far = np.maximum(z, .1); u = np.where(z > .1, Y[:, 0] / far * k[0] + k[2], -1); v = np.where(z > .1, Y[:, 1] / far * k[1] + k[3], -1); m = ok[a] & (u >= 0) & (u < w) & (v >= 0) & (v < h); d = np.zeros(len(z)); d[m] = Z[b][v[m].astype(int), u[m].astype(int)]
        m &= (d > 0) & (abs(d - z) < .05 * z); x, y = F[a][3] - P[a][m], F[b][3] - P[a][m]; return m.sum() / max(1, ok[a].sum()), np.degrees(np.arccos(np.clip((x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1), -1, 1)))
    out = []
    for a in range(len(F)):
        for b in range(a + 1, len(F)):
            if np.linalg.norm(F[a][3] - F[b][3]) < least: continue
            s, e = seen(a, b)
            if s < .2 or not 20 <= np.median(e) <= 50 or seen(b, a)[0] < .2: continue
            out.append(dict(a=F[a][0], b=F[b][0], angle=round(float(np.median(e)), 1), overlap=round(float(s), 2), K=list(k), R=(F[b][2].T @ F[a][2]).tolist(), t=(F[b][2].T @ (F[a][3] - F[b][3])).tolist()))
    return out
def main():
    g = np.random.default_rng(0); out = []; none = 0
    for d in sorted((U / "wildfull").glob("*/scenes/*")):
        m = json.load(open(d / "metadata")); K = m["K"]; k = [K[0], K[4], K[6], K[7]]; pose = {int(float(l[0])): np.array(l[1:17], float).reshape(4, 4) for l in map(str.split, open(d / "cam_poses.txt")) if l}
        F = [(str(f.relative_to(U)), str((d / "depth" / f.name).relative_to(U)), pose[int(f.stem)][:3, :3], pose[int(f.stem)][:3, 3]) for f in sorted((d / "rgb").glob("*.png"))]; Q = qualify(F, k, 1000., .1); none += not Q
        for i in g.permutation(len(Q))[:2]: out.append(dict(set="phone", group=d.parts[-3] + "/" + d.name, size=[m["w"], m["h"]], bend=None, **Q[i]))
    print("phone videos without any pair that qualifies", none)
    for s in ("pioneer_slam", "pioneer_slam2", "pioneer_360"):
        d = U / "tum" / ("rgbd_dataset_freiburg2_" + s); rd = lambda f: [l.split() for l in open(d / f) if l[0] != "#"]; dep, gt = rd("depth.txt"), np.array(rd("groundtruth.txt"), float); td = np.array([float(x[0]) for x in dep]); F, last = [], -9e9
        for t, f in rd("rgb.txt"):
            t = float(t); i, j = abs(td - t).argmin(), abs(gt[:, 0] - t).argmin()
            if t - last < 1 or abs(td[i] - t) > .02 or abs(gt[j, 0] - t) > .01: continue
            last = t; r = d.relative_to(U); F.append((f"{r}/{f}", f"{r}/{dep[i][1]}", quat(gt[j, 4:] / np.linalg.norm(gt[j, 4:])), gt[j, 1:4]))
        Q = qualify(F, HALL, 5000., .3); print(s, len(F), "photos", len(Q), "pairs that qualify")
        for i in g.permutation(len(Q))[:50]: out.append(dict(set="hall", group=s, size=[640, 480], bend=HALL_BEND, **Q[i]))
    json.dump(out, open(OUT, "w")); print(collections.Counter(p["set"] for p in out))
    for s in ("phone", "hall"): print(s, "angle", np.percentile([p["angle"] for p in out if p["set"] == s], [0, 25, 50, 75, 100]))
if __name__ == "__main__": main()
