"""python check_xfeat.py XFEAT_CLONE MODELS UNSEEN     Do the ONNX files give what the authors' code gives? On 20 of the indoor pairs of experiments/unseen."""
import sys, json, time, pathlib, numpy as np, cv2, torch, onnxruntime as o
sys.path.insert(0, sys.argv[1]); from modules.xfeat import XFeat; from modules.lighterglue import LighterGlue
M, U = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]); torch.set_grad_enabled(False); torch.set_num_threads(2); so = o.SessionOptions(); so.intra_op_num_threads = 2
E, L = (o.InferenceSession(str(M / f), so, providers=["CPUExecutionProvider"]) for f in ("xfeat.onnx", "lighterglue.onnx")); X, G = XFeat(), LighterGlue()
P = [p for p in json.load(open(pathlib.Path(__file__).parents[3] / "experiments/unseen/results/pairs.json")) if p["set"] == "TUM"][::7][:20]; R = []
for p in P:
    I = [cv2.imread(str(U / p[k]))[..., ::-1].copy() for k in "ab"]; t = time.time(); d = [X.detectAndCompute(X.parse_input(i), top_k=4096)[0] for i in I]
    m = G(dict(keypoints0=d[0]["keypoints"][None], keypoints1=d[1]["keypoints"][None], descriptors0=d[0]["descriptors"][None], descriptors1=d[1]["descriptors"][None], image_size0=torch.tensor([[640, 480]]), image_size1=torch.tensor([[640, 480]])))["matches"][0]; t1 = time.time()
    f = []
    for i in I: k, e, s = E.run(None, dict(image=i.astype(np.float32).mean(2)[None, None])); f.append((k[s > 0], e[s > 0]))
    t2 = time.time(); j = L.run(None, dict(pa=f[0][0], da=f[0][1], pb=f[1][0], db=f[1][1]))[0]; t3 = time.time()
    A = {(*map(round, d[0]["keypoints"][a].tolist()), *map(round, d[1]["keypoints"][b].tolist())) for a, b in m.tolist()}; B = {(*map(round, f[0][0][a].tolist()), *map(round, f[1][0][b].tolist())) for a, b in enumerate(j) if b >= 0}
    R.append((len(d[0]["keypoints"]), len(f[0][0]), len(A), len(B), len(A & B) / max(1, len(A | B)), t1 - t, t2 - t1, t3 - t2)); print(*(round(v, 2) for v in R[-1]))
r = np.array(R[1:]); print("mean: points", r[:, :2].mean(0), "matches", r[:, 2:4].mean(0), "shared of all", r[:, 4].mean().round(3), "seconds: theirs", r[:, 5].mean().round(2), "ours find", r[:, 6].mean().round(2), "match", r[:, 7].mean().round(2))
