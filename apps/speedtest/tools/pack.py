"""python pack.py PHOTOS MODELS OUT [phone2 LOMA_MODELS]     The app's Data folder: 20 pairs, spread evenly over the set, and the models.
Without phone2: the first test's indoor pairs, PHOTOS as in experiments/unseen. With it: the phone pairs of experiments/phone2, with models made for 480 x 640."""
import sys, json, shutil, pathlib
U, M, O = map(pathlib.Path, sys.argv[1:4]); E = pathlib.Path(__file__).resolve().parents[3] / "experiments"; second = len(sys.argv) > 4; O.mkdir(parents=True, exist_ok=True); [f.unlink() for f in O.iterdir()]
P = [p for p in json.load(open(E / ("phone2" if second else "unseen") / "results/pairs.json")) if p["set"] == ("phone" if second else "TUM")]
name = lambda f: (f.split("/")[1] + "_" + f.split("/")[3] if second else f.split("/")[-3]) + "_" + pathlib.Path(f).stem.replace(".", "_"); L = []
for i in range(3, 143, 7):
    for k in "ab": shutil.copy((U / "data" if second else U) / P[i][k], O / (name(P[i][k]) + ".png"))
    L.append(dict(pair=i, a=name(P[i]["a"]), b=name(P[i]["b"])))
assert len(L) == 20; json.dump(L, open(O / "pairs.json", "w"))
for f in ("xfeat", "nearest", "lighterglue", "lighterglue_1024", "lighterglue_2048"): shutil.copy(M / f"{f}.onnx", O)
if len(sys.argv) > 5: [shutil.copy(pathlib.Path(sys.argv[5]) / f"{f}.onnx", O) for f in ("loma_find", "loma_describe", "loma_match_3", "loma_match_9")]
