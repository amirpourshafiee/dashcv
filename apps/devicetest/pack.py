"""python pack.py PHOTOS_AND_MODELS OUT TRUTH [pairs.json]     The data folder for devicetest: photos as PPM, pairs.txt (two photos and how far the camera turned between them) and the networks. PHOTOS_AND_MODELS: Data/ of the branch speedtest-data. TRUTH: the pairs.json with the cameras, experiments/phone2/results/pairs.json."""
import json, math, pathlib, shutil, sys
from PIL import Image
MODELS = ("xfeat", "nearest", "lighterglue", "loma_find", "loma_describe", "loma_match_3")
def turn(p):  # radians, about the viewing direction
    R = p["R"]; return math.atan2(R[1][0] - R[0][1], R[0][0] + R[1][1])
def pack(src, out, truth, pairs=None):
    T = json.load(open(truth))
    src, out = pathlib.Path(src), pathlib.Path(out); out.mkdir(parents=True, exist_ok=True); lines = []
    for i, p in enumerate(json.load(open(pairs or src / "pairs.json"))):
        names = []
        for k in "ab": n = p[k].removesuffix(".png"); f = n.replace("/", "_") + ".ppm"; (out / f).exists() or Image.open(src / (n + ".png")).convert("RGB").save(out / f); names.append(f)
        lines.append(" ".join(names) + f" {turn(T[p.get('pair', i)]):.5f}\n")
    (out / "pairs.txt").write_text("".join(lines)); [shutil.copy(src / (m + ".onnx"), out) for m in MODELS if (src / (m + ".onnx")).exists()]
if __name__ == "__main__": pack(*sys.argv[1:])
