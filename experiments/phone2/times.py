"""PHONE2=folder LOMA=folder python times.py     The quick settings timed in turn on the same 40 pairs, so that a machine whose speed drifts treats them alike. LoMa without the writing and reading of its picture files.
LAPTOP=1 ONEDNN_MAX_CPU_ISA=AVX2 ATEN_CPU_CAPABILITY=avx2: LoMa in ordinary 32-bit numbers and without the instructions for neural networks that server processors have (AMX) and most laptops lack."""
import json, os, sys, time, numpy as np, cv2, score as S
from PIL import Image
LAPTOP = "LAPTOP" in os.environ; COUNT = 8 if LAPTOP else 20
if LAPTOP: sys.path.insert(0, os.environ["LOMA"]); import torch, loma.device; loma.device.amp_dtype = torch.float32; [setattr(m, "amp_dtype", torch.float32) for n, m in list(sys.modules.items()) if n.startswith("loma") and hasattr(m, "amp_dtype")]; import loma.loma
N = ["DASH, views", "LoMa-B64, micro", "LoMa-B64, nano", "LoMa-B64, pico"] if LAPTOP else ["DASH, one look", "DASH, views", "DASH, everything on", "SIFT", "XFeat quick", "XFeat + LighterGlue 1024", "LoMa-B64, micro", "LoMa-B64, nano", "LoMa-B64, pico"]; F = {n: S.matcher(n) for n in N}; T = {}; g = np.random.default_rng(2)
for s in ("phone", "hall"):
    ids = g.permutation([i for i, p in enumerate(S.P) if p["set"] == s])[:COUNT]; t = {n: [] for n in N}
    for k, i in enumerate([ids[0], *ids]):
        I = [cv2.imread(str(S.U / "data" / S.P[i][q])) for q in "ab"]
        for n in N:
            a = time.time(); F[n](*I); d = time.time() - a
            if n.startswith("LoMa"):  # what the files cost: written once and read twice each
                a = time.time(); [cv2.imwrite(f"/tmp/t{q}.png", x) for q, x in enumerate(I)]; [np.array(Image.open(f"/tmp/t{q}.png").convert("RGB")) for q in (0, 1) for _ in range(2)]; d -= time.time() - a
            if k: t[n].append(d)
    T[s] = {n: round(1000 * float(np.median(v)), 1) for n, v in t.items()}; print(s, T[s], {n: round(T[s][n] / T[s]["DASH, views"], 1) for n in N}, flush=True)
json.dump(T, open(S.HERE / ("results/times_laptop.json" if LAPTOP else "results/times.json"), "w"), indent=1)
