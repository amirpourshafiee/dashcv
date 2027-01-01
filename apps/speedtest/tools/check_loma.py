"""PHONE2=folder LOMA=src python check_loma.py LIBRARY MODELS     Does App/loma.cpp give the matches of the authors' code, and the same accuracy? On the phone pairs of experiments/phone2.
LIBRARY: loma.cpp built as a shared library on Linux. The authors' code runs in ordinary 32-bit numbers here, as the converted networks do."""
import sys, os, pathlib, ctypes as C, time, numpy as np, cv2
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[3] / "experiments/phone2"), os.environ["LOMA"]]; import score as S, torch, export_loma as X
L = C.CDLL(sys.argv[1]); L.loma_new.restype = C.c_void_p; L.loma_match.argtypes = [C.c_void_p] * 5; L.loma_free.argtypes = [C.c_void_p]; e = C.create_string_buffer(256); M = sys.argv[2]
ids = [i for i, p in enumerate(S.P) if p["set"] == "phone"][3:143:7]
for name in ("LoMa-B64, pico", "LoMa-B64, nano", "LoMa-B64, micro", "LoMa-B64, tiny", "LoMa-B64, small"):
    _, points, layers, side, square = S.LOMA[name]; f = S.matcher(name); m = [c.cell_contents for c in f.__closure__ if hasattr(c.cell_contents, "cfg")][0]; X.plain(m); object.__setattr__(m, "cfg", X.replace(m.cfg, mp=False))
    h = L.loma_new(*(f"{M}/loma_{q}.onnx".encode() for q in ("find", "describe", f"match_{layers}")), points, side, square, 480, 640, 2, 0, e); assert h, e.value; R = []; E = [[], []]; T = []
    for i in ids:
        a, b = (cv2.imread(str(S.U / "data" / S.P[i][k])) for k in "ab"); out = np.zeros((1024, 4), np.float32); u, v = (np.ascontiguousarray(q[..., ::-1]) for q in (a, b)); t = time.time(); n = L.loma_match(h, u.ctypes.data, v.ctypes.data, out.ctypes.data, C.addressof(e)); T.append(time.time() - t); assert n >= 0, e.value
        x, y = f(a, b); A = np.c_[x, y]; B = out[:n]; d = np.abs(A[:, None] - B[None]).max(2) if n and len(A) else np.ones((1, 1)); R.append((len(A), n, (d.min(1) < .05).mean())); E[0].append(S.errors(S.P[i], x, y)); E[1].append(S.errors(S.P[i], B[:, :2], B[:, 2:]))
    r = np.array(R); L.loma_free(h); print(f"{name:18} matches {r[:, 0].mean():.0f} and {r[:, 1].mean():.0f}, the same within 0.05 pixels {100 * r[:, 2].mean():.1f}%   AUC@5 {S.best(np.array(E[0])):.1f} and {S.best(np.array(E[1])):.1f}   {1000 * np.median(T):.0f} ms", flush=True)
