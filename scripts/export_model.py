"""Turns a dashcv model (.npz) into the file that dashsdk_context_new_with_model reads and that the library has built in (model/dash.model).

    python scripts/export_model.py model.npz model/dash.model
"""
import struct
import sys

import numpy as np


def export(npz, out):
    m = np.load(npz)
    s, pool, mean, proj = (np.asarray(m[k], "<f4") for k in ("support", "pool", "mean", "proj"))
    raw = len(s) * len(pool) * 8
    if pool.shape[1] != 256 or mean.shape != (raw,) or proj.shape[1] != raw:
        raise ValueError("arrays do not fit together")
    if any(k.startswith("p_") for k in m.files):
        raise ValueError("the model sets detector parameters (p_...), which this format does not hold")
    with open(out, "wb") as f:
        f.write(b"DASHMDL1" + struct.pack("<4I", len(s), len(pool), int(m["cart"]), len(proj)) + struct.pack("<f", float(m["mag_power"])))
        for a in (s, pool, mean, proj):
            f.write(a.tobytes())


if __name__ == "__main__":
    export(*sys.argv[1:])
