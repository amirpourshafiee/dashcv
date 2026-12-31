"""Time of each mode of the released package on one pair of photos: python benchmark/release/modes.py PHOTO_A PHOTO_B [OUT.json]

The photos are cropped to 4:3 and resized. Each time is the median of 15 runs after 2 warm-up runs, from pixels to matches.
The photos of modes.json are backplates 1 and 2 of "brick_factory_02" from https://polyhaven.com (CC0).
"""
import json
import pathlib
import platform
import statistics
import sys
import time

import cv2

import dashcv

MODES = {  # name: (settings, rotation given)
    "default": ({}, None),
    "default, rotation given": ({}, 0.0),
    "embedded": ({"preset": "embedded"}, None),
    "embedded, rotation given": ({"preset": "embedded"}, 0.0),
    "16384 keypoints": ({"max_keypoints": 16384}, None),
    "grow": ({"grow": 1}, None),
    "everything": ({"max_keypoints": 16384, "grow": 1, "saddles": 1}, None),
}


def load(path, width, height):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = g.shape
    cw, ch = min(w, h * width // height), min(h, w * height // width)
    g = g[(h - ch) // 2: (h + ch) // 2, (w - cw) // 2: (w + cw) // 2]
    return cv2.resize(g, (width, height), interpolation=cv2.INTER_AREA)


def measure(a, b, settings, rotation, runs=15):
    m = dashcv.Matcher(**settings)
    times = []
    for i in range(runs + 2):
        t = time.perf_counter()
        fa, _, _, info = m.match(a, b, rotation)
        times.append(1000 * (time.perf_counter() - t))
    return {"ms": round(statistics.median(times[2:]), 1), "keypoints": len(fa), "matches": len(info["points"][0])}


def main():
    path_a, path_b = sys.argv[1:3]
    out = {"machine": dashcv.build_info(), "sizes": {}, "threads": {}, "budget": {}}
    for width, height in ((640, 480), (1600, 1200)):
        a, b = load(path_a, width, height), load(path_b, width, height)
        out["sizes"][f"{width}x{height}"] = {name: measure(a, b, *mode) for name, mode in MODES.items()}
    a, b = load(path_a, 1600, 1200), load(path_b, 1600, 1200)
    for threads in (1, 2):
        out["threads"][str(threads)] = measure(a, b, {"threads": threads}, None)
    for budget in (1024, 2048, 4096, 8192, 16384):
        out["budget"][str(budget)] = measure(a, b, {"max_keypoints": budget}, None)
    pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else pathlib.Path(__file__).with_name("modes.json")).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
