"""The explainer video: python paper/video.py PHOTO_A PHOTO_B OUT.mp4   (needs dashcv, OpenCV, Pillow and ffmpeg).
With --stills DIR in place of OUT.mp4, writes one late frame of each scene, to check the layout.

The photos of the released video are backplates 1 and 2 of "brick_factory_02" from https://polyhaven.com (CC0).
Matches, keypoints and the rotation vote are computed by dashcv on them. Benchmark numbers are read from the tables of
docs/writeup.md, mode times from benchmark/release/modes.json (benchmark/release/modes.py).
"""
import json
import math
import pathlib
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import dashcv

ROOT = pathlib.Path(__file__).resolve().parents[1]
W, H, FPS = 1280, 720, 30
BG, PANEL, INK, DIM, BLUE, ORANGE, GREEN, GREY = (14, 17, 23), (26, 31, 41), (236, 239, 244), (140, 150, 165), (80, 170, 255), (255, 160, 70), (110, 210, 140), (80, 88, 102)


def font(size, bold=False):
    for f in (f"/usr/share/fonts/opentype/inter/Inter-{'SemiBold' if bold else 'Regular'}.otf", f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"):
        if pathlib.Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def table(first_header):
    """The rows of the table of docs/writeup.md whose header line starts with `first_header`: {name: [cells]}."""
    lines = (ROOT / "docs/writeup.md").read_text().splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith(first_header))
    rows = {}
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        cells = [c.strip().replace("*", "").replace('"', "") for c in line.strip("|").split("|")]
        name = cells[0]
        while name in rows:
            name += " "
        rows[name] = cells[1:]
    return rows


def number(cell):
    return float(re.search(r"-?\d+(\.\d+)?", cell).group())


# ---------------------------------------------------------------- drawing helpers

def frame(chapter, title, caption):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((60, 26), chapter.upper(), font=font(18, True), fill=BLUE)
    d.text((60, 50), title, font=font(36, True), fill=INK)
    for i, line in enumerate(caption.split("\n")):
        d.text((W / 2, H - 66 + 33 * i), line, font=font(24), fill=INK, anchor="mm")
    return im, d


def table_frame(d, t, header, rows, xs, top, step, highlight=(), size=23):
    for x, h in zip(xs, header):
        d.text((x, top), h, font=font(19, True), fill=DIM)
    d.line([(xs[0], top + 30), (W - 60, top + 30)], fill=GREY, width=1)
    for n, row in enumerate(rows):
        if t < 0.4 + 0.45 * n:
            break
        y = top + 42 + n * step
        if n in highlight:
            d.rounded_rectangle([xs[0] - 12, y - 7, W - 48, y + step - 13], 8, fill=PANEL)
        for k, (x, cell) in enumerate(zip(xs, row)):
            d.text((x, y), cell, font=font(size, k == 0), fill=INK if k < 2 else DIM)


def bars(d, t, rows, left, right, top, bottom, top_value, fmt):
    """rows: (label, value, colour, bright label)"""
    step = min(46, (bottom - top) / len(rows))
    for n, (name, v, colour, ours) in enumerate(rows):
        y = top + n * step
        d.text((left - 14, y + step * 0.45), name, font=font(20, ours), fill=INK if ours else DIM, anchor="rm")
        w = (right - left) * v / top_value * ease((t - 0.3 - n * 0.09) / 1.2)
        d.rectangle([left, y + step * 0.15, left + w, y + step * 0.75], fill=colour)
        d.text((left + w + 10, y + step * 0.45), fmt.format(v), font=font(19), fill=INK, anchor="lm")


def arrows(d, hist, cx, cy, length, colour, grow):
    top = max(float(hist.max()), 1e-6)
    for k, v in enumerate(hist):
        a = 2 * math.pi * k / 8
        r = length * float(v) / top * grow
        d.line([(cx, cy), (cx + r * math.cos(a), cy + r * math.sin(a))], fill=colour, width=2)


# ---------------------------------------------------------------- what the scenes show, computed once

def prepare(path_a, path_b):
    s = type("S", (), {})()
    a, b = (cv2.imread(p) for p in (path_a, path_b))
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
    s.a, s.ga = a, ga
    k = 570 / a.shape[1]
    s.pa, s.pb = (Image.fromarray(x[:, :, ::-1]).resize((570, round(x.shape[0] * k))) for x in (a, b))
    s.k = k

    def lines(settings, draw=200):
        _, _, _, info = dashcv.Matcher(**settings).match(ga, gb)
        x, y = info["points"]
        pick = np.random.default_rng(1).choice(len(x), min(draw, len(x)), replace=False)
        return len(x), x[pick], y[pick]

    s.default = lines({})
    s.grown = lines({"grow": 1}, 600)
    s.features = dashcv.Matcher().extract(ga)

    # the rotation vote, on photo B turned by 35 degrees
    centre = (gb.shape[1] / 2, gb.shape[0] / 2)
    turned = cv2.warpAffine(gb, cv2.getRotationMatrix2D(centre, 35, 1.0), (gb.shape[1], gb.shape[0]))
    s.turned = Image.fromarray(turned).convert("RGB").resize((330, round(gb.shape[0] * 330 / gb.shape[1])))
    s.upright = Image.fromarray(ga).convert("RGB").resize(s.turned.size)
    m = dashcv.Matcher()
    fa, fb = m.extract_any_rotation(ga), m.extract_any_rotation(turned)
    da, db = (f.descriptors[:2048].astype(np.float32) for f in (fa, fb))
    sim = da @ db.T - 0.5 * ((da ** 2).sum(1)[:, None] + (db ** 2).sum(1)[None])
    ab, ba = sim.argmax(1), sim.argmax(0)
    mutual = np.flatnonzero(ba[ab] == np.arange(len(ab)))
    diff = np.degrees(fb.keypoints["angle"][ab[mutual]] - fa.keypoints["angle"][mutual])
    s.hist = np.histogram((diff + 180) % 360 - 180, bins=72, range=(-180, 180))[0]
    s.voters = len(mutual)
    s.found = math.degrees(m.match(ga, turned)[3]["rotation"])
    if (int(s.hist.argmax()) * 5 - 177.5) * s.found < 0:  # draw the angle with the same sign as the package reports it
        s.hist = s.hist[::-1]

    # blob responses at four sizes (an illustration of the measure; the library builds its own pyramid)
    g = cv2.resize(ga, (560, round(ga.shape[0] * 560 / ga.shape[1]))).astype(np.float32) / 255
    s.responses = []
    for sigma in (1.6, 3.2, 6.4, 12.8):
        blur = cv2.GaussianBlur(g, (0, 0), sigma)
        xx, yy, xy = cv2.Sobel(blur, cv2.CV_32F, 2, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 2), cv2.Sobel(blur, cv2.CV_32F, 1, 1) / 4
        r = sigma ** 2 * np.sqrt(np.abs(xx * yy - xy ** 2))
        r = (255 * np.clip(r / np.percentile(r, 99.3), 0, 1) ** 0.7).astype(np.uint8)
        s.responses.append((sigma, Image.fromarray(cv2.applyColorMap(r, cv2.COLORMAP_INFERNO)[:, :, ::-1]).resize((440, round(440 * g.shape[0] / g.shape[1])))))

    # gradient histograms of one keypoint over the three windows
    f = s.features
    strong = f.keypoints[:600]
    inside = [p for p in strong if 100 < p["x"] < ga.shape[1] - 100 and 100 < p["y"] < ga.shape[0] - 100 and 2.0 < p["scale"] < 4.0]
    p = inside[0] if inside else strong[0]
    s.point = (float(p["x"]), float(p["y"]), float(p["scale"]))
    s.windows = []
    for factor in (8, 18, 40):
        side = max(16, int(factor * p["scale"]))
        crop = cv2.getRectSubPix(ga, (side, side), (float(p["x"]), float(p["y"])))
        small = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA if side > 64 else cv2.INTER_CUBIC).astype(np.float32)
        mag, ang = cv2.cartToPolar(cv2.Sobel(small, cv2.CV_32F, 1, 0), cv2.Sobel(small, cv2.CV_32F, 0, 1))
        cells = [[np.histogram(ang[i:i + 16, j:j + 16], bins=8, range=(0, 2 * math.pi), weights=mag[i:i + 16, j:j + 16])[0] for j in range(0, 64, 16)] for i in range(0, 64, 16)]
        s.windows.append((factor, Image.fromarray(crop).convert("RGB").resize((230, 230), Image.BICUBIC), np.array(cells)))
    return s


# ---------------------------------------------------------------- scenes

def scenes(s):
    modes = json.loads((ROOT / "benchmark/release/modes.json").read_text())
    eth = table("| method | keypoints | AUC@5 |")
    parts = table("| step | AUC@5 |")
    hard = table("| method | HardMatch")
    small = table("| method | phone, AUC@5")
    phone = table("| method | Pixel 4 phone")
    iphone = table("| method | time per pair |")
    out = []

    def scene(seconds):
        def add(draw):
            out.append((draw, seconds))
            return draw
        return add

    @scene(6)
    def title(t):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((W / 2, 270), "DASH", font=font(130, True), fill=INK, anchor="mm")
        d.text((W / 2, 395), "a local image feature built for the processor", font=font(36), fill=DIM, anchor="mm")
        d.text((W / 2, 465), "how it works · its modes · speed and accuracy, including where it loses", font=font(26), fill=BLUE, anchor="mm")
        return im

    def pair(im, top=150):
        im.paste(s.pa, (50, top))
        im.paste(s.pb, (660, top))

    def draw_lines(d, m, share, top=150, colour=BLUE):
        n, x, y = m
        for p, q in list(zip(x, y))[: int(len(x) * share)]:
            d.line([(50 + p[0] * s.k, top + p[1] * s.k), (660 + q[0] * s.k, top + q[1] * s.k)], fill=colour, width=1)

    @scene(10)
    def problem(t):
        im, d = frame("The task", "Find the same physical points in two photos", "3D reconstruction, camera tracking, alignment and place recognition\nall start by answering this.")
        pair(im)
        draw_lines(d, s.default, ease((t - 2) / 4))
        return im

    @scene(12)
    def headline(t):
        im, d = frame("Why another one", "Many machines have only a processor free", "Neural matchers are more accurate on hard photos. DASH is for the case\nwhere there is no graphics or neural chip to run them.")
        stats = [(f"{number(phone['DASH, embedded'][0]):.0f} ms", "per photo pair on a Pixel 4", f"SIFT: {number(phone['SIFT'][0]):.0f} ms   LoMa nano: {number(phone['LoMa nano'][0]):.0f} ms"),
                 (f"{number(eth['DASH'][1]):.1f}", "ETH3D pose score, 16384 points", f"RootSIFT: {number(eth['RootSIFT (OpenCV)'][1]):.1f}   ALIKED+LightGlue 8192: {number(eth['ALIKED + LightGlue'][1]):.1f}"),
                 ("0", "neural networks", "classical steps and one learned matrix")]
        for n, (big, what, against) in enumerate(stats):
            if t < 0.5 + n * 1.5:
                break
            x = 60 + n * 395
            d.rounded_rectangle([x, 180, x + 370, 470], 16, fill=PANEL)
            d.text((x + 185, 275), big, font=font(78, True), fill=BLUE, anchor="mm")
            d.text((x + 185, 360), what, font=font(23, True), fill=INK, anchor="mm")
            d.text((x + 185, 415), against, font=font(16), fill=DIM, anchor="mm")
        d.text((60, 510), "AUC@5: area under the camera pose error curve up to 5 degrees. Higher is better.", font=font(18), fill=DIM)
        return im

    @scene(12)
    def pipeline(t):
        im, d = frame("How it works", "Five steps, from pixels to matches", "Each step is a known classical method. The work is in the combination\nand in measuring what each part is worth.")
        steps = [("1", "Find blobs", "determinant of", "the Hessian"), ("2", "One rotation", "voted by the", "strongest points"), ("3", "Describe", "three windows,", "128 bytes"), ("4", "Match", "nearest neighbour", "both ways"), ("5", "Filter", "AdaLAM: moves", "like neighbours")]
        for n, (num, name, l1, l2) in enumerate(steps):
            on = t > 0.6 + n * 1.6
            x = 60 + n * 236
            d.rounded_rectangle([x, 230, x + 210, 430], 14, fill=PANEL, outline=BLUE if on else GREY, width=3 if on else 1)
            d.text((x + 105, 272), num, font=font(34, True), fill=BLUE if on else GREY, anchor="mm")
            d.text((x + 105, 328), name, font=font(25, True), fill=INK if on else DIM, anchor="mm")
            d.text((x + 105, 372), l1, font=font(18), fill=DIM, anchor="mm")
            d.text((x + 105, 398), l2, font=font(18), fill=DIM, anchor="mm")
            if n < 4:
                d.polygon([(x + 216, 322), (x + 230, 330), (x + 216, 338)], fill=BLUE if on else GREY)
        return im

    @scene(13)
    def responses(t):
        im, d = frame("Step 1", "Blobs at every size", "Bright areas respond strongly to the determinant of the Hessian at that blur.\nA peak across position and size becomes a keypoint.")
        for n, (sigma, picture) in enumerate(s.responses):
            if t < 0.5 + n * 1.6:
                break
            x, y = 180 + (n % 2) * 470, 110 + (n // 2) * 260
            im.paste(picture.crop((0, 0, 440, min(picture.height, 250))), (x, y))
            d.rectangle([x, y, x + 150, y + 30], fill=BG)
            d.text((x + 8, y + 4), f"blur {sigma:g} pixels", font=font(19, True), fill=INK)
        return im

    @scene(9)
    def keypoints(t):
        im, d = frame("Step 1", "Keep the strongest", f"Up to 8192 per photo by default ({len(s.features)} found here). Circle size shows blob size.\nEach is a dark or a bright blob, and only like is matched with like.")
        k = 750 / s.a.shape[1]
        im.paste(Image.fromarray(s.a[:, :, ::-1]).resize((750, round(s.a.shape[0] * k))), (265, 108))
        for p in s.features.keypoints[: int(600 * ease(t / 5))]:
            cx, cy, r = p["x"] * k + 265, p["y"] * k + 108, max(2.5, min(float(p["scale"]) * k * 2, 30))
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=ORANGE if p["kind"] == 0 else GREEN, width=2)
        d.text((1035, 130), "dark blob", font=font(20), fill=ORANGE)
        d.text((1035, 160), "bright blob", font=font(20), fill=GREEN)
        d.text((60, 608), "600 strongest drawn", font=font(17), fill=DIM)
        return im

    @scene(17)
    def rotation(t):
        im, d = frame("Step 2", "Find the rotation once, not per point", "Matched strong points each propose an angle. The tall bar is the answer,\nand every other point is described at that one angle.")
        im.paste(s.upright, (60, 120))
        im.paste(s.turned, (60, 135 + s.upright.height))
        d.text((66, 126), "photo A", font=font(18, True), fill=INK)
        d.text((66, 141 + s.upright.height), "photo B, turned 35 degrees for this test", font=font(18, True), fill=INK)
        left, base, width = 500, 500, 720
        d.line([(left, base), (left + width, base)], fill=GREY, width=1)
        peak = int(s.hist.argmax())
        share = ease((t - 1) / 6)
        for n, v in enumerate(s.hist):
            h = 310 * v / s.hist.max() * share
            d.rectangle([left + n * 10, base - h, left + n * 10 + 7, base], fill=BLUE if n == peak else GREY)
        for deg in (-180, -90, 0, 90, 180):
            d.text((left + (deg + 180) * 2, base + 18), f"{deg}°", font=font(17), fill=DIM, anchor="mm")
        d.text((left, 140), f"angle differences of {s.voters} matched points", font=font(20), fill=DIM)
        if t > 8:
            d.text((left, 545), f"found by the package: {abs(s.found):.1f} degrees", font=font(30, True), fill=BLUE)
            d.text((left, 582), "the two photos already differ by a little before the 35 degree turn", font=font(17), fill=DIM)
        return im

    @scene(16)
    def describe(t):
        im, d = frame("Step 3", "Describe what surrounds the point", "Gradient directions in 4 x 4 cells, 8 directions each, over 8, 18 and 40 times the blob size:\n384 numbers, projected by one learned matrix to 128 bytes.")
        for n, (factor, crop, cells) in enumerate(s.windows):
            if t < 0.5 + n * 2.2:
                break
            x = 75 + n * 300
            im.paste(crop, (x, 115))
            d.text((x + 115, 365), f"window {factor} x blob size", font=font(19), fill=DIM, anchor="mm")
            grow = ease((t - 1.2 - n * 2.2) / 1.5)
            for i in range(4):
                for j in range(4):
                    cx, cy = x + 29 + j * 57.5, 412 + i * 54
                    d.rectangle([cx - 27, cy - 26, cx + 27, cy + 26], outline=GREY)
                    arrows(d, cells[i][j], cx, cy, 25, (ORANGE, BLUE, GREEN)[n], grow)
        if t > 8:
            d.polygon([(985, 345), (1025, 370), (985, 395)], fill=BLUE)
            for q in range(128):
                v = np.random.default_rng(q).random()
                shade = tuple(int(BG[c] + (BLUE[c] - BG[c]) * v) for c in range(3))
                if q < 128 * ease((t - 8) / 3):
                    d.rectangle([1055 + (q % 8) * 20, 210 + (q // 8) * 20, 1072 + (q % 8) * 20, 227 + (q // 8) * 20], fill=shade)
            d.text((1134, 550), "128 bytes", font=font(24, True), fill=INK, anchor="mm")
        return im

    @scene(12)
    def match(t):
        im, d = frame("Steps 4 and 5", "Match, then keep what moves together", f"Nearest descriptors in both directions, then the AdaLAM consistency filter.\nOn these two photos the default mode returns {s.default[0]} matches.")
        pair(im)
        rng = np.random.default_rng(5)
        fade = 1 - ease((t - 4) / 2)
        n, x, y = s.default
        if fade > 0.02:
            for _ in range(70):
                p, q = x[rng.integers(len(x))], y[rng.integers(len(y))]
                d.line([(50 + p[0] * s.k, 150 + p[1] * s.k), (660 + q[0] * s.k, 150 + q[1] * s.k)], fill=tuple(int(c * fade + g * (1 - fade)) for c, g in zip(ORANGE, BG)), width=1)
        draw_lines(d, s.default, ease(t / 3))
        d.text((50, 560), "orange: inconsistent pairs, drawn for illustration", font=font(18), fill=DIM)
        return im

    @scene(16)
    def mode_overview(t):
        im, d = frame("Modes", "One library, several settings", "All are options of the same Matcher. Threads change only the time,\nnot the result.")
        rows = [("default", "Matcher()", "8192 points, rotation found, filter on"),
                ("more points", "max_keypoints=16384", "more accurate on large photos, slower"),
                ("embedded", 'preset="embedded"', "approximate matching, grow, less work"),
                ("grow", "grow=1", "extra matches by comparing image patches"),
                ("saddles", "saddles=1", "also saddle points, for bare surfaces"),
                ("rotation given", "match(a, b, angle)", "skips step 2 when the angle is known"),
                ("place search", "Index()", "finds stored photos of a place: right one first 58% of the time")]
        table_frame(d, t, ["MODE", "PYTHON", "WHAT CHANGES"], rows, [75, 330, 640], 115, 57, size=21)
        return im

    @scene(13)
    def grow_view(t):
        im, d = frame("Modes: grow", "More matches, placed more exactly", "Starting from accepted matches, grow compares pixels to find their neighbours.\nIt costs time, and works best with a tight (1 pixel) inlier threshold.")
        pair(im)
        on = t > 5
        draw_lines(d, s.grown if on else s.default, ease((t - 5) / 3) if on else ease(t / 2.5), colour=GREEN if on else BLUE)
        d.text((60, 108), f"grow: {s.grown[0]} matches" if on else f"default: {s.default[0]} matches", font=font(28, True), fill=GREEN if on else BLUE)
        d.text((1220, 566), "a sample of each is drawn", font=font(17), fill=DIM, anchor="ra")
        return im

    @scene(16)
    def mode_times(t):
        im, d = frame("Speed: modes", "What each mode costs", "Median of 15 runs on one photo pair, 2 cores of a server processor, released package.\nExpect about 10% variation from run to run.")
        for col, (size, limit) in enumerate((("640x480", 300), ("1600x1200", 700))):
            left = 285 + col * 610
            d.text((left, 115), f"photos {size.replace('x', ' x ')}", font=font(22, True), fill=INK)
            rows = [(name if col == 0 else "", v["ms"], BLUE if not name.startswith(("grow", "every")) else GREEN, True) for name, v in modes["sizes"][size].items()]
            bars(d, t, rows, left, left + 245, 160, 520, limit, "{:.0f} ms")
        d.text((60, 545), "The embedded preset does more (it also grows matches) in about the same time as the default.", font=font(20), fill=DIM)
        d.text((60, 575), '"everything": 16384 points, grow and saddles.', font=font(20), fill=DIM)
        return im

    @scene(20)
    def scorecard(t):
        im, d = frame("Modes: scorecard", "Accuracy and speed of each mode", "Higher scores are better, lower times are better. Embedded beats the default on three of four sets\nat about its cost. Everything on scores highest, at about 3 times the time.")
        full, extra = "DASH, grow and saddles, 16384", "DASH**"
        server = modes["sizes"]["640x480"]
        big = next(v for k, v in eth.items() if "grow" in k)
        rows = [("default", f"{number(eth['DASH '][1]):.1f}", hard["DASH"][0], hard["DASH"][1], hard["DASH"][2], f"{number(phone['DASH, default'][0]):.0f}", f"{server['default']['ms']:.0f}"),
                ("16384 points", f"{number(eth['DASH'][1]):.1f}", "-", "-", "-", "-", f"{server['16384 keypoints']['ms']:.0f}"),
                ("embedded preset", f"{number(eth['DASH, embedded preset'][1]):.1f}", hard["DASH, embedded"][0], hard["DASH, embedded"][1], hard["DASH, embedded"][2], f"{number(phone['DASH, embedded'][0]):.0f}", f"{server['embedded']['ms']:.0f}"),
                ("everything on", f"{number(big[1]):.1f}", hard[full][0], hard[full][1], hard[full][2], "-", f"{server['everything']['ms']:.0f}")]
        xs = [75, 360, 500, 660, 780, 930, 1085]
        for x, label in ((360, "ACCURACY"), (930, "TIME PER PAIR, ms")):
            d.text((x, 135), label, font=font(19, True), fill=BLUE)
        table_frame(d, t * 0.6, ["MODE", "ETH3D", "HardMatch", "WxBS", "TUM", "Pixel 4", "server"], rows, xs, 175, 70, size=26)
        if t > 5:
            d.text((75, 510), "- : not measured. ETH3D and TUM: AUC@5. HardMatch and WxBS: mAA. TUM was partly used in tuning.", font=font(18), fill=DIM)
            d.text((75, 540), "Server: 640 x 480, 2 cores, one photo pair, so it includes less variety than the benchmarks.", font=font(18), fill=DIM)
        return im

    @scene(13)
    def budget(t):
        im, d = frame("Speed: dials", "Points and cores", "Fewer points is faster, but DASH needs many to be accurate: with 2048 the research\ncode scored 65.9 on ETH3D, far below its full setting.")
        d.text((250, 130), "keypoint limit, 1600 x 1200", font=font(22, True), fill=INK)
        bars(d, t, [(f"{int(k)} points", v["ms"], BLUE, True) for k, v in modes["budget"].items()], 250, 530, 180, 460, 520, "{:.0f} ms")
        d.text((850, 130), "processor cores, 8192 points", font=font(22, True), fill=INK)
        bars(d, t - 2, [(f"{k} core{'s' if k != '1' else ''}", v["ms"], GREEN, True) for k, v in modes["threads"].items()], 850, 1100, 180, 300, 560, "{:.0f} ms")
        return im

    @scene(16)
    def devices(t):
        im, d = frame("Speed: devices", "Processor only, one pair of 480 x 640 photos", f"Among the accurate options, DASH is the quickest here. ORB is quicker and far weaker.\nWith the rotation from a motion sensor, DASH takes 99 ms on the Pixel 4.")
        for col, (name, index, limit) in enumerate((("Pixel 4 phone", 0, 2400), ("ARM server, 2 cores", 1, 2400))):
            left = 250 + col * 610
            d.text((left, 115), name, font=font(22, True), fill=INK)
            rows = [(m.replace("XFeat + LighterGlue 1024", "XFeat + LighterGlue") if col == 0 else "", number(v[index]), BLUE if "DASH" in m else GREY, "DASH" in m) for m, v in phone.items()]
            bars(d, t, rows, left, left + 270, 155, 590, limit, "{:.0f} ms")
        return im

    @scene(14)
    def apple(t):
        im, d = frame("Speed: with a neural chip", "On an iPhone 16 the gap narrows", "Given Apple's neural chip (Core ML), LoMa nano takes only 2.4 times as long as an earlier\nDASH mode (\"one look\") and is much more accurate. Then the choice is not obvious.")
        rows = [(m.replace(", processor", " (processor)").replace(", Core ML", " (Core ML)"), number(v[0]), BLUE if "DASH" in m else GREY, "DASH" in m) for m, v in iphone.items()]
        bars(d, t, rows, 420, 1100, 140, 370, 200, "{:.0f} ms")
        if t > 5:
            table_frame(d, t - 5, ["ACCURACY (AUC@5)", "PHONE VIDEOS", "HALL"], [("DASH one look", "54.4", "26.7"), ("LoMa nano", "64.6", "41.7")], [300, 640, 880], 420, 46)
        return im

    @scene(20)
    def scatter(t):
        im, d = frame("Speed against accuracy", "Top left is best: accurate and quick", "Phone and room pairs, 2 server processor cores. DASH embedded is near LoMa on phone videos at a fraction\nof the time. In rooms, LoMa nano and micro are clearly better.")
        named = [("DASH, embedded", "DASH embedded"), ("DASH, default", "DASH"), ("LoMa micro", "LoMa micro"), ("LoMa nano", "LoMa nano"), ("LoMa pico", "LoMa pico"), ("XFeat + LighterGlue 2048", "XFeat+LG"), ("SIFT", "SIFT"), ("XFeat quick", "XFeat quick"), ("ORB, 1000 points", "ORB 1000")]
        for col, (column, title_, lo, hi) in enumerate(((0, "phone videos, 152 pairs", 0, 80), (1, "indoor rooms, 121 pairs", 0, 45))):
            left, right, top, bottom = 90 + col * 610, 610 + col * 610, 150, 560
            d.text((left, 112), title_, font=font(22, True), fill=INK)
            d.line([(left, top), (left, bottom), (right, bottom)], fill=GREY, width=2)

            def px(ms, score):
                return left + (right - left) * (math.log(ms) - math.log(15)) / (math.log(2000) - math.log(15)), bottom - (bottom - top) * (score - lo) / (hi - lo)

            for ms in (20, 50, 100, 300, 1000):
                d.text((px(ms, lo)[0], bottom + 16), f"{ms} ms", font=font(15), fill=DIM, anchor="mm")
            for v in range(lo, hi + 1, 20 if hi > 50 else 10):
                d.text((left - 10, px(15, v)[1]), str(v), font=font(15), fill=DIM, anchor="rm")
            placed = []
            for n, (key, label) in enumerate(named):
                if t < 0.6 + n * 0.7:
                    break
                x, y = px(number(small[key][2]), number(small[key][column]))
                colour = BLUE if "DASH" in key else ORANGE
                d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=colour)
                # the first free place around the point
                wide = d.textlength(label, font=font(16, "DASH" in key))
                for dx, dy in ((11, -9), (-11 - wide, -9), (-wide / 2, -28), (-wide / 2, 10), (11, -28), (11, 10), (-11 - wide, -28), (-11 - wide, 10), (-wide / 2, -48), (-wide / 2, 30)):
                    box = (x + dx, y + dy, x + dx + wide, y + dy + 19)
                    if box[0] > left + 2 and all(box[2] < o[0] or box[0] > o[2] or box[3] < o[1] or box[1] > o[3] for o in placed):
                        break
                placed += [box, (x - 7, y - 7, x + 7, y + 7)]
                d.text(box[:2], label, font=font(16, "DASH" in key), fill=colour)
        d.text((90, 600), "Vertical: AUC@5. Horizontal: time per pair, logarithmic. DASH was timed in a later run, so compare times roughly.", font=font(17), fill=DIM)
        return im

    @scene(18)
    def accuracy(t):
        im, d = frame("Accuracy: ETH3D", "1462 pairs from 17 scenes", "With the same 8192 points ALIKED + LightGlue is ahead (89.4 against 85.2). DASH draws level\nonly with more points and extra options. Higher is better.")
        rows = []
        for name, cells in eth.items():
            clean = name.strip().replace(" (OpenCV)", "").replace(" (COLMAP)", "").replace("DASH, grow and saddles", "DASH everything").replace(", embedded preset", " embedded")
            points = cells[0] if "2048 or" not in cells[0] else ""
            rows.append((f"{clean}{', ' + points if points else ''}", number(cells[1]), BLUE if "DASH" in name else GREY, "DASH" in name))
        bars(d, t, rows, 420, 1150, 105, 620, 100, "{:.1f}")
        return im

    @scene(12)
    def ablation(t):
        im, d = frame("What matters", "What each part adds on ETH3D", "The detector and the descriptor do the work. The filter and the single rotation add nothing\non these upright photos, and too few points ruins it. (Research code, same pairs.)")
        rows = [(name, number(cells[0]), ORANGE if "only" in name else BLUE, True) for name, cells in parts.items()]
        bars(d, t * 0.7, rows, 440, 1100, 150, 520, 100, "{:.1f}")
        return im

    @scene(18)
    def difficult(t):
        im, d = frame("Accuracy: hard photos", "Different light, season or sensor: DASH loses", "On WxBS the neural matcher LoMa-B scores several times higher than any DASH mode.\nIf your photos look like this, use a neural matcher.")
        keep = ["LoMa-B", "ALIKED + LightGlue", "XFeat + LighterGlue", "DASH, grow and saddles, 16384", "DASH, embedded", "DASH", "RootSIFT"]
        for col, (label, limit) in enumerate((("HardMatch (mAA)", 80), ("WxBS (mAA)", 100), ("TUM indoor (AUC@5)", 90))):
            left = 260 + col * 335
            d.text((left, 115), label, font=font(21, True), fill=INK)
            rows = [(k.replace("DASH, grow and saddles, 16384", "DASH everything") if col == 0 else "", number(hard[k][col]), BLUE if "DASH" in k else GREY, "DASH" in k) for k in keep]
            bars(d, t - col * 1.5, rows, left, left + 235, 160, 560, limit, "{:.1f}")
        d.text((60, 590), "DASH was partly tuned on TUM recordings, so that column favours it.", font=font(19), fill=DIM)
        return im

    @scene(17)
    def choose(t):
        im, d = frame("Choosing", "Which mode should you use?", "Start with the default and test on your own photos.\ndash-tune (with COLMAP) can search the settings for you.")
        rows = [("Processor only, phone or small board", "embedded preset"),
                ("Ordinary photos on a computer", "default"),
                ("Large photos, accuracy first", "16384 points, grow, saddles"),
                ("Camera angle already known", "pass the rotation"),
                ("Camera circles an object", "let DASH find the rotation"),
                ("Night, seasons, thermal, hard viewpoints", "a neural matcher, not DASH"),
                ("A graphics or neural chip is free", "compare with LoMa first")]
        table_frame(d, t, ["YOUR CASE", "USE"], rows, [90, 720], 125, 56, highlight=(5,))
        return im

    @scene(14)
    def limits(t):
        im, d = frame("Honest limits", "What did not work, and what is untested", "Negative results are in the writeup with the same care as the positive ones.")
        items = ["Halving the image pyramid early lost repeatability",
                 "Training LightGlue on DASH descriptors did not help outdoors",
                 "Drone mapping: better than OpenMVG in only 1 of 4 comparisons",
                 'An earlier claim, "as good as ALIKED, 20 to 40 times faster", was withdrawn',
                 "Assumes one in-plane rotation and a moderate change of viewpoint",
                 "Devices tested: one iPhone and one Android phone. No Raspberry Pi"]
        for n, text in enumerate(items):
            if t < 0.5 + n * 1.4:
                break
            y = 140 + n * 70
            d.rounded_rectangle([75, y, W - 75, y + 56], 10, fill=PANEL)
            d.ellipse([100, y + 22, 112, y + 34], fill=ORANGE)
            d.text((135, y + 28), text, font=font(24), fill=INK, anchor="lm")
        return im

    @scene(9)
    def end(t):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((W / 2, 230), "pip install dashcv", font=font(72, True), fill=INK, anchor="mm")
        d.text((W / 2, 340), "github.com/amirpourshafiee/dashcv", font=font(34), fill=BLUE, anchor="mm")
        d.text((W / 2, 415), "MIT license. Code, writeup, per-pair results and what failed.", font=font(28), fill=DIM, anchor="mm")
        d.text((W / 2, 500), "C++ library with a C interface · Python package · COLMAP plugin", font=font(24), fill=INK, anchor="mm")
        d.text((W / 2, 660), "Photos: Poly Haven (CC0)", font=font(20), fill=DIM, anchor="mm")
        return im

    return out


def main():
    path_a, path_b, *rest = sys.argv[1:]
    all_scenes = scenes(prepare(path_a, path_b))
    if rest[0] == "--stills":
        for n, (draw, seconds) in enumerate(all_scenes):
            draw(seconds - 1).save(f"{rest[1]}/{n:02d}.png")
        return
    out = rest[0]
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for n, (draw, seconds) in enumerate(all_scenes):
            f = f"{tmp}/{n}.mp4"
            p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", f"fade=in:0:9,fade=out:{seconds * FPS - 9}:9",
                                  "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", f], stdin=subprocess.PIPE)
            for i in range(seconds * FPS):
                p.stdin.write(draw(i / FPS).tobytes())
            p.stdin.close()
            assert p.wait() == 0
            files.append(f)
        pathlib.Path(f"{tmp}/list.txt").write_text("".join(f"file '{f}'\n" for f in files))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{tmp}/list.txt", "-c", "copy", "-movflags", "+faststart", out], check=True)
    print(sum(s for _, s in all_scenes), "seconds")


if __name__ == "__main__":
    main()
