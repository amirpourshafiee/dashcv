"""See what DASH matches between two photos, in your browser.

    dash-view                      # then drop two photos on the page
    dash-view left.jpg right.jpg   # or name them here
    python view.py                 # this file also runs on its own next to an installed dashcv

The page is served to this computer only and photos do not leave it. The browser reads the photos and turns them to gray,
so nothing but NumPy and dashcv is needed."""
import argparse
import json
import math
import pathlib
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import numpy as np

import dashcv

MAX_SIDE = 8192
MAX_BODY = 2 * 4096 * 4096
DRAWN_KEYPOINTS = 4000
LOOPBACK = ("127.0.0.1", "localhost")
_ONE_AT_A_TIME = threading.Lock()  # so that one request does not slow the time measured for another


def _number(query, name, default, lo, hi, kind=int):
    value = kind(query.get(name, [default])[0])
    if not lo <= value <= hi:  # also refuses nan
        raise ValueError(f"{name} must be from {lo} to {hi}")
    return value


def _keypoints(features):
    k = features.keypoints
    k = k[np.argsort(-np.abs(k["response"]), kind="stable")[:DRAWN_KEYPOINTS]]
    return np.round(np.stack([k["x"], k["y"], k["scale"], k["kind"]], 1).astype(float), 2).tolist()


def run(body, query):
    """The gray bytes of two photos, one after the other, and the settings -> what the page draws."""
    wa, ha, wb, hb = (_number(query, n, 0, 32, MAX_SIDE) for n in ("wa", "ha", "wb", "hb"))
    if len(body) != wa * ha + wb * hb:
        raise ValueError("the photos do not have the sizes given")
    pixels = np.frombuffer(body, np.uint8)
    a, b = pixels[: wa * ha].reshape(ha, wa), pixels[wa * ha:].reshape(hb, wb)
    preset = query.get("preset", ["default"])[0]
    if preset not in ("default", "embedded"):
        raise ValueError("preset must be default or embedded")
    settings = {n: _number(query, n, 0, 0, 1) for n in ("grow", "saddles") if n in query}
    if "max_keypoints" in query:
        settings["max_keypoints"] = _number(query, "max_keypoints", 8192, 100, 32768)
    rotation = math.radians(_number(query, "rotation", 0, -360, 360, float)) if "rotation" in query else None
    matcher = dashcv.Matcher(preset=None if preset == "default" else preset, **settings)
    with _ONE_AT_A_TIME:
        start = time.perf_counter()
        fa, fb, _, info = matcher.match(a, b, rotation)
        ms = 1000 * (time.perf_counter() - start)
    pa, pb = info["points"]
    return {"matches": np.round(np.concatenate([pa, pb], 1).astype(float), 2).tolist(), "ratios": np.round(info["ratios"].astype(float), 3).tolist(),
            "keypoints_a": _keypoints(fa), "keypoints_b": _keypoints(fb), "found_a": len(fa), "found_b": len(fb),
            "rotation": math.degrees(info["rotation"]), "support": float(info["support"]), "given_rotation": rotation is not None, "ms": ms, "version": dashcv.version()}


def server(port=0, photos=()):
    """An HTTP server on 127.0.0.1 that has not started yet. photos: none, or the two files the page should open with."""
    photos = [pathlib.Path(p) for p in photos]
    contents = [p.read_bytes() for p in photos]
    names = [p.name for p in photos]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data, kind="application/json"):
            self.send_response(status)
            for key, value in (("Content-Type", kind), ("Content-Length", str(len(data))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff")):
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def error(self, status, text):
            self.reply(status, json.dumps({"error": text}).encode())

        def local(self):
            """Refuses a page from elsewhere that reaches this server under another name (DNS rebinding)."""
            if (self.headers.get("Host") or "").rsplit(":", 1)[0] in LOOPBACK:
                return True
            self.error(403, "this server answers only to 127.0.0.1")
            return False

        def do_GET(self):
            if not self.local():
                return
            path = urlsplit(self.path).path
            if path == "/":
                self.reply(200, PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/photos":
                self.reply(200, json.dumps(names).encode())
            elif path in [f"/photo/{i}" for i in range(len(contents))]:
                self.reply(200, contents[int(path[-1])], "application/octet-stream")
            else:
                self.error(404, "not found")

        def do_POST(self):
            # Read the body before any refusal: closing with it unread resets the connection on Windows, and the refusal is lost.
            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError:
                size = -1
            body = self.rfile.read(size) if 0 < size <= MAX_BODY else b""
            if not self.local():
                return
            url = urlsplit(self.path)
            if url.path != "/match":
                return self.error(404, "not found")
            if self.headers.get("X-Dash-View") != "1":  # another website cannot send this header without permission, and none is given
                return self.error(403, "only the page of this server may ask")
            if not 0 < size <= MAX_BODY:
                return self.error(413, "photos too large")
            try:
                result = run(body, parse_qs(url.query))
            except (ValueError, dashcv.Error) as e:
                return self.error(400, str(e))
            self.reply(200, json.dumps(result).encode())

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv=None):
    p = argparse.ArgumentParser(prog="dash-view", description="See what DASH matches between two photos, in your browser.")
    p.add_argument("photos", nargs="*", help="two photos to open with (optional)")
    p.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: any free one)")
    p.add_argument("--no-browser", action="store_true", help="only print the address")
    args = p.parse_args(argv)
    if len(args.photos) not in (0, 2):
        p.error("name two photos, or none")
    try:
        httpd = server(args.port, args.photos)
    except OSError as e:
        print(f"dash-view: {e}", file=sys.stderr)
        return 1
    address = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"DASH viewer at {address}  (Ctrl-C stops it)", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DASH viewer</title>
<style>
:root{--bg:#0e1117;--panel:#1a1f29;--ink:#eceff4;--dim:#8c96a5;--blue:#50aaff;--line:#2c3443}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
header{padding:14px 20px 6px}h1{margin:0;font-size:20px}header p{margin:2px 0 0;color:var(--dim)}
.bar{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;padding:10px 20px}
.drop{flex:1 1 260px;border:1px dashed var(--line);border-radius:8px;padding:10px 12px;cursor:pointer;background:var(--panel);overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.drop.over,.drop:focus-visible{border-color:var(--blue)}
label{color:var(--dim);display:inline-flex;gap:6px;align-items:center}
select,button,input[type=number]{background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:5px 8px;font:inherit}
button{cursor:pointer}button.main{background:var(--blue);border-color:var(--blue);color:#06101c;font-weight:600}button:disabled{opacity:.45;cursor:default}
input[type=number]{width:84px}
#stats{display:flex;flex-wrap:wrap;gap:8px;padding:0 20px}
.stat{background:var(--panel);border-radius:8px;padding:8px 14px;min-width:110px}.stat b{display:block;font-size:20px}.stat span{color:var(--dim);font-size:12px}
#message{padding:6px 20px;color:#ffa046;min-height:30px}
#stage{padding:0 20px 20px}canvas#view{width:100%;display:block;border-radius:8px;touch-action:none}
#zoom{display:flex;gap:10px;align-items:center;padding-top:10px;color:var(--dim);flex-wrap:wrap}#zoom[hidden]{display:none}#zoom canvas{width:200px;height:200px;background:var(--panel);border-radius:8px}
input[type=file]{display:none}
</style></head><body>
<header><h1>DASH viewer</h1><p>Drop two photos of the same place or thing. Nothing leaves this computer.</p></header>
<div class="bar">
  <div class="drop" id="dropA" tabindex="0" role="button">Photo A: drop or click</div>
  <div class="drop" id="dropB" tabindex="0" role="button">Photo B: drop or click</div>
  <input type="file" id="fileA" accept="image/*"><input type="file" id="fileB" accept="image/*">
  <button class="main" id="go" disabled>Match</button>
</div>
<div class="bar">
  <label>Preset <select id="preset"><option value="default">default</option><option value="embedded">embedded</option></select></label>
  <label><input type="checkbox" id="grow"> grow</label>
  <label><input type="checkbox" id="saddles"> saddles</label>
  <label>Keypoints <select id="max"><option value="">preset's own</option><option>2048</option><option>4096</option><option>8192</option><option>16384</option></select></label>
  <label>Longest side <select id="side"><option>640</option><option>1200</option><option selected>1600</option><option>3200</option></select></label>
  <label>Rotation, degrees <input type="number" id="rotation" placeholder="find it" min="-360" max="360" step="any"></label>
</div>
<div class="bar">
  <label>Show <select id="mode"><option value="lines">match lines</option><option value="dots">matched points, coloured by place</option><option value="motion">movement from A to B</option><option value="keys">keypoints</option></select></label>
  <label>How many to draw <input type="range" id="count" min="10" max="2000" value="300"></label>
  <label><input type="checkbox" id="stack"> B below A</label>
  <button id="save" disabled>Save picture</button>
</div>
<div id="stats"></div>
<div id="message" role="status"></div>
<div id="stage"><canvas id="view" width="1200" height="10"></canvas>
<div id="zoom" hidden><canvas id="zoomA" width="200" height="200"></canvas><canvas id="zoomB" width="200" height="200"></canvas><span id="pick"></span></div></div>
<script>
"use strict";
const $ = id => document.getElementById(id);
const photos = [null, null];
let result = null, picked = -1, places = [], busy = false, generation = 0;

function say(text) { $("message").textContent = text; }
function hue(x, y, w, h) { return `hsl(${Math.round((x / w * 300 + y / h * 60) % 360)} 95% 62%)`; }

async function load(which, blob, name) {
  let bitmap;
  try { bitmap = await createImageBitmap(blob, {imageOrientation: "from-image"}); }
  catch (e) { say(`${name}: this browser cannot read that picture. Save it as JPEG or PNG (iPhone HEIC opens in Safari only).`); return false; }
  photos[which] = {bitmap, name};
  resize(which);
  $(which ? "dropB" : "dropA").textContent = `Photo ${"AB"[which]}: ${name}`;
  changed();
  return true;
}

function resize(which) {
  const p = photos[which], longest = Number($("side").value);
  const k = Math.min(1, longest / Math.max(p.bitmap.width, p.bitmap.height));
  const c = document.createElement("canvas");
  c.width = Math.round(p.bitmap.width * k); c.height = Math.round(p.bitmap.height * k);
  const g = c.getContext("2d", {willReadFrequently: true});
  g.fillStyle = "#000"; g.fillRect(0, 0, c.width, c.height);
  g.drawImage(p.bitmap, 0, 0, c.width, c.height);
  const rgba = g.getImageData(0, 0, c.width, c.height).data, gray = new Uint8Array(c.width * c.height);
  for (let i = 0; i < gray.length; i++) gray[i] = (rgba[4 * i] * 299 + rgba[4 * i + 1] * 587 + rgba[4 * i + 2] * 114 + 500) / 1000 | 0;
  p.picture = c; p.gray = gray;
}

function changed() {
  generation++; result = null; picked = -1;
  $("stats").replaceChildren(); $("zoom").hidden = true; $("save").disabled = true;
  $("go").disabled = busy || !(photos[0] && photos[1]);
  draw();
}

function stat(value, label) {
  const d = document.createElement("div"), b = document.createElement("b"), s = document.createElement("span");
  d.className = "stat"; b.textContent = value; s.textContent = label; d.append(b, s); $("stats").append(d);
}

async function match() {
  if (busy || !(photos[0] && photos[1])) return;
  busy = true; $("go").disabled = true; say("Matching...");
  const [a, b] = photos, mine = generation;
  const settings = {preset: $("preset").value};
  if ($("grow").checked) settings.grow = 1;
  if ($("saddles").checked) settings.saddles = 1;
  if ($("max").value) settings.max_keypoints = $("max").value;
  if ($("rotation").value !== "") settings.rotation = $("rotation").value;
  try {
    const data = await solve(a, b, settings);
    if (mine === generation) {
      result = data; picked = -1; $("zoom").hidden = true; $("save").disabled = false; $("stats").replaceChildren();
      stat(data.matches.length, "matches");
      stat(`${Math.round(data.ms)} ms`, TIMED);
      stat(`${data.rotation.toFixed(1)}°`, data.given_rotation ? "rotation, as given" : `rotation found, ${Math.round(100 * data.support)}% of votes`);
      stat(`${data.found_a} / ${data.found_b}`, "keypoints in A / B");
      say(data.matches.length < 15 ? "Very few matches. The photos may not overlap, or differ too much in light or viewpoint for DASH." : "Point at a match to look at it closely.");
      draw();
    } else say("");
  } catch (e) { say(`Could not match: ${e.message}`); }
  busy = false; $("go").disabled = !(photos[0] && photos[1]);
}

function layout() {
  const stack = $("stack").checked, gap = 12, W = 1600;
  const sizes = photos.map(p => p ? [p.picture.width, p.picture.height] : [4, 3]);
  if (stack) {
    const k = sizes.map(s => Math.min(W / s[0], 900 / s[1]));
    const h = sizes.map((s, i) => s[1] * k[i]);
    return {W, H: h[0] + gap + h[1], at: [{x: (W - sizes[0][0] * k[0]) / 2, y: 0, k: k[0]}, {x: (W - sizes[1][0] * k[1]) / 2, y: h[0] + gap, k: k[1]}]};
  }
  const wide = (W - gap) / 2, k = sizes.map(s => Math.min(wide / s[0], 1100 / s[1]));
  return {W, H: Math.max(sizes[0][1] * k[0], sizes[1][1] * k[1]), at: [{x: 0, y: 0, k: k[0]}, {x: wide + gap, y: 0, k: k[1]}]};
}

function on(at, x, y) { return [at.x + (x + 0.5) * at.k, at.y + (y + 0.5) * at.k]; }

function dot(g, [x, y], r, colour) { g.fillStyle = colour; g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); g.fill(); }

function draw() {
  const view = $("view"), g = view.getContext("2d");
  if (!photos[0] && !photos[1]) { view.height = 10; return; }
  const l = layout();
  view.width = l.W; view.height = Math.ceil(l.H);
  g.fillStyle = "#1a1f29"; g.fillRect(0, 0, view.width, view.height);
  photos.forEach((p, i) => { if (p) g.drawImage(p.picture, l.at[i].x, l.at[i].y, p.picture.width * l.at[i].k, p.picture.height * l.at[i].k); });
  places = [];
  if (!result) return;
  const mode = $("mode").value, m = result.matches, [w, h] = [photos[0].picture.width, photos[0].picture.height];
  if (mode === "keys") {
    [result.keypoints_a, result.keypoints_b].forEach((keys, i) => {
      g.lineWidth = 1.2;
      for (const [x, y, scale, kind] of keys.slice(0, Number($("count").value))) {
        const [u, v] = on(l.at[i], x, y);
        g.strokeStyle = kind === 0 ? "#ffa046" : kind === 1 ? "#6ed28c" : "#d08cff";
        g.beginPath(); g.arc(u, v, Math.max(2, scale * 2 * l.at[i].k), 0, 2 * Math.PI); g.stroke();
      }
    });
    return;
  }
  const step = mode === "dots" ? 1 : Math.max(1, m.length / Number($("count").value));
  for (let j = 0; j < m.length; j += step) {
    const i = Math.floor(j), [xa, ya, xb, yb] = m[i], colour = hue(xa, ya, w, h);
    const p = on(l.at[0], xa, ya), q = on(l.at[1], xb, yb);
    places.push([i, p, q]);
    g.strokeStyle = colour; g.lineWidth = 1;
    if (mode === "lines") { g.globalAlpha = 0.75; g.beginPath(); g.moveTo(...p); g.lineTo(...q); g.stroke(); g.globalAlpha = 1; dot(g, p, 2.2, colour); dot(g, q, 2.2, colour); }
    else if (mode === "dots") { dot(g, p, 2.6, colour); dot(g, q, 2.6, colour); }
    else {  // where each point of A lies in B, drawn on A at the same relative place
      const there = [l.at[0].x + (xb + 0.5) / photos[1].picture.width * w * l.at[0].k, l.at[0].y + (yb + 0.5) / photos[1].picture.height * h * l.at[0].k];
      g.beginPath(); g.moveTo(...p); g.lineTo(...there); g.stroke(); dot(g, there, 2, colour);
    }
  }
  if (picked >= 0) {
    const [xa, ya, xb, yb] = m[picked], p = on(l.at[0], xa, ya), q = on(l.at[1], xb, yb);
    g.strokeStyle = "#fff"; g.lineWidth = 2.5; g.beginPath(); g.moveTo(...p); g.lineTo(...q); g.stroke();
    for (const c of [p, q]) { g.beginPath(); g.arc(c[0], c[1], 11, 0, 2 * Math.PI); g.stroke(); }
  }
}

function magnify(id, picture, x, y) {
  const c = $(id), g = c.getContext("2d"), half = 32;
  g.imageSmoothingEnabled = false; g.clearRect(0, 0, 200, 200);
  g.drawImage(picture, x + 0.5 - half, y + 0.5 - half, 2 * half, 2 * half, 0, 0, 200, 200);
  g.strokeStyle = "#fff"; g.beginPath(); g.moveTo(100, 78); g.lineTo(100, 94); g.moveTo(100, 106); g.lineTo(100, 122);
  g.moveTo(78, 100); g.lineTo(94, 100); g.moveTo(106, 100); g.lineTo(122, 100); g.stroke();
}

function point(event) {
  if (!result || !places.length) return;
  const view = $("view"), box = view.getBoundingClientRect(), k = view.width / box.width;
  const x = (event.clientX - box.left) * k, y = (event.clientY - box.top) * k;
  let best = -1, near = (30 * k) ** 2;
  for (const [i, p, q] of places) for (const c of [p, q]) { const d = (c[0] - x) ** 2 + (c[1] - y) ** 2; if (d < near) { near = d; best = i; } }
  if (best < 0 || best === picked) return;
  picked = best; draw();
  const [xa, ya, xb, yb] = result.matches[best];
  $("zoom").hidden = false;
  magnify("zoomA", photos[0].picture, xa, ya); magnify("zoomB", photos[1].picture, xb, yb);
  $("pick").textContent = `A (${xa.toFixed(1)}, ${ya.toFixed(1)})  →  B (${xb.toFixed(1)}, ${yb.toFixed(1)})`;
}

[["dropA", "fileA", 0], ["dropB", "fileB", 1]].forEach(([drop, file, which]) => {
  const d = $(drop);
  d.addEventListener("click", () => $(file).click());
  d.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $(file).click(); } });
  $(file).addEventListener("change", e => { const f = e.target.files[0]; if (f) load(which, f, f.name); e.target.value = ""; });
  d.addEventListener("dragover", e => { e.preventDefault(); d.classList.add("over"); });
  d.addEventListener("dragleave", () => d.classList.remove("over"));
  d.addEventListener("drop", async e => {
    e.preventDefault(); e.stopPropagation(); d.classList.remove("over");
    const files = [...e.dataTransfer.files];
    if (files.length > 1) { await load(0, files[0], files[0].name); await load(1, files[1], files[1].name); }
    else if (files[0]) await load(which, files[0], files[0].name);
  });
});
addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", e => e.preventDefault());
$("go").addEventListener("click", match);
$("side").addEventListener("change", () => { photos.forEach((p, i) => { if (p) resize(i); }); changed(); });
for (const id of ["mode", "count", "stack"]) $(id).addEventListener("input", () => { picked = -1; $("zoom").hidden = true; draw(); });
$("view").addEventListener("pointermove", point);
$("view").addEventListener("pointerdown", point);
$("save").addEventListener("click", () => $("view").toBlob(blob => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "dash-matches.png"; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}));

// <backend> where the matching happens: web/build.py puts a version that runs in the browser in place of this block
const TIMED = "this computer, pixels to matches";
async function solve(a, b, settings) {
  const q = new URLSearchParams({wa: a.picture.width, ha: a.picture.height, wb: b.picture.width, hb: b.picture.height, ...settings});
  const answer = await fetch("/match?" + q, {method: "POST", headers: {"X-Dash-View": "1"}, body: new Blob([a.gray, b.gray])});
  const data = await answer.json();
  if (!answer.ok) throw new Error(data.error);
  return data;
}
(async () => {
  const names = await (await fetch("/photos")).json();
  for (let i = 0; i < names.length; i++) if (!await load(i, await (await fetch(`/photo/${i}`)).blob(), names[i])) return;
  if (names.length === 2) match();
})();
// </backend>
</script></body></html>
"""

if __name__ == "__main__":
    sys.exit(main())
