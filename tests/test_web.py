"""The browser demo: its page is made from the viewer's, and a built copy, where there is one, finds what the library finds."""
import importlib.util
import json
import pathlib
import re
import shutil
import subprocess

import numpy as np
import pytest

import dashcv

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("web_build", ROOT / "web/build.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)
NODE = shutil.which("node")


def test_the_demo_page_has_the_browser_backend_and_no_server_calls():
    html = W.demo(W.page())
    assert 'new Worker("worker.js")' in html and 'id="sample"' in html
    assert '"/match?"' not in html and 'fetch("/photos")' not in html and "X-Dash-View" not in html
    assert "not uploaded" in html and "neural matchers do far better" in html


def test_a_changed_viewer_page_is_noticed():
    with pytest.raises(SystemExit):
        W.demo(W.page().replace("<title>DASH viewer</title>", "<title>other</title>"))


@pytest.mark.skipif(not NODE, reason="needs node")
def test_the_scripts_parse(tmp_path):
    (tmp_path / "page.js").write_text(re.search(r"<script>(.*)</script>", W.demo(W.page()), re.S)[1], encoding="utf8")
    for script in (tmp_path / "page.js", ROOT / "web/worker.js"):
        subprocess.run([NODE, "--check", str(script)], check=True)


@pytest.mark.skipif(not NODE or not (ROOT / "web/site/dash.wasm").exists(), reason="needs node and a built demo (web/build.sh)")
def test_the_built_demo_matches_like_the_library(tmp_path):
    rng = np.random.default_rng(0)
    img = np.full((400, 520), 128, np.uint8)
    for _ in range(900):
        x, y, r = rng.integers(0, 510), rng.integers(0, 390), rng.integers(3, 14)
        img[y:y + r, x:x + r] = rng.integers(0, 256)
    a, b = img[:360, :480].copy(), img[9:369, 17:497].copy()
    a.tofile(tmp_path / "a")
    b.tofile(tmp_path / "b")
    script = """const [site, dir] = process.argv.slice(1), fs = require('fs');
require(site + '/dash.js')().then(M => {
  const load = f => { const d = fs.readFileSync(dir + '/' + f), p = M._malloc(d.length); M.HEAPU8.set(d, p); return p; };
  const status = M._dash_run(load('a'), 480, 360, load('b'), 480, 360, 0, 0, 0, 0, 0, 0), at = M._dash_result() / 4;
  console.log(JSON.stringify({status, matches: Array.from(M.HEAPF32.subarray(at + 7, at + 7 + 4 * M.HEAPF32[at]))}));
});"""
    r = json.loads(subprocess.run([NODE, "-e", script, str(ROOT / "web/site"), str(tmp_path)], capture_output=True, text=True, check=True).stdout)
    web = np.array(r["matches"]).reshape(-1, 4)
    native = np.concatenate(dashcv.match(a, b), 1)
    assert r["status"] == 0 and len(native) > 100 and abs(len(web) - len(native)) <= 0.05 * len(native)
    assert np.mean([np.abs(web - row).sum(1).min() < 0.5 for row in native]) > 0.9
    assert np.mean(np.linalg.norm(web[:, 2:] - web[:, :2] + (17, 9), axis=1) < 2) > 0.9
