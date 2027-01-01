"""The browser viewer: what its server answers, what it refuses, and that the page's script parses."""
import json
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from dashcv import view

SHIFT = (17, 9)


def scene(seed=0, h=360, w=480):
    rng = np.random.default_rng(seed)
    img = np.full((h + 40, w + 40), 128.0)
    for _ in range(900):
        x, y, r = rng.integers(0, w + 30), rng.integers(0, h + 30), rng.integers(3, 14)
        img[y:y + r, x:x + r] = rng.integers(0, 256)
    return img.astype(np.uint8)


def pair():
    img = scene()
    return img[:360, :480].copy(), img[SHIFT[1]:SHIFT[1] + 360, SHIFT[0]:SHIFT[0] + 480].copy()


def serve(photos=()):
    httpd = view.server(0, photos)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


@pytest.fixture(scope="module")
def base():
    httpd, url = serve()
    yield url
    httpd.shutdown()
    httpd.server_close()


def ask(url, body=None, headers=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(urllib.request.Request(url, data=body, headers=headers or {}), timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def post(base, query="", body=None, headers={"X-Dash-View": "1"}):
    a, b = pair()
    status, data = ask(f"{base}/match?wa=480&ha=360&wb=480&hb=360{query}", a.tobytes() + b.tobytes() if body is None else body, headers)
    return status, json.loads(data)


@pytest.mark.parametrize("query", ["", "&preset=embedded", "&grow=1&saddles=1&max_keypoints=4096", "&rotation=0"])
def test_a_shifted_photo_is_matched_where_it_moved(base, query):
    status, r = post(base, query)
    assert status == 200, r
    m = np.array(r["matches"])
    assert len(m) > 100 and len(r["ratios"]) == len(m)
    moved = m[:, 2:] - m[:, :2]
    assert np.mean(np.linalg.norm(moved + SHIFT, axis=1) < 2) > 0.9
    assert abs(r["rotation"]) < 5 and r["given_rotation"] == ("rotation" in query)
    assert r["found_a"] >= len(r["keypoints_a"]) > 100 and r["ms"] > 0


def test_the_viewer_gives_what_the_library_gives(base):
    a, b = pair()
    pa, pb = view.dashcv.match(a, b)
    assert np.allclose(np.array(post(base)[1]["matches"]), np.concatenate([pa, pb], 1), atol=0.006)


def test_a_blank_photo_gives_no_matches_and_no_error(base):
    status, r = post(base, body=bytes(480 * 360 * 2))
    assert status == 200 and r["matches"] == []


@pytest.mark.parametrize("query, body", [("", b"short"), ("&preset=fast", None), ("&max_keypoints=0", None), ("&grow=2", None), ("&rotation=nan", None), ("&rotation=x", None)])
def test_bad_requests_are_refused_with_a_reason(base, query, body):
    status, r = post(base, query, body)
    assert status == 400 and r["error"]


def test_other_websites_cannot_use_the_server(base):
    assert post(base, headers={})[0] == 403
    assert ask(base + "/", headers={"Host": "evil.example"})[0] == 403
    assert post(base, headers={"X-Dash-View": "1", "Host": "evil.example:80"})[0] == 403


def test_only_the_named_photos_are_served(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"first")
    (tmp_path / "b.jpg").write_bytes(b"second")
    (tmp_path / "c.jpg").write_bytes(b"private")
    httpd, url = serve([tmp_path / "a.jpg", tmp_path / "b.jpg"])
    try:
        assert json.loads(ask(url + "/photos")[1]) == ["a.jpg", "b.jpg"]
        assert ask(url + "/photo/0") == (200, b"first") and ask(url + "/photo/1") == (200, b"second")
        for path in ("/photo/2", "/photo/-1", "/c.jpg", "/photo/../c.jpg"):
            assert ask(url + path)[0] == 404, path
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_one_photo_alone_is_refused():
    with pytest.raises(SystemExit):
        view.main(["only.jpg", "--no-browser"])


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_script_of_the_page_parses(tmp_path):
    script = re.search(r"<script>(.*)</script>", view.PAGE, re.S)[1]
    (tmp_path / "page.js").write_text(script, encoding="utf8")
    subprocess.run(["node", "--check", str(tmp_path / "page.js")], check=True)


def test_the_magnifier_stays_hidden_until_a_match_is_pointed_at():
    from dashcv import view
    assert "#zoom[hidden]{display:none}" in view.PAGE


def test_a_refusal_is_received_even_with_a_large_body(base):
    # closing with the body unread resets the connection, and the client never sees why it was refused
    for _ in range(3):
        status, _ = post(base, body=b"\0" * 8_000_000, headers={})
        assert status == 403
