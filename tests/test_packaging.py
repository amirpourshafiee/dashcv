"""What the pip package relies on. The package itself is built and checked by .github/workflows/packages.yml and scripts/check_install.py."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from dashcv import native

ROOT = Path(__file__).parents[1]
CODE = """
import sys
for m in ('cv2', 'torch', 'scipy'): sys.modules[m] = None
import numpy as np
y, x = np.mgrid[:200, :260]; r = np.random.default_rng(0); im = np.full((200, 260), 110.)
for _ in range(120): im += r.uniform(-90, 90) * np.exp(-((x - r.uniform(0, 260))**2 + (y - r.uniform(0, 200))**2) / (2 * r.uniform(3, 9)**2))
im = im.clip(0, 255).astype(np.uint8)
from dashcv import DASH, DashPairMatcher, match
for kw in (dict(), dict(consistent=True), dict(saddles=True), dict(backend='python', consistent=True)):
    assert len(DashPairMatcher(300, **kw).match(im, im, angle=0.)[0]) > 30
f = DASH(300).detect_and_compute(im); assert len(match(f[2], f[2], f[1], f[1])[0]) > 30
"""


@pytest.mark.parametrize("use_core", ["0", "1"])
def test_it_needs_nothing_but_numpy(use_core):
    r = subprocess.run([sys.executable, "-c", CODE], env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "DASHCV_NATIVE": use_core}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("flags, ok", [("fpu sse2 avx avx2 fma bmi2", True), ("fpu sse2 avx", False), ("avx2 sse2", False)])
def test_old_processors_get_the_python_version(tmp_path, flags, ok):
    f = tmp_path / "cpuinfo"
    f.write_text(f"processor : 0\nflags\t\t: {flags}\n")
    assert native.runs_here(f) == ok


def test_every_source_file_is_compiled():
    script = (ROOT / "scripts/build_native.sh").read_text()
    assert set(re.findall(r"native/(\w+\.cpp)", script)) == {f.name for f in (ROOT / "native").glob("*.cpp")}


def test_the_license_texts_are_shipped():
    text = (ROOT / "native/LICENSES.txt").read_text()
    assert all(x in text for x in ("Wenzel Jakob", "Evan Nemerson", "Apache License", "kornia"))
    assert "native/LICENSES.txt" in (ROOT / "pyproject.toml").read_text()


@pytest.mark.parametrize("missing, in_sdk, fallback", [(True, True, True), (True, False, False), (False, True, False)])
def test_a_mac_without_cpp_headers_builds_with_those_of_the_sdk(tmp_path, missing, in_sdk, fallback):
    """macOS upgrades can remove the headers from the command line tools. Acted out with stand-ins for uname, xcrun and the compiler."""
    repo, tools, headers = tmp_path / "repo", tmp_path / "bin", tmp_path / "sdk/usr/include/c++/v1"
    (repo / "scripts").mkdir(parents=True)
    (repo / "native/simde/x86").mkdir(parents=True)
    (repo / "native/simde/x86/avx2.h").touch()  # so that nothing is downloaded
    (repo / "scripts/build_native.sh").write_text((ROOT / "scripts/build_native.sh").read_text())
    headers.mkdir(parents=True)
    if in_sdk:
        (headers / "cstdint").touch()
    tools.mkdir()
    log = tmp_path / "flags"
    for name, body in {"uname": 'case "$1" in -s) echo Darwin;; *) echo arm64;; esac', "xcrun": f'echo "{tmp_path}/sdk"', "python-stub": "echo",
                       "compiler": f'case "$*" in *-fsyntax-only*) cat >/dev/null; exit {int(missing)};; *) echo "$*" > "{log}";; esac'}.items():
        (tools / name).write_text(f"#!/bin/bash\n{body}\n")
        (tools / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "CXX": "compiler", "PYTHON": "python-stub", "OUT": str(tmp_path / "out.so")}
    r = subprocess.run(["bash", str(repo / "scripts/build_native.sh")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (f"-nostdinc++ -isystem {headers}" in log.read_text()) == fallback
