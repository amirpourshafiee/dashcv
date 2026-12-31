"""python scripts/check_release.py <folder> [--tag v1.0.0]   Refuses an incomplete or mislabelled set of packages: PyPI never lets a file be replaced."""
import argparse
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
SYSTEMS = {"Linux x86": r"manylinux[\w.]*_x86_64", "Linux ARM": r"manylinux[\w.]*_aarch64", "Apple silicon Mac": r"macosx_\w+_arm64", "Windows x86": "win_amd64"}


def version():
    return re.search(r'^__version__ = "(.+?)"', (ROOT / "python/dashcv/__init__.py").read_text(), re.M).group(1)


def problems(names, v, tag=None, changelog=""):
    out = []
    if tag is not None and tag != f"v{v}":
        out.append(f"the release tag is {tag}, but python/dashcv/__init__.py says {v}: expected v{v}")
    if not re.search(rf"^## {re.escape(v)}\b", changelog, re.M):
        out.append(f"CHANGELOG.md has no section for {v}")
    want = {f"source package dashcv-{v}.tar.gz": rf"dashcv-{re.escape(v)}\.tar\.gz"}
    want |= {f"wheel for {s}": rf"dashcv-{re.escape(v)}-py3-none-{r}\.whl" for s, r in SYSTEMS.items()}
    left = set(names)
    for what, pattern in want.items():
        hit = {n for n in left if re.fullmatch(pattern, n)}
        if len(hit) != 1:
            out.append(f"{len(hit)} files instead of 1 for: {what}")
        left -= hit
    return out + [f"unexpected file: {n}" for n in sorted(left)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--tag")
    a = ap.parse_args()
    names = [f.name for f in Path(a.folder).iterdir()]
    p = problems(names, version(), a.tag, (ROOT / "CHANGELOG.md").read_text())
    if p:
        raise SystemExit("\n".join(p))
    print(f"{len(names)} files for {version()}, complete")
