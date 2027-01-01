"""The check that runs before anything is uploaded to PyPI, and the command line tools without their optional packages."""
import builtins
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_release", ROOT / "scripts/check_release.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

GOOD = ["dashcv-1.0.0.tar.gz", *(f"dashcv-1.0.0-py3-none-{p}.whl" for p in ("manylinux_2_27_x86_64.manylinux_2_28_x86_64", "manylinux_2_28_aarch64", "macosx_11_0_arm64", "win_amd64"))]
LOG = "## 1.0.0 (2026-12-30)\n"


def test_a_complete_release_passes():
    assert R.problems(GOOD, "1.0.0", "v1.0.0", LOG) == []


def test_each_mistake_is_named():
    assert any("Windows" in p for p in R.problems(GOOD[:-1], "1.0.0", changelog=LOG))
    assert any("unexpected" in p for p in R.problems(GOOD + ["dashcv-1.0.0-py3-none-linux_x86_64.whl"], "1.0.0", changelog=LOG))
    assert any("tag" in p for p in R.problems(GOOD, "1.0.0", "v0.9", LOG))
    assert any("CHANGELOG" in p for p in R.problems(GOOD, "1.0.0", changelog=""))


def test_the_versions_agree():
    v = R.version()
    assert f'version = "{v}"' in (ROOT / "pyproject.toml").read_text()


def test_the_tuner_says_what_to_install(monkeypatch, capsys):
    real = builtins.__import__

    def without_pycolmap(name, *a, **k):
        if name == "pycolmap":
            raise ImportError(name)
        return real(name, *a, **k)

    for m in [m for m in sys.modules if m == "pycolmap" or m.startswith("dash_tune")]:
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.setattr(builtins, "__import__", without_pycolmap)
    from dash_tune.__main__ import main

    assert main(["--images", "x", "--reference", "y"]) == 1
    assert "dashcv[colmap]" in capsys.readouterr().err


def test_the_example_asks_for_this_version():
    major_minor = R.version().rsplit(".", 1)[0]
    assert f"find_package(dashsdk {major_minor} REQUIRED)" in (ROOT / "examples/CMakeLists.txt").read_text()
