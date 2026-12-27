# DASH: fast image matching without a neural network

[![tests](https://github.com/amirpourshafiee/dashcv/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/amirpourshafiee/dashcv/actions/workflows/tests.yml)

DASH finds the same points in two photos. It runs on a CPU, in C++, and needs nothing but NumPy.

```bash
pip install git+https://github.com/amirpourshafiee/dashcv
```

```python
from dashcv import DashPairMatcher

points_a, points_b, info = DashPairMatcher(consistent=True).match(photo_a, photo_b)   # grayscale uint8 arrays; any in-plane rotation
```

- **Upright photos:** `match(..., angle=0)` skips the search for the rotation.
- **More accurate, slower:** `DashPairMatcher(16384, consistent=True)` uses twice the keypoints.
- **One photo:** `DASH(8192).detect_and_compute(photo)` returns keypoints, their kind and 8-bit descriptors. `match` compares two sets of them.
- **Requirements:** Linux or macOS, Python 3.10 or newer, and a C++17 compiler (macOS: `xcode-select --install`; Debian or Ubuntu: `apt install g++`).
  Without a compiler, or on Windows (not tested there), set `DASHCV_NATIVE=0` before installing. That gives the Python version, about 12 times slower.

`dash` is another project on the Python package index, hence the name `dashcv`.

## How good is it?

Relative camera pose on 1462 photo pairs from 17 ETH3D scenes that played no part in DASH's design. AUC@5 is the area under the pose-error curve up to 5 degrees; higher is better.

| method | AUC@5 | time per pair, 2 CPU cores |
|---|---|---|
| **DASH**, 16384 keypoints | 87.3 | 0.27 s |
| ALIKED + LightGlue, 2048 keypoints | 86.2 | 8.4 s |
| **DASH** (8192 keypoints) | 84.9 | 0.18 s |
| DSP-SIFT (COLMAP) | 79.8 | 4.9 s |
| RootSIFT (OpenCV) | 77.5 | 0.67 s |
| XFeat + LighterGlue, 4096 keypoints | 73.0 | 1.7 s |
| AKAZE (OpenCV) | 56.5 | 0.90 s |
| SURF (OpenCV) | 51.2 | 2.0 s |
| ORB (OpenCV) | 37.7 | 0.30 s |

DASH is run with `consistent=True`. Times leave out pose estimation. Those of ALIKED, DSP-SIFT and XFeat come from separate runs on the same kind of machine; how they compare: [`benchmark/README.md`](benchmark/README.md#times).
DASH is C++ written for CPUs, while ALIKED and XFeat run in PyTorch.
The error of every pair is in [`benchmark/eth3d_errors.json`](benchmark/eth3d_errors.json), and `python benchmark/scores.py` computes the accuracy column from it. How the test was set up: [`benchmark/README.md`](benchmark/README.md).

**Where DASH is not the best choice**

- **ALIKED + LightGlue with more keypoints is more accurate:** 88.5 with 4096 and 89.4 with 8192, on a GPU.
- **Few keypoints:** with 2048, DASH scores 65.9, below ALIKED with a plain ratio test (75.9).
- **A fast GPU:** neural methods lose most of their time disadvantage there.
- **Indoors:** on ScanNet-1500, XFeat with LighterGlue is better (20.0 against 16.2).
- **OpenCV's MAGSAC++ as the pose estimator:** ALIKED + LightGlue is ahead on MegaDepth-1500 (63.1 against 61.0).

## How it works

1. **Detector:** extrema of the determinant of the Hessian over scale, on a pyramid that is halved only once no detail is lost.
2. **Descriptor:** gradients around a keypoint are pooled over three patch sizes, on square and polar grids, and a linear projection fitted once turns them into 128 8-bit numbers.
3. **Rotation:** found once per photo pair by voting, so that keypoints need no orientation of their own.
4. **Matching:** dark blobs are compared with dark ones and bright with bright. With `consistent=True`, AdaLAM keeps the matches that agree with their neighbours.

The ideas behind it: Lindeberg (scale selection, det-Hessian), DSP-SIFT (Dong and Soatto), whitened descriptors (Mukundan et al.) and AdaLAM (Cavalli et al.).

## DASH SDK

A commercial version is in development. It adds correction for strong changes of viewpoint, match growing, an NVIDIA and Apple GPU version, a faster CPU mode and a model trained on 3D scenes. On the test above its most accurate
setting scores 91.6 in 0.65 s (scored on a GPU, timed on 2 CPU cores). It is not part of this repository. To ask about it, contact [@amirpourshafiee](https://github.com/amirpourshafiee).

## Development

```bash
pip install pybind11 pytest opencv-python-headless && bash scripts/build_native.sh && python -m pytest -q
```

GitHub runs the tests on Linux x86, Linux ARM and an Apple silicon Mac, with and without the C++ core. Releases to PyPI: [`docs/releasing.md`](docs/releasing.md).

## License

MIT (`LICENSE`). Third-party parts and the data behind the model: [`NOTICE.md`](NOTICE.md).
