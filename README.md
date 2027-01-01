# DASH: find the same points in two photos, on a CPU

DASH takes two photos of the same thing and returns the pixel positions that show the same physical points. That is the first step of 3D reconstruction, camera tracking and image alignment.

It uses no neural network and no graphics card. It is a C++ library with a small Python interface, and NumPy is its only Python dependency.

![Matches in a brick yard](https://raw.githubusercontent.com/amirpourshafiee/dashcv/main/engine/docs/images/matches/brick_yard.jpg)

*Five methods on one pair of photos (blue: correct, orange: wrong), drawn with the research code. Photos: [Poly Haven](https://polyhaven.com), CC0.*

## Install

```bash
pip install dashcv
```

Or straight from the source: `pip install git+https://github.com/amirpourshafiee/dashcv` (needs a C++17 compiler).

Runs on Linux, macOS and Windows, on x86-64 with AVX2 (about 2013 or newer) or 64-bit ARM.

## Use

```python
import cv2
import dashcv

a = cv2.imread("left.jpg", cv2.IMREAD_GRAYSCALE)   # any 2-D array of 8-bit gray values works; OpenCV is not required
b = cv2.imread("right.jpg", cv2.IMREAD_GRAYSCALE)

points_a, points_b = dashcv.match(a, b)            # two n x 2 arrays: points_a[i] and points_b[i] are the same point
```

The second photo may be turned by any angle. Pixel (0, 0) is the centre of the top left pixel.

Matching many pairs? Make one `Matcher` and reuse it:

```python
m = dashcv.Matcher()                        # balanced default
m = dashcv.Matcher(preset="embedded")       # tuned for small photos on processors without a graphics or neural chip
m = dashcv.Matcher(grow=1, saddles=1, max_keypoints=16384)   # more and more exact matches, more time

features_a, features_b, pairs, info = m.match(a, b)
points_a, points_b = info["points"]         # use these: with grow, some matches are not keypoints
```

One photo against many: `extract` each photo once, then `match_features`. To find which of many photos shows the same place, use `dashcv.Index`.

## See it

**[Try it in your browser](https://amirpourshafiee.github.io/dashcv/)**: nothing to install, and your photos are not uploaded. It is a few times slower there than the native library ([how it is built](https://github.com/amirpourshafiee/dashcv/blob/main/web/README.md)).

```bash
dash-view                      # opens a page in your browser: drop two photos on it
dash-view left.jpg right.jpg   # or name them
```

Draws the matches, keypoints and movement, shows the time and the rotation found, and magnifies any match you point at. The page is served to your computer only. Until the next release, install from source for this, or run [`python/dashcv/view.py`](https://github.com/amirpourshafiee/dashcv/blob/main/python/dashcv/view.py) as a script.

## Should you use it?

**Yes, if** you work on a processor alone, want something small that starts instantly, and your two photos were taken under similar light with the same kind of camera.

**No, if** the photos differ a lot in light, season or sensor, or show plain walls and floors. Neural matchers such as [LoMa](https://github.com/davnords/LoMa) are far more accurate there, and with a graphics or neural chip they are also fast.

## How good is it?

Camera pose accuracy on 1462 photo pairs from 17 [ETH3D](https://www.eth3d.net) test scenes. Settings were chosen on 8 other scenes, but the test pairs have been scored several times during development. AUC@5 is the area under the pose error curve up to 5 degrees; higher is better.

| method | AUC@5 |
|---|---|
| **DASH**, all options on, 16384 keypoints | 89.8 |
| ALIKED + LightGlue, 8192 keypoints | 89.4 |
| ALIKED + LightGlue, 4096 keypoints | 88.5 |
| **DASH**, 16384 keypoints | 87.2 |
| ALIKED + LightGlue, 2048 keypoints | 86.2 |
| **DASH**, 8192 keypoints | 85.2 |
| DSP-SIFT (COLMAP) | 79.8 |
| RootSIFT (OpenCV) | 77.5 |
| XFeat + LighterGlue, 4096 keypoints | 73.0 |
| AKAZE (OpenCV) | 56.5 |
| SURF (OpenCV) | 51.2 |
| ORB (OpenCV) | 37.7 |

The top two rows are level, not a lead for DASH. On harder benchmarks the picture changes. Higher is better:

| method | HardMatch | WxBS |
|---|---|---|
| LoMa-B | 53.2 | 68.8 |
| ALIKED + LightGlue | 33.3 | 36.0 |
| XFeat + LighterGlue | 27.0 | 28.6 |
| DASH | 25.0 | 10.3 |
| RootSIFT | 17.1 | 7.3 |

Time on a Pixel 4 phone, processor only, one pair of 480 x 640 photos: DASH embedded 166 ms, SIFT 347 ms, LoMa "nano" (the fastest LoMa at least as accurate) 1426 ms, ORB with 1000 points 73 ms (much less accurate).

Every benchmark, how it was run and where DASH loses: **[the writeup](https://github.com/amirpourshafiee/dashcv/blob/main/docs/writeup.md)**. A paper draft: [paper/dash.pdf](https://github.com/amirpourshafiee/dashcv/blob/main/paper/dash.pdf).

## Also in this repository

| what | where |
|---|---|
| C interface and C++ wrapper (`find_package(dashsdk)`, target `dashsdk::dashsdk`) | [`include/`](https://github.com/amirpourshafiee/dashcv/blob/main/include/dashsdk/dashsdk.h), [building](https://github.com/amirpourshafiee/dashcv/blob/main/docs/building.md), [versioning](https://github.com/amirpourshafiee/dashcv/blob/main/docs/versioning.md) |
| COLMAP plugin: `pip install "dashcv[colmap]"`, then `dash-colmap --help` | [COLMAP](https://github.com/amirpourshafiee/dashcv/blob/main/docs/colmap.md) |
| Find the best settings for your own photos: `dash-tune` | [tuning](https://github.com/amirpourshafiee/dashcv/blob/main/docs/tuning.md) |
| Android, 64-bit ARM Linux and iPhone speed tests | [device test](https://github.com/amirpourshafiee/dashcv/blob/main/apps/devicetest/README.md), [speed test](https://github.com/amirpourshafiee/dashcv/blob/main/apps/speedtest/README.md) |
| Research code: training, GPU version, older benchmarks | [`engine/`](https://github.com/amirpourshafiee/dashcv/blob/main/engine/README.md) |
| Experiments, most with a pass mark written before scoring | [`experiments/`](https://github.com/amirpourshafiee/dashcv/blob/main/experiments/README.md) |

## Develop

```bash
cmake --preset native && cmake --build build/native && ctest --test-dir build/native
pip install -e '.[test]' ./engine && python -m pytest
```

## Cite

```bibtex
@misc{pourshafiee2026dash,
  author = {Amir Pourshafiee},
  title  = {DASH: A Classical Local Feature for Processors, and an Account of Where It Loses},
  year   = {2026},
  url    = {https://github.com/amirpourshafiee/dashcv}
}
```

## License

[MIT](https://github.com/amirpourshafiee/dashcv/blob/main/LICENSE). Third-party code and the data behind the built-in model: [THIRD_PARTY.md](https://github.com/amirpourshafiee/dashcv/blob/main/THIRD_PARTY.md). The test photos belong to their owners and are not included.
