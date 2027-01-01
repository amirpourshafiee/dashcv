# The research engine

The Python implementation that DASH was developed and first scored with: match growing, an NVIDIA and Apple GPU version (through PyTorch), a model trained on 3D scenes, the training code and the benchmarks.
To use DASH, install the package in the folder above (`pip install dashcv`). This folder installs as `dashengine`, for reproducing results.

**Viewpoint correction (`views=True`) is not part of this release,** because a patent may cover it. Rows with `views` below are records of what was measured before.

```bash
pip install ./engine        # from the top folder of this repository
```

```python
from dashengine import DashPairMatcher

points_a, points_b, info = DashPairMatcher(consistent=True).match(photo_a, photo_b)   # grayscale uint8 arrays; any in-plane rotation
```

- **Options:** `match(..., angle=0)` is for photos that are both upright. `backend="gpu"` runs on an
  NVIDIA or Apple GPU and needs PyTorch: `pip install "./engine[gpu]"`.
- **More accurate, slower:** `DashPairMatcher(16384, saddles=True, grow=True)` finds more matches and places them more exactly, for about 2.3 times the time. It helps most on small photos (about 900 px), and only when
  PoseLib, not OpenCV's MAGSAC++, estimates the pose. See round seventeen in [`docs/experiments.md`](docs/experiments.md).
- **Faster:** `DashPairMatcher(consistent=True, fast=True)` takes about 15 to 30% less time on a CPU (Intel or Apple), and 30 to 45% less on processors without 8-bit dot products.
  On four test sets accuracy changed by -0.4 to +0.8 points of AUC@5, with no consistent loss. A small loss on landmark photos is not excluded, so it is off by default. See round nineteen.
- **Requirements:** Linux or macOS, Python 3.10 or newer, and a C++17 compiler (macOS: `xcode-select --install`; Debian or Ubuntu: `apt install g++`).
  Without a compiler, or on Windows (not tested there), set `DASHCV_NATIVE=0` before installing. That gives the Python version, about 12 times slower.

## How good is it?

Relative camera pose on 1462 photo pairs from 17 ETH3D scenes that played no part in DASH's design. AUC@5 is the area under the pose-error curve up to 5 degrees; higher is better.

| method | AUC@5 | time per pair, 2 CPU cores |
|---|---|---|
| **DASH, everything on** (16384 keypoints, `views`, `saddles`, `grow`) | **91.6** | 0.65 s |
| **DASH**, 16384 keypoints, `views=True` | 89.4 | 0.49 s |
| ALIKED + LightGlue, 8192 keypoints | 89.4 | not timed |
| ALIKED + LightGlue, 4096 keypoints | 88.5 | not timed |
| **DASH**, `views=True` | 88.3 | 0.32 s |
| **DASH**, 16384 keypoints | 87.3 | 0.27 s |
| ALIKED + LightGlue, 2048 keypoints | 86.2 | 8.4 s |
| **DASH** (8192 keypoints) | 84.9 | 0.18 s |
| DSP-SIFT (COLMAP) | 79.8 | 4.9 s |
| RootSIFT (OpenCV) | 77.5 | 0.67 s |
| XFeat + LighterGlue, 4096 keypoints | 73.0 | 1.7 s |
| AKAZE | 56.5 | 0.90 s |
| SURF | 51.2 | 2.0 s |
| ORB | 37.7 | 0.30 s |

Times leave out pose estimation. Those of ALIKED, DSP-SIFT and XFeat come from separate runs on the same kind of machine; DASH took 0.20 to 0.21 s in XFeat's three runs (`results/xfeat_eth3d_timing_*.json`).
DASH is C++ written for CPUs, while ALIKED and XFeat run in PyTorch. "Everything on" was scored with the GPU version, and ALIKED's rows with 4096 and 8192 keypoints on a GPU as well.

The same methods on other sets, AUC@5 with PoseLib as the pose estimator:

| | PhotoTourism, landmarks | PragueParks, park videos | MegaDepth-1500 | ScanNet-1500, indoors |
|---|---|---|---|---|
| DASH (ScanNet: 4096 keypoints) | 62.6 | 63.5 | 65.5 | 16.2 |
| DASH, twice the keypoints, `views=True` | 67.6 | 68.5 | 66.0 | 17.5 |
| DASH, everything on | **68.7** | 68.5 | **66.6** | 19.1 |
| ALIKED 2048 + LightGlue | 67.2 | **69.3** | 65.8 | not run |
| XFeat + LighterGlue | 59.6 | 62.6 | 59.1 | **20.0** |

**Where DASH is not the best choice**

- **Few keypoints:** with 2048 it scores 65.9 on ETH3D, below ALIKED with a plain ratio test (75.9).
- **A fast GPU:** at equal accuracy (89.5 and 89.4) DASH takes 81 ms against 134 on an NVIDIA A10, but 87 against 67 on an A100.
- **OpenCV's MAGSAC++ as the pose estimator:** ALIKED + LightGlue stays ahead on MegaDepth-1500 (63.1 against 61.0), and growing does not help.
- **Indoors:** XFeat + LighterGlue is slightly ahead, within noise of "everything on".
- **Level is not better:** apart from ALIKED with 2048 keypoints on ETH3D, most leads over ALIKED + LightGlue are within the noise once whole scenes are resampled. MegaDepth-1500 partly informed DASH's design, so trust the other sets more.

Every table, with intervals: [`docs/experiments.md`](docs/experiments.md), rounds thirteen to twenty.

## What the matches look like

The same photo pair in every row. Blue: correct. Orange: wrong. Click a picture to enlarge it.

| Brick yard | Burnt warehouse | Old hall | Abandoned bakery |
|---|---|---|---|
| [![Matches of five methods in a brick yard](docs/images/matches/brick_yard.jpg)](docs/images/matches/brick_yard.jpg) | [![Matches of five methods in a burnt warehouse](docs/images/matches/burnt_warehouse.jpg)](docs/images/matches/burnt_warehouse.jpg) | [![Matches of five methods in an old hall](docs/images/matches/old_hall.jpg)](docs/images/matches/old_hall.jpg) | [![Matches of five methods in an abandoned bakery](docs/images/matches/abandoned_bakery.jpg)](docs/images/matches/abandoned_bakery.jpg) |

| correct / all matches | Brick yard | Burnt warehouse | Old hall | Abandoned bakery |
|---|---|---|---|---|
| DASH | 72 / 83 | 81 / 83 | 395 / 422 | 446 / 450 |
| ALIKED + LightGlue | 32 / 47 | 169 / 210 | 266 / 289 | 192 / 218 |
| XFeat + LighterGlue | 88 / 152 | 258 / 362 | 414 / 584 | 38 / 117 |
| SIFT, ratio test | 2 / 45 | 53 / 92 | 203 / 289 | 185 / 211 |
| ORB, ratio test | 1 / 96 | 17 / 115 | 72 / 203 | 69 / 176 |

**These four pairs are illustrations, not a benchmark, and they flatter DASH.** On the 1462 ETH3D test pairs, ALIKED + LightGlue is slightly ahead of this version of DASH (86.2 against 84.9 AUC@5, the area
under the pose-error curve up to 5 degrees). In the brick yard ALIKED's camera pose is also closer (3.6 degrees off, DASH 7.7), though from fewer correct matches.

- **Pairs:** the places were picked by eye; a fixed rule took one pair from each before any method ran.
- **Correct** means within 3 px of the line predicted by the camera positions, which COLMAP worked out from all photos of the place, using SIFT features. A wrong match along that line passes, which is likeliest on
  repeated bricks.
- **Settings:** plain DASH with 8192 keypoints; the others as chosen for ETH3D.
- **Photos:** [Poly Haven](https://polyhaven.com), CC0, so the pictures are free to reuse. Made by `scripts/match_figures.py`.

# The benchmark behind it: what actually improves on SIFT?

DASH came out of this benchmark, which is the rest of this repository. Its code is in `src/ssbench` and needs a clone, not the pip package.

A tested benchmark of SIFT (Scale-Invariant Feature Transform) against learned local features (ALIKED, DISK, LightGlue) for
two-view pose estimation on MegaDepth-1500, followed by twenty rounds of experiments: rotation and scale (one to six), then DASH, its rivals and its speed (seven to twenty). Nearly all of it ran on a
2-core CPU. Negative results are reported with the same care as positive ones.

## What the first rounds showed

**1. On ordinary photo pairs, the learned stack wins by a wide margin.** On all 1500 MegaDepth-1500 pairs, ALIKED + LightGlue +
MAGSAC++ scores 63.5 pose AUC@5 (area under the pose-error curve up to 5 degrees) against 36.5 for SIFT with the ratio test:
**+27.0 points, 95% interval +24.9 to +29.1.**

**2. Learned features are not rotation invariant, and a rotation search fixes most of it.** With the second image rotated at random,
stock ALIKED collapses to 14.7. Describing the second image at four 90-degree turns and keeping the best brings it back to 46.3.

![Rotated real photos](results/figures/final_rotated_auc5.png)

**3. The best system found:** the ALIKED authors' rotation-trained detector, a descriptor fine-tuned here on that frozen detector (v3),
a 2-pass rotation choice made with a linear steerer (steer2), and LightGlue. It scores 53.8 on the rotated pairs, about twice SIFT's 27.9.
It costs half the network passes of the full 4-way search, with no measurable loss in accuracy.

![Paired differences](results/figures/final_paired_differences.png)

Each row is a paired comparison on the same 60 fresh pairs. Filled points have intervals that exclude zero. The v3 descriptor is the
best point estimate, but it is **not** separable from the authors' own weights (+2.8, interval -4.9 to +10.2).

**4. SIFT still wins on large zoom.** On synthetic pairs zoomed 2x to 4x, SIFT succeeds on 88% and the best learned configuration on 68%.
The failures are large zoom-ins, where the zoomed image has little detail left.

![Large zoom](results/figures/final_scale.png)

**5. DASH came out of rounds seven to ten** and is compared above. What each part adds to upright RootSIFT (71.0 AUC@5 on ETH3D): its detector +9.0 [+7.7, +10.4], its descriptor +5.3 [+4.3, +6.4], the AdaLAM filter nothing there.
LightGlue trained on DASH descriptors did not help outdoors (rounds eleven and twelve). For photos turned by any angle, `DashPairMatcher` finds one rotation per pair and scores the same as on upright photos (58.4 on all 1500 MegaDepth pairs, with MAGSAC++).

## What did not work (details in the experiment log)

| attempt | result on fresh real pairs |
|---|---|
| fine-tuning the full ALIKED model for rotation (v1, v2) | below the authors' weights; diagnostics show the detector lost rotation repeatability |
| replacing the 4x search by a linear steerer alone | 9 to 22 AUC@5 points worse than the search |
| image-pyramid detection | helps the ratio test on zoom, nothing with LightGlue, still far behind SIFT |
| "Ziggurat": classical techniques (from SIFT and ORB) on the learned score map (rotation pooling, scale-space extrema, sub-pixel fit, edge rejection, ANMS) | better repeatability, 5 to 7 points lower pose accuracy |
| post-match sub-pixel refinement by patch correlation | +5 to +10 on development pairs, nothing on fresh pairs |

## Quick start

```bash
pip install -r requirements.txt          # tested on Python 3.13; a CPU is enough
PYTHONPATH=src python examples/match_two_images.py photo0.jpg photo1.jpg --out matches.jpg
```

```python
from ssbench.features import load_image
from ssbench.pipeline import RotationRobustMatcher

img0, _ = load_image("photo0.jpg", 640)
img1, _ = load_image("photo1.jpg", 640)
k0, k1, info = RotationRobustMatcher().match(img0, img1)   # matched pixels in each image; any in-plane rotation
print(info)  # chosen rotation, match count
```

### DASH from a clone

```python
import cv2
from dashengine import DashPairMatcher   # first: pip install pybind11 && bash scripts/build_native.sh

k0, k1, info = DashPairMatcher().match(cv2.imread("photo0.jpg", 0), cv2.imread("photo1.jpg", 0))
```

The same matcher runs on a GPU (graphics processing unit) with `DashPairMatcher(backend="gpu")`, with the same accuracy. Per pair at 8192 keypoints, against C++ on
8 threads: NVIDIA A100 18 ms against 85, A10 17 against 69, T4 36 against 96, Apple M1 78 against 88. See "DASH on a GPU" in `docs/experiments.md`.

`RotationRobustMatcher(steer=False)` uses the full 4-way rotation search instead of steer2.

## How it was evaluated

- **Two-view pose on MegaDepth-1500** (the SuperGlue/LoFTR protocol): relative pose from an essential matrix with MAGSAC++; AUC of the
  pose error at 5, 10 and 20 degrees.
- **Rotation experiments:** the second image of each pair is rotated by a random angle in [-180, 180] degrees, and poses are scored in
  the unrotated frame.
- **Development pairs and fresh pairs:** settings were chosen on 60 development pairs. Each final claim was then made on 60 fresh pairs
  that share none of them, with the MAGSAC++ pixel threshold (0.25 px) fixed on the development pairs. When the development and fresh
  results disagreed (round six), the fresh result is the one reported.
- **Paired bootstrap** over pairs (2000 resamples) for every difference. "Separable" means the 95% interval excludes zero.
- **Synthetic pairs** with exact homographies for scale, rotation, viewpoint and illumination, and diagnostic sweeps of detector
  repeatability and descriptor accuracy at ground-truth points.

## Limits

- The rotated real-photo evidence is 60 + 60 pairs from two MegaDepth scenes. Differences under about 8 AUC points are not separable at this size.
- Each fine-tune was trained once, on 2,600 COCO images, on a CPU. LightGlue was not retrained for the fine-tuned descriptor.
- The synthetic tests are warps of a few source photos: useful for mechanisms, not a substitute for real data.

## Repository

| path | contents |
|---|---|
| `src/ssbench/pipeline.py` | the best pipeline as one class |
| `src/ssbench/bench_megadepth.py`, `bench_rotated.py`, `bench_synth.py` | the benchmarks |
| `src/ssbench/finetune.py`, `steerer.py`, `detector.py`, `refine.py`, `diagnose.py` | the experiments |
| `src/dashengine/` | the DASH feature and `DashPairMatcher` |
| `src/dashengine/gpu.py`, `kernels.py`, `dash.metal`, `cuda.py`, `scripts/time_gpu.py`, `scripts/check_gpu_accuracy.py`, `scripts/modal_gpu.py` | DASH on an NVIDIA or Apple GPU, its timing, and its accuracy against the C++ version |
| `src/dashengine/grow.py`, `native/grow.cpp`, `bench_views.py`, `bench_grow.py`, `scripts/report_grow.sh`, `scripts/time_grow.py` | match growing, its benchmarks, report and timing |
| `src/dashengine/adalam.py`, `bench_adalam.py` | the AdaLAM match filter for any feature, and its benchmark |
| `src/ssbench/lg_train.py`, `bench_lightglue_dash.py`, `scripts/modal_lightglue.py` | training LightGlue on DASH descriptors, its test, and the job for a rented GPU |
| `src/ssbench/imc.py`, `docs/imc_protocol.md`, `scripts/run_imc.sh` | the test on unseen photos and the rules fixed before it |
| `src/ssbench/eth3d.py`, `docs/eth3d_protocol.md`, `scripts/run_eth3d.py`, `scripts/report_eth3d.py` | the second test on unseen photos, with ORB, AKAZE, SURF, DSP-SIFT and the contribution of each part |
| `src/ssbench/bench_fast.py`, `scripts/time_fast.py`, `native/match_fast.cpp` | `fast=True`: its test and timing |
| `scripts/time_classic.py` | CPU times of DASH, SIFT, ORB, AKAZE and SURF |
| `scripts/match_figures.py`, `docs/images/matches/` | the match pictures above |
| `src/ssbench/xfeat.py`, `bench_xfeat.py` | XFeat through the authors' code, and its comparison with DASH under two pose estimators |
| `native/`, `scripts/build_native.sh` | optional C++ core for DASH and the slow numeric loops (needs a C++17 compiler and pybind11). Without it, everything runs in Python |
| `checkpoints/` | the fine-tuned descriptor (v3) and its steerer, used by `pipeline.py` |
| `results/` | raw per-pair results (JSON), reports and figures |
| `docs/experiments.md` | **the full experiment log**: all twenty rounds, every table, and the commands that reproduce them |

Tests: `PYTHONPATH=src:tests python -m pytest -q` in this folder. GitHub runs them on Linux x86 when something here changes (`.github/workflows/engine.yml`). Figures: `PYTHONPATH=src python -m ssbench.figures final --md <results> --synth <results>`
(the exact command is in the experiment log).

## License and credits

Code: MIT (`LICENSE`). The checkpoints are derived from ALIKED (BSD-3-Clause). LightGlue, DISK and kornia are Apache-2.0. Data
(MegaDepth, COCO) is not included. See `NOTICE.md` for details. ALIKED is by Zhao et al.; LightGlue by Lindenberger, Sarlin and Pollefeys;
the steerer idea by Bökman et al.
