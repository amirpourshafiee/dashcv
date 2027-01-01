# DASH: how it works, and every benchmark

December 2026. [Short version](#the-short-version) · [How it works](#how-it-works) · [Accuracy](#accuracy) · [Speed](#speed) · [Whole tasks](#whole-tasks) · [What did not work](#what-did-not-work) · [Limits](#limits) · [Reproduce](#reproduce)

## The short version

DASH finds the same points in two photos using only a processor. It is built from classical parts, with one small learned matrix.

| question | answer |
|---|---|
| Better than SIFT? | Yes, in every accuracy test here |
| As good as neural matchers? | With all options on, level with ALIKED + LightGlue on ETH3D. Far behind LoMa on hard pairs |
| Fast? | On a phone's processor, 2 times as fast as SIFT and 8 times as fast as the LoMa that beats it |
| With a graphics or neural chip? | Then its speed advantage is mostly gone |

So its use is narrow: machines where only the processor is free, and photos taken under similar conditions.

## How it works

Five steps.

1. **Find blobs.** Build a scale pyramid. At every scale, compute the determinant of the Hessian (second derivatives) and keep its local maxima, refined to a fraction of a pixel. Elongated responses (edges) are dropped. Each keypoint is a dark or a bright blob.
2. **Find the rotation once.** The strongest keypoints of both photos get their own angle, as in SIFT, and are matched. The angle difference that most of them agree on is the rotation between the photos. All other keypoints are then described at that single angle.
3. **Describe.** Around each keypoint, take gradient orientation histograms over three window sizes (8, 18 and 40 times the blob size). A 128 x 384 matrix, fitted once on COCO photos, turns the 384 numbers into 128, stored as one byte each.
4. **Match.** Nearest neighbours in both directions, dark with dark and bright with bright.
5. **Filter.** AdaLAM keeps the matches that move consistently with their neighbours. If fewer than 8 survive, a ratio test is used instead.

**Options.** `grow` adds matches by comparing image patches around the accepted ones and places them more exactly. `saddles` also keeps saddle points, for bare surfaces. The `embedded` preset turns on approximate matching, `grow`, a smaller pyramid, and fewer keypoints for the rotation.

## Accuracy

All scores: higher is better. **AUC@5** is the area under the curve of camera pose error up to 5 degrees. **mAA@10px** is the mean share of hand-marked points that agree with the estimated geometry within 0 to 10 pixels. Do not compare numbers between tables.

### ETH3D: 1462 pairs, 17 scenes

| method | keypoints | AUC@5 |
|---|---|---|
| **DASH**, grow and saddles | 16384 | 89.8 |
| ALIKED + LightGlue | 8192 | 89.4 |
| ALIKED + LightGlue | 4096 | 88.5 |
| **DASH** | 16384 | **87.2** |
| **DASH**, embedded preset | 8192 | 87.2 |
| ALIKED + LightGlue | 2048 | 86.2 |
| **DASH** | 8192 | **85.2** |
| DSP-SIFT (COLMAP) | 2048 or 8192 | 79.8 |
| RootSIFT (OpenCV) | 2048 or 8192 | 77.5 |
| ALIKED, ratio test | 2048 | 75.9 |
| XFeat + LighterGlue | 4096 | 73.0 |
| AKAZE (OpenCV) | 2048 or 8192 | 56.5 |
| SURF (OpenCV) | 2048 or 8192 | 51.2 |
| ORB (OpenCV) | 2048 or 8192 | 37.7 |

DASH rows are version 1.0 of this package; the others were measured with the research code on the same pairs ([protocol](../engine/docs/eth3d_protocol.md)). ALIKED with 4096 and 8192 keypoints was run on a GPU. The inlier threshold is 0.5 px for 8192 keypoints and 1 px for 16384, as chosen on separate tuning scenes; the embedded and grow rows use the threshold of their budget. ETH3D's ground truth was found partly with SIFT features, which may favour SIFT-like detectors.

**Read the top rows with care.** DASH with all options (89.8) and ALIKED with 8192 keypoints (89.4) are level: the 95% interval of the difference is -0.8 to +1.7 over pairs and -2.4 to +3.2 over whole scenes. Plain DASH with 16384 keypoints is 2.2 below ALIKED 8192 (-3.4 to -1.0 over pairs, -5.2 to +1.2 over scenes). The split into 8 tuning and 17 test scenes is ours, and the test pairs were reused: four rounds of research code were scored on them, and the released package later, with options developed after the first round.

**What each part adds** (research code, same pairs):

| step | AUC@5 |
|---|---|
| RootSIFT, upright, ratio test | 71.0 |
| + AdaLAM filter | 71.0 |
| + DASH detector | 80.0 |
| + DASH descriptor | 85.3 |
| DASH, ratio test in place of AdaLAM | 85.4 |
| DASH, an orientation per keypoint | 85.5 |
| DASH with only 2048 keypoints | 65.9 |

On these nearly upright pairs, neither AdaLAM nor the single rotation raises the score. The rotation was tested on MegaDepth-1500 with the second photo turned at random (research code, 8192 keypoints, ratio test): one rotation per pair scores 58.4 against 56.7 for one orientation per keypoint (difference 1.7, 95% interval 0.8 to 2.5). MegaDepth-1500 influenced the design.

DASH needs many keypoints. With 2048 it is well behind ALIKED with a ratio test (65.9 against 75.9).

### Four other sets

Research engine, PoseLib as the pose estimator, AUC@5:

| | PhotoTourism (landmarks) | PragueParks (park videos) | MegaDepth-1500 | ScanNet-1500 (indoors) |
|---|---|---|---|---|
| DASH (ScanNet: 4096 keypoints) | 62.6 | 63.5 | 65.5 | 16.2 |
| ALIKED 2048 + LightGlue | 67.2 | 69.3 | 65.8 | not run |
| XFeat + LighterGlue | 59.6 | 62.6 | 59.1 | 20.0 |

These sets informed design decisions. DASH is behind ALIKED on PhotoTourism and PragueParks and behind XFeat on ScanNet.

### Hard benchmarks

Large changes of viewpoint, light, season or sensor. HardMatch and WxBS were not used to make DASH. HardMatch comes from LoMa's authors, and LoMa's training data may share places with it (not checked).

| method | HardMatch, 200 pairs (mAA) | WxBS, 32 pairs (mAA) | TUM indoor, 148 pairs (AUC@5) |
|---|---|---|---|
| LoMa-B | 53.2 | 68.8 | 71.0 |
| ALIKED + LightGlue | 33.3 | 36.0 | 35.7 |
| XFeat + LighterGlue | 27.0 | 28.6 | 29.7 |
| **DASH**, grow and saddles, 16384 | 29.4 | 12.6 | 39.4 |
| **DASH**, embedded | 25.7 | 9.5 | 37.1 |
| **DASH** | 25.0 | 10.3 | 30.4 |
| RootSIFT | 17.1 | 7.3 | 22.4 |

RoMa v2, a dense matcher, scored 65.2 on WxBS and 45.7 on the first 60 HardMatch pairs (LoMa-B 46.9 on those). The TUM recordings are among those on which parts of DASH were tuned, so that column favours DASH. Details: [unseen](../experiments/unseen/README.md).

### Phone videos and indoor rooms

152 pairs of phone videos around everyday objects (WildRGB-D) and 121 pairs in rooms (TUM RGB-D), unused before:

| method | phone, AUC@5 | rooms, AUC@5 | time per pair, 2 x86 cores |
|---|---|---|---|
| LoMa micro | 70.3 | 37.0 | 794 ms |
| LoMa nano | 70.1 | 26.7 | 417 ms |
| **DASH, embedded** | **67.4** | **17.8** | **55 ms** |
| DASH, default | 62.8 | 14.9 | 44 ms |
| LoMa pico | 60.6 | 17.7 | 257 ms |
| XFeat + LighterGlue 2048 | 58.9 | 21.2 | 650 ms |
| SIFT | 56.7 | 5.8 | 116 ms |
| XFeat + LighterGlue 1024 | 53.5 | 18.0 | 223 ms |
| XFeat quick | 42.9 | 13.8 | 153 ms |
| ORB, 8192 points | 35.3 | 6.9 | 352 ms |
| ORB, 1000 points | 19.5 | 1.2 | 22 ms |

The DASH rows were timed in a later run on the same machine than the others, so compare times roughly. The embedded preset was changed twice after these pairs had first been scored (the keypoints voting for the rotation, then the removal of viewpoint correction), so its row is weaker evidence than the rival rows. LoMa nano and micro are more accurate than DASH on both sets. Details: [embedded](../experiments/embedded/README.md).

## Speed

### On devices, processor only

One pair of 480 x 640 photos, from pixels to matches ([device test](../apps/devicetest/README.md)):

| method | Pixel 4 phone | ARM server, 2 cores |
|---|---|---|
| ORB, 1000 points | 73 ms | 29 ms |
| **DASH, embedded** | **166 ms** | **100 ms** |
| DASH, default | 172 ms | 124 ms |
| SIFT | 347 ms | 168 ms |
| XFeat quick | 365 ms | 208 ms |
| XFeat + LighterGlue 1024 | 502 ms | 293 ms |
| LoMa pico | 946 ms | 561 ms |
| LoMa nano | 1426 ms | 885 ms |
| LoMa micro | 2295 ms | 1559 ms |

Giving DASH the rotation from a motion sensor lowers the Pixel 4 time to 99 ms. It costs accuracy when the camera moves around an object (-5.1 points on the phone pairs), so let DASH find it unless the camera barely circles the scene.

### With Apple's chips

iPhone 16, each method at its fastest ([phone2](../experiments/phone2/README.md)):

| method | time per pair |
|---|---|
| DASH one look, processor | 48 ms |
| LoMa "nano", Core ML | 113 ms |
| XFeat + LighterGlue 1024, Core ML | 130 ms |
| LoMa "micro", Core ML | 184 ms |

"One look" was an earlier version of the simplest DASH mode, not the released default. The DASH time is from one run and the others from a second run the same day. LoMa "nano" is much more accurate than that DASH mode (64.6 and 41.7 against 54.4 and 26.7 AUC@5 on 152 phone pairs and 116 pairs in an industrial hall) and takes 2.4 times as long, after about 12 seconds of loading.

**With a good graphics card** the neural matchers can be expected to catch up or win. The released package has not been compared with them on one.

## Whole tasks

**Recognising a place.** 304 photos of 152 places in an index, asked with another photo of each: right first 58%, among the first five 83%. Not compared with other methods.

**Drone mapping with COLMAP.** 176 photos, camera positions known to about 1.5 cm, 2 cores ([whole job](../experiments/whole_job/README.md)):

| | whole job | camera position error |
|---|---|---|
| DASH plugin | 173 s | 6.3 cm |
| OpenMVG SIFT, 1600 px | 120 s | 7.0 cm |
| OpenMVG SIFT, half size | 229 s | 7.1 cm |

On a second flight DASH was slower and less exact than OpenMVG at 1600 px. It won one of four comparisons, so it is not a reason to change a mapping pipeline.

## What did not work

| idea | result |
|---|---|
| Halving the image pyramid early, as hypothesised from "SIFT oversamples scale" | lost repeatability through aliasing |
| Saddle points by default | no reliable gain; off by default |
| Balancing keypoints over a grid | no clear gain |
| Training LightGlue on DASH descriptors | did not help outdoors |
| Match growing inside COLMAP | no reliable gain |
| Graphics chip on the iPhone for the judged mode | no gain, although it halved the time on an M1 Mac |
| Claim "as good as ALIKED, 20 to 40 times faster" | failed on new benchmarks and was withdrawn |
| Claim "80 to 140 times as fast as LoMa" | only true against LoMa's slowest setting; withdrawn |

A viewpoint correction step, which compared artificially tilted copies of the photos, raised accuracy by a few points. It is **not** in this package, because a US patent (8,687,920) may cover it. Tables in `experiments/` that say `views` record it.

## Limits

- DASH is weak where light, season or sensor change, and on plain surfaces.
- It expects the two photos to differ by one in-plane rotation and a moderate change of viewpoint.
- Small test sets in places: 32 pairs on WxBS, one iPhone, one Android phone, no Raspberry Pi.
- Many comparisons were run by the author of DASH. Rivals were run with their authors' code and weights, but a different setup might serve them better.
- Settings for ETH3D were chosen on separate tuning scenes. Some other sets influenced the design, as noted above.

## Reproduce

The photos are not in this repository; get them from their owners.

```bash
pip install . opencv-python-headless poselib
# ETH3D: <scene>_dslr_undistorted.7z from https://www.eth3d.net, photos reduced to 1600 px
PYTHONPATH=engine/src python -m ssbench.eth3d --src <scenes> --out <root>
python benchmark/release/run.py eth3d <root>
# HardMatch, WxBS, TUM RGB-D: see experiments/unseen/bench.py for the layout
python benchmark/release/run.py unseen <data>
python benchmark/release/report.py
```

Rival methods and older tables: [`benchmark/`](../benchmark/README.md), [`experiments/`](../experiments/README.md) and [`engine/docs/experiments.md`](../engine/docs/experiments.md).

**Data used:** ETH3D (Schöps et al. 2017, CC BY-NC-SA 4.0), HardMatch (Wikimedia Commons photos, each with its own license), WxBS (Mishkin et al. 2015), TUM RGB-D (Sturm et al. 2012, CC BY 4.0), WildRGB-D (MIT).
