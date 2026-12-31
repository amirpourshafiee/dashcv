# DASH on data it has never seen, against the state of the art

## Rule, written before DASH or any rival was scored on these data (2026-12-27)

**Data.** None of it was used for DASH's design, tuning, model or earlier tests. (HPatches was left out: it was used in the design.)

| | what | truth | pairs |
|---|---|---|---|
| **HardMatch** (ECCV 2026) | photos from Wikimedia Commons: large changes of viewpoint, light, season, age | points marked by hand | 200 of the 900 test pairs, seed 0, without the "dynamic" ones, as its authors do |
| **WxBS** (2015) | the same kind, and other sensors | points marked by hand | all 32 of its test pairs |
| **TUM RGB-D** (2012) | hand-held indoor videos, 640 x 480, some motion blur | motion capture | 148 from three sequences (48, 50 and 50): same surface seen at least 20 degrees apart, at least 20% shared by the depth images, cameras at least 0.3 m apart, frames one second apart to choose from, seed 0 |

**Methods, on 2 processor cores, no graphics card, photos as they come:**

- **DASH, judged:** the library, `views=1`, 8192 points, any rotation. Also reported: 16384 points with `saddles`, `views` and `grow` ("everything on").
- **LoMa-B** (ECCV 2026), 4096 points: the state of the art among methods that match points.
- **RoMa v2** (2025), 5000 matches: the state of the art among dense methods. It takes over a minute and 12 GB per pair here, so only WxBS and the first 60 pairs of HardMatch.
- **ALIKED with LightGlue**, 4096 points, as shipped with COLMAP. **XFeat with LighterGlue**, 4096. **SIFT** (OpenCV, RootSIFT, 8192, mutual, ratio 0.8).

**Scores.** HardMatch and WxBS: their own, mAA@10px, the mean share of marked points that lie within 0 to 10 pixels of the line given by the fundamental matrix, which OpenCV's MAGSAC finds with their settings. TUM: AUC@5 and AUC@10 of the camera pose by PoseLib, each method at the best of four inlier limits.
Intervals resample pairs. As a check, LoMa-B must come near the 0.688 on WxBS that its authors publish.

**What is at stake is this sentence, then in the project's status notes:** "about as good as ALIKED with LightGlue, 20 to 40 times faster on a processor".

- **It stands** if DASH is at most 3 points (of 100) below ALIKED with LightGlue on at least two of the three data sets, and takes at most a tenth of its time on each.
- **Otherwise it is withdrawn**, and replaced by what these data show.
- The gap to LoMa and RoMa v2 is reported whatever it is. If DASH is more than 10 points below LoMa on two of the three, no sales material may say or suggest that DASH matches the best neural matchers.

## Correction (2026-12-28, later the same day)

**The TUM photos here were not unseen.** All three sequences are among the six on which DASH's match growing, saddle points and fast mode were chosen. So TUM says nothing about new photos, and it was the only set on which DASH was level with ALIKED with LightGlue.
The verdict stands, more firmly: the two sets that are new, HardMatch and WxBS, are the two on which DASH failed. New indoor photos are in [phone2](../phone2/README.md).

## Result (2026-12-28)

**The sentence is withdrawn, and no sales material may suggest that DASH matches the best neural matchers.** Score, higher is better, and seconds per pair:

| | HardMatch, 200 | WxBS, 32 | TUM indoor, 148 (AUC@5) | cameras within 5 degrees, TUM |
|---|---|---|---|---|
| **LoMa-B** | **53.2**, 20 s | **68.8**, 19 s | **71.0**, 20 s | **99%** |
| LoMa-B64, 2048 points (added later, see below) | not run | 59.3, 13 s | 62.7, 12 s | 93% |
| RoMa v2 | 45.7 on the first 60 (LoMa-B 46.9, DASH 27.4), 83 s | 65.2, 69 s | not run | |
| ALIKED with LightGlue | 33.3, 7.4 s | 36.0, 3.9 s | 35.7, 1.5 s | 56% |
| XFeat with LighterGlue | 27.0, 2.0 s | 28.6, 1.5 s | 29.7, 1.5 s | 50% |
| DASH, everything on | 31.6, 0.44 s | 11.9, 0.28 s | 43.9, 0.21 s | 66% |
| **DASH, judged** | 26.6, 0.24 s | 10.3, 0.18 s | 36.7, 0.14 s | 55% |
| SIFT | 17.1, 0.83 s | 7.3, 0.35 s | 22.4, 0.17 s | 34% |

With 95% intervals, in `results/report.txt`:

- **Against ALIKED with LightGlue, the rule fails:** DASH is 6.7 points [2.7, 10.7] behind on HardMatch and 25.7 [15.9, 35.2] on WxBS. Only TUM is level (1.0 ahead [-3.6, +5.7]).
- **Against LoMa-B:** 26.6, 58.6 and 34.3 points behind. LoMa-B takes 80 to 140 times as long on this processor. (Do not quote this: with smaller inputs LoMa takes 5 to 6 times as long as DASH and stays far ahead, see [phone2](../phone2/README.md).) A graphics card would shrink that; it was not measured here.
- **Against SIFT:** 9.4 and 14.3 points ahead on HardMatch and TUM; on WxBS both fail, and the 3.0 points are within chance.
- **Everything on** adds 5.0 and 7.2 points on HardMatch and TUM and still takes under half a second. That is the best score here among the methods that take under a second. It was not the judged setting, so it does not rescue the sentence.

**Why the earlier test looked better.** In [hard_pairs](../hard_pairs/README.md) a pair counted only if both SIFT and DASH could place both photos, which leaves out the pairs that DASH cannot do. Each place was also photographed in one session, in the same light. Here the truth comes from people or motion capture, and light, season and sensor change.
Splitting HardMatch by its authors' labels, after the fact, points at the light:

| HardMatch | pairs | DASH | SIFT | ALIKED with LightGlue | LoMa-B |
|---|---|---|---|---|---|
| labelled time, illumination or season | 75 | 24.3 | 13.0 | 38.5 | 58.2 |
| the rest | 125 | 27.9 | 19.6 | 30.2 | 50.2 |
| labelled viewpoint (part of both rows above) | 43 | 6.3 | 2.8 | 7.4 | 24.1 |

DASH is 14 points behind ALIKED where light or season differ and 2 points where they do not. On WxBS, where the sensor often changes too, DASH is about as lost as SIFT. On the pairs labelled as viewpoint, DASH mostly fails.

**Checks.** LoMa-B scores 0.688 on WxBS, as published. All methods were given the same files and scored by the same code.

**Limits and changes.**

- HardMatch comes from LoMa's authors. LoMa was trained on MegaScenes among others, which as far as we know is also built from Wikimedia Commons, so some places may be in both; this was not checked. The lead is as clear on WxBS and TUM, which are not in LoMa's list of training data.
- ALIKED's network crashed on a heat picture in which it found no points; such a pair now counts as no matches.
- LoMa-B64 with 2048 points, the lightest LoMa tried, was added after the first results were seen, to find out how cheap LoMa can get. It was stopped before HardMatch.
- One machine, 2 cores, no phone. `views=1` is not in the COLMAP plugin.
- The benchmark photos belong to others: keep them out of sales material.
