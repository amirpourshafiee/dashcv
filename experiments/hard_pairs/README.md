# DASH on photo pairs with a large change of viewpoint

> **Read with [the test on unseen data](../unseen/README.md) (2026-12-28).** The pairs here had to be placed by DASH as well as SIFT, which favours DASH. On unseen data it was not as good as ALIKED with LightGlue.

## Rule, written before any matcher was scored (2026-12-27)

**Question.** Is DASH worth paying for on difficult photo pairs? It lost to OpenMVG on an ordinary survey flight ([experiment](../openmvg/README.md)).

**Photos, all free for commercial use.** 30 places of [Poly Haven](https://polyhaven.com) (CC0): of those with at least 27 photos, shuffled with seed 0, the first 30. Left out beforehand: the four in the engine's README. And three drone flights: Wietrznia
(MIT, Tomasz Nycz), Sheffield Park 3 and Brighton Beach (BSD, Piero Toffanin).

**True camera positions.** Worked out twice from all photos of a place, from OpenMVG's SIFT matches and from DASH's. A pair counts only if both place both photos, and their relative rotations and directions agree within 1 degree. The truth is the SIFT one, which if anything favours OpenMVG.

**Difficult pairs.** The two cameras see the same surface at angles at least 20 degrees apart (middle value over the shared points), and at least 10% of each photo's points are visible in the other. A point counts as visible in a photo if it falls inside it and some photo
that recorded the point looks at it from within 30 degrees. At most 20 pairs per place, drawn with seed 0. Easier pairs (5 to 20 degrees, at most 10 per place) are reported, not judged.

**Methods, on photos with lens distortion removed, 2 processor cores.**

| | settings |
|---|---|
| DASH, judged | the library, 8192 points, `views=1`, any rotation, 1600 pixels |
| DASH, only reported | without `views`; 16384 points with `views` |
| OpenMVG's SIFT | presets NORMAL, HIGH and ULTRA, at 1600 and 2400 pixels. The best of the six is the opponent |
| ALIKED with LightGlue, as shipped with COLMAP | 1600 pixels, 2048 and 4096 points. The better is the opponent |

Camera pose by PoseLib for all, with the known focal lengths, at inlier limits of 0.5, 1, 2 and 4 pixels at 1600-pixel scale. Every method is scored at its own best limit.
**Score:** AUC@5, the area under the curve of the larger of rotation and direction error up to 5 degrees, out of 100.

**DASH passes if** both hold on the difficult pairs of all 33 sets:

1. It is at least 10 points above OpenMVG's best setting, and the 95% interval (whole places resampled) lies above 0.
2. It is at most 3 points below ALIKED with LightGlue, and takes at most a fifth of its time per pair.

If only 1 holds, DASH is better than classic SIFT, but a free neural matcher does the job better. If 1 fails, there is no case. The three flights are also shown apart, because drone companies are the customers in question; fewer than 30 difficult pairs there settle nothing.

## Before scoring: one correction and the pairs

The references first gave each set one focal length. Poly Haven's photographers zoom, so both were bent and disagreed on nearly every pair. Now every Poly Haven photo has its own focal length. In one place that brought the disagreement from more than 1 degree
down to 0.1. No matcher had been scored. The rule is unchanged.

177 difficult and 132 easier pairs came out, the difficult ones from 14 of the 33 sets, 60 of them from the three flights. In the other sets the references disagree or no pair is difficult enough (`results/pairs.json`).

## Result: DASH passes, on difficult photos taken by hand, not on drone flights

177 difficult pairs, 14 sets, 2 processor cores. Each method at its best inlier limit.

| | AUC@5 | within 5 degrees | seconds per pair |
|---|---|---|---|
| DASH, `views`, 16384 points | 69.9 | 85% | 0.66 |
| **DASH, `views` (judged)** | **68.2** | 85% | **0.47** |
| DASH | 64.7 | 81% | 0.25 |
| ALIKED 4096 + LightGlue | 60.3 | 70% | 18.2 |
| ALIKED 2048 + LightGlue | 56.0 | 69% | 9.1 |
| OpenMVG ULTRA, 1600 pixels (its best) | 56.0 | 67% | 2.3 |
| OpenMVG HIGH, 2400 pixels | 53.7 | 67% | 1.1 |
| OpenMVG NORMAL, 1600 pixels | 40.0 | 50% | 0.33 |

1. Against OpenMVG's best: **+12.2** [4.1, 24.0]. Needed: at least 10, interval above 0. Holds, narrowly. Without the garden studio it would be +8.7 and without the dirt road +9.7, both under the bar; without any other single set it stays above 11.
2. Against the better ALIKED with LightGlue: **+7.8** [-7.4, 24.5], in 1/39 of the time. Needed: at worst 3 below, at most 1/5 of the time. Holds.

**What the total hides**

| | 60 drone pairs, 3 flights | 117 hand-held pairs, 11 places |
|---|---|---|
| DASH, `views` | 80.0 | 62.9 |
| OpenMVG, best | 80.4 | 44.3 |
| ALIKED + LightGlue, best | 47.9 | 67.1 |
| ALIKED 2048 + LightGlue, second photo tried at four turns | **73.6** | not run |

- **On drone flights DASH is not more exact than SIFT** (against ULTRA at 1600 pixels: +0.4 [-1.4, 2.1]). All of its lead comes from the hand-held photos (+18.6 [8.9, 34.6]).
- **The lead over ALIKED comes from upside-down photos.** Drones fly to and fro, and LightGlue was not trained for turned photos. Trying four turns, which anyone would do, repairs it (`turned.py`, added after the result). Counting those for the flights, ALIKED with 4096
  points scores 69.0, DASH -0.8 [-11.8, 10.3]. So: **about as good as ALIKED with LightGlue, not better, and about 20 to 40 times faster on a processor.** On hand-held photos ALIKED is 4.2 ahead, within noise.

**Limits**

- 14 sets is few, and eight of them give 160 of the 177 pairs. The intervals are wide.
- A pair had to be placed by the reference made from DASH's matches as well as the SIFT one. That keeps out pairs that either cannot handle, but says nothing of ALIKED, so the choice may favour DASH and SIFT over it.
- Of the 132 easier pairs only Wietrznia's 10 were scored, to save hours. There all of DASH and SIFT were within about 3 points.
- ALIKED ran on a processor. On a fast graphics card it is as quick as DASH (engine README). XFeat, a small network made for processors, was not run here.
- OpenMVG's time is mostly finding points, once per photo, so with many pairs per photo it falls. `views` works per pair and does not.

To repeat: `reference.py`, `score.py pairs`, `score.py run`, `score.py report`, `turned.py`.
