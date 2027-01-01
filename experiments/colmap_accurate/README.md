# Does growing help COLMAP? The rule, written before the test

2026-12-26. **Question:** do matches grown with `grow`, joined into keypoints that all pairs share, with one best position per keypoint (`dash_colmap/combine.py`), give more exact camera positions than plain DASH matches?

**Candidate, fixed:** growing (2000 per photo and pair) and `adjust`, no `views`. Chosen on two made-up scenes and two public flights (Brighton Beach, Aukerman). All numbers in `combine.py` stay as they are.

**Test flight, not looked at so far:** Helenenschacht (OpenDroneMap, GPL-3.0), 176 photos of 20 megapixels, camera positions from RTK satellite positioning: about 1.5 cm sideways, 3 cm in height.
Pairs: each photo with its 10 nearest. Matching at 1600 pixels, any rotation. One OPENCV camera, incremental mapping. Positions are never given to COLMAP; they are only compared at the end, after the best similarity transform.

**Measure:** root mean square distance between computed and RTK camera positions, over mapper seeds 0, 1 and 2.

- **Option in the plugin** if the mean over seeds is lower than with plain matches, no seed registers fewer photos, and the gain is larger than the spread between seeds.
- **Default** only if it also won on both development flights. It did not: on Aukerman all variants tie at 1.17 m, the error of that camera's own GPS. So it can be an option at most.
- Otherwise it is left out.

Also reported, without deciding anything: `adjust` alone, 16384 keypoints without growing, COLMAP's own SIFT, and the surveyed ground points.

# Result: no. Left out of the plugin

| Helenenschacht, 3 seeds each, all 176 photos placed | position error, cm | mean |
|---|---|---|
| plain DASH matches | 7.76, 7.89, 7.91 | 7.85 |
| **candidate: grown and adjusted** | 7.77, 7.35, 7.78 | **7.63** |
| adjusted only | 8.06, 8.06, 8.05 | 8.06 |
| COLMAP's SIFT, same pairs and photo size | 7.63, 7.31 (seed 0 gave up after 3 photos, because `lab.py` allows one starting attempt) | 7.47 |

The gain of 0.2 cm is smaller than the 0.4 cm between seeds, so the rule says no. Mapping also took 1.7 times as long (486 against 287 s). The five surveyed ground points agree: 4.4 to 6.1 cm sideways with plain matches, 5.3 to 8.0 with the candidate.

**Why it looked good before.** On made-up scenes with exact truth the camera error fell from 0.0029 to 0.0007 and from 0.0018 to 0.0006. The re-projection error fell on real photos too (1.30 to 1.21 pixels). But on this flight every method,
SIFT included, stops at 7 to 8 cm, about five times the error of RTK. Something other than matching sets that limit. A constant delay between shutter and position log is not it (7.2 cm remain). A rolling shutter is possible, but was not tested.
A camera with a global shutter could give another answer.

**Not run:** 16384 keypoints without growing, listed above as an extra, and the variants with `views` on Aukerman, stopped when the candidate was fixed.

**Found on the way: the plugin is slow with `--rotation any`.** Keypoints, matches and verification for this flight took 801 s, against 542 s for SIFT, because each photo is detected and described again for every pair. On 40 of its pairs, describing each photo once at its own
heading took 0.048 s per pair in place of 0.291, and gave 36218 matches in place of 36294 (`run_prof.py`). That is worth building. (Built since, and both times measured again without other jobs: 587 s and 496 s. See `../colmap_headings`.)

To repeat: put the flights in a folder, set `FLIGHTS` to it, and run `run_synth.py`, `run_dev.py`, `run_test.py`, `run_sift.py`, `run_gcp.py plain adjust grown+adjust`. Needs SciPy and Pillow. Numbers of every run: `results/runs.jsonl`.
