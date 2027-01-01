# DASH against OpenMVG

**Superseded in part.** The times below charge DASH for steps that OpenMVG was not charged for, and for finding rotations that the drone's compass gives. The [fairer test](fairer.md) has 44 s for DASH, not 210.

## Rule, written before any timing (2026-12-26)

**Question.** Does DASH save time against public OpenMVG on a processor, at the same accuracy? Asked before offering DASH to a company whose product uses OpenMVG.

- **Flight:** Helenenschacht, 176 photos of 20 megapixels, RTK positions, 972 pairs (each photo with its 10 nearest), the same pairs for both. One machine, 2 processor cores, nothing else running.
- **OpenMVG:** `develop` at 64508e39, release build with AVX2 and AVX-512 switched on. Its default steps: SIFT (preset NORMAL), cascade hashing, fundamental matrix filter.
- **Main comparison:** both on photos of 1600 pixels. OpenMVG gets them made smaller beforehand, and is timed without that work. DASH is timed with it.
- **Also reported:** OpenMVG on the full photos, its own default. This is not part of the rule, but is told to anyone who is told the rest.
- **Time:** finding points, matching and geometric check, middle of three runs.
- **Accuracy:** OpenMVG's matches and DASH's go through the same reconstruction program with the same settings, and camera positions are compared with RTK. COLMAP's mapper with 3 seeds decides. OpenMVG's own is reported as well.

**DASH passes if** (1) it takes at most 75% of OpenMVG's time, and (2) all 176 photos are placed and the mean position error is at most 1 cm larger. Otherwise the result is "no clear gain" or a loss, and is reported as such.

## Result: DASH does not pass

It takes 4.4 times as long as OpenMVG, where at most 0.75 times was allowed. The accuracy half of the rule is met.

| 176 photos, 972 pairs | seconds (three runs) | checked matches | camera position error, COLMAP's mapper, mean of 3 seeds | same, OpenMVG's mapper |
|---|---|---|---|---|
| DASH, 1600 pixels | 206, **210**, 247 | 738,000 | 8.08 cm | 36 cm |
| OpenMVG, 1600 pixels | 47, **47**, 67 | 102,000 | 8.85 cm | 40 cm |
| OpenMVG, full photos (its default), one run | 1198 | 867,000 | 6.98 cm | 35 cm |

All 176 photos were placed in every reconstruction. The third round was slower for both; the machine is shared.

**Added after the result was known, one timing each:**

| | seconds | camera position error, COLMAP's mapper |
|---|---|---|
| OpenMVG, half size (2736 pixels) | 129 | **7.61 cm** |
| DASH, at most 3800 points per photo | 175 | 9.49 cm |

- **OpenMVG at half size is both faster and closer to RTK than DASH.** So there is no setting tried here at which DASH is the better choice on this flight, except against OpenMVG on full photos, where it is 5.7 times faster and 1.1 cm less exact.
- **Reading the photos does not explain it.** DASH's time includes reading and shrinking them, OpenMVG's at 1600 pixels and half size does not. That takes about 30 s, which would make it 76 s and 159 s, against 210 s.
- **Why COLMAP's SIFT looked slow.** Our earlier 496 s was mostly COLMAP comparing every point with every point. OpenMVG hashes them first and matches 972 pairs in 3 to 15 s. Being twice as fast as COLMAP on a processor therefore does not mean being fast.
- OpenMVG was built with AVX2 and AVX-512 by hand. Its own detection missed this processor and switched them off.
- OpenMVG's mapper gives about 35 to 40 cm for everything, for a reason not looked into, so it does not separate the methods.
- One flight, one machine. A company's own version of OpenMVG may differ.

To repeat: `run_openmvg.py time 3`, `run_openmvg.py map`, `run_extra.py`, `run_reading.py`. Every number is in `results/runs.jsonl`.
