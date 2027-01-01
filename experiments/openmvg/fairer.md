# DASH against OpenMVG again, with the handicaps removed

## Rule, written before anything here was timed (2026-12-27)

**Why.** In the [first comparison](README.md) DASH took 210 s against OpenMVG's 47 s. Part of that was the COLMAP plugin and the way it was timed, not DASH:

- it matched about 360 of the 972 pairs the slow way, to find out which way each photo is turned;
- it was charged for reading and shrinking the photos, and for COLMAP's own geometric check, and OpenMVG was not;
- it kept 8192 points per photo, where OpenMVG found about 3800.

**What changes.** Same flight, same 972 pairs, same machine with 2 cores.

- **Rotation from the drone's compass** (the gimbal's yaw, in the photo's own data): each photo is described once, turned accordingly. No pair is matched twice.
- **Same input:** both read the same grey, uncompressed photos, already at the size in question. Making them counts for neither.
- **Same steps in the time:** finding points, matching, and each one's own filter for wrong matches (DASH's neighbour check, OpenMVG's fundamental matrix). Both then go through COLMAP's check and mapper, untimed.
- **Settings of DASH:** 1600 and 2736 pixels (half size), each with 3800 and 8192 points. Everything else at its default.
- **Settings of OpenMVG:** as before, SIFT NORMAL at 1600 and 2736 pixels, AVX-512 build.

Every setting runs three times, in turn; the middle time counts. Error: mean distance to the RTK positions, mean of 3 mapper seeds. Differences under 0.4 cm count as equal, the spread seen on this flight before.

**Verdict, for each of the two OpenMVG settings:** DASH is *at least as good* if one of its four settings takes no longer and is at most 0.4 cm less exact, with all photos placed.

- At least as good against both: the first verdict was unfair, and the status notes change.
- Against one: mixed.
- Against neither: OpenMVG is the better choice on this flight, whatever the plugin does.

DASH gets four tries against each setting, which favours it.

## Result: mixed. The first verdict was unfair to DASH

| setting | matching, s (middle of 3) | error against RTK | reconstruction afterwards, s |
|---|---|---|---|
| DASH, 1600 pixels, 3800 points | 19 | 9.85 cm | 121 |
| **DASH, 1600 pixels, 8192 points** | **44** | **8.09 cm** | 265 |
| OpenMVG, 1600 pixels | 52 | 8.88 cm | 62 |
| DASH, 2736 pixels, 3800 points | 30 | 10.33 cm | 127 |
| DASH, 2736 pixels, 8192 points | 52 | 8.74 cm | 228 |
| OpenMVG, 2736 pixels | 131 | 7.61 cm | 96 |

All 176 photos were placed every time.

- **Against OpenMVG at 1600 pixels: at least as good.** DASH's default points take 0.85 of the time and land 0.8 cm closer.
- **Against OpenMVG at half size: not, by a hair.** DASH is three times as fast but 0.48 cm less exact; 0.4 was allowed.
- **The 210 s of the first test were mostly not DASH's matching.** The same points and matches take 44 s once the compass gives the rotation and both sides are charged for the same steps.

**Outside the rule, added after the result:**

- **More points close the gap, for more time:** 16384 points at 1600 pixels give 7.31 cm (two mapper seeds) in 156 s (one timing), against 7.61 cm in 131 s for OpenMVG at half size.
- **The whole job is still quicker with OpenMVG.** DASH hands over 5 to 10 times as many matches, and COLMAP's mapper takes longer over them. Matching plus reconstruction: OpenMVG 114 s (1600 pixels) and 227 s (half size), DASH 309 s with 8192 points and 140 s with 3800.
  Handing over fewer matches might fix that. It was not tried.
- OpenMVG's time is not from writing files: in memory, finding points took as long, with both cores busy.

**Limits:** one flight, one machine; four DASH settings against each of OpenMVG's; it needs photos that carry a compass direction, or are all the right way up. The COLMAP plugin did not read the compass then; it does [now](../whole_job/README.md).

To repeat: `run_fairer.py check`, `time 3`, `map`, `report`, `run_fairer_extra.py`.
