# Describing each photo once, for `--rotation any`

2026-12-26. The plugin used to detect and describe both photos again for every pair. Now each photo is described once at its own heading (`dash_colmap/headings.py`), and photos are made smaller with a faster filter.

Seconds for keypoints, matches and verification, each run alone on 2 CPU cores, photos matched at 1600 pixels, each with its 10 nearest:

| flight | photos | before | now | verified matches, now / before |
|---|---|---|---|---|
| Helenenschacht | 176 | 587 | **267** | 99.3% |
| Caliterra | 77 | 217 | **112** | 100.4% |
| Sheffield Park 3 | 32 | 77 | **40** | 100.7% |
| Brighton Beach | 18 | 33 | **21** | 98.9% |

COLMAP's SIFT on the same pairs of Helenenschacht: 496 s. (An earlier note said 801 s before and 542 s for SIFT. Other jobs ran beside those two.)

| camera position error after mapping | before | now |
|---|---|---|
| Helenenschacht, RTK, 3 seeds | 7.76, 7.89, 7.91 cm | 8.08, 8.11, 8.09 cm |
| Sheffield Park 3, ordinary GPS, 2 seeds | 2.84, 2.84 m | 2.85, 2.84 m |
| Brighton Beach, ordinary GPS, 2 seeds | 0.60, 0.60 m | 0.59, 0.59 m |
| Caliterra, ordinary GPS, 1 seed | 21.95 m | 21.95 m, with an earlier filter |

Every photo was placed each time. On Helenenschacht the result is 2.4 mm less exact, in all three runs. The error there is dominated by something other than matching (`../colmap_accurate/README.md`), so whether this is an effect or chance is open.

**Camera paths where headings do not add up.** Circling a scene, a camera's picture turns by less than a full circle per round. The matches show the rotation of each pair, so pairs that disagree with their headings are matched directly after all.
`tests/test_headings.py` covers this, one deliberately wrong heading, and photos with nothing in common.

**The filter matters more than expected.** 61 pairs of Helenenschacht, matches that fit one epipolar geometry: COLMAP's filter 47119, area mean 44810, Lanczos 44463, the one used now 47803. A still softer one (cubic B-spline) gave 50666, but more matches from softer photos need not be more exact ones. Not followed up.

To repeat: `run_compare.py`, numbers of every mapping run in `results/runs.jsonl`.
