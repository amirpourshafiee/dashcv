# DASH against XFeat on the difficult pairs

> **Read with [the test on unseen data](../unseen/README.md) (2026-12-28).** The pairs here had to be placed by DASH as well as SIFT, which favours DASH. On unseen data it was not as good as ALIKED with LightGlue.

## Rule, written before XFeat was run on these pairs (2026-12-27)

**Question.** XFeat is a small, free (Apache 2.0) neural matcher made for machines without a graphics card. Does it take away the one advantage DASH has left: near-neural quality at half a second per pair?

- **Pairs, truth, pose estimator and score:** as in [README.md](README.md), unchanged. DASH's scores are the ones already there (`views=1`, 8192 points).
- **XFeat:** the authors' code and weights (`e92685f`), PyTorch on 2 cores. Eight settings: 4096 points with LighterGlue, with nearest neighbours, and with nearest neighbours above 0.82 similarity (their two defaults), and semi-dense XFeat* with 10000 points; each on
  photos of 1600 and 1200 pixels. **The best of the eight by score is the opponent**, at its own best inlier limit.
- **Turned photos:** on the drone flights XFeat tries the second photo at four turns and keeps the one whose pose has the most inliers. Its time includes that.
- **Time:** per pair, finding points in both photos and matching, photo files already read. DASH is timed again in the same run, pair by pair in turn with XFeat.

**Judged on the 117 hand-held pairs**, because that is where DASH has a case. That they are its better part was known beforehand, which favours DASH a little. All 177 are reported too.

**DASH passes if** either holds:

1. It is at least 5 points higher, the 95% interval (whole places resampled) lies above 0, and it takes no longer than XFeat. A clear lead.
2. It is at most 3 points lower and takes at most half the time. A speed case.

Otherwise it fails, and the advice is to stop trying to sell DASH as a matcher.

## Result: DASH passes, both ways

| 117 hand-held pairs (judged) | AUC@5 | within 5 degrees | seconds per pair |
|---|---|---|---|
| **DASH, `views`** | **62.9** | 80% | **0.69** |
| XFeat with LighterGlue, 1600 pixels (its best) | 50.1 | 68% | 3.09 |
| XFeat*, 1600 pixels | 41.4 | 55% | 1.98 |
| XFeat, nearest neighbours above 0.82, 1600 pixels | 32.8 | 44% | 0.87 |
| XFeat, nearest neighbours above 0.82, 1200 pixels | 31.2 | 40% | 0.52 |

- **DASH is 12.9 points higher [8.5, 19.9] in 0.22 of the time.** Needed: at least 5 points, interval above 0, no more time. Leaving out any one place, the lead stays between 9.8 and 14.1. XFeat was a little ahead in two places with 5 pairs between them.
- **Drone flights**, XFeat with turned photos: 80.0 against 71.3, +8.6 [2.9, 13.2], in 0.44 s against 10.7 s. All 177 pairs: 68.2 against 56.5, +11.7 [7.6, 17.0].
- The only XFeat settings faster than DASH (nearest neighbours at 1200 pixels, 0.5 s) score about half as much.

**Limits**

- 11 hand-held places, six of them with 9 pairs or more. The places were known to be DASH's better part.
- A pair had to be placed by the reference made from DASH's matches, as well as the SIFT one. That may favour DASH over XFeat.
- XFeat ran in PyTorch, as its authors publish it. A port to other software could be faster; it would have to be 4.5 times as fast to draw level on time, and would still score lower.
- DASH took 0.69 s here and 0.52 s for the same pairs in the first run, when PyTorch was not running beside it. The slower figure is used.
- On a graphics card XFeat is much faster. Phones and boards were not measured.

To repeat: `run_xfeat.py run`, `run_xfeat.py report`.
