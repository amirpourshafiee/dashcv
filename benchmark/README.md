# The ETH3D test

**Photos.** ETH3D high-resolution multi-view photos (https://www.eth3d.net, Schoeps et al. 2017), reduced to 1600 px on the long side. Camera positions are aligned to laser scans. No photo is included here; they are licensed CC BY-NC-SA 4.0.

**Pairs.** At most 100 per scene, drawn with a fixed seed from those that share 0.05 to 0.3 of their 3D points and are turned by at most 30 degrees against each other.

**Tuning and test.** Eight scenes (door, lounge, pipes, statue, terrace, terrace_2, lecture_room, meadow) chose settings. The other 17 were scored: 1462 pairs. The rules were written down before scoring.
Every method chose its image size (1024 or 1600 px) and PoseLib threshold on the tuning scenes. SIFT, ORB, AKAZE and SURF also chose their keypoint budget (2048 or 8192) and ratio, so they had more freedom than DASH.

**Score.** AUC@5 of the relative pose error with PoseLib (1000 to 10000 iterations), mean over three random orders of the matches.

<a name="times"></a>**Times.** Seconds for two photos plus matching, without pose estimation, on 2 CPU cores: median over 11 of the test pairs, best of 3 tries per pair. XFeat runs with its authors' code and weights in PyTorch.
XFeat was timed later than the rest (2026-12-26), in three runs together with DASH, RootSIFT and ORB. DASH came out 5 to 16% slower than in the README's table, and the other two up to 7% slower:

| seconds per pair | run 1 | run 2 | run 3 | README |
|---|---|---|---|---|
| XFeat + LighterGlue, 4096 keypoints | 1.68 | 1.85 | 1.67 | 1.7 |
| of which finding and describing keypoints | 0.59 | 0.66 | 0.56 | |
| DASH, 8192 keypoints | 0.21 | 0.20 | 0.20 | 0.18 |
| DASH, 16384 keypoints | 0.31 | 0.29 | 0.29 | 0.27 |
| RootSIFT | 0.68 | 0.72 | 0.72 | 0.67 |
| ORB | 0.31 | 0.30 | 0.30 | 0.30 |

**Known imbalances.** DASH has 4 to 8 times ALIKED's keypoints. ETH3D's 3D points, which decide which pairs are drawn, were found with SIFT features, which may favour SIFT-like detectors a little, DASH included.
