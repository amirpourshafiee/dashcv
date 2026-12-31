# Faster descriptor, same output

## Pass mark (committed before any code changed, 2026-12-29)

Question: can the default descriptor (`fast` off) be made faster without changing what it returns?

Both must hold on 10 video frames (752 x 480) and 10 drone photos (long side 1600), at 2000 and 8192 keypoints:

1. **Speed:** the median describe time is at least 25% lower than before, 1 thread, on the x86 server used here.
2. **Output:** the same keypoints; at least 99.9% of descriptor numbers (8-bit) identical and none off by more than 1.

Not covered by the mark: ARM and phone speed, which can only be timed on real hardware.

## Result: speed mark not met, output mark met

Median describe time, 1 thread, ms. Old and new builds run alternately six times; each figure is the median of the six runs.

| Set | Keypoints asked | Before | After | Change |
|---|---|---|---|---|
| video frames | 2000 | 12.1 | 11.4 | -5% |
| video frames | 8192 | 19.9 | 17.5 | -12% |
| drone photos | 2000 | 20.1 | 17.2 | -14% |
| drone photos | 8192 | 77.7 | 68.8 | -11% |

Output: the same keypoints, and none of 18,940,160 descriptor numbers differs.

This server's timings swing by about 20% between runs, so treat each row as rough. Cycle counts per call inside the descriptor
(10th percentile of the calls in a process, median of 10 processes) are steadier:

| Step | Before | After | What changed |
|---|---|---|---|
| projection | 6668 | 5006 | weights and input start on a 64-byte line |
| pooling, one support | 796 | 546 | all 8 directions summed in one pass, not two passes of 4 |
| sampling, one support | 1180 | 1016 | pixel pairs gathered 8 bytes at a time |

Tried and dropped: plain loads in place of the gathers (slower on this server), 2 or 4 projection rows at once (no gain),
a four-wide gather for the last two samples of a row (no clear gain once the pairs were in).

Not measured: ARM and phones. The alignment gain comes from 32-byte loads crossing cache lines; ARM builds load 16 bytes
at a time, so do not expect that part to carry over. AVX-512 was not tried, since the library targets x86-64-v3.

## ARM: the merged change was slower there, and the fix

Timed after the merge, in the Linux virtual machine on an Apple silicon Mac (aarch64, GCC 11, 1 thread). Not native macOS and
not a phone. Runs repeated to within about 1%, apart from video 8192 (about 3%). Median ms:

| Set, keypoints asked | Describe: before / merged / fixed | Orient: before / merged / fixed |
|---|---|---|
| video 2000 | 39.6 / 40.3 / 37.9 | 4.8 / 5.5 / 4.9 |
| video 8192 | 56.5 / 57.3 / 54.2 | 6.0 / 6.8 / 6.1 |
| photo 2000 | 41.7 / 42.1 / 40.2 | 5.9 / 6.6 / 6.0 |
| photo 8192 | 173.0 / 175.1 / 166.6 | 21.0 / 23.8 / 21.2 |

The cause was the 8-byte gather: SIMDe does a gather one element at a time. ARM now loads the pairs directly; x86 keeps the
gather (its machine code is unchanged). "Fixed" describes about 4% faster than "before" and orients at the same speed.
Keypoints match "before"; 114 of 18,940,160 descriptor numbers differ, each by 1.
