# A mode for devices without a graphics or neural chip

**`dashsdk_config_embedded` is now version A of the section "Without viewpoint correction": `fast`, `grow`, and `adaptive`, without viewpoint correction.** What follows first is how the earlier version with `views` was made and judged.

## How it was chosen

On the 152 phone and 116 hall pairs of [phone2](../phone2/README.md), whose results were known. They are tuning photos from now on. 2 processor cores of a shared server, AUC@5:

| | phone | hall | mean time, phone / hall |
|---|---|---|---|
| `views`, the judged mode so far | 61.4 | 27.7 | 142 / 139 ms |
| **embedded, full pyramid** | 62.8 | 31.2 | 101 / 104 ms |
| the same, halving one level sooner | 63.8 | 33.4 | 98 / 98 ms |
| **two levels sooner (chosen)** | 62.3 | 32.5 | 94 / 96 ms |
| three levels sooner | 63.1 | 32.5 | 93 / 93 ms |
| growing at most 1000 | 61.7 | 31.2 | 93 / 96 ms |

Differences of about 2 points are noise here, so two levels were taken for the time and because three levels cost 2.5 points in the hall without the other steps. Where the first look finds over 200 matches, the later steps add 2 points or fewer on the phone pairs; under 100 they add 20 to 30.

## Rule, written before any method was scored on the new photos (2026-12-29)

**New photos** (`pairs.py`, drawn from positions and depth alone, in the way of phone2):

- **phone:** 152 pairs from 76 WildRGB-D videos that no earlier test used, of the same 19 kinds of object.
- **rooms:** 121 pairs from TUM RGB-D: freiburg3_cabinet (40), _large_cabinet (40), _teddy (40) and freiburg2_large_no_loop (1). None is among the six recordings DASH was tuned on (freiburg1_desk, _room, _360, _plant, freiburg2_desk, freiburg3_long_office_household) or in phone2.
- **Check of the truth:** LoMa-B at full settings must put at least 80% of 40 cameras of a set within 5 degrees; otherwise that set is not used.

Not used although planned: Redwood's indoor recordings (public domain), because Google Drive's download quota for them was used up.

**H. The mode replaces `views` as the recommendation** if on the new photos its mean time over all pairs is at most 80% of that of `views`, and it scores no more than 1 point below it on each set. Both on the same 2 cores, one after the other on each pair.

**I. "On a processor alone, no matcher we tried that is at least as accurate takes less than twice the time" may be said** if every rival (ORB, SIFT, XFeat quick, XFeat with LighterGlue 1024 and 2048, LoMa pico, nano and micro) that scores at least as high as the mode on **both** sets takes at least twice its mean time, on the desktop processor and on the iPhone's processor (without Core ML and Metal). Until the iPhone has run it, only the desktop half can be reported.

**J. "Much more accurate than ORB and SIFT"** if it is at least 10 points above ORB and 5 above SIFT on each set, with the 95% interval above 0.

One look at the scores. If H fails, `views` stays the recommendation and the mode an option.

## Result (2026-12-29)

Truth check: LoMa-B puts 92% of 40 cameras within 5 degrees on each set, so both count. Times: 2 cores of the x86 server, every method in turn on each pair, better of two runs. All of it: [report](results/report.txt).

| | phone, AUC@5 | rooms, AUC@5 | mean time per pair |
|---|---|---|---|
| ORB | 35.3 | 6.9 | 352 ms, with OpenCV's exhaustive matching |
| SIFT | 56.7 | 5.8 | 116 ms |
| XFeat quick | 42.9 | 13.8 | 153 ms |
| XFeat + LighterGlue 1024 | 53.5 | 18.0 | 223 ms |
| XFeat + LighterGlue 2048 | 58.9 | 21.2 | 650 ms |
| LoMa pico | 60.6 | 17.7 | 257 ms |
| LoMa nano | 70.1 | 26.7 | 417 ms |
| LoMa micro | 70.3 | 37.0 | 794 ms |
| DASH, `views` | 67.3 | 17.9 | 120 ms |
| **DASH, embedded** | **68.6** | **19.9** | **81 ms** |
| DASH, everything on | 70.8 | 25.0 | 244 ms |

- **H passes.** 67% of the time of `views` (at most 80% was asked), +1.3 [-0.2, +2.7] and +2.0 [-1.3, +5.9] points. As accurate, not proven more accurate.
- **I holds on the desktop processor.** Only LoMa nano and micro score at least as high on both sets. The faster, nano, takes 5.1 times as long. **The iPhone half has not been run.**
- **J passes.** +33.3 and +13.0 on ORB, +11.9 and +14.2 on SIFT, all intervals above 0.
- **Rooms are hard for everyone.** The mode puts 32% of those cameras within 5 degrees, LoMa micro 61%. Where accuracy counts more than time, LoMa stays the better choice.

## Changed after the look

**1024 keypoints vote for the rotation, not 2048.** Chosen on the old phone and hall pairs (65.3 and 32.7 against 62.3 and 32.5). A second look at the new photos: 68.5 and 19.9, 81 against 87 ms side by side ([data](results/votes_1024.json)). `dashsdk_config_embedded` sets it.

## ARM

A Linux server of GitHub with 2 ARM cores (Neoverse N2), GCC, the 20 pairs of the iPhone app (`arm.py`). Mean time per pair, "before" is main on the morning of 2026-12-29, "now" is 2026-12-30:

| | before | now |
|---|---|---|
| one look | 224 ms | 105 ms |
| `views` | 387 ms | 193 ms |
| embedded, with `views` as on December 29 | | 143 ms |
| **embedded, now without `views`** | | **93 ms** |
| embedded, rotation given as 0, which is wrong for most of these pairs | | 61 ms |

- **Most of the gain is `core/neon.hpp`.** GCC sent every vector of the translation layer through memory.
- **Apple's compiler did not have that problem,** so an M1 Mac shows no gain, and none is expected on an iPhone.
- **Corrected on 2026-12-30:** we wrote "give the rotation if a motion sensor knows it, it saves about a third". See [Giving the rotation](#giving-the-rotation).
- **This is a server, not a board.** A Raspberry Pi 5 or a drone's computer has not been measured. The rivals were timed on such a server later that day: LoMa nano took 8.9 times as long as this mode ([device test](../../apps/devicetest/README.md)).
- The quicker blur and Hessian save about 5% of the whole here.

## Without viewpoint correction (2026-12-30)

`views` compares photos pressed to imitate other viewpoints, "as in ASIFT" (our own words in `engine/src/dashcv/views.py`). A US patent on ASIFT (8,687,920 B2, filed May 2009) may cover it; an attorney has to say. So the mode must do without. (Removed from the code the same day.)

Tuning pairs of phone2 (old phone, hall), AUC@5 and mean time on 2 cores:

| | phone | hall | time, phone / hall |
|---|---|---|---|
| embedded as merged on December 29, with `views` | 65.3 | 32.7 | 75 / 58 ms |
| without `views`, full pyramid | 61.1 | 31.9 | 66 / 46 ms |
| **A:** without `views`, pyramid halved sooner | 62.2 | 32.6 | 57 / 42 ms |
| A, growing at most 1000 | 61.0 | 30.8 | 50 / 37 ms |
| **B:** A with saddle points | 63.7 | 38.4 | 85 / 62 ms |

**Rule for choosing, written before A and B were run on the pairs of December 29** (which are no longer unseen): B if it scores at least 1 point above A on **each** set and its mean time over all pairs is at most 1.15 times that of the merged mode. Otherwise A.

**Result: A.** B is above A by 0.6 and 4.6 points, and the rule asked for 1 on each set. ([Data](results/without_views.txt))

| | phone | rooms | mean time over all pairs |
|---|---|---|---|
| embedded with `views` | 68.5 | 19.9 | 76.5 ms |
| **A, now the mode** | **67.4** | **17.8** | **55.1 ms** |
| B, the same with `saddles` | 68.0 | 22.4 | 82.2 ms |
| one look | 62.8 | 14.9 | 44.0 ms |

- **A against the version with `views`:** -1.1 [-2.8, +0.4] and -2.1 [-5.5, +0.8]. No proven loss, but up to 5.5 points in the rooms cannot be excluded. 28% less time.
- **These pairs had been scored before,** so this is weaker evidence than the test of December 29.
- **The sentence of rule I must be redone for A.** Of the rivals, only LoMa nano (70.1 and 26.7) and micro are at least as accurate on both sets; nano took 417 ms.
- `saddles=1` is worth trying where walls are bare: +5.8 in the hall and +4.6 in the rooms, for about half as much time again.

## Giving the rotation

Found while preparing the [device test](../../apps/devicetest/README.md): the times above for "rotation given" were taken with the angle 0, while the cameras of these pairs are turned by 15 degrees in the middle. DASH then finds fewer matches and has less to do, so the saving looked larger than it is, and nobody had looked at the accuracy. Now on all 273 pairs (seen before), with the true turn about the viewing direction, the best a motion sensor could tell (`roll.py`, 2 desktop cores):

| | phone, AUC@5 | rooms, AUC@5 | mean time |
|---|---|---|---|
| **the library finds the rotation** | **67.3** | **17.7** | 49.5 ms |
| true turn of the camera given | 62.2, by -5.1 [-8.0, -2.1] | 16.8, by -0.9 [-4.0, +2.5] | 37.9 ms |
| 0 given | 36.8 | 13.2 | 31.7 ms |

- **It saves 23%, not a third, and costs accuracy where the camera circles an object.** The picture of the object is then turned by another angle than the camera.
- In rooms no loss is proven, though 4 points cannot be excluded. Not tested: drones looking straight down, or video with small steps, where the two angles should agree.
- **Default: let the library find it.**

**ORB with 1000 points, what small devices usually run,** scores 19.5 on phone and 1.2 in the rooms on the same pairs, in 21.6 ms.

## Recognising a place

`dashsdk_index_*`. 304 phone photos of 152 videos in the index; asked with the 304 others: which video is it? The pairs had been chosen for a clear change of viewpoint. One processor core for asking, `places.py`:

| | right first | among the first five |
|---|---|---|
| **`extract_any_rotation`**, 250 features kept, 250 vote | 58% | 83% |
| the same, 60 vote | 52% | 68% |
| the same, photo turned by 90 degrees | 58% | 83% |
| `extract` | 43% | 64% |

- **Use `extract_any_rotation` for the index, even for upright photos.**
- **Time grows with the index:** 4 ms among 300 photos, 67 ms among 3,600, 0.47 s among 18,000. With 60 votes about a quarter of that.
- A place is a suggestion. Confirm it by matching the two photos.
- Nothing else was tried on this, so it is no comparison with other methods.
