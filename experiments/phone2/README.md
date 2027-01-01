# New photos, and LoMa: four more tests

| test | rule | result |
|---|---|---|
| Second: DASH and XFeat on new photos | A, B | failed, because of the hall |
| Third: LoMa, full and slimmed down, on a processor | C | failed |
| Fourth: LoMa on an iPhone | E | failed; the phone was hot, which was unfair to LoMa |
| **Fifth: the same with DASH on the graphics chip too, on a cool phone** | F, G | failed. **These are the iPhone times to use** |

The first test is that of the [iPhone app](../../apps/speedtest/README.md). Everything below stands as it was written at the time.

# Second phone test: DASH's simplest mode, on photos that played no part in making it

The [first test on an iPhone](../../apps/speedtest/README.md) failed its rule. "DASH, one look" (no viewpoint correction) was quick enough, but it was not the judged method, so that was an idea and not a result. This is the test of the idea.
It also repeats the comparison for "DASH, views", because its accuracy there came from photos that were **not** new (next section).

## Why new photos were needed

The indoor photos of [experiments/unseen](../unseen/README.md) were called unseen. They were not. Three sequences were used, freiburg1_room, freiburg2_desk and freiburg3_long_office_household, and all three are among the six on which match growing, saddle points and the fast mode were chosen in December 2026.
The names were not written in this repository, only "six TUM RGB-D sequences"; they were found in the notes of that work on 2026-12-28. HardMatch and WxBS are not affected.

## Photos (chosen from positions and depth alone, before any matcher saw them)

| Set | What | Truth | Pairs |
|---|---|---|---|
| **phone** | WildRGB-D (MIT license): phone videos around everyday objects at home and at work, 480 x 640. 19 kinds of object, 4 videos of each drawn at random, up to 2 pairs per video | the authors' camera positions, from the phone's depth sensor and SLAM | see `results/pairs.json` |
| **hall** | TUM RGB-D (CC BY 4.0), freiburg2_pioneer_slam, _slam2 and _360: a robot in an industrial hall, 640 x 480. Same authors as the tuning photos, but another place, another carrier, and not among the six | motion capture | up to 50 per sequence |

A pair counts if each photo sees at least 20% of what the other sees, from 20 to 50 degrees apart. The upper limit was added after the first draw had a middle angle of 73 degrees in the phone set, before any matcher ran: beyond 50 degrees every sparse method was known to fail.

## Rule, written before scoring (2026-12-28)

Accuracy: AUC@5 with PoseLib, each method at its best of the limits 0.5, 1, 2 and 4 px, on the desktop. Intervals: 95%, resampling whole videos or sequences' pairs (2000 times). Time: middle value over 20 phone pairs in the app, on the iPhone 16, each method at its better thread count.
"LighterGlue" means XFeat with LighterGlue at 1024, 2048 or 4096 points, on any chip.

**A. "DASH, one look" has a case on phones** if all three hold:
1. on the iPhone it takes at most half the time of the fastest LighterGlue, and no longer than the fastest quick XFeat (the same limits as in the first test);
2. on **each** of the two sets it scores no more than 3 points below LighterGlue with 1024 points, the quickest one;
3. on **each** of the two sets it scores no lower than quick XFeat.

**B. "Faster and more accurate than XFeat with LighterGlue at its fastest setting" may be said of "DASH, views"** if on the iPhone it is faster than the fastest LighterGlue, and it scores higher than LighterGlue with 1024 points on both sets, with the interval of the difference above 0 on the phone set. Otherwise the sentence is withdrawn.

If A fails, no more variants of DASH are tried on these photos, and the status page says that DASH has no case on phones.

Methods as in the first test. The phone photos are upright, so XFeat and LighterGlue are exported again for 480 x 640. A check that the truth is good enough: LoMa-B on 40 pairs of each set must put at least 80% of the cameras within 5 degrees; if not, the set is not used.

## Result (2026-12-28)

**A fails and B fails, both because of the hall.** Both sets pass the check of the truth: LoMa-B puts 88% (phone) and 95% (hall) of 40 cameras within 5 degrees.

| AUC@5, desktop | phone, 152 pairs | hall, 116 pairs | desktop time, phone pairs |
|---|---|---|---|
| **DASH, one look** (A) | 54.4 | 26.7 | 74 ms |
| **DASH, views** (B) | **60.8** | 26.9 | 141 ms |
| DASH, everything on (not judged) | 65.0 | 38.0 | 308 ms |
| XFeat quick | 38.6 | 31.5 | 172 ms |
| XFeat with LighterGlue 1024 | 47.7 | 27.9 | 236 ms |
| XFeat with LighterGlue 2048 | 51.5 | 32.6 | 667 ms |
| XFeat with LighterGlue 4096 | 50.6 | 34.9 | 2301 ms |
| SIFT (OpenCV) | 50.3 | 21.5 | 140 ms |
| LoMa-B, 40 pairs of each only | 71.4 | 55.4 | |

- **A, condition 2 holds:** one look is 6.7 above LighterGlue 1024 on phone photos and 1.2 below in the hall (3 allowed). **Condition 3 fails:** 4.8 below quick XFeat in the hall [-11.5, -0.3].
- **B fails:** views is 13.1 above LighterGlue 1024 on phone photos [+8.5, +18.4], but 1.0 below in the hall [-6.8, +3.5]. "Faster and more accurate than XFeat with LighterGlue at its fastest setting" is withdrawn.
- **The iPhone run was not needed:** no time could turn either result, so condition 1 was not measured on these photos. The app with these photos was built and works in a simulator.

**What the two sets show.** On phone videos of objects close by, DASH with views is ahead of every XFeat variant, by 9.3 to 22.2 points, with every interval above 0. In the hall, with plain walls, a bare floor and a low robot, it is level with the smallest LighterGlue and behind the larger ones.
Viewpoint correction adds 6.4 points on phone photos and nothing in the hall. Against SIFT, one look is not clearly better on phone photos (+4.0 [-0.4, +8.0]); views is (+10.4 [+5.6, +15.2]).

**Not a result:** "everything on" is above every XFeat variant in both sets. It was not judged, its options were chosen on other recordings by the same TUM authors, and on the iPhone it took 150 ms in the first test. By the rule no more variants are tried on these photos.

# Third test: DASH against LoMa, full and slimmed down

## Rule, written before scoring (2026-12-28)

**What is known already:** full LoMa-B on 40 pairs of each set, as the check of the truth above (71.4 and 55.4, far above DASH), and the scores of DASH on both sets. **What is not:** LoMa on all pairs, and how accurate it stays when it is made fast. The published times are for graphics cards; here everything runs on 2 processor cores.
LoMa's own number format (bfloat16) was tried against the ordinary one, timing only: it is the faster one, 19.7 s against 24.4 s, and is kept.

**Photos and score:** the 152 phone and 116 hall pairs above, AUC@5, as above. No setting of DASH is changed.

**LoMa's settings**, chosen from times on 3 pairs without looking at any score. Fewer points, smaller input and stopping after 3 of 9 layers are the ways its authors' code offers to save time:

| | network | points | layers | input for finding, describing |
|---|---|---|---|---|
| full | LoMa-B | 4096 | 9 | 1024, 784 |
| light | LoMa-B64 | 2048 | 9 | 1024, 784 |
| small | LoMa-B64 | 1024 | 9 | 640, 448 |
| tiny | LoMa-B64 | 512 | 3 | 512, 336 |
| micro | LoMa-B64 | 512 | 3 | 320, 224 |

**C. "On an ordinary processor, no LoMa setting tried here is as accurate as DASH in less than ten times its time" may be said** if on **each** of the two sets every LoMa setting whose middle time is under ten times that of "DASH, views" on that set also scores below it.
If C fails, DASH's speed is not a reason to prefer it to LoMa on a processor, and the status page and the article say so.

**D. Reported whatever comes out:** the gap between full LoMa and "DASH, views" with its interval, and the quickest LoMa setting that is at least as accurate as DASH on each set.

## Result (2026-12-28)

**C fails. DASH's speed is not a reason to prefer it to LoMa, even on a processor.** The slimmest judged LoMa ("micro") takes about 5 to 6 times as long as DASH with views and is far more accurate in both places.

| | phone, AUC@5 | hall, AUC@5 | time per pair, phone / hall, side by side (`times.py`) |
|---|---|---|---|
| **DASH, views** | **60.8** | **26.9** | **116 / 100 ms** |
| DASH, everything on (not judged) | 65.0 | 38.0 | 237 / 166 ms |
| LoMa-B, full | 71.2 | 53.3 | about 20 s |
| LoMa-B64, light | 70.6 | 52.0 | about 14 s |
| LoMa-B64, small | 70.9 | 52.8 | about 4.7 s |
| LoMa-B64, tiny | 69.8 | 50.1 | about 1.8 s |
| **LoMa-B64, micro** | **67.5** | **47.4** | **590 / 597 ms** |
| LoMa-B64, nano (added later) | 64.6 | 41.7 | 299 / 303 ms |
| LoMa-B64, pico (added later) | 53.8 | 31.6 | 171 / 175 ms |

- **Micro against DASH, views:** +6.7 on phone photos [+2.9, +10.5] and +20.5 in the hall [+15.4, +25.5]. Its time was under ten times DASH's on both sets, so the rule fails twice.
- **D, full LoMa against DASH, views:** +10.4 [+6.2, +14.8] and +26.4 [+21.7, +31.0].
- **D, the quickest LoMa at least as accurate as DASH on each set:** nano, 2.6 and 3.0 times DASH's time. On phone photos its lead of 3.8 is within chance [-0.1, +8.6], in the hall 14.8 is not [+9.9, +20.1].
- **Where DASH's speed still counts:** against pico, which takes 1.5 to 1.8 times as long. There DASH is 7.0 ahead on phone photos [+2.7, +11.1], and 4.7 behind in the hall, within chance [-1.4, +10.3]. So it counts below about 0.2 s per pair on this machine, for photos of near things.
- Nano and pico were added after the first scores were seen, to find that point. They were not part of the rule.
- LoMa barely suffers from being slimmed: from full to micro it loses 3.7 and 5.9 points and runs over 30 times as fast.

**"80 to 140 times as fast as LoMa" is withdrawn.** It compared DASH with LoMa's full settings only. That was an unfair choice of ours: nobody who is short of time would use them.

**The kind of processor.** This server's processor has instructions for neural networks (AMX) that most laptops lack. With LoMa in ordinary numbers, on 8 pairs per set (noisier): without AMX micro takes 5.1 and 7.6 times DASH's time, and with AVX2 only 7.3 and 8.4 times, nano 4.6 and 5.7 (`times_laptop.json`). C fails there too.
In LoMa's default format, which such a processor must emulate, micro takes 17 to 20 times as long; whoever runs it there should switch the format.

**Limits.** Photos of 640 x 480. LoMa shrinks every photo first, so its time hardly grows with larger ones, while DASH's does; how the accuracy compares there was not tested. No phone and no graphics card. The slim settings were not run on HardMatch or WxBS.

# Fourth test: DASH next to LoMa on an iPhone

## Rule, written before LoMa was run on any phone (2026-12-28)

**LoMa in the app.** The authors have no phone version that we found, so it was converted: LoMa-B64's networks to ONNX, the steps between them in C++ (`apps/speedtest/App/loma.cpp`). On 20 phone pairs it gives 98.8 to 100% of the matches of the authors' code to within 0.05 pixels, and the same accuracy (`tools/check_loma.py`).
Settings as in the third test: small, tiny and micro, and also nano and pico, which are part of the rule here. Each runs on the processor with 2 threads and with all cores, and through Core ML, which can use Apple's neural chip and graphics chip. LoMa-B at full settings is left out: its descriptions alone would need about 600 MB per photo.

**Time:** the middle value over the 20 phone pairs in the app (every seventh of the 152), from two photos in memory to matched points, each method at its fastest way of running. **Accuracy:** the scores of the third test on all 152 and 116 pairs, already known. The matches found on the phone are scored too, as a check: a LoMa setting whose AUC@5 on the 20 pairs falls more than 5 points below the same setting's on the processor of the same phone counts only by its processor time.

**E. DASH has a speed case against LoMa on an iPhone** if "DASH, views" takes at most half the time of the fastest LoMa setting that scores at least as high as it on **both** photo sets (that is nano, micro, tiny and small; pico scores lower on phone photos).
Otherwise it has none, and the status page and the article say so. The result is for one phone.

## Result on an iPhone 16 (2026-12-28)

**E fails: DASH has no speed case against LoMa on an iPhone.** iPhone 16 (`iPhone17,3`), iOS 27.2.1, all 24 methods ran. Each at its fastest way of running:

| | way | time per pair | against DASH, views | phone, AUC@5 | hall, AUC@5 |
|---|---|---|---|---|---|
| DASH, one look | all cores | 48 ms | 0.52 | 54.4 | 26.7 |
| **DASH, views** | all cores | **92 ms** | 1 | 60.8 | 26.9 |
| DASH, everything on | all cores | 158 ms | 1.7 | 65.0 | 38.0 |
| LoMa pico | Core ML | 116 ms | 1.3 | 53.8 | 31.6 |
| **LoMa nano** | Core ML | **139 ms** | **1.5 [1.25, 2.02]** | 64.6 | 41.7 |
| LoMa micro | Core ML | 324 ms | 3.5 | 67.5 | 47.4 |
| LoMa tiny | Core ML | 666 ms | 7.2 | 69.8 | 50.1 |
| LoMa small | Core ML | 1467 ms | 16 | 70.9 | 52.8 |
| XFeat quick | all cores | 99 ms | 1.1 | 38.6 | 31.5 |
| XFeat with LighterGlue 1024 | Core ML | 130 ms | 1.4 | 47.7 | 27.9 |

- **The rule:** the fastest LoMa at least as accurate as DASH, views on both sets is nano, 139 ms. Half of it is 70 ms; DASH took 92.
- **The check of Core ML holds:** on the 20 pairs every LoMa setting has the same AUC@5 through Core ML as on the phone's processor.
- **Without Apple's chips LoMa is slow on the phone:** nano takes 576 ms on the processor, 6.3 times DASH's time, and micro 1085 ms.
- **LoMa needs time to start:** 13 s to open nano, micro or tiny through Core ML, 40 s for small. DASH needs none. Keeping the prepared model between starts, which the app does not do, might avoid most of that.
- **Heat worked against LoMa.** The phone was normal before and hot after. LoMa's Core ML runs came after about 7 minutes of heavy processor work, DASH's (all cores) after about half of that; nano's first five pairs took 130 ms on average and its last five 221. So a cool phone would probably widen the failure, not mend it, but that was not measured.

**What is left for DASH on a phone:** it is 1.5 times as fast as the LoMa that beats it, starts at once and needs no neural chip. "One look" takes 48 ms, faster than any LoMa tried. For that it gives up accuracy, a lot of it in places like the hall.

**Limits.** One phone, one run, 20 pairs of 480 x 640 photos. Battery use was not measured. `phone.py` computes the times and scores from `apps/speedtest/results/iphone16-loma-2026-12-28.json.gz`.

# Fifth test: DASH on the graphics chip too

Set on 2026-12-28, before this version's accuracy was scored on the 268 pairs and before it ran on a phone. In the fourth test LoMa could use Apple's chips and DASH could not. The library now finds and describes keypoints on the graphics chip (`gpu = 1`, `core/chip.*`).

**Not through Core ML.** Core ML runs neural networks, and DASH is none: it samples patches at places that depend on the photo. Metal is Apple's direct way to the same graphics chip. The neural chip stays out of reach for DASH; LoMa may use it.

- **Accuracy.** The same kernels, run on the desktop processor (`DASHSDK_CHIP=emulated`), are scored on all 268 pairs. That score, not the processor version's, is what counts below.
- **F, the same bar as E:** DASH has a speed case against LoMa on an iPhone if "DASH, views" on the graphics chip takes at most half the time of the fastest LoMa setting (nano, micro, tiny, small) that scores at least as high as it on **both** photo sets. DASH's score is the one on the chip. If pico scores at least as high on both, it counts too.
- **G, the harder question:** the same for "DASH, everything on". It failed no rule before, because it was never the one judged; its result is reported whatever it is, and F alone decides the claim about speed.
- **Fairer to both than the fourth test:** all methods run twice, the second time in the opposite order, so that heat and order fall on each alike. A pair's time is the mean of its two. The slow settings (small and tiny, anything on the processor except DASH with views) stay out: their times are known, and they heated the phone.
- **Checks:** the phone's matches must score within 5 points of the same version on the desktop on the 20 pairs; otherwise DASH's chip version counts as broken and F fails.
- One phone, 20 pairs, 480 x 640. LoMa runs through ONNX Runtime and Core ML, not through a hand-made Core ML or Metal version, which might be faster. A pass would have to say so.

## Accuracy on the chip (2026-12-28, before any phone run)

All 268 pairs with the chip's kernels on the desktop. Nothing is lost that this test can see:

| AUC@5 | phone, processor | phone, chip | hall, processor | hall, chip |
|---|---|---|---|---|
| DASH, one look | 54.4 | 55.0 | 26.7 | 27.0 |
| **DASH, views** | 60.8 | **60.7** | 26.9 | **27.5** |
| DASH, everything on | 65.0 | 64.1 | 38.0 | 36.5 |

So the LoMa that F compares with is still nano (64.6 and 41.7); pico is below DASH on phone photos (53.8). For G it is nano too: 64.6 and 41.7 against 64.1 and 36.5.

On an M1 Mac of GitHub (a shared, virtual one, so roughly): DASH with views 41 to 53 ms on the chip against 83 to 86 on the processor, one look 26 against 37 to 48, everything on 85 to 87 against 121 to 123. A phone has not run it yet.

## Result on an iPhone 16 (2026-12-28)

**F fails, and so does G: DASH has no speed case against LoMa on an iPhone, with the graphics chip either.** iPhone 16 (`iPhone17,3`), iOS 27.2.1, heat normal before and after, all 8 methods ran. The time of a pair is the mean of two rounds.

| | time per pair | round 1, round 2 | phone, AUC@5 | hall, AUC@5 |
|---|---|---|---|---|
| DASH, one look, graphics chip | 45 ms | 36, 54 | 55.0 | 27.0 |
| **DASH, views, graphics chip** (judged) | **95 ms** | 114, 82 | 60.7 | 27.5 |
| DASH, views, processor | 93 ms | 91, 95 | 60.8 | 26.9 |
| DASH, everything on, graphics chip | 121 ms | 124, 109 | 64.1 | 36.5 |
| LoMa pico, Core ML | 123 ms | 121, 121 | 53.8 | 31.6 |
| **LoMa nano, Core ML** | **113 ms** | 109, 117 | 64.6 | 41.7 |
| LoMa micro, Core ML | 184 ms | 182, 187 | 67.5 | 47.4 |
| XFeat with LighterGlue 1024, Core ML | 130 ms | 131, 129 | 47.7 | 27.9 |

- **F:** half of nano's 113 ms is 57; DASH took 95. Nano takes 1.19 times as long [1.03, 1.29]. DASH's faster round, 82 ms, would fail too.
- **G:** everything on takes 121 ms, longer than nano (0.94 times [0.72, 1.14]) and scores lower.
- **Checks met:** on the 20 pairs the phone's matches score 38.3, 48.5 and 55.3, the desktop's chip kernels 38.4, 51.9 and 55.0.
- **The chip gave no gain on the phone** for the judged mode, against about half the time on an M1 Mac. The same work took 49 to 201 ms within a round, while the processor's times hardly moved between rounds. A likely reason, not measured: the phone lowers the chip's clock because DASH uses it in short bursts.
- **The fourth test was unfair to LoMa.** On a cool phone nano takes 113 ms instead of 139 and micro 184 instead of 324; DASH on the processor is the same (93 and 92).
- **Not a pass by another door:** one look on the chip takes 45 ms, and nano 2.5 times as long [1.9, 3.1]. It was not the judged mode, 48 ms on the processor is nearly the same, and in the hall it is 15 points behind.

`apps/speedtest/results/iphone16-chip-2026-12-28.json.gz` has every time and match.
