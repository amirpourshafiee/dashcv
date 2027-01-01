# Speed test for iPhone and iPad

> The first result is below. The latest one, with LoMa in the app and DASH on the graphics chip, is the fifth test in [phone2](../../experiments/phone2/README.md).

Times DASH and XFeat, a free neural matcher made for small devices, on the device itself. Both on the processor, and XFeat also through Core ML, which lets Apple's neural chip and graphics chip help. The app itself sends nothing; you share the result by hand. ONNX Runtime, from Microsoft, reports usage by default: the app switches that off in both ways it offers. Airplane mode makes sure, and gives steadier times.

## Rule, written before it was run on any iPhone or iPad (2026-12-28)

Photos: 20 of the 148 indoor pairs (TUM RGB-D, 640 x 480) of [experiments/unseen](../../experiments/unseen/README.md). Accuracy of each method is known from all 148 (AUC@5, 2 desktop cores):

| | AUC@5 | desktop time per pair |
|---|---|---|
| DASH, one look | 32.5 | 57 ms |
| **DASH, views** (judged) | 38.5 | 122 ms |
| DASH, everything on | 43.8 | 206 ms |
| XFeat, its own quick matcher | 23.5 | 147 ms |
| XFeat with LighterGlue, 1024 points | 26.4 | 222 ms |
| XFeat with LighterGlue, 2048 points | 27.8 | 642 ms |
| XFeat with LighterGlue, 4096 points | 29.3 | 2186 ms |

**DASH has a case on phones** if, on the device, "DASH, views" takes at most half the time of the fastest "XFeat with LighterGlue" of any size and on any chip, and at most the time of the fastest quick XFeat.
**Otherwise it has none there**, and the status page says so. Time per pair is the middle value over the 20 pairs, from two photos in memory to matched points. Each method runs with 2 threads and with one per core and is judged at its better one.

LoMa, the most accurate matcher, is not in the app: it takes 20 s per pair on a desktop processor, and no version for phones was found or made here. So the test cannot say that DASH is the best on phones, only how it does against XFeat.

## Result on an iPhone 16 (2026-12-28)

**The rule fails, so DASH has no proven case on phones.** iPhone 16 (`iPhone17,3`), iOS 27.2.1, 6 cores, heat normal before and after, all 17 methods ran. Each method at its better thread count:

| | time per pair | AUC@5, these 20 pairs | AUC@5, 148 pairs, desktop |
|---|---|---|---|
| DASH, one look | 45 ms | 33.2 | 32.5 |
| **DASH, views** (judged) | **81 ms** | 41.3 | 38.5 |
| DASH, everything on | 150 ms | 45.4 | 43.8 |
| XFeat quick, processor | 112 ms | 28.1 | 23.5 |
| XFeat quick, Core ML | 111 ms | 28.1 | 23.5 |
| XFeat with LighterGlue 1024, processor | 169 ms | 26.4 | 26.4 |
| XFeat with LighterGlue 1024, Core ML | 128 ms | 31.0 | 26.4 |
| XFeat with LighterGlue 2048, processor | 405 ms | 35.0 | 27.8 |
| XFeat with LighterGlue 2048, Core ML | 227 ms | 33.8 | 27.8 |
| XFeat with LighterGlue 4096, processor | 1252 ms | 32.2 | 29.3 |

- **First condition, at most half the time of the fastest LighterGlue: failed.** That is 1024 points with Core ML, 128 ms, so the limit was 64 ms and DASH took 81. LighterGlue took 1.59 times as long [1.44, 1.70], not 2.
- **Second condition, no slower than the fastest quick XFeat: met.** 81 against 111 ms, 1.37 times [1.07, 1.54].
- **Corrected:** the 148 pairs, these 20 among them, come from recordings on which parts of DASH were tuned, so their accuracy figures favour DASH. On new photos ([phone2](../../experiments/phone2/README.md)) it is ahead of XFeat on phone videos and level or behind in an industrial hall. The times are not affected.
- DASH, views was faster than every XFeat variant and scored higher than every one, on the 148 pairs and on these 20. The accuracy gaps on 20 pairs are too uncertain to rest anything on.
- Core ML made LighterGlue 1.3 to 1.8 times as fast and quick XFeat no faster. It needed about 5 seconds to open a LighterGlue model.
- The slowest pairs are the same for every run of a method and have the most points, so they are not a sign of the phone slowing down.

**Not a pass by another door.** "DASH, one look" (45 ms) would meet the time limit and scores above every XFeat variant on the 148 pairs. It was not the judged method, so this was an idea for a new test. That test, with its own rule and new photos, [failed](../../experiments/phone2/README.md).

**Limits.** One phone, one run, one indoor data set at 640 x 480. Battery use and memory were not measured. Better exports of XFeat, made for Apple's chips, might be faster. LoMa was not in the test.

The file from the phone is `results/iphone16-2026-12-28.json.gz`, with every time and match.

## Version 4: DASH on the graphics chip next to LoMa

DASH may use the phone's graphics chip here (`gpu = 1`), as LoMa and LighterGlue may through Core ML. Every method runs over the 20 pairs twice, the second time in the opposite order, so that heat and order fall on each alike; the time of a pair is the mean of the two. The rule is the fifth test in [phone2](../../experiments/phone2/README.md).

In a simulator the graphics chip version reports an error: a simulator's chip lacks what the kernels need. `tools/mac_check.py` runs the same code on the Mac itself, with the same matches as the processor's version to within a few in a hundred.

## Run it

1. Open `DashSpeedTest.xcodeproj` in Xcode 16 or newer. Plug in the iPhone or iPad (iOS 17 or newer) and choose it at the top.
2. Click the project, then Signing & Capabilities, and pick your team. A free Apple account is enough. If the name is taken, change the bundle identifier.
3. Press Run. The device may ask for Developer Mode (Settings, Privacy & Security) and for trust in your account (Settings, General, VPN & Device Management).
4. Unplug it from Xcode, turn on airplane mode, close other apps, open the app from the Home Screen and tap "Start the test".
5. Share the result file `dash-speed.json`.

## Checked before any run on a phone

In a simulator on a Mac runner (4 pairs), XFeat's match counts on the processor are those of the Linux build; DASH's differ slightly, by rounding on another kind of processor (85 against 84 matches on the first pair, 80 of them the same to a tenth of a pixel). Core ML gave nearly the same matches there, but a simulator has no neural chip, so nothing is known yet about its speed.

## Build

`tools/export_xfeat.py` makes the ONNX files, `tools/check_xfeat.py` compares them with the authors' code (99.8% of the matches are the same), `tools/pack.py` puts photos and models together. The workflow `speedtest` builds the library for iOS, makes the Xcode project, runs the app in a simulator (whose times mean nothing for a phone) and packs a folder that opens in Xcode.
`tools/score_tum.py MODELS results.json` scores the matches that the device found.

Photos: TUM RGB-D, Computer Vision Group, Technical University of Munich, CC BY 4.0. XFeat and LighterGlue: Verlab, Apache 2.0.
