# Speed test for Android phones and ARM boards

One program that times DASH's embedded mode and its rivals on the device itself, **on the processor alone**: no graphics chip, no neural chip. Made for a Pixel 4 (Android) and a Raspberry Pi 3 (64-bit Linux); it runs on any 64-bit ARM device with either system. It sends nothing anywhere.

## Rule, written before it was run on any device or ARM server (2026-12-30)

**Photos:** the 20 pairs of the iPhone app (WildRGB-D phone videos, 480 x 640). Twenty pairs are enough for times, not for accuracy. **Accuracy comes from the 152 phone and 121 rooms pairs** of [experiments/embedded](../../experiments/embedded/README.md), scored on a desktop. DASH embedded has 67.4 and 17.8 there (AUC@5).

**Methods:** DASH embedded (judged), the same with the rotation given, DASH one look, SIFT, ORB with 8192 and with 1000 points, XFeat quick, XFeat with LighterGlue 1024 and 2048, LoMa pico, nano and micro. ORB with 1000 points is what small devices usually run; its accuracy was never scored here and is scored now, on the same 273 pairs.

**Timing:** from two photos in memory to matched points; finding the camera from the matches is left out for everyone. Every method uses all fast cores, one thread on each, and is kept on them. Two warm-up pairs, then the 20 pairs, in two rounds, the second in the opposite order. The time of a pair is the mean of its two rounds; the time of a method is the mean over the pairs. Each method runs in a process of its own, so memory is measured, and one that does not fit in memory is reported as such instead of ending the test.

**K. "On this device's processor, no matcher we tried that is at least as accurate takes less than twice the time"** may be said of a device if every rival that scores at least as high as DASH embedded on **both** sets (today LoMa nano and micro) takes at least twice its time there, with the lower end of the 95% interval over the pairs at 2 or more. A rival that does not fit in memory counts as not running, and the sentence must say so.

**L. "Faster than SIFT, and more accurate"** if DASH embedded's time is below SIFT's, with the 95% interval on that side.

**The device's result counts only if**

- each method finds, over the 20 pairs, within 5% as many matches as the same program does on the x86 desktop;
- the second round of DASH embedded takes within 15% of the first. Otherwise the device got hot or was busy, and the test is run once more after cooling. If it fails again, the result is reported with that remark and K and L are not claimed.

**What it cannot say**

- Nothing about the graphics or neural chip of the Pixel 4. LoMa or XFeat may be much faster there.
- A Pixel 4 is not a Raspberry Pi 5, even if their fast cores are related: memory, cooling and clock differ.
- Rivals run as 32-bit networks in ONNX Runtime. Versions with 8-bit numbers, made for a device, could be faster, and were not made here.
- ORB with 1000 points is expected to be faster than DASH. That is no failure; what it gives up in accuracy is reported next to it.

One look at each device's result. If K fails on a device, the status page says so.

## Results

**Raspberry Pi 3: not run yet.**

### Pixel 4

Android 13, four fast cores, 2026-12-30; [data](results/pixel4-2026-12-30.jsonl.gz). **It counts:** match counts within 1% of the desktop's, second round of DASH 13% quicker than the first (limit 15%).

| | time per pair | times DASH embedded | memory |
|---|---|---|---|
| **DASH, embedded** | **166 ms** | | 89 MB |
| the same, true turn of the camera given | 99 ms | 0.6 | 84 MB |
| DASH, one look | 172 ms | 1.0 | 92 MB |
| ORB, 1000 points | 73 ms | 0.4 | 44 MB |
| SIFT | 347 ms | 2.1 [1.9, 2.4] | 112 MB |
| XFeat quick | 365 ms | 2.2 | 232 MB |
| ORB, 8192 points | 497 ms | 3.0 | 60 MB |
| XFeat + LighterGlue 1024 | 502 ms | 3.0 | 177 MB |
| LoMa pico | 946 ms | 5.7 | 239 MB |
| XFeat + LighterGlue 2048 | 1033 ms | 6.2 | 348 MB |
| LoMa nano | 1426 ms | 8.6 [7.6, 9.8] | 286 MB |
| LoMa micro | 2295 ms | 13.9 [12.2, 15.7] | 433 MB |

**K and L hold on this phone's processor.** Read with these:

- ORB with 1000 points is over twice as fast as DASH, and far less accurate (AUC@5 19.5 and 1.2, against 67.4 and 17.8).
- The two rounds differ by up to two thirds for single methods (ORB 1000: 55 and 90 ms; rotation given: 78 and 120 ms; SIFT: 300 and 394 ms). Treat the times as rough. The distance to LoMa is far larger than that.
- The phone did not tell its temperature (the data's `heat` 0 means unknown).
- "One look" saves nothing here.

### ARM server

An ARM server of GitHub (2 cores, the workflow's own run of the packed test, 2026-12-30; [data](results/arm-server-2026-12-30.jsonl.gz)). It is no small device; it shows that the package works and is the first time the rivals were timed on ARM. Match counts within 1% of the desktop's, second round within 1% of the first.

| | time per pair | times DASH embedded | memory |
|---|---|---|---|
| **DASH, embedded** | **100 ms** | | 59 MB |
| the same, true turn of the camera given | 74 ms | 0.7 | 59 MB |
| DASH, one look | 124 ms | 1.2 | 68 MB |
| ORB, 1000 points | 29 ms | 0.3 | 22 MB |
| SIFT | 168 ms | 1.7 [1.5, 1.9] | 92 MB |
| XFeat quick | 208 ms | 2.1 | 210 MB |
| XFeat + LighterGlue 1024 | 293 ms | 2.9 | 155 MB |
| ORB, 8192 points | 307 ms | 3.1 | 33 MB |
| LoMa pico | 561 ms | 5.6 | 226 MB |
| XFeat + LighterGlue 2048 | 724 ms | 7.3 | 317 MB |
| LoMa nano | 885 ms | 8.9 [8.0, 9.9] | 274 MB |
| LoMa micro | 1559 ms | 15.6 [14.1, 17.5] | 422 MB |

K and L hold on this server. LoMa nano and micro, the two that are at least as accurate, take 8.9 and 15.6 times as long.

## Run it

[START-HERE.txt](START-HERE.txt) goes with the package. `run-pi.sh` runs on the board; `run-android.sh` runs on a computer with the phone on USB, copies the test to the phone's temporary folder and removes it afterwards. `report.py RESULT.jsonl` judges the file that comes back.

## How it was made

- `devicetest.cpp` runs every method; XFeat and LoMa come from the iPhone app's code. ORB and SIFT (OpenCV 4.12) are matched in one pass over the distances on all cores, which is quicker than the Python code that scored them.
- `build.sh native|cross|android WORK` fetches OpenCV and ONNX Runtime, checks them against fixed sums, and builds. `pack.py` writes the photos, the pairs with the true turn between the cameras, and the networks. The workflow `devicetest` does it all, for pull requests with the label `device`.
- `expected.json`: how many matches each method finds on the x86 desktop.

**Checked before any run on a device:** on the desktop, DASH gives the same number of matches as the Python binding on every pair. The Linux build ran on an emulated Cortex-A53, the Pi 3's processor, and the Android build on an emulated Cortex-A76 with the loader and C library of an Android 9 system image: no missing instruction, and match counts within 1% of the desktop's on the pairs tried. An emulator says nothing about speed.

**A mistake it brought to light:** the time for "rotation given" had been measured with a wrong rotation ([details](../../experiments/embedded/README.md#giving-the-rotation)). The test uses the true one.
