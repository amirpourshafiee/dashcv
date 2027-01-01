# The whole job: from photos to camera positions, DASH against OpenMVG

In the [fairer test](../openmvg/fairer.md) DASH matched a flight as fast as OpenMVG, but the job as a whole took longer, because DASH handed over five to ten times as many matches. Three changes to the COLMAP plugin since:

1. **Rotations without slow matching.** `--rotation any` takes them from the drone's compass if it fits the photos, otherwise from small copies.
2. **`--thin 500`** hands over only the matches that tie the most photos together, about 500 points per photo.
3. **Photos are read about four times faster**, on all cores, by letting the JPEG decoder shrink them.

**How 500 was chosen:** on Caliterra, Aukerman and Sheffield Park 3, which are not in the test (`choose_thin.py`, `results/choose_thin.jsonl`). It cut mapping to a third or a quarter, and moved the cameras by 7 to 18 cm on average.
DASH's `fast` saved a tenth of the matching or less, so it stays off.

## Rule, written before the test (2026-12-27)

- **Flights, both with survey-grade camera positions:** Helenenschacht (176 photos), and Waterbury (248 photos, Sony WX220 on a senseFly drone, positions good to about 3 cm by its own notes), on which nothing has been reconstructed yet. Each photo with its 10 nearest.
- **DASH:** `python -m dash_colmap` as a user would run it: `--rotation any --thin 500`, everything else at its default (1600 pixels, 8192 points).
- **OpenMVG:** SIFT NORMAL, cascade hashing, fundamental matrix filter, at 1600 pixels and at half size, AVX-512 build. Its photos are made smaller by the same new reader, on both cores.
- **Time: everything**, from the original photos to the camera positions: reading, shrinking, finding, matching, filtering, writing the database, COLMAP's check, COLMAP's mapper with the same settings. Three complete runs, in turn, with mapper seeds 0, 1 and 2. The middle time counts.
- **Error:** mean distance to the true positions after a best fit, mean of the three runs.

**DASH wins a comparison** if its whole job takes no longer and its error is at most 0.4 cm larger, or 5% if that is more, with as many photos placed. There are four comparisons: two flights, two settings of OpenMVG.

- **All four:** DASH is worth showing to drone mapping companies again.
- **Two or three:** worth more work, not yet a sales argument.
- **None or one:** leave drone mapping.

## Result: one win in four. Leave drone mapping

| whole job, middle of three | time | of it mapping | error | photos placed |
|---|---|---|---|---|
| **Helenenschacht**, DASH | 256 s | 132 s | **6.25 cm** | 176 of 176 |
| OpenMVG, 1600 pixels | **195 s** | 66 s | 7.07 cm | 176 |
| OpenMVG, half size | 311 s | 98 s | 7.16 cm | 176 |
| **Waterbury**, DASH | 394 s | 150 s | 309 cm | **248 of 248** |
| OpenMVG, 1600 pixels | **281 s** | 107 s | 197 cm | 230 |
| OpenMVG, half size | 562 s | 164 s | 200 cm | 238 |

- **Helenenschacht:** DASH beats OpenMVG at half size on time and error. Against 1600 pixels it is more exact in every run, but takes 31% longer, so it does not win.
- **Waterbury:** it wins neither. It is the only one to place every photo, and quicker than half size, but its error is larger.

**Checked afterwards**

- **Waterbury's errors are metres for everyone**, though its positions are good to centimetres. Much of that is a bowl shape, which points to the lens calibration rather than the matches. On the 230 photos that both placed, DASH is 275 cm off and OpenMVG 196 (one run each); with a fitted
  bowl taken out, 110 and 146. So the flight says little about which matches are better, but it does not excuse DASH either: as run, its result is worse.
- **Where DASH's 130 s before mapping go** on Helenenschacht (one profiled run, 119 s): COLMAP adding the photos to its database 44 s, matching 35 s, describing 15 s, reading 14 s, finding rotations 6 s. COLMAP's 44 s, in which it decodes every photo, are in OpenMVG's times too.
  Without them on both sides DASH would still be behind OpenMVG at 1600 pixels.
- **What is left is mapping:** DASH still hands over almost three times as many matches as OpenMVG at 1600 pixels. Thinning further might close the gap. It was not tried, because choosing it now would mean fitting it to the test.

**What the changes did for the plugin:** before them, matching and mapping this flight took about 475 s (210 and 265, in the first two experiments). Now it takes 256 s, and the cameras are closer to the truth, not further.

To repeat: `choose_thin.py`, `run_whole.py run 3`, `run_whole.py report`.

## Afterwards: photos added without decoding them (2026-12-27)

The plugin now adds the photos of a one-camera flight to COLMAP's database from their notes alone (`importing.py`), which leaves the same database, byte for byte, on eight flights in both camera modes. Helenenschacht again, three runs, OpenMVG with the same shortcut (`results/quick_import.jsonl`):

| | whole job | before mapping | error |
|---|---|---|---|
| DASH | 173 s (was 256) | 66 s | 6.29 cm |
| OpenMVG, 1600 pixels | 120 s (was 195) | 60 s | 7.04 cm |
| OpenMVG, half size | 229 s (was 311) | 142 s | 7.14 cm |

Adding the 176 photos takes 0.6 s instead of 40. The rest of the difference is the shared machine being quicker this time: mapping, which nobody changed, also took less. **The order is the same as before**, and so is the verdict: DASH is the more exact, OpenMVG at 1600 pixels the
quicker. All of the gap that is left is mapping, 106 s against 60.
