# Changes

## 1.0.1 (2027-01-01)

- `dash-view`: a page in your browser that shows what DASH matches between two photos. Needs only NumPy.
- A browser demo: DASH compiled to WebAssembly (`web/`). No change to the library.
- The project page on PyPI now shows the corrected result table, and its links work.
- The matching itself is unchanged from 1.0.0.

## 1.0.0 (2026-12-30)

First open-source release of the whole of DASH, under the MIT license.

- One package: `pip install dashcv`. A C++ library with Python access through NumPy. No Python fallback: a C++ compiler is needed where no ready-made build exists.
- `dashcv.match`, `dashcv.Matcher`, `preset="embedded"` for processors without a graphics or neural chip.
- New next to dashcv 0.2: match growing (`grow`), saddle points, fast matching, a photo index for recognising places, a Metal version for Apple devices,
  builds for Windows, Android and 64-bit ARM Linux, a C interface with a C++ wrapper, a COLMAP plugin and a tuning tool.
- `DashPairMatcher` still works. `DASH(...).detect_and_compute` is replaced by `Matcher(...).extract`.
- Viewpoint correction (`views`), which earlier development versions had, is not included, because a US patent (8,687,920) may cover it. Result tables that name `views` record what was measured before.
- The research code (NVIDIA GPU version, training, benchmarks) is in `engine/`.
