# dashcv

DASH finds the same points in two photos, without a neural network. It runs on a CPU, in C++, and needs nothing but NumPy.

```bash
pip install dashcv
```

```python
from dashcv import DashPairMatcher

points_a, points_b, info = DashPairMatcher(consistent=True).match(photo_a, photo_b)
```

The photos are grayscale NumPy arrays of 8-bit integers, from any image library. They may be turned by any angle.

| option | what it does |
|---|---|
| `consistent=True` | keeps matches that agree with their neighbours (AdaLAM filter) instead of a ratio test |
| `DashPairMatcher(16384)` | more keypoints than the usual 8192: more accurate, slower |
| `match(..., angle=0)` | for photos that are both upright: faster |

For keypoints and descriptors of a single photo: `DASH(2048).detect_and_compute(photo)`.

Accuracy, speed and where other methods are better: [the project page](https://github.com/amirpourshafiee/dashcv#how-good-is-it).

## Where it runs

Python 3.10 to 3.14 on Linux (x86 and ARM) and Apple silicon Macs. Elsewhere pip compiles it, which needs a C++17 compiler. Without one, or on Windows (not
tested), set `DASHCV_NATIVE=0` before installing for the Python version, which is about 12 times slower.

[Source and issues](https://github.com/amirpourshafiee/dashcv). MIT license. Not related to Plotly's Dash.
