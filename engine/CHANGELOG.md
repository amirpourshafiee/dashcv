# Changes to the engine

## 0.3.0

- **`views=True` is removed,** because a patent may cover viewpoint correction, together with everything only it needed. All other results are the same.

## 0.2.0

- Split from the public dashcv, which keeps the plain engine. No change to any result.
- Builds on a Mac whose command line tools have lost their C++ headers, with the copy in Apple's SDK.

- `fast=True` in `DashPairMatcher`, `DASH` and `match`: 15 to 30% less time per pair on a CPU, and 30 to 45% less on processors without 8-bit dot products, for up to 1% fewer matches. Off by default. Without it nothing changes.

## 0.1.0

First release: the DASH feature and `DashPairMatcher`, in C++ with a Python fallback, and on NVIDIA and Apple GPUs through PyTorch.
