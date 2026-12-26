# Third-party components, data and weights

The MIT license in `LICENSE` covers the code in this repository. It does not change the terms of anything below.

| component | how it is used here | license |
|---|---|---|
| [AdaLAM](https://github.com/cavalli1234/AdaLAM) (Cavalli et al.) | match filter, written from the paper and [kornia](https://github.com/kornia/kornia)'s version (`src/dashcv/adalam.py`, `native/core.cpp`) | kornia's version: Apache-2.0 (text in `native/LICENSES.txt`) |
| [pybind11](https://github.com/pybind/pybind11) | connects the C++ core to Python; compiled into it | BSD-3-Clause (text in `native/LICENSES.txt`) |
| [SIMDe](https://github.com/simd-everywhere/simde) | translates the AVX2 code for ARM; downloaded by `scripts/build_native.sh` on ARM only, and compiled into the ARM builds | MIT (text in `native/LICENSES.txt`) |
| NumPy | library | BSD-3-Clause |

`src/dashcv/model.npz` holds a linear projection fitted to DASH descriptors of 2,578 COCO (Common Objects in Context) val2017 photos. No image is included. The photos carry the Flickr licenses of their uploaders, which differ.

`benchmark/eth3d_errors.json` holds pose errors measured on ETH3D photos (CC BY-NC-SA 4.0). No image is included.
