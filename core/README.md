# The DASH algorithm

Copied from `dashcv`, folder `native/` (now `engine/native/`), at commit `a16d1f2295ff8fd1a08fa0c169b53f1c34591318` (MIT, `LICENSE.dashcv`). Fixes to the algorithm belong in `engine/`
first; copy them here.

Changes made here, all for portability. With the same compiler flags the results are bit for bit the same.
The library is built with hidden internal functions, which changes rounding with GCC on ARM: about 1 keypoint in 1000 differs from `dashcv` there (`tests/test_binding.py::test_same_as_public_dashcv`).

- `parallel.cpp`: process number on Windows; 64-bit products, because `long` has 32 bits there.
- `match_i8.cpp`, `match_fast.cpp`: processor checks through `cpu.hpp` instead of `__builtin_cpu_supports`, which clang-cl cannot link.
- `match_fast.cpp`: the bit-count table is built by the compiler, so that no AVX2 code runs while the library loads.
- `dash.cpp`: photo bytes are read through `memcpy`, because the translated instruction assumed an aligned address on ARM.
- `cpu.hpp`, `cpu.cpp`: new.
- `match_fast.cpp`, `core.hpp`: `FastIndex`, a search among rows that are added over time. 
- `neon.hpp`: new. The library's own ARM instructions; the engine still uses SIMDe, so on ARM the two round differently.
- `dash.cpp`: the detector goes over each level once, row by row. Same results as the engine's, which works out one level after the other.

`src/accurate.cpp` is not a copy: it is the C++ version of `extend` in `engine/src/dashcv/grow.py`. A change there has to be made here too; `tests/test_accurate.py` fails until it is.

Left out: `bind.cpp`, which only the Python package in `engine/` uses.
