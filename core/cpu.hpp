// What this processor and its operating system support. Replaces __builtin_cpu_supports, which needs a runtime library that clang-cl does not link.
#pragma once
#if defined(__x86_64__) || defined(_M_X64)
#define DASH_X64 1
#endif
namespace cpu {
// True when the code compiled into this library can run here at all: AVX2 and FMA on x86-64, always on ARM.
bool usable();
#if defined(DASH_X64)
bool avx2();
bool avx512();  // F, BW and VL
bool avx512vnni();
bool avx512bitalg();
bool avxvnni();
#endif
}  // namespace cpu
