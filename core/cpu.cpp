// Compiled WITHOUT the AVX2 flags of the rest, and free of templates, so that it is safe to run on any processor.
#include "cpu.hpp"
#if defined(DASH_X64)
#include <cpuid.h>
namespace cpu {
namespace {
struct Bits { unsigned c1 = 0, b7 = 0, c7 = 0, a71 = 0, x = 0; };
Bits read() {
  Bits r; unsigned a, b, c, d;
  if (__get_cpuid(1, &a, &b, &c, &d)) r.c1 = c;
  if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) { r.b7 = b; r.c7 = c; if (a >= 1 && __get_cpuid_count(7, 1, &a, &b, &c, &d)) r.a71 = a; }
  if (r.c1 >> 27 & 1) { unsigned hi; __asm__ volatile("xgetbv" : "=a"(r.x), "=d"(hi) : "c"(0)); }  // which registers the system saves
  return r;
}
const Bits& bits() { static const Bits b = read(); return b; }
bool ymm() { return (bits().x & 6) == 6; }
bool zmm() { return (bits().x & 0xe6) == 0xe6; }
}  // namespace
bool avx2() { return ymm() && (bits().b7 >> 5 & 1); }
bool avx512() { return zmm() && (bits().b7 >> 16 & 1) && (bits().b7 >> 30 & 1) && (bits().b7 >> 31 & 1); }
bool avx512vnni() { return zmm() && (bits().c7 >> 11 & 1); }
bool avx512bitalg() { return zmm() && (bits().c7 >> 12 & 1); }
bool avxvnni() { return ymm() && (bits().a71 >> 4 & 1); }
// Everything -march=x86-64-v3 lets the compiler use: AVX2, FMA, F16C, MOVBE, POPCNT, BMI1, BMI2 (LZCNT comes with BMI1 on every such processor).
bool usable() { const unsigned c = bits().c1, b = bits().b7; return avx2() && (c >> 12 & 1) && (c >> 29 & 1) && (c >> 22 & 1) && (c >> 23 & 1) && (b >> 3 & 1) && (b >> 8 & 1); }
}  // namespace cpu
#else
namespace cpu { bool usable() { return true; } }
#endif
