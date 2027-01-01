// AVX2 + FMA instructions; on 64-bit ARM the same ones through neon.hpp.
#pragma once
#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(DASHSDK_SIMDE)
#include "neon.hpp"
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#else  // the general translation, to check neon.hpp against
#define SIMDE_ENABLE_NATIVE_ALIASES
#include "simde/x86/avx2.h"
#include "simde/x86/fma.h"
#endif

// The pixels at b[at] (left) and to the right of each (right). The two are neighbours in memory: one load of 8 bytes gets both.
#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(DASHSDK_SIMDE)
static inline void pairs(const float* b, __m256i at, __m256& left, __m256& right) {
  alignas(16) int32_t q[8]; vst1q_s32(q, at.a); vst1q_s32(q + 4, at.b);
  const float32x4_t s = vcombine_f32(vld1_f32(b + q[0]), vld1_f32(b + q[1])), t = vcombine_f32(vld1_f32(b + q[2]), vld1_f32(b + q[3])), u = vcombine_f32(vld1_f32(b + q[4]), vld1_f32(b + q[5])), v = vcombine_f32(vld1_f32(b + q[6]), vld1_f32(b + q[7]));
  left = {vuzp1q_f32(s, t), vuzp1q_f32(u, v)}; right = {vuzp2q_f32(s, t), vuzp2q_f32(u, v)};
}
#else
static inline void pairs(const float* b, __m256i at, __m256& left, __m256& right) {
  const __m256i o = _mm256_permute4x64_epi64(at, 0xD8);  // a0 a1 a4 a5 | a2 a3 a6 a7
  const __m256 lo = _mm256_castsi256_ps(_mm256_i32gather_epi64((const long long*)b, _mm256_castsi256_si128(o), 4)), hi = _mm256_castsi256_ps(_mm256_i32gather_epi64((const long long*)b, _mm256_extracti128_si256(o, 1), 4));
  left = _mm256_shuffle_ps(lo, hi, 0x88); right = _mm256_shuffle_ps(lo, hi, 0xDD);
}
#endif
// The four pixels around each place: the pairs there and one row (`stride` pixels) further.
static inline void corners(const float* b, __m256i at, int stride, __m256& p00, __m256& p01, __m256& p10, __m256& p11) { pairs(b, at, p00, p01); pairs(b + stride, at, p10, p11); }
