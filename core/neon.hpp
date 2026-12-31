// The Intel instructions that this code uses, for 64-bit ARM: a register of 256 bits is two of ARM's. Written out because compilers keep these two in registers,
// while the general translation layer used before (SIMDe) went through memory. tests/neon_test.cpp checks each of them.
#pragma once
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#define NEON static inline __attribute__((always_inline))
struct __m256 { float32x4_t a, b; };
struct __m256i { int32x4_t a, b; };
typedef float32x4_t __m128;
typedef int32x4_t __m128i;
enum { _CMP_LT_OQ = 17, _CMP_GE_OQ = 29, _CMP_GT_OQ = 30, _CMP_LE_OQ = 18 };
NEON __m256 _mm256_set1_ps(float x) { return {vdupq_n_f32(x), vdupq_n_f32(x)}; }
NEON __m256 _mm256_broadcast_ss(const float* p) { return _mm256_set1_ps(*p); }
NEON __m256 _mm256_setzero_ps() { return _mm256_set1_ps(0.f); }
NEON __m256 _mm256_setr_ps(float a, float b, float c, float d, float e, float f, float g, float h) { return {float32x4_t{a, b, c, d}, float32x4_t{e, f, g, h}}; }
NEON __m256 _mm256_loadu_ps(const float* p) { return {vld1q_f32(p), vld1q_f32(p + 4)}; }
NEON __m256 _mm256_load_ps(const float* p) { return _mm256_loadu_ps(p); }
NEON void _mm256_storeu_ps(float* p, __m256 x) { vst1q_f32(p, x.a); vst1q_f32(p + 4, x.b); }
NEON void _mm256_store_ps(float* p, __m256 x) { _mm256_storeu_ps(p, x); }
#define EACH2(name, f) NEON __m256 name(__m256 x, __m256 y) { return {f(x.a, y.a), f(x.b, y.b)}; }
EACH2(_mm256_add_ps, vaddq_f32) EACH2(_mm256_sub_ps, vsubq_f32) EACH2(_mm256_mul_ps, vmulq_f32) EACH2(_mm256_div_ps, vdivq_f32) EACH2(_mm256_min_ps, vminq_f32) EACH2(_mm256_max_ps, vmaxq_f32)
#undef EACH2
NEON __m256 _mm256_fmadd_ps(__m256 x, __m256 y, __m256 z) { return {vfmaq_f32(z.a, x.a, y.a), vfmaq_f32(z.b, x.b, y.b)}; }
NEON __m256 _mm256_fnmadd_ps(__m256 x, __m256 y, __m256 z) { return {vfmsq_f32(z.a, x.a, y.a), vfmsq_f32(z.b, x.b, y.b)}; }
NEON __m256 _mm256_fmsub_ps(__m256 x, __m256 y, __m256 z) { return {vfmaq_f32(vnegq_f32(z.a), x.a, y.a), vfmaq_f32(vnegq_f32(z.b), x.b, y.b)}; }
NEON __m256 _mm256_sqrt_ps(__m256 x) { return {vsqrtq_f32(x.a), vsqrtq_f32(x.b)}; }
NEON float32x4_t rsqrt1(float32x4_t x) { const float32x4_t e = vrsqrteq_f32(x); return vmulq_f32(e, vrsqrtsq_f32(vmulq_f32(x, e), e)); }
NEON __m256 _mm256_rsqrt_ps(__m256 x) { return {rsqrt1(x.a), rsqrt1(x.b)}; }  // ARM's estimate has 8 bits, Intel's 12; with this step it has about 16
NEON uint32x4_t u32(float32x4_t x) { return vreinterpretq_u32_f32(x); }
NEON float32x4_t f32(uint32x4_t x) { return vreinterpretq_f32_u32(x); }
NEON __m256 _mm256_and_ps(__m256 x, __m256 y) { return {f32(vandq_u32(u32(x.a), u32(y.a))), f32(vandq_u32(u32(x.b), u32(y.b)))}; }
NEON __m256 _mm256_or_ps(__m256 x, __m256 y) { return {f32(vorrq_u32(u32(x.a), u32(y.a))), f32(vorrq_u32(u32(x.b), u32(y.b)))}; }
NEON __m256 _mm256_andnot_ps(__m256 x, __m256 y) { return {f32(vbicq_u32(u32(y.a), u32(x.a))), f32(vbicq_u32(u32(y.b), u32(x.b)))}; }
template <int C> NEON __m256 compare(__m256 x, __m256 y) {
  static_assert(C == _CMP_LT_OQ || C == _CMP_LE_OQ || C == _CMP_GT_OQ || C == _CMP_GE_OQ, "not written yet");
  if (C == _CMP_LT_OQ) return {f32(vcltq_f32(x.a, y.a)), f32(vcltq_f32(x.b, y.b))};
  if (C == _CMP_LE_OQ) return {f32(vcleq_f32(x.a, y.a)), f32(vcleq_f32(x.b, y.b))};
  if (C == _CMP_GT_OQ) return {f32(vcgtq_f32(x.a, y.a)), f32(vcgtq_f32(x.b, y.b))};
  return {f32(vcgeq_f32(x.a, y.a)), f32(vcgeq_f32(x.b, y.b))};
}
#define _mm256_cmp_ps(x, y, c) compare<c>(x, y)
NEON uint32x4_t top(float32x4_t x) { return vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_f32(x), 31)); }  // all bits as the sign bit
NEON __m256 _mm256_blendv_ps(__m256 x, __m256 y, __m256 m) { return {vbslq_f32(top(m.a), y.a, x.a), vbslq_f32(top(m.b), y.b, x.b)}; }
NEON int _mm256_movemask_ps(__m256 x) { const int32x4_t s = {0, 1, 2, 3}, t = {4, 5, 6, 7}; return (int)vaddvq_u32(vorrq_u32(vshlq_u32(vshrq_n_u32(u32(x.a), 31), s), vshlq_u32(vshrq_n_u32(u32(x.b), 31), t))); }
NEON __m128 _mm256_castps256_ps128(__m256 x) { return x.a; }
NEON __m128 half2(__m256 x, int i) { return i ? x.b : x.a; }
#define _mm256_extractf128_ps(x, i) half2(x, i)
NEON __m128 _mm_add_ps(__m128 x, __m128 y) { return vaddq_f32(x, y); }

NEON __m256i _mm256_set1_epi32(int x) { return {vdupq_n_s32(x), vdupq_n_s32(x)}; }
NEON __m256i _mm256_setzero_si256() { return _mm256_set1_epi32(0); }
// memcpy, because the memory may hold numbers of any type; a pointer cast would let the compiler reorder these with other accesses.
NEON __m256i _mm256_loadu_si256(const __m256i* p) { __m256i x; std::memcpy(&x, (const void*)p, 32); return x; }
NEON void _mm256_storeu_si256(__m256i* p, __m256i x) { std::memcpy((void*)p, &x, 32); }
NEON void _mm256_store_si256(__m256i* p, __m256i x) { _mm256_storeu_si256(p, x); }
NEON void _mm_storeu_si128(__m128i* p, __m128i x) { std::memcpy((void*)p, &x, 16); }
NEON __m256i _mm256_add_epi32(__m256i x, __m256i y) { return {vaddq_s32(x.a, y.a), vaddq_s32(x.b, y.b)}; }
NEON __m256i _mm256_mullo_epi32(__m256i x, __m256i y) { return {vmulq_s32(x.a, y.a), vmulq_s32(x.b, y.b)}; }
NEON __m256i _mm256_min_epi32(__m256i x, __m256i y) { return {vminq_s32(x.a, y.a), vminq_s32(x.b, y.b)}; }
NEON __m256i _mm256_max_epi32(__m256i x, __m256i y) { return {vmaxq_s32(x.a, y.a), vmaxq_s32(x.b, y.b)}; }
NEON __m256 _mm256_cvtepi32_ps(__m256i x) { return {vcvtq_f32_s32(x.a), vcvtq_f32_s32(x.b)}; }
NEON __m256i _mm256_cvttps_epi32(__m256 x) { return {vcvtq_s32_f32(x.a), vcvtq_s32_f32(x.b)}; }  // numbers beyond 2^31 come out differently from Intel's
NEON __m256i _mm256_cvtps_epi32(__m256 x) { return {vcvtnq_s32_f32(x.a), vcvtnq_s32_f32(x.b)}; }
NEON __m256i _mm256_castps_si256(__m256 x) { return {vreinterpretq_s32_f32(x.a), vreinterpretq_s32_f32(x.b)}; }
NEON __m128i _mm256_castsi256_si128(__m256i x) { return x.a; }
NEON __m128i half2(__m256i x, int i) { return i ? x.b : x.a; }
#define _mm256_extracti128_si256(x, i) half2(x, i)
NEON __m128i _mm_packs_epi32(__m128i x, __m128i y) { return vreinterpretq_s32_s16(vcombine_s16(vqmovn_s32(x), vqmovn_s32(y))); }
NEON __m128i _mm_cvtsi64_si128(int64_t x) { return vreinterpretq_s32_s64(vsetq_lane_s64(x, vdupq_n_s64(0), 0)); }
NEON __m256i _mm256_cvtepu8_epi32(__m128i x) { const uint16x8_t w = vmovl_u8(vget_low_u8(vreinterpretq_u8_s32(x))); return {vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w))), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(w)))}; }
NEON int _mm256_testz_si256(__m256i x, __m256i y) { return vmaxvq_u32(vreinterpretq_u32_s32(vorrq_s32(vandq_s32(x.a, y.a), vandq_s32(x.b, y.b)))) == 0; }
NEON uint8x16_t top8(int32x4_t x) { return vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_s32(x), 7)); }
NEON int32x4_t pick(int32x4_t x, int32x4_t y, int32x4_t m) { return vreinterpretq_s32_u8(vbslq_u8(top8(m), vreinterpretq_u8_s32(y), vreinterpretq_u8_s32(x))); }
NEON __m256i _mm256_blendv_epi8(__m256i x, __m256i y, __m256i m) { return {pick(x.a, y.a, m.a), pick(x.b, y.b, m.b)}; }
NEON uint32_t signs8(int32x4_t x) { const int8x16_t s = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7}; const uint8x16_t b = vshlq_u8(vshrq_n_u8(vreinterpretq_u8_s32(x), 7), s); return vaddv_u8(vget_low_u8(b)) | (uint32_t)vaddv_u8(vget_high_u8(b)) << 8; }
NEON int _mm256_movemask_epi8(__m256i x) { return (int)(signs8(x.a) | signs8(x.b) << 16); }
#undef NEON
