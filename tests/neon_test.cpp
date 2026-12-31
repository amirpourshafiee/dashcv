// core/neon.hpp against plain C++, on random numbers: every instruction that the core uses. Builds on 64-bit ARM; elsewhere it checks the test itself against Intel's.
#include "simd.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
static int bad = 0;
static void check(const char* what, bool ok) { if (!ok && bad++ < 20) std::printf("FAILED %s\n", what); }
static uint32_t bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static bool near(float x, float y, float rel) { return std::fabs(x - y) <= rel * std::fabs(y) + 1e-30f; }
int main() {
  std::mt19937 g(1); std::uniform_real_distribution<float> u(-900, 900);
  for (int t = 0; t < 20000; t++) {
    float a[8], b[8], c[8], o[8]; int32_t i[8], j[8], q[8]; uint8_t x8[32], y8[32], m8[32], o8[32];
    for (int k = 0; k < 8; k++) { a[k] = u(g); b[k] = u(g); c[k] = u(g); i[k] = (int32_t)g(); j[k] = (int32_t)g(); }
    if (t % 3 == 0) b[t % 8] = a[t % 8];
    if (t % 7 == 0) a[t % 8] = std::round(a[t % 8]) + .5f;  // halves go to the even neighbour
    const __m256 A = _mm256_loadu_ps(a), B = _mm256_loadu_ps(b), C = _mm256_loadu_ps(c); const __m256i I = _mm256_loadu_si256((const __m256i*)i), J = _mm256_loadu_si256((const __m256i*)j);
    std::memcpy(x8, i, 32); std::memcpy(y8, j, 32); std::memcpy(m8, c, 32);
#define FLOATS(name, value, want) { _mm256_storeu_ps(o, value); for (int k = 0; k < 8; k++) check(name, bits(o[k]) == bits(want)); }
#define CLOSE(name, value, want, rel) { _mm256_storeu_ps(o, value); for (int k = 0; k < 8; k++) check(name, near(o[k], want, rel)); }
#define MASKS(name, value, want) { _mm256_storeu_ps(o, value); for (int k = 0; k < 8; k++) check(name, bits(o[k]) == ((want) ? ~0u : 0u)); }
#define WHOLE(name, value, want) { _mm256_storeu_si256((__m256i*)q, value); for (int k = 0; k < 8; k++) check(name, q[k] == (int32_t)(want)); }
    FLOATS("add", _mm256_add_ps(A, B), a[k] + b[k]) FLOATS("sub", _mm256_sub_ps(A, B), a[k] - b[k]) FLOATS("mul", _mm256_mul_ps(A, B), a[k] * b[k]) FLOATS("div", _mm256_div_ps(A, B), a[k] / b[k])
    FLOATS("min", _mm256_min_ps(A, B), std::fmin(a[k], b[k])) FLOATS("max", _mm256_max_ps(A, B), std::fmax(a[k], b[k])) FLOATS("sqrt", _mm256_sqrt_ps(_mm256_and_ps(A, _mm256_cmp_ps(A, _mm256_setzero_ps(), _CMP_GT_OQ))), std::sqrt(a[k] > 0 ? a[k] : 0.f))
    FLOATS("fmadd", _mm256_fmadd_ps(A, B, C), std::fma(a[k], b[k], c[k])) FLOATS("fnmadd", _mm256_fnmadd_ps(A, B, C), std::fma(-a[k], b[k], c[k])) FLOATS("fmsub", _mm256_fmsub_ps(A, B, C), std::fma(a[k], b[k], -c[k]))
    CLOSE("rsqrt", _mm256_rsqrt_ps(_mm256_mul_ps(A, A)), 1 / std::fabs(a[k]), 4e-4f)  // 1.5 * 2^-12, what Intel promises
    FLOATS("set1", _mm256_set1_ps(a[0]), a[0]) FLOATS("broadcast", _mm256_broadcast_ss(a + 1), a[1]) FLOATS("setr", _mm256_setr_ps(a[7], a[6], a[5], a[4], a[3], a[2], a[1], a[0]), a[7 - k])
    MASKS("less", _mm256_cmp_ps(A, B, _CMP_LT_OQ), a[k] < b[k]) MASKS("at most", _mm256_cmp_ps(A, B, _CMP_LE_OQ), a[k] <= b[k]) MASKS("greater", _mm256_cmp_ps(A, B, _CMP_GT_OQ), a[k] > b[k]) MASKS("at least", _mm256_cmp_ps(A, B, _CMP_GE_OQ), a[k] >= b[k])
    { _mm256_storeu_ps(o, _mm256_and_ps(A, B)); for (int k = 0; k < 8; k++) check("and", bits(o[k]) == (bits(a[k]) & bits(b[k]))); }
    { _mm256_storeu_ps(o, _mm256_or_ps(A, B)); for (int k = 0; k < 8; k++) check("or", bits(o[k]) == (bits(a[k]) | bits(b[k]))); }
    { _mm256_storeu_ps(o, _mm256_andnot_ps(A, B)); for (int k = 0; k < 8; k++) check("andnot", bits(o[k]) == (~bits(a[k]) & bits(b[k]))); }
    FLOATS("blend by sign", _mm256_blendv_ps(A, B, C), std::signbit(c[k]) ? b[k] : a[k])
    { int want = 0; for (int k = 0; k < 8; k++) want |= std::signbit(a[k]) << k; check("signs", _mm256_movemask_ps(A) == want); }
    { uint32_t want = 0; for (int k = 0; k < 32; k++) want |= (uint32_t)(x8[k] >> 7) << k; check("signs of bytes", (uint32_t)_mm256_movemask_epi8(I) == want); }
    WHOLE("add whole", _mm256_add_epi32(I, J), (uint32_t)i[k] + (uint32_t)j[k]) WHOLE("times whole", _mm256_mullo_epi32(I, J), (uint32_t)i[k] * (uint32_t)j[k]) WHOLE("min whole", _mm256_min_epi32(I, J), i[k] < j[k] ? i[k] : j[k]) WHOLE("max whole", _mm256_max_epi32(I, J), i[k] > j[k] ? i[k] : j[k])
    WHOLE("cut", _mm256_cvttps_epi32(A), a[k]) WHOLE("round", _mm256_cvtps_epi32(A), std::nearbyint(a[k])) FLOATS("to float", _mm256_cvtepi32_ps(I), (float)i[k]) WHOLE("bytes", _mm256_cvtepu8_epi32(_mm256_castsi256_si128(I)), x8[k])
    { _mm256_storeu_si256((__m256i*)o8, _mm256_blendv_epi8(I, J, _mm256_castps_si256(C))); for (int k = 0; k < 32; k++) check("blend bytes", o8[k] == (m8[k] >> 7 ? y8[k] : x8[k])); }
    { const int e = t % 9; float s[8], r[8]; for (int k = 0; k < 8; k++) { s[k] = k == e ? -1.f : 1.f; r[k] = k == t / 9 % 8 ? -1.f : 1.f; } const __m256 z = _mm256_setzero_ps(); check("nothing in common", _mm256_testz_si256(_mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(s), z, _CMP_LT_OQ)), _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(r), z, _CMP_LT_OQ))) == (e != t / 9 % 8)); }
    { int16_t w[8]; for (int k = 0; k < 8; k++) i[k] >>= t % 24; const __m256i S = _mm256_loadu_si256((const __m256i*)i); _mm_storeu_si128((__m128i*)w, _mm_packs_epi32(_mm256_castsi256_si128(S), _mm256_extracti128_si256(S, 1))); for (int k = 0; k < 8; k++) check("pack", w[k] == (i[k] > 32767 ? 32767 : i[k] < -32768 ? -32768 : i[k])); }
    { float im[400]; for (int k = 0; k < 400; k++) im[k] = a[k % 8] * (float)k; for (int k = 0; k < 8; k++) q[k] = (int)((uint32_t)j[k] % 300); int at[8]; std::memcpy(at, q, 32); __m256 w[4]; corners(im, _mm256_loadu_si256((const __m256i*)at), 40, w[0], w[1], w[2], w[3]); for (int e = 0; e < 4; e++) FLOATS("corners", w[e], im[at[k] + e % 2 + 40 * (e / 2)]) }
  }
  std::printf(bad ? "%d failures\n" : "all instructions agree\n", bad); return bad != 0;
}
