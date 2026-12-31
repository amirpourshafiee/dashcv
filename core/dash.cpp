#include "dash.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include "chip.hpp"
#include "core.hpp"
#include "parallel.hpp"
#include "simd.hpp"
namespace dash {
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

// Eight bytes from any address. _mm_loadl_epi64 becomes an aligned 8-byte read on ARM, which such an address is not allowed to be.
static inline __m128i eight(const uint8_t* p) { int64_t v; std::memcpy(&v, p, 8); return _mm_cvtsi64_si128(v); }

// The few numbers that every pixel is multiplied with are worked out in double precision. In single precision their last digit depended on how -ffast-math arranged the
// code around them, so two builds of the same source gave slightly different levels.
float Extractor::level_sigma(int o, int i) const { return (float)(prm.sigma0 * std::pow(2., (double)(i + (o ? prm.extra : 0)) / prm.intervals)); }
static float between(float s0, float s1) { return (float)std::sqrt((double)s1 * s1 - (double)s0 * s0); }  // blur that takes a picture from s0 to s1
static float fourth(float s) { const double q = (double)s * s; return (float)(q * q); }

// The detector's first half goes over a level once, row by row: blur, response, and the search for peaks two rows behind, while the rows are still in the
// nearest cache. Same numbers, in the same order of operations, as one pass for each. engine/native/dash.cpp has the plain version.
struct Half { int r; float k[13]; };  // half a Gaussian, cut at 3 sigma
static Half half(float sigma) {
  Half h; h.r = std::min(12, std::max(1, (int)std::ceil(3.f * sigma))); double k[13], sum = 0;
  for (int i = 0; i <= h.r; i++) { k[i] = std::exp(-0.5 * i * i / ((double)sigma * sigma)); sum += i ? 2 * k[i] : k[i]; }
  for (int i = 0; i <= h.r; i++) h.k[i] = (float)(k[i] / sum);
  return h;
}
// o[x] = k0 c[x] + sum of ki (a_i[x] + b_i[x]), 32 pixels at a time. R is fixed so that the compiler can unroll the taps.
template <int R> static void taps(const float* const* a, const float* const* b, const float* c, const float* k, float* o, int w) {
  __m256 K[R + 1]; for (int i = 0; i <= R; i++) K[i] = _mm256_set1_ps(k[i]);
  int x = 0;
  for (; x + 32 <= w; x += 32) {
    __m256 v0 = _mm256_mul_ps(K[0], _mm256_loadu_ps(c + x)), v1 = _mm256_mul_ps(K[0], _mm256_loadu_ps(c + x + 8)), v2 = _mm256_mul_ps(K[0], _mm256_loadu_ps(c + x + 16)), v3 = _mm256_mul_ps(K[0], _mm256_loadu_ps(c + x + 24));
    for (int i = 1; i <= R; i++) { const float *p = a[i] + x, *q = b[i] + x;
      v0 = _mm256_fmadd_ps(K[i], _mm256_add_ps(_mm256_loadu_ps(p), _mm256_loadu_ps(q)), v0); v1 = _mm256_fmadd_ps(K[i], _mm256_add_ps(_mm256_loadu_ps(p + 8), _mm256_loadu_ps(q + 8)), v1);
      v2 = _mm256_fmadd_ps(K[i], _mm256_add_ps(_mm256_loadu_ps(p + 16), _mm256_loadu_ps(q + 16)), v2); v3 = _mm256_fmadd_ps(K[i], _mm256_add_ps(_mm256_loadu_ps(p + 24), _mm256_loadu_ps(q + 24)), v3); }
    _mm256_storeu_ps(o + x, v0); _mm256_storeu_ps(o + x + 8, v1); _mm256_storeu_ps(o + x + 16, v2); _mm256_storeu_ps(o + x + 24, v3);
  }
  for (; x < w; x += 8) { __m256 v = _mm256_mul_ps(K[0], _mm256_loadu_ps(c + x)); for (int i = 1; i <= R; i++) v = _mm256_fmadd_ps(K[i], _mm256_add_ps(_mm256_loadu_ps(a[i] + x), _mm256_loadu_ps(b[i] + x)), v); _mm256_storeu_ps(o + x, v); }
}
using Taps = void (*)(const float* const*, const float* const*, const float*, const float*, float*, int);
static const Taps TAPS[13] = {nullptr, taps<1>, taps<2>, taps<3>, taps<4>, taps<5>, taps<6>, taps<7>, taps<8>, taps<9>, taps<10>, taps<11>, taps<12>};
// One row, down into the padded line L, then along it. L has 16 numbers of room before and 32 after its w.
static inline void blur_row(const Level& s, const Half& g, int y, float* L, float* o) {
  const float *a[13], *b[13]; const int w = s.w, r = g.r;
  for (int i = 1; i <= r; i++) { a[i] = s.row(clampi(y - i, 0, s.h - 1)); b[i] = s.row(clampi(y + i, 0, s.h - 1)); }
  TAPS[r](a, b, s.row(y), g.k, L, w);
  for (int i = 1; i <= r; i++) { L[-i] = L[0]; L[w - 1 + i] = L[w - 1]; a[i] = L - i; b[i] = L + i; }
  TAPS[r](a, b, L, g.k, o, w);
}
static inline void hessian_row(const Level& s, int y, float n4, float* o) {
  if (y == 0 || y == s.h - 1) { std::memset(o, 0, sizeof(float) * s.w); return; }
  const __m256 n = _mm256_set1_ps(n4), two = _mm256_set1_ps(2.f), q = _mm256_set1_ps(.25f); const float *a = s.row(y - 1), *b = s.row(y), *c = s.row(y + 1);
  for (int x = 1; x < s.w - 1; x += 8) {
    __m256 m = _mm256_mul_ps(two, _mm256_loadu_ps(b + x));
    __m256 xx = _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(b + x - 1), _mm256_loadu_ps(b + x + 1)), m);
    __m256 yy = _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(a + x), _mm256_loadu_ps(c + x)), m);
    __m256 xy = _mm256_mul_ps(q, _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(a + x - 1), _mm256_loadu_ps(c + x + 1)), _mm256_add_ps(_mm256_loadu_ps(a + x + 1), _mm256_loadu_ps(c + x - 1))));
    _mm256_storeu_ps(o + x, _mm256_mul_ps(n, _mm256_fnmadd_ps(xy, xy, _mm256_mul_ps(xx, yy))));
  }
  o[0] = 0; o[s.w - 1] = 0;
}
// Halved, so that an isotropic blob scores the same as sqrt(det Hessian).
static inline void laplacian_row(const Level& s, int y, float s2, float* o) {
  if (y == 0 || y == s.h - 1) { std::memset(o, 0, sizeof(float) * s.w); return; }
  const __m256 a4 = _mm256_set1_ps(.5f * s2 * 2.f / 3.f), a1 = _mm256_set1_ps(.5f * s2 / 6.f), a20 = _mm256_set1_ps(.5f * s2 * 10.f / 3.f); const float *a = s.row(y - 1), *b = s.row(y), *c = s.row(y + 1);
  for (int x = 1; x < s.w - 1; x += 8) {
    __m256 e = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(b + x - 1), _mm256_loadu_ps(b + x + 1)), _mm256_add_ps(_mm256_loadu_ps(a + x), _mm256_loadu_ps(c + x)));
    __m256 q = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(a + x - 1), _mm256_loadu_ps(a + x + 1)), _mm256_add_ps(_mm256_loadu_ps(c + x - 1), _mm256_loadu_ps(c + x + 1)));
    _mm256_storeu_ps(o + x, _mm256_fnmadd_ps(a20, _mm256_loadu_ps(b + x), _mm256_fmadd_ps(a4, e, _mm256_mul_ps(a1, q))));
  }
  o[0] = 0; o[s.w - 1] = 0;
}
// Places in row y that pass the threshold and beat their eight neighbours, as (y << 16 | x). No photo is wider than 32768.
static inline void peaks_row(const Level& d, int y, float thr, bool low, std::vector<uint32_t>& out) {
  const int W = d.w, st = d.stride, B = 4; const float* r = d.row(y); const __m256 vt = _mm256_set1_ps(thr), vnt = _mm256_set1_ps(-thr);
  for (int x0 = B; x0 < W - B; x0 += 8) {
    const __m256 v = _mm256_loadu_ps(r + x0); __m256 hi = _mm256_cmp_ps(v, vt, _CMP_GT_OQ), lo = low ? _mm256_cmp_ps(v, vnt, _CMP_LT_OQ) : _mm256_setzero_ps();
    if (_mm256_testz_si256(_mm256_castps_si256(_mm256_or_ps(hi, lo)), _mm256_set1_epi32(-1))) continue;
    for (const float* p : {r + x0 - 1, r + x0 + 1, r + x0 - st, r + x0 + st}) { const __m256 n = _mm256_loadu_ps(p); hi = _mm256_and_ps(hi, _mm256_cmp_ps(v, n, _CMP_GT_OQ)); lo = _mm256_and_ps(lo, _mm256_cmp_ps(v, n, _CMP_LT_OQ)); }
    if (_mm256_testz_si256(_mm256_castps_si256(_mm256_or_ps(hi, lo)), _mm256_set1_epi32(-1))) continue;
    for (const float* p : {r + x0 - st - 1, r + x0 - st + 1, r + x0 + st - 1, r + x0 + st + 1}) { const __m256 n = _mm256_loadu_ps(p); hi = _mm256_and_ps(hi, _mm256_cmp_ps(v, n, _CMP_GT_OQ)); lo = _mm256_and_ps(lo, _mm256_cmp_ps(v, n, _CMP_LT_OQ)); }
    int mask = _mm256_movemask_ps(_mm256_or_ps(hi, lo));
    while (mask) { const int x = x0 + __builtin_ctz(mask); mask &= mask - 1; if (x < W - B) out.push_back((uint32_t)y << 16 | (uint32_t)x); }
  }
}
struct Search { Level* det; bool lap; float norm, thr; bool low, peaks; std::vector<uint32_t>* found; };  // what to do with a level besides blurring it
// d = s blurred by sigma (s null: d is there already), and if asked for its response and the places of its peaks.
static void level_pass(const Level* s, Level& d, float sigma, const Search* f, int threads) {
  if (s) d.resize(s->w, s->h);
  const int w = d.w, h = d.h, B = 4; const Half g = s ? half(sigma) : Half(); if (f) { f->det->resize(w, h); f->found->clear(); }
  std::vector<std::vector<uint32_t>> part(threads); std::vector<uint8_t> has(f ? h : 0), seen(f ? h : 0);
  auto respond = [&](int y) { (f->lap ? laplacian_row : hessian_row)(d, y, f->norm, f->det->row(y)); has[y] = 1; };
  auto search = [&](int y, std::vector<uint32_t>& out) { if (f->peaks && y >= B && y < h - B) peaks_row(*f->det, y, f->thr, f->low, out); seen[y] = 1; };
  parallel_for(h, threads, [&](int y0, int y1, int t) {
    std::vector<float> line(s ? w + 48 : 0); float* L = line.data() + 16;
    for (int y = y0; y < y1; y++) { if (s) blur_row(*s, g, y, L, d.row(y));
      if (f && y - 2 >= y0) respond(y - 1);         // its three rows are this thread's own
      if (f && y - 4 >= y0) search(y - 2, part[t]); }
  });
  if (!f) return;
  for (int y = 0; y < h; y++) if (!has[y]) respond(y);  // rows where two threads meet
  std::vector<uint32_t>& all = *f->found; for (int y = 0; y < h; y++) if (!seen[y]) search(y, all);
  for (auto& p : part) all.insert(all.end(), p.begin(), p.end());
  std::sort(all.begin(), all.end());
}

void Extractor::build_pyramid(const uint8_t* img, int w, int h, int stride) { begin_pyramid(img, w, h, stride); for (int o = 0; o < (int)pyr_.size(); o++) build_octave(o, false); }

void Extractor::begin_pyramid(const uint8_t* img, int w, int h, int stride) {
  w_ = w; h_ = h;
  int noct = 1; while (noct < 8 && std::min(w, h) >> noct >= 16) noct++;
  if (prm.upsample) noct++;
  pyr_.resize(noct);
  for (int o = 0; o < noct; o++) pyr_[o].resize(octave_levels(o) + 2);
  Level& base = raw_; base.resize(w, h);
  const __m256 sc = _mm256_set1_ps(1.f / 255.f);
  parallel_for(h, prm.threads, [&](int y0, int y1, int) { for (int y = y0; y < y1; y++) {
    const uint8_t* s = img + (size_t)y * stride; float* d = base.row(y); int x = 0;
    for (; x + 8 <= w; x += 8) _mm256_storeu_ps(d + x, _mm256_mul_ps(sc, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(eight(s + x)))));
    for (; x < w; x++) d[x] = s[x] / 255.f;
  } });
  Level& up = up_;
  if (prm.upsample) { // linear 2x; even samples coincide with input pixels
    up.resize(2 * w, 2 * h);
    for (int y = 0; y < h; y++) { const float* a = base.row(y); float* o = up.row(2 * y); for (int x = 0; x < w - 1; x++) { o[2 * x] = a[x]; o[2 * x + 1] = .5f * (a[x] + a[x + 1]); } o[2 * w - 2] = o[2 * w - 1] = a[w - 1]; }
    for (int y = 0; y < h; y++) { const float *a = up.row(2 * y), *b = up.row(std::min(2 * y + 2, 2 * h - 2)); float* o = up.row(2 * y + 1); for (int x = 0; x < 2 * w; x++) o[x] = .5f * (a[x] + b[x]); }
  }
}

// Levels of one octave, with the detector's responses and the places of possible peaks if asked for. Octaves are built in order.
void Extractor::build_octave(int o, bool search) {
  const int S = octave_levels(o), n = (int)pyr_[o].size(); const bool lap = prm.detector == 1; Level& first = pyr_[o][0];
  if (o) {
    const Level& s = pyr_[o - 1][octave_levels(o - 1)]; first.resize((s.w + 1) / 2, (s.h + 1) / 2);
    parallel_for(first.h, prm.threads, [&](int y0, int y1, int) { for (int y = y0; y < y1; y++) { const float* a = s.row(2 * y); float* b = first.row(y); for (int x = 0; x < first.w; x++) b[x] = a[2 * x]; } });
  }
  if (search) { det_.resize(std::max(det_.size(), (size_t)n)); spots_.resize(std::max(spots_.size(), (size_t)n)); }
  for (int i = 0; i < n; i++) {
    const float s1 = level_sigma(o, i), by = i ? between(level_sigma(o, i - 1), s1) : o ? 0.f : std::sqrt(std::max(0.01f, prm.sigma0 * prm.sigma0 - (prm.upsample ? 1.f : .25f)));  // the camera's own blur: 0.5, or 1 in doubled photos
    const Search f{search ? &det_[i] : nullptr, lap, lap ? s1 * s1 : fourth(s1), lap ? prm.threshold : prm.threshold * prm.threshold, lap || prm.saddles, i >= 1 && i <= S, search ? &spots_[i] : nullptr};
    level_pass(i ? &pyr_[o][i - 1] : o ? nullptr : prm.upsample ? &up_ : &raw_, pyr_[o][i], by, search ? &f : nullptr, prm.threads);
  }
}

void Extractor::start_detect(const uint8_t* img, int w, int h, int stride) { if (chip && chip::Stages::can(prm, w, h)) { chip->start(img, w, h, stride, prm); begun_ = img; } }
void Extractor::start_describe(const std::vector<KeyPoint>& k, int slot) { if (chip && on_chip_) chip->start_describe(k, slot); }
void Extractor::finish_describe(const std::vector<KeyPoint>& k, int8_t* out, int slot) { if (chip && on_chip_) chip->described(out, slot); else if (!k.empty()) describe_i8(k, out); }

std::vector<KeyPoint> Extractor::detect(const uint8_t* img, int w, int h, int stride) {
  timing = Timing(); auto t0 = clk::now();
  if (begun_ != img) start_detect(img, w, h, stride);
  on_chip_ = begun_ == img; begun_ = nullptr; std::vector<KeyPoint> kps;
  if (on_chip_) { w_ = w; h_ = h; kps = chip->points(); } else {
  begin_pyramid(img, w, h, stride);
  const bool lap = prm.detector == 1; const float thr = lap ? prm.threshold : prm.threshold * prm.threshold, er = prm.edge_ratio;
  const float eblob = (er + 1) * (er + 1) / er, esad = (er - 1) * (er - 1) / er;
  for (size_t o = 0; o < pyr_.size(); o++) {
    const int S = octave_levels((int)o);
    build_octave((int)o, true);
    const int W = det_[0].w, H = det_[0].h, st = det_[0].stride, B = 4; const float step = (float)(1 << o) * (prm.upsample ? .5f : 1.f);
    if (W < 2 * B + 2 || H < 2 * B + 2) continue;  // nothing to find, but descriptors read it
    for (int l = 1; l <= S; l++) {
      std::vector<std::vector<KeyPoint>> part(prm.threads);
      const std::vector<uint32_t>& spots = spots_[l];
      parallel_for((int)spots.size(), prm.threads, [&](int a, int b, int th) { auto& out = part[th]; for (int s = a; s < b; s++) {
            const int y = (int)(spots[s] >> 16), x = (int)(spots[s] & 0xffff); const float* r = det_[l].row(y);
            const float val = r[x], sg = val > 0 ? 1.f : -1.f; bool ok = true;
            for (int dl = -1; dl <= 1 && ok; dl += 2) {  // its own level was looked at already
              const float* c = det_[l + dl].row(y) + x; ok = sg * c[0] < sg * val;
              for (int dy = -1; dy <= 1 && ok; dy++) for (int dx = -1; dx <= 1; dx++) if (sg * c[dy * st + dx] >= sg * val) { ok = false; break; }
            }
            if (!ok) continue;
            // 3D quadratic refinement
            int cx = x, cy = y, cl = l; float dx = 0, dy = 0, ds = 0, resp = 0; bool good = false;
            for (int it = 0; it < 4; it++) {
              const float *m = det_[cl].row(cy) + cx, *d = det_[cl - 1].row(cy) + cx, *u = det_[cl + 1].row(cy) + cx;
              float n[3][3][3]; // [scale][y][x], positive at the peak
              { const float* pl[3] = {d, m, u}; for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) for (int e = 0; e < 3; e++) n[a][b][e] = sg * pl[a][(b - 1) * st + e - 1]; }
              const float pk = n[1][1][1]; if (pk <= 0) break;
              const float m0 = n[1][1][1];
              float gx = .5f * (n[1][1][2] - n[1][1][0]), gy = .5f * (n[1][2][1] - n[1][0][1]), gs = .5f * (n[2][1][1] - n[0][1][1]);
              float xx = n[1][1][2] + n[1][1][0] - 2 * m0, yy = n[1][2][1] + n[1][0][1] - 2 * m0, ss = n[2][1][1] + n[0][1][1] - 2 * m0;
              float xy = .25f * (n[1][2][2] + n[1][0][0] - n[1][2][0] - n[1][0][2]);
              float xs = .25f * (n[2][1][2] + n[0][1][0] - n[2][1][0] - n[0][1][2]), ys = .25f * (n[2][2][1] + n[0][0][1] - n[2][0][1] - n[0][2][1]);
              double c00 = (double)yy * ss - (double)ys * ys, c01 = (double)xs * ys - (double)xy * ss, c02 = (double)xy * ys - (double)xs * yy;
              double D = xx * c00 + xy * c01 + xs * c02; if (std::fabs(D) < 1e-30) break;
              double c11 = (double)xx * ss - (double)xs * xs, c12 = (double)xy * xs - (double)xx * ys, c22 = (double)xx * yy - (double)xy * xy;
              dx = (float)(-(c00 * gx + c01 * gy + c02 * gs) / D); dy = (float)(-(c01 * gx + c11 * gy + c12 * gs) / D); ds = (float)(-(c02 * gx + c12 * gy + c22 * gs) / D);
              if (std::fabs(dx) <= .6f && std::fabs(dy) <= .6f && std::fabs(ds) <= .6f) { float t = m0 + .5f * (gx * dx + gy * dy + gs * ds); resp = sg * t; good = true; break; }
              if (!(std::fabs(dx) < 4 && std::fabs(dy) < 4 && std::fabs(ds) < 4)) break;
              cx += dx > .6f ? 1 : dx < -.6f ? -1 : 0; cy += dy > .6f ? 1 : dy < -.6f ? -1 : 0; cl += ds > .6f ? 1 : ds < -.6f ? -1 : 0;
              if (cl < 1 || cl > S || cx < B || cy < B || cx >= W - B || cy >= H - B) break;
            }
            if (!good || sg * resp <= thr) continue;
            const Level& L = pyr_[o][cl]; const float* p = L.row(cy) + cx; const int ls = L.stride;
            float lxx = p[1] + p[-1] - 2 * p[0], lyy = p[ls] + p[-ls] - 2 * p[0], lxy = .25f * (p[ls + 1] + p[-ls - 1] - p[ls - 1] - p[-ls + 1]);
            float tr = lxx + lyy, de = lxx * lyy - lxy * lxy;
            const bool blob = lap || sg > 0;
            if ((blob ? de <= 0 : de >= 0) || tr * tr > (blob ? eblob : esad) * std::fabs(de)) continue;
            KeyPoint k; k.x = (cx + dx) * step; k.y = (cy + dy) * step;
            k.sigma = level_sigma((int)o, 0) * std::pow(2.f, (cl + ds) / prm.intervals) * step; k.angle = 0;
            k.kind = !blob ? SADDLE : tr > 0 ? DARK : BRIGHT;
            k.response = (lap ? std::fabs(resp) : std::sqrt(std::fabs(resp))) * (blob ? 1.f : prm.saddle_weight) * std::pow(k.sigma, prm.scale_power);
            out.push_back(k);
      } });
      for (auto& p : part) kps.insert(kps.end(), p.begin(), p.end());
    }
  }
  }
  // Selection. Key = response / (1 + rank in cell)^balance.
  if (prm.max_keypoints > 0 && (int)kps.size() > prm.max_keypoints) {
    std::vector<int> id(kps.size()); std::iota(id.begin(), id.end(), 0);
    auto by = [&](int a, int b) { return kps[a].response != kps[b].response ? kps[a].response > kps[b].response : a < b; };
    std::vector<float> key(kps.size());
    if (prm.balance > 0) {
      std::sort(id.begin(), id.end(), by);
      int gw = w / prm.cell + 1, gh = h / prm.cell + 1; std::vector<int> cnt(gw * gh, 0);
      for (int i : id) { int c = clampi((int)kps[i].y / prm.cell, 0, gh - 1) * gw + clampi((int)kps[i].x / prm.cell, 0, gw - 1);
        key[i] = kps[i].response * std::pow(1.f + cnt[c]++, -prm.balance); }
    } else for (size_t i = 0; i < kps.size(); i++) key[i] = kps[i].response;
    std::nth_element(id.begin(), id.begin() + prm.max_keypoints, id.end(), [&](int a, int b) { return key[a] != key[b] ? key[a] > key[b] : a < b; });
    id.resize(prm.max_keypoints); std::sort(id.begin(), id.end());
    std::vector<KeyPoint> s; s.reserve(id.size()); for (int i : id) s.push_back(kps[i]); kps.swap(s);
  }
  timing.detect = ms(t0); t0 = clk::now();
  if (!prm.upright) {
    std::vector<float> ang(kps.size() * 2); std::vector<int> n(kps.size());
    if (on_chip_) { chip->start_angles(kps, prm.ori_peak); chip->angles(ang.data(), n.data()); }
    else parallel_for((int)kps.size(), prm.threads, [&](int a, int b, int) { for (int i = a; i < b; i++) n[i] = orientations(kps[i], &ang[2 * i]); });
    std::vector<KeyPoint> s; s.reserve(kps.size() * 5 / 4);
    for (size_t i = 0; i < kps.size(); i++) for (int j = 0; j < n[i]; j++) { s.push_back(kps[i]); s.back().angle = ang[2 * i + j]; }
    // The budget is a hard cap on descriptors, secondary orientations included.
    if (prm.max_keypoints > 0 && (int)s.size() > prm.max_keypoints) {
      std::nth_element(s.begin(), s.begin() + prm.max_keypoints, s.end(), [](const KeyPoint& a, const KeyPoint& b) { return a.response > b.response; });
      s.resize(prm.max_keypoints);
    }
    kps.swap(s);
  }
  timing.orient = ms(t0);
  return kps;
}

const Level& Extractor::level(float blur, float& step) const {
  const int S = prm.intervals; const float up = prm.upsample ? 2.f : 1.f; blur *= up;
  const int li = (int)std::lround(S * std::log2(std::max(blur, prm.sigma0) / prm.sigma0));
  const int o = li < prm.extra + S ? 0 : std::min((li - prm.extra) / S, (int)pyr_.size() - 1);
  step = (1 << o) / up; return pyr_[o][std::min(o ? li - prm.extra - o * S : li, (int)pyr_[o].size() - 1)];
}

// n x n bilinear samples centred on (x,y), spacing in original pixels, rotated by (c,s).
// Reads the pyramid level whose blur is closest to `blur`, so wide supports read coarse octaves.
void Extractor::sample(float x, float y, float spc, float blr, float c, float s, int n, float* out) const {
  float step; const Level& L = level(blr, step); const float inv = 1.f / step;
  x *= inv; y *= inv; spc *= inv;
  const float h = .5f * (n - 1), ux = c * spc, uy = s * spc, x0 = x - h * ux + h * uy, y0 = y - h * uy - h * ux;
  const __m256 idx = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7), mx = _mm256_set1_ps((float)L.w - 1.001f), my = _mm256_set1_ps((float)L.h - 1.001f), z = _mm256_setzero_ps();
  const __m256 vux = _mm256_set1_ps(ux), vuy = _mm256_set1_ps(uy); const __m256i st = _mm256_set1_epi32(L.stride);
  const float* b = L.buf.data();
  for (int r = 0; r < n; r++) {
    float sx = x0 - r * uy, sy = y0 + r * ux;
    for (int q = 0; q < n; q += 8) {
      __m256 t = _mm256_add_ps(idx, _mm256_set1_ps((float)q));
      __m256 fx = _mm256_min_ps(mx, _mm256_max_ps(z, _mm256_fmadd_ps(t, vux, _mm256_set1_ps(sx))));
      __m256 fy = _mm256_min_ps(my, _mm256_max_ps(z, _mm256_fmadd_ps(t, vuy, _mm256_set1_ps(sy))));
      __m256i ix = _mm256_cvttps_epi32(fx), iy = _mm256_cvttps_epi32(fy);
      fx = _mm256_sub_ps(fx, _mm256_cvtepi32_ps(ix)); fy = _mm256_sub_ps(fy, _mm256_cvtepi32_ps(iy));
      __m256i a = _mm256_add_epi32(_mm256_mullo_epi32(iy, st), ix);
      __m256 p00, p01, p10, p11; corners(b, a, L.stride, p00, p01, p10, p11);
      __m256 u = _mm256_fmadd_ps(fx, _mm256_sub_ps(p01, p00), p00), v = _mm256_fmadd_ps(fx, _mm256_sub_ps(p11, p10), p10);
      _mm256_storeu_ps(out + q, _mm256_fmadd_ps(fy, _mm256_sub_ps(v, u), u)); // rows padded to 24
    }
    out += 24;
  }
}

int Extractor::orientations(const KeyPoint& k, float* ang) const {
  // 16x16 gradients over +-4.5 sigma, Gaussian window 1.5 sigma as in SIFT.
  alignas(32) float im[24 * 24]; const int n = P + 2; const float spc = 0.56f;
  sample(k.x, k.y, spc * k.sigma, k.sigma, 1, 0, n, im);
  static const std::vector<float> win = [] { std::vector<float> w(P * P); for (int y = 0; y < P; y++) for (int x = 0; x < P; x++) { float u = (x - 7.5f) * .56f, v = (y - 7.5f) * .56f; float r2 = u * u + v * v; w[y * P + x] = r2 > 4.5f * 4.5f ? 0 : std::exp(-r2 / (2 * 1.5f * 1.5f)); } return w; }();
  constexpr int NB = 36; float hist[NB + 1] = {0};
  alignas(32) float bin[P * P], mag[P * P];
  const __m256 zero = _mm256_setzero_ps();  // |x| is max(x, 0 - x): a mask for the sign bit is -0.f, which GCC stores as 0 under -ffast-math in some builds
  for (int y = 0; y < P; y++) for (int x = 0; x < P; x += 8) {
    const float* p = im + (y + 1) * 24 + x + 1;
    __m256 gx = _mm256_sub_ps(_mm256_loadu_ps(p + 1), _mm256_loadu_ps(p - 1)), gy = _mm256_sub_ps(_mm256_loadu_ps(p + 24), _mm256_loadu_ps(p - 24));
    __m256 ax = _mm256_max_ps(gx, _mm256_sub_ps(zero, gx)), ay = _mm256_max_ps(gy, _mm256_sub_ps(zero, gy)), mn = _mm256_min_ps(ax, ay), mxx = _mm256_max_ps(_mm256_max_ps(ax, ay), _mm256_set1_ps(1e-12f));
    __m256 a = _mm256_div_ps(mn, mxx), s = _mm256_mul_ps(a, a);
    __m256 r = _mm256_fmadd_ps(_mm256_set1_ps(-0.0464964749f), s, _mm256_set1_ps(0.15931422f)); r = _mm256_fmadd_ps(r, s, _mm256_set1_ps(-0.327622764f)); r = _mm256_fmadd_ps(_mm256_mul_ps(r, s), a, a);
    r = _mm256_blendv_ps(r, _mm256_sub_ps(_mm256_set1_ps(1.57079637f), r), _mm256_cmp_ps(ay, ax, _CMP_GT_OQ));
    r = _mm256_blendv_ps(r, _mm256_sub_ps(_mm256_set1_ps(3.14159274f), r), gx);
    r = _mm256_blendv_ps(r, _mm256_sub_ps(_mm256_set1_ps(6.28318548f), r), gy);
    __m256 b = _mm256_min_ps(_mm256_set1_ps(NB - 1e-3f), _mm256_max_ps(_mm256_setzero_ps(), _mm256_mul_ps(r, _mm256_set1_ps(NB / 6.28318548f))));
    _mm256_store_ps(bin + y * P + x, b);
    _mm256_store_ps(mag + y * P + x, _mm256_mul_ps(_mm256_loadu_ps(win.data() + y * P + x), _mm256_sqrt_ps(_mm256_fmadd_ps(gx, gx, _mm256_mul_ps(gy, gy)))));
  }
  for (int i = 0; i < P * P; i++) { int b = (int)bin[i]; float f = bin[i] - b; hist[b] += mag[i] * (1 - f); hist[b + 1] += mag[i] * f; }
  hist[0] += hist[NB];
  float t[NB];
  for (int it = 0; it < 2; it++) { for (int i = 0; i < NB; i++) t[i] = (hist[(i + NB - 2) % NB] + hist[(i + 2) % NB]) * (1.f / 16) + (hist[(i + NB - 1) % NB] + hist[(i + 1) % NB]) * (4.f / 16) + hist[i] * (6.f / 16); std::memcpy(hist, t, sizeof t); }
  float mx = 0; for (int i = 0; i < NB; i++) mx = std::max(mx, hist[i]);
  float v1 = -1, v2 = -1, a1 = 0, a2 = 0;
  for (int i = 0; i < NB; i++) { float l = hist[(i + NB - 1) % NB], r = hist[(i + 1) % NB], c = hist[i];
    if (c > l && c >= r && (c >= prm.ori_peak * mx || c == mx)) { float a = (i + .5f * (l - r) / (l + r - 2 * c)) * (6.28318548f / NB);
      if (c > v1) { v2 = v1; a2 = a1; v1 = c; a1 = a; } else if (c > v2) { v2 = c; a2 = a; } } }
  ang[0] = a1; ang[1] = a2; return v2 > 0 && prm.ori_peak <= 1.f ? 2 : 1;
}

#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(DASHSDK_SIMDE)
static inline float hsum(__m256 v) { const float32x4_t a = vaddq_f32(v.a, v.b); return vaddv_f32(vadd_f32(vget_low_f32(a), vget_high_f32(a))); }
#else
static inline float hsum(__m256 v) { __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); a = _mm_add_ps(a, _mm_movehl_ps(a, a)); return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1))); }
#endif

void Model::index_pool() {
  box.clear();
  for (int c = 0; c < cells; c++) {
    int x0 = P, x1 = 0, y0 = P, y1 = 0;
    for (int y = 0; y < P; y++) for (int x = 0; x < P; x++) if (pool[(size_t)c * P * P + y * P + x] != 0) { x0 = std::min(x0, x); x1 = std::max(x1, x + 1); y0 = std::min(y0, y); y1 = std::max(y1, y + 1); }
    const bool wide = x1 - x0 > 8; box.push_back({wide ? 0 : std::min(x0, P - 8), y0, y1, wide});
  }
}

void Extractor::raw_desc(const KeyPoint& k, float* raw) const {
  const float c = std::cos(k.angle), s = std::sin(k.angle);
  static const std::vector<float> rad = [] { std::vector<float> r(2 * P * P); for (int y = 0; y < P; y++) for (int x = 0; x < P; x++) { float u = x - 7.5f, v = y - 7.5f, n = std::sqrt(u * u + v * v); r[y * P + x] = u / n; r[P * P + y * P + x] = v / n; } return r; }();
  alignas(32) float im[24 * 24], ch[P * P * NO];
  const int K = mdl.cells; const bool pw = mdl.mag_power != 1.f;
  static const float co[8] = {1, .70710678f, 0, -.70710678f, -1, -.70710678f, 0, .70710678f}, si[8] = {0, .70710678f, 1, .70710678f, 0, -.70710678f, -1, -.70710678f};
  for (size_t q = 0; q < mdl.support.size(); q++) {
    const float wid = mdl.support[q];
    sample(k.x, k.y, wid * k.sigma / P, k.sigma * std::max(1.f, wid / 12.f), c, s, P + 2, im);
    float* out = raw + q * K * NO;
    for (int pass = 0; pass < 2; pass++) {
      const int k0 = pass ? mdl.cart_cells : 0, k1 = pass ? K : mdl.cart_cells; if (k0 == k1) continue;
      for (int y = 0; y < P; y++) for (int x = 0; x < P; x += 8) {
        const float* p = im + (y + 1) * 24 + x + 1; const int at = y * P + x;
        __m256 gx = _mm256_sub_ps(_mm256_loadu_ps(p + 1), _mm256_loadu_ps(p - 1)), gy = _mm256_sub_ps(_mm256_loadu_ps(p + 24), _mm256_loadu_ps(p - 24));
        if (pass) { __m256 rx = _mm256_loadu_ps(rad.data() + at), ry = _mm256_loadu_ps(rad.data() + P * P + at);
          __m256 a = _mm256_fmadd_ps(gx, rx, _mm256_mul_ps(gy, ry)), b = _mm256_fmsub_ps(gy, rx, _mm256_mul_ps(gx, ry)); gx = a; gy = b; }
        // weight: max(0,cos)^3 lobe times magnitude^power
        __m256 m2 = _mm256_fmadd_ps(gx, gx, _mm256_fmadd_ps(gy, gy, _mm256_set1_ps(1e-10f)));
        __m256 rs = _mm256_rsqrt_ps(m2); // 1/|g|
        __m256 g = pw ? _mm256_mul_ps(rs, _mm256_sqrt_ps(rs)) : rs; // cos^3*|g|^p = proj^3 * |g|^(p-3)
        g = _mm256_mul_ps(g, _mm256_mul_ps(rs, pw ? _mm256_set1_ps(1.f) : _mm256_set1_ps(1.f)));
        for (int d = 0; d < 4; d++) {
          __m256 pr = _mm256_fmadd_ps(gx, _mm256_set1_ps(co[d]), _mm256_mul_ps(gy, _mm256_set1_ps(si[d])));
          __m256 cu = _mm256_mul_ps(_mm256_mul_ps(pr, pr), _mm256_mul_ps(pr, g));
          _mm256_store_ps(ch + d * P * P + at, _mm256_max_ps(cu, _mm256_setzero_ps()));
          _mm256_store_ps(ch + (d + 4) * P * P + at, _mm256_max_ps(_mm256_sub_ps(_mm256_setzero_ps(), cu), _mm256_setzero_ps()));
        }
      }
      for (int j = k0; j < k1; j++) { const float* w = mdl.pool.data() + j * P * P;
        // All eight directions in one pass: eight independent sums keep both multiply-add units busy, four do not.
        __m256 a[NO]; for (int e = 0; e < NO; e++) a[e] = _mm256_setzero_ps();
        const Model::Box& bx = mdl.box[j];
        for (int y = bx.y0; y < bx.y1; y++) for (int i = y * P + bx.x, n = bx.wide ? 2 : 1; n--; i += 8) { __m256 ww = _mm256_loadu_ps(w + i); for (int e = 0; e < NO; e++) a[e] = _mm256_fmadd_ps(ww, _mm256_loadu_ps(ch + e * P * P + i), a[e]); }
        for (int e = 0; e < NO; e++) out[j * NO + e] = hsum(a[e]);
      }
      // Hellinger normalisation per support and per pooling family
      float sum = 1e-9f; for (int i = k0 * NO; i < k1 * NO; i++) sum += out[i];
      const float inv = 1.f / sum; for (int i = k0 * NO; i < k1 * NO; i++) out[i] = std::sqrt(out[i] * inv + 1e-20f); // floor: -ffast-math sqrt returns NaN on denormals
    }
  }
}

void Extractor::project(const float* raw, float* out) const {
  const int R = mdl.raw_dim(), D = mdl.out_dim; CacheFloats v(R + 8);
  for (int i = 0; i < R; i++) v[i] = raw[i] - mdl.mean[i];
  float nn = 0;
  for (int d = 0; d < D; d++) { const float* w = mdl.proj.data() + (size_t)d * R; __m256 a = _mm256_setzero_ps(), b = a, c = a, e = a; int i = 0;
    for (; i + 32 <= R; i += 32) { a = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(&v[i]), a); b = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(&v[i + 8]), b); c = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 16), _mm256_loadu_ps(&v[i + 16]), c); e = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 24), _mm256_loadu_ps(&v[i + 24]), e); }
    float t = hsum(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, e))); for (; i < R; i++) t += w[i] * v[i]; out[d] = t; nn += t * t; }
  nn = 1.f / std::sqrt(nn + 1e-12f); for (int d = 0; d < D; d++) out[d] *= nn;
}

// Raw values (0 to 1) times 2^13 and weights of at most 2^12 are multiplied and added without rounding. Before the last rounding to 8 bits the numbers are
// within .1 of those of project(), so about one in twenty comes out one higher or lower.
constexpr float RAW = 8192, MOST = 4096;
void Model::round_projection() {
  const int R = raw_dim(), D = (out_dim + 15) & ~15, blocks = (int)support.size() * ((cart_cells > 0) + (cells > cart_cells)); whole.assign((size_t)D * R, 0); scale.assign(D, 0); shift.assign(D, 0);
  for (int d = 0; d < out_dim; d++) { const float* w = &proj[(size_t)d * R]; double top = 0, sq = 0, m = 0; for (int i = 0; i < R; i++) { top = std::max(top, std::fabs((double)w[i])); sq += (double)w[i] * w[i]; }
    const double s = std::max({top / MOST, std::sqrt(sq * blocks) * RAW / 2e9, 1e-30});  // each block of a raw descriptor has length 1, so no sum can reach 2^31
    for (int i = 0; i < R; i++) { const long q = std::lrint(w[i] / s); whole[((size_t)(d / 16) * (R / 2) + i / 2) * 32 + 2 * (d % 16) + i % 2] = (int16_t)q; m += q * (double)mean[i]; }
    scale[d] = (float)(s / RAW); shift[d] = (float)(s * m); }
}
void Extractor::project_fast(const float* const* raw, int m, float* out) const {
  const int R = mdl.raw_dim(), D = mdl.out_dim, panels = (int)mdl.scale.size() / 16; std::vector<int16_t> buf((size_t)SIX * (R + 16)); const int16_t* x[SIX]; std::vector<float> f((size_t)SIX * panels * 16);
  for (int k = 0; k < SIX; k++) { int16_t* q = &buf[(size_t)k * (R + 16)]; x[k] = q; const float* r = raw[std::min(k, m - 1)];
    for (int i = 0; i < R; i += 8) { const __m256i v = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(r + i), _mm256_set1_ps(RAW))); _mm_storeu_si128((__m128i*)(q + i), _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1))); } }
  for (int p = 0; p < panels; p++) { const int16_t* w = mdl.whole.data() + (size_t)p * R * 16; const float *sc = &mdl.scale[(size_t)p * 16], *sh = &mdl.shift[(size_t)p * 16];
#if defined(__ARM_NEON) && defined(__aarch64__)
    int32x4_t c[SIX][4]; for (auto& y : c) for (auto& z : y) z = vdupq_n_s32(0);
    for (int i = 0; i < R; i += 2, w += 32) { const int16x8x2_t a = vld2q_s16(w), b = vld2q_s16(w + 16);  // rows 0 to 7 and 8 to 15; first and second raw value
#pragma GCC unroll 6
      for (int k = 0; k < SIX; k++) { const int16_t u = x[k][i], v = x[k][i + 1];
        c[k][0] = vmlal_n_s16(vmlal_n_s16(c[k][0], vget_low_s16(a.val[0]), u), vget_low_s16(a.val[1]), v); c[k][1] = vmlal_high_n_s16(vmlal_high_n_s16(c[k][1], a.val[0], u), a.val[1], v);
        c[k][2] = vmlal_n_s16(vmlal_n_s16(c[k][2], vget_low_s16(b.val[0]), u), vget_low_s16(b.val[1]), v); c[k][3] = vmlal_high_n_s16(vmlal_high_n_s16(c[k][3], b.val[0], u), b.val[1], v); } }
    for (int k = 0; k < SIX; k++) for (int e = 0; e < 4; e++) vst1q_f32(&f[((size_t)k * panels + p) * 16 + 4 * e], vsubq_f32(vmulq_f32(vcvtq_f32_s32(c[k][e]), vld1q_f32(sc + 4 * e)), vld1q_f32(sh + 4 * e)));
#else
    __m256i c[SIX][2]; for (auto& y : c) y[0] = y[1] = _mm256_setzero_si256();
    for (int i = 0; i < R; i += 2, w += 32) { const __m256i a = _mm256_loadu_si256((const __m256i*)w), b = _mm256_loadu_si256((const __m256i*)(w + 16));
#pragma GCC unroll 6
      for (int k = 0; k < SIX; k++) { int two; std::memcpy(&two, x[k] + i, 4); const __m256i v = _mm256_set1_epi32(two); c[k][0] = _mm256_add_epi32(c[k][0], _mm256_madd_epi16(v, a)); c[k][1] = _mm256_add_epi32(c[k][1], _mm256_madd_epi16(v, b)); } }
    for (int k = 0; k < SIX; k++) for (int e = 0; e < 2; e++) _mm256_storeu_ps(&f[((size_t)k * panels + p) * 16 + 8 * e], _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(c[k][e]), _mm256_loadu_ps(sc + 8 * e)), _mm256_loadu_ps(sh + 8 * e)));
#endif
  }
  for (int k = 0; k < m; k++) { const float* y = &f[(size_t)k * panels * 16]; float nn = 0; for (int d = 0; d < D; d++) nn += y[d] * y[d]; nn = 1.f / std::sqrt(nn + 1e-12f); for (int d = 0; d < D; d++) out[(size_t)k * D + d] = y[d] * nn; }
}

template <class F> void Extractor::describe_range(const std::vector<KeyPoint>& k, int a, int b, F emit) const {
  const int R = mdl.raw_dim() + 8, D = mdl.out_dim, n = prm.fast ? SIX : 1; std::vector<float> raw((size_t)n * R), f((size_t)n * D); const float* r[SIX]; for (int j = 0; j < n; j++) r[j] = &raw[(size_t)j * R];
  for (int i = a; i < b; i += n) { const int m = std::min(n, b - i); for (int j = 0; j < m; j++) raw_desc(k[i + j], &raw[(size_t)j * R]);
    if (prm.fast) project_fast(r, m, f.data()); else project(raw.data(), f.data());
    for (int j = 0; j < m; j++) emit(i + j, &f[(size_t)j * D]); }
}
void Extractor::describe(const std::vector<KeyPoint>& k, float* out) {
  auto t0 = clk::now(); const int R = mdl.raw_dim(), D = mdl.out_dim ? mdl.out_dim : R;
  parallel_for((int)k.size(), prm.threads, [&](int a, int b, int) {
    if (mdl.out_dim) { describe_range(k, a, b, [&](int i, const float* f) { std::memcpy(out + (size_t)i * D, f, sizeof(float) * D); }); return; }
    std::vector<float> raw(R + 8); for (int i = a; i < b; i++) { raw_desc(k[i], raw.data()); std::memcpy(out + (size_t)i * D, raw.data(), sizeof(float) * D); } });
  timing.describe = ms(t0);
}
static inline void quantise(const float* f, int D, int8_t* o) { for (int d = 0; d < D; d++) o[d] = (int8_t)std::max(-127.f, std::min(127.f, std::nearbyint(f[d] * 512.f))); }
void Extractor::describe_i8(const std::vector<KeyPoint>& k, int8_t* out) {
  if (chip && on_chip_) { chip->start_describe(k, 0); chip->described(out, 0); return; }
  auto t0 = clk::now(); const int D = mdl.out_dim;
  parallel_for((int)k.size(), prm.threads, [&](int a, int b, int) { describe_range(k, a, b, [&](int i, const float* f) { quantise(f, D, out + (size_t)i * D); }); });
  timing.describe = ms(t0);
}

static inline float dotf(const float* a, const float* b, int n) {
  __m256 x = _mm256_setzero_ps(), y = x; int i = 0;
  for (; i + 16 <= n; i += 16) { x = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), x); y = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), y); }
  float s = hsum(_mm256_add_ps(x, y)); for (; i < n; i++) s += a[i] * b[i]; return s;
}

std::vector<KeyPoint> Extractor::detect_describe_scored(const uint8_t* img, int w, int h, int stride, int pool, std::vector<int8_t>& desc) {
  const int N = prm.max_keypoints; prm.max_keypoints = N * pool; std::vector<KeyPoint> k = detect(img, w, h, stride); prm.max_keypoints = N;
  return select_scored(k, w, h, desc);
}

std::vector<KeyPoint> Extractor::select_scored(const std::vector<KeyPoint>& k, int w, int h, std::vector<int8_t>& desc) {
  const int N = prm.max_keypoints, R = mdl.raw_dim(), D = mdl.out_dim, C = R + 6, H = mdl.s_hidden; auto t0 = clk::now(); const int n = (int)k.size();
  // context: rank by response, and neighbours within 1.5 and 4.5 mean spacings (itself included)
  std::vector<int> ord(n); std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return k[a].response > k[b].response; });
  std::vector<float> rank(n), xy(2 * n), raw((size_t)n * (R + 8)), sc(n); for (int i = 0; i < n; i++) { rank[ord[i]] = (float)i / std::max(1, n - 1); xy[2 * i] = k[i].x; xy[2 * i + 1] = k[i].y; }
  const float sp = std::sqrt((float)w * h / std::max(1, n)), r[2] = {1.5f * sp, 4.5f * sp}; std::vector<int> cnt(2 * n); core::radius_counts(xy.data(), n, r, 2, prm.threads, cnt.data());
  parallel_for(n, prm.threads, [&](int a, int b, int) { for (int i = a; i < b; i++) {
    float* v = &raw[(size_t)i * (R + 8)]; raw_desc(k[i], v);
    v[R] = std::log(k[i].sigma); v[R + 1] = std::log(k[i].response + 1e-6f); v[R + 2] = std::log1p((float)cnt[i]); v[R + 3] = std::log1p((float)cnt[n + i]); v[R + 4] = rank[i]; v[R + 5] = k[i].kind == BRIGHT;
    float s = 0; for (int q = 0; q < H; q++) s += mdl.s_w2[q] * std::max(0.f, dotf(v, &mdl.s_w1[(size_t)q * C], C) + mdl.s_b1[q]); sc[i] = s; } });
  std::vector<int> id(n); std::iota(id.begin(), id.end(), 0); const int m = N > 0 ? std::min(N, n) : n;
  std::partial_sort(id.begin(), id.begin() + m, id.end(), [&](int a, int b) { return sc[a] != sc[b] ? sc[a] > sc[b] : a < b; });
  std::vector<KeyPoint> out(m); desc.resize((size_t)m * D);
  parallel_for(m, prm.threads, [&](int a, int b, int) { const int six = prm.fast ? SIX : 1; std::vector<float> f((size_t)six * D); const float* r[SIX];
    for (int i = a; i < b; i += six) { const int c = std::min(six, b - i); for (int j = 0; j < c; j++) { out[i + j] = k[id[i + j]]; out[i + j].response = sc[id[i + j]]; r[j] = &raw[(size_t)id[i + j] * (R + 8)]; }
      if (prm.fast) project_fast(r, c, f.data()); else project(r[0], f.data());
      for (int j = 0; j < c; j++) quantise(&f[(size_t)j * D], D, &desc[(size_t)(i + j) * D]); } });
  timing.score = ms(t0); return out;
}

std::vector<KeyPoint> Extractor::orient(const std::vector<KeyPoint>& k) const {
  std::vector<float> ang(2 * k.size()); std::vector<int> n(k.size());
  if (chip && on_chip_) { chip->start_angles(k, prm.ori_peak); chip->angles(ang.data(), n.data()); }
  else parallel_for((int)k.size(), prm.threads, [&](int a, int b, int) { for (int i = a; i < b; i++) n[i] = orientations(k[i], &ang[2 * i]); });
  std::vector<KeyPoint> s; for (size_t i = 0; i < k.size(); i++) for (int j = 0; j < n[i]; j++) { s.push_back(k[i]); s.back().angle = ang[2 * i + j]; } return s;
}

// One rotation per photo pair. Keypoints are detected once; the strongest `votes` are matched with per-keypoint
// orientations, their angle differences vote for one rotation, and then every keypoint is described at angle 0 in the
// first photo and at that rotation in the second.
PairResult match_pair(Extractor& E0, Extractor& E1, const uint8_t* a, int wa, int ha, const uint8_t* b, int wb, int hb, int pool, float ratio, int votes, bool find_rotation, float given, bool consistent) {
  PairResult o; const int D = E0.mdl.out_dim, th = E0.prm.threads; const bool sc = pool > 0, fast = E0.prm.fast; std::vector<KeyPoint> K[2]; Extractor* E[2] = {&E0, &E1}; const uint8_t* im[2] = {a, b}; const int W[2] = {wa, wb}, H[2] = {ha, hb};
  if (!sc && (a != b)) for (int s = 0; s < 2; s++) E[s]->start_detect(im[s], W[s], H[s], W[s]);  // both under way at once
  for (int s = 0; s < 2; s++) { Params p = E[s]->prm; E[s]->prm.upright = true; if (sc) E[s]->prm.max_keypoints = p.max_keypoints * pool; K[s] = E[s]->detect(im[s], W[s], H[s], W[s]); E[s]->prm = p; }
  std::vector<int> ia, ib; std::vector<float> r; const float n2 = 512.f * 512.f;
  auto kinds = [](const std::vector<KeyPoint>& k) { std::vector<int> v(k.size()); for (size_t i = 0; i < k.size(); i++) v[i] = k[i].kind; return v; };
  o.angle = given; o.support = 1;
  if (!sc) { for (auto& k : K[0]) k.angle = 0; E[0]->start_describe(K[0], 1); if (!find_rotation) { for (auto& k : K[1]) k.angle = given; E[1]->start_describe(K[1], 1); } }  // these do not wait for the vote
  if (find_rotation) {
    std::vector<KeyPoint> q[2]; std::vector<int8_t> d[2];
    for (int s = 0; s < 2; s++) { q[s] = K[s]; const int m = std::min((int)q[s].size(), votes); std::partial_sort(q[s].begin(), q[s].begin() + m, q[s].end(), [](const KeyPoint& x, const KeyPoint& y) { return x.response > y.response; });
      q[s].resize(m); q[s] = E[s]->orient(q[s]); E[s]->start_describe(q[s]); }
    for (int s = 0; s < 2; s++) { d[s].resize(q[s].size() * D); E[s]->finish_describe(q[s], d[s].data()); }
    auto k0 = kinds(q[0]), k1 = kinds(q[1]); core::match_ratio(d[0].data(), k0.data(), (int)k0.size(), d[1].data(), k1.data(), (int)k1.size(), D, n2, .9f, true, th, ia, ib, r, fast);
    std::vector<float> df(ia.size()); for (size_t i = 0; i < ia.size(); i++) df[i] = q[1][ib[i]].angle - q[0][ia[i]].angle;
    core::vote_rotation(df.data(), (int)df.size(), o.angle, o.support); if (!sc) { for (auto& k : K[1]) k.angle = o.angle; E[1]->start_describe(K[1], 1); }
  }
  const auto& d = o.d;
  for (int s = 0; s < 2; s++) { for (auto& k : K[s]) k.angle = s ? o.angle : 0.f; std::vector<int8_t>& t = o.d[s];
    if (sc) o.k[s] = E[s]->select_scored(K[s], W[s], H[s], t); else { o.k[s] = K[s]; t.resize(K[s].size() * D); E[s]->finish_describe(K[s], t.data(), 1); } }
  auto k0 = kinds(o.k[0]), k1 = kinds(o.k[1]);
  if (consistent) {  // AdaLAM on all nearest neighbours; with too few survivors, the ratio test below decides
    std::vector<int> nn; std::vector<float> q, p[2], s[2]; std::vector<uint8_t> mu; const int n = (int)k0.size();
    core::nearest_by_kind(d[0].data(), k0.data(), n, d[1].data(), k1.data(), (int)k1.size(), D, n2, th, nn, q, mu, fast);
    for (int t = 0; t < 2; t++) for (auto& k : o.k[t]) { p[t].push_back(k.x); p[t].push_back(k.y); s[t].push_back(k.sigma); }
    std::vector<float> c(n); core::adalam(p[0].data(), p[1].data(), n, nn.data(), q.data(), mu.data(), s[0].data(), s[1].data(), nullptr, nullptr, (float)wa * ha, (float)wb * hb, core::AdalamParams(), th, c.data(), &o.maps);
    for (int i = 0; i < n; i++) if (c[i] > 0 && mu[i]) { o.ia.push_back(i); o.ib.push_back(nn[i]); o.ratio.push_back(q[i]); }
    if (o.ia.size() >= 8) return o;
    o.ia.clear(); o.ib.clear(); o.ratio.clear(); o.maps.clear();
  }
  core::match_ratio(d[0].data(), k0.data(), (int)k0.size(), d[1].data(), k1.data(), (int)k1.size(), D, n2, ratio, true, th, o.ia, o.ib, o.ratio, fast);
  return o;
}
}  // namespace dash
