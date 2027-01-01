#include "chip.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include "parallel.hpp"
#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif
namespace chip {
namespace {
constexpr int B = 4, P = dash::P;
int levels(const dash::Params& p, int o) { return p.intervals + (o ? 0 : p.extra); }
float sigma(const dash::Params& p, int o, int i) { return p.sigma0 * std::pow(2.f, (float)(i + (o ? p.extra : 0)) / p.intervals); }
int half(float s, float* k) {  // one side of a Gaussian, as in dash.cpp
  const int r = std::min(12, std::max(1, (int)std::ceil(3.f * s))); float sum = 0;
  for (int i = 0; i <= r; i++) { k[i] = std::exp(-.5f * i * i / (s * s)); sum += i ? 2 * k[i] : k[i]; }
  for (int i = 0; i <= r; i++) k[i] /= sum;
  return r;
}
template <class T> Arg arg(const std::vector<T>& v) { return {v.data(), v.size() * sizeof(T)}; }
template <class T, size_t N> Arg arg(const T (&v)[N]) { return {v, sizeof v}; }
}  // namespace

std::shared_ptr<Stages> Stages::make(const dash::Model& m) {
  if (m.cart_cells != m.cells || m.cells > 16 || !m.out_dim || m.out_dim > 256 || m.raw_dim() > 1024) return nullptr;
  auto q = open(); if (!q) return nullptr;
  auto s = std::make_shared<Stages>(); s->q_ = std::move(q); s->raw_ = m.raw_dim(); s->dim_ = m.out_dim; s->supports_ = (int)m.support.size();
  s->numbers_ = {0.f, m.mag_power == .5f ? 1.f : 0.f}; s->numbers_.insert(s->numbers_.end(), m.support.begin(), m.support.end());
  auto used = [&](int c, int i) { return m.pool[(size_t)c * P * P + i]; };
  for (int c = 0; c < m.cells; c++) { int n = 0; for (int i = 0; i < P * P; i++) n += used(c, i) != 0; s->most_ = std::max(s->most_, n); }
  s->q_->need(s->table_, sizeof(float) * m.cells * s->most_ * 2); float* t = (float*)s->table_.data; std::fill(t, t + (size_t)m.cells * s->most_ * 2, 0.f);
  for (int c = 0; c < m.cells; c++) { int n = 0; for (int i = 0; i < P * P; i++) if (used(c, i) != 0) { t[2 * (c * s->most_ + n)] = (float)i; t[2 * (c * s->most_ + n++) + 1] = used(c, i); } }
  s->proj_.assign(m.proj.begin(), m.proj.end()); s->shift_.assign(s->dim_, 0.f); for (int d = 0; d < s->dim_; d++) for (int i = 0; i < s->raw_; i++) s->shift_[d] += m.proj[(size_t)d * s->raw_ + i] * m.mean[i];
  s->q_->need(s->count_, 4); s->capacity_ = 1 << 16; return s;
}

void Stages::start(const uint8_t* img, int w, int h, int stride, const dash::Params& p) {
  p_ = p; w_ = w; h_ = h; rows_.clear(); numbers_[0] = p.sigma0; int no = 1; while (no < 8 && std::min(w, h) >> no >= 16) no++;
  int at = 0, a = w, b = h; std::vector<int> first;
  for (int o = 0; o < no; o++) { if (o) { a = (a + 1) / 2; b = (b + 1) / 2; } first.push_back((int)rows_.size()); for (int i = 0; i < levels(p, o) + 2; i++) { rows_.push_back({at, a, b, o, i}); at += a * b; } }
  levels_ = {no, p.extra, p.intervals}; for (int o = 0; o < no; o++) { levels_.push_back(first[o]); levels_.push_back(levels(p, o)); } for (const Row& r : rows_) for (int v : {r.at, r.h, r.w}) levels_.push_back(v);
  q_->need(photo_, 4 * (size_t)w * h); q_->need(line_, 4 * (size_t)w * h); q_->need(flat_, 4 * (size_t)at); q_->need(D_, 4 * (size_t)at);
  float* f = (float*)photo_.data; for (int y = 0; y < h; y++) { const uint8_t* s = img + (size_t)y * stride; float* d = f + (size_t)y * w; for (int x = 0; x < w; x++) d[x] = s[x] * (1.f / 255.f); }
  float k[13];
  for (size_t j = 0; j < rows_.size(); j++) { const Row& r = rows_[j];
    if (!r.i && r.o) { const Row& s = rows_[j - 2]; const int I[4] = {s.at, r.at, s.w, r.w}; q_->run("halve", {flat_, flat_, arg(I)}, r.w, r.h); continue; }  // every second pixel of the last detection level before
    const float s1 = sigma(p, r.o, r.i), s0 = r.i ? sigma(p, r.o, r.i - 1) : .5f; const int n = half(std::sqrt(std::max(r.i ? 0.f : .01f, s1 * s1 - s0 * s0)), k);
    const int I[5] = {r.i ? rows_[j - 1].at : 0, 0, r.w, r.h, n}, J[5] = {0, r.at, r.w, r.h, n}; q_->run("blur_columns", {r.i ? flat_ : photo_, line_, arg(I), arg(k)}, r.w, r.h); q_->run("blur_rows", {line_, flat_, arg(J), arg(k)}, r.w, r.h); }
  const int lap = p.detector == 1;
  for (const Row& r : rows_) { const int I[4] = {r.at, r.w, r.h, lap}; const float s = sigma(p, r.o, r.i); q_->run("response", {flat_, D_, arg(I), {&s, 4}}, r.w, r.h); }
  detect(); q_->send();
}
void Stages::detect() {
  q_->need(found_, 24 * (size_t)capacity_); q_->need(key_, 4 * (size_t)capacity_); *(uint32_t*)count_.data = 0; const dash::Params& p = p_; const int lap = p.detector == 1;
  for (const Row& r : rows_) { const int S = levels(p, r.o); if (r.i < 1 || r.i > S || r.w <= 2 * B + 1 || r.h <= 2 * B + 1) continue;
    const int I[8] = {r.at, r.w, r.h, r.i, S, capacity_, lap, p.saddles}; const float F[7] = {lap ? p.threshold : p.threshold * p.threshold, p.edge_ratio, p.saddle_weight, p.scale_power, sigma(p, r.o, 0), (float)p.intervals, (float)(1 << r.o)};
    q_->run("extrema", {flat_, D_, found_, key_, count_, arg(I), arg(F)}, r.w - 2 * B, r.h - 2 * B); }
}
std::vector<dash::KeyPoint> Stages::points() {
  q_->wait(); int n = (int)*(uint32_t*)count_.data;
  if (n > capacity_) { capacity_ = n + n / 4; detect(); q_->send(); q_->wait(); n = (int)*(uint32_t*)count_.data; }
  std::vector<uint64_t> id(n); const int* key = (const int*)key_.data; for (int i = 0; i < n; i++) id[i] = (uint64_t)(uint32_t)key[i] << 32 | (uint32_t)i;
  std::sort(id.begin(), id.end()); std::vector<dash::KeyPoint> k(n); const float* f = (const float*)found_.data;  // the chip finds them in any order
  for (int i = 0; i < n; i++) { const float* v = f + 6 * (size_t)(uint32_t)id[i]; k[i] = {v[0], v[1], v[2], 0.f, v[4], (int)v[5]}; }
  return k;
}
void Stages::put(const std::vector<dash::KeyPoint>& k, Buffer& b) { q_->need(b, 20 * k.size() + 20); float* f = (float*)b.data; for (const auto& p : k) { *f++ = p.x; *f++ = p.y; *f++ = p.sigma; *f++ = p.angle; *f++ = p.response; } }
void Stages::start_angles(const std::vector<dash::KeyPoint>& k, float peak) {
  asked_ = (int)k.size(); if (!asked_) return;
  put(k, ka_); q_->need(ang_, 12 * k.size()); q_->run("orientations", {flat_, ka_, ang_, arg(levels_), arg(numbers_), {&peak, 4}}, asked_); q_->send();
}
void Stages::angles(float* ang, int* n) { if (!asked_) return; q_->wait(); const float* a = (const float*)ang_.data; for (int i = 0; i < asked_; i++) { ang[2 * i] = a[3 * i]; ang[2 * i + 1] = a[3 * i + 1]; n[i] = a[3 * i + 2] > 0 ? 2 : 1; } }
void Stages::start_describe(const std::vector<dash::KeyPoint>& k, int slot) {
  const int n = n_[slot] = (int)k.size(); if (!n) return;
  put(k, k_[slot]);
  q_->need(rawv_[slot], 4 * (size_t)n * raw_); const int I[3] = {raw_ / supports_, supports_, most_};
  q_->run("describe_shared", {flat_, k_[slot], rawv_[slot], arg(levels_), arg(numbers_), table_, arg(I)}, n, supports_, 64); q_->send();
}
void Stages::described(int8_t* out, int slot) {
  const int n = n_[slot], R = raw_, D = dim_; if (!n) return;
  q_->wait(); const float* raw = (const float*)rawv_[slot].data; product_.resize((size_t)n * D); float* y = product_.data();
#if defined(__APPLE__)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, D, R, 1.f, raw, R, proj_.data(), R, 0.f, y, D);
#else
  for (int i = 0; i < n; i++) for (int d = 0; d < D; d++) { float s = 0; const float *a = raw + (size_t)i * R, *b = &proj_[(size_t)d * R]; for (int j = 0; j < R; j++) s += a[j] * b[j]; y[(size_t)i * D + d] = s; }
#endif
  parallel_for(n, p_.threads, [&](int a, int b, int) { for (int i = a; i < b; i++) { float* v = y + (size_t)i * D; int8_t* o = out + (size_t)i * D; float nn = 1e-12f;
    for (int d = 0; d < D; d++) { v[d] -= shift_[d]; nn += v[d] * v[d]; }
    const float z = 512.f / std::sqrt(nn); for (int d = 0; d < D; d++) o[d] = (int8_t)std::max(-127.f, std::min(127.f, std::nearbyint(v[d] * z))); } });
}
}  // namespace chip
