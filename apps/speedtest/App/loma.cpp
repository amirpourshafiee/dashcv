#include "loma.h"
#include "ort.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
namespace {
using Maps = std::vector<float>;
// Bicubic shrinking as in Pillow, which the authors use: two passes, each rounded to bytes. Gives planes of red, green, blue from 0 to 1.
struct Shrink {
  struct Axis { std::vector<int> from, count, k; int width; };
  int w, h, W, H; Axis x, y; std::vector<uint8_t> mid;
  static Axis axis(int in, int out) {
    const double scale = double(in) / out, f = std::max(scale, 1.), reach = 2 * f; Axis a; a.width = int(std::ceil(reach)) * 2 + 1; a.k.assign(size_t(out) * a.width, 0);
    auto cubic = [](double t) { t = std::fabs(t); return t < 1 ? (1.5 * t - 2.5) * t * t + 1 : t < 2 ? ((-.5 * t + 2.5) * t - 4) * t + 2 : 0.; };
    for (int i = 0; i < out; ++i) {
      const double c = (i + .5) * scale; const int lo = std::max(0, int(c - reach + .5)), n = std::min(in, int(c + reach + .5)) - lo; std::vector<double> v(n); double sum = 0;
      for (int j = 0; j < n; ++j) sum += v[j] = cubic((j + lo - c + .5) / f);
      a.from.push_back(lo); a.count.push_back(n); for (int j = 0; j < n; ++j) { const double q = v[j] / sum * (1 << 22); a.k[size_t(i) * a.width + j] = int(q < 0 ? q - .5 : q + .5); }
    }
    return a;
  }
  Shrink(int w, int h, int W, int H) : w(w), h(h), W(W), H(H), x(axis(w, W)), y(axis(h, H)), mid(size_t(W) * h * 3) {}
  static uint8_t byte(int64_t v) { return uint8_t(std::clamp<int64_t>(v >> 22, 0, 255)); }
  Maps operator()(const uint8_t* p) {
    for (int r = 0; r < h; ++r) for (int i = 0; i < W; ++i) {
      const int* k = &x.k[size_t(i) * x.width]; const uint8_t* q = p + 3 * (size_t(r) * w + x.from[i]); int s[3] = {1 << 21, 1 << 21, 1 << 21};
      for (int j = 0; j < x.count[i]; ++j) for (int c = 0; c < 3; ++c) s[c] += k[j] * q[3 * j + c];
      for (int c = 0; c < 3; ++c) mid[3 * (size_t(r) * W + i) + c] = byte(s[c]);
    }
    Maps out(size_t(W) * H * 3); std::vector<int> s(size_t(W) * 3); const size_t n = size_t(W) * H;
    for (int r = 0; r < H; ++r) {
      std::fill(s.begin(), s.end(), 1 << 21);
      for (int j = 0; j < y.count[r]; ++j) { const int k = y.k[size_t(r) * y.width + j]; const uint8_t* q = &mid[size_t(y.from[r] + j) * W * 3]; for (int i = 0; i < W * 3; ++i) s[i] += k * q[i]; }
      for (int i = 0; i < W; ++i) for (int c = 0; c < 3; ++c) out[n * c + size_t(r) * W + i] = byte(s[3 * i + c]) / 255.f;
    }
    return out;
  }
};
// Twice the size, bicubic as in PyTorch (a = -0.75), plus the next finer map
Maps enlarge(const Maps& m, int w, int h, const float* add) {
  static const float K[2][4] = {{-.10546875f, .87890625f, .26171875f, -.03515625f}, {-.03515625f, .26171875f, .87890625f, -.10546875f}};  // a quarter and three quarters of the way
  const int W = 2 * w, H = 2 * h; Maps t(size_t(W) * h), out(size_t(W) * H);
  auto at = [](int i, int n) { return std::clamp(i, 0, n - 1); };
  for (int y = 0; y < h; ++y) for (int x = 0; x < W; ++x) { const int i = (x + 1) / 2 - 1; const float* k = K[x & 1 ? 0 : 1]; float s = 0; for (int j = 0; j < 4; ++j) s += k[j] * m[size_t(y) * w + at(i - 1 + j, w)]; t[size_t(y) * W + x] = s; }
  for (int y = 0; y < H; ++y) { const int i = (y + 1) / 2 - 1; const float* k = K[y & 1 ? 0 : 1]; const float* r[4]; for (int j = 0; j < 4; ++j) r[j] = &t[size_t(at(i - 1 + j, h)) * W];
    for (int x = 0; x < W; ++x) out[size_t(y) * W + x] = k[0] * r[0][x] + k[1] * r[1][x] + k[2] * r[2][x] + k[3] * r[3][x] + add[size_t(y) * W + x]; }
  return out;
}
int eight(double v) { return int(std::floor(v / 8) * 8); }
}  // namespace
struct loma {
  int w, h, points, W, H, S; Ort::Session find, describe, match; Shrink small, square;
  loma(const char* f, const char* d, const char* m, int points, int side, int S, int w, int h, int threads, bool ml)
      : w(w), h(h), points(points), W(eight(double(side) / std::max(w, h) * w)), H(eight(double(side) / std::max(w, h) * h)), S(S), find(ort::open(f, threads, ml, {{"h", H}, {"w", W}})), describe(ort::open(d, threads, ml, {{"h", S}, {"w", S}})),
        match(ort::open(m, threads, ml, {{"n", points}, {"m", points}})), small(w, h, W, H), square(w, h, S, S) {}
  struct Found { Maps xy, d; };
  Found look(const uint8_t* p) {
    const char *in[] = {"image"}, *four[] = {"d8", "d4", "d2", "d1"}, *map[] = {"map"}; Maps a = small(p); Ort::Value x = ort::tensor(a.data(), {1, 3, H, W}); auto v = find.Run({}, in, &x, 1, four, 4);
    Maps s(v[0].GetTensorData<float>(), v[0].GetTensorData<float>() + size_t(W / 8) * (H / 8)); for (int i = 1, z = 8; i < 4; ++i, z /= 2) s = enlarge(s, W / z, H / z, v[i].GetTensorData<float>());
    std::vector<int> top; std::vector<int> rest;  // local maxima first, best first
    for (int y = 0; y < H; ++y) for (int q = 0; q < W; ++q) {
      const float c = s[size_t(y) * W + q]; bool m = true; for (int j = std::max(0, y - 1); m && j <= std::min(H - 1, y + 1); ++j) for (int i = std::max(0, q - 1); i <= std::min(W - 1, q + 1); ++i) if (s[size_t(j) * W + i] > c) { m = false; break; }
      (m ? top : rest).push_back(y * W + q);
    }
    if (int(top.size()) < points) top.insert(top.end(), rest.begin(), rest.begin() + (points - top.size()));
    else { std::partial_sort(top.begin(), top.begin() + points, top.end(), [&](int i, int j) { return s[i] > s[j]; }); top.resize(points); }
    Found f; f.xy.resize(2 * points); f.d.resize(64 * size_t(points));
    for (int n = 0; n < points; ++n) {  // the mean place in the 3 x 3 around it, weighted by the scores
      const int cx = top[n] % W, cy = top[n] / W; float e[9], best = -1e9f, sum = 0, dx = 0, dy = 0;
      for (int k = 0; k < 9; ++k) { const int i = cx + k % 3 - 1, j = cy + k / 3 - 1; e[k] = 2 * (i < 0 || j < 0 || i >= W || j >= H ? 0.f : s[size_t(j) * W + i]); best = std::max(best, e[k]); }
      for (int k = 0; k < 9; ++k) { e[k] = std::exp(e[k] - best); sum += e[k]; dx += e[k] * (k % 3 - 1); dy += e[k] * (k / 3 - 1); }
      f.xy[2 * n] = (2 * (cx + dx / sum) + 1) / W - 1; f.xy[2 * n + 1] = (2 * (cy + dy / sum) + 1) / H - 1;
    }
    Maps b = square(p); x = ort::tensor(b.data(), {1, 3, S, S}); auto r = describe.Run({}, in, &x, 1, map, 1); const float* g = r[0].GetTensorData<float>(); const size_t plane = size_t(S) * S;
    for (int n = 0; n < points; ++n) {
      const float u = ((f.xy[2 * n] + 1) * S - 1) / 2, t = ((f.xy[2 * n + 1] + 1) * S - 1) / 2; const int i = int(std::floor(u)), j = int(std::floor(t)); const float a = u - i, c = t - j;
      for (int k = 0; k < 4; ++k) { const int q = i + (k & 1), o = j + (k >> 1); if (q < 0 || o < 0 || q >= S || o >= S) continue; const float weight = (k & 1 ? a : 1 - a) * (k >> 1 ? c : 1 - c); const float* z = g + size_t(o) * S + q; for (int l = 0; l < 64; ++l) f.d[64 * size_t(n) + l] += weight * z[plane * l]; }
    }
    return f;
  }
};
loma* loma_new(const char* f, const char* d, const char* m, int points, int side, int S, int w, int h, int threads, int ml, char* err) {
  try { return new loma(f, d, m, points, side, S, w, h, threads, ml); } catch (const std::exception& e) { ort::fail(err, e.what()); return nullptr; }
}
int loma_match(loma* x, const unsigned char* a, const unsigned char* b, float* out, char* err) {
  try {
    auto f = x->look(a), g = x->look(b); const int N = x->points; const char *in[] = {"pa", "da", "pb", "db"}, *o[] = {"scores"};
    Ort::Value v[] = {ort::tensor(f.xy.data(), {1, N, 2}), ort::tensor(f.d.data(), {1, N, 64}), ort::tensor(g.xy.data(), {1, N, 2}), ort::tensor(g.d.data(), {1, N, 64})}; auto r = x->match.Run({}, in, v, 4, o, 1); const float* s = r[0].GetTensorData<float>();
    std::vector<int> row(N, 0), col(N, 0); for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) { const float c = s[size_t(i) * N + j]; if (c > s[size_t(i) * N + row[i]]) row[i] = j; if (c > s[size_t(col[j]) * N + j]) col[j] = i; }
    int n = 0; auto px = [](float t, int size) { return size * (t + 1) / 2 - .5f; };
    for (int i = 0; i < N; ++i) if (const int j = row[i]; col[j] == i && s[size_t(i) * N + j] > .1f) { float* q = out + 4 * n++; q[0] = px(f.xy[2 * i], x->w); q[1] = px(f.xy[2 * i + 1], x->h); q[2] = px(g.xy[2 * j], x->w); q[3] = px(g.xy[2 * j + 1], x->h); }
    return n;
  } catch (const std::exception& e) { return ort::fail(err, e.what()); }
}
void loma_free(loma* x) { delete x; }
