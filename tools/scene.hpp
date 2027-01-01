// Made-up photos with a known answer, for the self test and the tests: no image files, and nothing to license.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include "dashsdk/dashsdk.hpp"
namespace scene {
struct Photo { int w, h; std::vector<uint8_t> px; dashsdk_image image() const { return {px.data(), w, h, 0}; } };
struct Random { uint32_t s; explicit Random(uint32_t seed) : s(seed) {} double operator()() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s / 4294967296.0; } };
// Overlapping soft-edged ellipses of all sizes.
inline Photo make(int w, int h, uint32_t seed = 7, int n = 2500) {
  Random r(seed); std::vector<float> f((size_t)w * h, 128);
  for (int i = 0; i < n; i++) {
    const double x = r() * w, y = r() * h, a = 2 + 38 * std::pow(r(), 4), b = a * (.35 + .65 * r()), t = r() * 3.14159, v = 20 + 215 * r(), c = std::cos(t), s = std::sin(t); const int R = (int)a + 3;
    for (int j = std::max(0, (int)y - R); j < std::min(h, (int)y + R); j++) for (int k = std::max(0, (int)x - R); k < std::min(w, (int)x + R); k++) {
      const double u = (k - x) * c + (j - y) * s, q = (j - y) * c - (k - x) * s, d = (1 - std::sqrt(u * u / (a * a) + q * q / (b * b))) * b; const float m = (float)std::min(1., std::max(0., d + .5));
      float& p = f[(size_t)j * w + k]; p += m * (float)(v - p); }
  }
  Photo p{w, h, std::vector<uint8_t>(f.size())}; for (size_t i = 0; i < f.size(); i++) p.px[i] = (uint8_t)std::min(255., std::max(0., f[i] + 6 * r() - 3 + .5)); return p;
}
// Affine map: where a pixel of the first photo lands in the second.
struct Warp { double a, b, c, d, tx, ty; int w, h; void operator()(double x, double y, double& u, double& v) const { u = a * x + b * y + tx; v = c * x + d * y + ty; } };
// The photo keeps its centre and size. squeeze < 1 presses it together along its own x axis first, as when a wall is seen from the side.
inline Warp turn(const Photo& p, double angle, double scale, double squeeze = 1) {
  const double c = std::cos(angle) * scale, s = std::sin(angle) * scale, x = (p.w - 1) / 2., y = (p.h - 1) / 2., q = squeeze; return {c * q, -s, s * q, c, x - c * q * x + s * y, y - s * q * x - c * y, p.w, p.h}; }
inline Photo warp(const Photo& p, const Warp& m) {
  Photo o{m.w, m.h, std::vector<uint8_t>((size_t)m.w * m.h, 128)}; const double e = m.a * m.d - m.b * m.c;
  for (int v = 0; v < m.h; v++) for (int u = 0; u < m.w; u++) { const double a = u - m.tx, b = v - m.ty, x = (m.d * a - m.b * b) / e, y = (m.a * b - m.c * a) / e; if (x < 0 || y < 0 || x >= p.w - 1 || y >= p.h - 1) continue;
    const int i = (int)x, j = (int)y; const double f = x - i, g = y - j; const uint8_t* q = &p.px[(size_t)j * p.w + i]; o.px[(size_t)v * m.w + u] = (uint8_t)((1 - g) * ((1 - f) * q[0] + f * q[1]) + g * ((1 - f) * q[p.w] + f * q[p.w + 1]) + .5); }
  return o;
}
inline double off(const dashsdk_point_pair& p, const Warp& w) { double u, v; w(p.xa, p.ya, u, v); return std::hypot(u - p.xb, v - p.yb); }
inline int correct(const dashsdk::Matches& m, const Warp& w, double px) { int n = 0; for (auto& p : m.points()) n += off(p, w) <= px; return n; }
inline int correct(const dashsdk::Pair& r, const Warp& w, double px) { return correct(r.matches, w, px); }
}  // namespace scene
