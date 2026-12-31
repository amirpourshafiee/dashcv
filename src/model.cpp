#include "model.hpp"
#include <cmath>
#include <cstring>
bool read_model(const void* data, size_t size, dash::Model& m) {
  const auto* p = (const unsigned char*)data; uint32_t h[4];
  if (!p || size < 28 || std::memcmp(p, "DASHMDL1", 8)) return false;
  std::memcpy(h, p + 8, 16);
  const size_t supports = h[0], cells = h[1], cart = h[2], dim = h[3], area = dash::P * dash::P;
  // Limits keep every product small. A descriptor has at most 248 numbers, so that match_fast.cpp can count in bytes.
  if (!supports || supports > 8 || !cells || cells > 64 || cart > cells || !dim || dim > 248) return false;
  const size_t raw = supports * cells * dash::NO, n = 1 + supports + cells * area + raw + dim * raw;
  if (size != 24 + 4 * n) return false;
  std::vector<float> v(n); std::memcpy(v.data(), p + 24, 4 * n);
  // Bit test: this file is compiled with -ffast-math, where isfinite is always true.
  for (float x : v) { uint32_t b; std::memcpy(&b, &x, 4); if ((b & 0x7f800000u) == 0x7f800000u) return false; }
  const float* q = v.data(); dash::Model o; o.mag_power = *q++;
  if (o.mag_power != 1.f && o.mag_power != .5f) return false;  // the only two the descriptor code has
  o.support.assign(q, q + supports); q += supports; for (float s : o.support) if (!(s > .1f && s < 1000)) return false;
  o.cells = (int)cells; o.cart_cells = (int)cart; o.out_dim = (int)dim;
  o.pool.assign(q, q + cells * area); q += cells * area; o.mean.assign(q, q + raw); q += raw; o.proj.assign(q, q + dim * raw);
  o.index_pool(); o.round_projection(); m = std::move(o); return true;
}
