#include "accurate.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "grow.hpp"
#include "parallel.hpp"
namespace accurate {
namespace {

struct M2 { double a, b, c, d; };  // row by row
double det(const M2& x) { return x.a * x.d - x.b * x.c; }
M2 inverse(const M2& x) { const double e = det(x); return {x.d / e, -x.b / e, -x.c / e, x.a / e}; }

}  // namespace

void grow_matches(const dash::Extractor& E0, const dash::Extractor& E1, const Photo& p0, const Photo& p1, const dash::PairResult& r, int most, bool same, std::vector<Match>& m) {
  const int n = (int)m.size(), th = E0.prm.threads; if (n < 8 || r.k[0].empty() || r.k[1].empty()) return;
  std::vector<float> x, y, ratio, conf(n); std::vector<int> self(n); for (int i = 0; i < n; i++) { x.push_back(m[i].x0); x.push_back(m[i].y0); y.push_back(m[i].x1); y.push_back(m[i].y1); ratio.push_back(m[i].ratio); self[i] = i; }
  std::vector<core::LocalMap> maps; const std::vector<uint8_t> yes(n, 1);
  if (same && !r.maps.empty()) { maps = r.maps; std::fill(conf.begin(), conf.end(), 1.f); } else  // AdaLAM has judged these very matches
  core::adalam(x.data(), y.data(), n, self.data(), ratio.data(), yes.data(), nullptr, nullptr, nullptr, nullptr, (float)p0.w * p0.h, (float)p1.w * p1.h, core::AdalamParams(), th, conf.data(), &maps);
  auto area = [](const float* A) { return A[0] * A[3] - A[1] * A[2]; };
  maps.erase(std::remove_if(maps.begin(), maps.end(), [&](const core::LocalMap& q) { return !(area(q.A) > 1e-3f); }), maps.end()); if (maps.empty()) return;
  std::vector<float> at, k[2], xy; for (const auto& q : maps) { at.push_back(q.p[0]); at.push_back(q.p[1]); }
  for (int s = 0; s < 2; s++) for (const auto& q : r.k[s]) { k[s].push_back(q.x); k[s].push_back(q.y); k[s].push_back(q.sigma); if (!s) { xy.push_back(q.x); xy.push_back(q.y); } }
  std::vector<int> map(n), key(n); dash::closest(at.data(), (int)maps.size(), x.data(), n, th, map.data()); dash::closest(xy.data(), (int)r.k[0].size(), x.data(), n, th, key.data());
  std::vector<float> A(4 * (size_t)n), size(n), z(2 * (size_t)n), before(n), after(n); for (int i = 0; i < n; i++) { std::memcpy(&A[4 * (size_t)i], maps[map[i]].A, 16); size[i] = r.k[0][key[i]].sigma; }
  dash::align(E0, E1, x.data(), y.data(), size.data(), A.data(), n, {10, .4f, 1.f, 12, .01f}, th, z.data(), before.data(), after.data());
  std::vector<uint8_t> seed(n); int seeds = 0, sure = 0;
  for (int i = 0; i < n; i++) { const bool good = after[i] > .7f && after[i] >= before[i] && std::hypot(z[2 * i] - y[2 * i], z[2 * i + 1] - y[2 * i + 1]) < std::max(3.f, 1.5f * size[i] * std::sqrt(area(&A[4 * (size_t)i])));
    if (good) { y[2 * i] = z[2 * i]; y[2 * i + 1] = z[2 * i + 1]; } seed[i] = good && conf[i] > 0; seeds += seed[i]; sure += conf[i] > 0; }
  for (int i = 0; i < n; i++) { m[i].x1 = y[2 * i]; m[i].y1 = y[2 * i + 1]; }
  if (seeds < 5) { seeds = sure; for (int i = 0; i < n; i++) seed[i] = conf[i] > 0; }
  if (seeds < 3) return;
  std::vector<float> p, q, F, B; for (int i = 0; i < n; i++) if (seed[i]) { const float* a = &A[4 * (size_t)i]; const M2 v = inverse({a[0], a[1], a[2], a[3]});
    for (int d = 0; d < 2; d++) { p.push_back(x[2 * i + d]); q.push_back(y[2 * i + d]); } F.insert(F.end(), a, a + 4); for (double e : {v.a, v.b, v.c, v.d}) B.push_back((float)e); }
  dash::GrowParams g; g.most = most; dash::Grown there, here;
  dash::grow(E0, E1, p.data(), q.data(), F.data(), seeds, p.data(), seeds, k[0].data(), (int)r.k[0].size(), g, th, there); dash::grow(E1, E0, q.data(), p.data(), B.data(), seeds, q.data(), seeds, k[1].data(), (int)r.k[1].size(), g, th, here);
  for (size_t i = 0; i < there.id.size(); i++) { const auto& a = r.k[0][there.id[i]]; m.push_back({a.x, a.y, there.y[2 * i], there.y[2 * i + 1], 1.f, there.id[i], -1, 2}); }
  for (size_t i = 0; i < here.id.size(); i++) { const auto& b = r.k[1][here.id[i]]; m.push_back({here.y[2 * i], here.y[2 * i + 1], b.x, b.y, 1.f, -1, here.id[i], 2}); }
}
}  // namespace accurate
