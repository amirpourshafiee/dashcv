#include <cstdint>
#include <cstdio>
#include <vector>
#include <dashsdk/dashsdk.hpp>
int main() {
  const int w = 400, h = 300; uint32_t s = 1; std::vector<uint8_t> world((size_t)(w + 40) * h);  // coarse random squares
  std::vector<uint8_t> tile(100 * 100); for (auto& t : tile) { s = s * 1664525u + 1013904223u; t = (uint8_t)(s >> 24); }
  for (int y = 0; y < h; y++) for (int x = 0; x < w + 40; x++) world[(size_t)y * (w + 40) + x] = tile[(size_t)(y / 9) * 100 + x / 9];
  dashsdk_image a{world.data(), w, h, w + 40}, b{world.data() + 40, w, h, w + 40};  // the second view is 40 pixels further right
  dashsdk::Matcher matcher; const auto r = matcher.match(a, b); int good = 0;
  for (auto m : r.matches.all()) { const float d = r.a.keypoints()[m.a].x - r.b.keypoints()[m.b].x; good += d > 39 && d < 41; }
  std::printf("%s\n%d of %d matches moved by 40 pixels\n", dashsdk_build_info(), good, (int)r.matches.size()); return good > 50 ? 0 : 1;
}
