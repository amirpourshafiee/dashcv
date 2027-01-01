// Tests of the library through its public interface only, so that they run against exactly what a user gets. No test framework: this file has to
// build for phones and boards as well.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <string>
#include <thread>
#include "../tools/scene.hpp"
extern "C" int c_can_use_it(void);
static int failed = 0;
static bool quick = false;  // --quick: small photos, for emulators, which are hundreds of times slower
static int few() { return quick ? 40 : 200; }
#define CHECK(x) do { if (!(x)) { std::printf("  FAILED %s:%d: %s\n", __FILE__, __LINE__, #x); failed++; } } while (0)
using namespace dashsdk;

static bool same(const Matches& a, const Matches& b) { return a.size() == b.size() && (!a.size() || !std::memcmp(a.all().begin(), b.all().begin(), a.size() * sizeof(dashsdk_match))); }
static bool same(const Features& a, const Features& b, bool angles = true) {
  if (a.size() != b.size() || a.descriptor_size() != b.descriptor_size()) return false;
  for (size_t i = 0; i < a.size(); i++) { auto x = a.keypoints()[i], y = b.keypoints()[i]; if (!angles) x.angle = y.angle = 0; if (std::memcmp(&x, &y, sizeof x)) return false; }
  return !a.size() || !std::memcmp(a.descriptor(0), b.descriptor(0), a.size() * a.descriptor_size());
}
static const scene::Photo& photo() { static const auto p = quick ? scene::make(280, 220, 7, 330) : scene::make(800, 600); return p; }

static void accuracy() {
  for (double angle : {0., .3, 1.5707963, 3.0, -2.2}) for (double scale : {1., .7}) {
    if (quick && scale == (angle > 1 ? 1 : .7)) continue;
    const auto w = scene::turn(photo(), angle, scale); const auto b = scene::warp(photo(), w); Matcher m; const auto r = m.match(photo().image(), b.image());
    const int good = scene::correct(r, w, 3), n = (int)r.matches.size(); std::printf("  turned %5.2f, scaled %.1f: %d of %d correct\n", angle, scale, good, n);
    CHECK(n > few()); CHECK(good > .95 * n); CHECK(std::fabs(std::remainder(r.matches.rotation() - angle, 6.283185307)) < .1); CHECK(r.matches.rotation_support() > .3f);
    for (auto& x : r.matches.all()) CHECK(r.a.keypoints()[x.a].kind == r.b.keypoints()[x.b].kind);
  }
}
static void options() {
  const auto w = scene::turn(photo(), .2, .85); const auto b = scene::warp(photo(), w);
  std::vector<std::function<void(Config&)>> set = {[](Config& c) { c.consistent = 0; }, [](Config& c) { c.fast = 1; }, [](Config& c) { c.saddles = 1; }, [](Config& c) { c.max_keypoints = 500; }, [](Config& c) { c.max_keypoints = 0; }};
  for (auto& f : set) { Config c; f(c); Matcher m(c); const auto r = m.match(photo().image(), b.image()); CHECK((int)r.matches.size() > few() / 4); CHECK(scene::correct(r, w, 3) > .9 * r.matches.size()); if (c.max_keypoints) CHECK((int)r.a.size() <= c.max_keypoints); }
}
// Extracting once per photo and matching later must give what matching the photos directly gives: the COLMAP plugin depends on it.
static void two_ways() {
  const float angle = .4f; const auto b = scene::warp(photo(), scene::turn(photo(), angle, .9));
  for (int consistent : {0, 1}) for (int fast : {0, 1}) { Config c; c.consistent = consistent; c.fast = fast; Matcher m(c);
    const auto direct = m.match(photo().image(), b.image(), angle); const auto fa = m.extract(photo().image()), fb = m.extract(b.image(), angle);
    CHECK(same(direct.a, fa)); CHECK(same(direct.b, fb)); CHECK(same(direct.matches, m.match(fa, fb))); CHECK((int)direct.matches.size() > few());
    CHECK(m.match(photo().image(), b.image()).b.size() == fb.size());
    const auto found = m.match(photo().image(), b.image()); Features upright = m.extract(b.image()); bool places = found.b.size() == upright.size();  // numbers do not depend on the rotation
    for (size_t i = 0; places && i < upright.size(); i++) places = found.b.keypoints()[i].x == upright.keypoints()[i].x && found.b.keypoints()[i].y == upright.keypoints()[i].y;
    CHECK(places); }
}
static void repeatable() {
  const auto b = scene::warp(photo(), scene::turn(photo(), .4, .9)); Config one; one.threads = 1; const auto want = Matcher(one).match(photo().image(), b.image());
  for (int t : {2, 3, quick ? 4 : 8}) { Config c; c.threads = t; Matcher m(c); for (int again = 0; again < 2; again++) { const auto r = m.match(photo().image(), b.image()); CHECK(same(r.a, want.a)); CHECK(same(r.b, want.b)); CHECK(same(r.matches, want.matches)); } }
  std::vector<std::thread> all; std::vector<int> ok(4, 0);  // contexts used at the same time
  for (int i = 0; i < 4; i++) all.emplace_back([&, i] { Config c; c.threads = 2; const auto r = Matcher(c).match(photo().image(), b.image()); ok[i] = same(r.matches, want.matches) && same(r.b, want.b); });
  for (auto& t : all) t.join();
  for (int x : ok) CHECK(x);
}
static void strides_and_sizes() {
  const auto& p = photo(); std::vector<uint8_t> wide((size_t)(p.w + 37) * p.h, 99); for (int y = 0; y < p.h; y++) std::memcpy(&wide[(size_t)y * (p.w + 37)], &p.px[(size_t)y * p.w], p.w);
  const dashsdk_image gaps{wide.data(), p.w, p.h, p.w + 37}; Matcher m; CHECK(same(m.extract(gaps), m.extract(p.image()))); CHECK(same(m.match(gaps, p.image()).matches, m.match(p.image(), p.image()).matches));
  for (int w : {32, 33, 47, 200}) for (int h : {32, 35, 129}) { const auto q = scene::make(w, h, 3, 60); CHECK(m.match(q.image(), q.image()).matches.size() <= m.extract(q.image()).size()); }
  const scene::Photo flat{200, 100, std::vector<uint8_t>(20000, 50)}; CHECK(m.extract(flat.image()).size() == 0);  // nothing to see
  CHECK(m.match(flat.image(), p.image()).matches.size() == 0); CHECK(m.match(m.extract(flat.image()), m.extract(p.image())).size() == 0); CHECK(m.match(m.extract(p.image()), m.extract(flat.image())).size() == 0);
}
// grow gives points; those that are keypoints keep their numbers.
static void accurate() {
  const auto w = scene::turn(photo(), .3, .95, .5); const auto b = scene::warp(photo(), w); size_t plain = 0, found[3] = {0, 0, 0}; double typical[2] = {0, 0};
  { Config c; c.reserved = 1; dashsdk_context* x = nullptr; CHECK(dashsdk_context_new(&c, &x) == DASHSDK_BAD_ARGUMENT && !x); }
  for (int grow : {0, 1}) {
    Config c; c.grow = grow; Matcher m(c); const auto r = m.match(photo().image(), b.image()); const int n = (int)r.matches.size(), good = scene::correct(r, w, 3); std::vector<double> d; found[1] = found[2] = 0;
    for (int i = 0; i < n; i++) { const auto p = r.matches.points()[i]; const auto t = r.matches.all()[i]; found[p.origin]++; if (!p.origin) d.push_back(scene::off(p, w)); CHECK(p.ratio == t.ratio);
      CHECK(t.a >= 0 || t.b >= 0); CHECK(p.origin || (t.a >= 0 && t.b >= 0)); if (p.origin == 2) CHECK((t.a < 0) != (t.b < 0));
      if (t.a >= 0) { CHECK(t.a < (int)r.a.size()); CHECK(r.a.keypoints()[t.a].x == p.xa && r.a.keypoints()[t.a].y == p.ya); }
      if (t.b >= 0) { CHECK(t.b < (int)r.b.size()); if (!grow || p.origin == 2) CHECK(r.b.keypoints()[t.b].x == p.xb && r.b.keypoints()[t.b].y == p.yb); } }
    std::printf("  grow %d: %d of %d correct, %d grown\n", grow, good, n, (int)found[2]);
    CHECK(n > few() / 4); CHECK(good > (grow ? .95 : .85) * n);  // blobs of squeezed shapes sit less exactly
    CHECK(!found[1]); CHECK(grow ? found[2] > 0 : !found[2]); if (!grow) plain = n; else CHECK(n > (int)plain);
    std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end()); typical[grow] = d[d.size() / 2];
    Config one = c; one.threads = 1; const auto again = Matcher(one).match(photo().image(), b.image()); CHECK(again.matches.size() == r.matches.size() && !std::memcmp(again.matches.points().begin(), r.matches.points().begin(), n * sizeof(dashsdk_point_pair)));
    CHECK(same(m.match(photo().image(), b.image()).matches, r.matches));  // nothing is left over from the photos before
    if (grow) { dashsdk_context* x = nullptr; CHECK(dashsdk_context_new(&c, &x) == DASHSDK_OK); dashsdk_matches* o = nullptr; CHECK(dashsdk_match_features(x, r.a.get(), r.b.get(), &o) == DASHSDK_NEEDS_PHOTOS && !o); dashsdk_context_free(x); }
  }
  std::printf("  typical error %.3f px, with growing %.3f px\n", typical[0], typical[1]); CHECK(typical[1] < typical[0]);
  Config c; c.grow = 30; const auto r = Matcher(c).match(photo().image(), b.image()); int grown = 0; for (auto& p : r.matches.points()) grown += p.origin == 2; CHECK(grown > 0 && grown <= 60);  // the limit is per photo
  c.grow = 1; Matcher m(c); const scene::Photo flat{200, 100, std::vector<uint8_t>(20000, 50)}; const auto other = scene::make(300, 200, 99, 300);  // nothing to find, and nothing in common
  CHECK(m.match(flat.image(), photo().image()).matches.size() == 0); CHECK(m.match(photo().image(), flat.image()).matches.size() == 0); CHECK(m.match(flat.image(), flat.image()).matches.size() == 0); m.match(other.image(), photo().image());
  for (int s : {32, 47, 60}) { const auto q = scene::make(s, s + 3, 3, 40); m.match(q.image(), q.image()); }
}
// Strongest first, and an index of photos that finds the one with the same place.
static void places() {
  Matcher m; const auto f = m.extract(photo().image()), o = m.extract_any_rotation(photo().image()); CHECK(o.size() == f.size());
  for (size_t i = 1; i < f.size(); i++) CHECK(f.keypoints()[i - 1].response >= f.keypoints()[i].response);
  dashsdk::Index x, y; CHECK(x.find(f).empty()); std::vector<dashsdk::Features> all;
  for (int i = 0; i < 12; i++) { const auto q = scene::make(300, 240, 200 + i, 300); all.push_back(m.extract(q.image())); CHECK(x.add(all.back()) == i); }
  CHECK(x.add(m.extract(scene::Photo{200, 100, std::vector<uint8_t>(20000, 50)}.image())) == 12); CHECK(x.size() == 13);  // a photo without features keeps its number
  for (int i = 0; i < 12; i++) { const auto r = x.find(all[i], 3); CHECK(!r.empty() && r[0].photo == i && r[0].votes > 100); for (size_t k = 1; k < r.size(); k++) CHECK(r[k].votes <= r[k - 1].votes);
    for (const auto& p : x.find(all[i], 5, 250, i)) CHECK(p.photo < i); }
  CHECK(x.find(all[3], 0).empty()); CHECK(x.find(all[3], 5, 250, 0).empty()); CHECK(x.find(all[3], 1, 50)[0].votes <= 50);
  const auto turned = scene::warp(photo(), scene::turn(photo(), 2.5, 1, 1)); y.add(m.extract_any_rotation(scene::make(300, 240, 5, 300).image())); y.add(o); const auto r = y.find(m.extract_any_rotation(turned.image()), 1); CHECK(r.size() == 1 && r[0].photo == 1);
  dashsdk_index* i = nullptr; size_t n = 9; CHECK(dashsdk_index_new(nullptr) == DASHSDK_BAD_ARGUMENT); CHECK(dashsdk_index_new(&i) == DASHSDK_OK); CHECK(dashsdk_index_add(i, nullptr, 0, nullptr) == DASHSDK_BAD_ARGUMENT); CHECK(dashsdk_index_add(i, f.get(), -1, nullptr) == DASHSDK_BAD_ARGUMENT); CHECK(dashsdk_index_add(i, f.get(), 0, nullptr) == DASHSDK_OK);
  CHECK(dashsdk_index_find(i, f.get(), 0, -2, nullptr, 0, &n) == DASHSDK_BAD_ARGUMENT && n == 0); CHECK(dashsdk_index_find(i, f.get(), 0, -1, nullptr, 3, &n) == DASHSDK_BAD_ARGUMENT); CHECK(dashsdk_index_find(i, f.get(), 0, -1, nullptr, 0, nullptr) == DASHSDK_BAD_ARGUMENT);
  dashsdk_index_free(i); dashsdk_index_free(nullptr); CHECK(dashsdk_index_count(nullptr) == 0);
}
static void mistakes() {
  dashsdk_context* c = nullptr; Config k; const auto im = photo().image(); dashsdk_features* f = nullptr; dashsdk_matches* m = nullptr; const float nan = std::numeric_limits<float>::quiet_NaN();
  CHECK(dashsdk_context_new(nullptr, nullptr) == DASHSDK_BAD_ARGUMENT); CHECK(dashsdk_config_init(nullptr, sizeof k) == DASHSDK_BAD_ARGUMENT); CHECK(dashsdk_config_init(&k, 8) == DASHSDK_BAD_ARGUMENT);
  std::vector<std::function<void(Config&)>> bad = {[](Config& x) { x.max_keypoints = -1; }, [](Config& x) { x.ratio = 0; }, [](Config& x) { x.ratio = 1.5f; }, [&](Config& x) { x.threshold = nan; }, [](Config& x) { x.threshold = 0; }, [](Config& x) { x.votes = 0; }, [](Config& x) { x.threads = -1; }, [](Config& x) { x.grow = -1; }, [](Config& x) { x.struct_size = 4; }};
  for (auto& b : bad) { Config x; b(x); CHECK(dashsdk_context_new(&x, &c) == DASHSDK_BAD_ARGUMENT); CHECK(!c); }
  CHECK(dashsdk_context_new(nullptr, &c) == DASHSDK_OK);
  for (dashsdk_image i : {dashsdk_image{nullptr, 100, 100, 0}, {im.data, 31, 100, 0}, {im.data, 100, 31, 0}, {im.data, 100, 100, 99}, {im.data, 40000, 100, 0}, {im.data, 32768, 32768, 0}, {im.data, -5, 100, 0}, {im.data, 100, 100, -100}}) {
    CHECK(dashsdk_extract(c, &i, 0, &f) == DASHSDK_BAD_IMAGE); CHECK(!f); CHECK(dashsdk_match_images(c, &im, &i, nullptr, &m, nullptr, nullptr) == DASHSDK_BAD_IMAGE); CHECK(!m); }
  CHECK(dashsdk_extract(nullptr, &im, 0, &f) == DASHSDK_BAD_ARGUMENT); CHECK(dashsdk_extract(c, &im, nan, &f) == DASHSDK_BAD_ARGUMENT); CHECK(dashsdk_extract(c, nullptr, 0, &f) == DASHSDK_BAD_ARGUMENT); CHECK(dashsdk_match_features(c, nullptr, nullptr, &m) == DASHSDK_BAD_ARGUMENT);
  CHECK(dashsdk_match_images(c, &im, &im, &nan, &m, nullptr, nullptr) == DASHSDK_BAD_ARGUMENT);
  dashsdk_context_free(c); dashsdk_context_free(nullptr); dashsdk_features_free(nullptr); dashsdk_matches_free(nullptr); CHECK(dashsdk_features_count(nullptr) == 0); CHECK(dashsdk_matches_count(nullptr) == 0);
  for (int s = 0; s <= 8; s++) CHECK(std::strcmp(dashsdk_status_text((dashsdk_status)s), "unknown status")); CHECK(!std::strcmp(dashsdk_status_text((dashsdk_status)99), "unknown status"));
}
// A program built against a later header with more fields, and its config memory, must work with this library.
static void other_callers() {
  struct Later { dashsdk_config c; int32_t extra[4]; } x; std::memset(&x, 1, sizeof x); CHECK(dashsdk_config_init(&x.c, sizeof x) == DASHSDK_OK); CHECK(x.c.struct_size == sizeof x); CHECK(x.extra[3] == 0); CHECK(x.c.votes == 2048);
  dashsdk_context* c = nullptr; CHECK(dashsdk_context_new(&x.c, &c) == DASHSDK_OK); dashsdk_context_free(c);
  // And one built against the first header, which ended at `threads`: what lies behind its config must neither be read nor written.
  std::memset(&x, 1, sizeof x); CHECK(dashsdk_config_init(&x.c, 36) == DASHSDK_OK); CHECK(x.c.struct_size == 36 && x.c.reserved == 0x01010101 && x.c.grow == 0x01010101);
  CHECK(dashsdk_context_new(&x.c, &c) == DASHSDK_OK); const auto im = photo().image(); dashsdk_matches* m = nullptr; CHECK(dashsdk_match_images(c, &im, &im, nullptr, &m, nullptr, nullptr) == DASHSDK_OK);
  for (size_t i = 0; i < dashsdk_matches_count(m); i++) CHECK(dashsdk_matches_points(m)[i].origin == 0);
  dashsdk_matches_free(m); dashsdk_context_free(c);
}
static void models() {
  std::ifstream f(DASHSDK_MODEL_FILE, std::ios::binary); if (!f) { std::puts("  skipped: no model file on this device"); return; }
  std::vector<char> d((std::istreambuf_iterator<char>(f)), {}); Config k; Matcher own(k, d.data(), d.size()); CHECK(same(own.extract(photo().image()), Matcher().extract(photo().image())));
  dashsdk_context* c = nullptr; auto fails = [&](const std::vector<char>& v) { return dashsdk_context_new_with_model(&k, v.data(), v.size(), &c) == DASHSDK_BAD_MODEL && !c; };
  CHECK(dashsdk_context_new_with_model(&k, nullptr, 0, &c) == DASHSDK_BAD_MODEL);
  for (size_t n : {(size_t)0, (size_t)10, (size_t)24, d.size() - 1}) CHECK(fails(std::vector<char>(d.begin(), d.begin() + n)));
  auto v = d; v[0] = 'X'; CHECK(fails(v)); v = d; v[8] = 100; CHECK(fails(v)); v = d; std::memset(&v[20], 0xff, 4); CHECK(fails(v)); v = d; const float inf = std::numeric_limits<float>::infinity(); std::memcpy(&v[4000], &inf, 4); CHECK(fails(v)); v = d; v.push_back(0); CHECK(fails(v));
  scene::Random r(5); for (int i = 0; i < (quick ? 20 : 300); i++) { v = d; v[(size_t)(r() * 60)] = (char)(r() * 256); c = nullptr; const auto s = dashsdk_context_new_with_model(&k, v.data(), v.size(), &c); CHECK(s == DASHSDK_OK || s == DASHSDK_BAD_MODEL); dashsdk_context_free(c); }  // never a crash
}
int main(int argc, char** argv) {
  quick = argc > 1 && !std::strcmp(argv[1], "--quick");
  std::puts(dashsdk_build_info());
  const std::pair<const char*, void (*)()> all[] = {{"accuracy", accuracy}, {"options", options}, {"two_ways", two_ways}, {"repeatable", repeatable}, {"strides_and_sizes", strides_and_sizes}, {"accurate", accurate}, {"places", places}, {"mistakes", mistakes}, {"other_callers", other_callers}, {"models", models}, {"from C", [] { CHECK(c_can_use_it()); }}};
  for (auto& t : all) { const int was = failed; std::printf("%s\n", t.first); std::fflush(stdout); try { t.second(); } catch (const std::exception& e) { std::printf("  FAILED: %s\n", e.what()); failed++; } std::printf("  %s\n", failed == was ? "ok" : "NOT OK"); }
  std::printf(failed ? "%d checks FAILED\n" : "all passed\n", failed); return failed != 0;
}
