// The C interface. Everything that can throw runs inside guard().
#define DASHSDK_BUILD 1
#include "dashsdk/dashsdk.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "accurate.hpp"
#include "chip.hpp"
#include "cpu.hpp"
#include "model.hpp"
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

struct dashsdk_context { dash::Extractor e[2]; 
  float ratio; int votes; bool consistent, adaptive; int grow; };
struct dashsdk_features { std::vector<dashsdk_keypoint> k; std::vector<int> kind; std::vector<int8_t> d; int dim = 0, w = 0, h = 0; float rotation = 0; };
struct dashsdk_matches { std::vector<dashsdk_match> m; std::vector<dashsdk_point_pair> p; float rotation = 0, support = 1; };

struct dashsdk_index { core::FastIndex all{0}; std::vector<int> owner, kind; int photos = 0; };

namespace {
constexpr float NORM2 = 512.f * 512.f;  // squared length of every 8-bit descriptor
constexpr size_t FIRST_CONFIG = 36;     // size of dashsdk_config up to `threads`: the smallest there will ever be
static_assert(sizeof(dashsdk_config) == 52 && offsetof(dashsdk_config, reserved) == FIRST_CONFIG, "fields may only be added at the end");
static_assert(sizeof(dashsdk_keypoint) == 24 && sizeof(dashsdk_match) == 12 && sizeof(dashsdk_point_pair) == 24 && sizeof(dashsdk_place) == 8, "part of the binary interface");

template <class F> dashsdk_status guard(F f) {
  try { return f(); } catch (const std::bad_alloc&) { return DASHSDK_NO_MEMORY; } catch (const std::length_error&) { return DASHSDK_NO_MEMORY; } catch (...) { return DASHSDK_INTERNAL; }
}
bool finite(float x) { uint32_t b; std::memcpy(&b, &x, 4); return (b & 0x7f800000u) != 0x7f800000u; }

dashsdk_config defaults() { return {(uint32_t)sizeof(dashsdk_config), 8192, .004f, .8f, 2048, 1, 0, 0, 0, 0, 0, 0, 0}; }

bool good(const dashsdk_image* i) {
  if (!i || !i->data) return false;
  const int s = i->stride ? i->stride : i->width;
  return i->width >= 32 && i->height >= 32 && i->width <= 32768 && i->height <= 32768 && (int64_t)i->width * i->height <= (1 << 28) && s >= i->width;
}
// Rows without gaps, which match_pair needs. Copies only when there are gaps.
const uint8_t* packed(const dashsdk_image& i, std::vector<uint8_t>& own) {
  if (!i.stride || i.stride == i.width) return i.data;
  own.resize((size_t)i.width * i.height); for (int y = 0; y < i.height; y++) std::memcpy(&own[(size_t)y * i.width], i.data + (size_t)y * i.stride, i.width);
  return own.data();
}
// The detector goes over the photo octave by octave. Callers get the strongest first, so that "the first n" are the best n. order: see strongest().
dashsdk_features* wrap(const std::vector<dash::KeyPoint>& found, const std::vector<int8_t>& desc, int dim, const dashsdk_image& im, float rotation, const std::vector<int>& order) {
  std::vector<dash::KeyPoint> k; std::vector<int8_t> d(desc.size()); k.reserve(found.size());
  for (size_t i = 0; i < order.size(); i++) { k.push_back(found[order[i]]); std::memcpy(&d[i * dim], &desc[(size_t)order[i] * dim], dim); }
  auto f = std::make_unique<dashsdk_features>(); f->k.reserve(k.size()); f->kind.reserve(k.size());
  for (auto& p : k) { f->k.push_back({p.x, p.y, p.sigma, p.angle, p.response, p.kind}); f->kind.push_back(p.kind); }
  f->d = std::move(d); f->dim = dim; f->w = im.width; f->h = im.height; f->rotation = rotation; return f.release();
}

std::vector<int> strongest(const std::vector<dash::KeyPoint>& k) {
  std::vector<int> o(k.size()); std::iota(o.begin(), o.end(), 0);
  std::stable_sort(o.begin(), o.end(), [&](int a, int b) { const bool s = k[a].kind == 2, t = k[b].kind == 2; return s != t ? t : k[a].response > k[b].response; }); return o;
}

dashsdk_status make(const dashsdk_config* given, const void* model, size_t size, dashsdk_context** out) {
  if (!out) return DASHSDK_BAD_ARGUMENT;
  *out = nullptr;
  if (!cpu::usable()) return DASHSDK_UNSUPPORTED_CPU;
  return guard([&] {
    dashsdk_config c = defaults();
    if (given) {
      if (given->struct_size < FIRST_CONFIG) return DASHSDK_BAD_ARGUMENT;
      std::memcpy(&c, given, std::min<size_t>(given->struct_size, sizeof c));  // an older caller's missing fields keep their defaults
    }
    if (c.reserved || c.max_keypoints < 0 || c.max_keypoints > 1 << 20 || !finite(c.threshold) || !(c.threshold > 0) || !finite(c.ratio) || !(c.ratio > 0 && c.ratio <= 1) || c.votes < 1 || c.votes > 1 << 20 || c.threads < 0 || c.threads > 1024 || c.adaptive < 0 || c.adaptive > 1 << 20 || c.grow < 0 || c.grow > 1 << 20) return DASHSDK_BAD_ARGUMENT;
    dash::Model m; if (!read_model(model, size, m)) return DASHSDK_BAD_MODEL;
    auto x = std::make_unique<dashsdk_context>(); x->ratio = c.ratio; x->votes = c.votes; x->grow = c.grow == 1 ? 2000 : c.grow; x->adaptive = c.adaptive != 0;
    x->consistent = c.consistent != 0 || x->grow;  // growing starts from the neighbourhoods that AdaLAM finds
    for (auto& e : x->e) {
      e.mdl = m; auto& p = e.prm; p.max_keypoints = c.max_keypoints; p.threshold = c.threshold; p.fast = c.fast != 0; if (c.adaptive) p.extra = 1;
      p.threads = c.threads ? c.threads : std::max(1u, std::thread::hardware_concurrency());
      if (c.gpu) { e.chip = chip::Stages::make(e.mdl); if (!e.chip) return DASHSDK_NO_GPU; }
      if (c.saddles) { p.saddles = true; p.saddle_weight = 1e-3f; }  // ranks every saddle behind every blob
    }
#if defined(_WIN32) && !defined(DASHSDK_STATIC)
    // The thread pool lives as long as the process, so its code must too: FreeLibrary would pull it from under waiting threads.
    HMODULE h; GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, (LPCWSTR)(void*)&dashsdk_version, &h);
#endif
    *out = x.release(); return DASHSDK_OK;
  });
}
}  // namespace

extern "C" {
#define STR2(x) #x
#define STR(x) STR2(x)
const char* dashsdk_version(void) { return STR(DASHSDK_VERSION_MAJOR) "." STR(DASHSDK_VERSION_MINOR) "." STR(DASHSDK_VERSION_PATCH); }

const char* dashsdk_status_text(dashsdk_status s) {
  switch (s) {
    case DASHSDK_OK: return "ok";
    case DASHSDK_BAD_ARGUMENT: return "bad argument: a null pointer or a number out of range";
    case DASHSDK_BAD_IMAGE: return "bad image: needs 8-bit gray, 32 to 32768 pixels a side, at most 2^28 in all, stride at least the width";
    case DASHSDK_BAD_MODEL: return "model data is damaged or of an unknown version";
    case DASHSDK_NO_MEMORY: return "out of memory";
    case DASHSDK_UNSUPPORTED_CPU: return "this processor has no AVX2 and FMA";
    case DASHSDK_INTERNAL: return "internal error";
    case DASHSDK_NO_GPU: return "gpu is set, but this device or this build has no graphics chip that the library can use";
    case DASHSDK_NEEDS_PHOTOS: return "grow looks at pixels: match the photos, not their features";
  }
  return "unknown status";
}

const char* dashsdk_build_info(void) {
  if (!cpu::usable()) return "dashsdk " STR(DASHSDK_VERSION_MAJOR) "." STR(DASHSDK_VERSION_MINOR) "." STR(DASHSDK_VERSION_PATCH) ", x86-64: UNSUPPORTED PROCESSOR (no AVX2 and FMA)";
  static const std::string s = [] {
    std::string t = std::string("dashsdk ") + dashsdk_version();
#if defined(DASH_X64)
    t += ", x86-64";
#elif defined(__aarch64__)
    t += ", arm64";
#else
    t += ", other";
#endif
#if defined(__ANDROID__)
    t += ", Android";
#elif defined(_WIN32)
    t += ", Windows";
#elif defined(__APPLE__)
    t += ", Apple";
#elif defined(__linux__)
    t += ", Linux";
#endif
#if defined(__clang__)
    t += ", clang " STR(__clang_major__);
#elif defined(__GNUC__)
    t += ", gcc " STR(__GNUC__);
#endif
    return t + ", matcher " + core::match_kernel() + ", short lists " + core::fast_kernels().front() + ", " + std::to_string(std::thread::hardware_concurrency()) + " cores";
  }();
  return s.c_str();
}

dashsdk_status dashsdk_config_embedded(dashsdk_config* c) {
  if (!c || c->struct_size < sizeof(dashsdk_config)) return DASHSDK_BAD_ARGUMENT;
  c->fast = c->grow = c->adaptive = 1; c->votes = 1024; return DASHSDK_OK;
}
dashsdk_status dashsdk_config_init(dashsdk_config* c, size_t size) {
  if (!c || size < FIRST_CONFIG) return DASHSDK_BAD_ARGUMENT;
  dashsdk_config d = defaults(); const size_t n = size < sizeof d ? size : sizeof d;
  std::memset(c, 0, size); std::memcpy(c, &d, n); c->struct_size = (uint32_t)size; return DASHSDK_OK;
}

dashsdk_status dashsdk_context_new(const dashsdk_config* c, dashsdk_context** out) { return make(c, dashsdk_builtin_model, dashsdk_builtin_model_size, out); }
dashsdk_status dashsdk_context_new_with_model(const dashsdk_config* c, const void* model, size_t size, dashsdk_context** out) { return make(c, model, size, out); }
void dashsdk_context_free(dashsdk_context* c) { delete c; }

dashsdk_status dashsdk_extract(dashsdk_context* c, const dashsdk_image* im, float rotation, dashsdk_features** out) {
  if (!out) return DASHSDK_BAD_ARGUMENT;
  *out = nullptr; if (!c || !im || !finite(rotation)) return DASHSDK_BAD_ARGUMENT;
  if (!good(im)) return DASHSDK_BAD_IMAGE;
  return guard([&] {
    auto& e = c->e[0]; e.prm.upright = true;  // no angle per keypoint: the photo as a whole has one
    auto k = e.detect(im->data, im->width, im->height, im->stride ? im->stride : im->width);
    for (auto& p : k) p.angle = rotation;
    std::vector<int8_t> d(k.size() * e.mdl.out_dim); if (!k.empty()) e.describe_i8(k, d.data());
    *out = wrap(k, d, e.mdl.out_dim, *im, rotation, strongest(k)); return DASHSDK_OK;
  });
}

dashsdk_status dashsdk_extract_any_rotation(dashsdk_context* c, const dashsdk_image* im, dashsdk_features** out) {
  if (!out) return DASHSDK_BAD_ARGUMENT;
  *out = nullptr; if (!c || !im) return DASHSDK_BAD_ARGUMENT;
  if (!good(im)) return DASHSDK_BAD_IMAGE;
  return guard([&] {
    auto& e = c->e[0]; const float peak = e.prm.ori_peak; e.prm.upright = true;
    auto k = e.detect(im->data, im->width, im->height, im->stride ? im->stride : im->width);
    struct Back { float& p; float v; ~Back() { p = v; } } back{e.prm.ori_peak, peak}; e.prm.ori_peak = 2;  // no second angle: one descriptor per keypoint
    k = e.orient(k); std::vector<int8_t> d(k.size() * e.mdl.out_dim); if (!k.empty()) e.describe_i8(k, d.data());
    *out = wrap(k, d, e.mdl.out_dim, *im, 0, strongest(k)); return DASHSDK_OK;
  });
}

dashsdk_status dashsdk_index_new(dashsdk_index** out) { if (!out) return DASHSDK_BAD_ARGUMENT; *out = nullptr; if (!cpu::usable()) return DASHSDK_UNSUPPORTED_CPU; return guard([&] { *out = new dashsdk_index; return DASHSDK_OK; }); }
void dashsdk_index_free(dashsdk_index* x) { delete x; }
size_t dashsdk_index_count(const dashsdk_index* x) { return x ? x->photos : 0; }
dashsdk_status dashsdk_index_add(dashsdk_index* x, const dashsdk_features* f, int32_t most, int32_t* photo) {
  if (!x || !f || most < 0 || (x->all.dim && x->all.dim != f->dim)) return DASHSDK_BAD_ARGUMENT;
  const int n = most ? std::min(most, (int)f->k.size()) : (int)f->k.size();
  if ((int64_t)x->owner.size() + n > INT32_MAX / 2 || x->photos == INT32_MAX) return DASHSDK_BAD_ARGUMENT;
  return guard([&] {
    x->owner.reserve(x->owner.size() + n); x->kind.reserve(x->kind.size() + n);  // so that nothing after `add` can fail
    x->all.dim = f->dim; x->all.add(f->d.data(), n);
    x->owner.insert(x->owner.end(), n, x->photos); x->kind.insert(x->kind.end(), f->kind.begin(), f->kind.begin() + n);
    if (photo) *photo = x->photos;
    x->photos++; return DASHSDK_OK;
  });
}
dashsdk_status dashsdk_index_find(const dashsdk_index* x, const dashsdk_features* f, int32_t voters, int32_t before, dashsdk_place* places, size_t capacity, size_t* count) {
  if (!count) return DASHSDK_BAD_ARGUMENT;
  *count = 0; if (!x || !f || voters < 0 || before < -1 || (capacity && !places) || (x->all.dim && x->all.dim != f->dim)) return DASHSDK_BAD_ARGUMENT;
  return guard([&] {
    const int na = voters ? std::min(voters, (int)f->k.size()) : (int)f->k.size(), nb = before < 0 ? (int)x->owner.size() : (int)(std::lower_bound(x->owner.begin(), x->owner.end(), before) - x->owner.begin());
    if (!na || !nb) return DASHSDK_OK;
    std::vector<int> close; std::vector<float> d; x->all.nearest(f->d.data(), na, nb, close, d);
    std::vector<int> votes(x->photos), order; for (int i = 0; i < na; i++) if (close[i] >= 0 && d[i] < .5f * NORM2 && x->kind[close[i]] == f->kind[i] && !votes[x->owner[close[i]]]++) order.push_back(x->owner[close[i]]);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return votes[a] != votes[b] ? votes[a] > votes[b] : a > b; });  // of equals the newer
    *count = std::min(capacity, order.size()); for (size_t i = 0; i < *count; i++) places[i] = {order[i], votes[order[i]]};
    return DASHSDK_OK;
  });
}

dashsdk_status dashsdk_match_features(dashsdk_context* c, const dashsdk_features* a, const dashsdk_features* b, dashsdk_matches** out) {
  if (!out) return DASHSDK_BAD_ARGUMENT;
  *out = nullptr; if (!c || !a || !b || a->dim != b->dim) return DASHSDK_BAD_ARGUMENT;
  if (c->grow) return DASHSDK_NEEDS_PHOTOS;
  return guard([&] {
    // The last part of dash::match_pair; a test holds the two together.
    auto r = std::make_unique<dashsdk_matches>(); r->rotation = b->rotation - a->rotation;
    const int n = (int)a->k.size(), m = (int)b->k.size(), th = c->e[0].prm.threads; const bool fast = c->e[0].prm.fast;
    if (n && m && c->consistent) {
      std::vector<int> nn; std::vector<float> q, conf(n), p[2], s[2]; std::vector<uint8_t> mu;
      core::nearest_by_kind(a->d.data(), a->kind.data(), n, b->d.data(), b->kind.data(), m, a->dim, NORM2, th, nn, q, mu, fast);
      const dashsdk_features* f[2] = {a, b}; for (int t = 0; t < 2; t++) for (auto& k : f[t]->k) { p[t].push_back(k.x); p[t].push_back(k.y); s[t].push_back(k.scale); }
      core::adalam(p[0].data(), p[1].data(), n, nn.data(), q.data(), mu.data(), s[0].data(), s[1].data(), nullptr, nullptr, (float)a->w * a->h, (float)b->w * b->h, core::AdalamParams(), th, conf.data());
      for (int i = 0; i < n; i++) if (conf[i] > 0 && mu[i]) r->m.push_back({i, nn[i], q[i]});
      if (r->m.size() < 8) r->m.clear();
    }
    if (n && m && r->m.empty()) {
      std::vector<int> i, j; std::vector<float> q; core::match_ratio(a->d.data(), a->kind.data(), n, b->d.data(), b->kind.data(), m, a->dim, NORM2, c->ratio, true, th, i, j, q, fast);
      for (size_t t = 0; t < i.size(); t++) r->m.push_back({i[t], j[t], q[t]});
    }
    r->p.reserve(r->m.size()); for (auto& t : r->m) { const auto &u = a->k[t.a], &v = b->k[t.b]; r->p.push_back({u.x, u.y, v.x, v.y, t.ratio, 0}); }
    *out = r.release(); return DASHSDK_OK;
  });
}

dashsdk_status dashsdk_match_images(dashsdk_context* c, const dashsdk_image* a, const dashsdk_image* b, const float* rotation, dashsdk_matches** out, dashsdk_features** fa, dashsdk_features** fb) {
  if (fa) *fa = nullptr;
  if (fb) *fb = nullptr;
  if (!out) return DASHSDK_BAD_ARGUMENT;
  *out = nullptr; if (!c || !a || !b || (rotation && !finite(*rotation))) return DASHSDK_BAD_ARGUMENT;
  if (!good(a) || !good(b)) return DASHSDK_BAD_IMAGE;
  return guard([&] {
    std::vector<uint8_t> x, y; for (auto& e : c->e) e.prm.upright = false;
    const accurate::Photo pa{packed(*a, x), a->width, a->height}, pb{packed(*b, y), b->width, b->height};
    auto o = dash::match_pair(c->e[0], c->e[1], pa.px, a->width, a->height, pb.px, b->width, b->height, 0, c->ratio, c->votes, !rotation, rotation ? *rotation : 0.f, c->consistent);
    auto r = std::make_unique<dashsdk_matches>(); r->rotation = o.angle; r->support = o.support; 
    std::vector<accurate::Match> m; m.reserve(o.ia.size());
    for (size_t i = 0; i < o.ia.size(); i++) { const auto &u = o.k[0][o.ia[i]], &v = o.k[1][o.ib[i]]; m.push_back({u.x, u.y, v.x, v.y, o.ratio[i], o.ia[i], o.ib[i], 0}); }
    if (c->grow) { if (c->e[0].chip) c->e[0].build_pyramid(pa.px, pa.w, pa.h, pa.w); if (c->e[1].chip) c->e[1].build_pyramid(pb.px, pb.w, pb.h, pb.w); accurate::grow_matches(c->e[0], c->e[1], pa, pb, o, c->grow, c->adaptive && !o.maps.empty(), m); }
    const std::vector<int> order[2] = {strongest(o.k[0]), strongest(o.k[1])}; std::vector<int> rank[2];
    for (int s = 0; s < 2; s++) { rank[s].resize(order[s].size()); for (size_t i = 0; i < order[s].size(); i++) rank[s][order[s][i]] = (int)i; }
    for (auto& t : m) { if (t.a >= 0) t.a = rank[0][t.a]; if (t.b >= 0) t.b = rank[1][t.b]; }
    std::stable_sort(m.begin(), m.end(), [](const accurate::Match& p, const accurate::Match& q) { return p.origin != q.origin ? p.origin < q.origin : !p.origin && p.a < q.a; });
    r->m.reserve(m.size()); r->p.reserve(m.size()); for (auto& t : m) { r->m.push_back({t.a, t.b, t.ratio}); r->p.push_back({t.x0, t.y0, t.x1, t.y1, t.ratio, t.origin}); }
    const int dim = c->e[0].mdl.out_dim; std::unique_ptr<dashsdk_features> u, v;
    if (fa) u.reset(wrap(o.k[0], o.d[0], dim, *a, 0, order[0]));
    if (fb) v.reset(wrap(o.k[1], o.d[1], dim, *b, o.angle, order[1]));
    if (fa) *fa = u.release();
    if (fb) *fb = v.release();
    *out = r.release(); return DASHSDK_OK;
  });
}

size_t dashsdk_features_count(const dashsdk_features* f) { return f ? f->k.size() : 0; }
const dashsdk_keypoint* dashsdk_features_keypoints(const dashsdk_features* f) { return f ? f->k.data() : nullptr; }
const int8_t* dashsdk_features_descriptors(const dashsdk_features* f) { return f ? f->d.data() : nullptr; }
size_t dashsdk_features_descriptor_size(const dashsdk_features* f) { return f ? f->dim : 0; }
void dashsdk_features_free(dashsdk_features* f) { delete f; }
size_t dashsdk_matches_count(const dashsdk_matches* m) { return m ? m->m.size() : 0; }
const dashsdk_match* dashsdk_matches_data(const dashsdk_matches* m) { return m ? m->m.data() : nullptr; }
const dashsdk_point_pair* dashsdk_matches_points(const dashsdk_matches* m) { return m ? m->p.data() : nullptr; }
float dashsdk_matches_rotation(const dashsdk_matches* m) { return m ? m->rotation : 0; }
float dashsdk_matches_rotation_support(const dashsdk_matches* m) { return m ? m->support : 0; }
void dashsdk_matches_free(dashsdk_matches* m) { delete m; }
}
