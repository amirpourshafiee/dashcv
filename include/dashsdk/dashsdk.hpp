// C++17 wrapper of dashsdk.h. Header only: it compiles into your program, so the library's binary interface stays plain C.
#pragma once
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "dashsdk.h"
namespace dashsdk {

struct Error : std::runtime_error {
  dashsdk_status status;
  explicit Error(dashsdk_status s) : std::runtime_error(std::string("dashsdk: ") + dashsdk_status_text(s)), status(s) {}
};
inline void check(dashsdk_status s) { if (s != DASHSDK_OK) throw Error(s); }

struct Config : dashsdk_config { Config() { check(dashsdk_config_init(this, sizeof(dashsdk_config))); }
  static Config embedded() { Config c; check(dashsdk_config_embedded(&c)); return c; }  // for devices without a graphics or neural chip
};

template <class T> struct Span { const T* first; size_t n; const T* begin() const { return first; } const T* end() const { return first + n; } size_t size() const { return n; } const T& operator[](size_t i) const { return first[i]; } };

class Features {
 public:
  Features() = default;
  explicit Features(dashsdk_features* p) : p_(p) {}
  Span<dashsdk_keypoint> keypoints() const { return {dashsdk_features_keypoints(p_.get()), size()}; }
  const int8_t* descriptor(size_t i) const { return dashsdk_features_descriptors(p_.get()) + i * descriptor_size(); }
  size_t descriptor_size() const { return dashsdk_features_descriptor_size(p_.get()); }
  size_t size() const { return dashsdk_features_count(p_.get()); }
  const dashsdk_features* get() const { return p_.get(); }
 private:
  struct Del { void operator()(dashsdk_features* p) const { dashsdk_features_free(p); } };
  std::unique_ptr<dashsdk_features, Del> p_;
};

class Matches {
 public:
  Matches() = default;
  explicit Matches(dashsdk_matches* p) : p_(p) {}
  Span<dashsdk_match> all() const { return {dashsdk_matches_data(p_.get()), size()}; }
  Span<dashsdk_point_pair> points() const { return {dashsdk_matches_points(p_.get()), size()}; }
  size_t size() const { return dashsdk_matches_count(p_.get()); }
  float rotation() const { return dashsdk_matches_rotation(p_.get()); }
  float rotation_support() const { return dashsdk_matches_rotation_support(p_.get()); }
  const dashsdk_matches* get() const { return p_.get(); }
 private:
  struct Del { void operator()(dashsdk_matches* p) const { dashsdk_matches_free(p); } };
  std::unique_ptr<dashsdk_matches, Del> p_;
};

struct Pair { Features a, b; Matches matches; };

class Matcher {
 public:
  explicit Matcher(const dashsdk_config& config = Config()) { dashsdk_context* c = nullptr; check(dashsdk_context_new(&config, &c)); p_.reset(c); }
  Matcher(const dashsdk_config& config, const void* model, size_t size) { dashsdk_context* c = nullptr; check(dashsdk_context_new_with_model(&config, model, size, &c)); p_.reset(c); }
  Features extract(const dashsdk_image& image, float rotation = 0) { dashsdk_features* f = nullptr; check(dashsdk_extract(p_.get(), &image, rotation, &f)); return Features(f); }
  Features extract_any_rotation(const dashsdk_image& image) { dashsdk_features* f = nullptr; check(dashsdk_extract_any_rotation(p_.get(), &image, &f)); return Features(f); }
  Matches match(const Features& a, const Features& b) { dashsdk_matches* m = nullptr; check(dashsdk_match_features(p_.get(), a.get(), b.get(), &m)); return Matches(m); }
  // Any rotation between the photos.
  Pair match(const dashsdk_image& a, const dashsdk_image& b) { return run(a, b, nullptr); }
  Pair match(const dashsdk_image& a, const dashsdk_image& b, float rotation) { return run(a, b, &rotation); }
 private:
  struct Del { void operator()(dashsdk_context* p) const { dashsdk_context_free(p); } };
  std::unique_ptr<dashsdk_context, Del> p_;
  Pair run(const dashsdk_image& a, const dashsdk_image& b, const float* r) {
    dashsdk_matches* m = nullptr; dashsdk_features *x = nullptr, *y = nullptr; check(dashsdk_match_images(p_.get(), &a, &b, r, &m, &x, &y)); return {Features(x), Features(y), Matches(m)}; }
};

// Many photos, to find those that show the same place. See dashsdk_index_new.
class Index {
 public:
  Index() { dashsdk_index* i = nullptr; check(dashsdk_index_new(&i)); p_.reset(i); }
  int add(const Features& f, int most = 250) { int32_t n = 0; check(dashsdk_index_add(p_.get(), f.get(), most, &n)); return n; }
  std::vector<dashsdk_place> find(const Features& f, size_t most = 5, int voters = 250, int before = -1) const {
    std::vector<dashsdk_place> v(most); size_t n = 0; check(dashsdk_index_find(p_.get(), f.get(), voters, before, v.data(), most, &n)); v.resize(n); return v; }
  size_t size() const { return dashsdk_index_count(p_.get()); }
 private:
  struct Del { void operator()(dashsdk_index* p) const { dashsdk_index_free(p); } };
  std::unique_ptr<dashsdk_index, Del> p_;
};
}  // namespace dashsdk
