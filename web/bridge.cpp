// The one call that the web page makes: two gray photos and the settings in, matched places out. One thread: a web page has no others to give.
#include <dashsdk/dashsdk.h>
#include <emscripten/emscripten.h>
#include <cstdlib>
#include <cstring>
#include <vector>

static std::vector<float> out;

extern "C" {

// Returns 0 or a dashsdk_status. rotation_given = 0: the library finds the rotation.
EMSCRIPTEN_KEEPALIVE int dash_run(const uint8_t* a, int wa, int ha, const uint8_t* b, int wb, int hb, int embedded, int grow, int saddles, int max_keypoints, int rotation_given, float rotation) {
  dashsdk_config c;
  dashsdk_status s = dashsdk_config_init(&c, sizeof c);
  if (s == DASHSDK_OK && embedded) s = dashsdk_config_embedded(&c);
  if (s != DASHSDK_OK) return s;
  if (grow) c.grow = 1;
  if (saddles) c.saddles = 1;
  if (max_keypoints) c.max_keypoints = max_keypoints;
  c.threads = 1;
  dashsdk_context* ctx = nullptr;
  if ((s = dashsdk_context_new(&c, &ctx)) != DASHSDK_OK) return s;
  const dashsdk_image ia{a, wa, ha, 0}, ib{b, wb, hb, 0};
  dashsdk_matches* m = nullptr;
  dashsdk_features *fa = nullptr, *fb = nullptr;
  s = dashsdk_match_images(ctx, &ia, &ib, rotation_given ? &rotation : nullptr, &m, &fa, &fb);
  if (s == DASHSDK_OK) {
    const size_t n = dashsdk_matches_count(m), na = dashsdk_features_count(fa), nb = dashsdk_features_count(fb);
    const size_t ka = na < 4000 ? na : 4000, kb = nb < 4000 ? nb : 4000;  // features come strongest first
    // [matches, found in a, found in b, drawn a, drawn b, rotation, support], 4 numbers a match, 4 a keypoint
    out = {(float)n, (float)na, (float)nb, (float)ka, (float)kb, dashsdk_matches_rotation(m), dashsdk_matches_rotation_support(m)};
    const dashsdk_point_pair* p = dashsdk_matches_points(m);
    for (size_t i = 0; i < n; i++) out.insert(out.end(), {p[i].xa, p[i].ya, p[i].xb, p[i].yb});
    for (auto [f, k] : {std::pair{fa, ka}, std::pair{fb, kb}}) {
      const dashsdk_keypoint* q = dashsdk_features_keypoints(f);
      for (size_t i = 0; i < k; i++) out.insert(out.end(), {q[i].x, q[i].y, q[i].scale, (float)q[i].kind});
    }
  }
  dashsdk_matches_free(m);
  dashsdk_features_free(fa);
  dashsdk_features_free(fb);
  dashsdk_context_free(ctx);
  return s;
}

EMSCRIPTEN_KEEPALIVE const float* dash_result() { return out.data(); }
EMSCRIPTEN_KEEPALIVE const char* dash_version() { return dashsdk_version(); }
}
