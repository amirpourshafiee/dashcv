#include "xfeat.h"
#include "ort.h"
#include <algorithm>
#include <memory>
using ort::fail, ort::open, ort::tensor;
struct xfeat {
  Ort::Session find, match; int kind, points;
  struct Found { std::vector<Ort::Value> v; int n, valid; };
  Found look(const float* image, int w, int h) {
    const char *in[] = {"image"}, *out[] = {"points", "descriptors", "scores"}; Ort::Value x = tensor(image, {1, 1, h, w});
    Found f{find.Run({}, in, &x, 1, out, 3), 0, 0}; const float* s = f.v[2].GetTensorData<float>(); const int all = std::min<int>(points, f.v[2].GetTensorTypeAndShapeInfo().GetElementCount());
    while (f.valid < all && s[f.valid] > 0) ++f.valid;  // sorted by score
    f.n = kind == 2 ? points : f.valid; return f;       // a fixed number includes points of score 0, whose matches are dropped below
  }
};
xfeat* xfeat_new(const char* ff, const char* mf, int kind, int points, int threads, int fc, int mc, char* err) {
  try { return new xfeat{open(ff, threads, fc), open(mf, threads, mc), kind, points}; } catch (const std::exception& e) { fail(err, e.what()); return nullptr; }
}
int xfeat_match(xfeat* x, const float* a, const float* b, int w, int h, float* out, char* err) {
  try {
    auto f = x->look(a, w, h), g = x->look(b, w, h); if (std::min(f.n, g.n) < 8) return 0;
    const float *pa = f.v[0].GetTensorData<float>(), *pb = g.v[0].GetTensorData<float>(), *da = f.v[1].GetTensorData<float>(), *db = g.v[1].GetTensorData<float>();
    std::vector<Ort::Value> in; std::vector<const char*> names;
    if (x->kind) { names = {"pa", "da", "pb", "db"}; in.push_back(tensor(pa, {f.n, 2})); in.push_back(tensor(da, {f.n, 64})); in.push_back(tensor(pb, {g.n, 2})); in.push_back(tensor(db, {g.n, 64})); }
    else { names = {"da", "db"}; in.push_back(tensor(da, {f.n, 64})); in.push_back(tensor(db, {g.n, 64})); }
    const char* o[] = {"match"}; auto r = x->match.Run({}, names.data(), in.data(), in.size(), o, 1); const int64_t* j = r[0].GetTensorData<int64_t>(); int n = 0;
    for (int i = 0; i < f.valid; ++i) if (j[i] >= 0 && j[i] < g.valid) { float* q = out + 4 * n++; q[0] = pa[2 * i]; q[1] = pa[2 * i + 1]; q[2] = pb[2 * j[i]]; q[3] = pb[2 * j[i] + 1]; }
    return n;
  } catch (const std::exception& e) { return fail(err, e.what()); }
}
void xfeat_free(xfeat* x) { delete x; }
