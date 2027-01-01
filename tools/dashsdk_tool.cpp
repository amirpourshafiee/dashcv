// dashsdk info | selftest | match [--grow] a.pgm b.pgm [out.csv]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "dashsdk/dashsdk.hpp"
#include "scene.hpp"

static scene::Photo read_pgm(const char* path) {
  std::ifstream f(path, std::ios::binary); std::string magic; if (!(f >> magic) || magic != "P5") throw std::runtime_error(std::string(path) + ": not a binary PGM file (P5)");
  int v[3]; for (int& x : v) { while (f >> std::ws && f.peek() == '#') f.ignore(1 << 20, '\n'); if (!(f >> x)) throw std::runtime_error(std::string(path) + ": bad header"); }
  f.get(); if (v[0] < 1 || v[1] < 1 || v[0] > 32768 || v[1] > 32768 || v[2] < 1 || v[2] > 255) throw std::runtime_error(std::string(path) + ": needs 8-bit gray, at most 32768 pixels a side");
  scene::Photo p{v[0], v[1], std::vector<uint8_t>((size_t)v[0] * v[1])}; f.read((char*)p.px.data(), (std::streamsize)p.px.size()); if (!f) throw std::runtime_error(std::string(path) + ": file is cut short"); return p;
}
static int selftest() {
  const auto a = scene::make(960, 720); const scene::Warp w = scene::turn(a, .5, .9); const auto b = scene::warp(a, w);
  dashsdk::Matcher m; m.match(a.image(), b.image());  // the first call also starts the threads
  const auto t = std::chrono::steady_clock::now(); const auto r = m.match(a.image(), b.image());
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  const int good = scene::correct(r, w, 3); const bool ok = r.matches.size() >= 200 && good >= .95 * r.matches.size();
  std::printf("selftest: %d of %d matches correct, %.1f ms, %s\n", good, (int)r.matches.size(), ms, ok ? "PASS" : "FAIL"); return ok ? 0 : 1;
}
int main(int argc, char** argv) try {
  const std::string c = argc > 1 ? argv[1] : "";
  if (c == "info") { std::puts(dashsdk_build_info()); return 0; }
  if (c == "selftest") { std::puts(dashsdk_build_info()); return selftest(); }
  dashsdk::Config config; while (c == "match" && argc > 2 && !std::strcmp(argv[2], "--grow")) { config.grow = 1; argv++; argc--; }
  if (c == "match" && (argc == 4 || argc == 5)) {
    const auto a = read_pgm(argv[2]), b = read_pgm(argv[3]); dashsdk::Matcher m(config); const auto r = m.match(a.image(), b.image());
    std::fprintf(stderr, "%d and %d keypoints, %d matches, second photo turned by %.1f degrees\n", (int)r.a.size(), (int)r.b.size(), (int)r.matches.size(), r.matches.rotation() * 57.29578);
    FILE* f = argc == 5 ? std::fopen(argv[4], "w") : stdout; if (!f) throw std::runtime_error("cannot write the output file");
    std::fputs("x_a,y_a,x_b,y_b,ratio\n", f);
    for (auto& p : r.matches.points()) std::fprintf(f, "%.3f,%.3f,%.3f,%.3f,%.4f\n", p.xa, p.ya, p.xb, p.yb, p.ratio);
    if (f != stdout && std::fclose(f)) throw std::runtime_error("cannot write the output file");
    return 0;
  }
  std::fputs("dashsdk info                          version, processor and matching code\n"
             "dashsdk selftest                      matches two made-up photos with a known answer\n"
             "dashsdk match a.pgm b.pgm [out.csv]   matches two 8-bit gray photos; --grow before them: more accurate, slower\n", stderr);
  return 2;
} catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
