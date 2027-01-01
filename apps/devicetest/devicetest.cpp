// Times DASH and its rivals on the processor of an ARM board or an Android phone. See README.md for the rule.
//   devicetest DATA OUT.jsonl [--quick] [--only TEXT] [--threads N] [--rest SECONDS]
// Every method runs in a process of its own (the program starts itself), so that memory is measured and a method that does not fit ends alone.
#include <dashsdk/dashsdk.h>
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "../speedtest/App/loma.h"
#include "../speedtest/App/xfeat.h"

namespace {
using std::string; using std::vector;
struct Photo { cv::Mat rgb, gray, mean; };
struct Pair { std::string a, b; float turn; };  // turn: of the second photo relative to the first about the viewing direction, radians
using Matches = vector<float>;  // xa ya xb yb, pixels, first pixel's centre at 0
using Match = std::function<Matches(const Photo&, const Photo&, float turn)>;

string slurp(const string& f) { std::ifstream i(f); std::stringstream s; s << i.rdbuf(); string t = s.str(); while (!t.empty() && isspace((unsigned char)t.back())) t.pop_back(); return t; }
string quote(const string& s) { string o = "\""; for (unsigned char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += char(c); } else if (c < 32) o += ' '; else o += char(c); } return o + "\""; }
string number(double v, int digits = 2) { char b[40]; std::snprintf(b, sizeof b, "%.*f", digits, v); return b; }
template <class T, class F> string list(const vector<T>& v, F f) { string s = "["; for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + f(v[i]); return s + "]"; }

Photo load(const string& f) {  // binary PPM: no picture library needed, and the time to read it is not counted
  std::ifstream i(f, std::ios::binary); string magic; int w = 0, h = 0, top = 0; i >> magic >> w >> h >> top; i.get();
  if (!i || magic != "P6" || top != 255 || w < 1 || h < 1 || w > 20000 || h > 20000) throw std::runtime_error("cannot read " + f);
  Photo p; p.rgb.create(h, w, CV_8UC3); i.read(reinterpret_cast<char*>(p.rgb.data), std::streamsize(3) * w * h); if (!i) throw std::runtime_error("incomplete: " + f);
  cv::cvtColor(p.rgb, p.gray, cv::COLOR_RGB2GRAY); p.mean.create(h, w, CV_32F);
  for (int y = 0; y < h; ++y) { const uint8_t* q = p.rgb.ptr(y); float* o = p.mean.ptr<float>(y); for (int x = 0; x < w; ++x) o[x] = float(q[3 * x] + q[3 * x + 1] + q[3 * x + 2]) / 3; }
  return p;
}
vector<Pair> pairs(const string& data) {
  vector<Pair> r; std::ifstream i(data + "/pairs.txt"); Pair p; while (i >> p.a >> p.b >> p.turn) { p.a = data + "/" + p.a; p.b = data + "/" + p.b; r.push_back(p); }
  if (r.empty()) throw std::runtime_error("no pairs in " + data + "/pairs.txt");
  return r;
}

// Both nearest neighbours and the check back from one pass over the distances, a block of rows at a time on every core, so that the table never leaves the cache
Matches mutual(const vector<cv::KeyPoint>& k, const vector<cv::KeyPoint>& l, const cv::Mat& d, const cv::Mat& e, int norm, float ratio) {
  Matches out; if (std::min(k.size(), l.size()) < 8) return out;
  const int N = d.rows, M = e.rows, block = 64, blocks = (N + block - 1) / block; vector<float> least(M, INFINITY), first(N), second(N); vector<int> back(M, -1), at(N); std::mutex lock;
  cv::parallel_for_({0, blocks}, [&](const cv::Range& g) {
    vector<float> low(M, INFINITY); vector<int> who(M, -1); cv::Mat t, f;
    for (int q = g.start; q < g.end; ++q) {
      const int from = q * block, to = std::min(N, from + block); cv::batchDistance(d.rowRange(from, to), e, t, norm == cv::NORM_HAMMING ? CV_32S : CV_32F, cv::noArray(), norm); if (t.type() == CV_32S) t.convertTo(f, CV_32F); else f = t;
      for (int i = from; i < to; ++i) {
        const float* r = f.ptr<float>(i - from); float a = INFINITY, b = INFINITY; int j1 = 0;
        for (int j = 0; j < M; ++j) { const float v = r[j]; if (v < a) { b = a; a = v; j1 = j; } else if (v < b) b = v; if (v < low[j]) { low[j] = v; who[j] = i; } }
        first[i] = a; second[i] = b; at[i] = j1;
      }
    }
    std::lock_guard<std::mutex> hold(lock); for (int j = 0; j < M; ++j) if (low[j] < least[j] || (low[j] == least[j] && who[j] >= 0 && who[j] < back[j])) { least[j] = low[j]; back[j] = who[j]; }
  });
  for (int i = 0; i < N; ++i) if (back[at[i]] == i && first[i] < ratio * second[i]) { const auto &p = k[i].pt, &q = l[at[i]].pt; out.insert(out.end(), {p.x, p.y, q.x, q.y}); }
  return out;
}
Match sift(int threads) {  // 8192 keypoints, square roots of the descriptors, both ways, ratio 0.8, as in experiments/phone2
  cv::setNumThreads(threads); auto s = cv::SIFT::create(8192);
  return [s](const Photo& a, const Photo& b, float) {
    vector<cv::KeyPoint> k[2]; cv::Mat d[2]; const Photo* p[2] = {&a, &b};
    for (int i = 0; i < 2; ++i) { s->detectAndCompute(p[i]->gray, cv::noArray(), k[i], d[i]); for (int y = 0; y < d[i].rows; ++y) { cv::Mat r = d[i].row(y); r /= std::max(cv::sum(r)[0], 1e-9); } if (!d[i].empty()) cv::sqrt(d[i], d[i]); }
    return mutual(k[0], k[1], d[0], d[1], cv::NORM_L2, .8f);
  };
}
Match orb(int threads, int points) {  // both ways, ratio 0.9, as in experiments/embedded
  cv::setNumThreads(threads); auto o = cv::ORB::create(points, 1.2f, 8, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31, 5);
  return [o](const Photo& a, const Photo& b, float) { vector<cv::KeyPoint> k, l; cv::Mat d, e; o->detectAndCompute(a.gray, cv::noArray(), k, d); o->detectAndCompute(b.gray, cv::noArray(), l, e); return mutual(k, l, d, e, cv::NORM_HAMMING, .9f); };
}
Match dash(int threads, bool embedded, bool known) {
  auto check = [](dashsdk_status s) { if (s != DASHSDK_OK) throw std::runtime_error(dashsdk_status_text(s)); };
  dashsdk_config c; check(dashsdk_config_init(&c, sizeof c)); if (embedded) check(dashsdk_config_embedded(&c)); c.threads = threads; dashsdk_context* x = nullptr; check(dashsdk_context_new(&c, &x));
  std::shared_ptr<dashsdk_context> hold(x, dashsdk_context_free);
  return [=](const Photo& a, const Photo& b, float turn) {
    dashsdk_image p{a.gray.data, a.gray.cols, a.gray.rows, 0}, q{b.gray.data, b.gray.cols, b.gray.rows, 0}; dashsdk_matches* m = nullptr; check(dashsdk_match_images(hold.get(), &p, &q, known ? &turn : nullptr, &m, nullptr, nullptr));
    Matches out; const size_t n = dashsdk_matches_count(m); const auto* r = dashsdk_matches_points(m); out.reserve(4 * n); for (size_t i = 0; i < n; ++i) out.insert(out.end(), {r[i].xa, r[i].ya, r[i].xb, r[i].yb}); dashsdk_matches_free(m); return out;
  };
}
Match xfeat_with(const string& data, int threads, bool glue, int points) {
  char e[256] = ""; xfeat* x = xfeat_new((data + "/xfeat.onnx").c_str(), (data + (glue ? "/lighterglue.onnx" : "/nearest.onnx")).c_str(), glue, points, threads, 0, 0, e); if (!x) throw std::runtime_error(e); std::shared_ptr<xfeat> hold(x, xfeat_free);
  return [hold](const Photo& a, const Photo& b, float) { Matches out(4 * 4096); char e[256] = ""; const int n = xfeat_match(hold.get(), a.mean.ptr<float>(), b.mean.ptr<float>(), a.mean.cols, a.mean.rows, out.data(), e); if (n < 0) throw std::runtime_error(e); out.resize(4 * size_t(n)); return out; };
}
Match loma_with(const string& data, int threads, int find, int describe, int w, int h) {
  char e[256] = ""; loma* x = loma_new((data + "/loma_find.onnx").c_str(), (data + "/loma_describe.onnx").c_str(), (data + "/loma_match_3.onnx").c_str(), 512, find, describe, w, h, threads, 0, e); if (!x) throw std::runtime_error(e); std::shared_ptr<loma> hold(x, loma_free);
  return [hold](const Photo& a, const Photo& b, float) { Matches out(4 * 1024); char e[256] = ""; const int n = loma_match(hold.get(), a.rgb.data, b.rgb.data, out.data(), e); if (n < 0) throw std::runtime_error(e); out.resize(4 * size_t(n)); return out; };
}
const vector<string> METHODS = {"DASH, embedded", "DASH, embedded, rotation given", "DASH, one look", "SIFT", "ORB 8192", "ORB 1000", "XFeat quick", "XFeat + LighterGlue 1024", "XFeat + LighterGlue 2048", "LoMa pico", "LoMa nano", "LoMa micro"};
Match make(const string& m, const string& data, int n, int w, int h) {
  if (m == "DASH, embedded") return dash(n, true, false);
  if (m == "DASH, embedded, rotation given") return dash(n, true, true);
  if (m == "DASH, one look") return dash(n, false, false);
  if (m == "SIFT") return sift(n);
  if (m == "ORB 8192") return orb(n, 8192);
  if (m == "ORB 1000") return orb(n, 1000);
  if (m == "XFeat quick") return xfeat_with(data, n, false, 4096);
  if (m == "XFeat + LighterGlue 1024") return xfeat_with(data, n, true, 1024);
  if (m == "XFeat + LighterGlue 2048") return xfeat_with(data, n, true, 2048);
  if (m == "LoMa pico") return loma_with(data, n, 160, 112, w, h);
  if (m == "LoMa nano") return loma_with(data, n, 224, 160, w, h);
  if (m == "LoMa micro") return loma_with(data, n, 320, 224, w, h);
  throw std::runtime_error("unknown method " + m);
}

// The device: its fast cores, clock and heat
string cpu(int c, const char* f) { return slurp("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/" + f); }
vector<int> fast_cores() {  // of the cores this process may use, those with at least 80% of the highest clock
  cpu_set_t s; CPU_ZERO(&s); sched_getaffinity(0, sizeof s, &s); vector<int> all, fast; long top = 0; for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &s)) { all.push_back(c); top = std::max(top, atol(cpu(c, "cpuinfo_max_freq").c_str())); }
  for (int c : all) if (atol(cpu(c, "cpuinfo_max_freq").c_str()) * 10 >= top * 8) fast.push_back(c);
  return fast;
}
void keep_on(const vector<int>& cores) { cpu_set_t s; CPU_ZERO(&s); for (int c : cores) CPU_SET(c, &s); if (sched_setaffinity(0, sizeof s, &s)) std::perror("sched_setaffinity"); }
double clock_now(const vector<int>& cores) { double sum = 0; for (int c : cores) sum += atof(cpu(c, "scaling_cur_freq").c_str()) / 1000; return sum / cores.size(); }  // MHz, mean
double heat() {  // the hottest sensor of the processor, degrees; 0 if the system does not tell
  double t = 0; for (int i = 0; i < 120; ++i) { const string d = "/sys/class/thermal/thermal_zone" + std::to_string(i), type = slurp(d + "/type"); if (type.find("cpu") == string::npos) continue; double v = atof(slurp(d + "/temp").c_str()); if (v > 1000) v /= 1000; if (v > t && v < 150) t = v; }
  return t;
}
string power() {  // a Raspberry Pi says whether it slowed itself down: 0x0 means never since it was switched on
  FILE* p = popen("vcgencmd get_throttled 2>/dev/null", "r"); char b[80] = ""; if (p) { if (!std::fgets(b, sizeof b, p)) b[0] = 0; pclose(p); } string s = b; while (!s.empty() && isspace((unsigned char)s.back())) s.pop_back(); return s;
}
double most_memory() { std::ifstream f("/proc/self/status"); string l; while (std::getline(f, l)) if (l.rfind("VmHWM:", 0) == 0) return atof(l.c_str() + 6) / 1024; return 0; }  // MB

int one(const string& data, const string& out, const string& method, int round, int count, int threads, vector<int> cores) {  // a process that runs one method over the pairs once
  using clock = std::chrono::steady_clock; auto since = [](clock::time_point t) { return std::chrono::duration<double, std::milli>(clock::now() - t).count(); };
  string line = "{\"method\":" + quote(method) + ",\"round\":" + std::to_string(round);
  try {
    keep_on(cores); auto P = pairs(data); if (P.size() > size_t(count)) P.resize(count); const Photo first = load(P[0].a); auto t = clock::now(); Match f = make(method, data, threads, first.rgb.cols, first.rgb.rows); const double open = since(t);
    for (size_t i = 0; i < std::min<size_t>(2, P.size()); ++i) f(load(P[i].a), load(P[i].b), P[i].turn);  // to warm up, not counted
    vector<double> ms, mhz; vector<Matches> found; const double before = heat();
    for (auto& p : P) { const Photo a = load(p.a), b = load(p.b); t = clock::now(); Matches m = f(a, b, p.turn); ms.push_back(since(t)); mhz.push_back(clock_now(cores)); found.push_back(std::move(m)); }
    line += ",\"open_ms\":" + number(open) + ",\"memory_mb\":" + number(most_memory(), 1) + ",\"heat\":[" + number(before, 1) + "," + number(heat(), 1) + "],\"mhz\":" + list(mhz, [](double v) { return number(v, 0); }) + ",\"ms\":" + list(ms, [](double v) { return number(v, 3); })
            + ",\"matches\":" + list(found, [](const Matches& m) { return std::to_string(m.size() / 4); });
    if (round == 0) line += ",\"points\":" + list(found, [](const Matches& m) { return list(m, [](float v) { return number(v); }); });
    std::printf("%-32s round %d   %9.1f ms per pair   %5.0f matches   %6.0f MB\n", method.c_str(), round + 1, std::accumulate(ms.begin(), ms.end(), 0.) / ms.size(), std::accumulate(found.begin(), found.end(), 0., [](double s, const Matches& m) { return s + m.size() / 4; }) / found.size(), most_memory());
  } catch (const std::exception& e) { line += ",\"error\":" + quote(e.what()); std::printf("%-32s round %d   failed: %s\n", method.c_str(), round + 1, e.what()); }
  std::fflush(stdout); std::ofstream(out, std::ios::app) << line << "}\n"; std::fflush(stdout);
  _exit(0);  // without waiting for the libraries' threads
}
string joined(const vector<int>& v) { string s; for (int c : v) s += (s.empty() ? "" : ",") + std::to_string(c); return s; }
int all(int argc, char** argv) {
  const string data = argv[1], out = argv[2]; bool quick = false; string only; int threads = 0, rest = 5; vector<int> cores = fast_cores();
  for (int i = 3; i < argc; ++i) { const string a = argv[i]; auto next = [&] { if (++i >= argc) throw std::runtime_error(a + " needs a value"); return string(argv[i]); };
    if (a == "--quick") quick = true; else if (a == "--only") only = next(); else if (a == "--threads") threads = std::stoi(next()); else if (a == "--rest") rest = std::stoi(next()); else throw std::runtime_error("unknown option " + a); }
  if (!threads) threads = int(cores.size()); const size_t count = quick ? 2 : pairs(data).size(); utsname u; uname(&u); string model = slurp("/proc/device-tree/model"); while (!model.empty() && !model.back()) model.pop_back(); if (const char* e = getenv("DEVICE_NAME")) model = e;
  vector<string> top; for (int c = 0; c < int(sysconf(_SC_NPROCESSORS_CONF)); ++c) top.push_back(cpu(c, "cpuinfo_max_freq"));
  { std::ofstream f(out); if (!f) throw std::runtime_error("cannot write " + out);
    f << "{\"device\":" << quote(model) << ",\"system\":" << quote(string(u.sysname) + " " + u.release + " " + u.machine) << ",\"library\":" << quote(dashsdk_build_info()) << ",\"opencv\":" << quote(cv::getVersionString()) << ",\"cores\":[" << joined(cores) << "],\"top_khz\":" << list(top, quote) << ",\"threads\":" << threads << ",\"pairs\":" << count
      << ",\"date\":" << time(nullptr) << ",\"heat\":" << number(heat(), 1) << ",\"power\":" << quote(power()) << "}\n"; }
  std::printf("%s\n%s\ncores %s, %d threads, %zu pairs\n\n", model.c_str(), dashsdk_build_info(), joined(cores).c_str(), threads, count); std::fflush(stdout);
  vector<string> todo; for (auto& m : METHODS) if (m.find(only) != string::npos) todo.push_back(m); if (todo.empty()) throw std::runtime_error("no such method"); char self[4096]; const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1); if (n < 1) throw std::runtime_error("cannot find myself"); self[n] = 0;
  for (int round = 0; round < (quick ? 1 : 2); ++round) for (size_t i = 0; i < todo.size(); ++i) {
    const string m = todo[round ? todo.size() - 1 - i : i], s[] = {self, "one", data, out, m, std::to_string(round), std::to_string(count), std::to_string(threads), joined(cores)}; vector<char*> v; for (auto& q : s) v.push_back(const_cast<char*>(q.c_str())); v.push_back(nullptr);
    if (rest && !quick) sleep(rest); const pid_t p = fork(); if (!p) { execv(self, v.data()); _exit(127); } int status = 0; if (p < 0 || waitpid(p, &status, 0) != p) throw std::runtime_error("cannot start a process");
    if (!WIFEXITED(status) || WEXITSTATUS(status)) { const string why = WIFSIGNALED(status) ? (WTERMSIG(status) == SIGKILL ? "stopped by the system, most likely for lack of memory" : "crashed, signal " + std::to_string(WTERMSIG(status))) : "ended with code " + std::to_string(WEXITSTATUS(status));
      std::printf("%-32s round %d   %s\n", m.c_str(), round + 1, why.c_str()); std::fflush(stdout); std::ofstream(out, std::ios::app) << "{\"method\":" << quote(m) << ",\"round\":" << round << ",\"error\":" << quote(why) << "}\n"; }
  }
  std::ofstream(out, std::ios::app) << "{\"end\":" << time(nullptr) << ",\"heat\":" << number(heat(), 1) << ",\"power\":" << quote(power()) << "}\n"; std::printf("\nDone. The result is in %s\n", out.c_str()); return 0;
}
}  // namespace
int main(int argc, char** argv) {
  try {
    if (argc == 9 && !strcmp(argv[1], "one")) { vector<int> c; std::stringstream s(argv[8]); string t; while (std::getline(s, t, ',')) c.push_back(std::stoi(t)); return one(argv[2], argv[3], argv[4], atoi(argv[5]), atoi(argv[6]), atoi(argv[7]), c); }
    if (argc < 3) { std::printf("devicetest DATA OUT.jsonl [--quick] [--only TEXT] [--threads N] [--rest SECONDS]\n"); return 2; }
    return all(argc, argv);
  } catch (const std::exception& e) { std::fprintf(stderr, "Stopped: %s\n", e.what()); return 1; }
}
