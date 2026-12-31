// The kernels as C++, one thread after the other: checks their logic and accuracy on any machine. Slow, for tests only (DASHSDK_CHIP=emulated).
#include <cstdlib>
#include <stdexcept>
#include "chip.hpp"
bool emulated_kernel(const char* name, void** a, unsigned w, unsigned h);  // written by cmake/chip_source.py
namespace chip {
namespace {
struct Emulated : Queue {
  std::vector<void*> all;
  ~Emulated() override { for (void* p : all) std::free(p); }
  void need(Buffer& b, size_t n) override { if (b.size >= n) return; b.data = std::malloc(n); b.size = n; all.push_back(b.data); if (!b.data) throw std::bad_alloc(); }
  void run(const char* k, std::initializer_list<Arg> a, int w, int h, int) override { std::vector<void*> p; for (const Arg& x : a) p.push_back(x.buffer ? x.buffer->data : (void*)x.bytes); if (!emulated_kernel(k, p.data(), w, h)) throw std::runtime_error("no such kernel"); }
  void send() override {}
  void wait() override {}
};
}  // namespace
std::unique_ptr<Queue> open() { return std::make_unique<Emulated>(); }
}  // namespace chip
