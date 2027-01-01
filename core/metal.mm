// Apple's graphics chips through Metal.
#include "chip.hpp"  // before Apple's headers, which define NO
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
extern "C" const char dashsdk_chip_source[];
namespace chip {
namespace {
struct Shared { id<MTLDevice> device; std::map<std::string, id<MTLComputePipelineState>> kernels; bool ok = false; };
Shared& shared() {
  static Shared s; static std::once_flag once;
  std::call_once(once, [] { @autoreleasepool {
    s.device = MTLCreateSystemDefaultDevice(); if (!s.device || !([s.device supportsFamily:MTLGPUFamilyApple4] || [s.device supportsFamily:MTLGPUFamilyMac2])) return;
    NSError* e = nil; id<MTLLibrary> lib = [s.device newLibraryWithSource:@(dashsdk_chip_source) options:nil error:&e]; if (!lib) { NSLog(@"dashsdk: %@", e); return; }
    for (NSString* n in @[@"blur_columns", @"blur_rows", @"halve", @"response", @"extrema", @"orientations", @"describe_shared"]) {
      id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&e]; if (!p) { NSLog(@"dashsdk: %@: %@", n, e); return; }
      s.kernels[n.UTF8String] = p; }
    s.ok = true; } });
  return s;
}
class Metal : public Queue {
  id<MTLCommandQueue> queue; id<MTLCommandBuffer> now, last; id<MTLComputeCommandEncoder> enc;
 public:
  Metal() : queue([shared().device newCommandQueue]) {}
  void need(Buffer& b, size_t bytes) override {
    if (b.size >= bytes) return;
    drop(b); id<MTLBuffer> m = [shared().device newBufferWithLength:bytes + bytes / 4 options:MTLResourceStorageModeShared]; if (!m) throw std::bad_alloc();
    b.data = m.contents; b.size = m.length; b.handle = (void*)CFBridgingRetain(m); all.push_back(b.handle);
  }
  void drop(Buffer& b) { if (!b.handle) return; all.erase(std::find(all.begin(), all.end(), b.handle)); CFRelease(b.handle); b = Buffer(); }  // work under way keeps its own hold
  ~Metal() override { for (void* h : all) CFRelease(h); }
  void run(const char* kernel, std::initializer_list<Arg> a, int w, int h, int group) override { @autoreleasepool {
    if (!enc) { now = [queue commandBuffer]; enc = [now computeCommandEncoder]; }
    id<MTLComputePipelineState> p = shared().kernels.at(kernel); [enc setComputePipelineState:p]; int i = 0;
    for (const Arg& x : a) { if (x.buffer) [enc setBuffer:(__bridge id<MTLBuffer>)x.buffer->handle offset:0 atIndex:i]; else [enc setBytes:x.bytes length:x.size atIndex:i]; i++; }
    if (group) { [enc dispatchThreadgroups:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)]; timed(kernel); return; }
    const NSUInteger t = p.threadExecutionWidth, y = h > 16 ? std::min<NSUInteger>(8, p.maxTotalThreadsPerThreadgroup / t) : 1;
    [enc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(t, w), y, 1)]; timed(kernel); } }
  void send() override { if (!enc) return; [enc endEncoding]; [now commit]; last = now; now = nil; enc = nil; if (level() == 2 && !first.empty()) { [last waitUntilCompleted]; add("batch: " + first); } first.clear(); }
  std::string first;
  // DASHSDK_CHIP_TIMES=1: every kernel by itself, 2: every batch, and its time on the chip printed when the program ends.
  struct Times { std::map<std::string, std::pair<double, int>> t; ~Times() { for (auto& x : t) fprintf(stderr, "%-24s %6d runs %9.3f ms in all\n", x.first.c_str(), x.second.second, x.second.first); } };
  static int level() { static const int n = getenv("DASHSDK_CHIP_TIMES") ? atoi(getenv("DASHSDK_CHIP_TIMES")) : 0; return n; }
  void add(const std::string& name) { static Times all; auto& x = all.t[name]; x.first += 1000 * (last.GPUEndTime - last.GPUStartTime); x.second++; }
  void timed(const char* kernel) { if (first.empty()) first = kernel; if (level() != 1) return; send(); [last waitUntilCompleted]; add(kernel); }
  void wait() override { send(); if (!last) return; [last waitUntilCompleted]; NSError* e = last.error; last = nil; if (e) { NSLog(@"dashsdk: %@", e); throw std::runtime_error("the graphics chip failed"); } }
 private:
  std::vector<void*> all;
};
}  // namespace
std::unique_ptr<Queue> open() { if (!shared().ok) return nullptr; return std::make_unique<Metal>(); }
}  // namespace chip
