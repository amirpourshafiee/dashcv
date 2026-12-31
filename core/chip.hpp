// The heavy stages of DASH on a graphics chip: pyramid, detector, orientations and descriptors. The kernels are those of the engine
// (engine/src/dashengine/dash.metal) and core/chip.metal. Projecting the descriptors is one matrix product, which Apple's processors do faster than their graphics chips. Choosing keypoints, matching, AdaLAM and the bookkeeping stay on the processor.
#pragma once
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>
#include "dash.hpp"
namespace chip {
struct Buffer { void* data = nullptr; size_t size = 0; void* handle = nullptr; };  // memory that both sides see
struct Arg { const Buffer* buffer; const void* bytes; size_t size;                 // either a buffer, or up to 4096 bytes that are copied
  Arg(const Buffer& b) : buffer(&b), bytes(nullptr), size(0) {}
  Arg(const void* p, size_t n) : buffer(nullptr), bytes(p), size(n) {} };
// One line of work: kernels run in the order given. metal.mm: Apple's chips. emulated.cpp: the same kernels compiled as C++, for tests without a Mac.
struct Queue {
  virtual ~Queue() = default;
  virtual void need(Buffer& b, size_t bytes) = 0;  // at least this much memory; the content is lost when it has to grow
  virtual void run(const char* kernel, std::initializer_list<Arg> a, int w, int h = 1, int group = 0) = 0;  // group: threads that share each of the w x h pieces of work; 0: one thread each
  virtual void send() = 0;  // starts what was given so far
  virtual void wait() = 0;  // until everything sent is done; throws if the chip failed
};
std::unique_ptr<Queue> open();  // null: no chip that can do this. Its buffers live as long as it does.

constexpr int MOST_PIXELS = 1 << 22;  // larger photos stay on the processor: a photo takes 80 bytes of memory per pixel here
class Stages {
 public:
  // Null when the model has a layout that the kernels lack, or there is no chip.
  static std::shared_ptr<Stages> make(const dash::Model& m);
  static bool can(const dash::Params& p, int w, int h) { return !p.upsample && (int64_t)w * h <= MOST_PIXELS; }
  // Each start_... returns at once; the call after it waits. Two descriptor jobs may be under way, in slot 0 and 1.
  void start(const uint8_t* img, int w, int h, int stride, const dash::Params& p);
  std::vector<dash::KeyPoint> points();  // every keypoint above the threshold, in the order of the processor's version
  void start_angles(const std::vector<dash::KeyPoint>& k, float peak);
  void angles(float* ang, int* n);       // two per keypoint, and how many of them count
  void start_describe(const std::vector<dash::KeyPoint>& k, int slot);
  void described(int8_t* out, int slot);
 private:
  struct Row { int at, w, h, o, i; };
  std::unique_ptr<Queue> q_; int raw_ = 0, dim_ = 0, supports_ = 0, most_ = 0, n_[2] = {0, 0}, asked_ = 0, capacity_ = 0, w_ = 0, h_ = 0;
  Buffer photo_, line_, flat_, D_, found_, key_, count_, table_, k_[2], rawv_[2], ka_, ang_;
  std::vector<float> numbers_, proj_, shift_, product_;  // shift_: the projected mean
  std::vector<int> levels_; std::vector<Row> rows_; dash::Params p_;
  void detect();
  void put(const std::vector<dash::KeyPoint>& k, Buffer& b);
};
}  // namespace chip
