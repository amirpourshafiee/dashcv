// What the neural matchers share: opening a model with ONNX Runtime, on the processor or with Core ML.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#if __has_include(<onnxruntime_cxx_api.h>)
#include <onnxruntime_cxx_api.h>
#else
#include <onnxruntime/onnxruntime_cxx_api.h>
#endif
namespace ort {
// ONNX Runtime reports usage to Microsoft unless told not to, before and after it starts.
inline Ort::Env& env() {
  static Ort::Env e = [] { setenv("ORT_DISABLE_TELEMETRY", "1", 1); Ort::Env v(ORT_LOGGING_LEVEL_ERROR, "speedtest"); v.DisableTelemetryEvents(); return v; }();
  return e;
}
// sizes: named open sizes of the model to fix, which Core ML needs to take a model over
inline Ort::Session open(const char* file, int threads, bool core_ml, const std::vector<std::pair<const char*, int64_t>>& sizes = {}) {
  Ort::SessionOptions o; if (threads > 0) o.SetIntraOpNumThreads(threads);
  o.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
  for (auto& s : sizes) Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(o, s.first, s.second));
  if (core_ml) o.AppendExecutionProvider("CoreML", std::unordered_map<std::string, std::string>{{"ModelFormat", "MLProgram"}, {"MLComputeUnits", "ALL"}});
  return Ort::Session(env(), file, o);
}
inline Ort::Value tensor(const float* p, std::vector<int64_t> shape) {
  size_t n = 1; for (auto s : shape) n *= s;
  return Ort::Value::CreateTensor<float>(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault), const_cast<float*>(p), n, shape.data(), shape.size());
}
inline int fail(char* err, const char* what) { std::snprintf(err, 256, "%s", what); return -1; }
}  // namespace ort
