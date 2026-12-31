
// ---- added for the library; follows engine/src/dashcv/dash.metal in the same source
// A group of threads shares one patch and works in phases. Compiled as C++ (cmake/chip_source.py), one thread plays the whole group.
#ifdef __METAL_VERSION__
#define PHASE(t) for (uint t = tid, once = 0; once < 1; once++)
#define NEXT threadgroup_barrier(mem_flags::mem_threadgroup);
#else
#define PHASE(t) for (uint t = 0; t < 64; t++)
#define NEXT
#endif
// The numbers of `describe`, sorted for Apple's chips, where large arrays of a single thread are slow: 64 threads take one patch from the photo, then its gradients, then each thread one cell and direction.
// W: per cell, `most` pairs (pixel, weight), unused ones with weight 0. I: raw numbers per support, supports, most. Grid: keypoint, support
kernel void describe_shared(device const float* flat [[buffer(0)]], device const float* K [[buffer(1)]], device float* raw [[buffer(2)]], constant int* T [[buffer(3)]], constant float* F [[buffer(4)]], constant float* W [[buffer(5)]], constant int* I [[buffer(6)]],
                            uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float im[(P + 2) * (P + 2)]; threadgroup float lobe[P * P * 4]; threadgroup float hist[128];
  device const float* k = K + 5 * g.x; const float wid = F[2 + g.y]; const int N = I[0], M = I[2]; const bool half_power = F[1] != 0;
  const Patch q = place(T, F[0], k[0], k[1], wid * k[2] / P, k[2] * max(1.0f, wid / 12), cos(k[3]), sin(k[3]));
  PHASE(t) for (int i = t; i < (P + 2) * (P + 2); i += 64) im[i] = q.at(flat, i % (P + 2), i / (P + 2));
  NEXT
  PHASE(t) for (int i = t; i < P * P; i += 64) {
    const int at = (i / P + 1) * (P + 2) + i % P + 1; const float gx = im[at + 1] - im[at - 1], gy = im[at + P + 2] - im[at - P - 2], rs = rsqrt(gx * gx + gy * gy + 1e-10f), e = half_power ? rs * rs * sqrt(rs) : rs * rs;
    for (int d = 0; d < 4; d++) { const float pr = gx * CO[d] + gy * SI[d]; lobe[4 * i + d] = pr * pr * pr * e; }  // max(0, cos)^3 in 8 directions: the sign says which of two opposite ones
  }
  NEXT
  PHASE(t) if (int(t) < N / 2) {
    const int c = t / 4, d = t % 4; float a = 0, b = 0; constant float* w = W + 2 * M * c;
    for (int i = 0; i < M; i++) { const float v = w[2 * i + 1] * lobe[4 * int(w[2 * i]) + d]; a += max(v, 0.0f); b += max(-v, 0.0f); }
    hist[c * 8 + d] = a; hist[c * 8 + d + 4] = b;
  }
  NEXT
  PHASE(t) if (int(t) < N / 2) {
    float sum = 1e-9f; for (int i = 0; i < N; i++) sum += hist[i];
    device float* o = raw + (int(g.x) * I[1] + int(g.y)) * N; o[2 * t] = sqrt(hist[2 * t] / sum); o[2 * t + 1] = sqrt(hist[2 * t + 1] / sum);
  }
}
