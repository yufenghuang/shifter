// The recurrence of a linear-attention layer as one step of one row does it, for both forms of gdn-window.hip: each includes this inside its
// namespace, behind its constants and bf2f, share, each and lds_barrier. Windows, steps, the fold in front of a window and the commit call
// these, with every contraction written out, so the state behind a row and its output are the same bits whatever window the row came in.
__device__ __forceinline__ float dot4_exact(f4 a, f4 b) {
  return __builtin_fmaf(a.w, b.w, __builtin_fmaf(a.z, b.z, __builtin_fmaf(a.y, b.y, a.x * b.x)));
}
// The state row times a vector, of which a lane holds four components.
__device__ __forceinline__ float state_dot(const float (&h)[HK], const float (&x)[4]) {
  float sum = 0.0f;
  each<4>([&](auto c) { each<16>([&](auto j) { sum = __builtin_fmaf(share<j>(x[c]), h[c * 16 + j], sum); }); });
  return sum + r4d_xor_lane<16>(sum);
}
__device__ __forceinline__ float update_exact(float v, float eg, float beta, float ak, float ks) {
  return __builtin_fmaf(-eg, ak * ks, v) * beta;
}
// S = e^g S + uk k^T, with uk = u |k|^-1 and k as the convolution left it.
__device__ __forceinline__ void advance_exact(float (&h)[HK], const float (&k)[4], float eg, float uk) {
  each<4>([&](auto c) {
    each<16>([&](auto j) { h[c * 16 + j] = __builtin_fmaf(uk, share<j>(k[c]), h[c * 16 + j] * eg); });
  });
}

#if !SHIFTER_HIP_ROW_SCALES     // no scale enters it: one kernel for both forms
// ---- The commit of windows without a pass behind them: every layer's accepted rows, from the runtime's records, folded into the state as
// steps would have. blockIdx.x is the head, y the sequence, z the layer.
struct Commit {
  const unsigned short *key, *value, *x;     // [layer][capacity][width] rows of [KeyHeads][K], [Heads][V] and [Channels]
  const float* gate;                         // the same of [Heads]{decay, beta}
  float* state;                              // of layer 0; the strides are in values
  unsigned short* history;
  long long state_stride, history_stride;
  const long long* offsets;                  // [sequence], bytes
  const int* accepted;                       // [sequence]
  int capacity, width;
  const unsigned* paths;                     // [sequence], or null: the accepted rows by depth, four bits each; 0: the first ones
};
__global__ __launch_bounds__(256) void gdn_commit_kernel(const Commit p) {
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, half = lane >> 4, r15 = lane & 15, row = wave * 16 + r15, k0 = half * HK;
  const int hv = (int)blockIdx.x, hk = hv / (Heads / KeyHeads), T = p.accepted[blockIdx.y];
  __shared__ __attribute__((aligned(16))) float sk[TM * K];
  __shared__ float sks[TM];
  if (T <= 0) return;
  const unsigned path = p.paths ? p.paths[blockIdx.y] : 0u;
  const auto row_of = [&](int t) { return path ? (int)(path >> (4 * t) & 15u) : t; };
  const size_t first = ((size_t)blockIdx.z * p.capacity + blockIdx.y) * p.width;
  const long long offset = p.offsets[blockIdx.y];
  const unsigned short* const keys = p.key + (first * KeyHeads + hk) * K;
#pragma unroll
  for (int i = 0; i < TM * K / 256; ++i) {
    const int at = i * 256 + tid;
    if (at < T * K) sk[at] = bf2f(keys[(size_t)row_of(at / K) * KeyHeads * K + at % K]);
  }
  lds_barrier();
  if (wave < T) {
    const f4 ki = *(const f4*)(sk + wave * K + lane * 4);
    const float kk = r4d_wave_sum(dot4_exact(ki, ki));
    if (lane == 0) sks[wave] = __frsqrt_rn(kk + 1e-6f);
  }
  lds_barrier();
  float* const st = p.state + blockIdx.z * p.state_stride + offset / 4 + (size_t)hv * K * V + (size_t)row * K + k0;
  float h[HK];
#pragma unroll
  for (int j = 0; j < HK / 4; ++j) { const f4 s = *(const f4*)(st + 4 * j); h[4*j] = s.x; h[4*j+1] = s.y; h[4*j+2] = s.z; h[4*j+3] = s.w; }
#pragma unroll 1
  for (int t = 0; t < T; ++t) {
    const float value = bf2f(p.value[((first + row_of(t)) * Heads + hv) * V + row]);
    const float* const g = p.gate + ((first + row_of(t)) * Heads + hv) * 2;
    const float eg = __expf(g[0]);
    float k[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) k[c] = sk[t * K + k0 + c * 16 + r15];
    advance_exact(h, k, eg, update_exact(value, eg, g[1], state_dot(h, k), sks[t]) * sks[t]);
  }
#pragma unroll
  for (int j = 0; j < HK / 4; ++j) *(f4*)(st + 4 * j) = f4{h[4*j], h[4*j+1], h[4*j+2], h[4*j+3]};
  // 256 of the 8,192 channels a block.
  const int c = hv * 256 + tid;
  unsigned short* const past = p.history + blockIdx.z * p.history_stride + offset / 2 + c;
  const unsigned short* const x = p.x + first * Channels + c;
  unsigned short next[CS];
#pragma unroll
  for (int i = 0; i < CS; ++i) next[i] = T + i < CS ? past[(size_t)(T + i) * Channels] : x[(size_t)row_of(T + i - CS) * Channels];
#pragma unroll
  for (int i = 0; i < CS; ++i) past[(size_t)i * Channels] = next[i];
}
#endif
