// Instructions: scalar expressions, 8 x 8 matrix products, decoders of packed weights, threadgroup memory, barriers and
// reductions.
R"METAL(
#ifdef OPERATION
// CHAINS independent chains a thread. Two values a chain take turns, x = OPERATION(x, y) and then the other way round,
// 8 x REPEAT updates a step: each update needs the last, and since the other operand changes every time, the compiler
// cannot merge updates (as fast math would merge x + y + y into x + 2y). The cost of one update is the slope over REPEAT.
kernel void op(device const T *in [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
               uint t [[thread_position_in_grid]]) {
  T v[CHAINS], u[CHAINS];
  FULL for (uint i = 0; i < CHAINS; ++i) { v[i] = in[(t * 3 + i) & 4095]; u[i] = in[(t * 5 + i + 2048) & 4095]; }
  for (uint s = 0; s < steps; ++s) {
    FULL for (uint k = 0; k < 4 * REPEAT; ++k) {
      FULL for (uint i = 0; i < CHAINS; ++i) { const T x = v[i], y = u[i]; v[i] = OPERATION; }
      FULL for (uint i = 0; i < CHAINS; ++i) { const T x = u[i], y = v[i]; u[i] = OPERATION; }
    }
  }
  uint sum = 0;
  FULL for (uint i = 0; i < CHAINS; ++i) sum ^= bits(v[i]) ^ bits(u[i]);
  SINK(t, sum);
}
#endif

#ifdef LATENCY_OP
// Latency: one chain a thread, x = OPERATION(x, y) and then x = STEP(x), 4 x REPEAT times a step. STEP is not linear
// (x x - 0.5, or x x + 2 for integers), so nothing can be computed ahead; the cost of OPERATION is this kernel's slope
// over REPEAT less that of the kernel with OPERATION x (STEP alone).
kernel void latency(device const T *in [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                    uint t [[thread_position_in_grid]]) {
  T x = in[(t * 3) & 4095];
  const T y = in[(t * 5 + 2048) & 4095];
  for (uint s = 0; s < steps; ++s) {
    FULL for (uint k = 0; k < 4 * REPEAT; ++k) { x = LATENCY_OP; x = STEP; }
  }
  SINK(t, bits(x) ^ bits(y));
}
#endif

#ifdef MATRIX
// CHAINS independent accumulators a SIMD group, each adding an 8 x 8 x 8 product a step.
// Threadgroup memory reserved at dispatch (`reserve`) can hold the threadgroups a core runs to one.
kernel void product(device const float *in [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                    threadgroup float *reserve [[threadgroup(0)]], uint t [[thread_position_in_grid]]) {
  if (steps == 0xFFFFFFFFu) reserve[0] = 1;
  TA a[2]; TB b[2]; TC c[CHAINS];
  FULL for (uint i = 0; i < 2; ++i) { a[i] = TA(in[i * 7 + 1]); b[i] = TB(in[i * 11 + 3]); }
  FULL for (uint i = 0; i < CHAINS; ++i) c[i] = TC(in[i + 20]);
  for (uint s = 0; s < steps; ++s) { FULL for (uint k = 0; k < 4; ++k) { FULL for (uint i = 0; i < CHAINS; ++i) {
    TC d; simdgroup_multiply_accumulate(d, a[i & 1], b[(i >> 1) & 1], c[i]); c[i] = d; } } }
  uint sum = 0;
  FULL for (uint i = 0; i < CHAINS; ++i) sum ^= bits((thread vec<TE, 2> &)c[i]);  // a lane's two elements
  SINK(t, sum);
}
#endif

#ifdef DECODER
// Packed weights: each lane decodes WORDS words a step into WEIGHTS weights each and adds weight x activation into
// fp32 accumulators. A word is a register value changed each step by one xor, as if it had just been loaded.
constant float kE2M1[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6};
kernel void decode(device const uint *in [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                   uint t [[thread_position_in_grid]], uint lt [[thread_position_in_threadgroup]]) {
  threadgroup float table[16];
  if (lt < 16) table[lt] = kE2M1[lt];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base[WORDS], other[WORDS];
  FULL for (uint k = 0; k < WORDS; ++k) { base[k] = in[(t * 3 + k) & 4095]; other[k] = in[(t * 7 + k + 1024) & 4095]; }
  float a[WEIGHTS], acc[WEIGHTS];
  FULL for (uint j = 0; j < WEIGHTS; ++j) { a[j] = as_type<float>(0x3f000000u | (in[(t + j) & 4095] & 0x7fffffu)); acc[j] = 0; }
  for (uint s = 0; s < steps; ++s) {
    const uint salt = s * 0x9E3779B9u;
    FULL for (uint k = 0; k < WORDS; ++k) {
      const uint w = base[k] ^ salt;
      const uint w2 = other[k] ^ salt;
      float q[WEIGHTS];
      DECODER
      FULL for (uint j = 0; j < WEIGHTS; ++j) acc[j] = fma(q[j], a[j], acc[j]);
    }
  }
  uint sum = 0;
  FULL for (uint j = 0; j < WEIGHTS; ++j) sum ^= bits(acc[j]);
  SINK(t, sum);
}
#endif

#ifdef LOCAL
// Threadgroup memory. Each SIMD group owns 4 KB; a lane reads (or writes) one V an access, STRIDE Vs from its
// neighbour, 8 accesses a step, at addresses that move every step. Writes stay inside the SIMD group's own 4 KB.
kernel void local_memory(device const uint *in [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                         threadgroup uint *m [[threadgroup(0)]], uint t [[thread_position_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint g [[thread_position_in_grid]]) {
  constexpr uint N = SLICE / sizeof(V);  // Vs a SIMD group owns (SLICE bytes)
  threadgroup V *own = (threadgroup V *)(m + t / 32 * (SLICE / 4));
  threadgroup uint *words = m + t / 32 * (SLICE / 4);
  for (uint i = lane; i < SLICE / 4; i += 32) words[i] = in[(g + i) & 4095];
  simdgroup_barrier(mem_flags::mem_threadgroup);
  V sum = V(0);
  // STAGGER: each SIMD group (and threadgroup) starts at its own phase, so that they do not walk in step.
  uint at = STAGGER ? (t / 32 * 37 + (g / 128) * 11) * STRIDE : 0;
  for (uint s = 0; s < steps; ++s) {
    FULL for (uint k = 0; k < 8; ++k) {
      const uint i = (at + lane * STRIDE) & (N - 1);
      if (WRITE) own[i] = V(s + k + lane); else sum += own[i];  // a sum, which no repetition cancels
      at += 32 * STRIDE + STEP;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  FULL for (uint i = 0; i < 4; ++i) sum += own[(lane + 32 * i) & (N - 1)];
  SINK(g, bits(sum));
}
#endif

#ifdef BARRIERS
// WORK dependent multiply-adds a step, then (if BARRIER) a threadgroup barrier. v = v v - 0.5 stays bounded, and as it
// is not linear in v, fast math cannot merge two steps into one (as it would v = 0.999 v + 0.5).
kernel void barriers(device const float *in [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                     uint t [[thread_position_in_grid]]) {
  float v = in[t & 4095];
  for (uint s = 0; s < steps; ++s) {
    FULL for (uint k = 0; k < WORK; ++k) v = fma(v, v, -0.5f);
    if (BARRIER) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  SINK(t, bits(v));
}
// A real exchange: each thread writes a value, a barrier, reads another SIMD group's value, a barrier.
kernel void exchange(device const float *in [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                     threadgroup float *m [[threadgroup(0)]], uint t [[thread_position_in_threadgroup]],
                     uint n [[threads_per_threadgroup]], uint g [[thread_position_in_grid]]) {
  float v = in[g & 4095];
  for (uint s = 0; s < steps; ++s) {
    m[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = fma(m[(t + 32) % n], 0.5f, v * 0.5f);  // an average: stays bounded
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  SINK(g, bits(v));
}
#endif

#ifdef REDUCE
// A sum over a SIMD group or a threadgroup a step, which the next step depends on.
kernel void reduce(device const float *in [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                   device atomic_float *acc [[buffer(3)]], threadgroup float *m [[threadgroup(0)]],
                   uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                   uint n [[threads_per_threadgroup]], uint g [[thread_position_in_grid]]) {
  float v = in[g & 4095];
  for (uint s = 0; s < steps; ++s) {
    float r;
    if (REDUCE == 0) r = simd_sum(v);
    if (REDUCE == 1) { r = v; FULL for (ushort o = 16; o; o >>= 1) r += simd_shuffle_xor(r, o); }
    if (REDUCE == 2) {
      r = simd_sum(v);
      if (lane == 0) m[t / 32] = r;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      r = 0;
      FULL for (uint i = 0; i < 4; ++i) r += m[i];  // threadgroups of 128
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (REDUCE == 3) {
      r = simd_sum(v);
      if (lane == 0) r = atomic_fetch_add_explicit(acc + (g / 32 & 1023), r, memory_order_relaxed);
      r = simd_broadcast(r, 0);
    }
    v = fma(r, SCALE, v * 0.5f);  // r is about SCALE^-1 / 2 times v: stays bounded
  }
  SINK(g, bits(v));
}
#endif
)METAL"
