// The kernels, compiled at run time behind the macros that probe.mm defines.
R"METAL(
#include <metal_stdlib>
using namespace metal;
#define FULL _Pragma("clang loop unroll(full)")

#ifdef OPERATION
// CHAINS independent chains of x = OPERATION(x, y), each result an operand of the chain's next, 16 to a chain and step.
// Two values a chain take turns: a loop over one would let the compiler compute the sum of integer steps at once.
kernel void op(device T *out [[buffer(0)]], constant uint &steps [[buffer(1)]], uint t [[thread_position_in_grid]]) {
  T v[CHAINS], u[CHAINS];
  FULL for (uint i = 0; i < CHAINS; ++i) { v[i] = out[(t + i) & 1023]; u[i] = out[(t + i + 7) & 1023]; }
  for (uint s = 0; s < steps; ++s) {
    FULL for (uint k = 0; k < 8; ++k) {
      FULL for (uint i = 0; i < CHAINS; ++i) { const T x = v[i], y = u[i]; v[i] = OPERATION; }
      FULL for (uint i = 0; i < CHAINS; ++i) { const T x = u[i], y = v[i]; u[i] = OPERATION; }
    }
  }
  T sum = 0;
  FULL for (uint i = 0; i < CHAINS; ++i) sum += v[i] + u[i];
  if (sum == T(123)) out[t & 1023] = 1;
}
#endif

#ifdef MATRIX
// CHAINS independent accumulators a SIMD group, each adding an 8 x 8 x 8 product a step.
kernel void op(device float *out [[buffer(0)]], constant uint &steps [[buffer(1)]], uint t [[thread_position_in_grid]]) {
  TA a[2]; TB b[2]; TC c[CHAINS];
  FULL for (uint i = 0; i < 2; ++i) { a[i] = TA(out[1024 + i]); b[i] = TB(out[1026 + i]); }
  FULL for (uint i = 0; i < CHAINS; ++i) c[i] = TC(out[i]);
  for (uint s = 0; s < steps; ++s) { FULL for (uint k = 0; k < 4; ++k) { FULL for (uint i = 0; i < CHAINS; ++i) {
    TC d; simdgroup_multiply_accumulate(d, a[i & 1], b[(i >> 1) & 1], c[i]); c[i] = d; } } }
  float sum = 0;
  FULL for (uint i = 0; i < CHAINS; ++i) { const vec<TE, 2> own = (thread vec<TE, 2> &)c[i]; sum += float(own.x) + float(own.y); }  // a lane's two elements
  if (sum == 12345.678f) out[t & 1023] = 1;
}
#endif

#ifdef STREAM
// Every lane reads (or writes) 16 bytes an access, a SIMD group 512 contiguous ones, 8 accesses a step, inside a
// window of `mask + 1` 16-byte words that all threads share. SIMD groups start apart and walk the window.
struct Walk { uint steps, mask, spread; };
kernel void stream(device WORD *data [[buffer(0)]], device uint *out [[buffer(1)]], constant Walk &w [[buffer(2)]],
                   uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint simd = t / 32;
  uint at = simd * w.spread;
  uint4 sum = 0;
  for (uint s = 0; s < w.steps; ++s) {
    FULL for (uint k = 0; k < 8; ++k) {
      const uint i = ((at + k * 32) & w.mask) + lane;
      if (STREAM == 0) sum ^= uint4(data[i]); else data[i] = WORD(s + k + lane);
    }
    at += 256;
  }
  if (STREAM == 0 && all(sum == uint4(1, 2, 3, 4))) out[0] = t;
}
// Dependent loads: each address is the value that the last load returned. One lane of one SIMD group a threadgroup.
kernel void chase(device const uint *next [[buffer(0)]], device uint *out [[buffer(1)]], constant Walk &w [[buffer(2)]],
                  uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  if (lane != 0) return;
  uint at = (t / 32 * w.spread) & w.mask;
  for (uint s = 0; s < w.steps; ++s) { FULL for (uint k = 0; k < 8; ++k) at = next[at]; }
  if (at == 0xFFFFFFFFu) out[0] = at;
}
#endif

#ifdef LOCAL
// Threadgroup memory: 8 accesses of 16 bytes a lane and step, contiguous over the SIMD group (no bank conflicts).
kernel void local_memory(device uint *out [[buffer(0)]], constant uint &steps [[buffer(1)]], threadgroup uint4 *m [[threadgroup(0)]],
                  uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint simd = t / 32;
  for (uint i = t; i < 512; i += 128) m[i] = uint4(i, out[i & 15], 3, 4);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint4 sum = 0;
  for (uint s = 0; s < steps; ++s) {
    const uint base = (s & 1) * 32;
    FULL for (uint k = 0; k < 8; ++k) {
      const uint i = LOCAL == 0 ? ((k * 64 + base + simd * 32) & 511) + lane : ((simd * 256 + (k * 32 + base)) & 511) + lane;
      if (LOCAL == 0) sum ^= m[i] + s; else m[i] = uint4(s + k);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (all(sum + m[t] == uint4(1, 2, 3, 4))) out[0] = t;
}
// The same loop with nothing but a threadgroup barrier a step, and a chain of work between barriers.
kernel void barriers(device float *out [[buffer(0)]], constant uint &steps [[buffer(1)]], uint t [[thread_position_in_grid]]) {
  float v = out[t & 1023];
  for (uint s = 0; s < steps; ++s) {
    FULL for (uint k = 0; k < WORK; ++k) v = fma(v, 0.999f, 0.5f);
    if (BARRIER) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (v == 12345.678f) out[t & 1023] = 1;
}
#endif

#ifdef PASS
// LIVE floats live over a loop; counts its threadgroups in c[PASS], both passes' together in c[2] and the most in
// c[4 + PASS] own, c[6] both;
// c[8 + PASS] and c[10] are the same, counted only while the other pass has threadgroups too. PASS picks the counter, so that two pipelines count apart.
kernel void pass(device float *out [[buffer(0)]], constant uint &steps [[buffer(1)]], device atomic_uint *c [[buffer(2)]],
                 uint t [[thread_position_in_threadgroup]]) {
  float v[LIVE];
  FULL for (uint i = 0; i < LIVE; ++i) v[i] = out[(t + i) & 1023];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    const uint own = atomic_fetch_add_explicit(c + PASS, 1, memory_order_relaxed) + 1;
    const uint both = atomic_fetch_add_explicit(c + 2, 1, memory_order_relaxed) + 1;
    atomic_fetch_max_explicit(c + 4 + PASS, own, memory_order_relaxed);
    atomic_fetch_max_explicit(c + 6, both, memory_order_relaxed);
    if (atomic_load_explicit(c + 1 - PASS, memory_order_relaxed) != 0) {
      atomic_fetch_max_explicit(c + 8 + PASS, own, memory_order_relaxed);
      atomic_fetch_max_explicit(c + 10, both, memory_order_relaxed);
    }
  }
  for (uint s = 0; s < steps; ++s) { FULL for (uint i = 0; i < LIVE; ++i) v[i] = fma(v[i], 0.999f, v[(i + 1) % LIVE]); }
  float sum = 0;
  FULL for (uint i = 0; i < LIVE; ++i) sum += v[i];
  if (sum == 12345.678f) out[t & 1023] = 1;
  threadgroup_barrier(mem_flags::mem_device);
  if (t == 0) {
    if (atomic_fetch_sub_explicit(c + PASS, 1, memory_order_relaxed) == 0) atomic_fetch_add_explicit(c + 7, 1, memory_order_relaxed);
    if (atomic_fetch_sub_explicit(c + 2, 1, memory_order_relaxed) == 0) atomic_fetch_add_explicit(c + 7, 1, memory_order_relaxed);
  }
}
#endif
)METAL"
