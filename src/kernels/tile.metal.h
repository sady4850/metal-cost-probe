// A synthetic matrix tile with quantized weights, built up part by part; matrix products beside decoding; loading
// matrix fragments.
R"METAL(
#ifdef TILE
// A threadgroup of 128 threads (4 SIMD groups) makes an output tile of 32 rows (activations) x 64 columns (weights),
// 32 of K a step. SIMD group s makes columns 16 s..16 s + 15 of all rows: 4 x 2 accumulators, 32 products a step.
// Parts, each on or off:
//   TGLOAD  the fragments come from the threadgroup stage each step (else from registers, loaded once);
//   STAGE   threads write the stage each step: 8 halfs of activations and 16 of weights each, between barriers;
//   DEVICE  what they write comes from device memory: 16 bytes of activations, 8 bytes of 4-bit weights;
//   DECODE  0: the weights' bytes are spread into halfs without arithmetic; 1: 4-bit, magic half; 2: shift, mask, convert;
//   DOUBLE  two stages: a step writes the next while its products read this one; one barrier a step, after the products.
constexpr constant uint SA = 32 + PAD, SB = 64 + PAD;  // row strides of the stages, in halfs
kernel void tile(device const uint4 *acts [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                 device const uint2 *weights [[buffer(3)]], threadgroup half *reserve [[threadgroup(0)]],
                 uint t [[thread_position_in_threadgroup]], uint tg [[threadgroup_position_in_grid]],
                 uint simd [[simdgroup_index_in_threadgroup]], uint g [[thread_position_in_grid]]) {
  threadgroup half stageA[(DOUBLE ? 2 : 1) * 32 * SA], stageB[(DOUBLE ? 2 : 1) * 32 * SB];
  // Fill both stages once, so that every variant computes on numbers.
  for (uint i = t; i < (DOUBLE ? 2 : 1) * 32 * SA; i += 128) stageA[i] = half(0.25h + half(i & 7) * 0.01h);
  for (uint i = t; i < (DOUBLE ? 2 : 1) * 32 * SB; i += 128) stageB[i] = half(0.5h - half(i & 3) * 0.01h);
  if (t == 0) reserve[0] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 c[4][2];
  FULL for (uint i = 0; i < 4; ++i) FULL for (uint j = 0; j < 2; ++j) c[i][j] = simdgroup_float8x8(0);
  simdgroup_half8x8 a[4], b[2];
  FULL for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], stageA + 8 * i * SA, SA);
  FULL for (uint j = 0; j < 2; ++j) simdgroup_load(b[j], stageB + 16 * simd + 8 * j, SB);
  // What this thread writes: a row and 8 columns of the activations' stage, a row and 16 columns of the weights'.
  const uint ar = t / 4, ac = t % 4 * 8, br = t / 4, bc = t % 4 * 16;
  uint4 own = uint4(g, g * 3, g * 5, g * 7);
  const size_t wBase = size_t(tg) * 128 + t, aBase = size_t(tg % 64) * 128 + t;
  for (uint s = 0; s < steps; ++s) {
    const uint cur = DOUBLE ? s & 1 : 0, next = DOUBLE ? cur ^ 1 : 0;
    if (STAGE) {
      uint4 av; uint2 wv;
      if (DEVICE) {
        av = acts[(aBase + size_t(s) * 128 * 64) & ACT_MASK];
        wv = weights[(wBase + size_t(s) * 128 * 1024) & WEIGHT_MASK];
      } else {
        own ^= uint4(s); av = own; wv = own.xy;
      }
      uint4 b0, b1;  // 16 halfs of weights
      if (DECODE == 0) { b0 = uint4(wv, wv.yx); b1 = uint4(wv.yx, wv); }
      if (DECODE == 1) {
        uint h[8];
        FULL for (uint j = 0; j < 4; ++j) {
          h[j] = as_type<uint>(as_type<half2>(((wv.x >> (4 * j)) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h));
          h[4 + j] = as_type<uint>(as_type<half2>(((wv.y >> (4 * j)) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h));
        }
        b0 = uint4(h[0], h[1], h[2], h[3]); b1 = uint4(h[4], h[5], h[6], h[7]);
      }
      if (DECODE == 2) {
        half q[16];
        FULL for (uint j = 0; j < 8; ++j) { q[j] = half((wv.x >> (4 * j)) & 15u) - 8.0h; q[8 + j] = half((wv.y >> (4 * j)) & 15u) - 8.0h; }
        b0 = uint4(as_type<uint>(half2(q[0], q[1])), as_type<uint>(half2(q[2], q[3])), as_type<uint>(half2(q[4], q[5])), as_type<uint>(half2(q[6], q[7])));
        b1 = uint4(as_type<uint>(half2(q[8], q[9])), as_type<uint>(half2(q[10], q[11])), as_type<uint>(half2(q[12], q[13])), as_type<uint>(half2(q[14], q[15])));
      }
      if (!DOUBLE) threadgroup_barrier(mem_flags::mem_threadgroup);  // everyone has read the stage
      *(threadgroup uint4 *)(stageA + next * 32 * SA + ar * SA + ac) = av;
      *(threadgroup uint4 *)(stageB + next * 32 * SB + br * SB + bc) = b0;
      *(threadgroup uint4 *)(stageB + next * 32 * SB + br * SB + bc + 8) = b1;
      if (!DOUBLE) threadgroup_barrier(mem_flags::mem_threadgroup);  // the stage is written
    }
    threadgroup const half *A = stageA + cur * 32 * SA, *B = stageB + cur * 32 * SB;
    FULL for (uint kk = 0; kk < 4; ++kk) {
      if (TGLOAD) {
        FULL for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], A + 8 * i * SA + 8 * kk, SA);
        FULL for (uint j = 0; j < 2; ++j) simdgroup_load(b[j], B + 8 * kk * SB + 16 * simd + 8 * j, SB);
      }
      FULL for (uint i = 0; i < 4; ++i) FULL for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);
    }
    // Double stages: one barrier, after the products, so that the next step neither reads a stage being written
    // nor writes one being read.
    if (STAGE && DOUBLE) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint sum = 0;
  FULL for (uint i = 0; i < 4; ++i) FULL for (uint j = 0; j < 2; ++j) sum ^= bits((thread float2 &)c[i][j]);
  SINK(g, sum);
}
#endif

#ifdef MIXED
// Matrix products beside decoding, one SIMD group's view. A step: PRODUCTS products (16 accumulators, A from 4
// fragments in registers) and WORDS 4-bit words decoded (magic half) into B fragments, 4 a word (each lane holds 2
// elements of a fragment). AHEAD 0: the step's products use the fragments decoded in the same step; 1: two sets of
// fragments take turns, so that a step's products use those decoded in the step before. With WORDS 0 the products use
// 4 fixed B fragments; with PRODUCTS 0 the decoded halfs only go into a checksum.
constexpr constant uint F = WORDS ? 4 * WORDS : 4;
inline void decodeInto(thread simdgroup_half8x8 *b, thread const uint *base, uint salt, thread uint &check) {
  FULL for (uint k = 0; k < WORDS; ++k) {
    const uint w = base[k] ^ salt;
    FULL for (uint j = 0; j < 4; ++j) {
      const half2 h = as_type<half2>(((w >> (4 * j)) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
      if (PRODUCTS) (thread half2 &)b[4 * k + j] = h; else check ^= as_type<uint>(h);
    }
  }
}
inline void productsWith(thread simdgroup_float8x8 *c, thread const simdgroup_half8x8 *a, thread const simdgroup_half8x8 *b) {
  FULL for (uint i = 0; i < PRODUCTS; ++i) simdgroup_multiply_accumulate(c[i % 16], a[i % 4], b[i % F], c[i % 16]);
}
kernel void mixed(device const uint *in [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                  uint g [[thread_position_in_grid]]) {
  simdgroup_half8x8 a[4];
  FULL for (uint i = 0; i < 4; ++i) a[i] = simdgroup_half8x8(half(0.01h * (i + 1)));
  simdgroup_float8x8 c[16];
  FULL for (uint i = 0; i < 16; ++i) c[i] = simdgroup_float8x8(0);
  simdgroup_half8x8 x[F], y[F];
  FULL for (uint f = 0; f < F; ++f) { x[f] = simdgroup_half8x8(half(0.02h * (f % 4 + 1))); y[f] = x[f]; }
  uint base[WORDS ? WORDS : 1];
  FULL for (uint k = 0; k < (WORDS ? WORDS : 1); ++k) base[k] = in[(g * 3 + k) & 4095];
  uint check = 0;
  // Two steps an iteration (steps counts steps).
  for (uint s = 0; s < steps; s += 2) {
    const uint s0 = s * 0x9E3779B9u, s1 = s0 + 0x9E3779B9u;
    if (AHEAD) {
      decodeInto(y, base, s0, check); productsWith(c, a, x);
      decodeInto(x, base, s1, check); productsWith(c, a, y);
    } else {
      decodeInto(x, base, s0, check); productsWith(c, a, x);
      decodeInto(x, base, s1, check); productsWith(c, a, x);
    }
  }
  uint sum = check;
  FULL for (uint i = 0; i < 16; ++i) sum ^= bits((thread float2 &)c[i]);
  SINK(g, sum);
}
#endif

#ifdef FRAGMENTS
// Loading 8 x 8 half fragments: LOADS a step (8 or 0), each into one product, from threadgroup memory (or device
// memory with FROM_DEVICE) with a row stride of STRIDE halfs, TRANSPOSE as simdgroup_load allows. LOADS 0: the
// products use one fragment held in registers.
kernel void fragments(device const half *in [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                      uint t [[thread_position_in_threadgroup]], uint g [[thread_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup half m[64 * STRIDE];
  for (uint i = t; i < 64 * STRIDE; i += 128) m[i] = half(0.001h * half(i & 15));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_half8x8 a = simdgroup_half8x8(0.5h), held;
  simdgroup_load(held, m, STRIDE);
  simdgroup_float8x8 c[8];
  FULL for (uint i = 0; i < 8; ++i) c[i] = simdgroup_float8x8(0);
  for (uint s = 0; s < steps; ++s) {
    FULL for (uint i = 0; i < 8; ++i) {
      simdgroup_half8x8 b = held;
      if (LOADS) {
        const uint row = ((s * 8 + i) * 8 + simd * 16) & 63;
        if (FROM_DEVICE) simdgroup_load(b, in + row * STRIDE, STRIDE, ulong2(0), TRANSPOSE);
        else simdgroup_load(b, m + row * STRIDE, STRIDE, ulong2(0), TRANSPOSE);
      }
      simdgroup_multiply_accumulate(c[i], a, b, c[i]);
    }
  }
  uint sum = 0;
  FULL for (uint i = 0; i < 8; ++i) sum ^= bits((thread float2 &)c[i]);
  SINK(g, sum);
}
#endif
)METAL"
