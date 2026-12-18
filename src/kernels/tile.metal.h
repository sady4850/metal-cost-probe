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
                 device const uint2 *weights [[buffer(3)]], constant uint &stride [[buffer(4)]], threadgroup half *reserve [[threadgroup(0)]],
                 uint t [[thread_position_in_threadgroup]], uint tg [[threadgroup_position_in_grid]],
                 uint simd [[simdgroup_index_in_threadgroup]], uint g [[thread_position_in_grid]]) {
  // 4 rows more than a stage needs: without STAGE, the fragments are read 0-3 rows further down each step, so that no
  // load is the same from step to step.
  threadgroup half stageA[(DOUBLE ? 2 : 1) * 32 * SA + 4 * SA], stageB[(DOUBLE ? 2 : 1) * 32 * SB + 4 * SB];
  // Fill both stages once, so that every variant computes on numbers.
  for (uint i = t; i < (DOUBLE ? 2 : 1) * 32 * SA + 4 * SA; i += 128) stageA[i] = half(0.25h + half(i * 37 % 101) * 0.001h);
  for (uint i = t; i < (DOUBLE ? 2 : 1) * 32 * SB + 4 * SB; i += 128) stageB[i] = half(0.5h - half(i * 53 % 97) * 0.001h);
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
  // Each threadgroup walks its own part of the weights (`stride` uint2s) along K, 1 KB a step, round and round; the
  // parts together are the whole buffer.
  const size_t wBase = size_t(tg) * stride + t, aBase = size_t(tg % 64) * 128 + t;
  for (uint s = 0; s < steps; ++s) {
    const uint cur = DOUBLE ? s & 1 : 0, next = DOUBLE ? cur ^ 1 : 0;
    if (STAGE) {
      uint4 av; uint2 wv;
      if (DEVICE) {
        av = acts[(aBase + size_t(s) * 128 * 64) & ACT_MASK];
        wv = weights[wBase + (s * 128) % stride];
      } else {
        // Register values that change each step, masked to finite halfs below 1.
        own ^= uint4(s); av = own & uint4(0x3BFF3BFFu); wv = own.xy & uint2(0x3BFF3BFFu);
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
    const uint shift = STAGE ? 0 : s & 3;
    threadgroup const half *A = stageA + cur * 32 * SA + shift * SA, *B = stageB + cur * 32 * SB + shift * SB;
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
// Matrix products beside decoding, one SIMD group's view. A step: 16 products (16 accumulators) and WORDS 4-bit
// words (1, 2 or 4) decoded with the magic half into 4 B fragments each (a lane holds 2 elements of a fragment).
// MODE 0: products alone, with F fixed B fragments; 1: decoding alone, into a checksum; 2: both, independent (the
// products use the fixed fragments, the decoded halfs go into the checksum); 3: the products use the fragments decoded
// in the same step; 4: two sets of fragments take turns, so that the products use those decoded the step before.
// In every mode the products pair the same A and B fragments the same way (F of B, 16 / F uses each), so that modes
// differ only in where B comes from; every accumulator gets its own pair, and every decoded fragment is used.
constexpr constant uint F = 4 * WORDS;
inline void decodeInto(thread simdgroup_half8x8 *b, thread const uint *base, uint salt, thread uint &check) {
  FULL for (uint k = 0; k < WORDS; ++k) {
    const uint w = base[k] ^ salt;
    FULL for (uint j = 0; j < 4; ++j) {
      const half2 h = as_type<half2>(((w >> (4 * j)) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
      if (MODE >= 3) (thread half2 &)b[4 * k + j] = h; else check += as_type<uint>(h);
    }
  }
}
template <uint NB> inline void productsWith(thread simdgroup_float8x8 *c, thread const simdgroup_half8x8 *a, thread const simdgroup_half8x8 *b) {
  FULL for (uint i = 0; i < 16; ++i) simdgroup_multiply_accumulate(c[i], a[(i / NB) % 4], b[i % NB], c[i]);
}
kernel void mixed(device const uint *in [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                  threadgroup float *reserve [[threadgroup(0)]], uint g [[thread_position_in_grid]]) {
  if (steps == 0xFFFFFFFFu) reserve[0] = 1;
  // Operands from the inputs at run time, so that nothing is known to the compiler.
  const float r0 = as_type<float>(0x3c000000u | (in[g & 4095] & 0x7fffffu));  // in [2^-7, 2^-6)
  simdgroup_half8x8 a[4], fixed[F];
  FULL for (uint i = 0; i < 4; ++i) a[i] = simdgroup_half8x8(half(r0 * (i + 1)));
  FULL for (uint f = 0; f < F; ++f) fixed[f] = simdgroup_half8x8(half(r0 * (f + 2)));
  simdgroup_float8x8 c[16];
  FULL for (uint i = 0; i < 16; ++i) c[i] = simdgroup_float8x8(r0 * i);
  simdgroup_half8x8 x[F], y[F];
  FULL for (uint f = 0; f < F; ++f) { x[f] = fixed[f]; y[f] = fixed[(f + 1) % F]; }
  uint base[WORDS];
  FULL for (uint k = 0; k < WORDS; ++k) base[k] = in[(g * 3 + k) & 4095];
  uint check = 0;
  for (uint s = 0; s < steps; s += 2) {  // two steps an iteration
    const uint s0 = s * 0x9E3779B9u, s1 = s0 + 0x9E3779B9u;
    if (MODE == 4) {
      decodeInto(y, base, s0, check); productsWith<F>(c, a, x);
      decodeInto(x, base, s1, check); productsWith<F>(c, a, y);
    } else {
      if (MODE != 0) decodeInto(x, base, s0, check);
      if (MODE != 1) productsWith<F>(c, a, MODE == 3 ? x : fixed);
      if (MODE != 0) decodeInto(x, base, s1, check);
      if (MODE != 1) productsWith<F>(c, a, MODE == 3 ? x : fixed);
    }
  }
  float sum = 0;
  FULL for (uint i = 0; i < 16; ++i) { const float2 e = (thread float2 &)c[i]; sum += e.x + e.y; }
  SINK(g, as_type<uint>(sum) + check);
}
#endif

#ifdef FRAGMENTS
// Loading 8 x 8 half fragments: LOADS a step (8 or 0), each into one product, from threadgroup memory (or device
// memory with FROM_DEVICE) with a row stride of STRIDE halfs, TRANSPOSE as simdgroup_load allows. LOADS 0: the
// products use one fragment held in registers.
kernel void fragments(device const half *in [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                      uint t [[thread_position_in_threadgroup]], uint g [[thread_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup half m[64 * STRIDE];
  for (uint i = t; i < 64 * STRIDE; i += 128) m[i] = half(0.25h + 0.001h * half(i * 37 % 1013));  // no period a fragment repeats
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_half8x8 a = simdgroup_half8x8(0.5h), held;
  simdgroup_load(held, m, STRIDE);
  simdgroup_float8x8 c[8];
  FULL for (uint i = 0; i < 8; ++i) c[i] = simdgroup_float8x8(0);
  for (uint s = 0; s < steps; ++s) {
    FULL for (uint i = 0; i < 8; ++i) {
      simdgroup_half8x8 b = held;
      if (LOADS) {
        const uint row = (s * 24 + i * 8 + simd * 16) & 63;  // moves with the step, so no load is loop-invariant
        if (FROM_DEVICE) simdgroup_load(b, in + row * STRIDE, STRIDE, ulong2(0), TRANSPOSE);
        else simdgroup_load(b, m + row * STRIDE, STRIDE, ulong2(0), TRANSPOSE);
      }
      simdgroup_multiply_accumulate(c[i], a, b, c[i]);
    }
  }
  float sum = 0;
  FULL for (uint i = 0; i < 8; ++i) { const float2 e = (thread float2 &)c[i]; sum += e.x + e.y; }
  SINK(g, as_type<uint>(sum));
}
#endif
)METAL"
