// Mixture of experts: tiles of expert work over grids of several shapes, and moving rows to and from experts.
R"METAL(
#ifdef EXPERTS
// One job: TILE_ROWS rows (activations, in registers) times one column block of 64 of an expert's weights (half,
// K = 2048 rows of N = 512 columns, 2 MB an expert), the B fragments loaded from device memory. 128 threads, SIMD group
// s makes columns 16 s..16 s + 15. MODE 0: the expert is cfg.x and the column block is the threadgroup's index mod 8;
// 1: jobs[threadgroup] names both; 2: a persistent grid takes jobs from a counter until cfg.y jobs are done.
kernel void expert_tile(device const half *w [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint4 &cfg [[buffer(2)]],
                        device const uint2 *jobs [[buffer(3)]], device atomic_uint *next [[buffer(4)]],
                        threadgroup uint *share [[threadgroup(0)]], uint t [[thread_position_in_threadgroup]],
                        uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], uint g [[thread_position_in_grid]]) {
  constexpr uint K = 2048, N = 512, RF = TILE_ROWS / 8;
  simdgroup_half8x8 a[RF];
  FULL for (uint i = 0; i < RF; ++i) a[i] = simdgroup_half8x8(half(0.01h * (i + 1)));
  simdgroup_float8x8 c[RF][2];
  FULL for (uint i = 0; i < RF; ++i) { c[i][0] = simdgroup_float8x8(0); c[i][1] = simdgroup_float8x8(0); }
  uint job = tg;
  while (true) {
    uint e, col;
    if (MODE == 2) {
      if (t == 0) share[0] = atomic_fetch_add_explicit(next, 1, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      job = share[0];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (job >= cfg.y) break;
    }
    if (MODE == 0) { e = cfg.x; col = job % 8; } else { const uint2 j = jobs[job]; e = j.x; col = j.y; }
    device const half *B = w + size_t(e) * K * N + col * 64 + simd * 16;
    for (uint kk = 0; kk < K / 8; ++kk) {
      simdgroup_half8x8 b0, b1;
      simdgroup_load(b0, B + kk * 8 * N, N);
      simdgroup_load(b1, B + kk * 8 * N + 8, N);
      FULL for (uint i = 0; i < RF; ++i) {
        simdgroup_multiply_accumulate(c[i][0], a[i], b0, c[i][0]);
        simdgroup_multiply_accumulate(c[i][1], a[i], b1, c[i][1]);
      }
    }
    if (MODE != 2) break;
  }
  uint sum = 0;
  FULL for (uint i = 0; i < RF; ++i) sum ^= bits((thread float2 &)c[i][0]) ^ bits((thread float2 &)c[i][1]);
  SINK(g, sum);
}
// Moving rows of 2048 halfs (4 KB): a threadgroup of 128 copies one row, 32 bytes a thread. dst row i = src row from[i].
kernel void gather(device const uint4 *src [[buffer(0)]], device uint4 *dst [[buffer(1)]], device const uint *from [[buffer(2)]],
                   uint t [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
  device const uint4 *s = src + size_t(from[row]) * 256;
  device uint4 *d = dst + size_t(row) * 256;
  d[t] = s[t];
  d[t + 128] = s[t + 128];
}
// Combining: out row r = the sum over its 8 experts of weight x their output row, rows named by `from` (8 a row).
kernel void combine(device const half4 *rows [[buffer(0)]], device half4 *out [[buffer(1)]], device const uint *from [[buffer(2)]],
                    device const float *weight [[buffer(3)]], uint t [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
  FULL for (uint q = 0; q < 4; ++q) {
    float4 acc = 0;
    FULL for (uint k = 0; k < 8; ++k) acc += weight[row * 8 + k] * float4(rows[size_t(from[row * 8 + k]) * 512 + q * 128 + t]);
    out[size_t(row) * 512 + q * 128 + t] = half4(acc);
  }
}
#endif
)METAL"
