// Memory: bandwidth by window and access, dependent-load latency, loads in flight, and a quantized matrix-vector
// product that streams its weights once.
R"METAL(
#ifdef STREAM
#ifndef INFLIGHT
#define INFLIGHT 1
#endif
// Bandwidth. With SHARED, every SIMD group walks the whole window (of `slice` Vs), starting at its own place; else
// each SIMD group owns `slice` Vs of its own. 8 accesses a step of 32 lanes, contiguous; writes only to an own slice.
struct Walk { uint steps, slice, spread, pad; };
kernel void stream(device V *data [[buffer(0)]], device uint *sink [[buffer(1)]], constant Walk &w [[buffer(2)]],
                   uint g [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint simd = g / 32;
  device V *own = SHARED ? data : data + size_t(simd) * w.slice;
  uint at = SHARED ? (simd * w.spread) % w.slice : 0;
  V sum = V(0);
  for (uint s = 0; s < w.steps; ++s) {
    FULL for (uint k = 0; k < 8; ++k) {
      if (WRITE) own[at + lane] = V(s + k + lane); else sum ^= own[at + lane];
      at += 32;
      if (at >= w.slice) at -= w.slice;
    }
  }
  SINK(g, bits(sum));
}
// Loads in flight: each lane issues INFLIGHT independent loads of V before it uses any; a SIMD group reads its own
// consecutive part of the buffer once. The loop is not unrolled, so each iteration waits for its loads.
kernel void inflight(device const V *data [[buffer(0)]], device uint *sink [[buffer(1)]], constant Walk &w [[buffer(2)]],
                     uint g [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  device const V *at = data + size_t(g / 32) * w.slice + lane;
  V sum[INFLIGHT];
  FULL for (uint k = 0; k < INFLIGHT; ++k) sum[k] = V(0);
  ONCE for (uint s = 0; s < w.steps; ++s) {
    V x[INFLIGHT];
    FULL for (uint k = 0; k < INFLIGHT; ++k) x[k] = at[k * 32];
    FULL for (uint k = 0; k < INFLIGHT; ++k) sum[k] ^= x[k];
    at += INFLIGHT * 32;
  }
  V all = V(0);
  FULL for (uint k = 0; k < INFLIGHT; ++k) all ^= sum[k];
  SINK(g, bits(all));
}
// Rows in random order: a SIMD group reads `steps` rows of `slice` Vs each, the rows named by an index table.
kernel void rows(device const V *data [[buffer(0)]], device uint *sink [[buffer(1)]], constant Walk &w [[buffer(2)]],
                 device const uint *order [[buffer(3)]], uint g [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint simd = g / 32;
  V sum[4] = {V(0), V(0), V(0), V(0)};
  for (uint s = 0; s < w.steps; ++s) {
    device const V *row = data + size_t(order[simd * w.steps + s]) * w.slice + lane;
    for (uint k = 0; k < w.slice; k += 128) {
      V x[4];
      FULL for (uint j = 0; j < 4; ++j) x[j] = row[k + j * 32];
      FULL for (uint j = 0; j < 4; ++j) sum[j] ^= x[j];
    }
  }
  SINK(g, bits(sum[0] ^ sum[1] ^ sum[2] ^ sum[3]));
}
#endif

#ifdef CHASE
// Dependent loads: each address is the value the last load returned. One lane a SIMD group; each SIMD group starts
// where its last run stopped (`at`), so that every load's line was last touched a whole cycle of the window ago.
kernel void chase(device const uint *next [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                  device uint *at [[buffer(3)]], uint g [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  if (lane != 0) return;
  uint i = at[g / 32];
  for (uint s = 0; s < steps; ++s) { FULL for (uint k = 0; k < 8; ++k) i = next[i]; }
  at[g / 32] = i;
}
#endif

#ifdef GEMV
// A matrix-vector product as decoding does it: ROWS activation rows (half, K = 4096) times weights of 4-bit (8 a
// word) or 8-bit (4 a word), with a half scale a block of 32. A SIMD group makes one output column at a time: its
// lanes split K, a block a lane; each word is decoded once into halfs and used for every row, in half dot products.
// The magic-half decoder yields a word's nibbles in the order 0, 4, 1, 5, 2, 6, 3, 7 (weights packed to suit it).
// SHARED_ACTS: every row reads the first row's activations, each from its own offset (64 halfs a row on), so that
// more rows add arithmetic and loads but no activation bytes, and no two rows compute the same products.
kernel void gemv(device const uint4 *weights [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &columns [[buffer(2)]],
                 device const half *scales [[buffer(3)]], device const half4 *x [[buffer(4)]], device float *out [[buffer(5)]],
                 uint g [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint threads [[threads_per_grid]]) {
  constexpr uint K = 4096, BLOCKS = K / 32, PER = BITS == 4 ? 1 : 2, WPW = BITS == 4 ? 8 : 4;  // uint4s a block, weights a word
  for (uint n = g / 32; n < columns; n += threads / 32) {
    float acc[ROWS];
    FULL for (uint r = 0; r < ROWS; ++r) acc[r] = 0;
    device const uint4 *col = weights + size_t(n) * BLOCKS * PER;
    for (uint b = lane; b < BLOCKS; b += 32) {
      float d[ROWS];
      FULL for (uint r = 0; r < ROWS; ++r) d[r] = 0;
      FULL for (uint p = 0; p < PER; ++p) {
        const uint4 w = col[b * PER + p];
        FULL for (uint i = 0; i < 4; ++i) {
          half q[WPW];
          if (BITS == 4 && MAGIC) {
            FULL for (uint j = 0; j < 4; ++j) {
              const half2 h = as_type<half2>(((w[i] >> (4 * j)) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
              q[2 * j] = h.x, q[2 * j + 1] = h.y;
            }
          } else if (BITS == 4) {
            FULL for (uint j = 0; j < WPW; ++j) q[j] = half((w[i] >> (4 * j)) & 15u) - 8.0h;
          } else {
            const char4 c = as_type<char4>(w[i]);
            FULL for (uint j = 0; j < WPW; ++j) q[j] = half(c[j]);
          }
          const uint k = b * 32 + (p * 4 + i) * WPW;  // the first weight's place in K
          FULL for (uint r = 0; r < ROWS; ++r) {
            FULL for (uint j = 0; j < WPW; j += 4)
              d[r] += float(dot(half4(q[j], q[j + 1], q[j + 2], q[j + 3]), x[SHARED_ACTS ? ((k + j + r * 64) % K) / 4 : (r * K + k + j) / 4]));
          }
        }
      }
      const float scale = float(scales[size_t(n) * BLOCKS + b]);
      FULL for (uint r = 0; r < ROWS; ++r) acc[r] = fma(d[r], scale, acc[r]);
    }
    FULL for (uint r = 0; r < ROWS; ++r) {
      const float total = simd_sum(acc[r]);
      if (lane == 0) out[r * columns + n] = total;
    }
  }
  SINK(g, 0u);
}
#endif
)METAL"
