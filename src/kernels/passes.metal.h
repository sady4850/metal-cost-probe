// Passes: dispatch costs, tails, chains of dependent passes, and two passes at once.
R"METAL(
#ifdef PASSES
// Nothing at all.
kernel void empty() {}
// One link of a chain: each thread reads its value from the last link's buffer, does WORK dependent multiply-adds and
// writes the next buffer. The next link depends on this one only thread by thread.
kernel void link(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]], constant uint &work [[buffer(2)]],
                 uint g [[thread_position_in_grid]]) {
  float v = src[g];
  for (uint k = 0; k < work; ++k) v = fma(v, v, -0.5f);
  dst[g] = v;
}
// The same chain fused into one kernel: `links` links in registers, then one write.
kernel void links(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]], constant uint &work [[buffer(2)]],
                  constant uint &count [[buffer(3)]], uint g [[thread_position_in_grid]]) {
  float v = src[g];
  for (uint c = 0; c < count; ++c) for (uint k = 0; k < work; ++k) v = fma(v, v, -0.5f);
  dst[g] = v;
}
#endif

#ifdef PASS
// LIVE floats live over a loop of `steps`. With COUNT, threadgroups count themselves: c[PASS] while running, the most
// in c[4 + PASS]; c[8 + PASS] the most counted while the other pass had threadgroups running too, c[10] of both.
kernel void pass(device const float *in [[buffer(0)]], device uint *sink [[buffer(1)]], constant uint &steps [[buffer(2)]],
                 device atomic_uint *c [[buffer(3)]], uint t [[thread_position_in_threadgroup]], uint g [[thread_position_in_grid]]) {
  float v[LIVE];
  FULL for (uint i = 0; i < LIVE; ++i) v[i] = in[(g + i) & 4095];
  if (COUNT) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      const uint own = atomic_fetch_add_explicit(c + PASS, 1, memory_order_relaxed) + 1;
      const uint both = atomic_fetch_add_explicit(c + 2, 1, memory_order_relaxed) + 1;
      atomic_fetch_max_explicit(c + 4 + PASS, own, memory_order_relaxed);
      if (atomic_load_explicit(c + 1 - PASS, memory_order_relaxed) != 0) {
        atomic_fetch_max_explicit(c + 8 + PASS, own, memory_order_relaxed);
        atomic_fetch_max_explicit(c + 10, both, memory_order_relaxed);
      }
    }
  }
  for (uint s = 0; s < steps; ++s) { FULL for (uint i = 0; i < LIVE; ++i) v[i] = fma(v[i], v[(i + 1) % LIVE], -0.5f); }
  float sum = 0;
  FULL for (uint i = 0; i < LIVE; ++i) sum += v[i];
  SINK(g, bits(sum));
  if (COUNT) {
    threadgroup_barrier(mem_flags::mem_device);
    if (t == 0) {
      atomic_fetch_sub_explicit(c + PASS, 1, memory_order_relaxed);
      atomic_fetch_sub_explicit(c + 2, 1, memory_order_relaxed);
    }
  }
}
#endif
)METAL"
