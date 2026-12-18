// What every kernel shares. probe.mm puts each pipeline's macros in front of this source.
R"METAL(
#include <metal_stdlib>
using namespace metal;
#define FULL _Pragma("clang loop unroll(full)")
#define ONCE _Pragma("clang loop unroll(disable)")
// Each thread leaves a checksum of its results here, unconditionally, so that the compiler keeps the work. The host
// binds each dispatch that may run beside another to its own region of 2^20 words, more than any grid has threads.
#define SINK(t, v) sink[(t) & 1048575u] = (v)
inline uint bits(float x) { return as_type<uint>(x); }
inline uint bits(half x) { return as_type<ushort>(x); }
inline uint bits(half2 x) { return as_type<uint>(x); }
inline uint bits(half4 x) { const uint2 b = as_type<uint2>(x); return b.x ^ b.y; }
inline uint bits(float2 x) { return as_type<uint>(x.x) ^ as_type<uint>(x.y); }
inline uint bits(float4 x) { return as_type<uint>(x.x) ^ as_type<uint>(x.y) ^ as_type<uint>(x.z) ^ as_type<uint>(x.w); }
inline uint bits(uint x) { return x; }
inline uint bits(uint2 x) { return x.x ^ x.y; }
inline uint bits(uint4 x) { return x.x ^ x.y ^ x.z ^ x.w; }
inline uint bits(ulong x) { return uint(x) ^ uint(x >> 32); }
)METAL"
