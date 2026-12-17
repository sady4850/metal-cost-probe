// metal-cost-probe: what an Apple GPU core pays for matrix products, loads and barriers, what each level of memory
// delivers, and how passes share the GPU. One test a table; every figure comes with the case that it was measured in.
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static const char *const kSource =
#include "probe.metal.h"
    ;

struct Walk { uint32_t steps, mask, spread; };
using Macros = NSDictionary<NSString *, NSString *> *;

struct Probe {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];
  NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines = [NSMutableDictionary new];
  id<MTLBuffer> small = [device newBufferWithLength:1 << 16 options:MTLResourceStorageModeShared];
  id<MTLBuffer> counters = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
  id<MTLBuffer> big = nil;
  unsigned cores = gpuCores(), reps = 9;
  double ghz = 0;
  FILE *csv = nullptr;

  Probe() {
    for (unsigned i = 0; i < 16384; ++i) ((float *)small.contents)[i] = float(i % 1024) * 1e-6f;
  }

  static unsigned gpuCores() {
    io_iterator_t it = 0;
    unsigned cores = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) == KERN_SUCCESS) {
      while (io_object_t o = IOIteratorNext(it)) {
        NSNumber *n = CFBridgingRelease(IORegistryEntrySearchCFProperty(o, kIOServicePlane, CFSTR("gpu-core-count"), nullptr, kIORegistryIterateRecursively));
        if (n) cores = n.unsignedIntValue;
        IOObjectRelease(o);
      }
      IOObjectRelease(it);
    }
    return cores;
  }

  id<MTLComputePipelineState> pipeline(NSString *name, Macros macros) {
    NSMutableString *key = [name mutableCopy];
    for (NSString *k in [macros.allKeys sortedArrayUsingSelector:@selector(compare:)]) [key appendFormat:@" %@=%@", k, macros[k]];
    if (id<MTLComputePipelineState> p = pipelines[key]) return p;
    // In the source, as preprocessorMacros splits a value at its spaces.
    NSMutableString *source = [NSMutableString new];
    for (NSString *k in macros) [source appendFormat:@"#define %@ %@\n", k, macros[k]];
    [source appendString:@(kSource)];
    NSError *e = nil;
    id<MTLLibrary> l = [device newLibraryWithSource:source options:nil error:&e];
    if (!l) throw std::runtime_error(std::string("compile ") + key.UTF8String + ": " + e.localizedDescription.UTF8String);
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:[l newFunctionWithName:name] error:&e];
    if (!p) throw std::runtime_error(std::string("pipeline ") + key.UTF8String + ": " + e.localizedDescription.UTF8String);
    return pipelines[key] = p;
  }

  using Encode = std::function<void(id<MTLComputeCommandEncoder>)>;
  double once(const Encode &encode, bool concurrent = false) {
    id<MTLCommandBuffer> c = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [c computeCommandEncoderWithDispatchType:concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
    encode(e);
    [e endEncoding];
    [c commit];
    [c waitUntilCompleted];
    if (c.error) throw std::runtime_error(c.error.localizedDescription.UTF8String);
    return c.GPUEndTime - c.GPUStartTime;
  }
  // Seconds: the fastest of the runs, after one that is not counted.
  double best(const Encode &encode, bool concurrent = false) {
    once(encode, concurrent);
    double t = 1e9;
    for (unsigned i = 0; i < reps; ++i) t = std::min(t, once(encode, concurrent));
    return t;
  }
  static void go(id<MTLComputeCommandEncoder> e, unsigned groups, unsigned threads) {
    [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  }
  void record(const std::string &test, const std::string &what, double value, const char *unit) {
    if (csv) fprintf(csv, "%s,\"%s\",%.5g,%s\n", test.c_str(), what.c_str(), value, unit);
  }

  // Steps that make a run about `seconds` long, found by doubling from a short one.
  uint32_t steps(const std::function<Encode(uint32_t)> &of, double seconds = 8e-3) {
    uint32_t n = 16;
    while (n < (1u << 24)) {
      const double t = once(of(n));
      if (t > seconds / 8) return std::max(1u, uint32_t(n * std::min(16.0, seconds / t)));
      n *= 4;
    }
    return n;
  }

  // Core cycles a SIMD group instruction of `perStep` in the loop of `p`: the whole GPU's time over the instructions a core ran.
  struct Rate { double cycles, seconds, perSecond; };
  Rate instruction(id<MTLComputePipelineState> p, unsigned perStep, unsigned simds) {
    const unsigned groups = cores * simds;
    auto of = [&](uint32_t n) -> Encode {
      return [=, this](id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:p];
        [e setBuffer:small offset:0 atIndex:0];
        [e setBytes:&n length:4 atIndex:1];
        go(e, groups, 32);
      };
    };
    const uint32_t n = steps(of);
    // The difference to a run half as long: without start, end and the first values.
    const double t = best(of(n)) - best(of(n / 2));
    const double perCore = double(n - n / 2) * perStep * simds;
    return {t * ghz * 1e9 / perCore, t, perCore * cores / t};
  }
  id<MTLComputePipelineState> scalar(NSString *type, NSString *op, unsigned chains) {
    return pipeline(@"op", @{@"T" : type, @"OPERATION" : op, @"CHAINS" : @(chains).stringValue});
  }
  // The GPU's highest clock in the system's table of its states (frequency and voltage pairs), or 0.
  static double topClock() {
    io_iterator_t it = 0;
    double top = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceNameMatching("pmgr"), &it) == KERN_SUCCESS) {
      while (io_object_t o = IOIteratorNext(it)) {
        NSData *d = CFBridgingRelease(IORegistryEntryCreateCFProperty(o, CFSTR("voltage-states9"), nullptr, 0));
        for (size_t i = 0; i + 8 <= d.length; i += 8) {
          uint32_t f;
          memcpy(&f, (const char *)d.bytes + i, 4);
          top = std::max(top, f < 10000000 ? f * 1e3 : double(f));  // newer chips count in kHz
        }
        IOObjectRelease(o);
      }
      IOObjectRelease(it);
    }
    return top / 1e9;
  }
  // The clock that turns time into cycles: the table's top, if matrix products reach 128 fp32 FMAs a core and cycle at
  // it (within 10%), else the clock at which they would. Scalar FMAs alone stay some 10% short of that peak.
  void clock() {
    ghz = 1;
    double scalars = 0, products = 0;
    for (NSString *operation in @[ @"fma(x, x, y)", @"(x + y)" ])
      for (unsigned chains : {2, 4})
        for (unsigned simds : {24, 48, 88}) scalars = std::max(scalars, instruction(scalar(@"float", operation, chains), 16 * chains, simds).perSecond * 32);
    for (unsigned chains : {8, 16})
      for (unsigned simds : {4, 12, 16}) products = std::max(products, instruction(matrix("half", "float", "float", chains), 4 * chains, simds).perSecond * 512);
    const double peak = std::max(scalars, products) / (128.0 * cores) / 1e9, top = topClock();
    const bool table = top > 0 && peak > 0.9 * top;  // a peak above the top is the noise of a difference of two runs
    ghz = table ? top : peak;
    printf("clock: %.3f GHz, %s; fp32 multiply-adds: %.2f T a second in matrix products, %.2f T in scalar code, %.2f T is 128 a core and cycle\n", ghz,
           table ? "the system's top state, which the rate of matrix products agrees with" : "from the rate of matrix products (the system's table does not match: a busy or throttled GPU?)",
           products / 1e12, scalars / 1e12, ghz * cores * 128 / 1e3);
    record("clock", "GHz", ghz, "GHz"), record("clock", "matrix products", products / 1e12, "T fp32 FMA a second"), record("clock", "scalar operations", scalars / 1e12, "T fp32 operations a second");
  }
  id<MTLComputePipelineState> matrix(const char *a, const char *b, const char *c, unsigned chains) {
    return pipeline(@"op", @{@"MATRIX" : @"1", @"CHAINS" : @(chains).stringValue, @"TE" : @(c),
      @"TA" : [NSString stringWithFormat:@"simdgroup_%s8x8", a], @"TB" : [NSString stringWithFormat:@"simdgroup_%s8x8", b], @"TC" : [NSString stringWithFormat:@"simdgroup_%s8x8", c]});
  }

  void matrices() {
    printf("8 x 8 x 8 products, D = A B + C: core cycles each (4 is 128 FMAs a cycle), by SIMD groups a core\n");
    printf("%-18s %8s %9s %9s %9s %9s %12s\n", "A, B, C", "chains", "1", "4", "8", "16", "latency, cyc");
    struct { const char *a, *b, *c; } types[] = {{"half", "float", "float"}, {"half", "half", "float"}, {"float", "float", "float"}, {"half", "half", "half"}};
    for (auto &t : types)
      for (unsigned chains : {1, 2, 4, 8, 16}) {
        id<MTLComputePipelineState> p = matrix(t.a, t.b, t.c, chains);
        const std::string name = std::string(t.a) + ", " + t.b + ", " + t.c;
        printf("%-18s %8u", name.c_str(), chains);
        double one = 0;
        for (unsigned simds : {1, 4, 8, 16}) {
          const double c = instruction(p, 4 * chains, simds).cycles;
          if (simds == 1) one = c;
          printf(" %9.1f", c);
          record("matrix", name + " chains " + std::to_string(chains) + " SIMD groups " + std::to_string(simds), c, "core cycles");
        }
        // One chain alone waits for each product before the next.
        if (chains == 1) printf(" %12.1f", one);
        printf("\n");
      }
  }

  void scalars() {
    printf("Scalar operations: core cycles a SIMD group instruction (0.25 is the peak), chains x SIMD groups a core\n");
    printf("%-16s %9s %9s %9s %9s %12s\n", "operation", "1 x 1", "1 x 8", "4 x 8", "4 x 48", "latency, cyc");
    struct { NSString *type, *op; const char *name; } ops[] = {
        {@"float", @"fma(x, x, y)", "x x + y fp32"}, {@"half", @"fma(x, x, y)", "x x + y fp16"}, {@"float", @"(x + y)", "add fp32"},
        {@"half", @"(x + y)", "add fp16"}, {@"uint", @"(x + y)", "add u32"}, {@"uint", @"(x * y)", "multiply u32"},
        {@"uint", @"((x >> 3) ^ y)", "shift, xor u32"}, {@"uint", @"((x >> (y & 7)) ^ y)", "var. shift u32"}, {@"ulong", @"(x + y)", "add u64"},
        {@"ulong", @"(x * y)", "multiply u64"}, {@"ulong", @"(x + ulong(uint(y)) * 2048)", "x + 2048 y u64"}};
    for (auto &o : ops) {
      printf("%-16s", o.name);
      double one = 0;
      for (auto [chains, simds] : std::vector<std::pair<unsigned, unsigned>>{{1, 1}, {1, 8}, {4, 8}, {4, 48}}) {
        const double c = instruction(scalar(o.type, o.op, chains), 16 * chains, simds).cycles;
        if (!one) one = c;
        printf(" %9.2f", c);
        record("scalar", std::string(o.name) + " chains " + std::to_string(chains) + " SIMD groups " + std::to_string(simds), c, "core cycles");
      }
      printf(" %12.1f\n", one);
    }
  }

  void localMemory() {
    printf("Threadgroup memory, 16 bytes a lane, contiguous; and barriers (threadgroups of 128)\n");
    for (unsigned write : {0, 1}) {
      id<MTLComputePipelineState> p = pipeline(@"local_memory", @{@"LOCAL" : @(write).stringValue, @"BARRIER" : @"0", @"WORK" : @"1"});
      for (unsigned groupsACore : {1, 4, 8}) {
        auto of = [&](uint32_t n) -> Encode {
          return [=, this](id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:p];
            [e setBuffer:small offset:0 atIndex:0];
            [e setBytes:&n length:4 atIndex:1];
            [e setThreadgroupMemoryLength:8192 atIndex:0];
            go(e, cores * groupsACore, 128);
          };
        };
        const uint32_t n = steps(of);
        const double t = best(of(n)) - best(of(n / 2)), bytes = double(n - n / 2) * 8 * 16 * 128 * groupsACore;
        const double perCycle = bytes / (t * ghz * 1e9);
        printf("  %-5s %u threadgroups a core: %6.1f bytes a core and cycle, %6.0f GB/s in all\n", write ? "write" : "read", groupsACore, perCycle, bytes * cores / t / 1e9);
        record("threadgroup memory", std::string(write ? "write" : "read") + " threadgroups " + std::to_string(groupsACore), perCycle, "bytes a core cycle");
      }
    }
    for (unsigned work : {0, 8, 32}) {
      double with[3];
      unsigned i = 0;
      printf("  a threadgroup barrier after %3u dependent FMAs adds, core cycles a threadgroup and step, with 1, 2, 4 threadgroups a core:", work);
      for (unsigned groupsACore : {1, 2, 4}) {
        double time[2];
        for (unsigned barrier : {0, 1}) {
          if (!work && !barrier) { time[0] = 0; continue; }
          id<MTLComputePipelineState> p = pipeline(@"barriers", @{@"LOCAL" : @"0", @"BARRIER" : @(barrier).stringValue, @"WORK" : @(work).stringValue});
          auto of = [&](uint32_t n) -> Encode {
            return [=, this](id<MTLComputeCommandEncoder> e) {
              [e setComputePipelineState:p];
              [e setBuffer:small offset:0 atIndex:0];
              [e setBytes:&n length:4 atIndex:1];
              go(e, cores * groupsACore, 128);
            };
          };
          const uint32_t n = steps(of);
          time[barrier] = (best(of(n)) - best(of(n / 2))) / (n - n / 2);
        }
        with[i] = (time[1] - time[0]) * ghz * 1e9 / groupsACore;
        printf(" %6.1f", with[i]);
        record("barrier", "after " + std::to_string(work) + " FMAs, threadgroups " + std::to_string(groupsACore), with[i], "core cycles");
        ++i;
      }
      printf("\n");
    }
  }

  void need(size_t bytes) {
    if (!big || big.length < bytes) big = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!big) throw std::runtime_error("no room for the memory test's buffer");
    memset(big.contents, 1, big.length);
  }
  static std::string size(size_t b) { return b >= (1 << 20) ? std::to_string(b >> 20) + " MB" : std::to_string(b >> 10) + " KB"; }

  void bandwidth(size_t largest) {
    need(largest);
    printf("Bandwidth against the size of the window that every core walks (16 bytes a lane, %u SIMD groups a core)\n", 16);
    printf("%8s %12s %18s %12s\n", "window", "read, GB/s", "bytes/core/cycle", "write, GB/s");
    const unsigned simds = cores * 16;
    for (size_t window = 2048; window <= largest; window *= 2) {
      double gb[2];
      for (unsigned write : {0, 1}) {
        id<MTLComputePipelineState> p = pipeline(@"stream", @{@"STREAM" : @(write).stringValue, @"WORD" : @"uint4"});
        Walk w{0, uint32_t(window / 16 - 1), uint32_t(std::max<size_t>(32, window / 16 / simds / 32 * 32))};
        // Large windows: each SIMD group reads its own part, all of the window together. Small ones: again and again.
        const size_t total = std::max<size_t>(window, size_t(1) << 30);
        w.steps = uint32_t(total / (simds * size_t(4096)));
        const double t = best([=, this](id<MTLComputeCommandEncoder> e) {
          [e setComputePipelineState:p];
          [e setBuffer:big offset:0 atIndex:0];
          [e setBuffer:counters offset:0 atIndex:1];
          [e setBytes:&w length:sizeof w atIndex:2];
          go(e, simds, 32);
        });
        gb[write] = double(w.steps) * simds * 4096 / t / 1e9;
        record("bandwidth", std::string(write ? "write " : "read ") + size(window), gb[write], "GB/s");
      }
      printf("%8s %12.0f %18.1f %12.0f\n", size(window).c_str(), gb[0], gb[0] / cores / ghz, gb[1]);
    }
  }

  void latency(size_t largest) {
    need(largest);
    printf("Latency of a dependent load against the window (one lane a core, random order, a line of 128 bytes each)\n");
    printf("%8s %10s %12s\n", "window", "ns", "core cycles");
    id<MTLComputePipelineState> p = pipeline(@"chase", @{@"STREAM" : @"0", @"WORD" : @"uint4"});
    std::mt19937 random(1);
    for (size_t window = 2048; window <= largest; window *= 2) {
      const uint32_t lines = uint32_t(window / 128);
      std::vector<uint32_t> order(lines);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), random);
      uint32_t *next = (uint32_t *)big.contents;
      for (uint32_t i = 0; i < lines; ++i) next[size_t(order[i]) * 32] = order[(i + 1) % lines] * 32;
      Walk w{0, uint32_t(window / 4 - 1), uint32_t(std::max(1u, lines / cores) * 32)};
      auto of = [&](uint32_t n) -> Encode {
        Walk v = w;
        v.steps = n;
        return [=, this](id<MTLComputeCommandEncoder> e) {
          [e setComputePipelineState:p];
          [e setBuffer:big offset:0 atIndex:0];
          [e setBuffer:counters offset:0 atIndex:1];
          [e setBytes:&v length:sizeof v atIndex:2];
          go(e, cores, 32);
        };
      };
      const uint32_t n = steps(of);
      const double ns = (best(of(n)) - best(of(n / 2))) / ((n - n / 2) * 8.0) * 1e9;
      printf("%8s %10.0f %12.0f\n", size(window).c_str(), ns, ns * ghz);
      record("latency", size(window), ns, "ns");
    }
  }

  id<MTLComputePipelineState> passPipeline(unsigned live, unsigned which) {
    return pipeline(@"pass", @{@"LIVE" : @(live).stringValue, @"PASS" : @(which).stringValue});
  }
  void encodePass(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, unsigned groups, uint32_t n) {
    [e setComputePipelineState:p];
    [e setBuffer:small offset:0 atIndex:0];
    [e setBytes:&n length:4 atIndex:1];
    [e setBuffer:counters offset:0 atIndex:2];
    go(e, groups, 128);
  }

  void launch() {
    printf("Launching: an empty kernel, core nanoseconds a threadgroup, and a dispatch's own cost\n");
    id<MTLComputePipelineState> p = scalar(@"float", @"fma(x, x, y)", 1);
    const uint32_t none = 0;
    for (unsigned threads : {32, 64, 128, 256, 512, 1024}) {
      auto of = [&](unsigned groups, unsigned dispatches) -> Encode {
        return [=, this](id<MTLComputeCommandEncoder> e) {
          [e setComputePipelineState:p];
          [e setBuffer:small offset:0 atIndex:0];
          [e setBytes:&none length:4 atIndex:1];
          for (unsigned i = 0; i < dispatches; ++i) go(e, groups, threads);
        };
      };
      const unsigned n = cores * 8192 * 32 / threads * 4;
      const double ns = (best(of(2 * n, 1)) - best(of(n, 1))) * 1e9 / (n / cores);
      const double each = (best(of(cores, 1025)) - best(of(cores, 1))) / 1024 * 1e6;
      printf("  %4u threads: %6.1f ns a threadgroup on its core, %5.1f ns a SIMD group; a serial dispatch of one threadgroup a core: %.2f us\n", threads, ns, ns / (threads / 32.), each);
      record("launch", std::to_string(threads) + " threads", ns, "core ns a threadgroup");
      record("dispatch", std::to_string(threads) + " threads", each, "us");
    }
  }

  void tails() {
    const unsigned live = 80;
    id<MTLComputePipelineState> p = passPipeline(live, 0);
    const unsigned fit = unsigned(p.maxTotalThreadsPerThreadgroup) / 128;
    printf("Tails: 24 dispatches of a kernel of which a core runs %u threadgroups at once; the share of the full rate\n", fit);
    printf("%14s %12s %12s %12s\n", "a core's share", "threadgroups", "one by one", "overlapping");
    const uint32_t n = 3000;
    const unsigned many = cores * fit * 64;
    const double full = many / best([&](id<MTLComputeCommandEncoder> e) { encodePass(e, p, many, n); });
    for (double share : {1.0, 2.0, 3.0, 4.0, 4.0 + 1.0 / cores, 5.0, 6.0, 7.0, 8.0, 9.0, 12.0, 16.0, 17.0, 32.0, 64.0}) {
      const unsigned groups = unsigned(share * cores + 0.5);
      double r[2];
      for (unsigned c : {0, 1})
        r[c] = groups * 24. / best([&](id<MTLComputeCommandEncoder> e) { for (unsigned i = 0; i < 24; ++i) encodePass(e, p, groups, n); }, c) / full;
      printf("%14.2f %12u %12.2f %12.2f\n", share, groups, r[0], r[1]);
      record("tail", std::to_string(groups) + " threadgroups, one by one", r[0], "of the full rate");
      record("tail", std::to_string(groups) + " threadgroups, overlapping", r[1], "of the full rate");
    }
  }

  void mix() {
    printf("Two passes at once (a concurrent encoder): threadgroups of 128 resident a core, the most at one time while both run\n");
    printf("%22s %10s %10s %10s %10s %10s\n", "live floats, A and B", "A alone", "B alone", "A", "B", "together");
    for (auto [a, b] : std::vector<std::pair<unsigned, unsigned>>{{80, 80}, {80, 48}, {104, 104}, {104, 48}}) {
      id<MTLComputePipelineState> p[2] = {passPipeline(a, 0), passPipeline(b, 1)};
      const unsigned groups = cores * 64;
      auto run = [&](bool first, bool second) {
        std::vector<double> m[5];
        for (unsigned k = 0; k < reps; ++k) {
          memset(counters.contents, 0, 64);
          once([&](id<MTLComputeCommandEncoder> e) {
            if (first) encodePass(e, p[0], groups, 60000 / a);
            if (second) encodePass(e, p[1], groups, 60000 / b);
          }, true);
          for (unsigned i = 0; i < 5; ++i) m[i].push_back(double(((uint32_t *)counters.contents)[(unsigned[]){4, 5, 8, 9, 10}[i]]) / cores);
        }
        for (auto &v : m) std::sort(v.begin(), v.end());
        return std::vector<double>{m[0][reps / 2], m[1][reps / 2], m[2][reps / 2], m[3][reps / 2], m[4][reps / 2]};
      };
      const auto one = run(true, false), two = run(false, true), both = run(true, true);
      printf("%16u, %4u %10.2f %10.2f %10.2f %10.2f %10.2f\n", a, b, one[0], two[1], both[2], both[3], both[4]);
      const std::string name = std::to_string(a) + " and " + std::to_string(b);
      record("mix", name + ": A alone", one[0], "threadgroups a core"), record("mix", name + ": B alone", two[1], "threadgroups a core");
      record("mix", name + ": A", both[2], "threadgroups a core"), record("mix", name + ": B", both[3], "threadgroups a core");
      record("mix", name + ": together", both[4], "threadgroups a core");
    }
  }

  void overlap() {
    need(size_t(256) << 20);
    printf("A pass bound by memory beside one bound by arithmetic: milliseconds\n");
    id<MTLComputePipelineState> stream = pipeline(@"stream", @{@"STREAM" : @"0", @"WORD" : @"uint4"});
    id<MTLComputePipelineState> product = matrix("half", "float", "float", 8);
    const unsigned simds = cores * 64;
    const Walk w{uint32_t((size_t(256) << 20) / 4096 / simds), (256u << 16) - 1, (256u << 16) / simds};
    auto memory = [&](id<MTLComputeCommandEncoder> e) {
      [e setComputePipelineState:stream];
      [e setBuffer:big offset:0 atIndex:0];
      [e setBuffer:counters offset:0 atIndex:1];
      [e setBytes:&w length:sizeof w atIndex:2];
      for (unsigned i = 0; i < 4; ++i) go(e, simds, 32);
    };
    const uint32_t n = 400;
    auto arithmetic = [&](id<MTLComputeCommandEncoder> e) {
      [e setComputePipelineState:product];
      [e setBuffer:small offset:0 atIndex:0];
      [e setBytes:&n length:4 atIndex:1];
      go(e, cores * 64, 32);
    };
    // The four cases take turns, so that a change of the GPU's state meets them all; the median of the rounds.
    std::vector<double> v[4];
    for (unsigned k = 0; k < 4 * reps + 1; ++k) {
      const double t[4] = {once(memory, true), once(arithmetic, true), once([&](id<MTLComputeCommandEncoder> e) { memory(e); arithmetic(e); }),
                           once([&](id<MTLComputeCommandEncoder> e) { memory(e); arithmetic(e); }, true)};
      for (unsigned i = 0; k && i < 4; ++i) v[i].push_back(t[i] * 1e3);
    }
    for (auto &x : v) std::sort(x.begin(), x.end());
    const double m = v[0][2 * reps], a = v[1][2 * reps], serial = v[2][2 * reps], together = v[3][2 * reps];
    printf("  memory alone %.2f, arithmetic alone %.2f, one after the other %.2f, at once %.2f (%.2f of the sum; %.2f would be the longer alone)\n",
           m, a, serial, together, together / (m + a), std::max(m, a) / (m + a));
    record("overlap", "memory alone", m, "ms"), record("overlap", "arithmetic alone", a, "ms");
    record("overlap", "one after the other", serial, "ms"), record("overlap", "at once", together, "ms");
  }

  void env() {
    NSProcessInfo *i = NSProcessInfo.processInfo;
    printf("GPU: %s, %u cores\nmacOS: %s\nLow Power Mode: %s\nruns a case: %u\nfamilies:", device.name.UTF8String, cores,
           i.operatingSystemVersionString.UTF8String, i.lowPowerModeEnabled ? "on" : "off", reps);
    for (int f = 1; f <= 12; ++f) if ([device supportsFamily:MTLGPUFamily(MTLGPUFamilyApple1 + f - 1)]) printf(" Apple%d", f);
    printf("\n");
  }
};

static int usage() {
  fprintf(stderr, "usage: probe [all|env|instructions|memory|passes] [--reps N] [--window MB] [--csv FILE]\n");
  return 2;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      Probe probe;
      if (!probe.device || !probe.cores) throw std::runtime_error("no Apple GPU found");
      std::string mode = "all";
      size_t window = 256;
      bool named = false;
      for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--", 0) != 0) { if (named) return usage(); mode = a; named = true; continue; }
        if (++i == argc) return usage();
        if (a == "--reps") probe.reps = unsigned(strtoul(argv[i], nullptr, 0));
        else if (a == "--window") window = strtoul(argv[i], nullptr, 0);
        else if (a == "--csv") {
          probe.csv = fopen(argv[i], "a");
          if (!probe.csv) throw std::runtime_error(std::string("cannot open ") + argv[i]);
          if (ftell(probe.csv) == 0) fprintf(probe.csv, "test,case,value,unit\n");
        } else return usage();
      }
      const bool all = mode == "all";
      if (!probe.reps || window < 1 || window > 4096 || (window & (window - 1))) return usage();
      if (!all && mode != "env" && mode != "instructions" && mode != "memory" && mode != "passes") return usage();
      if (all || mode == "env") probe.env();
      if (mode == "env") return 0;
      probe.clock();
      if (all || mode == "instructions") { printf("\n"); probe.matrices(); printf("\n"); probe.scalars(); printf("\n"); probe.localMemory(); }
      if (all || mode == "memory") { printf("\n"); probe.bandwidth(window << 20); printf("\n"); probe.latency(window << 20); }
      if (all || mode == "passes") { printf("\n"); probe.launch(); printf("\n"); probe.tails(); printf("\n"); probe.mix(); printf("\n"); probe.overlap(); }
      if (probe.csv) fclose(probe.csv);
    } catch (const std::exception &e) { fprintf(stderr, "probe: %s\n", e.what()); return 1; }
  }
}
