// A synthetic matrix tile with quantized weights: where the time goes as its parts are added, how matrix products and
// decoding share a core, what loading matrix fragments costs, and what more threadgroups a core are worth.
#pragma once
#include "harness.h"

struct Tile {
  Probe &p;
  id<MTLBuffer> acts = nil, weights = nil;

  struct Parts { unsigned tgload, stage, device, decode, dbl, pad; };
  id<MTLComputePipelineState> pipe(Parts v) {
    return p.pipeline(@"tile", @{@"TILE" : @"1", @"TGLOAD" : @(v.tgload).stringValue, @"STAGE" : @(v.stage).stringValue,
      @"DEVICE" : @(v.device).stringValue, @"DECODE" : @(v.decode).stringValue, @"DOUBLE" : @(v.dbl).stringValue,
      @"PAD" : @(v.pad).stringValue, @"ACT_MASK" : @"65535"});
  }
  // Core cycles a threadgroup step (one 32 x 64 x 32 piece of the tile) and the threadgroups a core holds.
  struct Result { Stat cycles; unsigned resident; unsigned limit; };
  Result run(Parts v, unsigned reserve = 0) {
    if (!acts) {
      acts = p.buffer(acts, size_t(1) << 20);
      weights = p.buffer(weights, size_t(16) << 20);
      p.fillHalf(acts), p.fillHalf(weights);  // finite halfs, also where weights' bytes are spread into halfs undecoded
    }
    id<MTLComputePipelineState> q = pipe(v);
    const unsigned limit = unsigned(q.maxTotalThreadsPerThreadgroup);
    const unsigned stage = unsigned(q.staticThreadgroupMemoryLength) + std::max(reserve, 16u);
    const unsigned resident = std::min(limit / 128, 65536 / ((stage + 2047) / 2048 * 2048));
    const unsigned groups = p.cores * std::max(1u, resident) * 4;
    // Each threadgroup's part of the 16 MB of weights, in uint2s, whole steps of 128.
    const uint32_t stride = uint32_t((size_t(16) << 20) / 8 / groups / 128 * 128);
    const Stat step = p.perUnit([&](uint32_t n) -> Encode {
      return [=, this](id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:q];
        [e setBuffer:acts offset:0 atIndex:0];
        p.bindSink(e);
        [e setBytes:&n length:4 atIndex:2];
        [e setBuffer:weights offset:0 atIndex:3];
        [e setBytes:&stride length:4 atIndex:4];
        [e setThreadgroupMemoryLength:std::max(reserve, 16u) atIndex:0];
        Probe::go(e, groups, 128);
      };
    });
    return {p.cycles(step) * (double(p.cores) / groups), resident, limit};
  }

  void parts() {
    printf("A synthetic tile: 128 threads make 32 x 64 outputs, 32 of K a step: 128 products of 8 x 8 x 8, 4 core cycles each\n");
    printf("at best, so 512 core cycles a step if the core did nothing else. Core cycles a threadgroup step, by parts added:\n");
    printf("%-58s %10s %8s %8s %9s %12s %8s\n", "parts", "cycles", "of peak", "limit", "resident", "at 4 a core", "of peak");
    struct V { const char *name; Parts v; };
    const V vs[] = {
        {"products, fragments in registers", {0, 0, 0, 0, 0, 0}},
        {"+ fragments loaded from threadgroup memory", {1, 0, 0, 0, 0, 0}},
        {"+ stage written each step, 2 barriers", {1, 1, 0, 0, 0, 0}},
        {"+ the stage's data loaded from memory (no decoding)", {1, 1, 1, 0, 0, 0}},
        {"+ 4-bit decoding, magic half", {1, 1, 1, 1, 0, 0}},
        {"+ 4-bit decoding, shift, mask, convert", {1, 1, 1, 2, 0, 0}},
        {"magic half, double stage, 1 barrier", {1, 1, 1, 1, 1, 0}},
        {"shift-convert, double stage, 1 barrier", {1, 1, 1, 2, 1, 0}},
        {"magic half, single stage, rows padded by 8 halfs", {1, 1, 1, 1, 0, 8}},
        {"magic half, double stage, rows padded by 8 halfs", {1, 1, 1, 1, 1, 8}},
        {"stage from registers, 2 barriers, rows padded by 8", {1, 1, 0, 0, 0, 8}},
    };
    for (auto &x : vs) {
      const Result r = run(x.v), four = run(x.v, reserveFor(x.v, 4));
      printf("%-58s %s %7.0f%% %8u %9u %s %7.0f%%\n", x.name, Probe::fmt(r.cycles, 0, 10).c_str(), 100 * 512 / r.cycles.med, r.limit, r.resident,
             Probe::fmt(four.cycles, 0, 12).c_str(), 100 * 512 / four.cycles.med);
      p.record("tile", x.name, r.cycles, "core cycles a threadgroup step");
      p.record("tile", std::string(x.name) + ", 4 threadgroups a core", four.cycles, "core cycles a threadgroup step");
    }
    for (auto [name, v] : std::vector<std::pair<const char *, Parts>>{{"single stage (magic half)", {1, 1, 1, 1, 0, 0}}, {"double stage (magic half)", {1, 1, 1, 1, 1, 0}}}) {
      printf("\nThe tile, %s, with fewer threadgroups a core, admitted by reserving threadgroup memory:\n", name);
      for (unsigned want = 1; want <= 8; ++want) {
        const unsigned reserve = reserveFor(v, want);
        if (!reserve) continue;
        const Result r = run(v, reserve);
        if (r.resident != want) continue;
        printf("  %u resident: %s core cycles a step, %3.0f%% of peak\n", r.resident, Probe::fmt(r.cycles, 0, 8).c_str(), 100 * 512 / r.cycles.med);
        p.record("tile occupancy", std::string(name) + ", " + std::to_string(r.resident) + " threadgroups a core", r.cycles, "core cycles a threadgroup step");
      }
    }
  }
  // Threadgroup memory to reserve so that `want` threadgroups fit a core (64 KB in steps of 2 KB), 0 if they cannot.
  unsigned reserveFor(Parts v, unsigned want) {
    const unsigned stat = unsigned(pipe(v).staticThreadgroupMemoryLength);
    const unsigned total = 65536 / want / 2048 * 2048;
    // A threadgroup may have at most 32 KB (maxThreadgroupMemoryLength), so one threadgroup a core cannot be forced.
    if (total > 32768 || total < stat + 16 || 65536 / total != want) return 0;
    return (total - stat) / 16 * 16;
  }

  // The mixed kernel for one mode: its runs of n steps, with `simds` SIMD groups held resident a core (threadgroups of
  // 128, as many a core as the threadgroup memory each reserves allows; 8 rounds of the grid).
  std::function<Encode(uint32_t)> mixedRuns(unsigned mode, unsigned words, unsigned simds) {
    auto q = p.pipeline(@"mixed", @{@"MIXED" : @"1", @"MODE" : @(mode).stringValue, @"WORDS" : @(words).stringValue});
    lastLimit = unsigned(q.maxTotalThreadsPerThreadgroup);
    const unsigned perCore = simds / 4, memory = 65536 / perCore / 2048 * 2048;
    const unsigned groups = p.cores * perCore * 8;
    return [=, this](uint32_t n) -> Encode {
      return [=, this](id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:q];
        p.bindIn(e, 'u');
        [e setBytes:&n length:4 atIndex:2];
        [e setThreadgroupMemoryLength:memory atIndex:0];
        Probe::go(e, groups, 128);
      };
    };
  }
  unsigned lastLimit = 0;
  void mixedRun() {
    printf("Matrix products beside decoding: core cycles a SIMD group step, with SIMD groups held resident a core. A step is\n");
    printf("16 products and 1-4 4-bit words decoded (magic half) into 4 B fragments each. 'beside': both, the products\n");
    printf("independent of the decoding; 'same step' / 'step ahead': the products use the decoded fragments.\n");
    printf("%6s %6s %10s %10s %10s %10s %10s %10s %14s %14s\n", "SIMDs", "words", "products", "decoding", "sum", "beside", "same step", "step ahead",
           "beside-prod.", "same-beside");
    for (unsigned simds : {8, 16, 24}) {
      for (unsigned words : {1, 2, 4}) {
        // The five modes in the same rounds, in a random order each round.
        std::vector<std::function<Encode(uint32_t)>> ofs;
        unsigned limits[5];
        for (unsigned mode = 0; mode < 5; ++mode) ofs.push_back(mixedRuns(mode, words, simds)), limits[mode] = lastLimit;
        const std::vector<Stat> sec = p.perUnitMany(ofs);
        Stat r[5];
        double clocks[5];
        for (unsigned mode = 0; mode < 5; ++mode) r[mode] = p.manyCycles[mode] / (simds * 8), clocks[mode] = p.manyGhz[mode];
        (void)sec;
        printf("%6u %6u %s %s %10.1f %s %s %s %14.1f %14.1f\n", simds, words, Probe::fmt(r[0], 1, 10).c_str(), Probe::fmt(r[1], 1, 10).c_str(),
               r[0].med + r[1].med, Probe::fmt(r[2], 1, 10).c_str(), Probe::fmt(r[3], 1, 10).c_str(), Probe::fmt(r[4], 1, 10).c_str(),
               r[2].med - r[0].med, r[3].med - r[2].med);
        unsigned least = 1024;
        for (unsigned m = 0; m < 5; ++m) least = std::min(least, limits[m]);
        if (least / 32 < simds) printf("       (a pipeline's thread limit is %u: fewer than %u SIMD groups fit a core)\n", least, simds);
        const char *names[] = {"products alone", "decoding alone", "beside", "same step", "a step ahead"};
        for (unsigned m = 0; m < 5; ++m) {
          p.ghz = clocks[m];
          p.record("mixed", std::to_string(simds) + " SIMD groups, " + std::to_string(words) + " words, " + names[m], r[m], "core cycles a SIMD group step");
        }
      }
    }
  }

  void fragments() {
    printf("Loading 8 x 8 half fragments (simdgroup_load), each into one product: core cycles a load and product, a SIMD group\n");
    printf("(16 SIMD groups a core); 'load' subtracts the product alone, with its fragment in registers\n");
    printf("%-44s %10s %10s\n", "from", "with product", "load");
    id<MTLBuffer> dev = p.buffer(acts, size_t(1) << 20);
    p.fillHalf(dev);
    auto measure = [&](unsigned loads, unsigned stride, unsigned transpose, unsigned device) {
      auto q = p.pipeline(@"fragments", @{@"FRAGMENTS" : @"1", @"LOADS" : @(loads).stringValue, @"STRIDE" : @(stride).stringValue,
        @"TRANSPOSE" : transpose ? @"true" : @"false", @"FROM_DEVICE" : @(device).stringValue});
      const unsigned groups = p.cores * 4;
      const Stat step = p.perUnit([&](uint32_t n) -> Encode {
        return [=, this](id<MTLComputeCommandEncoder> e) {
          [e setComputePipelineState:q];
          [e setBuffer:dev offset:0 atIndex:0];
          p.bindSink(e);
          [e setBytes:&n length:4 atIndex:2];
          Probe::go(e, groups, 128);
        };
      });
      return p.cycles(step) / (8.0 * 16);
    };
    const Stat alone = measure(0, 64, 0, 0);
    printf("%-44s %s %10s\n", "(products alone, fragment in registers)", Probe::fmt(alone, 2, 10).c_str(), "-");
    struct F { const char *name; unsigned stride, transpose, device; };
    const F fs[] = {{"threadgroup, row stride 8 halfs", 8, 0, 0}, {"threadgroup, stride 16", 16, 0, 0}, {"threadgroup, stride 32", 32, 0, 0},
                    {"threadgroup, stride 40 (32 + 8)", 40, 0, 0}, {"threadgroup, stride 64", 64, 0, 0}, {"threadgroup, stride 72 (64 + 8)", 72, 0, 0},
                    {"threadgroup, stride 64, transposed", 64, 1, 0}, {"threadgroup, stride 72, transposed", 72, 1, 0},
                    {"device memory (cached), stride 64", 64, 0, 1}, {"device memory (cached), stride 64, transposed", 64, 1, 1}};
    for (auto &f : fs) {
      const Stat c = measure(1, f.stride, f.transpose, f.device);
      printf("%-44s %s %10.2f\n", f.name, Probe::fmt(c, 2, 10).c_str(), c.med - alone.med);
      p.record("fragments", f.name, c, "core cycles a load and product");
    }
  }

  void run() {
    for (auto f : {&Tile::parts, &Tile::mixedRun, &Tile::fragments}) {
      (this->*f)();
      p.clockNote();
      printf("\n");
    }
  }
};
