// Instructions: what a core pays for scalar expressions, matrix products, weight decoders, threadgroup memory,
// barriers and reductions.
#pragma once
#include "harness.h"
#include <map>

struct Instructions {
  Probe &p;

  // Seconds a step of `pipe`, `simds` SIMD groups a core in threadgroups of `threads`, `rounds` rounds of them.
  Stat stepTime(id<MTLComputePipelineState> pipe, char in, unsigned simds, unsigned threads = 32, unsigned rounds = 1, unsigned memory = 0) {
    const unsigned groups = p.cores * simds * 32 / threads * rounds;
    return p.perUnit([&](uint32_t n) -> Encode {
      return [=, this](id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:pipe];
        p.bindIn(e, in);
        [e setBytes:&n length:4 atIndex:2];
        if (memory) [e setThreadgroupMemoryLength:memory atIndex:0];
        Probe::go(e, groups, threads);
      };
    });
  }
  // Core cycles an operation a SIMD group: a step's time over the operations a core runs in it, `ops` a SIMD group.
  Stat perOp(Stat step, double ops, unsigned simds, unsigned rounds = 1) const { return p.cycles(step) / (ops * simds * rounds); }

  id<MTLComputePipelineState> matrix(const char *a, const char *b, const char *c, unsigned chains) {
    return p.pipeline(@"product", @{@"MATRIX" : @"1", @"CHAINS" : @(chains).stringValue, @"TE" : @(c),
      @"TA" : [NSString stringWithFormat:@"simdgroup_%s8x8", a], @"TB" : [NSString stringWithFormat:@"simdgroup_%s8x8", b],
      @"TC" : [NSString stringWithFormat:@"simdgroup_%s8x8", c]});
  }
  // The rate of matrix products in fp32 multiply-adds a second, in the case that came closest to the peak.
  double matrixRate() {
    const Stat s = stepTime(matrix("half", "float", "float", 16), 'f', 16, 32, 8);
    return 4.0 * 16 * 16 * 8 * p.cores * 512 / s.med;
  }

  // The clock: figures in cycles use the average clock that IOReport saw during each measurement; the nominal clock is
  // the top of the system's table. The rate of matrix products, at the start and again at the end, is a check.
  void clock() {
    p.nominalGhz = p.clock.top();
    p.ghz = p.nominalGhz;
    if (!p.clock.works()) {
      p.ghz = 1;
      const double rate = matrixRate();
      p.nominalGhz = p.ghz = rate / (128.0 * p.cores) / 1e9;
      printf("clock: no performance states to read; cycles at %.3f GHz, the clock at which matrix products would reach 128 multiply-adds a core and cycle\n", p.ghz);
      return;
    }
    const double rate = matrixRate();
    printf("clock: nominal %.3f GHz (the top of the system's table of GPU states); matrix products: %.2f T fp32 multiply-adds a second\n", p.nominalGhz, rate / 1e12);
    printf("at a measured %.3f GHz (%.0f%% of the time below the top state): %.0f%% of 128 a core and cycle at the measured clock\n",
           p.ghz, 100 * p.lowShare, 100 * rate / (128.0 * p.cores * p.ghz * 1e9));
    p.record("clock", "nominal GHz", p.nominalGhz, "GHz"), p.record("clock", "matrix products at the start", rate / 1e12, "T fp32 FMA a second");
    p.resetClock();
  }
  void clockAgain() {
    const double rate = matrixRate();
    printf("clock check at the end: matrix products %.2f T a second at %.3f GHz measured, %.0f%% of 128 a core and cycle\n", rate / 1e12, p.ghz,
           100 * rate / (128.0 * p.cores * p.ghz * 1e9));
    p.record("clock", "matrix products at the end", rate / 1e12, "T fp32 FMA a second");
  }

  // Core cycles a product with exactly `simds` SIMD groups resident a core (an even number): two threadgroups of
  // simds / 2 SIMD groups a core, held to two by reserving 32 KB of threadgroup memory each (the most a threadgroup may
  // have; a core has 64 KB), 8 rounds of the grid.
  Stat resident(unsigned chains, unsigned simds, const char *a = "half", const char *b = "float", const char *c = "float") {
    return perOp(stepTime(matrix(a, b, c, chains), 'f', simds, 16 * simds, 8, 32768), 4 * chains, simds, 8);
  }
  void matrices() {
    printf("8 x 8 x 8 products, D = A B + C: core cycles a product (4.0 is 128 multiply-adds a cycle)\n");
    printf("By types, with exactly 2, 4, 8 or 16 SIMD groups resident a core (two threadgroups a core, held to two by 32 KB of\n");
    printf("threadgroup memory each; 8 rounds of the grid):\n");
    printf("%-20s %7s %9s %9s %9s %9s\n", "A, B, C", "chains", "2 SIMDs", "4", "8", "16");
    struct { const char *a, *b, *c; } types[] = {{"half", "float", "float"}, {"half", "half", "float"}, {"float", "float", "float"}, {"half", "half", "half"}};
    for (auto &t : types)
      for (unsigned chains : {1, 4, 16}) {
        const std::string name = std::string(t.a) + ", " + t.b + ", " + t.c;
        printf("%-20s %7u", name.c_str(), chains);
        for (unsigned simds : {2, 4, 8, 16}) {
          const Stat c = resident(chains, simds, t.a, t.b, t.c);
          printf(" %s", Probe::fmt(c, 2).c_str());
          p.record("matrix", name + ", chains " + std::to_string(chains) + ", " + std::to_string(simds) + " SIMD groups resident", c, "core cycles");
        }
        printf("\n");
      }
    printf("\nBy SIMD groups a core (half, float, float). 'resident': exactly that many resident, as above (even counts only).\n");
    printf("'one round': a grid of cores x SIMDs threadgroups of 32, so its time is the busiest core's, however the GPU places them.\n");
    printf("%6s %12s %12s %12s %12s\n", "SIMDs", "resident 8ch", "resident 16", "1 round 8ch", "1 round 16");
    for (unsigned simds = 1; simds <= 32; ++simds) {
      printf("%6u", simds);
      for (unsigned v = 0; v < 4; ++v) {
        const unsigned chains = v % 2 ? 16 : 8;
        if (v < 2 && simds % 2) { printf("   %10s", "-"); continue; }
        const Stat c = v < 2 ? resident(chains, simds) : perOp(stepTime(matrix("half", "float", "float", chains), 'f', simds), 4 * chains, simds);
        printf("   %s", Probe::fmt(c, 2, 10).c_str());
        p.record("matrix geometry", std::to_string(simds) + " SIMD groups, chains " + std::to_string(chains) + (v < 2 ? ", resident" : ", one round"), c, "core cycles");
      }
      printf("\n");
    }
  }

  struct Op { const char *name, type, *t, *op, *minus; };
  void scalars() {
    printf("Scalar expressions: core cycles a SIMD group for one update x = f(x, y), from the slope over 8, 16, 24 and 32 updates a step\n");
    printf("Throughput: 4 chains, 48 SIMD groups a core (0.25 would be one instruction a cycle on each of 4 schedulers).\n");
    printf("Latency: 1 chain, 1 SIMD group a core, each update followed by a step that is not linear (so that nothing is computed\n");
    printf("ahead), less that step's own latency. 'Alone' subtracts the add (or and + add) the expression carries.\n");
    printf("%-34s %11s %11s %11s %11s\n", "expression", "throughput", "alone", "latency", "alone");
    const Op ops[] = {
        {"fp32 fma(x, y, -0.5)", 'f', "float", "fma(x, y, -0.5f)", nullptr},
        {"fp32 x + y", 'f', "float", "(x + y)", nullptr},
        {"fp32 x * y", 'f', "float", "(x * y)", nullptr},
        {"fp16 fma(x, y, -0.5)", 'h', "half", "fma(x, y, -0.5h)", nullptr},
        {"half2 fma(x, y, -0.5)", 'h', "half2", "fma(x, y, half2(-0.5h))", nullptr},
        {"half4 fma(x, y, -0.5)", 'h', "half4", "fma(x, y, half4(-0.5h))", nullptr},
        {"fp32 -> fp16 -> fp32, + y", 'f', "float", "(float(half(x)) + y)", "fp32 x + y"},
        {"u32 x + y", 'u', "uint", "(x + y)", nullptr},
        {"u32 x * y", 'u', "uint", "(x * y)", nullptr},
        {"u32 x * y + 3", 'u', "uint", "(x * y + 3u)", nullptr},
        {"u32 mulhi(x, y) + y", 'u', "uint", "(mulhi(x, y) + y)", "u32 x + y"},
        {"u32 (x >> 3) + y", 'u', "uint", "((x >> 3) + y)", "u32 x + y"},
        {"u32 (x << 5) + y", 'u', "uint", "((x << 5) + y)", "u32 x + y"},
        {"u32 (x & y) + y", 'u', "uint", "((x & y) + y)", "u32 x + y"},
        {"u32 (x | y) + y", 'u', "uint", "((x | y) + y)", "u32 x + y"},
        {"u32 (x ^ y) + y", 'u', "uint", "((x ^ y) + y)", "u32 x + y"},
        {"u32 (x >> (y & 31)) + y", 'u', "uint", "((x >> (y & 31u)) + y)", "u32 (x & y) + y"},
        {"u32 extract_bits(x, 5, 6) + y", 'u', "uint", "(extract_bits(x, 5, 6) + y)", "u32 x + y"},
        {"u32 min(x, y) + y", 'u', "uint", "(min(x, y) + y)", "u32 x + y"},
        {"u32 select(x, y, x > y) + 1", 'u', "uint", "(select(x, y, x > y) + 1u)", "u32 x + y"},
        {"u32 -> fp32 -> u32, + y", 'u', "uint", "(uint(float(x)) + y)", "u32 x + y"},
        {"u32 & 2047 -> fp16 -> u32, + y", 'u', "uint", "(uint(half(x & 2047u)) + y)", "u32 (x & y) + y"},
        {"4 bytes -> float4 x 0.5 -> 4 bytes, + y", 'u', "uint", "(as_type<uint>(uchar4(float4(as_type<uchar4>(x)) * 0.5f)) + y)", "u32 x + y"},
        {"u32 x + 2048 y", 'u', "uint", "(x + y * 2048u)", nullptr},
        {"u64 x + y", 'l', "ulong", "(x + y)", nullptr},
        {"u64 x * y", 'l', "ulong", "(x * y)", nullptr},
        {"u64 x + 2048 y (y 32-bit)", 'l', "ulong", "(x + ulong(uint(y)) * 2048)", nullptr},
    };
    std::vector<std::pair<std::string, std::pair<double, double>>> done;
    std::map<std::string, double> stepAlone;
    // Cycles an update from the slope over REPEAT 1-4; `bad` is set when the steps of the line differ (merged updates or noise).
    auto line = [&](NSString *kernel, Macros m, char type, unsigned simds, double updates, std::string &bad) {
      std::vector<double> x, y;
      for (unsigned r = 1; r <= 4; ++r) {
        NSMutableDictionary *mm = [m mutableCopy];
        mm[@"REPEAT"] = @(r).stringValue;
        x.push_back(r), y.push_back(perOp(stepTime(p.pipeline(kernel, mm), type, simds), updates, simds).med);
      }
      const double c = slopeOf(x, y);
      for (unsigned r = 1; r < 4; ++r)
        if (std::fabs((y[r] - y[r - 1]) - c) > 0.15 * std::fabs(c) + 0.05) bad = " (not linear in the repeats)";
      return c;
    };
    for (auto &o : ops) {
      double cost[2];
      std::string nonlinear;
      cost[0] = line(@"op", @{@"OPERATION" : @(o.op), @"T" : @(o.t), @"CHAINS" : @"4"}, o.type, 48, 32.0, nonlinear);
      const bool integer = o.type == 'u' || o.type == 'l';
      // Not linear, and nothing the expression could merge into (as x * x + 2 took in an add).
      NSString *step = integer ? (o.type == 'l' ? @"((x ^ (x >> 7)) + 0x9E3779B97F4A7C15ul)" : @"((x ^ (x >> 7)) + 0x9E3779B9u)")
                               : [NSString stringWithFormat:@"fma(x, x, %s(-0.5))", o.t];
      const std::string key = o.t;
      if (!stepAlone.count(key)) {
        std::string ignore;
        stepAlone[key] = line(@"latency", @{@"LATENCY_OP" : @"x", @"STEP" : step, @"T" : @(o.t)}, o.type, 1, 4.0, ignore);
        printf("%-34s %11s %11s %11.2f %11s   (the step the latency chain adds)\n", (std::string(o.t) + (integer ? " (x ^ x >> 7) + c" : " x x - 0.5")).c_str(), "", "", stepAlone[key], "");
      }
      cost[1] = line(@"latency", @{@"LATENCY_OP" : @(o.op), @"STEP" : step, @"T" : @(o.t)}, o.type, 1, 4.0, nonlinear) - stepAlone[key];
      double alone[2] = {NAN, NAN};
      if (o.minus)
        for (auto &d : done)
          if (d.first == o.minus) alone[0] = cost[0] - d.second.first, alone[1] = cost[1] - d.second.second;
      done.push_back({o.name, {cost[0], cost[1]}});
      // An add merges into the chain step's own add, so this method cannot see its latency.
      if (cost[1] < 0.5) cost[1] = NAN, alone[1] = NAN, nonlinear += " (latency merged into the chain's step)";
      auto cell = [](double v) { char b[32]; if (std::isnan(v)) snprintf(b, sizeof b, "%11s", "-"); else snprintf(b, sizeof b, "%11.2f", v); return std::string(b); };
      printf("%-34s %s %s %s %s%s\n", o.name, cell(cost[0]).c_str(), cell(alone[0]).c_str(), cell(cost[1]).c_str(), cell(alone[1]).c_str(), nonlinear.c_str());
      p.record("scalar", std::string(o.name) + ", throughput", cost[0], "core cycles a SIMD group");
      p.record("scalar", std::string(o.name) + ", latency", cost[1], "core cycles");
    }
  }

  void decoders() {
    printf("Decoding packed weights in registers: core cycles a weight and SIMD group (48 SIMD groups a core)\n");
    printf("Each weight also gets one fp32 multiply-add; 'decode' subtracts the same kernel with the multiply-adds alone.\n");
    printf("%-46s %8s %10s %10s\n", "format, method", "weights", "with fma", "decode");
    struct D { const char *name; unsigned weights; const char *code; };
    const D ds[] = {
        {"multiply-adds alone", 8, "FULL for (uint j = 0; j < 8; ++j) q[j] = as_type<float>((w & 0x007fffffu) | 0x3f000000u);"},
        {"multiply-adds alone", 4, "FULL for (uint j = 0; j < 4; ++j) q[j] = as_type<float>((w & 0x007fffffu) | 0x3f000000u);"},
        {"multiply-adds alone", 16, "FULL for (uint j = 0; j < 16; ++j) q[j] = as_type<float>((w & 0x007fffffu) | 0x3f000000u);"},
        {"4-bit, shift, mask, convert", 8, "FULL for (uint j = 0; j < 8; ++j) q[j] = float((w >> (4 * j)) & 15u) - 8.0f;"},
        {"4-bit, magic half: or 0x6400, subtract", 8, "FULL for (uint j = 0; j < 4; ++j) { const half2 h = as_type<half2>(((w >> (4 * j)) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h); q[2 * j] = float(h.x); q[2 * j + 1] = float(h.y); }"},
        {"4-bit, extract_bits", 8, "FULL for (uint j = 0; j < 8; ++j) q[j] = float(extract_bits(w, 4 * j, 4)) - 8.0f;"},
        {"8-bit, as_type<char4>", 4, "const char4 c = as_type<char4>(w); FULL for (uint j = 0; j < 4; ++j) q[j] = float(c[j]);"},
        {"8-bit, signed shifts", 4, "FULL for (uint j = 0; j < 4; ++j) q[j] = float(int(w << (24 - 8 * j)) >> 24);"},
        {"2-bit, shift, mask, convert", 16, "FULL for (uint j = 0; j < 16; ++j) q[j] = float((w >> (2 * j)) & 3u) - 2.0f;"},
        {"6-bit from 4 + 2 bits of two words", 8, "FULL for (uint j = 0; j < 8; ++j) q[j] = float(((w >> (4 * j)) & 15u) | (((w2 >> (2 * j)) & 3u) << 4)) - 32.0f;"},
        {"fp4 e2m1, table in constant memory", 8, "FULL for (uint j = 0; j < 8; ++j) q[j] = kE2M1[(w >> (4 * j)) & 15u];"},
        {"fp4 e2m1, table in threadgroup memory", 8, "FULL for (uint j = 0; j < 8; ++j) q[j] = table[(w >> (4 * j)) & 15u];"},
        {"fp4 e2m1, bits into a half, scale", 8, "FULL for (uint j = 0; j < 8; ++j) { const uint n = (w >> (4 * j)) & 15u; q[j] = float(as_type<half>(ushort(((n & 8u) << 12) | ((n & 7u) << 9)))) * 16384.0f; }"},
    };
    double base[17] = {};
    for (auto &d : ds) {
      std::vector<double> x, y;
      for (unsigned words = 1; words <= 4; ++words) {
        auto pipe = p.pipeline(@"decode", @{@"DECODER" : @(d.code), @"WEIGHTS" : @(d.weights).stringValue, @"WORDS" : @(words).stringValue});
        x.push_back(words), y.push_back(perOp(stepTime(pipe, 'u', 48, 128), 1, 48).med);
      }
      const double perWeight = slopeOf(x, y) / d.weights;
      const bool alone = std::string(d.name) == "multiply-adds alone";
      if (alone) base[d.weights] = perWeight;
      printf("%-46s %8u %10.3f %10s\n", d.name, d.weights, perWeight, alone ? "-" : (std::to_string(perWeight - base[d.weights]).substr(0, 5)).c_str());
      p.record("decode", std::string(d.name) + ", " + std::to_string(d.weights) + " a word, with fma", perWeight, "core cycles a weight");
    }
  }

  void localMemory() {
    printf("Threadgroup memory: bytes a core and cycle; each SIMD group in its own 4 KB, 8 accesses a step\n");
    printf("%-30s %12s %12s %12s\n", "access", "1 tg a core", "2", "4");
    struct A { const char *name, *v; unsigned stride, write; };
    const A as[] = {{"read uint, lanes adjacent", "uint", 1, 0}, {"read uint2, adjacent", "uint2", 1, 0}, {"read uint4, adjacent", "uint4", 1, 0},
                    {"write uint, adjacent", "uint", 1, 1}, {"write uint2, adjacent", "uint2", 1, 1}, {"write uint4, adjacent", "uint4", 1, 1},
                    {"read uint, stride 2 words", "uint", 2, 0}, {"read uint, stride 3", "uint", 3, 0}, {"read uint, stride 4", "uint", 4, 0},
                    {"read uint, stride 8", "uint", 8, 0}, {"read uint, stride 16", "uint", 16, 0}, {"read uint, stride 32", "uint", 32, 0},
                    {"read uint, stride 33", "uint", 33, 0}};
    for (auto &a : as) {
      printf("%-30s", a.name);
      const unsigned size = std::string(a.v) == "uint4" ? 16 : std::string(a.v) == "uint2" ? 8 : 4;
      for (unsigned groups : {1, 2, 4}) {
        auto pipe = p.pipeline(@"local_memory", @{@"LOCAL" : @"1", @"V" : @(a.v), @"STRIDE" : @(a.stride).stringValue, @"WRITE" : @(a.write).stringValue,
                                                  @"SLICE" : @"4096", @"STAGGER" : @"0", @"STEP" : @"1"});
        const Stat b = inverse(8.0 * 32 * size * 4 * groups, p.cycles(stepTime(pipe, 'u', 4 * groups, 128, 1, 16384)));
        printf(" %s", Probe::fmt(b, 1, 12).c_str());
        p.record("threadgroup memory", std::string(a.name) + ", threadgroups " + std::to_string(groups), b, "bytes a core cycle");
      }
      printf("\n");
    }
  }

  // uint4 reads at 2, 3 and 4 threadgroups a core (held by the threadgroup memory each takes, over 8 rounds of the
  // grid), by whether SIMD groups walk in step, the step between accesses, and the slice each owns.
  void localPhase() {
    printf("Threadgroup memory, uint4 reads, bytes a core and cycle, by threadgroups resident a core (threadgroups of 128):\n");
    printf("(each access moves 33 vectors on, so that no load repeats within a step)\n");
    printf("%-52s %8s %8s %8s\n", "SIMD groups' phase, slice a SIMD group", "2", "3", "4");
    for (unsigned stagger : {0, 1})
      for (unsigned step : {1})
        for (unsigned slice : {4096, 2048}) {
          char name[96];
          snprintf(name, sizeof name, "%s, %u KB", stagger ? "staggered" : "in step", slice / 1024);
          printf("%-52s", name);
          for (unsigned resident : {2, 3, 4}) {
            const unsigned memory = resident == 2 ? 32768 : resident == 3 ? 20480 : 16384;
            auto pipe = p.pipeline(@"local_memory", @{@"LOCAL" : @"1", @"V" : @"uint4", @"STRIDE" : @"1", @"WRITE" : @"0",
                                                      @"SLICE" : @(slice).stringValue, @"STAGGER" : @(stagger).stringValue, @"STEP" : @(step).stringValue});
            const Stat b = inverse(8.0 * 32 * 16 * 4 * 8, p.cycles(stepTime(pipe, 'u', 4 * resident, 128, 8, memory)) / resident);
            printf(" %s", Probe::fmt(b, 1, 8).c_str());
            p.record("threadgroup memory phase", std::string(name) + ", threadgroups " + std::to_string(resident), b, "bytes a core cycle");
          }
          printf("\n");
        }
  }

  void barriers() {
    printf("Barriers: core cycles a step, threadgroups of 128; a step is WORK dependent fp32 multiply-adds, then a barrier or not\n");
    printf("%6s %8s %26s %26s %26s\n", "WORK", "", "1 threadgroup a core", "2", "4");
    printf("%6s %8s", "", "");
    for (int i = 0; i < 3; ++i) printf(" %8s %8s %8s", "without", "with", "added");
    printf("\n");
    for (unsigned work : {0, 4, 8, 16, 32, 64}) {
      printf("%6u %8s", work, "");
      for (unsigned groups : {1, 2, 4}) {
        Stat t[2];
        for (unsigned barrier : {0, 1}) {
          auto pipe = p.pipeline(@"barriers", @{@"BARRIERS" : @"1", @"BARRIER" : @(barrier).stringValue, @"WORK" : @(work).stringValue});
          t[barrier] = p.cycles(stepTime(pipe, 'f', 4 * groups, 128));
        }
        printf(" %s%s%s", Probe::fmt(t[0], 1, 8).c_str(), Probe::fmt(t[1], 1, 8).c_str(), Probe::fmt(t[1].med - t[0].med, 1, 8).c_str());
        const std::string name = "work " + std::to_string(work) + ", threadgroups " + std::to_string(groups);
        p.record("barrier", name + ", without", t[0], "core cycles a step"), p.record("barrier", name + ", with", t[1], "core cycles a step");
      }
      printf("\n");
    }
    printf("An exchange through threadgroup memory (write, barrier, read another SIMD group's value, barrier): core cycles a step\n");
    for (unsigned threads : {64, 128, 256})
      for (unsigned groups : {1, 2, 4}) {
        if (threads * groups > 1024) continue;
        auto pipe = p.pipeline(@"exchange", @{@"BARRIERS" : @"1", @"BARRIER" : @"1", @"WORK" : @"0"});
        const Stat c = p.cycles(stepTime(pipe, 'f', threads / 32 * groups, threads, 1, threads * 4));
        printf("  threadgroups of %4u, %u a core: %s\n", threads, groups, Probe::fmt(c, 1, 8).c_str());
        p.record("exchange", std::to_string(threads) + " threads, threadgroups " + std::to_string(groups), c, "core cycles a step");
      }
  }

  void reductions() {
    printf("Reductions that the next step depends on: core cycles a step (threadgroups of 128)\n");
    printf("%-44s %14s %14s\n", "", "1 tg a core", "4 tg a core");
    const char *names[] = {"simd_sum", "5 simd_shuffle_xor and adds", "threadgroup: simd_sum, memory, 2 barriers", "device atomic add of a SIMD group's sum"};
    id<MTLBuffer> acc = [p.device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    for (unsigned r = 0; r < 4; ++r) {
      printf("%-44s", names[r]);
      for (unsigned groups : {1, 4}) {
        const char *scale = r == 2 ? "(1.0f / 256)" : r == 3 ? "1e-9f" : "(1.0f / 64)";
        auto pipe = p.pipeline(@"reduce", @{@"REDUCE" : @(r).stringValue, @"SCALE" : @(scale)});
        memset(acc.contents, 0, acc.length);
        const unsigned g = p.cores * groups;
        const Stat c = p.cycles(p.perUnit([&](uint32_t n) -> Encode {
          return [=, this](id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pipe];
            p.bindIn(e, 'f');
            [e setBytes:&n length:4 atIndex:2];
            [e setBuffer:acc offset:0 atIndex:3];
            [e setThreadgroupMemoryLength:64 atIndex:0];
            Probe::go(e, g, 128);
          };
        }));
        printf(" %s", Probe::fmt(c, 1, 14).c_str());
        p.record("reduction", std::string(names[r]) + ", threadgroups " + std::to_string(groups), c, "core cycles a step");
      }
      printf("\n");
    }
  }

  void run() {
    for (auto f : {&Instructions::matrices, &Instructions::scalars, &Instructions::decoders, &Instructions::localMemory, &Instructions::localPhase,
                   &Instructions::barriers, &Instructions::reductions}) {
      (this->*f)();
      p.clockNote();
      printf("\n");
    }
  }
};
