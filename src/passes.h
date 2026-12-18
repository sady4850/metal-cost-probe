// Passes: what a dispatch costs on the GPU and the CPU, what a grid's last partial round costs, chains of dependent
// passes in serial and concurrent encoders, and how two passes share the GPU.
#pragma once
#include "harness.h"
#include "instructions.h"
#include "memory.h"

struct Passes {
  Probe &p;
  id<MTLBuffer> ping = nil, pong = nil, ping2 = nil, pong2 = nil;

  void launch() {
    printf("Dispatches in one serial encoder, one threadgroup a core each: GPU us a dispatch (slope over the count)\n");
    auto empty = p.pipeline(@"empty", @{@"PASSES" : @"1"}), empty2 = p.pipeline(@"empty", @{@"PASSES" : @"1", @"OTHER" : @"1"});
    auto link = p.pipeline(@"link", @{@"PASSES" : @"1"});
    ping = p.buffer(ping, 1 << 20), pong = p.buffer(pong, 1 << 20);
    const uint32_t zero = 0;
    struct V { const char *name; int kind; };
    for (auto v : {V{"empty kernel, same pipeline", 0}, V{"empty kernel, two pipelines in turn", 1}, V{"a kernel that reads and writes, same buffers", 2},
                   V{"a kernel that reads and writes, buffers in turn", 3}}) {
      const Stat s = p.perUnit([&](uint32_t n) -> Encode {
        return [=, this](id<MTLComputeCommandEncoder> e) {
          for (uint32_t i = 0; i < n; ++i) {
            if (v.kind < 2) [e setComputePipelineState:(v.kind == 1 && i % 2) ? empty2 : empty];
            else {
              if (i == 0) [e setComputePipelineState:link];
              const bool turn = v.kind == 3 && i % 2;
              if (i == 0 || v.kind == 3) {
                [e setBuffer:turn ? pong : ping offset:0 atIndex:0];
                [e setBuffer:turn ? ping : pong offset:0 atIndex:1];
                [e setBytes:&zero length:4 atIndex:2];
              }
            }
            Probe::go(e, p.cores, 128);
          }
        };
      }, 1024) * 1e6;
      printf("  %-50s %s\n", v.name, Probe::fmt(s, 2, 8).c_str());
      p.record("dispatch", std::string(v.name) + ", GPU", s, "us a dispatch");
    }
    printf("CPU time to encode a dispatch, and wall time a dispatch from commit to completion (1024 dispatches a command buffer):\n");
    for (bool concurrent : {false, true}) {
      std::vector<double> enc, wall;
      for (unsigned r = 0; r < p.reps; ++r) {
        id<MTLCommandBuffer> c = [p.queue commandBuffer];
        const double t0 = Probe::now();
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoderWithDispatchType:concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
        [e setComputePipelineState:link];
        for (unsigned i = 0; i < 1024; ++i) {
          [e setBuffer:i % 2 ? pong : ping offset:0 atIndex:0];
          [e setBuffer:i % 2 ? ping : pong offset:0 atIndex:1];
          [e setBytes:&zero length:4 atIndex:2];
          Probe::go(e, p.cores, 128);
          if (concurrent) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [e endEncoding];
        const double t1 = Probe::now();
        [c commit];
        [c waitUntilCompleted];
        const double t2 = Probe::now();
        enc.push_back((t1 - t0) / 1024 * 1e6), wall.push_back((t2 - t1) / 1024 * 1e6);
      }
      const Stat e = statOf(enc), w = statOf(wall);
      printf("  %-50s encode %s us, commit to completion %s us\n", concurrent ? "concurrent encoder, a buffer barrier each" : "serial encoder",
             Probe::fmt(e, 2, 6).c_str(), Probe::fmt(w, 2, 6).c_str());
      p.record("dispatch", std::string(concurrent ? "concurrent" : "serial") + ", CPU encoding", e, "us a dispatch");
      p.record("dispatch", std::string(concurrent ? "concurrent" : "serial") + ", commit to completion", w, "us a dispatch");
    }
    printf("Starting a threadgroup of an empty kernel on its core (many threadgroups, one dispatch): ns a threadgroup\n");
    for (unsigned threads : {32, 128, 256, 512, 1024}) {
      const Stat s = p.perUnit([&](uint32_t n) -> Encode {
        return [=, this](id<MTLComputeCommandEncoder> e) {
          [e setComputePipelineState:empty];
          Probe::go(e, n * p.cores, threads);
        };
      }, 65536 / threads * 64) * 1e9;
      printf("  %4u threads: %s ns a threadgroup and core\n", threads, Probe::fmt(s, 1, 7).c_str());
      p.record("launch", std::to_string(threads) + " threads", s, "ns a threadgroup and core");
    }
  }

  id<MTLComputePipelineState> pass(unsigned live, unsigned which, bool count) {
    return p.pipeline(@"pass", @{@"PASS" : @(which).stringValue, @"LIVE" : @(live).stringValue, @"COUNT" : count ? @"1" : @"0"});
  }
  // `region`: the sink region this dispatch writes, distinct for dispatches that may run at once.
  void encodePass(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> q, unsigned groups, uint32_t n, unsigned region = 0) {
    [e setComputePipelineState:q];
    p.bindIn(e, 'f', region);
    [e setBytes:&n length:4 atIndex:2];
    [e setBuffer:p.counters offset:0 atIndex:3];
    Probe::go(e, groups, 128);
  }

  void tails() {
    id<MTLComputePipelineState> q = pass(80, 0, false);
    // A pipeline's default thread limit is the threads a core holds of it (metal-occupancy-probe).
    const unsigned fit = unsigned(q.maxTotalThreadsPerThreadgroup) / 128;
    printf("Tails: 24 dispatches of a kernel of which a core holds %u threadgroups (thread limit %lu); the rate of threadgroups\n", fit,
           (unsigned long)q.maxTotalThreadsPerThreadgroup);
    printf("against a dispatch of many rounds. Serial: each dispatch waits for the last. Concurrent: they may overlap.\n");
    printf("%16s %12s %12s %12s\n", "rounds of a core", "threadgroups", "serial", "concurrent");
    const uint32_t n = 3000;
    const unsigned many = p.cores * fit * 64;
    const Stat full = inverse(many, p.timedClocked([&](id<MTLComputeCommandEncoder> e) { encodePass(e, q, many, n); }));
    for (double rounds : {0.25, 0.5, 1.0, 1.0 + 1.0 / (fit * p.cores), 1.25, 1.5, 2.0, 2.0 + 1.0 / (fit * p.cores), 3.0, 4.0, 8.0, 16.0}) {
      const unsigned groups = unsigned(rounds * fit * p.cores + 0.5);
      Encode e24 = [&, groups](id<MTLComputeCommandEncoder> e) { for (unsigned i = 0; i < 24; ++i) encodePass(e, q, groups, n, i); };
      const std::vector<Stat> t = p.timedMany({e24, e24}, {false, true});
      const Stat r[2] = {inverse(groups * 24.0, t[0]) / full.med, inverse(groups * 24.0, t[1]) / full.med};
      printf("%16.2f %12u %s %s\n", rounds, groups, Probe::fmt(r[0], 2, 12).c_str(), Probe::fmt(r[1], 2, 12).c_str());
      p.ghz = p.manyGhz[0], p.record("tail", std::to_string(groups) + " threadgroups, serial", r[0], "of the full rate");
      p.ghz = p.manyGhz[1], p.record("tail", std::to_string(groups) + " threadgroups, concurrent", r[1], "of the full rate");
    }
  }

  void chains() {
    printf("A chain of 64 dependent passes (each thread reads what it wrote in the last): GPU us a pass\n");
    auto link = p.pipeline(@"link", @{@"PASSES" : @"1"}), links = p.pipeline(@"links", @{@"PASSES" : @"1"});
    ping = p.buffer(ping, 1 << 20), pong = p.buffer(pong, 1 << 20), ping2 = p.buffer(ping2, 1 << 20), pong2 = p.buffer(pong2, 1 << 20);
    for (id<MTLBuffer> x : @[ ping, pong, ping2, pong2 ]) for (size_t i = 0; i < x.length / 4; ++i) ((float *)x.contents)[i] = 0.5f;
    // Independent passes write their own parts of `spread`, 64 parts as large as the largest grid's output.
    const size_t part = size_t(p.cores) * 16 * 128 * 4;
    id<MTLBuffer> spread = [p.device newBufferWithLength:64 * part options:MTLResourceStorageModeShared];
    const unsigned K = 64;
    printf("%-10s %6s %9s %11s %11s %11s %11s %9s\n", "grid", "work", "serial", "conc.+scope", "conc.+list", "2 chains", "no barrier", "fused");
    for (unsigned perCore : {1, 4, 16})
      for (uint32_t work : {16u, 256u, 4096u}) {
        const unsigned groups = p.cores * perCore;
        auto bind = [&](id<MTLComputeCommandEncoder> e, id<MTLBuffer> a, id<MTLBuffer> b) {
          [e setBuffer:a offset:0 atIndex:0];
          [e setBuffer:b offset:0 atIndex:1];
          [e setBytes:&work length:4 atIndex:2];
          Probe::go(e, groups, 128);
        };
        auto chain = [&](int barrier) -> Encode {
          return [=, this](id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:link];
            for (unsigned i = 0; i < K; ++i) {
              id<MTLBuffer> a = i % 2 ? pong : ping, b = i % 2 ? ping : pong;
              if (barrier == 3) {  // independent passes, no real chain: each reads ping and writes its own part of spread
                [e setBuffer:ping offset:0 atIndex:0];
                [e setBuffer:spread offset:size_t(i) * part atIndex:1];
                [e setBytes:&work length:4 atIndex:2];
                Probe::go(e, groups, 128);
                continue;
              }
              bind(e, a, b);
              if (barrier == 1) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
              if (barrier == 2) {
                __unsafe_unretained id<MTLResource> list[1] = {b};
                [e memoryBarrierWithResources:list count:1];
              }
            }
          };
        };
        const Encode twoChains = [=, this](id<MTLComputeCommandEncoder> e) {
          [e setComputePipelineState:link];
          for (unsigned i = 0; i < K / 2; ++i) {
            bind(e, i % 2 ? pong : ping, i % 2 ? ping : pong);
            bind(e, i % 2 ? pong2 : ping2, i % 2 ? ping2 : pong2);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
          }
        };
        const uint32_t count = K;
        const Encode fusedChain = [=, this](id<MTLComputeCommandEncoder> e) {
          [e setComputePipelineState:links];
          [e setBuffer:ping offset:0 atIndex:0];
          [e setBuffer:pong offset:0 atIndex:1];
          [e setBytes:&work length:4 atIndex:2];
          [e setBytes:&count length:4 atIndex:3];
          Probe::go(e, groups, 128);
        };
        // The six forms in the same rounds, in a random order each round.
        const std::vector<Stat> t = p.timedMany({chain(0), chain(1), chain(2), twoChains, chain(3), fusedChain}, {false, true, true, true, true, false});
        const Stat serial = t[0] / K * 1e6, scope = t[1] / K * 1e6, list = t[2] / K * 1e6, two = t[3] / K * 1e6, none = t[4] / K * 1e6, fused = t[5] / K * 1e6;
        char grid[32];
        snprintf(grid, sizeof grid, "%u a core", perCore);
        printf("%-10s %6u %s %s %s %s %s %s\n", grid, work, Probe::fmt(serial, 2, 9).c_str(), Probe::fmt(scope, 2, 11).c_str(), Probe::fmt(list, 2, 11).c_str(),
               Probe::fmt(two, 2, 11).c_str(), Probe::fmt(none, 2, 11).c_str(), Probe::fmt(fused, 2, 9).c_str());
        const std::string name = std::to_string(perCore) + " threadgroups a core, work " + std::to_string(work);
        const char *names[] = {"serial", "concurrent, scope barrier", "concurrent, resource barrier", "two chains, one barrier a pair", "independent, no barrier", "fused"};
        const Stat all[] = {serial, scope, list, two, none, fused};
        for (unsigned k = 0; k < 6; ++k) p.ghz = p.manyGhz[k], p.record("chain", name + ", " + names[k], all[k], "us a pass");
      }
  }

  void mix() {
    printf("Two passes in one concurrent encoder, a diagnostic: threadgroups of 128 counted by the kernels themselves, the most\n");
    printf("on the whole GPU over its cores. 'while' counts only at starts while the other pass had threadgroups running.\n");
    printf("Atomics on the counters disturb the passes; this shows whether passes interleave, not how a core shares out.\n");
    printf("%14s %8s %8s %8s %10s %10s %10s\n", "live, A and B", "order", "A alone", "B alone", "A while B", "B while A", "both");
    for (auto [a, b] : std::vector<std::pair<unsigned, unsigned>>{{80, 80}, {80, 48}, {104, 48}})
      for (bool reversed : {false, true}) {
        id<MTLComputePipelineState> q[2] = {pass(a, 0, true), pass(b, 1, true)};
        const unsigned groups = p.cores * 64;
        auto run = [&](bool first, bool second) {
          std::vector<double> m[5];
          for (unsigned k = 0; k < p.reps; ++k) {
            memset(p.counters.contents, 0, 64);
            p.once([&](id<MTLComputeCommandEncoder> e) {
              const unsigned order[2] = {reversed ? 1u : 0u, reversed ? 0u : 1u};
              for (unsigned o : order)
                if (o == 0 ? first : second) encodePass(e, q[o], groups, 60000 / (o == 0 ? a : b), o);
            }, true);
            for (unsigned i = 0; i < 5; ++i) m[i].push_back(double(((uint32_t *)p.counters.contents)[(unsigned[]){4, 5, 8, 9, 10}[i]]) / p.cores);
          }
          std::vector<double> r;
          for (auto &v : m) r.push_back(statOf(v).med);
          return r;
        };
        const auto one = run(true, false), two = run(false, true), both = run(true, true);
        printf("%9u, %3u %8s %8.2f %8.2f %10.2f %10.2f %10.2f\n", a, b, reversed ? "B first" : "A first", one[0], two[1], both[2], both[3], both[4]);
        const std::string name = std::to_string(a) + " and " + std::to_string(b) + (reversed ? ", B first" : ", A first");
        p.record("mix", name + ": A while B", both[2], "threadgroups a core"), p.record("mix", name + ": B while A", both[3], "threadgroups a core");
      }
  }

  void overlap() {
    printf("A pass bound by memory (reading 256 MB once, one dispatch) and one bound by matrix products: ms, median of interleaved rounds\n");
    Instructions ins{p};
    id<MTLBuffer> b = p.buffer(p.big, size_t(256) << 20);
    auto stream = p.pipeline(@"stream", @{@"STREAM" : @"1", @"V" : @"uint4", @"SHARED" : @"0", @"WRITE" : @"0"});
    const unsigned simds = p.cores * 16;
    Walk w{0, uint32_t((size_t(256) << 20) / 16 / simds / 32 * 32), 0, 0};
    w.steps = w.slice / 256;
    auto memory = [&](id<MTLComputeCommandEncoder> e) {
      [e setComputePipelineState:stream];
      [e setBuffer:b offset:0 atIndex:0];
      p.bindSink(e, 1);
      [e setBytes:&w length:sizeof w atIndex:2];
      Probe::go(e, simds, 32);
    };
    auto product = ins.matrix("half", "float", "float", 8);
    const uint32_t n = 1200;
    auto arithmetic = [&](id<MTLComputeCommandEncoder> e) {
      [e setComputePipelineState:product];
      p.bindIn(e, 'f', 2);
      [e setBytes:&n length:4 atIndex:2];
      Probe::go(e, p.cores * 16, 32);
    };
    // Five cases in the same rounds, in a random order each round; each keeps its own clock.
    const std::vector<Stat> v = p.timedMany({memory, arithmetic, [&](id<MTLComputeCommandEncoder> e) { memory(e); arithmetic(e); },
                                             [&](id<MTLComputeCommandEncoder> e) { memory(e); arithmetic(e); },
                                             [&](id<MTLComputeCommandEncoder> e) { arithmetic(e); memory(e); }},
                                            {false, false, false, true, true});
    const Stat m = v[0] * 1e3, a = v[1] * 1e3, serial = v[2] * 1e3, together = v[3] * 1e3, reversed = v[4] * 1e3;
    printf("  memory alone %.2f, products alone %.2f, one after the other %.2f; at once, memory first %.2f (%.2f of the sum),\n",
           m.med, a.med, serial.med, together.med, together.med / (m.med + a.med));
    printf("  products first %.2f (%.2f of the sum); the longer alone is %.2f of the sum. Clocks %.3f-%.3f GHz.\n",
           reversed.med, reversed.med / (m.med + a.med), std::max(m.med, a.med) / (m.med + a.med),
           *std::min_element(p.manyGhz.begin(), p.manyGhz.end()), *std::max_element(p.manyGhz.begin(), p.manyGhz.end()));
    const char *names[] = {"memory alone", "products alone", "one after the other", "at once, memory first", "at once, products first"};
    const Stat all[] = {m, a, serial, together, reversed};
    for (unsigned k = 0; k < 5; ++k) p.ghz = p.manyGhz[k], p.record("overlap", names[k], all[k], "ms");
  }

  void run() {
    for (auto f : {&Passes::launch, &Passes::tails, &Passes::chains, &Passes::mix, &Passes::overlap}) {
      (this->*f)();
      p.clockNote();
      printf("\n");
    }
  }
};
