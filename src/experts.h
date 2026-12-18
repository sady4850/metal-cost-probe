// Mixture of experts: the same expert work as separate dispatches, one grouped grid or a persistent grid, over
// routings of several shapes; and the cost of gathering rows to experts and combining their outputs.
#pragma once
#include "harness.h"

struct Experts {
  Probe &p;
  static constexpr unsigned E = 64, TOPK = 8, K = 2048, N = 512, BLOCKS = N / 64;
  id<MTLBuffer> weights = nil;

  // Rows each expert gets when `tokens` tokens each pick TOPK distinct experts, uniformly or with Zipf weights.
  std::vector<unsigned> route(unsigned tokens, double zipf) {
    std::vector<double> w(E);
    for (unsigned e = 0; e < E; ++e) w[e] = zipf > 0 ? 1.0 / std::pow(e + 1.0, zipf) : 1.0;
    std::vector<unsigned> rows(E, 0);
    for (unsigned t = 0; t < tokens; ++t) {
      std::vector<double> left = w;
      for (unsigned k = 0; k < TOPK; ++k) {
        std::discrete_distribution<unsigned> d(left.begin(), left.end());
        const unsigned e = d(p.random);
        ++rows[e];
        left[e] = 0;
      }
    }
    return rows;
  }

  struct Result { Stat ms; unsigned jobs; double padding; };
  id<MTLBuffer> acts = nil, outs = nil;
  // mode 0 serial dispatches an expert, 1 the same in a concurrent encoder, 2 one grouped grid, 3 a persistent grid.
  // Rows are grouped by expert, each expert's padded to whole tiles.
  Result run(const std::vector<unsigned> &rows, unsigned tileRows, int mode) {
    weights = p.buffer(weights, size_t(E) * K * N * 2);
    if (!acts) {
      p.fillHalf(weights);
      acts = [p.device newBufferWithLength:size_t(8192) * K * 2 options:MTLResourceStorageModeShared];
      p.fillHalf(acts);
      outs = [p.device newBufferWithLength:size_t(8192) * N * 4 options:MTLResourceStorageModePrivate];
    }
    std::vector<uint32_t> jobs;
    struct Expert { unsigned e, first, tiles; };
    std::vector<Expert> perExpert;
    unsigned used = 0, row = 0;
    for (unsigned e = 0; e < E; ++e) {
      if (!rows[e]) continue;
      const unsigned tiles = (rows[e] + tileRows - 1) / tileRows;
      used += rows[e];
      perExpert.push_back({e, row, tiles});
      for (unsigned i = 0; i < tiles * BLOCKS; ++i) jobs.insert(jobs.end(), {e, i % BLOCKS, row + i / BLOCKS * tileRows, 0});
      row += tiles * tileRows;
    }
    const unsigned count = unsigned(jobs.size() / 4);
    id<MTLBuffer> table = [p.device newBufferWithBytes:jobs.data() length:jobs.size() * 4 options:MTLResourceStorageModeShared];
    const int kernelMode = mode <= 1 ? 0 : mode == 2 ? 1 : 2;
    auto q = p.pipeline(@"expert_tile", @{@"EXPERTS" : @"1", @"TILE_ROWS" : @(tileRows).stringValue, @"MODE" : @(kernelMode).stringValue});
    const unsigned resident = std::max(1u, unsigned(q.maxTotalThreadsPerThreadgroup) / 128);
    auto encode = [&](id<MTLComputeCommandEncoder> e) {
      [e setComputePipelineState:q];
      [e setBuffer:weights offset:0 atIndex:0];
      [e setBuffer:table offset:0 atIndex:3];
      [e setBuffer:p.counters offset:0 atIndex:4];
      [e setBuffer:acts offset:0 atIndex:5];
      [e setBuffer:outs offset:0 atIndex:6];
      [e setThreadgroupMemoryLength:16 atIndex:0];
      if (mode <= 1) {
        unsigned region = 0;
        for (auto &x : perExpert) {
          const uint32_t cfg[4] = {x.e, x.tiles * BLOCKS, x.first, 0};
          [e setBytes:cfg length:16 atIndex:2];
          p.bindSink(e, region++);
          Probe::go(e, x.tiles * BLOCKS, 128);
        }
      } else {
        const uint32_t cfg[4] = {0, count, 0, 0};
        [e setBytes:cfg length:16 atIndex:2];
        p.bindSink(e);
        Probe::go(e, mode == 2 ? count : std::min(count, p.cores * resident), 128);
      }
    };
    // The persistent grid's counter must start at zero: every run is timed on its own, after a reset.
    std::vector<double> v, c;
    for (unsigned r = 0; r <= p.reps; ++r) {
      memset(p.counters.contents, 0, 16);
      p.clock.start();
      const double t = p.once(encode, mode == 1);
      const double g = p.clock.since();
      if (r) v.push_back(t * 1e3), c.push_back(t * (g > 0 ? g : p.nominalGhz) * 1e9);
    }
    p.settle(statOf(v) * 1e-3, statOf(c), 0);  // the clock of these runs, for the record
    return {statOf(v), count, 1.0 - double(used) / row};
  }

  void grids() {
    printf("Expert work: %u experts of %u x %u half weights (2 MB each), top-%u routing. A job is a tile of rows x 64 columns over\n", E, K, N, TOPK);
    printf("all of K: activations read, products, outputs written. ms for the whole layer and us a job, by how the jobs are\n");
    printf("dispatched; each cell is the mean of two routings drawn with different seeds (the first one's jobs and padding).\n");
    printf("%-28s %5s %6s %8s %8s %12s %12s %12s %12s\n", "routing", "rows", "jobs", "padding", "experts", "serial", "concurrent", "one grid", "persistent");
    struct R { const char *name; unsigned tokens; double zipf; };
    for (auto r : {R{"512 tokens, uniform", 512, 0}, R{"512 tokens, Zipf 1.2", 512, 1.2}, R{"64 tokens, uniform", 64, 0}, R{"8 tokens, uniform", 8, 0},
                   R{"8 tokens, Zipf 1.2", 8, 1.2}, R{"1 token", 1, 0}}) {
      // Two routings drawn with different seeds; a cell is the mean of their medians.
      std::vector<unsigned> routings[2];
      for (unsigned seed = 0; seed < 2; ++seed) { p.random.seed(1000 + seed); routings[seed] = route(r.tokens, r.zipf); }
      const unsigned hit = unsigned(std::count_if(routings[0].begin(), routings[0].end(), [](unsigned n) { return n > 0; }));
      for (unsigned tileRows : {32u, 8u}) {
        double ms[4] = {}, perJob[4] = {}, padding = 0;
        unsigned jobs = 0;
        bool loose[4] = {};
        for (unsigned seed = 0; seed < 2; ++seed)
          for (int mode = 0; mode < 4; ++mode) {
            const Result res = run(routings[seed], tileRows, mode);
            ms[mode] += res.ms.med / 2, perJob[mode] += res.ms.med * 1e3 / res.jobs / 2, loose[mode] |= res.ms.loose();
            if (seed == 0) jobs = res.jobs, padding = res.padding;
            const char *names[] = {"serial", "concurrent", "one grid", "persistent"};
            const std::string name = std::string(r.name) + ", seed " + std::to_string(seed) + ", tiles of " + std::to_string(tileRows);
            p.record("experts", name + ", " + names[mode], res.ms, "ms");
            if (mode == 0) p.record("experts", name + ", jobs", double(res.jobs), "jobs"), p.record("experts", name + ", padding", res.padding, "share of rows");
          }
        printf("%-28s %5u %6u %7.0f%% %8u", r.name, tileRows, jobs, 100 * padding, hit);
        for (int mode = 0; mode < 4; ++mode) {
          char cell[48];
          snprintf(cell, sizeof cell, "%.2f%s/%.1f", ms[mode], loose[mode] ? "~" : "", perJob[mode]);
          printf(" %12s", cell);
        }
        printf("\n");
      }
    }
    printf("(cells: ms for the layer / us a job; rows: the tile's rows; padding: rows computed for no token)\n");
  }

  void moving() {
    printf("Moving rows of 4 KB (2048 halfs) between tokens and experts, 512 tokens x %u experts each:\n", TOPK);
    const unsigned T = 512, A = T * TOPK;
    id<MTLBuffer> src = p.buffer(p.big, size_t(A) * 4096 * 2), dst = p.buffer(p.other, size_t(A) * 4096);
    p.fillHalf(src), p.fillHalf(dst);  // the combining reads them as halfs
    std::vector<uint32_t> inOrder(A), shuffled(A), combineFrom(A);
    for (unsigned i = 0; i < A; ++i) inOrder[i] = i % T, shuffled[i] = i % T, combineFrom[i] = i;
    std::shuffle(shuffled.begin(), shuffled.end(), p.random);
    std::shuffle(combineFrom.begin(), combineFrom.end(), p.random);
    auto gather = p.pipeline(@"gather", @{@"EXPERTS" : @"1", @"TILE_ROWS" : @"8", @"MODE" : @"0"});
    auto combine = p.pipeline(@"combine", @{@"EXPERTS" : @"1", @"TILE_ROWS" : @"8", @"MODE" : @"0"});
    std::vector<float> wts(A, 0.125f);
    id<MTLBuffer> weightsB = [p.device newBufferWithBytes:wts.data() length:A * 4 options:MTLResourceStorageModeShared];
    for (auto [name, order] : std::vector<std::pair<const char *, std::vector<uint32_t> *>>{{"gather, tokens in order", &inOrder}, {"gather, tokens in random order", &shuffled}}) {
      id<MTLBuffer> from = [p.device newBufferWithBytes:order->data() length:A * 4 options:MTLResourceStorageModeShared];
      const Stat t = p.timedClocked([&](id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:gather];
        [e setBuffer:src offset:0 atIndex:0];
        [e setBuffer:dst offset:0 atIndex:1];
        [e setBuffer:from offset:0 atIndex:2];
        Probe::go(e, A, 128);
      });
      printf("  %-40s %s us, %s GB/s read and written\n", name, Probe::fmt(t * 1e6, 0, 7).c_str(), Probe::fmt(inverse(2.0 * A * 4096 / 1e9, t), 0, 6).c_str());
      p.record("moving", name, t * 1e6, "us");
    }
    for (auto [name, order] : std::vector<std::pair<const char *, std::vector<uint32_t> *>>{{"combine 8 rows a token, rows in order", &inOrder}, {"combine 8 rows a token, rows scattered", &combineFrom}}) {
      std::vector<uint32_t> f(A);
      for (unsigned i = 0; i < A; ++i) f[i] = order == &inOrder ? i : (*order)[i];
      id<MTLBuffer> from = [p.device newBufferWithBytes:f.data() length:A * 4 options:MTLResourceStorageModeShared];
      const Stat t = p.timedClocked([&](id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:combine];
        [e setBuffer:dst offset:0 atIndex:0];
        [e setBuffer:src offset:0 atIndex:1];
        [e setBuffer:from offset:0 atIndex:2];
        [e setBuffer:weightsB offset:0 atIndex:3];
        Probe::go(e, T, 128);
      });
      printf("  %-40s %s us, %s GB/s read and written\n", name, Probe::fmt(t * 1e6, 0, 7).c_str(), Probe::fmt(inverse((A + T) * 4096.0 / 1e9, t), 0, 6).c_str());
      p.record("moving", name, t * 1e6, "us");
    }
  }

  void run() {
    for (auto f : {&Experts::grids, &Experts::moving}) {
      (this->*f)();
      p.clockNote();
      printf("\n");
    }
  }
};
