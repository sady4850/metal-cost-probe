// Memory: what each level delivers in bandwidth and latency, how many loads it takes to fill DRAM's bandwidth, and a
// quantized matrix-vector product that streams its weights.
#pragma once
#include "harness.h"

struct Walk { uint32_t steps, slice, spread, pad; };

struct Memory {
  Probe &p;

  // GB/s of the stream kernel. `simds` SIMD groups a core; `slice` Vs each (shared: the window); total bytes moved ~ `total`.
  Stat stream(const char *v, unsigned bytesV, bool shared, bool write, size_t window, unsigned simdsACore, size_t total) {
    auto pipe = p.pipeline(@"stream", @{@"STREAM" : @"1", @"V" : @(v), @"SHARED" : @(int(shared)).stringValue, @"WRITE" : @(int(write)).stringValue});
    const unsigned simds = p.cores * simdsACore;
    Walk w{0, uint32_t(shared ? window / bytesV : window / bytesV / simds / 32 * 32), 0, 0};
    w.spread = shared ? std::max<uint32_t>(32, w.slice / simds / 32 * 32) : 0;
    if (w.slice < 32) return {};
    const size_t perStep = size_t(simds) * 8 * 32 * bytesV;
    w.steps = uint32_t(std::max<size_t>(1, std::max(total, shared ? window : window) / perStep));
    id<MTLBuffer> b = p.buffer(p.big, std::max(window, size_t(w.slice) * bytesV * (shared ? 1 : simds)));
    const Stat t = p.timedClocked([=, this](id<MTLComputeCommandEncoder> e) {
      [e setComputePipelineState:pipe];
      [e setBuffer:b offset:0 atIndex:0];
      p.bindSink(e);
      [e setBytes:&w length:sizeof w atIndex:2];
      Probe::go(e, simds, 32);
    });
    return inverse(double(w.steps) * perStep / 1e9, t);
  }
  // Reads `bytes` of another buffer, so that the next pass finds none of its own data in the caches.
  void evict(size_t bytes = size_t(256) << 20) {
    id<MTLBuffer> o = p.buffer(p.other, bytes);
    auto pipe = p.pipeline(@"stream", @{@"STREAM" : @"1", @"V" : @"uint4", @"SHARED" : @"0", @"WRITE" : @"0"});
    const unsigned simds = p.cores * 16;
    Walk w{0, uint32_t(bytes / 16 / simds / 32 * 32), 0, 0};
    w.steps = w.slice / (8 * 32);
    p.once([=, this](id<MTLComputeCommandEncoder> e) {
      [e setComputePipelineState:pipe];
      [e setBuffer:o offset:0 atIndex:0];
      p.bindSink(e);
      [e setBytes:&w length:sizeof w atIndex:2];
      Probe::go(e, simds, 32);
    });
  }

  // GB/s of one pass over `window` bytes (private slices, 16 SIMD groups a core), timed alone: nothing warms it first.
  double coldPass(bool write, size_t window) {
    auto pipe = p.pipeline(@"stream", @{@"STREAM" : @"1", @"V" : @"uint4", @"SHARED" : @"0", @"WRITE" : @(int(write)).stringValue});
    const unsigned simds = p.cores * 16;
    Walk w{0, uint32_t(window / 16 / simds / 32 * 32), 0, 0};
    w.steps = w.slice / 256;
    id<MTLBuffer> b = p.buffer(p.big, window);
    const double t = p.once([=, this](id<MTLComputeCommandEncoder> e) {
      [e setComputePipelineState:pipe];
      [e setBuffer:b offset:0 atIndex:0];
      p.bindSink(e);
      [e setBytes:&w length:sizeof w atIndex:2];
      Probe::go(e, simds, 32);
    });
    return double(w.steps) * 256 * 16 * simds / t / 1e9;
  }

  void bandwidth() {
    printf("Bandwidth, GB/s, 16 SIMD groups a core, 16 bytes a lane, 512 contiguous bytes a SIMD group and access\n");
    printf("shared: every core walks the same window (its own footprint is the window). private: the window is split\n");
    printf("among all SIMD groups (a core's footprint is the window over %u). Writes only in private slices.\n", p.cores);
    printf("%10s %12s %12s %12s %14s %14s\n", "window", "shared read", "private read", "private write", "shared B/c/cyc", "private B/c/cyc");
    const size_t G = size_t(1) << 30;
    std::vector<size_t> windows;
    for (size_t w = 2048; w <= (size_t(512) << 20); w *= 2) windows.push_back(w);
    for (size_t mb : {12, 20, 24, 28, 40, 48}) windows.push_back(mb << 20);
    std::sort(windows.begin(), windows.end());
    for (size_t window : windows) {
      const Stat sr = window <= (size_t(64) << 20) ? stream("uint4", 16, true, false, window, 16, G) : Stat{};
      const double ghzShared = p.ghz;
      if (sr.med > 0) p.record("bandwidth", "shared read " + Probe::size(window), sr, "GB/s");
      const bool privateFits = window >= size_t(p.cores) * 16 * 512;
      const Stat pr = privateFits ? stream("uint4", 16, false, false, window, 16, G) : Stat{};
      const double ghzPrivate = p.ghz;
      if (pr.med > 0) p.record("bandwidth", "private read " + Probe::size(window), pr, "GB/s");
      const Stat pw = privateFits ? stream("uint4", 16, false, true, window, 16, G) : Stat{};
      if (pw.med > 0) p.record("bandwidth", "private write " + Probe::size(window), pw, "GB/s");
      auto cell = [](Stat s, int w) { char b[32]; if (s.med > 0) return Probe::fmt(s, 0, w); snprintf(b, sizeof b, "%*s", w, "-"); return std::string(b); };
      auto perCycle = [&](Stat s, double g) { char b[32]; if (s.med > 0) snprintf(b, sizeof b, "%14.1f", s.med / p.cores / g); else snprintf(b, sizeof b, "%14s", "-"); return std::string(b); };
      printf("%10s %s %s %s %s %s\n", Probe::size(window).c_str(), cell(sr, 12).c_str(), cell(pr, 12).c_str(), cell(pw, 12).c_str(),
             perCycle(sr, ghzShared).c_str(), perCycle(pr, ghzPrivate).c_str());
    }
    printf("\nOne cold pass, timed alone after reading 256 MB of another buffer (private slices, 16 SIMD groups a core):\n");
    for (size_t mb : {64, 256, 512}) {
      const size_t window = mb << 20;
      std::vector<double> r, wr, gr, gw;
      for (unsigned i = 0; i < p.reps; ++i) {
        evict();
        p.clock.start();
        r.push_back(coldPass(false, window)), gr.push_back(p.clock.since());
        evict();
        p.clock.start();
        wr.push_back(coldPass(true, window)), gw.push_back(p.clock.since());
      }
      const Stat sr = statOf(r), sw = statOf(wr);
      p.ghz = statOf(gr).med;
      p.record("bandwidth", "cold read " + Probe::size(window), sr, "GB/s");
      p.ghz = statOf(gw).med;
      p.record("bandwidth", "cold write " + Probe::size(window), sw, "GB/s");
      printf("  %6s: read %s GB/s, write %s GB/s\n", Probe::size(window).c_str(), Probe::fmt(sr, 0, 6).c_str(), Probe::fmt(sw, 0, 6).c_str());
    }
  }

  // ns a dependent load: `chains` SIMD groups (one lane each) walk a random cycle of `window` bytes, one load every `spacing` bytes.
  Stat latency(size_t window, unsigned chains, unsigned spacing, bool pageLocal) {
    const uint32_t lines = uint32_t(window / spacing), words = spacing / 4, each = lines / chains;
    id<MTLBuffer> b = p.buffer(p.big, window);
    uint32_t *next = (uint32_t *)b.contents;
    id<MTLBuffer> at = [p.device newBufferWithLength:4 * 1024 options:MTLResourceStorageModeShared];
    // Each chain gets its own part of the window and its own random cycle through it: no chain touches another's lines.
    // pageLocal: the pages of a part in order, the lines random within each 16 KB page.
    for (unsigned c = 0; c < chains; ++c) {
      std::vector<uint32_t> order(each);
      std::iota(order.begin(), order.end(), c * each);
      if (pageLocal) {
        const uint32_t perPage = std::max<uint32_t>(1, 16384 / spacing);
        for (uint32_t i = 0; i < each; i += perPage) std::shuffle(order.begin() + i, order.begin() + std::min(each, i + perPage), p.random);
      } else std::shuffle(order.begin(), order.end(), p.random);
      for (uint32_t i = 0; i < each; ++i) next[size_t(order[i]) * words] = order[(i + 1) % each] * words;
      ((uint32_t *)at.contents)[c] = order[0] * words;
    }
    auto pipe = p.pipeline(@"chase", @{@"CHASE" : @"1"});
    const unsigned groups = chains;
    auto of = [&](uint32_t n) -> Encode {
      return [=, this](id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:pipe];
        [e setBuffer:b offset:0 atIndex:0];
        p.bindSink(e);
        [e setBytes:&n length:4 atIndex:2];
        [e setBuffer:at offset:0 atIndex:3];
        Probe::go(e, groups, 32);
      };
    };
    // A first pass over the whole cycle, so that small windows are warm; large ones stay as cold as their size makes them.
    const uint32_t full = std::max<uint32_t>(1, each / 8);
    if (full < (1u << 18)) p.once(of(full));
    return p.perUnit(of, p.steps(of, 4e-3)) / 8 * 1e9;
  }

  void latencies() {
    printf("Latency of a dependent load, ns (and cycles at the measured clock). Each chain walks its own part of the window\n");
    printf("(window / chains) in a random cycle, continuing from run to run, so a line comes back only after a whole cycle\n");
    printf("of its part. 'in pages': the same lines, with pages in order and the lines random within each 16 KB page.\n");
    printf("%10s %18s %18s %18s %18s %18s\n", "window", "1 chain, 128 B", "1 a core, 128 B", "1 a core, 64 B", "1 a core, 256 B", "1 a core, in pages");
    for (size_t window = 4096; window <= (size_t(512) << 20); window *= 2) {
      printf("%10s", Probe::size(window).c_str());
      struct C { unsigned chains, spacing; bool page; const char *name; };
      const C cs[] = {{1, 128, false, "1 chain 128 B"}, {p.cores, 128, false, "1 a core 128 B"}, {p.cores, 64, false, "1 a core 64 B"},
                      {p.cores, 256, false, "1 a core 256 B"}, {p.cores, 128, true, "1 a core 128 B in pages"}};
      for (auto &c : cs) {
        if (window / c.spacing < c.chains * 4) { printf(" %18s", "-"); continue; }
        const Stat ns = latency(window, c.chains, c.spacing, c.page);
        char cell[64];
        snprintf(cell, sizeof cell, "%.0f%s (%.0f)", ns.med, ns.loose() ? "~" : "", ns.med * p.ghz);
        printf(" %18s", cell);
        p.record("latency", std::string(c.name) + ", " + Probe::size(window), ns, "ns");
      }
      printf("\n");
    }
  }

  // GB/s reading 512 MB once with `simds` SIMD groups a core, `inflight` loads a lane in flight, V of `bytesV`.
  Stat inflight(unsigned simdsACore, unsigned inflight, const char *v, unsigned bytesV) {
    const size_t bytes = size_t(512) << 20;
    const unsigned simds = p.cores * simdsACore;
    Walk w{0, uint32_t(bytes / bytesV / simds / (32 * inflight) * (32 * inflight)), 0, 0};
    w.steps = w.slice / (32 * inflight);
    id<MTLBuffer> b = p.buffer(p.big, bytes);
    auto pipe = p.pipeline(@"inflight", @{@"STREAM" : @"1", @"V" : @(v), @"SHARED" : @"0", @"WRITE" : @"0", @"INFLIGHT" : @(inflight).stringValue});
    const Stat t = p.timedClocked([=, this](id<MTLComputeCommandEncoder> e) {
      [e setComputePipelineState:pipe];
      [e setBuffer:b offset:0 atIndex:0];
      p.bindSink(e);
      [e setBytes:&w length:sizeof w atIndex:2];
      Probe::go(e, simds, 32);
    });
    return inverse(double(w.steps) * 32 * inflight * bytesV * simds / 1e9, t);
  }

  void saturation() {
    printf("Filling DRAM's bandwidth: GB/s reading 512 MB once, by SIMD groups a core and independent loads a lane in flight (16 B)\n");
    printf("%8s", "SIMDs");
    for (unsigned f : {1, 2, 4, 8}) printf(" %10u", f);
    printf("   loads in flight a lane\n");
    for (unsigned s : {1, 2, 4, 8, 16, 32}) {
      printf("%8u", s);
      for (unsigned f : {1, 2, 4, 8}) {
        const Stat g = inflight(s, f, "uint4", 16);
        printf(" %s", Probe::fmt(g, 0, 10).c_str());
        p.record("dram", std::to_string(s) + " SIMD groups a core, " + std::to_string(f) + " loads in flight, 16 B", g, "GB/s");
      }
      printf("\n");
    }
    printf("By load width, 16 SIMD groups a core:\n");
    for (auto [v, bytes] : std::vector<std::pair<const char *, unsigned>>{{"uint", 4}, {"uint2", 8}, {"uint4", 16}})
      for (unsigned f : {1, 4}) {
        const Stat g = inflight(16, f, v, bytes);
        printf("  %2u B a lane, %u in flight: %s GB/s\n", bytes, f, Probe::fmt(g, 0, 6).c_str());
        p.record("dram", "16 SIMD groups, " + std::to_string(f) + " loads in flight, " + std::to_string(bytes) + " B", g, "GB/s");
      }
    printf("Rows in random order (512 MB, 16 SIMD groups a core, 4 loads of 16 B in flight), against reading it in order:\n");
    const size_t bytes = size_t(512) << 20;
    for (unsigned rowBytes : {2048, 8192, 32768}) {
      const uint32_t rowsAll = uint32_t(bytes / rowBytes), simds = p.cores * 16, each = rowsAll / simds;
      std::vector<uint32_t> order(rowsAll);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), p.random);
      id<MTLBuffer> table = [p.device newBufferWithBytes:order.data() length:order.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b = p.buffer(p.big, bytes);
      Walk w{each, rowBytes / 16, 0, 0};
      auto pipe = p.pipeline(@"rows", @{@"STREAM" : @"1", @"V" : @"uint4", @"SHARED" : @"0", @"WRITE" : @"0", @"INFLIGHT" : @"4"});
      const Stat t = p.timedClocked([=, this](id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:pipe];
        [e setBuffer:b offset:0 atIndex:0];
        p.bindSink(e);
        [e setBytes:&w length:sizeof w atIndex:2];
        [e setBuffer:table offset:0 atIndex:3];
        Probe::go(e, simds, 32);
      });
      const Stat g = inverse(double(each) * simds * rowBytes / 1e9, t);
      printf("  rows of %5u B: %s GB/s\n", rowBytes, Probe::fmt(g, 0, 6).c_str());
      p.record("dram", "random rows of " + std::to_string(rowBytes) + " B", g, "GB/s");
    }
  }

  void gemv() {
    printf("A quantized matrix-vector product: a simple scalar kernel, K = 4096, a 64 MB matrix read once, block scales in\n");
    printf("half, activations read from cache. 'shared rows': every row reads the same activations, so that rows add\n");
    printf("arithmetic but not activation bytes. Outputs are checked against the CPU on 4 columns.\n");
    printf("(GHz and the pipeline's thread limit are those of the ordinary variant)\n");
    printf("%-30s %6s %10s %10s %14s %8s %10s %10s\n", "weights", "rows", "us", "GB/s", "shared rows us", "GHz", "limit", "check");
    struct F { const char *name; unsigned bits, magic; };
    for (auto f : {F{"4-bit, shift, mask, convert", 4, 0}, F{"4-bit, magic half", 4, 1}, F{"8-bit, as_type<char4>", 8, 0}}) {
      const unsigned K = 4096, blocks = K / 32, bytesCol = blocks * (f.bits == 4 ? 16 : 32);
      const unsigned columns = unsigned((size_t(64) << 20) / bytesCol);
      // Its own matrix, the same bytes in every run: a fixed pattern of words.
      id<MTLBuffer> w = [p.device newBufferWithLength:size_t(columns) * bytesCol options:MTLResourceStorageModeShared];
      for (size_t i = 0; i < w.length / 4; ++i) ((uint32_t *)w.contents)[i] = uint32_t(i * 2654435761u) ^ 0x5bd1e995u;
      id<MTLBuffer> scales = [p.device newBufferWithLength:size_t(columns) * blocks * 2 options:MTLResourceStorageModeShared];
      for (size_t i = 0; i < size_t(columns) * blocks; ++i) ((__fp16 *)scales.contents)[i] = __fp16(0.01f);
      id<MTLBuffer> x = [p.device newBufferWithLength:size_t(16) * K * 2 options:MTLResourceStorageModeShared];
      for (size_t i = 0; i < size_t(16) * K; ++i) ((__fp16 *)x.contents)[i] = __fp16(0.5f + (i % 7) * 0.01f);
      id<MTLBuffer> out[2] = {[p.device newBufferWithLength:size_t(16) * columns * 4 options:MTLResourceStorageModeShared],
                              [p.device newBufferWithLength:size_t(16) * columns * 4 options:MTLResourceStorageModeShared]};
      for (unsigned rows : {1, 2, 4, 8, 16}) {
        Stat t[2];
        unsigned limit = 0;
        double ghz = 0, ghzShared = 0, worst = 0;
        // The two variants are timed in the same rounds, in a random order each round; each writes its own outputs.
        std::vector<Encode> cases;
        for (unsigned shared : {0, 1}) {
          auto pipe = p.pipeline(@"gemv", @{@"GEMV" : @"1", @"ROWS" : @(rows).stringValue, @"BITS" : @(f.bits).stringValue, @"MAGIC" : @(f.magic).stringValue,
                                            @"SHARED_ACTS" : @(shared).stringValue});
          if (!shared) limit = unsigned(pipe.maxTotalThreadsPerThreadgroup);
          const unsigned simds = p.cores * 32;
          id<MTLBuffer> o = out[shared];
          cases.push_back([=, this](id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pipe];
            [e setBuffer:w offset:0 atIndex:0];
            p.bindSink(e);
            [e setBytes:&columns length:4 atIndex:2];
            [e setBuffer:scales offset:0 atIndex:3];
            [e setBuffer:x offset:0 atIndex:4];
            [e setBuffer:o offset:0 atIndex:5];
            Probe::go(e, simds / 4, 128);
          });
        }
        const std::vector<Stat> both = p.timedMany(cases, {false, false});
        t[0] = both[0], t[1] = both[1], ghz = p.manyGhz[0], ghzShared = p.manyGhz[1];
        for (unsigned shared : {0, 1}) {
          // The CPU's product on 4 columns, decoded the same way; the error relative to the sum of |terms|.
          for (unsigned n = 0; n < 4; ++n)
            for (unsigned r = 0; r < rows; ++r) {
              double sum = 0, mag = 0;
              const __fp16 *xa = (const __fp16 *)x.contents + (shared ? 0 : r) * K;
              const unsigned shift = shared ? r * 64 : 0;
              for (unsigned b = 0; b < blocks; ++b) {
                const double scale = double(((const __fp16 *)scales.contents)[size_t(n) * blocks + b]);
                const uint32_t *words = (const uint32_t *)w.contents + (size_t(n) * bytesCol + b * (bytesCol / blocks)) / 4;
                for (unsigned k = 0; k < 32; ++k) {
                  double q;
                  if (f.bits == 8) q = double(int8_t(words[k / 4] >> (8 * (k % 4))));
                  else {
                    const uint32_t word = words[k / 8];
                    const unsigned j = k % 8, nib = f.magic ? (j % 2 ? j / 2 + 4 : j / 2) : j;
                    q = double((word >> (4 * nib)) & 15) - 8;
                  }
                  const double term = q * double(xa[(b * 32 + k + shift) % K]) * scale;
                  sum += term, mag += std::fabs(term);
                }
              }
              const double got = ((const float *)out[shared].contents)[size_t(r) * columns + n];
              const double err = std::fabs(got - sum) / std::max(mag, 1e-9);
              worst = std::isfinite(err) ? std::max(worst, err) : INFINITY;  // a NaN or infinity fails the check
            }
        }
        const double bytes = double(columns) * (bytesCol + blocks * 2);
        const Stat gb = inverse(bytes / 1e9, t[0]);
        char check[32];
        snprintf(check, sizeof check, "%s", worst < 1e-2 ? "ok" : "MISMATCH");
        printf("%-30s %6u %s %s %s %8.3f %10u %10s\n", f.name, rows, Probe::fmt(t[0] * 1e6, 0, 10).c_str(), Probe::fmt(gb, 0, 10).c_str(),
               Probe::fmt(t[1] * 1e6, 0, 14).c_str(), ghz, limit, check);
        if (worst >= 1e-2) printf("       (largest error %.2g of the sum of |terms|)\n", worst);
        p.ghz = ghz;
        p.record("gemv", std::string(f.name) + ", rows " + std::to_string(rows), gb, "GB/s");
        p.ghz = ghzShared;
        p.record("gemv", std::string(f.name) + ", rows " + std::to_string(rows) + ", shared rows", t[1] * 1e6, "us");
      }
    }
  }

  void run() {
    for (auto f : {&Memory::bandwidth, &Memory::latencies, &Memory::saturation, &Memory::gemv}) {
      (this->*f)();
      p.clockNote();
      printf("\n");
    }
  }
};
