// The probe's harness: the device, pipelines compiled from the kernel source behind macros, timing, statistics and output.
#pragma once
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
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
#include "kernels/common.metal.h"
#include "kernels/instructions.metal.h"
#include "kernels/memory.metal.h"
#include "kernels/tile.metal.h"
#include "kernels/passes.metal.h"
#include "kernels/experts.metal.h"
    ;

using Macros = NSDictionary<NSString *, NSString *> *;

// The GPU's performance states, read through IOReport (no privileges needed): the time in each state between two
// samples gives the average clock of a measurement. State Pn runs at the n-th lowest frequency of the system's table.
extern "C" {
typedef struct IOReportSub *IOReportSubscriptionRef;
CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
IOReportSubscriptionRef IOReportCreateSubscription(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef, CFMutableDictionaryRef, CFTypeRef);
CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
CFStringRef IOReportChannelGetSubGroup(CFDictionaryRef);
int IOReportStateGetCount(CFDictionaryRef);
uint64_t IOReportStateGetResidency(CFDictionaryRef, int);
CFStringRef IOReportStateGetNameForIndex(CFDictionaryRef, int);
}
struct GpuClock {
  std::vector<double> mhz;  // the table, lowest first
  IOReportSubscriptionRef subscription = nullptr;
  CFMutableDictionaryRef channels = nullptr;
  CFDictionaryRef last = nullptr;

  GpuClock() {
    io_iterator_t it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceNameMatching("pmgr"), &it) == KERN_SUCCESS) {
      while (io_object_t o = IOIteratorNext(it)) {
        NSData *d = CFBridgingRelease(IORegistryEntryCreateCFProperty(o, CFSTR("voltage-states9"), nullptr, 0));
        for (size_t i = 0; i + 8 <= d.length; i += 8) {
          uint32_t f;
          memcpy(&f, (const char *)d.bytes + i, 4);
          if (f) mhz.push_back(f < 10000000 ? f / 1e3 : f / 1e6);  // newer chips count in kHz
        }
        IOObjectRelease(o);
      }
      IOObjectRelease(it);
    }
    std::sort(mhz.begin(), mhz.end());
    CFDictionaryRef group = IOReportCopyChannelsInGroup(CFSTR("GPU Stats"), CFSTR("GPU Performance States"), 0, 0, 0);
    if (group) {
      CFMutableDictionaryRef m = CFDictionaryCreateMutableCopy(nullptr, 0, group);
      subscription = IOReportCreateSubscription(nullptr, m, &channels, 0, nullptr);
      CFRelease(group);
    }
  }
  double top() const { return mhz.empty() ? 0 : mhz.back() / 1e3; }
  bool works() const { return subscription && !mhz.empty(); }
  void start() {
    if (!works()) return;
    if (last) CFRelease(last);
    last = IOReportCreateSamples(subscription, channels, nullptr);
  }
  // The average clock in GHz while the GPU was on since start(), 0 if unknown; `low` gets the share of time below the top.
  double since(double *low = nullptr) {
    if (!works() || !last) return 0;
    CFDictionaryRef now = IOReportCreateSamples(subscription, channels, nullptr);
    NSDictionary *d = CFBridgingRelease(IOReportCreateSamplesDelta(last, now, nullptr));
    CFRelease(now);
    double weighted = 0, on = 0, below = 0;
    for (NSDictionary *c in d[@"IOReportChannels"]) {
      CFDictionaryRef cc = (__bridge CFDictionaryRef)c;
      if (![(__bridge NSString *)IOReportChannelGetSubGroup(cc) isEqualToString:@"GPU Performance States"]) continue;
      for (int i = 0, n = IOReportStateGetCount(cc); i < n; ++i) {
        NSString *name = (__bridge NSString *)IOReportStateGetNameForIndex(cc, i);
        if (![name hasPrefix:@"P"]) continue;
        const int state = [name substringFromIndex:1].intValue;
        const double r = double(IOReportStateGetResidency(cc, i));
        if (state < 1 || state > int(mhz.size()) || r == 0) continue;
        weighted += r * mhz[state - 1], on += r;
        if (state < int(mhz.size())) below += r;
      }
    }
    if (low) *low = on ? below / on : 0;
    return on ? weighted / on / 1e3 : 0;
  }
};
using Encode = std::function<void(id<MTLComputeCommandEncoder>)>;

// A figure from several rounds: the median and the quartiles.
struct Stat {
  double med = 0, lo = 0, hi = 0;
  Stat operator*(double k) const { return k >= 0 ? Stat{med * k, lo * k, hi * k} : Stat{med * k, hi * k, lo * k}; }
  Stat operator/(double k) const { return *this * (1 / k); }
  // True when the quartiles lie more than `share` apart, relative to the median.
  bool loose(double share = 0.03) const { return med != 0 && (hi - lo) / std::fabs(med) > share; }
};
static Stat statOf(std::vector<double> v) {
  if (v.empty()) return {};
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  const double med = n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
  return {med, v[(n - 1) / 4], v[(3 * (n - 1) + 3) / 4]};
}
// k over a figure: the quartiles swap.
static Stat inverse(double k, Stat s) { return {k / s.med, k / s.hi, k / s.lo}; }
// Least squares slope of y against x.
static double slopeOf(const std::vector<double> &x, const std::vector<double> &y) {
  const double mx = std::accumulate(x.begin(), x.end(), 0.0) / x.size(), my = std::accumulate(y.begin(), y.end(), 0.0) / y.size();
  double sxy = 0, sxx = 0;
  for (size_t i = 0; i < x.size(); ++i) sxy += (x[i] - mx) * (y[i] - my), sxx += (x[i] - mx) * (x[i] - mx);
  return sxx > 0 ? sxy / sxx : 0;
}

struct Probe {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];
  NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines = [NSMutableDictionary new];
  // Typed inputs that kernels start from (4096 values each), and the sink where every thread leaves a checksum.
  id<MTLBuffer> inF = nil, inH = nil, inU = nil, inL = nil, sink = nil, counters = nil;
  id<MTLBuffer> big = nil, other = nil;
  unsigned cores = gpuCores(), reps = 9;
  GpuClock clock;
  double ghz = 0;          // the clock that figures in cycles use: the measured average of the last measurement, else nominal
  double nominalGhz = 0;   // the top of the system's table
  double lowShare = 0;     // the share of the last measurement's GPU time spent below the top state
  double minGhz = 1e9, maxGhz = 0;  // the range of measured clocks since resetClock()
  void resetClock() { minGhz = 1e9, maxGhz = 0; }
  FILE *csv = nullptr;
  std::mt19937 random{12345};

  // Kernels read their inputs at an index below 4096 of their own type, up to 16 bytes (half4, float4, ulong2): each
  // input buffer holds 64 KB of finite values of its type.
  Probe() {
    const size_t bytes = 65536;
    inF = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    inH = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    inU = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    inL = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    sink = [device newBufferWithLength:size_t(kSinkRegions) * kSinkRegion options:MTLResourceStorageModeShared];
    counters = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    std::uniform_real_distribution<float> f(0.5f, 1.0f);
    std::uniform_int_distribution<uint32_t> u;
    for (size_t i = 0; i < bytes / 4; ++i) ((float *)inF.contents)[i] = f(random);
    for (size_t i = 0; i < bytes / 2; ++i) ((__fp16 *)inH.contents)[i] = __fp16(f(random));
    for (size_t i = 0; i < bytes / 4; ++i) ((uint32_t *)inU.contents)[i] = u(random) | 1;  // odd, so that products never reach zero
    for (size_t i = 0; i < bytes / 8; ++i) ((uint64_t *)inL.contents)[i] = (uint64_t(u(random)) << 32 | u(random)) | 1;
  }
  // The sink: each dispatch that may run beside another writes its own region (SINK masks to one region).
  static constexpr unsigned kSinkRegions = 32, kSinkRegion = (1u << 20) * 4;
  void bindSink(id<MTLComputeCommandEncoder> e, unsigned region = 0, unsigned index = 1) {
    [e setBuffer:sink offset:size_t(region % kSinkRegions) * kSinkRegion atIndex:index];
  }
  // Fills a buffer with finite halfs in [0.5, 1), for kernels that read it as half.
  void fillHalf(id<MTLBuffer> b) {
    __fp16 *h = (__fp16 *)b.contents;
    for (size_t i = 0; i < b.length / 2; ++i) h[i] = __fp16(0.5f + float(i * 2654435761u % 1000) * 0.0005f);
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

  id<MTLComputePipelineState> pipeline(NSString *name, Macros macros = @{}) {
    NSMutableString *key = [name mutableCopy];
    for (NSString *k in [macros.allKeys sortedArrayUsingSelector:@selector(compare:)]) [key appendFormat:@" %@=%@", k, macros[k]];
    if (id<MTLComputePipelineState> p = pipelines[key]) return p;
    // In the source, as preprocessorMacros splits a value at its spaces.
    NSMutableString *source = [NSMutableString new];
    for (NSString *k in macros) [source appendFormat:@"#define %@ %@\n", k, macros[k]];
    [source appendString:@(kSource)];
    NSError *e = nil;
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion3_0;
    id<MTLLibrary> l = [device newLibraryWithSource:source options:o error:&e];
    if (!l) throw std::runtime_error(std::string("compile ") + key.UTF8String + ": " + e.localizedDescription.UTF8String);
    id<MTLFunction> f = [l newFunctionWithName:name];
    if (!f) throw std::runtime_error(std::string("no kernel ") + key.UTF8String);
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:f error:&e];
    if (!p) throw std::runtime_error(std::string("pipeline ") + key.UTF8String + ": " + e.localizedDescription.UTF8String);
    return pipelines[key] = p;
  }

  // One command buffer: the GPU's seconds.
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
  // The median of `reps` runs after one that is not counted; each run's clock is read too (see perUnit).
  Stat timed(const Encode &encode, bool concurrent = false) {
    once(encode, concurrent);
    std::vector<double> t, c;
    double low = 0;
    for (unsigned i = 0; i < reps; ++i) {
      clock.start();
      const double s = once(encode, concurrent);
      double below = 0;
      const double g = clock.since(&below);
      low += below;
      t.push_back(s), c.push_back(s * (g > 0 ? g : nominalGhz) * 1e9);
    }
    return settle(statOf(t), statOf(c), low / reps);
  }
  // After a measurement: its seconds and cycles, and the clock between them, become those that cycles() uses.
  Stat lastSeconds, lastCycles;
  Stat settle(Stat seconds, Stat cyc, double low) {
    lastSeconds = seconds, lastCycles = cyc, lowShare = low;
    ghz = seconds.med > 0 && cyc.med > 0 ? cyc.med / seconds.med / 1e9 : nominalGhz;
    if (clock.works()) minGhz = std::min(minGhz, ghz), maxGhz = std::max(maxGhz, ghz);
    return seconds;
  }
  static void go(id<MTLComputeCommandEncoder> e, unsigned groups, unsigned threads) {
    [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  }
  // Binds the inputs of type `t` at 0 and the sink at 1.
  void bindIn(id<MTLComputeCommandEncoder> e, char t, unsigned region = 0) {
    [e setBuffer:(t == 'f' ? inF : t == 'h' ? inH : t == 'l' ? inL : inU) offset:0 atIndex:0];
    bindSink(e, region);
  }

  // Steps that make a run about `seconds` long, found by growing from a short one.
  uint32_t steps(const std::function<Encode(uint32_t)> &of, double seconds = 8e-3, uint32_t start = 16) {
    uint32_t n = start;
    while (n < (1u << 26)) {
      const double t = once(of(n));
      if (t > seconds / 8) return std::max(4u, uint32_t(n * std::min(16.0, seconds / t)));
      n *= 4;
    }
    return n;
  }
  // Seconds a unit of work: runs of n/4, n/2, 3n/4 and n units in random order, a line fitted a round, the slope's
  // median and quartiles over `reps` rounds. Without the start, the end and the first values of a run.
  // Each run's average clock is read too, and a second line is fitted to its cycles: `ghz` becomes their ratio, so
  // that cycles() of the result counts cycles at the clock each run actually had, when the GPU changed state.
  Stat perUnit(const std::function<Encode(uint32_t)> &of, uint32_t n, bool concurrent = false) {
    n = std::max(n, 4u);
    std::vector<uint32_t> lengths{n / 4, n / 2, 3 * n / 4, n};
    once(of(n), concurrent);
    std::vector<double> slopes, cycleSlopes;
    double low = 0;
    for (unsigned r = 0; r < reps; ++r) {
      std::shuffle(lengths.begin(), lengths.end(), random);
      std::vector<double> x, y, c;
      for (uint32_t l : lengths) {
        clock.start();
        const double t = once(of(l), concurrent);
        double below = 0;
        const double g = clock.since(&below);
        low += below;
        x.push_back(l), y.push_back(t), c.push_back(t * (g > 0 ? g : nominalGhz) * 1e9);
      }
      slopes.push_back(slopeOf(x, y)), cycleSlopes.push_back(slopeOf(x, c));
    }
    return settle(statOf(slopes), statOf(cycleSlopes), low / (reps * lengths.size()));
  }
  Stat perUnit(const std::function<Encode(uint32_t)> &of) { return perUnit(of, steps(of)); }

  // Several cases compared with each other, measured in the same rounds in a new random order each round, so that a
  // change of the GPU's state meets them all. Each case keeps its own cycles and clock (manyCycles, manyGhz).
  std::vector<Stat> manyCycles;
  std::vector<double> manyGhz;
  std::vector<Stat> timedMany(const std::vector<Encode> &cases, const std::vector<bool> &concurrent) {
    const size_t n = cases.size();
    for (size_t i = 0; i < n; ++i) once(cases[i], concurrent[i]);
    std::vector<std::vector<double>> t(n), c(n);
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (unsigned r = 0; r < reps; ++r) {
      std::shuffle(order.begin(), order.end(), random);
      for (size_t i : order) {
        clock.start();
        const double s = once(cases[i], concurrent[i]);
        const double g = clock.since();
        t[i].push_back(s), c[i].push_back(s * (g > 0 ? g : nominalGhz) * 1e9);
      }
    }
    return finishMany(t, c);
  }
  // The same for slopes: every round runs each case at its 4 lengths, all in one random order.
  std::vector<Stat> perUnitMany(const std::vector<std::function<Encode(uint32_t)>> &ofs) {
    const size_t n = ofs.size();
    std::vector<uint32_t> ns;
    for (auto &of : ofs) ns.push_back(std::max(steps(of), 4u));
    for (size_t i = 0; i < n; ++i) once(ofs[i](ns[i]));
    std::vector<std::pair<size_t, uint32_t>> runs;
    for (size_t i = 0; i < n; ++i) for (uint32_t k = 1; k <= 4; ++k) runs.push_back({i, ns[i] * k / 4});
    std::vector<std::vector<double>> slopes(n), cycleSlopes(n);
    for (unsigned r = 0; r < reps; ++r) {
      std::shuffle(runs.begin(), runs.end(), random);
      std::vector<std::vector<double>> x(n), y(n), c(n);
      for (auto [i, l] : runs) {
        clock.start();
        const double s = once(ofs[i](l));
        const double g = clock.since();
        x[i].push_back(l), y[i].push_back(s), c[i].push_back(s * (g > 0 ? g : nominalGhz) * 1e9);
      }
      for (size_t i = 0; i < n; ++i) slopes[i].push_back(slopeOf(x[i], y[i])), cycleSlopes[i].push_back(slopeOf(x[i], c[i]));
    }
    return finishMany(slopes, cycleSlopes);
  }
  std::vector<Stat> finishMany(const std::vector<std::vector<double>> &t, const std::vector<std::vector<double>> &c) {
    std::vector<Stat> out;
    manyCycles.clear(), manyGhz.clear();
    for (size_t i = 0; i < t.size(); ++i) {
      const Stat s = statOf(t[i]), cs = statOf(c[i]);
      out.push_back(s), manyCycles.push_back(cs);
      const double g = s.med > 0 && cs.med > 0 ? cs.med / s.med / 1e9 : nominalGhz;
      manyGhz.push_back(g);
      if (clock.works()) minGhz = std::min(minGhz, g), maxGhz = std::max(maxGhz, g);
    }
    return out;
  }
  Stat timedClocked(const Encode &encode, bool concurrent = false) { return timed(encode, concurrent); }
  // A line under a table: the clocks its figures were measured at.
  void clockNote() {
    if (maxGhz > 0) printf("(clock during these measurements: %.3f-%.3f GHz; cycles are at the measured clock)\n", minGhz, maxGhz);
    resetClock();
  }

  double cycles(double seconds) const { return seconds * ghz * 1e9; }
  // Cycles of the last measurement's result: its own cycle figures (quartiles included), else seconds at its clock.
  Stat cycles(Stat s) const {
    if (s.med == lastSeconds.med && s.lo == lastSeconds.lo && s.hi == lastSeconds.hi) return lastCycles;
    return s * (ghz * 1e9);
  }

  void record(const std::string &test, const std::string &what, Stat v, const char *unit) {
    if (csv) fprintf(csv, "%s,\"%s\",%.5g,%s,%.5g,%.5g,%.4g\n", test.c_str(), what.c_str(), v.med, unit, v.lo, v.hi, ghz);
  }
  // A point estimate (a slope over variants, a difference): no quartiles of its own.
  void record(const std::string &test, const std::string &what, double v, const char *unit) {
    if (csv) fprintf(csv, "%s,\"%s\",%.5g,%s,,,%.4g\n", test.c_str(), what.c_str(), v, unit, ghz);
  }
  // A figure for a table: the median, marked ~ when its quartiles lie more than 3% apart.
  static std::string fmt(Stat s, int decimals = 1, int width = 9) {
    char b[64];
    snprintf(b, sizeof b, "%*.*f%s", width - 1, decimals, s.med, s.loose() ? "~" : " ");
    return b;
  }
  static std::string fmt(double v, int decimals = 1, int width = 9) { return fmt(Stat{v, v, v}, decimals, width); }

  // Buffers for the memory tests, kept between them, filled with varied data.
  id<MTLBuffer> buffer(__strong id<MTLBuffer> &b, size_t bytes) {
    if (!b || b.length < bytes) {
      b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      if (!b) throw std::runtime_error("no room for a buffer of " + std::to_string(bytes >> 20) + " MB");
      uint32_t *w = (uint32_t *)b.contents;
      for (size_t i = 0; i < bytes / 4; ++i) w[i] = uint32_t(i * 2654435761u) | 1;
    }
    return b;
  }
  static std::string size(size_t b) {
    char s[32];
    if (b >= (1 << 20)) snprintf(s, sizeof s, b % (1 << 20) ? "%.1f MB" : "%.0f MB", double(b) / (1 << 20));
    else snprintf(s, sizeof s, "%zu KB", b >> 10);
    return s;
  }
  static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
};
