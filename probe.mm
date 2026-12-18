// metal-cost-probe: what an Apple GPU core pays for its work: instructions, memory levels, a synthetic matrix tile,
// dispatches and passes, and mixture-of-experts grids. One table a test; every figure names the case it was measured in.
#include "src/harness.h"
#include "src/instructions.h"
#include "src/memory.h"
#include "src/tile.h"
#include "src/passes.h"
#include "src/experts.h"

static int usage() {
  fprintf(stderr, "usage: probe [all|env|instructions|memory|tile|passes|experts] [--only NAME] [--reps N] [--csv FILE]\n");
  return 2;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      Probe probe;
      if (!probe.device || !probe.cores) throw std::runtime_error("no Apple GPU found");
      std::string mode = "all", only;
      bool named = false;
      for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--", 0) != 0) { if (named) return usage(); mode = a; named = true; continue; }
        if (++i == argc) return usage();
        if (a == "--reps") probe.reps = unsigned(strtoul(argv[i], nullptr, 0));
        else if (a == "--only") only = argv[i];
        else if (a == "--csv") {
          probe.csv = fopen(argv[i], "a");
          if (!probe.csv) throw std::runtime_error(std::string("cannot open ") + argv[i]);
          if (ftell(probe.csv) == 0) fprintf(probe.csv, "test,case,value,unit,p25,p75,ghz\n");
        } else return usage();
      }
      if (!probe.reps) return usage();
      Instructions ins{probe};
      if (mode == "env" || mode == "all") {
        NSProcessInfo *i = NSProcessInfo.processInfo;
        printf("GPU: %s, %u cores\nmacOS: %s\nLow Power Mode: %s\nruns a case: %u\nfamilies:", probe.device.name.UTF8String, probe.cores,
               i.operatingSystemVersionString.UTF8String, i.lowPowerModeEnabled ? "on" : "off", probe.reps);
        for (int f = 1; f <= 12; ++f) if ([probe.device supportsFamily:MTLGPUFamily(MTLGPUFamilyApple1 + f - 1)]) printf(" Apple%d", f);
        printf("\n");
        if (mode == "env") return 0;
      }
      ins.clock();
      printf("\n");
      auto want = [&](const char *m) { return mode == "all" || mode == m; };
      if (want("instructions")) {
        if (only.empty()) ins.run();
        else if (only == "matrices") ins.matrices();
        else if (only == "scalars") ins.scalars();
        else if (only == "decoders") ins.decoders();
        else if (only == "local") ins.localMemory();
        else if (only == "phase") ins.localPhase();
        else if (only == "barriers") ins.barriers();
        else if (only == "reductions") ins.reductions();
        else return usage();
        if (!only.empty()) { probe.clockNote(); printf("\n"); }
      }
      if (want("memory")) {
        Memory mem{probe};
        if (only.empty()) mem.run();
        else if (only == "bandwidth") mem.bandwidth();
        else if (only == "latency") mem.latencies();
        else if (only == "saturation") mem.saturation();
        else if (only == "gemv") mem.gemv();
        else return usage();
        if (!only.empty()) { probe.clockNote(); printf("\n"); }
      }
      if (want("tile")) {
        Tile tile{probe};
        if (only.empty()) tile.run();
        else if (only == "parts") tile.parts();
        else if (only == "mixed") tile.mixedRun();
        else if (only == "fragments") tile.fragments();
        else return usage();
        if (!only.empty()) { probe.clockNote(); printf("\n"); }
      }
      if (want("passes")) {
        Passes passes{probe};
        if (only.empty()) passes.run();
        else if (only == "launch") passes.launch();
        else if (only == "tails") passes.tails();
        else if (only == "chains") passes.chains();
        else if (only == "mix") passes.mix();
        else if (only == "overlap") passes.overlap();
        else return usage();
        if (!only.empty()) { probe.clockNote(); printf("\n"); }
      }
      if (want("experts")) {
        Experts experts{probe};
        if (only.empty()) experts.run();
        else if (only == "grids") experts.grids();
        else if (only == "moving") experts.moving();
        else return usage();
        if (!only.empty()) { probe.clockNote(); printf("\n"); }
      }
      ins.clockAgain();
      if (probe.csv) fclose(probe.csv);
    } catch (const std::exception &e) { fprintf(stderr, "probe: %s\n", e.what()); return 1; }
  }
}
