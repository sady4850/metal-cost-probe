# metal-cost-probe

A small Metal microbenchmark that measures what an Apple GPU core pays for its basic work:
- what a matrix product, a scalar operation, a threadgroup memory access and a barrier cost;
- what each level of memory delivers, in bandwidth and in latency;
- what a dispatch costs, and how passes share the GPU when they overlap.

Figures are given in **core cycles** where that makes sense, so that they carry over to other clocks. The probe reads
the clock from the system's table of GPU power states and checks it against the measured rate of matrix products.

It is a companion to [metal-occupancy-probe](https://github.com/sady4850/metal-occupancy-probe), which counts how many
threadgroups a core keeps resident.

## Result: Apple M1 Pro (Apple7, 16-core GPU)

- **Setup:** macOS 27.2.1, AC power, clock 1.296 GHz (the top state).
- **Raw data:** `results/m1-pro-16c/`.
- **Repeatability:** the figures below come from three full runs, which agree within a few percent. The exceptions
  are noted.

### 1. Matrix products reach about 95% of peak, but only with enough independent chains

A core's peak is 128 fp32 multiply-adds a cycle, so one 8×8×8 product (`simdgroup_multiply_accumulate`) a SIMD group
takes 4 core cycles at best.

Core cycles a product, for A, B, C = half, float, float. The other type combinations are within 0.3 cycles.

| independent chains a SIMD group | 1 SIMD group a core | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| 1 | 25.8 | 6.7 | 6.3 | 4.6 |
| 4 | 19.1 | 4.8 | 6.6 | 4.5 |
| 16 | 16.7 | **4.2** | 5.3 | 4.3 |

- **Latency:** a dependent product takes about **26 cycles**.
- **Chains:** at 4 SIMD groups a core, one chain each gives 6.7 cycles, and 16 chains each give 4.2. With 16 SIMD
  groups a core, even one chain each comes close (4.6).
- **Throughput:** the best case is 4.2 cycles, 95% of the peak (2.54 T fp32 multiply-adds a second on 16 cores).
- **8 SIMD groups a core** were slower than 4 in every run. This is measured, not explained.

### 2. Scalar operations

Core cycles a SIMD group instruction; 0.25 is the peak (4 schedulers, one instruction a cycle each).

| operation | latency, cycles | throughput, 4 chains × 48 SIMD groups |
|---|---:|---:|
| fp32 or fp16 multiply-add, add | 4.2 | 0.29–0.33 |
| u32 add | 4.2 | 0.34 |
| u32 multiply | 5.2 | 1.05 |
| u32 shift, xor | 5.2 | 1.05 |
| u32 shift by a variable | 9.1 | 1.09 |
| u64 add | 6.4 | 1.2 |
| u64 multiply | 10.4 | 4.1–4.2 |
| u64 `x + 2048 * y` | 12.7 | 3.3–3.6 |

- **Floating point:** fp32 and fp16 cost the same.
- **32-bit integers:** multiply and shift run at a quarter of the add rate.
- **64-bit integers:** an address computed in 64 bits, as in `x + 2048 * y`, costs about **ten 32-bit adds**. In
  kernels that compute many addresses, 32-bit offsets from one base pointer are cheaper.

### 3. Threadgroup memory and barriers

Threadgroups of 128; each lane reads or writes 16 contiguous bytes.

| | 1 threadgroup a core | 4 | 8 |
|---|---:|---:|---:|
| read, bytes a core and cycle | 47 | 104 | 111 |
| write, bytes a core and cycle | 78 | 110 | 120 |

That is about 2.2–2.5 TB/s over 16 cores: about 1.3× what the smallest windows of test 4 read from cache, and 3× a window of 64 KB or more.

Barrier, core cycles a threadgroup and step:

| work before each barrier | 1 threadgroup a core | 2 | 4 |
|---|---:|---:|---:|
| none | 66 | 33 | 16.5 |
| 8 dependent multiply-adds | 31 | 13.5 | 10.2 |
| 32 dependent multiply-adds | 31 | 14.5 | 13.9 |

- **Overlap:** a core overlaps the barriers of different threadgroups. With 2 or 4 threadgroups resident, each one's
  share of the cost falls about in proportion.
- **Back-to-back barriers:** with nothing between them, they cost about twice as much as barriers with work before
  them. This is repeatable, and not explained.

### 4. Memory levels: bandwidth and latency

**Bandwidth.** Every core walks the same window, with 16 bytes a lane and 16 SIMD groups a core.

| window | read, GB/s | read, bytes a core and cycle | write, GB/s |
|---|---:|---:|---:|
| 2–8 KB | 1500–1790 | 72–86 | 1320 |
| 16 KB | 1300–1320 | 63 | 1255 |
| 32 KB | 867 | 42 | 690 |
| 64 KB | 752 | 36 | 667 |
| 256 KB | 690 | 33 | 660 |
| 1 MB | 645 | 31 | 659 |
| 2 MB | 598 | 29 | 655 |
| 4 MB | 515–525 | 25 | 260 |
| 8 MB | 420–430 | 20–21 | 249 |
| 16 MB | 370 | 18 | 230 |
| 32 MB | 258–313\* | 12.5–15 | 222 |
| 64 MB | 182 | 8.8 | 222 |
| 256 MB | 172 | 8.3 | 212 |

\* 32 MB lies at the edge of the last cache, and it varies from run to run.

**Latency.** A chain of dependent loads: one lane a core, random order, one 128-byte line a load.

| window | ns | core cycles |
|---|---:|---:|
| ≤ 16 KB | 37 | 48 |
| 32 KB – 1 MB | 76 | 99 |
| 2 – 16 MB | 182–186 | 236–241 |
| 32 MB | 254–268 | 330–348 |
| ≥ 64 MB | 325–366 | 420–475 |

**What the tables say:**
- **Steps:** latency moves in clear steps above 16 KB, 1 MB and 16 MB. These are the probable sizes of the core's L1,
  of a GPU-wide L2, and of the system cache, before DRAM.
- **DRAM:** reads deliver 172 GB/s, about 86% of the M1 Pro's 200 GB/s.
- **Writes:** windows up to 2 MB stay in cache at about 660 GB/s. From 4 MB on, writes drop to the DRAM rate, while
  reads still gain from the system cache.

### 5. Dispatches and tails

**Launching.** An empty kernel, with one threadgroup a core in a serial dispatch:
- **The dispatch itself:** 2.1–2.3 µs.
- **A threadgroup on its core:** 17 ns up to 128 threads, then about 3.2 ns a SIMD group (101 ns at 1024 threads).

**Tails.** 24 dispatches of a kernel of which a core holds 4 threadgroups at once. The table gives the share of the
full rate.

| threadgroups a core in a dispatch | one dispatch after another | overlapping dispatches |
|---|---:|---:|
| 1 | 0.90 | 0.96–1.00 |
| 4 (one full round) | 0.99 | 0.99 |
| 4.06 (one threadgroup over a round) | **0.80** | 0.98 |
| 5 and more | 0.98–1.00 | 1.00 |

- **A round plus one:** the extra threadgroup costs a fifth of the rate.
- **Overlapping dispatches:** concurrent dispatches let the next pass fill the idle cores, and the loss disappears.

### 6. Two passes at once

**Sharing cores.** Two kernels run in one concurrent encoder, with threadgroups of 128 and A dispatched first. The table
gives the most threadgroups resident a core, counted only while both passes have threadgroups.

| live floats, A and B | A alone | B alone | A, while B runs | B, while A runs | together |
|---|---:|---:|---:|---:|---:|
| 80, 80 | 4 | 4 | 0 | 3.1–3.3 | 4 |
| 80, 48 | 4 | 6.5–7 | 0 | 4.7–4.8 | 5 |
| 104, 104 | 3 | 3 | 0 | 2.3–2.4 | 3 |
| 104, 48 | 3 | 6.7–7 | 3 | 4.1–4.2 | 5 |

- **Little interleaving:** in three of the four pairs, no threadgroup of A started once B's were running. B takes the
  cores as A's last threadgroups finish, so overlap fills the tail of the first pass and little more.
- **No more than alone:** together the two passes never had more threadgroups resident than the larger of them alone.

**Memory beside arithmetic.** A pass bound by memory (a 256 MB stream, 6.27 ms) runs together with one bound by
matrix products (3.14 ms):
- **One after the other:** 9.42 ms.
- **At once:** 8.46 ms, which is **0.90** of the sum. Perfect overlap would give 0.67.

## Using the figures

- **A roofline for a kernel:**
  - arithmetic: 4.2 cycles an 8×8×8 product a SIMD group, at 16 chains or more in flight a core;
  - memory: the bandwidth of the level where its working set lives.
- **Latency to hide:** about 26 cycles a matrix product, 48–99 cycles a cached load, 420+ cycles a DRAM load.
  Divide by the work between loads to see how many SIMD groups a core needs.
- **Address arithmetic:** 64-bit address arithmetic is roughly ten 32-bit operations. It is worth removing from inner
  loops.
- **Grid size:** count the threadgroups of a dispatch against what the cores hold. One threadgroup over a round costs
  up to 20% when the next dispatch cannot overlap it.

## Usage

```sh
make
./probe                     # every test (about two minutes)
./probe instructions        # matrix products, scalar operations, threadgroup memory, barriers
./probe memory              # bandwidth and latency against the window
./probe passes              # dispatch cost, tails, two passes at once
./probe env                 # the device, the clock and the settings
./run.sh <machine-name>     # the full run with environment and CSV, into results/<machine-name>/
```

Options:
- `--reps N`: runs a case (default 9).
- `--window MB`: the largest window of the memory tests (default 256, a power of two).
- `--csv FILE`: append rows to FILE.

`run.sh` waits for a quiet GPU before each test. A busy screen alone can halve some figures.

## Method

- **Clock.**
  - The probe reads the GPU's power states from the system (`voltage-states9` of the `pmgr` service) and takes the
    top one.
  - It uses that state when the measured peak of matrix products is within 10% of it, and otherwise the measured rate.
  - The figures in cycles assume the GPU runs at that clock under load. On AC power with a quiet machine, it did.
- **Figures:**
  - each case runs 9 times;
  - times are the fastest run, counts the median.
- **Matrix products and scalar operations:** N independent chains a SIMD group, each a long run of dependent
  operations. The rate comes from the GPU time of the dispatch.
- **Bandwidth:** each SIMD group reads or writes its slice of a window that all cores share. The window is small
  enough to stay in a cache level, or large enough to miss them all.
- **Latency:** one lane a core follows a random cycle of pointers through the window, one 128-byte line a load.
- **Two passes:**
  - Each threadgroup adds itself to a counter of its pass when it starts and takes itself off when it ends.
  - The most a core held is kept, counted only while the other pass has threadgroups too.
  - The four cases are interleaved over many rounds, and the median is taken.

## Limits and open questions

- **One device so far: M1 Pro, 16 cores.** Other Apple7 and Apple8 parts probably behave alike. From Apple9 on (M3),
  the core is different. Results from other machines are welcome: `./run.sh <name>` and a pull request.
- **Cache levels** are inferred from where the figures step. Their sizes are not read from the hardware.
- **Not explained:** why 8 SIMD groups a core are slower than 4 for matrix products, and why back-to-back barriers cost
  more than barriers with work between them.
- **Two passes:** only a concurrent encoder within one command buffer is measured. Separate command queues are not.

## Sources

- [philipturner/metal-benchmarks](https://github.com/philipturner/metal-benchmarks): instruction throughput and
  latency tables for Apple GPUs.
- Mesa's AGX compiler, [`agx_performance.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/asahi/compiler/agx_performance.c):
  a cost model of the same cores.
- [metal-occupancy-probe](https://github.com/sady4850/metal-occupancy-probe): how many threadgroups a core keeps
  resident, against registers and threadgroup memory.
