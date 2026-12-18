# metal-cost-probe

A Metal microbenchmark for Apple GPUs. It measures what a GPU core pays for its work:
- **instructions:** matrix products, scalar operations, decoding packed weights, threadgroup memory, barriers and
  reductions;
- **memory:** each level's bandwidth and latency, the loads it takes to fill DRAM's bandwidth, and a quantized
  matrix-vector product;
- **a synthetic matrix tile:** built up part by part, plus products beside decoding and fragment loads;
- **dispatches and passes:** their costs, tails, chains of dependent passes, and two passes at once;
- **mixture-of-experts grids:** the same expert work dispatched in several ways.

Figures that belong to a core are given in **core cycles at the clock the GPU actually ran at**. The probe reads that
clock around every run through IOReport, which needs no privileges. The GPU lowers its clock under light load, even
on AC power, so a nominal clock would turn slow runs into false cycle counts.

Each figure belongs to the kernel and geometry it was measured with. The tables name them. Treat a figure as the cost
of that case, not as a general rule.

It is a companion to [metal-occupancy-probe](https://github.com/sady4850/metal-occupancy-probe), which counts how many
threadgroups a core keeps resident.

## Result: Apple M1 Pro (Apple7, 16-core GPU)

**Setup:** macOS 27.2.1, AC power, top clock 1.296 GHz.

**Raw data:** `results/m1-pro-16c/<UTC time>/`, with every table and `results.csv`. The CSV holds the median, the
quartiles and the measured clock of every figure.

**Runs.** Three full runs were made on the same commit, each with a clock check after every mode.
- **Instructions, passes and experts:** the figures come from run `2026-12-18T0846Z`. The median difference from run
  `2026-12-18T0853Z` is under 1% for most cases; the exceptions are in the text.
- **Memory:** run `2026-12-18T0846Z` is the only one whose memory mode was not disturbed. In the other two, the clock
  check after it read 86% of the usual matrix rate.
- **The tile:** the figures come from run `2026-12-18T0853Z`, which agrees with `2026-12-18T0831Z` within 1%. In
  `2026-12-18T0846Z` the tile mode came out 0–14% slower.
- **Earlier directories** come from earlier versions of the probe.

Tests where the GPU chose a low clock by itself are noted; their microseconds depend on that choice.

### 1. Matrix products

An 8×8×8 product (`simdgroup_multiply_accumulate`) is 512 multiply-adds. A core's peak is 128 a cycle, so the best
case is **4 core cycles a product**.

Core cycles a product (half, float, float; 8 or 16 independent chains a SIMD group). Two ways to set the SIMD groups a
core:
- **resident:** exactly n SIMD groups a core, as two threadgroups each held by 32 KB of threadgroup memory, over many
  rounds of the grid (even n only);
- **one round:** a grid of exactly cores × n threadgroups of 32. Its time is the busiest core's, wherever the GPU
  places the threadgroups.

| SIMD groups a core | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resident, 16 chains | | 9.4 | | 4.7 | | 4.4 | 4.3 | 4.14 | 4.07 | 4.09 | 4.07 | 4.06 |
| one round, 16 chains | 16.7 | 8.4 | 5.6 | 4.18 | 6.6 | 6.3 | 5.2 | 5.0 | 4.20 | 4.5 | 4.27 | 4.21 |

- **The peak:** about 98% of peak (4.06–4.09 cycles) from 12 resident SIMD groups a core.
- **One SIMD group** issues a product about every 16.7 cycles.
- **Grid shape:** with one round of the grid, the count matters a great deal. 4 a core reach 4.18, while 5, 6 and 8
  are 25–60% slower than 4.
- **Explanation:** the four schedulers of a core are a plausible part of the reason, but the data do not single out a
  model.
- **Operand types:** at 16 resident SIMD groups and 16 chains, half, float and mixed operands cost the same
  (4.07–4.18). One cell differs: at 8 resident and 4 chains, (half, half, float) takes 7.8 cycles against 4.4–4.6 for
  the others, in every run.
- **Chains:** at 4 resident SIMD groups, 1 chain takes 6.3–7.3 cycles, and 16 chains 4.7–4.8.

### 2. Scalar instructions

Core cycles a SIMD group for one more update `x = f(x, y)`, the slope over 8–32 updates a step.
- **Throughput:** 4 chains, 48 SIMD groups a core. 0.25 would be one instruction a cycle on each of 4 schedulers.
- **Latency:** one chain alone. Each update is followed by a non-linear step that nothing can be computed ahead of,
  and that step's own latency is subtracted.
- **"with an add":** the expression carries an add, which is not subtracted from the latency.

| expression | throughput | latency |
|---|---:|---:|
| fp32 `fma`, add, multiply | 0.28–0.29 | 2.0 |
| fp16 `fma` | 0.29 | 2.0 |
| `half2` `fma` | 0.54 | 2.0 |
| `half4` `fma` | 1.12 | 4.5 |
| fp32 → fp16 → fp32 | 0.43 | 2.0 |
| u32 add | 0.26 | not measured\* |
| u32 and, or, xor, min, select | 0.25–0.34 | 4.0, with an add |
| u32 shift by a constant | 0.35–0.83 | 5–6, with an add |
| u32 `extract_bits` | 0.83 | 5, with an add |
| u32 multiply, multiply-add | 1.11 | 3.0 |
| u32 `mulhi` | 1.9 | 7, with an add |
| u32 → fp32 → u32 | 1.9 | 8.3, with an add |
| u32 `x + 2048 y` | 1.06 | not measured\* |
| u64 add | 1.24 | not measured\* |
| u64 multiply | 4.0 | 10.4 |
| u64 `x + 2048 y` (y 32-bit) | 3.5 | not measured\* |

\* An add merges into the chain step's own add, so this method cannot see its latency.

- **Floating point:** fp32 and fp16 multiply-adds issue at about one a cycle a scheduler, with a latency of 2 cycles.
- **Packed halves:** `half2` costs about twice a scalar `half`, and `half4` four times.
- **Integers:** a 32-bit multiply costs about 4 adds. A conversion between integer and float costs about 7.
- **64 bits:** a 64-bit add costs about 4.8 times a 32-bit add, and a multiply 3.6 times. An address computed in 64
  bits costs 3.3 times one in 32 bits.

### 3. Decoding packed weights

Core cycles a weight and SIMD group to decode weights from a 32-bit word in registers, at 48 SIMD groups a core. Each
weight also gets one fp32 multiply-add, which costs 0.27–0.42 and is subtracted here.

| format and method | cycles a weight |
|---|---:|
| 4-bit, magic half: `(w & 0x000F000F) \| 0x64006400` as `half2`, minus 1032 | **0.65** |
| 4-bit, shift, mask, convert to float | 1.55 |
| 4-bit, `extract_bits` | 1.55 |
| 8-bit, `as_type<char4>`, convert | 1.07 |
| 8-bit, signed shifts | 1.83 |
| 2-bit, shift, mask, convert | 1.67 |
| 6-bit, 4 + 2 bits from two words | 2.32 |
| fp4 e2m1, table in threadgroup memory | 0.74 |
| fp4 e2m1, table in constant memory | 0.88 |
| fp4 e2m1, bits placed into a half, scaled | 2.44 |

- **The expensive step** is converting an integer to a float. The magic-half form builds the half's bits directly and
  avoids it.
- **Nibble order:** the magic-half form yields a word's nibbles in the order 0, 4, 1, 5, 2, 6, 3, 7. The weights must
  be packed to suit it, or the order fixed elsewhere.

### 4. Threadgroup memory, barriers and reductions

**Threadgroup memory.** Bytes a core and cycle. Each SIMD group works in its own 4 KB. Grids of exactly cores × n
threadgroups of 128:

| access | 1 threadgroup a core | 2 | 4 |
|---|---:|---:|---:|
| read `uint`, adjacent lanes | 29 | 56 | 77 |
| read `uint2` | 50 | 98 | 117 |
| read `uint4` | 75 | 128 | 95 |
| write `uint4` | 73 | 111 | 95 |
| read `uint`, lanes 16 words apart | 21 | 35 | 29 |
| read `uint`, lanes 32 words apart | 16 | 13 | 21 |
| read `uint`, lanes 33 words apart | 30 | 59 | 80 |

- **Strides:** lanes 16 or 32 words apart conflict, losing up to 4×. A stride of 33 does not conflict.
- **Residency held:** with 2, 3 or 4 threadgroups held a core over many rounds, `uint4` reads give 111–116 bytes a
  cycle. That holds whether SIMD groups start in step or staggered, and with slices of 2 or 4 KB.
- **Not explained:** the 128 at 2 and the 95 at 4 above belong to the single-round grid. This test cannot say why.

**Barriers.** Core cycles a step for threadgroups of 128. A step is n dependent multiply-adds, then a barrier.
- **Cost:** a barrier adds about **31 cycles** after work, and costs **67** back to back.
- **Several threadgroups a core:** the added cost becomes 21–75 cycles, depending on how the work overlaps.
- **An exchange:** writing, a barrier, reading another SIMD group's value, and a barrier take 159 cycles (171 for 256
  threads).

**Reductions** that the next step depends on, core cycles a step:

| reduction | 1 threadgroup of 128 a core | 4 |
|---|---:|---:|
| `simd_sum` | 70 | 105 |
| 5 `simd_shuffle_xor` and adds | 94 | 135 |
| over a threadgroup: `simd_sum`, memory, 2 barriers | 207 | 267 |
| a device atomic add | 563 | 762 |

### 5. Memory

**Bandwidth, GB/s.** 16 SIMD groups a core, 16 bytes a lane. Two ways to read a window:
- **shared:** every core walks the whole window;
- **private:** the window is split among all SIMD groups, so a core's own part is a sixteenth of it.

| window | shared read | private read | private write |
|---|---:|---:|---:|
| 2–8 KB | 1430–1750 | | |
| 16 KB | 1170 | | |
| 32–256 KB | 540–760 | 1330–1880 (128–256 KB) | 960–1280 |
| 512 KB – 1 MB | 620–660 | 650–660 | 650–1270 |
| 2 MB | 583 | 378 | 483 |
| 4–16 MB | 380–530 | 360–370 | 222–223 |
| 24 MB | 345 | 245 | 220 |
| 32 MB | 245 | 187 | 204 |
| 64 MB | 183 | 178 | 213 |
| 512 MB | | 171 | 196 |

- **A cold pass:** reading 64–512 MB once, timed alone after reading 256 MB of another buffer, gives 167–171 GB/s.
  Writing gives 198–207.
- **L1:** a core's own part of 8–16 KB reads at 85–91 bytes a core and cycle.
- **Small shared windows** (2–64 KB) vary by up to 3× from run to run, because the clock moves under them.

**Latency of a dependent load, ns** (cycles in brackets), 128 bytes between loads. Each chain walks its own part of
the window in a random cycle, and continues from run to run, so a line comes back only after a whole cycle of its
part.

| total window | ≤ 16 KB | 32–256 KB | 512 KB | 1 MB | 2–4 MB | 8–16 MB | 32 MB | 64 MB | ≥ 256 MB |
|---|---|---|---|---|---|---|---|---|---|
| one chain on the GPU | 37 (48) | 70 (91) | 96 | 200 | 262 | 326–340 | 359 | 451 | 490–519 (630–660) |
| one chain a core (part = window / 16) | 37 | 37 | 76 | 76 | 76–182 | 183–205 | 256 | 259 | 337–339 (436) |
| one chain a core, random only within 16 KB pages | 37 | 37 | 76 | 76 | 76–182 | 182–209 | 253 | 254 | 254–255 (330) |

- **L1:** about 16 KB a core, 37 ns.
- **The second level:** one chain alone sees about 70 ns only up to 256 KB. One chain a core keeps 76 ns up to 2 MB in
  all.
  - A plausible reading is a second level divided among groups of cores, but this test does not prove it.
- **Large windows:** one chain alone is 45–75% slower than one chain a core.
- **Pages:** at windows of 256 MB and more, walking pages in order saves 80–85 ns a load. That changes both the
  translation misses and the locality.

**Filling DRAM's bandwidth.** GB/s reading 512 MB once, by SIMD groups a core and independent 16-byte loads a lane:

| SIMD groups a core | 1 load in flight | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 1 | 23 | 40 | 75 | 125 |
| 2 | 46 | 79 | 130 | 183 |
| 4 | 88 | 137 | 180 | 181 |
| 8 | 90 | 160 | 174 | 174 |
| 16 | 85 | 139 | 171 | 176 |

- **What fills it:** 4 or more SIMD groups a core with 4 independent loads a lane reach 171–180 GB/s, and 2 with 8
  loads reach 183. Fewer loads in flight fall short.
- **One load in flight:** with a single load a lane, more SIMD groups stop helping at about 88 GB/s.
- **Narrow loads:** 4-byte loads reach 84 GB/s with 4 in flight, and 8-byte loads 118.
- **Random order:** rows of 2–32 KB read in random order lose nothing (169–172 GB/s).

**A quantized matrix-vector product.** A simple scalar kernel:
- **The data:** K = 4096, a 64 MB matrix read once, half scales a block of 32, activations read from cache.
- **The work:** each word is decoded once and used for every row.
- **The check:** outputs are checked against the CPU on 4 columns.
- **'shared rows':** every row reads the same 8 KB of activations, each at its own offset. Rows then add arithmetic and
  loads, but no activation bytes.

| weights | rows | µs | useful GB/s | shared rows, µs | GPU clock, GHz | thread limit |
|---|---:|---:|---:|---:|---:|---:|
| 4-bit, magic half | 1 | 1344 | 56 | 504 | 0.39 | 1024 |
| 4-bit, magic half | 2 | 803 | 94 | 776 | 1.30 | 896 |
| 4-bit, magic half | 4 | 3234 | 23 | 1552 | 1.30 | 576 |
| 4-bit, magic half | 16 | 19329 | 4 | 6740 | 1.30 | 448 |
| 8-bit | 1 | 877 | 81 | 445 | 0.39 | 1024 |
| 8-bit | 2 | 534 | 134 | 532 | 1.30 | 896 |
| 8-bit | 16 | 10314 | 7 | 4028 | 1.30 | 448 |

- **The clock:** a single-row pass run alone kept the GPU at its lowest state, 0.39 GHz. That is why it is slower than
  two rows.
- **Rows:** from 4 rows on, time grows with rows. About a third of the growth remains with shared activations, so the
  rest comes with the activation bytes.
- **Registers:** the thread limit falls to 448 at 8 rows, so registers bound occupancy too.
- **Unresolved:** the cause of the growth with rows is not settled. This kernel's shape is not one to copy for 4 or
  more rows.

### 6. A synthetic matrix tile, part by part

The tile:
- **Threads and outputs:** 128 threads make 32 × 64 outputs.
- **A step:** 32 of K, which is 128 products, so the best case is 512 core cycles.
- **Weights:** 4-bit, 16 MB in all; each threadgroup walks its own part.

This is the steady-state rate of a synthetic staged tile on reused data. It has no block scales and no output, and
its numbers are not checked.

Core cycles a threadgroup step, with 8 threadgroups a core and with 4 (4 held by reserved threadgroup memory):

| parts | 8 a core | of peak | 4 a core | of peak |
|---|---:|---:|---:|---:|
| products, fragments in registers | 530 | 97% | 536 | 96% |
| + fragments loaded from threadgroup memory (`simdgroup_load`) | 592 | 86% | 629 | 81% |
| + a stage written each step, 2 barriers | 620 | 83% | 710 | 72% |
| + the stage's data loaded from memory | 663 | 77% | 787 | 65% |
| + 4-bit decoding, magic half | 699 | 73% | 821 | 62% |
| + 4-bit decoding, shift and convert instead | 724 | 71% | 844 | 61% |
| magic half, rows padded by 8 halfs | 686 | 75% | 795 | 64% |
| double stage, 1 barrier (fits 4 a core) | | | 830 | 62% |

- **Occupancy:** the full single-stage tile at 2, 3, 4, 5, 6 and 8 threadgroups a core runs at 46, 56, 62, 67, 70 and
  73% of peak.
- **Loads from memory:** they cost more at 4 threadgroups a core than at 8 (77 cycles against 43), because fewer
  threadgroups hide less of their latency.
- **Padding:** rows padded by 8 halfs save 2–3%.
- **Double stage:** a second stage costs threadgroup memory, so only 4 fit a core. At equal occupancy it gains nothing
  over 2 barriers.

**Products beside decoding.** One SIMD group does 16 products a step and decodes 1, 2 or 4 4-bit words into 4 B
fragments each. The products pair the same fragments in every variant.
- **The costs add:** running both, with the products independent of the decoding, costs about the products' time plus
  the decoding's. For example, at 16 SIMD groups: 69–74 + 7–27 alone, against 75–100 together. Decoding does not hide
  behind matrix products here.
- **Consuming the decoded fragments** in the same step, or a step later, costs no more.
- These are increments between kernel variants and include changes in register use and scheduling.

**Loading 8×8 half fragments** (`simdgroup_load`), cycles a load beyond a product's 4.5:

| from | cycles |
|---|---:|
| threadgroup memory, row stride 8–32 halfs | 2.3–2.4 |
| threadgroup memory, stride 64 | 3.5 |
| threadgroup memory, stride 72 (64 + 8) | 2.8 |
| threadgroup memory, stride 64, transposed | 4.2 |
| device memory in cache, stride 64 | 4.1 |
| device memory in cache, stride 64, transposed | 6.0 |

### 7. Dispatches and passes

**Dispatches** in a serial encoder, one threadgroup a core. These are the marginal costs for this workload.
- **On the GPU:** 2.2–2.4 µs a dispatch.
- **On the CPU:** encoding takes 0.17 µs in a serial encoder, and 0.37 µs in a concurrent one with a barrier each.
- **Commit to completion:** 2.7 µs a dispatch serial, and 3.3 µs concurrent with a barrier each.
- **Starting a threadgroup:** 18 ns up to 128 threads, then about 3.2 ns a SIMD group.

**Tails.** Rate against a large dispatch, for a kernel of which a core holds 4 threadgroups:

| threadgroups in a dispatch (rounds of the GPU) | 0.25 | 1 | 1 + 1 threadgroup | 2 + 1 | ≥ 3 |
|---|---:|---:|---:|---:|---:|
| serial dispatches | 0.88 | 0.98 | **0.79** | 0.89 | 0.99 |
| concurrent dispatches | 0.96 | 0.99 | 0.98 | 1.00 | 1.00 |

**Chains of dependent passes.** Each thread reads what it wrote in the last pass; µs a pass. The time includes the
passes' launch, execution, memory traffic and synchronization.

| grid, work a thread | serial | concurrent, barrier each | 2 chains, 1 barrier a pair | independent, no barrier | fused into one kernel |
|---|---:|---:|---:|---:|---:|
| 1 threadgroup a core, 16 FMAs | 3.0 | 3.0 | 1.8 | 0.26 | 0.57 |
| 1 a core, 256 | 10.9 | 11.1 | 5.4 | 1.5 | 7.4 |
| 4 a core, 16 | 3.4 | 3.5 | 2.2 | 0.5 | 0.6 |
| 16 a core, 256 | 25.5 | 26.3 | 24.9 | 20.3 | 20.3 |

- **Encoders:** small dependent passes cost about 3 µs each in a serial encoder and in a concurrent one with barriers
  alike. Only independent work between barriers (two chains: 1.8) or fusion (0.6) brings that down.
- **Large passes:** for passes that fill the GPU for tens of microseconds, the difference is a few percent.

**Two passes at once.** A pass bound by memory (256 MB read once, 1.57 ms) beside one bound by matrix products
(2.13 ms):
- **One after the other:** 3.72 ms.
- **At once, memory pass encoded first:** 2.29 ms, which is 0.62 of the sum.
- **At once, products pass encoded first:** 2.81 ms, which is 0.76 of the sum.
- **The longer pass alone** would be 0.58 of the sum. How well the passes overlap depends on which comes first.

**A diagnostic:** threadgroups of two passes in a concurrent encoder, counted by the kernels themselves. It shows that
they interleave, mostly where one pass ends and the next begins. It does not show how a core shares out.

### 8. Mixture-of-experts grids

GPU time for already grouped, padded expert jobs:
- **The experts:** 64, each of 2048 × 512 half weights (2 MB).
- **The routing:** top-8, two routings drawn with different seeds; each cell is the mean of the two.
- **A job:** a tile of rows × 64 columns over all of K, with activations read, products, and outputs written.
- **The table:** ms for the layer.

| routing | tile rows | padding | one dispatch an expert, serial | same, concurrent | one grid | persistent grid |
|---|---:|---:|---:|---:|---:|---:|
| 512 tokens, uniform | 32 | 20% | 5.6 | 3.5 | 3.5 | 3.2 |
| 512 tokens, uniform | 8 | 5% | 5.8 | 6.3 | 6.3 | 5.5 |
| 512 tokens, Zipf 1.2 | 32 | 19% | 6.5 | 3.5 | 3.5 | 3.2 |
| 64 tokens, uniform | 32 | 75% | 5.6 | 1.4 | 1.4 | 1.3 |
| 64 tokens, uniform | 8 | 26% | 2.8 | 0.91 | 0.90 | 0.88 |
| 8 tokens, uniform | 32 | 95% | 3.4 | 0.89 | 0.87 | 0.83 |
| 8 tokens, uniform | 8 | 79% | 1.9 | 0.50 | 0.49 | 0.47 |
| 1 token | 8 | 88% | 0.33 | 0.08 | 0.08 | 0.08 |

- **Serial dispatches:** one serial dispatch for each expert was 1.6–4× slower than the other forms in every routing
  but 512 tokens with 8-row tiles. There, all forms are 5.5–6.3 ms.
- **Grids:** a concurrent encoder and one grid with a job table come out within 1–3% of each other. A persistent grid
  is up to 13% faster than both.
- **Tile height:**
  - Tiles of 32 rows are best when experts get many rows.
  - With few rows an expert, tiles of 8 rows win: padding costs more than they save.
- **Not measured:** routing, building the jobs, and moving rows are left out. Gathering 4096 rows of 4 KB took 211–217 µs
  at a GPU clock of 0.4–1 GHz, and combining 8 rows a token took 56 µs.

## Using the figures

These rank what to try in a kernel or a host; they do not predict its time.
- **Matrix tiles:**
  - Count threadgroups a core first: occupancy moved the full synthetic tile from 46% to 73% of peak.
  - Each `simdgroup_load` from threadgroup memory costs about half a product.
  - Pad strides of 64 halfs.
- **Decoding:**
  - Build half bits directly (the magic-number form), packing weights to suit it. Avoid integer → float conversion.
  - Count decoding as added to the matrix products' time, not hidden by it.
- **Weight-streaming kernels:**
  - Keep several independent 16-byte loads a lane in flight.
  - Watch activation bytes as rows grow.
  - A lone memory-bound pass may run at the GPU's lowest clock.
- **Address arithmetic:** compute it in 32 bits; in 64 bits it costs 3.3–4.8× as much.
- **Host:**
  - Small dependent passes cost about 3 µs each in either encoder. Fuse what depends only thread by thread, or place
    independent passes between barriers.
  - Do not dispatch expert work one small serial grid at a time.

## Usage

```sh
make
./probe                         # every test (about 15 minutes)
./probe instructions            # matrix products, scalars, decoders, threadgroup memory, barriers, reductions
./probe memory                  # bandwidth, latency, DRAM saturation, a quantized matrix-vector product
./probe tile                    # the synthetic tile, products beside decoding, fragment loads
./probe passes                  # dispatch costs, tails, chains of passes, two passes at once
./probe experts                 # mixture-of-experts grids, gathering and combining rows
./probe memory --only latency   # one test of a mode (the names are in probe.mm)
./run.sh <machine-name>         # a full run with environment and CSV into results/<machine-name>/<UTC time>/
```

Options:
- `--reps N`: rounds a case (default 9).
- `--csv FILE`: append rows (test, case, median, unit, quartiles, clock).

`run.sh` refuses to run on battery unless `ALLOW_BATTERY=1`. It waits for a quiet GPU before each mode, but not
during one, so check the clock lines of each table.

## Method

- **Clock.**
  - IOReport's "GPU Performance States" gives the time spent in each state. The system's table (`voltage-states9`)
    gives each state's frequency.
  - The probe reads both around every run and fits cycles as well as seconds. A table's footnote gives the range of
    clocks it was measured at.
  - Cycles use this estimated clock, a time-weighted average, not a measured count of cycles.
- **Statistics.**
  - Most tests run a case at 4 lengths in random order and fit a line to each round. The figure is the median slope
    over 9 rounds, which leaves out start, end and launch.
  - Others time whole dispatches; the median of 9.
  - Quartiles go to the CSV; a `~` in a table marks quartiles more than 3% apart.
- **The compiler.**
  - Metal compiles with fast math. It merged `x + y + y` into `x + 2y` and pairs of multiply-adds with constant
    operands, so the tests chain updates through values that change every time or through non-linear steps.
  - Every thread writes a checksum of its results, unconditionally, to its own place: each dispatch that may run beside
    another has its own region.
  - The generated machine code was not inspected.
- **Residency** is held by reserving threadgroup memory. 32 KB is the most a threadgroup may have, so the probe holds
  at least two threadgroups a core.
- **Memory.**
  - Writes go only to a SIMD group's own slice.
  - Latency chains walk disjoint parts, each in its own random cycle, and continue across runs.

## Limits and open questions

- **One device so far: an M1 Pro.** Other Apple7 and Apple8 GPUs (M1, M2) probably behave alike. From Apple9 (M3) on,
  the core allocates registers dynamically, so the figures should be measured again. Results from other machines are
  welcome: `./run.sh <name>` and a pull request.
- **Cache levels** are inferred from where the figures step. Their sizes are not read from the hardware.
- **The synthetic tile and the expert jobs** stand for one shape each: 4-bit weights, half activations, 32 × 64
  tiles.
- **Not measured:**
  - a whole decode step's graph of dispatches;
  - a complete quantized tile with scales, outputs and checked numbers;
  - the crossover from matrix-vector kernels to matrix tiles;
  - a complete routed expert pass.
- **Open:**
  - why the single-round grid gives `uint4` threadgroup reads 128 bytes a cycle at 2 threadgroups and 95 at 4;
  - what in the core sets the matrix-product curve below 12 SIMD groups;
  - why the scalar matrix-vector product slows with rows.

## Sources

- [philipturner/metal-benchmarks](https://github.com/philipturner/metal-benchmarks): instruction throughput and
  latency on Apple GPUs, with which the 2-cycle multiply-add latency agrees.
- Mesa's AGX compiler, [`agx_performance.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/asahi/compiler/agx_performance.c):
  a cost model of the same cores.
- [metal-occupancy-probe](https://github.com/sady4850/metal-occupancy-probe): threadgroups a core keeps resident,
  against registers and threadgroup memory.
