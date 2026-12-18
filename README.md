# metal-cost-probe

A Metal microbenchmark for Apple GPUs. It measures what a GPU core pays for its work:
- **instructions:** matrix products, scalar operations, decoding packed weights, threadgroup memory, barriers, reductions;
- **memory:** each level's bandwidth and latency, and the loads it takes to fill DRAM's bandwidth;
- **a synthetic matrix tile:** built up part by part, to see where its time goes;
- **dispatches and passes:** their costs, tails, chains of dependent passes, overlap;
- **mixture-of-experts grids:** separate dispatches against one grid.

Figures that belong to the core are in **core cycles at the clock the GPU actually ran at**. The probe reads that clock
for every run through IOReport, which needs no privileges. The GPU lowers its clock under light load, even on AC
power, so a nominal clock would turn its slow runs into false cycle counts.

It is a companion to [metal-occupancy-probe](https://github.com/sady4850/metal-occupancy-probe), which counts how many
threadgroups a core keeps resident.

## Result: Apple M1 Pro (Apple7, 16-core GPU)

- **Setup:** macOS 27.2.1, AC power, top clock 1.296 GHz.
- **Raw data:** `results/m1-pro-16c/<time>/`. Every table, plus `results.csv` with quartiles and the clock of every figure.
- **Runs:** two full runs, 8 minutes apart, agree within 1% (median over cases) in every test. The figures here come
  from the second run.
- **Exceptions:** tests that take tens of microseconds, windows near the edge of the system cache, and runs where the
  GPU chose a lower clock itself; each is noted below.

### 1. Matrix products: keep SIMD groups a core a multiple of 4

An 8×8×8 product (`simdgroup_multiply_accumulate`) is 512 multiply-adds. A core's peak is 128 a cycle, so the best
case is **4 core cycles a product**.

Core cycles a product, by the number of SIMD groups resident on each core (half, float, float; 16 independent chains a
SIMD group). Residency is held exactly: one threadgroup a core, kept alone by reserved threadgroup memory.

| SIMD groups a core | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cycles a product | 16.7 | 8.4 | 5.6 | **4.18** | 6.6 | 5.5 | 5.4 | 4.8 | 4.5 | 4.3 | 4.2 | 4.2 |

- **Per SIMD group:** one SIMD group issues a product every ~16.7 cycles, about a quarter of the core's rate.
- **Four schedulers:** a core has four schedulers, and up to 8 SIMD groups the busiest one sets the pace. The fit is
  ⌈n/4⌉ × 16.7 / n cycles: 4 SIMD groups reach the peak, while 5 are 57% slower than 4.
- **More SIMD groups:** from about 12 a core the count matters little, 4.2–4.5 cycles.
- **Types:** half, float and mixed operands cost the same. At 16 chains and 4 SIMD groups, all four combinations take
  4.17–4.27 cycles.
- **Chains:** with 4 SIMD groups a core, one chain each gives 6.3–6.5 cycles, 4 chains 4.7–4.9 and 16 chains 4.2.
- **Placement:** a grid of exactly cores × n threadgroups of 32 takes the time of its busiest core. That is no slower
  than exact residency except at 6, 8 and 10 a core, where it is 12–16% slower. Over 8 rounds of such a grid, counts
  from 2 a core up take 4.1–4.5 cycles.

### 2. Scalar instructions

Core cycles a SIMD group for one more update `x = f(x, y)`.
- **Throughput:** 4 chains, 48 SIMD groups a core; 0.25 is one instruction a cycle on each of 4 schedulers.
- **Latency:** one chain alone, each update followed by a step that cannot be computed ahead, less that step.

| expression | throughput | latency |
|---|---:|---:|
| fp32 `fma`, add, multiply | 0.27–0.29 | 2.0 |
| fp16 `fma` | 0.29 | 2.0 |
| `half2` `fma` | 0.60 | 2.0 |
| `half4` `fma` | 1.12 | 4.5 |
| fp32 → fp16 → fp32 | 0.42 | 2.0 |
| u32 add | 0.26 | (merges, see Method) |
| u32 and, or, xor, min, select | 0.29–0.33 | 4.0, with an add |
| u32 shift by a constant | 0.35–0.74 | 5–6, with an add |
| u32 `extract_bits` | 0.83 | 5, with an add |
| u32 multiply, multiply-add | 1.08 | 3.0 |
| u32 `mulhi` | 2.0 | 7 |
| u32 → fp32 → u32 | 2.0 | 8.3 |
| u32 `x + 2048 y` | 1.04 | (merges) |
| u64 add | 1.23 | (merges) |
| u64 multiply | 4.0 | 10.4 |
| u64 `x + 2048 y` (y 32-bit) | 3.6 | (merges) |

- **Floating point:** fp32 and fp16 multiply-adds issue at one a cycle a scheduler, and their latency is 2 cycles.
- **Packed halves:** `half2` costs twice a scalar `half` and `half4` four times, so they give no extra throughput.
- **Integers:** a 32-bit multiply costs 4 adds, and converting between integer and float about 7.
- **64 bits:** a 64-bit add costs 4.7 times a 32-bit add, and a multiply 3.7 times. An address computed in 64 bits
  costs 3.4 times one in 32 bits.

### 3. Decoding packed weights

Core cycles a weight and SIMD group to decode a weight from a 32-bit word in registers (48 SIMD groups a core). Each
weight also gets one fp32 multiply-add, which costs 0.27–0.40 and is subtracted here.

| format and method | cycles a weight |
|---|---:|
| 4-bit, magic half: `(w & 0x000F000F) \| 0x64006400` as `half2`, minus 1032 | **0.65** |
| 4-bit, shift, mask, convert to float | 1.55 |
| 4-bit, `extract_bits` | 1.55 |
| 8-bit, `as_type<char4>`, convert | 1.08 |
| 8-bit, signed shifts | 1.85 |
| 2-bit, shift, mask, convert | 1.67 |
| 6-bit, 4 + 2 bits from two words | 2.32 |
| fp4 e2m1, table in threadgroup memory | 0.74 |
| fp4 e2m1, table in constant memory | 0.86 |
| fp4 e2m1, bits placed into a half, scaled | 2.38 |

Converting an integer to a float is the expensive step. The magic-half form builds the half's bits directly and
avoids it, at 2.4 times less cost.

### 4. Threadgroup memory, barriers and reductions

**Threadgroup memory.** Bytes a core and cycle. Each SIMD group works in its own 4 KB.

| access | 1 threadgroup of 128 a core | 2 | 4 |
|---|---:|---:|---:|
| read `uint`, adjacent lanes | 29 | 57 | 77 |
| read `uint2` | 51 | 99 | 117 |
| read `uint4` | 75 | 128 | 94 |
| write `uint4` | 73 | 112 | 97 |
| read `uint`, lanes 16 words apart | 21 | 33 | 29 |
| read `uint`, lanes 32 words apart | 16 | 13 | 22 |
| read `uint`, lanes 33 words apart | 30 | 59 | 80 |

- **Widths:** wider accesses move more; the most is 128 bytes a cycle, with `uint4` at 2 threadgroups a core.
- **Strides:** lanes 16 or 32 words apart conflict and lose up to 4.4×. A stride of 33 does not conflict.

**Barriers.** Core cycles a step for threadgroups of 128. A step is n dependent multiply-adds, then a barrier.
- **Cost:** a barrier adds about **31 cycles** after work, and **67** back to back.
- **Several threadgroups a core:** the barrier's cost becomes 22–75 cycles, depending on how the work overlaps.
- **An exchange:** writing, a barrier, reading another SIMD group's value and a barrier takes 159 cycles (171 for 256
  threads).

**Reductions** that the next step depends on, core cycles a step:

| reduction | 1 threadgroup a core | 4 |
|---|---:|---:|
| `simd_sum` | 68 | 97 |
| 5 `simd_shuffle_xor` and adds | 94 | 102 |
| over a threadgroup: `simd_sum`, memory, 2 barriers | 207 | 278 |
| a device atomic add | 553 | 754 |

### 5. Memory

**Bandwidth, GB/s.** 16 SIMD groups a core, 16 bytes a lane. There are two ways to read a window:
- **shared:** every core walks the whole window;
- **private:** the window is split among all SIMD groups, so a core's own footprint is a sixteenth of it.

| window | shared read | private read | private write |
|---|---:|---:|---:|
| 2–8 KB | 1140–1370 | | |
| 16 KB | 1010 | | |
| 32–64 KB | 750–760 | | |
| 128–256 KB | 670–720 | 1780–1890 | 1280 |
| 512 KB – 1 MB | 620–660 | 650–660 | 650–1270 |
| 2 MB | 581 | 378 | 508 |
| 4–16 MB | 380–530 | 360–370 | 222–224 |
| 24 MB | 363 | 283 | 223 |
| 32 MB | 291\* | 207 | 221 |
| 64 MB | 182 | 177 | 207 |
| 512 MB | | 173 | 203 |

\* 32 MB lies at the edge of the system cache, and it varies from run to run (265–291).

- **A cold pass:** reading 64–512 MB once, after reading 256 MB of another buffer, gives 171–172 GB/s; writing gives
  201–208.
- **L1:** a core's own footprint of 8–16 KB reads at about 85 bytes a core and cycle.

**Latency of a dependent load, ns** (cycles in brackets). Every load's line was last touched a whole cycle of the
window ago. One chain a core, 128 bytes apart:

| window | ≤ 16 KB | 32 KB – 1 MB | 2–8 MB | 16 MB | 32 MB | 64 MB | ≥ 256 MB |
|---|---|---|---|---|---|---|---|
| random over the window | 37 (48) | 76 (99) | 182–235 (236–304) | 210 (272) | 256 (332) | 310 (402) | 350–356 (453–461) |
| random within each 16 KB page | 37 | 76 | 182–238 | 216 | 254 | 254 | 254 (330) |

- **Levels:** latency steps at 16 KB (L1), at 1–2 MB (L2) and above 16 MB (system cache, then DRAM).
- **Pages:** walking within 16 KB pages saves ~100 ns at large windows. That is the price of a translation miss.
- **One chain on the whole GPU:** from 1 MB on, latency is 30–50% higher than with a chain on every core: 510 ns at
  large windows.

**Filling DRAM's bandwidth.** GB/s reading 512 MB once, by SIMD groups a core and independent 16-byte loads a lane:

| SIMD groups a core | 1 load in flight | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 1 | 23 | 40 | 75 | 125 |
| 2 | 46 | 79 | 132 | 183 |
| 4 | 88 | 137 | 180 | 182 |
| 16 | 87 | 138 | 172 | 175 |

- **Loads in flight:** DRAM fills at about **16 loads in flight a core**, counting SIMD groups × loads a lane: 2 × 8
  and 4 × 4 reach 180–183 GB/s, while 8 in flight stay at 125–137. With one load in flight, more SIMD groups stop
  helping at about 88 GB/s.
- **Narrow loads:** 4-byte loads reach only 84 GB/s even with 4 in flight, and 8-byte loads 124.
- **Rows in random order:** rows of 2–32 KB read in random order lose nothing (170–174 GB/s).

**A quantized matrix-vector product.** A simple scalar form: a 64 MB matrix, K = 4096, each word decoded once and used
by every row, with activations read from cache.

| weights | 1 row | 2 rows | 4 rows | 8 rows |
|---|---:|---:|---:|---:|
| 4-bit, magic half | 151 GB/s | 94 | 23 | 9 |
| 8-bit | 163 GB/s | 134 | 38 | 16 |

- **Memory-bound:** with 1–2 rows the product is held by memory.
- **Compute-bound:** from 4 rows the time grows with the rows. Each row reads its activations again, half4 at a time,
  and converts them; a kernel for 4 or more rows needs another shape.
- **The GPU's clock:** with one row and shift-convert decoding, the GPU chose 0.8 GHz on its own.

### 6. A synthetic matrix tile, part by part

The tile is built from 128 threads, which make 32 × 64 outputs. A step covers 32 of K: 128 products, so the best case
is 512 core cycles. The table gives core cycles a threadgroup step, with 8 threadgroups a core, and with 4.

| parts | 8 a core | of peak | 4 a core | of peak |
|---|---:|---:|---:|---:|
| products, fragments in registers | 531 | 96% | 535 | 96% |
| + fragments loaded from threadgroup memory (`simdgroup_load`) | 604 | 85% | 651 | 79% |
| + a stage written each step, 2 barriers | 635 | 81% | 731 | 70% |
| + the stage's data loaded from memory | 628 | 82% | 746 | 69% |
| + 4-bit decoding, magic half | 660 | 78% | 781 | 66% |
| + 4-bit decoding, shift and convert instead | 678 | 76% | 789 | 65% |
| double stage, 1 barrier (fits 4 a core) | | | 796 | 64% |
| double stage, rows padded by 8 halfs | | | 758 | 68% |

- **Occupancy decides most:** the same full tile at 1, 2, 3, 4, 5, 6 and 8 threadgroups a core runs at 36, 53, 60, 66,
  70, 74 and 78% of peak.
- **Double stage:** the second stage costs threadgroup memory, so only 4 threadgroups fit a core. At equal occupancy it
  gains nothing over 2 barriers.
- **Padding:** rows padded by 8 halfs save 5%.

**Products beside decoding.** One SIMD group does 16 products a step and decodes 1–8 4-bit words into B fragments.
Running them together hides 20–80% of the shorter part's time; the share varies by run. Decoding a step ahead is no
better than decoding in the step.

**Loading 8×8 half fragments** (`simdgroup_load`), cycles a load beyond a product's 4.6:

| from | cycles |
|---|---:|
| threadgroup memory, row stride 8–32 halfs | 2.1–2.3 |
| threadgroup memory, stride 64 | 3.5 |
| threadgroup memory, stride 72 (64 + 8) | 2.6–2.8 |
| threadgroup memory, stride 64, transposed | 4.0 |
| device memory in cache, stride 64 | 3.7 |
| device memory in cache, stride 64, transposed | 5.6 |

### 7. Dispatches and passes

**Dispatches** in a serial encoder, one threadgroup a core:
- **On the GPU:** 2.4 µs a dispatch.
- **On the CPU:** encoding takes 0.17 µs in a serial encoder, and 0.37 µs in a concurrent one with a barrier each.
- **Starting a threadgroup** on its core takes 18 ns up to 128 threads and about 3.2 ns a SIMD group beyond that.

**Tails.** A kernel of which a core holds 4 threadgroups (rate against a large dispatch):

| threadgroups in a dispatch (rounds of the GPU) | 0.25 | 1 | 1 + 1 threadgroup | 2 + 1 | ≥ 3 |
|---|---:|---:|---:|---:|---:|
| serial dispatches | 0.88 | 0.98 | **0.79** | 0.89 | 0.99 |
| concurrent dispatches | 0.96 | 0.99 | 0.98 | 1.00 | 1.00 |

**Chains of dependent passes.** Each thread reads what it wrote in the last pass; µs a pass.

| grid, work a thread | serial | concurrent, barrier each | 2 chains, 1 barrier a pair | independent, no barrier | fused into one kernel |
|---|---:|---:|---:|---:|---:|
| 1 threadgroup a core, 16 FMAs | 3.0 | 3.0 | 1.8 | 0.23 | 0.57 |
| 1 a core, 256 | 11.1 | 11.4 | 5.9 | 1.4 | 7.4 |
| 4 a core, 16 | 2.7 | 2.7 | 1.7 | 1.5 | 0.58 |
| 16 a core, 256 | 25.1 | 26.5 | 24.9 | 20.3 | 20.3 |

- **The barrier:** a dependency costs about 2.5–3 µs whichever encoder carries it. A concurrent encoder alone does not
  help.
- **What helps:**
  - independent work between barriers (two chains halve the cost);
  - fusing dependent passes into one kernel, when each thread depends only on itself.
- **Large passes:** once a pass fills the GPU for tens of microseconds, the difference is a few percent.

**Two passes at once.** A pass bound by memory (256 MB read once, 1.57 ms) runs with one bound by matrix products
(2.00 ms):
- **One after the other:** 3.61 ms.
- **At once:** 2.28 ms, which is **0.64 of the sum**. 0.56 would be the longer pass alone, so they overlap almost fully.

**A diagnostic.** In a concurrent encoder, the second pass's threadgroups start as the first's last ones run, whichever
is first. Passes interleave only at the seam.

### 8. Mixture-of-experts grids

- **The work:** 64 experts of 2048 × 512 half weights (2 MB each), with top-8 routing.
- **A job:** a tile of rows × 64 columns over all of K.
- **The table:** ms for the layer.

| routing | tile rows | padding | one dispatch an expert, serial | same, concurrent | one grid | persistent grid |
|---|---:|---:|---:|---:|---:|---:|
| 512 tokens, uniform | 32 | 17% | 5.0 | 2.5 | 2.4 | 2.4 |
| 512 tokens, uniform | 8 | 5% | 6.6 | 6.9 | 6.9 | 6.4 |
| 512 tokens, Zipf 1.2 | 32 | 19% | 5.7 | 2.6 | 2.5 | 2.5 |
| 64 tokens, uniform | 32 | 75% | 5.0 | 1.1 | 1.0 | 1.1 |
| 64 tokens, uniform | 8 | 27% | 1.8 | 1.2 | 1.2 | 1.1 |
| 8 tokens, uniform | 32 | 95% | 3.2 | 0.71 | 0.68 | 0.68 |
| 8 tokens, uniform | 8 | 80% | 1.15 | 0.55 | 0.54 | 0.50 |
| 1 token | 8 | 88% | 0.21 | 0.11 | 0.10 | 0.10 |

- **Serial dispatches:** a serial dispatch for each expert is 2–5× slower. Each small grid waits for the last and
  leaves cores idle.
- **Grids:** a concurrent encoder, one grid with a table of jobs, and a persistent grid all come within a few percent
  of each other.
- **Tile height:**
  - Tall tiles (32 rows) are best when experts get many rows.
  - With few rows a token, 8-row tiles win despite reading each weight 4× as often: padding costs more than the reads.
  - At 512 tokens, 8-row tiles are 2.7× slower, held by reading weights.
- **Moving rows:** gathering 4096 rows of 4 KB to experts and combining 8 a token run at 330–380 GB/s, whether the rows
  are in order or not.

## Using the figures

- **Matrix tiles:**
  - Keep the SIMD groups a core a multiple of 4.
  - Count threadgroups a core first: occupancy moved the full tile from 53% to 78% of peak.
  - Each `simdgroup_load` from threadgroup memory costs about half a product.
  - Pad strides of 64 halfs.
- **Decoding:**
  - Build half bits directly (the magic-number form); avoid integer → float conversion. Expect ~0.65 cycles a 4-bit
    weight.
  - Decoding beside matrix products hides only partly behind them.
- **Decode-time kernels:**
  - Keep about 16 loads in flight a core (SIMD groups × loads a lane), and use 16-byte loads.
  - Read each activation row once a word, not once a row.
- **Address arithmetic:** compute it in 32 bits. In 64 bits it costs 3.4–4.7× as much.
- **Host:**
  - A dependent pass costs ~3 µs of barrier regardless of encoder. Fuse what depends only thread by thread, or place
    independent passes between barriers.
  - Never dispatch expert work one small serial grid at a time.

## Usage

```sh
make
./probe                         # every test (about 7 minutes)
./probe instructions            # matrix products, scalars, decoders, threadgroup memory, barriers, reductions
./probe memory                  # bandwidth, latency, DRAM saturation, a quantized matrix-vector product
./probe tile                    # the synthetic tile, products beside decoding, fragment loads
./probe passes                  # dispatch costs, tails, chains of passes, two passes at once
./probe experts                 # mixture-of-experts grids, gathering and combining rows
./probe memory --only latency   # one test of a mode (see probe.mm for the names)
./run.sh <machine-name>         # a full run with environment and CSV into results/<machine-name>/<time>/
```

Options:
- `--reps N`: rounds a case (default 9).
- `--csv FILE`: append rows (test, case, median, unit, quartiles, clock).

`run.sh` refuses to run on battery unless `ALLOW_BATTERY=1`, and waits for a quiet GPU before each mode.

## Method

- **Clock.**
  - IOReport's "GPU Performance States" gives the time spent in each state. The system's table (`voltage-states9`)
    gives each state's frequency.
  - The probe reads both around every run and fits cycles as well as seconds.
  - A table's footnote gives the range of clocks its figures were measured at.
  - Heavy tests run at the top state. Light ones (one SIMD group, a memory-bound pass alone) can run at 0.5–1 GHz.
- **Statistics.**
  - A case runs at 4 lengths in random order, and a line is fitted to each round of them.
  - The figure is the median slope over 9 rounds, which leaves out start, end and launch.
  - Quartiles go to the CSV; a `~` in a table marks quartiles more than 3% apart.
- **The compiler.**
  - Metal compiles with fast math, which merged `x + y + y` into `x + 2y`, and pairs of multiply-adds with constant
    operands into one.
  - The tests therefore chain updates through values that change every time, or through steps that are not linear.
  - Every thread writes a checksum of its results unconditionally.
  - Scalar costs are slopes over 8–32 updates a step, so a merge would show as a broken line; the table marks those.
  - An add followed by the latency chain's own add merges with it, so integer add latency is not measured.
- **Residency** of SIMD groups is held by reserving threadgroup memory: 40 KB holds a core to one threadgroup.
- **Memory.**
  - Writes go only to a SIMD group's own slice.
  - Latency chains continue across runs, from where the last run stopped. A line is therefore touched again only after
    a whole cycle of the window, and the chains walk separate parts of one cycle.

## Limits and open questions

- **One device so far: an M1 Pro.** Other Apple7 and Apple8 GPUs (M1, M2) probably behave alike. From Apple9 (M3) on,
  the core allocates registers dynamically and the figures should be measured again. Results from other machines are
  welcome: `./run.sh <name>` and a pull request.
- **Cache levels** are inferred from where the figures step. Their sizes are not read from the hardware.
- **The synthetic tile** stands for one tile shape: 128 threads, 32 × 64, 4-bit weights. Other shapes and formats are
  for the user to build from its parts.
- **Not explained:**
  - why products beside decoding hide a share that varies from 20 to 80%;
  - why `uint4` threadgroup reads fall from 128 to 94 bytes a cycle at 4 threadgroups a core.

## Sources

- [philipturner/metal-benchmarks](https://github.com/philipturner/metal-benchmarks): instruction throughput and
  latency on Apple GPUs, with which the 2-cycle multiply-add latency agrees.
- Mesa's AGX compiler, [`agx_performance.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/asahi/compiler/agx_performance.c):
  a cost model of the same cores.
- [metal-occupancy-probe](https://github.com/sady4850/metal-occupancy-probe): threadgroups a core keeps resident,
  against registers and threadgroup memory.
