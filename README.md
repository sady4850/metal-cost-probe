# metal-cost-probe

A Metal microbenchmark for Apple GPUs. It measures what a GPU core pays for its work:
- **instructions:** matrix products, scalar operations, decoding packed weights, threadgroup memory, barriers and
  reductions;
- **memory:** each level's bandwidth and latency, the loads it takes to fill DRAM's bandwidth, and a quantized
  matrix-vector product;
- **a synthetic matrix tile:** built up part by part, plus products beside decoding and fragment loads;
- **dispatches and passes:** their costs, tails, chains of dependent passes, and two passes at once;
- **mixture-of-experts grids:** the same expert work dispatched in several ways.

Figures that belong to a core are given in **core cycles at the clock the GPU ran at**. The probe estimates that clock
around every run through IOReport, which needs no privileges. The GPU lowers its clock under light load, even on AC
power, so a nominal clock would turn slow runs into false cycle counts.

Each figure belongs to the kernel and geometry it was measured with, and the tables name them. Read a figure as the
cost of that case, not as a general rule.

It is a companion to [metal-occupancy-probe](https://github.com/sady4850/metal-occupancy-probe), which counts how many
threadgroups a core keeps resident.

## Result: Apple M1 Pro (Apple7, 16-core GPU)

**Setup:** macOS 27.2.1, AC power, top clock 1.296 GHz.

**Runs.** Five full runs were made on one commit, `results/m1-pro-16c/2026-12-18T0924Z` … `T1003Z`.
- **Figures:** every figure below is the **median of the five runs' medians**.
- **The summary:** `tools/summary.py` writes them to `results/m1-pro-16c/summary.csv`, with each case's lowest and
  highest run and these flags:
  - `spread`: the runs differ by more than 5%;
  - `loose`: in most runs the quartiles lie more than 3% apart;
  - `clock`: some run fell below 1.2 GHz;
  - `bound`: faster than a physical limit.
- **Disturbed runs:** other GPU work disturbed some modes of some runs (a clock check after them read 85–92% of the
  matrix rate instead of 97–98%). The median keeps those runs from moving the figures.
- **Clock-dependent cases:** where the GPU chose a low clock itself, the figure depends on that choice. Those cases are
  flagged and given as ranges.
- **Earlier directories** come from earlier versions of the probe.

### 1. Matrix products

An 8×8×8 product (`simdgroup_multiply_accumulate`) is 512 multiply-adds. A core's peak is 128 a cycle, so the best
case is **4 core cycles a product**.

The table gives core cycles a product for half, float and float operands, with 16 independent chains a SIMD group.
There are two ways to set the SIMD groups on a core:
- **resident:** exactly n a core, as two threadgroups each held by 32 KB of threadgroup memory, over many rounds of the
  grid (even n only);
- **one round:** a grid of exactly cores × n threadgroups of 32. Its time is the busiest core's, wherever the GPU
  places the threadgroups.

| SIMD groups a core | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resident | | 9.4 | | 4.70 | | 4.37 | 4.31 | 4.15 | 4.08 | 4.09 | 4.07 | 4.07 |
| one round | 16.7 | 8.4 | 5.6 | 4.18 | 6.6 | 6.3 | 5.3 | 5.6 | 4.4 | 4.4 | 4.3 | 4.2 |

- **The peak:** from about 12 resident SIMD groups a core, products take 4.07–4.09 cycles, about 98% of peak.
- **One SIMD group** issues a product about every 16.7 cycles.
- **One round of the grid:** the count matters a great deal. 4 a core reach 4.18, while 5, 6 and 8 a core are 57%,
  51% and 26% slower than 4.
  - Four schedulers a core are a plausible part of the reason, but the data do not single out a model.
- **Operand types:** at 16 resident SIMD groups and 16 chains, half, float and mixed operands take 4.08–4.17 cycles.
  - One cell differs in every run. At 8 resident and 4 chains, (half, half, float) takes 7.76 cycles; the other
    combinations take 4.39–4.58.
- **Chains:** at 4 resident SIMD groups, 1 chain takes 6.3–7.3 cycles, and 16 chains 4.7–4.8.

### 2. Scalar instructions

Core cycles a SIMD group for one more update `x = f(x, y)`, the slope over the updates in a step.
- **Throughput:** 4 chains, 48 SIMD groups a core. 0.25 would be one instruction a cycle on each of 4 schedulers.
- **Latency:** one chain alone. Each update is followed by a non-linear step that nothing can be computed ahead of, and
  that step's own latency is subtracted.
- **'with an add':** where the expression carries an add, the throughput column subtracts the add's 0.27, and the
  latency column does not.

| expression | throughput | latency |
|---|---:|---:|
| fp32 `fma`, add, multiply | 0.28–0.29 | 2.0 |
| fp16 `fma` | 0.30 | 2.0 |
| `half2` `fma` | 0.55 | 2.0 |
| `half4` `fma` | 1.10 | 4.5 |
| fp32 → fp16 → fp32 | 0.43 | 2.0 |
| u32 add | 0.27 | not measured\* |
| u32 and, or, xor, min, select | 0.27–0.32 | 4.0–4.3, with an add |
| u32 shift by a constant | 0.33–0.80 | 5.0–6.3, with an add |
| u32 `extract_bits` | 0.80 | 5, with an add |
| u32 multiply, multiply-add | 1.10–1.13 | 3.0 |
| u32 `mulhi` | 2.0 | 7, with an add |
| u32 → fp32 → u32 (a round trip) | 2.0 | 8.3, with an add |
| u32 `x + 2048 y` | 1.13 | not measured\* |
| u64 add | 1.22 | not measured\* |
| u64 multiply | 4.0 | 10.4 |
| u64 `x + 2048 y` (y 32-bit) | 3.6 | not measured\* |

\* An add merges into the chain step's own add, so this method cannot see its latency.

- **Floating point:** fp32 and fp16 multiply-adds issue at about one a cycle a scheduler, with a latency of 2 cycles.
- **Packed halves:** `half2` costs about twice a scalar `half`, and `half4` four times.
- **Integers:**
  - a 32-bit multiply costs about 4 adds;
  - an integer → float → integer round trip costs about 7.
- **64 bits:**
  - a 64-bit add costs about 4.5 times a 32-bit add, and a multiply 3.7 times;
  - an address computed in 64 bits costs 3.2 times one in 32 bits.
- **Not finite:** the fp32 add chain and the fp16 round trip grow to infinity during a run. The rates are those of this
  data, which fast math does not guarantee.

### 3. Decoding packed weights

Core cycles a weight and SIMD group to decode weights from a 32-bit word in registers, at 48 SIMD groups a core. Each
weight also gets one fp32 multiply-add, which costs 0.27–0.40 and is subtracted here.

| format and method | cycles a weight |
|---|---:|
| 4-bit, magic half: `(w & 0x000F000F) \| 0x64006400` as `half2`, minus 1032 | **0.65** |
| 4-bit, shift, mask, convert to float | 1.55 |
| 4-bit, `extract_bits` | 1.55 |
| 8-bit, `as_type<char4>`, convert | 1.09 |
| 8-bit, signed shifts | 1.85 |
| 2-bit, shift, mask, convert | 1.67 |
| 6-bit, 4 + 2 bits from two words | 2.32 |
| fp4 e2m1, table in threadgroup or constant memory | 0.86–0.87 |
| fp4 e2m1, bits placed into a half, scaled | 2.38 |

- **The ranking holds in every run:** magic half 0.65 against 1.55 for shift and convert.
- **The likely reason:** the forms that convert an integer to a float cost the most, and the magic-half form builds
  the half's bits instead. This test compares whole decoders, so it does not isolate the conversion.
- **Nibble order:** the magic-half form yields a word's nibbles in the order 0, 4, 1, 5, 2, 6, 3, 7. The weights must be
  packed to suit it, or the order fixed elsewhere.

### 4. Threadgroup memory, barriers and reductions

**Threadgroup memory.** Bytes a core and cycle. Each SIMD group works in its own 4 KB. The grids are exactly cores × n
threadgroups of 128:

| access | 1 threadgroup a core | 2 | 4 |
|---|---:|---:|---:|
| read `uint`, adjacent lanes | 29 | 57 | 77 |
| read `uint2` | 50 | 98 | 117 |
| read `uint4` | 75 | 128 | 94 |
| write `uint4` | 73 | 112 | 96 |
| read `uint`, lanes 16 words apart | 21 | 34 | 29 |
| read `uint`, lanes 32 words apart | 16 | 16 | 22 |
| read `uint`, lanes 33 words apart | 29 | 58 | 78 |

- **Strides:** lanes 16 or 32 words apart read up to 3.6× slower. A stride of 33 reads as fast as adjacent lanes.
- **Residency held:** with 2, 3 or 4 threadgroups held a core over many rounds, `uint4` reads give 105–116 bytes a
  cycle. That holds whether SIMD groups start in step or staggered, and with slices of 2 or 4 KB.
- **Not explained:** the 128 at 2 and the 94 at 4 above belong to the single-round grid, with the same access sequence.
  The depth of the grid matters; this test cannot say how.

**Barriers.** Core cycles a step for threadgroups of 128. A step is n dependent multiply-adds, then a barrier.
- **Cost:** with one threadgroup a core, a barrier adds **31 cycles** after any amount of work, and takes **67** back
  to back.
- **Several threadgroups a core:** the added cost becomes 22–75 cycles, depending on how the work overlaps.
- **An exchange:** writing, a barrier, reading another SIMD group's value, and a barrier take 159–163 cycles up to 128
  threads, and 171–184 for 256.

**Reductions** that the next step depends on, core cycles a step:

| reduction | 1 threadgroup of 128 a core | 4 |
|---|---:|---:|
| `simd_sum` | 70 | 105 |
| 5 `simd_shuffle_xor` and adds | 94 | 136 |
| over a threadgroup: `simd_sum`, memory, 2 barriers | 207 | 267 |
| a device atomic add | 583 | 760 |

### 5. Memory

**Bandwidth, GB/s.** 16 SIMD groups a core, 16 bytes a lane. A window is read in one of two ways:
- **shared:** every core walks the whole window;
- **private:** the window is split among all SIMD groups, so a core's own part is a sixteenth of it.

| window | shared read | private read | private write |
|---|---:|---:|---:|
| 256 KB | 670 | 1881 | 1277 |
| 512 KB | 656 | 662 | 1267 |
| 1 MB | 619 | 652 | 655 |
| 2 MB | 583 | 378 | 484 |
| 4 MB | 530 | 371 | 223 |
| 8 MB | 440 | 363 | 221 |
| 16 MB | 389 | 358 | 224 |
| 24 MB | 349 | 241 | 222 |
| 32 MB | 262 | 198 | 219 |
| 64 MB | 182 | 176 | 215 |
| 512 MB | | 172 | 203 |

- **A cold pass:** reading 64–512 MB once, timed alone after reading 256 MB of another buffer, gives 169–173 GB/s.
  Writing gives 201–207.
- **L1:** a core's own part of 16 KB reads at about 91 bytes a core and cycle.
- **Writes:** above 200 GB/s is the rate the stores were accepted at. Caches can absorb a part of them.
- **Clock-dependent:** shared windows of 2–128 KB ran at 340–1750 GB/s, depending on the clock the GPU chose. The
  GPU often lowers its clock for these short passes.

**Latency of a dependent load, ns** (cycles in brackets), 128 bytes between loads. Each chain walks its own part of
the window in a random cycle, and continues from run to run, so a line comes back only after a whole cycle of its
part.

| total window | ≤ 16 KB | 32–256 KB | 512 KB – 2 MB | 4–8 MB | 16 MB | 32 MB | 64 MB | 128 MB | 512 MB |
|---|---|---|---|---|---|---|---|---|---|
| one chain on the GPU | 37 (48) | 70 | 97–263 | 265–337 | 346 | 350 | 443 | 491 | 504 (650) |
| one chain a core (part = window / 16) | 37 | 37 | 76 | 182–184 | 219 | 256 | 259 | 310 | 350 (454) |
| the same, random only within 16 KB pages | 37 | 37 | 76 | 182–184 | 216 | 252 | 255 | 254 | 254 (329) |

- **L1:** about 16 KB a core, 37 ns.
- **The second level:** one chain alone sees 70 ns only up to 256 KB, while one chain a core keeps 76 ns up to 2 MB in
  all.
  - A plausible reading is a second level divided among groups of cores. This test does not prove it.
- **Large windows:** one chain alone is 44–71% slower than one chain a core at 64–512 MB.
  - The two cases differ in each chain's footprint and in the number of loads in flight, not only in the clock.
- **Pages:** at 128–512 MB, walking pages in order saves 56–96 ns a load. That changes both the translation misses and
  the locality.
- **Load spacing:** with 64 bytes between loads, the steps come at half the window: 76 ns already at 256 KB, 183 ns at
  2 MB. That is twice the lines in the same window. Two loads 64 bytes apart do not seem to share a line's cost.

**Filling DRAM's bandwidth.** GB/s reading 512 MB once, by SIMD groups a core and independent 16-byte loads a lane in
the source:

| SIMD groups a core | 1 load in flight | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 1 | 23 | 40 | 74 | 123 |
| 2 | 46 | 79 | 131 | 177 |
| 4 | 87 | 136 | 175 | 177 |
| 8 | 87 | 159 | 172 | 173 |
| 16 | 86 | 139 | 170 | 173 |

- **What fills it:** 4 or more SIMD groups a core with 4 independent loads a lane reach 170–175 GB/s, and so do 2 with
  8. Equal products of the two are not equal: 16 SIMD groups with 1 load reach 86.
- **What this measures:** these are loads that are independent in the source. How many the hardware keeps in flight
  is not measured.
- **Narrow loads:** 4-byte loads reach 84 GB/s with 4 in flight, and 8-byte loads 118.
- **Random order:** rows of 2–32 KB read in random order give 167–172 GB/s.

**A quantized matrix-vector product.** A simple scalar kernel:
- **The data:** K = 4096, a 64 MB matrix read once, half scales a block of 32, activations read from cache.
- **The work:** each word is decoded once and used for every row.
- **The check:** outputs are checked against the CPU on 4 columns.
- **'shared rows':** every row reads the same 8 KB of activations, each at its own offset, so rows add arithmetic and
  loads but no activation bytes.
- **Order:** the two variants are timed in the same rounds, in random order.

| weights | rows | µs | useful GB/s | shared rows, µs | thread limit |
|---|---:|---:|---:|---:|---:|
| 4-bit, magic half | 2 | 806 | 94 | 775 | 896 |
| 4-bit, magic half | 4 | 3237 | 23 | 1551 | 576 |
| 4-bit, magic half | 8 | 8671 | 8.7 | 3312 | 448 |
| 4-bit, magic half | 16 | 19269 | 3.9 | 6751 | 448 |
| 8-bit | 2 | 540 | 132 | 542 | 896 |
| 8-bit | 4 | 1895 | 38 | 1003 | 576 |
| 8-bit | 16 | 10311 | 6.9 | 4095 | 448 |

- **One row** is not in the table: the GPU often ran it at a low clock, so it gave 64–151 GB/s (4-bit) and 81–141
  (8-bit) from run to run.
- **Rows:** from 4 rows on, time grows with the rows. With shared activations, about a third of that growth remains.
  - Activation bytes (16 KB at 2 rows, 32 KB at 4) and register pressure (the thread limit falls to 448) are candidates.
  - The cause is not settled, and this kernel is not a shape to copy for 4 or more rows.

### 6. A synthetic matrix tile, part by part

The tile:
- **Threads and outputs:** 128 threads make 32 × 64 outputs.
- **A step:** 32 of K, which is 128 products, so the best case is 512 core cycles.
- **Weights:** 4-bit, 16 MB in all, of which each threadgroup walks its own part.

These are steady-state rates of a synthetic staged tile on reused data. The tile has no block scales and no output, and
its numbers are not checked.

Core cycles a threadgroup step, with 8 threadgroups a core and with 4 (4 held by reserved threadgroup memory):

| parts | 8 a core | of peak | 4 a core | of peak |
|---|---:|---:|---:|---:|
| products, fragments in registers | 530 | 97% | 536 | 96% |
| + fragments loaded from threadgroup memory (`simdgroup_load`) | 592 | 86% | 629 | 81% |
| + a stage written each step, 2 barriers | 627 | 82% | 720 | 71% |
| + the stage's data loaded from memory | 663 | 77% | 787 | 65% |
| + 4-bit decoding, magic half | 699 | 73% | 821 | 62% |
| + 4-bit decoding, shift and convert instead | 725 | 71% | 844 | 61% |
| magic half, rows padded by 8 halfs | 686 | 75% | 795 | 64% |
| double stage, 1 barrier (fits 4 a core) | | | 830 | 62% |

- **Occupancy:** the full single-stage tile at 2, 3, 4, 5, 6 and 8 threadgroups a core runs at 46, 56, 62, 67, 70 and
  73% of peak.
  - The grid and the reuse of data change with occupancy too, so the curve is not occupancy's effect alone.
- **Loads from memory:** they cost 67 cycles at 4 threadgroups a core and 36 at 8.
- **Padding:** rows padded by 8 halfs save 2–3%.
- **Double stage:** a second stage costs threadgroup memory, so only 4 threadgroups fit a core. At that occupancy it
  is 1% slower than one stage with 2 barriers.

**Products beside decoding.** One SIMD group does 16 products a step and decodes 1, 2 or 4 4-bit words into 4 B
fragments each. The products pair the same fragments in every variant. The five variants of a row are timed in the
same rounds, in random order. Core cycles a SIMD group step, at 16 SIMD groups a core:

| words decoded a step | products alone | decoding alone | both, independent | products use the decoded fragments | ... decoded a step before |
|---|---:|---:|---:|---:|---:|
| 1 | 68.5 | 7.0 | 74.8 | 74.7 | 73.2 |
| 2 | 69.2 | 14.2 | 82.9 | 79.2 | 78.7 |
| 4 | 74.3 | 27.0 | 100.0 | 87.6 | 91.5 |

- **At 16 SIMD groups a core:** independent decoding adds about its own cost to the products.
- **At 8 SIMD groups and one word,** it hid almost entirely: 78.9 against 78.7 for the products alone.
- **No general rule:** the interaction depends on residency and on the kernel.
- **Consuming the decoded fragments** cost less than the independent variant. That variant also adds the decoded values
  into a checksum, so part of the difference is that extra work.

**Loading 8×8 half fragments** (`simdgroup_load`): cycles a load beyond a product, which takes 4.45–4.56 cycles alone.

| from | cycles |
|---|---:|
| threadgroup memory, row stride 8–32 halfs | 2.3–2.5 |
| threadgroup memory, stride 64 | 3.5 |
| threadgroup memory, stride 72 (64 + 8) | 2.8 |
| threadgroup memory, stride 64, transposed | 4.3 |
| device memory in cache, stride 64 | 4.2 |
| device memory in cache, stride 64, transposed | 6.0 |

### 7. Dispatches and passes

**Dispatches** in a serial encoder, one threadgroup a core. These are marginal costs for this workload.
- **On the GPU:** 2.4 µs a dispatch of a kernel that reads and writes, and 1.7 µs of an empty one (clock-dependent).
- **On the CPU:** encoding takes 0.17 µs in a serial encoder, and 0.37 µs in a concurrent one with a barrier each.
- **Commit to completion:** 2.65 µs a dispatch serial, and 3.24 µs concurrent with a barrier each.
- **Starting a threadgroup:** 18 ns up to 128 threads, then about 3.2 ns a SIMD group.

**Tails.** Rate against a large dispatch, for a kernel of which a core holds 4 threadgroups. The serial and concurrent
forms are timed in the same rounds.

| threadgroups in a dispatch (rounds of the GPU) | 0.25 | 1 | 1 + 1 threadgroup | 2 + 1 | ≥ 3 |
|---|---:|---:|---:|---:|---:|
| serial dispatches | 0.88 | 0.98 | **0.79** | 0.89 | 0.99–1.00 |
| concurrent dispatches | 0.96 | 0.99 | 0.98 | 1.00 | 1.00 |

**Chains of dependent passes.** Each thread reads what it wrote in the last pass. The six forms are timed in the same
rounds, in random order; the table gives µs a pass. A pass's time includes its launch, execution, memory traffic and
synchronization.

| grid, work a thread | serial | concurrent, barrier each | 2 chains, 1 barrier a pair | independent, no barrier | fused into one kernel |
|---|---:|---:|---:|---:|---:|
| 1 threadgroup a core, 16 FMAs | 2.8 | 2.9 | 1.8 | 0.26 | 0.56 |
| 1 a core, 256 | 10.8 | 11.0 | 5.8 | 1.5 | 7.4 |
| 4 a core, 16 | 3.3 | 3.4 | 2.2 | 0.5 | 0.6 |
| 16 a core, 256 | 25.4 | 26.2 | 24.8 | 20.3 | 20.3 |

- **Small dependent passes:** they cost about 3 µs each, alike in a serial encoder and in a concurrent one with
  barriers.
- **What brings that down:** independent work between barriers (two chains) and fusion, when each thread depends only
  on itself.
- **Large passes:** for passes that fill the GPU, fusion saved 20% here (25.4 → 20.3). Serial against concurrent with
  barriers differed by 3%.

**Two passes at once.** A pass bound by memory (256 MB read once, 1.60 ms) runs beside one bound by matrix products
(2.05 ms). The five cases are timed in the same rounds, in random order.
- **One after the other:** 3.62 ms.
- **At once, memory pass encoded first:** 2.28 ms, which is 0.62 of the sum.
- **At once, products pass encoded first:** 2.85 ms, which is 0.78 of the sum.
- **The longer pass alone** would be 0.56 of the sum. How well the passes overlap depends on which comes first.

**A diagnostic:** threadgroups of two passes in a concurrent encoder, counted by the kernels at their start. It shows
whether the passes interleave, not how a core shares out among them.

### 8. Mixture-of-experts grids

GPU time for expert jobs that are already grouped and padded:
- **The experts:** 64, each of 2048 × 512 half weights (2 MB).
- **The routing:** top-8, with two routings drawn from different seeds; a cell is the mean of the two.
- **A job:** a tile of rows × 64 columns over all of K, with activations read, products, and outputs written.
- **The table:** ms for the layer.

| routing | tile rows | padding (seeds 0 / 1) | one dispatch an expert, serial | same, concurrent | one grid | persistent grid |
|---|---:|---:|---:|---:|---:|---:|
| 512 tokens, uniform | 32 | 20 / 17% | 5.56 | 3.46 | 3.47 | 3.21 |
| 512 tokens, uniform | 8 | 5 / 5% | 5.82 | 6.29 | 6.29 | 5.45 |
| 512 tokens, Zipf 1.2 | 32 | 19 / 19% | 6.44 | 3.48 | 3.48 | 3.22 |
| 64 tokens, uniform | 32 | 75 / 75% | 5.52 | 1.40 | 1.40 | 1.31 |
| 64 tokens, uniform | 8 | 26 / 32% | 2.83 | 0.91 | 0.91 | 0.86 |
| 8 tokens, uniform | 32 | 95 / 95% | 3.41 | 0.89 | 0.88 | 0.82 |
| 8 tokens, uniform | 8 | 79 / 80% | 1.77 | 0.48 | 0.47 | 0.47 |
| 1 token | 8 | 88 / 88% | 0.33 | 0.084 | 0.073 | 0.074 |

- **Serial dispatches:** one serial dispatch an expert was 1.6–4.5× slower than one grid in every case but 512 tokens
  with 8-row tiles. There, all forms came within 14% of one grid, and with uniform routing serial dispatches were 7%
  faster than one grid.
- **Concurrent dispatches** came within 1% of one grid at 64 and 512 tokens, and were up to 15% slower at 1–8 tokens.
- **A persistent grid** was up to 14% faster than one grid, most with 8-row tiles at 512 tokens.
- **Tile height:**
  - Tiles of 32 rows are best when experts get many rows.
  - With few rows an expert, tiles of 8 rows win: padding costs more than they save.
- **Not measured:** routing, building the jobs, and moving rows.
  - Gathering 4096 rows of 4 KB took 90–217 µs, depending on the clock the GPU chose.
  - Combining 8 rows a token took 55–162 µs.
  - These rows are not the expert kernel's outputs, so these times do not add to the table.

## Using the figures

These rank what to try in a kernel or a host. They do not predict its time.
- **Matrix tiles:**
  - Measure the real kernel's threadgroups a core and its rate first: occupancy moved the synthetic tile from 46% to
    73% of peak.
  - A `simdgroup_load` from threadgroup memory cost about half a product at good strides.
  - Try padding strides of 64 halfs, and check what the padding costs in occupancy.
- **Decoding:**
  - Build half bits directly (the magic-number form), with weights packed to suit it.
  - Do not count on decoding hiding behind matrix products; measure the real kernel.
- **Weight-streaming kernels:**
  - Keep several independent 16-byte loads a lane, and sweep SIMD groups and unrolling together.
  - Watch activation bytes and registers as rows grow.
  - A lone pass may run at a low clock.
- **Address arithmetic:** compute it in 32 bits where the range allows; in 64 bits it cost 3.2–4.5× as much here.
- **Host:**
  - Small dependent passes cost about 3 µs each in either encoder. Fuse what depends only thread by thread, or place
    independent passes between barriers, then measure the real graph of dispatches.
  - Do not dispatch sparse expert work one small serial grid at a time.

## Usage

```sh
make
./probe                         # every test (5-15 minutes)
./probe instructions            # matrix products, scalars, decoders, threadgroup memory, barriers, reductions
./probe memory                  # bandwidth, latency, DRAM saturation, a quantized matrix-vector product
./probe tile                    # the synthetic tile, products beside decoding, fragment loads
./probe passes                  # dispatch costs, tails, chains of passes, two passes at once
./probe experts                 # mixture-of-experts grids, gathering and combining rows
./probe memory --only latency   # one test of a mode (the names are in probe.mm)
./run.sh <machine-name>         # a full run with environment and CSV into results/<machine-name>/<UTC time>/
tools/summary.py results/<machine-name>   # medians over the runs of the latest commit, with flags
```

Options:
- `--reps N`: rounds a case (default 9).
- `--csv FILE`: append rows (test, case, median, unit, quartiles, clock). Point estimates leave the quartiles empty.

`run.sh` refuses to run on battery unless `ALLOW_BATTERY=1`. It waits for a quiet GPU before each mode, but not
during one. Make several runs and use the summary.

## Method

- **Clock.**
  - IOReport's "GPU Performance States" gives the time spent in each state. The system's table (`voltage-states9`)
    gives each state's frequency.
  - The probe reads both around every run and fits cycles as well as seconds. A table's footnote gives the range of
    clocks.
  - Cycles use this estimate, a time-weighted average of states, not a count of cycles.
- **Statistics.**
  - Most tests run a case at 4 lengths in random order and fit a line to each round. A figure is the median slope over
    9 rounds, which leaves out start, end and launch.
  - Others time whole dispatches, and give the median of 9.
  - Cases that are compared with each other are timed in the same rounds, in random order.
  - Quartiles go to the CSV, and a `~` in a table marks quartiles more than 3% apart.
- **The compiler.**
  - Metal compiles with fast math. It merged `x + y + y` into `x + 2y` and pairs of multiply-adds with constant
    operands, so the tests chain updates through values that change every time, or through non-linear steps.
  - Kernels whose results are not otherwise written leave a checksum. Each dispatch that may run beside another writes
    its own region.
  - The generated machine code was not inspected.
- **Residency** is held by reserving threadgroup memory. 32 KB is the most a threadgroup may have, so the probe holds
  two or more threadgroups a core.
- **Memory.**
  - Writes go only to a SIMD group's own slice.
  - Latency chains walk disjoint parts, each in its own random cycle, and continue across runs.

## Limits and open questions

- **One device so far: an M1 Pro.** Other Apple7 and Apple8 GPUs (M1, M2) probably behave alike. From Apple9 (M3) on,
  the core allocates registers dynamically, so the figures should be measured again. Results from other machines are
  welcome: several runs of `./run.sh <name>` and a pull request.
- **Cache levels** are inferred from where the figures step. Their sizes are not read from the hardware.
- **The synthetic tile and the expert jobs** stand for one shape each: 4-bit or half weights, half activations, tiles
  of 32 × 64 or of 8 or 32 rows.
- **Not measured:**
  - a whole decode step's graph of dispatches;
  - a complete quantized tile with scales, outputs and checked numbers;
  - the crossover from matrix-vector kernels to matrix tiles;
  - a complete routed expert pass.
- **Open:**
  - why the depth of the grid changes `uint4` threadgroup reads at 4 threadgroups a core;
  - what in the core sets the matrix-product curves below 12 SIMD groups;
  - why (half, half, float) products are slow at 8 SIMD groups and 4 chains;
  - why the scalar matrix-vector product slows with rows;
  - why one latency chain alone is slower than one a core.

## Sources

- [philipturner/metal-benchmarks](https://github.com/philipturner/metal-benchmarks): instruction throughput and
  latency on Apple GPUs. Its 2-cycle multiply-add latency agrees with these runs.
- Mesa's AGX compiler, [`agx_performance.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/asahi/compiler/agx_performance.c):
  a cost model of the same cores.
- [metal-occupancy-probe](https://github.com/sady4850/metal-occupancy-probe): threadgroups a core keeps resident,
  against registers and threadgroup memory.
