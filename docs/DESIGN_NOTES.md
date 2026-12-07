# Design notes and interview walkthrough

## Why weight-stationary?

It is what the first TPU did, and it suits inference: a weight tile is loaded
once and every row of activations streams past it. Each PE keeps one int8
weight, multiplies the activation arriving from the left, adds the partial
sum arriving from above and passes both on. Nothing is broadcast, so the
critical path is one 8x8 multiply plus one 32-bit add, whatever the array size.

## The timing that has to be right

For a vector entering at cycle n, lane r reaches PE(r, c) at n + r + c (skew
delays row r by r cycles; each column adds one register). The partial sum
for column c leaves the bottom at n + DIM + c, and the deskew delays column c
by DIM - 1 - c, so every lane of the result appears at n + 2*DIM - 1. The
valid/tag pipeline is exactly L = 2*DIM - 1 stages so the accumulator knows
which row a result belongs to. Three of the seeded bugs (skew, deskew, valid
one cycle early) break exactly this, and all three are caught.

Weights must not change while a vector is still in the array. The controller
waits L cycles after the last vector (DRAIN) before loading the next tile, and
an RTL assertion checks that the array is empty whenever weights load. A
drain one cycle short is caught by that assertion before the data goes wrong.

## Cycle model

Per (N-tile, K-tile): DIM cycles to load weights + M cycles to stream + 2*DIM - 1
to drain. The testbench asserts that the compute counter equals
`N/DIM * K/DIM * (3*DIM - 1 + M)` on every job. The model also explains the
utilization: with DIM = 8 and M = 64 the array does useful work 64/87 = 74 %
of compute cycles. Getting closer to 100 % needs double-buffered weights
(load the next tile while the current one streams) and a larger M; that is
the first improvement I would make.

## The DMA engines

* **One beat = one vector.** The bus is DIM bytes wide, so an A-buffer word is
  exactly what row r of the array needs, and a B-buffer word is one weight row.
* **4 KB rule.** AXI bursts may not cross a 4 KB boundary. Reads split rows
  where they would; for writes the controller requires C and LDC to be
  aligned to the row chunk (32 B for int32 at DIM = 8), which makes crossing
  impossible. The SVA checks both directions, and the random jobs place A so
  that its rows cross 4 KB.
* **Outstanding reads.** The read DMA keeps up to MAX_OUT_RD bursts in flight
  with a descriptor FIFO; data returns in order (single ID), so the FIFO head
  says where each beat goes. The measured bandwidth follows Little's law: a
  burst of b beats with n in flight takes max(b, (latency + 1 + b) / n)
  cycles, plus the first burst's exposed latency. The perf test checks the
  RTL against that model within 3 % for 18 shape/latency points and three
  values of n.
* **Errors.** A master cannot abandon a burst, so on SLVERR the read DMA
  still drains everything it asked for, then reports; the controller skips
  compute and writes nothing. A write error is reported after the tile's
  remaining rows are written.
* **Reset.** AXI requires VALID low while ARESETn is low. With a synchronous
  reset the registers only clear on the next edge, so ARVALID/AWVALID/WVALID
  are also gated combinationally with `rst_n`.

## Verification strategy

| Layer | What it catches |
|---|---|
| NumPy golden model (`tb/golden.py`) | any wrong output value, including rounding and saturation |
| whole-memory compare after each job | writes outside C (guard bytes between padded rows included) |
| SVA on the AXI port (`sva/axi4_master_checker.sv`) | protocol: stability, reset, 4 KB, WLAST, alignment, outstanding count |
| RTL assertions | internal invariants: weights change only with an empty array, accumulator tag < M, no accumulation during write-back, R beats only with a burst outstanding |
| AXI memory model checks | the same protocol seen from the slave: W before AW, WLAST, partial strobes |
| counters vs. models | exact compute cycles, Little's-law load cycles, beat counts |
| functional coverage | shapes, modes, shifts, memory behaviour, error kinds, reset phases, sequences |

## What mutation testing found

The first campaign killed 18 of 20 seeded bugs. The two survivors were test
gaps, not checker gaps:

* **ARVALID not forced low during reset** survived because the reset test
  asserted reset a few cycles after it saw read traffic, by which time the
  address handshake had completed. The test now waits for VALID high and
  READY low and resets on that edge. SVA `a_reset_valids` kills it.
* **START ignored while ERROR is set** survived because every test cleared
  STATUS before starting the next job. A new test starts a job straight
  after a failed one.

Running the performance sweep with `MAX_OUT_RD = 1` also found a real bug:
`$clog2(1)` is 0, which made the FIFO pointers `[-1:0]`, i.e. two bits for a
one-entry FIFO. The RLAST assertion caught it on the first burst. The pointer
width is now at least one bit, every parameter combination is linted with
`-Wall`, and the one-outstanding build is part of the regression.

Yosys 0.33 found another: it silently mis-synthesized a packed-struct field
access in the descriptor FIFO and removed the B buffer as unused. The clue was
the flip-flop count, about 8 K short of what the buffers need. The descriptor
is now a plain vector with explicit field slices.

## Questions to expect

* *Why int32 accumulators without saturation?* |a*b| <= 2^14, so K <= 2^17
  products cannot overflow 32 bits. K_MAX is 256.
* *How would this scale?* The array is DIM^2 PEs and grows as DIM^2
  (synthesis: 10 K, 44 K, 182 K generic cells for 4, 8, 16), while the bus
  grows as DIM. The cycle model says when the DMA rather than the array is the
  bottleneck: for M = 64, K = 256, N = 64 at 60 cycles of latency, 45 % MAC
  utilization, limited by loads and write-back, not compute.
* *What would you add?* Double-buffered weights, overlap of load/compute/store
  across tiles, longer write bursts (whole C rows rather than 32 B tile rows),
  more outstanding writes, and a formal proof of the skew/deskew alignment
  with SymbiYosys.
