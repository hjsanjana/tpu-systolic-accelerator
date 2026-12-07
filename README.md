# TPU-style systolic-array accelerator: RTL and functional validation

[![ci](https://github.com/hjsanjana/tpu-systolic-accelerator/actions/workflows/ci.yml/badge.svg)](https://github.com/hjsanjana/tpu-systolic-accelerator/actions/workflows/ci.yml)
![rtl](https://img.shields.io/badge/RTL-SystemVerilog-blue)
![sim](https://img.shields.io/badge/sim-Verilator%20%2B%20cocotb-6a4ce2)

A matrix-multiply accelerator in synthesizable SystemVerilog, built the way
the first TPU was: a weight-stationary systolic array of int8 multiply-
accumulate cells with int32 accumulators, on-chip buffers, an AXI4 DMA master
and an APB register interface. It is verified with cocotb on Verilator
against a NumPy golden model, with SVA on the bus and a seeded-bug campaign
that measures how good the tests are.

```
      APB ──► CSRs / controller ──► read DMA ──AXI4 AR/R──► memory
                     │                 │ A buffer (64 x 256 int8)
                     │                 │ B buffer (256 x 64 int8)
                     ▼                 ▼
            8 x 8 weight-stationary systolic array    a ──► PE ──► PE ──► ...
            (int8 x int8 + int32, skew / deskew)            │      │
                     │                                       ▼ psum ▼
            accumulators (64 x 8 int32)
                     │
            ReLU / rounding shift / int8 saturation ──► write DMA ──AXI4 AW/W/B──► memory
```

`C = A x B`, A is M x K, B is K x N, int8 in, int32 or requantized int8 out,
M <= 64, K <= 256, N <= 64, arbitrary row strides. The array size (DIM),
buffer sizes and outstanding-burst limits are parameters; DIM = 4, 8 and 16
are all regressed.

## Results

| | |
|---|---|
| Regression | **23/23 pass**: 10 tests at DIM = 8, DIM = 4 and DIM = 16 builds, three performance builds; **231 matrix jobs** checked |
| Numerical check | every output of every job against NumPy, plus a whole-memory compare (no writes outside C) |
| AXI4 protocol | SVA on the master port + checks in the slave model, under random backpressure, 0-120 cycle latency, SLVERR, reset mid-burst |
| Functional coverage | **39/39 bins**: shapes, output modes, shifts, memory behaviour, addressing, error kinds, reset phases, sequences |
| Seeded bugs | **20/20 caught**, each by the check meant to catch it |
| Cycle model | compute cycles equal `N/DIM * K/DIM * (M + 3*DIM - 1)` on every job; DMA load cycles within 3 % of a Little's-law model |
| Synthesis (Yosys, generic gates) | array 8x8: 44 K cells, 4.0 K flops; whole design (DIM=4, small buffers): 43 K cells |

### Where the cycles go

At DIM = 8 the array is busy 74 % of compute cycles for M = 64 (64 of every
87). End to end, a 64 x 256 x 64 job reaches **58 % MAC utilization** with
ideal memory and 45 % with 60 cycles of memory latency, where loading and
write-back start to dominate:

![time split](results/figures/time_split.png)

The read DMA keeps up to four bursts in flight. Its bandwidth follows
Little's law: dots are cycle counts from the RTL, dashed lines the model.

![dma](results/figures/dma_latency.png)

Full tables: [`results/summary.md`](results/summary.md).

## What is checked, and how

| Check | Where |
|---|---|
| Every output value (int32 and int8, ReLU, rounding shift 0-31, saturation) | `tb/golden.py`, bit-exact model of `rtl/requant.sv` |
| Directed rounding: accumulators placed exactly on x.5 and on the saturation edges for 8 shift values | `test_requant_rounding_and_saturation` |
| Extremes: all -128 x -128 over K = 256 (the largest sum the accumulators see) | `test_identity_and_known_values` |
| AXI4 rules: VALID low in reset, VALID/payload stable until READY, INCR, aligned, no 4 KB crossing, WLAST on the last beat, no W before AW, outstanding-read limit | `sva/axi4_master_checker.sv` (Verilator `--assert`) |
| Internal invariants: weights change only with an empty array, accumulator tag < M, no accumulation during write-back, RLAST on the right beat | assertions in `rtl/` |
| SLVERR on read (no writes may follow) and on write (reported, tile finished) | `test_axi_error_responses` |
| Illegal dimensions and misaligned addresses rejected with no bus traffic | `test_bad_configuration` |
| Reset while ARVALID / WVALID wait for READY, during compute, while idle; then a correct job | `test_reset_recovery` |
| Rows that cross 4 KB, padded strides, guard bytes between C rows | random jobs |

The AXI slave (`tb/axi_mem.py`) is written for this project: per-run latency,
READY/VALID throttling on all five channels, error ranges, reset, and a log of
every burst for the bandwidth analysis.

## Seeded bugs

`bugs/mutations.json` holds 20 realistic bugs: unsigned multiply, missing
sign extension, skew/deskew off by one, accumulators not re-initialized, a
drain one cycle short, truncation instead of rounding, a saturation bound off
by one, no 4 KB split, ARVALID not low in reset, one burst too many in
flight, wrong strides, WLAST early, write data not held, ignored read errors,
unchecked alignment, counters not cleared, START ignored after an error.
`scripts/mutation_test.py` applies each one, rebuilds, reruns the
regression and records what caught it.

| Bug | Caught by |
|---|---|
| MAC multiplies as unsigned | golden model |
| 16-bit product zero-extended into the 32-bit accumulator | golden model |
| input skew delays every row by one cycle instead of r | golden model |
| output deskew taps the first delay stage | golden model |
| result valid one cycle before the data | RTL assertion (tpu: accumulator tag 1 >= M) |
| accumulators not re-initialised on the first K-tile | golden model |
| array drain one cycle short: next weights load while the last row is in flight | RTL assertion (tpu: accumulation during write-back) |
| requantization truncates instead of rounding | golden model |
| int8 saturation lets 128 through (wraps to -128) | golden model |
| read bursts may cross a 4 KB boundary | SVA a_ar_4k |
| ARVALID not forced low while reset is asserted | SVA a_reset_valids |
| one more read outstanding than the descriptor FIFO holds | SVA a_rd_outstanding |
| B rows fetched with A's stride | golden model |
| WLAST one beat early on int32 rows | SVA a_wlast |
| write data not held while WREADY is low | SVA a_w_stable |
| C rows written densely, ignoring LDC | golden model |
| read SLVERR ignored: computes on bad data and writes C | status check |
| misaligned LDC accepted | SVA a_aw_burst |
| beat counters accumulate across jobs | perf-counter check |
| START ignored while ERROR is still set (software must clear it first) | status check |

The first campaign caught 18 of 20. The two survivors were test gaps (reset was
never asserted while a VALID was waiting; no test started a job without
clearing STATUS); both tests now exist. Along the way the parameter sweep found
a real RTL bug (a `[-1:0]` FIFO pointer when `MAX_OUT_RD = 1`) and synthesis
found a tool problem (Yosys 0.33 dropped a packed-struct field access, and with
it the B buffer). Details in
[`docs/DESIGN_NOTES.md`](docs/DESIGN_NOTES.md).

## Running it

Needs Verilator 5.036+, Python 3.10+, `pip install -r requirements.txt`, and Yosys for synthesis.

```bash
make lint        # verilator -Wall for DIM 4/8/16 x MAX_OUT 1/2/4/8
make test        # pytest: DIM=8 full regression, DIM=4 and 16, single outstanding read (~3 min)
make regress     # + performance sweep, writes results/
make mutants     # seeded-bug campaign (~6 min)
make synth       # Yosys generic synthesis
python3 scripts/sim.py run --tests test_random_jobs --jobs 200 --seed 7   # a longer random run
```

## Layout

```
rtl/   pe.sv  mxu.sv (array + skew/deskew)  requant.sv  axi_rd_dma.sv  axi_wr_dma.sv  tpu_top.sv (CSRs, controller, buffers, accumulators)
sva/   axi4_master_checker.sv
tb/    tb_top.sv  test_tpu.py  tpu_env.py (APB driver, jobs, checks, coverage)  axi_mem.py (AXI4 slave)  golden.py
scripts/ sim.py (build/run)  mutation_test.py  synth.py  report.py
```

## Scope

Simulation and synthesis only, at the RTL level; no FPGA or silicon. The
on-chip buffers are register arrays with combinational reads; a real
implementation would use SRAM macros with a read latency of one cycle.

## License

MIT
