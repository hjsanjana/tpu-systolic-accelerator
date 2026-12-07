# Results

## Performance (DIM = 8, cycle counts from the RTL's counters)

Compute cycles match the model `N/8 * K/8 * (8 + M + 15)` exactly on every job (asserted by the testbench).

![time split](figures/time_split.png)

![dma](figures/dma_latency.png)

| mem latency | M | K | N | cycles | load | compute | store | MAC util | MAC util (compute phase) | read B/cycle (load) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 64 | 256 | 64 | 28462 | 4100 | 22272 | 2088 | 0.5756 | 0.7356 | 7.992 |
| 0 | 64 | 64 | 64 | 8686 | 1028 | 5568 | 2088 | 0.4716 | 0.7356 | 7.969 |
| 0 | 32 | 128 | 32 | 5082 | 1028 | 3520 | 532 | 0.403 | 0.5818 | 7.969 |
| 0 | 16 | 256 | 16 | 3664 | 1028 | 2496 | 138 | 0.2795 | 0.4103 | 7.969 |
| 0 | 8 | 64 | 8 | 419 | 132 | 248 | 37 | 0.1527 | 0.2581 | 7.758 |
| 0 | 64 | 256 | 8 | 5355 | 2308 | 2784 | 261 | 0.3824 | 0.7356 | 7.986 |
| 20 | 64 | 256 | 64 | 29250 | 4120 | 22272 | 2856 | 0.5601 | 0.7356 | 7.953 |
| 20 | 64 | 64 | 64 | 9474 | 1048 | 5568 | 2856 | 0.4323 | 0.7356 | 7.817 |
| 20 | 32 | 128 | 32 | 5582 | 1336 | 3520 | 724 | 0.3669 | 0.5818 | 6.132 |
| 20 | 16 | 256 | 16 | 4692 | 2008 | 2496 | 186 | 0.2182 | 0.4103 | 4.08 |
| 20 | 8 | 64 | 8 | 739 | 440 | 248 | 49 | 0.0866 | 0.2581 | 2.327 |
| 20 | 64 | 256 | 8 | 6623 | 3480 | 2784 | 357 | 0.3092 | 0.7356 | 5.297 |
| 60 | 64 | 256 | 64 | 36778 | 6528 | 22272 | 7976 | 0.4455 | 0.7356 | 5.02 |
| 60 | 64 | 64 | 64 | 15781 | 2235 | 5568 | 7976 | 0.2596 | 0.7356 | 3.665 |
| 60 | 32 | 128 | 32 | 8273 | 2747 | 3520 | 2004 | 0.2476 | 0.5818 | 2.982 |
| 60 | 16 | 256 | 16 | 7612 | 4608 | 2496 | 506 | 0.1345 | 0.4103 | 1.778 |
| 60 | 8 | 64 | 8 | 1536 | 1157 | 248 | 129 | 0.0417 | 0.2581 | 0.885 |
| 60 | 64 | 256 | 8 | 9863 | 6080 | 2784 | 997 | 0.2076 | 0.7356 | 3.032 |


## Functional coverage: 39/39 bins hit

| group | bins (hits) |
|---|---|
| M | 1 (27), 2-8 (86), 9-32 (42), 33-63 (9), 64 (67) |
| K_tiles | 1 (29), 2-4 (30), 5 or more, K < 256 (56), K = 256 (116) |
| N_tiles | 1 (121), 2-4 (58), 5 or more (52) |
| mode | int32 (130), int32+relu (15), int8 (50), int8+relu (36) |
| shift | 0 (11), 1-7 (38), 8-15 (23), 16-31 (14) |
| memory | no backpressure (3), backpressure (15), latency 1-10 (3), latency 11-50 (3), latency >50 (3) |
| addressing | read burst crosses 4 KB (40), padded strides (37), C guard bytes checked (38) |
| errors | bad dimensions (6), misaligned (5), read SLVERR (1), write SLVERR (1) |
| reset during | idle (9), load (9), compute (9), store (9) |
| sequence | back-to-back jobs (3), job after error (3), job after reset (36) |


## Seeded bugs: 20/20 killed

| id | file | bug | verdict | detected_by |
|---|---|---|---|---|
| mul-unsigned | pe.sv | MAC multiplies as unsigned | KILLED | golden model |
| no-sign-extend | pe.sv | 16-bit product zero-extended into the 32-bit accumulator | KILLED | golden model |
| skew | mxu.sv | input skew delays every row by one cycle instead of r | KILLED | golden model |
| deskew | mxu.sv | output deskew taps the first delay stage | KILLED | golden model |
| valid-early | mxu.sv | result valid one cycle before the data | KILLED | RTL assertion (tpu: accumulator tag 1 >= M) |
| acc-no-init | tpu_top.sv | accumulators not re-initialised on the first K-tile | KILLED | golden model |
| drain-short | tpu_top.sv | array drain one cycle short: next weights load while the last row is in flight | KILLED | RTL assertion (tpu: accumulation during write-back) |
| round-truncate | requant.sv | requantization truncates instead of rounding | KILLED | golden model |
| sat-bound | requant.sv | int8 saturation lets 128 through (wraps to -128) | KILLED | golden model |
| no-4k-split | axi_rd_dma.sv | read bursts may cross a 4 KB boundary | KILLED | SVA a_ar_4k |
| arvalid-in-reset | axi_rd_dma.sv | ARVALID not forced low while reset is asserted | KILLED | SVA a_reset_valids |
| outstanding-plus-one | axi_rd_dma.sv | one more read outstanding than the descriptor FIFO holds | KILLED | SVA a_rd_outstanding |
| b-stride | axi_rd_dma.sv | B rows fetched with A's stride | KILLED | golden model |
| wlast-early | axi_wr_dma.sv | WLAST one beat early on int32 rows | KILLED | SVA a_wlast |
| wdata-unstable | axi_wr_dma.sv | write data not held while WREADY is low | KILLED | SVA a_w_stable |
| wr-row-stride | axi_wr_dma.sv | C rows written densely, ignoring LDC | KILLED | golden model |
| rd-error-ignored | tpu_top.sv | read SLVERR ignored: computes on bad data and writes C | KILLED | status check |
| ldc-unchecked | tpu_top.sv | misaligned LDC accepted | KILLED | SVA a_aw_burst |
| perf-not-cleared | tpu_top.sv | beat counters accumulate across jobs | KILLED | perf-counter check |
| busy-ignores-start | tpu_top.sv | START ignored while ERROR is still set (software must clear it first) | KILLED | status check |


## Synthesis (Yosys, generic gates)

| design | cells | flops | note |
|---|---|---|---|
| mxu {'DIM': 4} | 10334 | 929 | systolic array 4x4 |
| mxu {'DIM': 8} | 43958 | 4041 | systolic array 8x8 |
| mxu {'DIM': 16} | 182391 | 16793 | systolic array 16x16 |
| tpu_top {'DIM': 4, 'M_MAX': 16, 'K_MAX': 32, 'N_MAX': 16} | 43234 | 11986 | whole accelerator, DIM=4, small buffers (buffers become flops; SRAM macros in a real flow) |
