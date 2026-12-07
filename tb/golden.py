"""NumPy golden model and analytic performance model of the accelerator."""
from __future__ import annotations

import numpy as np


def requant(acc: np.ndarray, relu: bool, out_int8: bool, shift: int) -> np.ndarray:
    """Bit-exact model of rtl/requant.sv applied to int32 accumulators."""
    acc = acc.astype(np.int64)
    if not out_int8:
        return (np.maximum(acc, 0) if relu else acc).astype(np.int32)
    r = acc if shift == 0 else (acc + (1 << (shift - 1))) >> shift      # >> on int64 = arithmetic
    if relu:
        r = np.maximum(r, 0)
    return np.clip(r, -128, 127).astype(np.int8)


def matmul(A: np.ndarray, B: np.ndarray, relu=False, out_int8=False, shift=0) -> np.ndarray:
    """C = A x B with int8 inputs and int32 accumulation (wrapping, as the RTL does)."""
    acc = A.astype(np.int64) @ B.astype(np.int64)
    acc = (acc + (1 << 31)) % (1 << 32) - (1 << 31)
    return requant(acc, relu, out_int8, shift)


def compute_cycles(M: int, K: int, N: int, dim: int) -> int:
    """WLOAD (dim) + STREAM (M) + DRAIN (2*dim - 1) per (N-tile, K-tile)."""
    return (N // dim) * (K // dim) * (dim + M + 2 * dim - 1)


def load_cycles(M: int, K: int, N: int, dim: int, latency: int, outstanding: int) -> float:
    """Little's law for the read DMA: a burst of b beats occupies the bus for b cycles, and with n
    bursts in flight a new one can start every (latency + 1 + b) / n cycles, whichever is longer.
    A is M bursts of K/dim beats, B is K bursts of N/dim beats (no 4 KB splits). With more than one
    burst in flight, the first burst's latency is not hidden behind earlier ones; that adds
    (latency + 1)(1 - 1/n) once."""
    def phase(rows, beats):
        return rows * max(beats, (latency + 1 + beats) / outstanding)
    return phase(M, K // dim) + phase(K, N // dim) + (latency + 1) * (1 - 1 / outstanding)


def mac_utilization(M: int, K: int, N: int, dim: int, cycles: int) -> float:
    return M * K * N / (cycles * dim * dim)


def column_with_sum(target: int, k: int) -> np.ndarray:
    """k int8 values whose sum is `target` (|target| <= 127 k), for directed rounding tests."""
    out = np.zeros(k, np.int64)
    rem = target
    for i in range(k):
        left = k - i - 1
        v = int(np.clip(rem, -128, 127))
        # leave the rest reachable
        if abs(rem - v) > 127 * left:
            raise ValueError("target out of range")
        out[i] = v
        rem -= v
    assert rem == 0
    return out.astype(np.int8)
