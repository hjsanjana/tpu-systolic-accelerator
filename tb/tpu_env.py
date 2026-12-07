"""Test environment: clock/reset, APB driver, AXI memory, job placement, checking."""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge

import golden
from axi_mem import AxiMemory

REG = dict(CTRL=0x00, STATUS=0x04, A=0x08, B=0x0C, C=0x10, M=0x14, K=0x18, N=0x1C, LDA=0x20, LDB=0x24, LDC=0x28,
           SHIFT=0x2C, P_BUSY=0x30, P_LOAD=0x34, P_COMPUTE=0x38, P_STORE=0x3C, P_RD=0x40, P_WR=0x44,
           P_MAC=0x48, ID=0x4C)
MEM_SIZE = 1 << 20


@dataclass
class Job:
    M: int
    K: int
    N: int
    A: np.ndarray
    B: np.ndarray
    a_addr: int = 0
    b_addr: int = 0
    c_addr: int = 0
    lda: int = 0
    ldb: int = 0
    ldc: int = 0
    relu: bool = False
    out_int8: bool = False
    shift: int = 0
    tags: dict = field(default_factory=dict)

    @property
    def esize(self) -> int:
        return 1 if self.out_int8 else 4


class Coverage:
    """Functional coverage bins, merged across tests into one JSON file."""
    BINS = {
        "M": ["1", "2-8", "9-32", "33-63", "64"],
        "K_tiles": ["1", "2-4", "5 or more, K < 256", "K = 256"],
        "N_tiles": ["1", "2-4", "5 or more"],
        "mode": ["int32", "int32+relu", "int8", "int8+relu"],
        "shift": ["0", "1-7", "8-15", "16-31"],
        "memory": ["no backpressure", "backpressure", "latency 1-10", "latency 11-50", "latency >50"],
        "addressing": ["read burst crosses 4 KB", "padded strides", "C guard bytes checked"],
        "errors": ["bad dimensions", "misaligned", "read SLVERR", "write SLVERR"],
        "reset during": ["idle", "load", "compute", "store"],
        "sequence": ["back-to-back jobs", "job after error", "job after reset"],
    }

    def __init__(self):
        self.hits = {k: {b: 0 for b in v} for k, v in self.BINS.items()}

    def hit(self, group: str, b: str):
        self.hits[group][b] += 1

    @staticmethod
    def bucket(v, edges):
        for label, lo, hi in edges:
            if lo <= v <= hi:
                return label
        raise ValueError(v)

    def sample_job(self, j: Job, dim: int):
        self.hit("M", self.bucket(j.M, [("1", 1, 1), ("2-8", 2, 8), ("9-32", 9, 32), ("33-63", 33, 63), ("64", 64, 64)]))
        self.hit("K_tiles", "K = 256" if j.K == 256 else
                 self.bucket(j.K // dim, [("1", 1, 1), ("2-4", 2, 4), ("5 or more, K < 256", 5, 999)]))
        self.hit("N_tiles", self.bucket(j.N // dim, [("1", 1, 1), ("2-4", 2, 4), ("5 or more", 5, 999)]))
        self.hit("mode", ("int8" if j.out_int8 else "int32") + ("+relu" if j.relu else ""))
        if j.out_int8:
            self.hit("shift", self.bucket(j.shift, [("0", 0, 0), ("1-7", 1, 7), ("8-15", 8, 15), ("16-31", 16, 31)]))
        if j.lda > j.K or j.ldb > j.N or j.ldc > j.N * j.esize:
            self.hit("addressing", "padded strides")

    def save(self, path: Path):
        old = json.loads(path.read_text()) if path.exists() else {}
        for g, bins in self.hits.items():
            for b, n in bins.items():
                old.setdefault(g, {}).setdefault(b, 0)
                old[g][b] += n
        path.write_text(json.dumps(old, indent=1))


class TpuEnv:
    def __init__(self, dut, seed: int | None = None):
        self.dut = dut
        self.seed = int(os.environ.get("TPU_SEED", "1")) if seed is None else seed
        self.rng = np.random.default_rng(self.seed)
        self.prng = random.Random(self.seed)
        self.dim = len(dut.m_axi_rdata) // 8
        self.mem = AxiMemory(dut, MEM_SIZE, self.seed)
        self.cov = Coverage()
        self.results_dir = Path(os.environ.get("TPU_RESULTS", "."))

    async def start(self):
        d = self.dut
        Clock(d.clk, 2, unit="ns").start()
        for s in ("psel", "penable", "pwrite", "paddr", "pwdata"):
            getattr(d, s).value = 0
        self.mem.start()
        await self.reset()

    async def reset(self, cycles: int = 4):
        self.dut.rst_n.value = 0
        await ClockCycles(self.dut.clk, cycles)
        self.dut.rst_n.value = 1
        await RisingEdge(self.dut.clk)

    # --- APB ------------------------------------------------------------------------------------
    async def apb(self, addr: int, data: int | None = None) -> tuple[int, int]:
        d = self.dut
        await RisingEdge(d.clk)
        d.psel.value, d.penable.value, d.paddr.value = 1, 0, addr
        d.pwrite.value = int(data is not None)
        d.pwdata.value = data or 0
        await RisingEdge(d.clk)
        d.penable.value = 1
        await ReadOnly()
        rdata, err = int(d.prdata.value), int(d.pslverr.value)
        await RisingEdge(d.clk)
        d.psel.value, d.penable.value = 0, 0
        return rdata, err

    async def wr(self, reg: str, v: int):
        await self.apb(REG[reg], v & 0xFFFFFFFF)

    async def rd(self, reg: str) -> int:
        return (await self.apb(REG[reg]))[0]

    # --- jobs -----------------------------------------------------------------------------------
    def random_job(self, M=None, K=None, N=None, pad=None, mode=None, cross_4k=None) -> Job:
        d, r = self.dim, self.prng
        kmax, nmax = 256 // d, 64 // d                   # tiles that fit K_MAX = 256, N_MAX = 64
        M = M or r.choice([1, r.randint(2, 8), r.randint(9, 32), r.randint(33, 63), 64])
        K = K or d * r.choice([1, r.randint(2, min(4, kmax)), r.randint(min(5, kmax - 1), kmax - 1), kmax])
        N = N or d * r.choice([1, r.randint(2, min(4, nmax)), r.randint(min(5, nmax), nmax)])
        relu, out_int8 = mode if mode is not None else (r.random() < 0.3, r.random() < 0.5)
        shift = r.choice([0, r.randint(1, 7), r.randint(8, 15), r.randint(16, 31)]) if out_int8 else 0
        A = self.rng.integers(-128, 128, (M, K), dtype=np.int64).astype(np.int8)
        B = self.rng.integers(-128, 128, (K, N), dtype=np.int64).astype(np.int8)
        pad = r.random() < 0.5 if pad is None else pad
        j = Job(M, K, N, A, B, relu=relu, out_int8=out_int8, shift=shift)
        j.lda = K + (d * r.randint(1, 4) if pad else 0)
        j.ldb = N + (d * r.randint(1, 4) if pad else 0)
        chunk = d * j.esize
        j.ldc = N * j.esize + (chunk * r.randint(1, 3) if pad else 0)
        self.place(j, cross_4k=r.random() < 0.5 if cross_4k is None else cross_4k)
        return j

    def place(self, j: Job, cross_4k: bool = False):
        """Lay A, B, C out in memory without overlap; optionally make A's first row cross 4 KB."""
        d = self.dim
        cursor = 0x1000 * self.prng.randint(1, 8)
        if cross_4k and j.K > d:
            cursor += 0x1000 - d * self.prng.randint(1, j.K // d - 1)
            j.tags["cross_4k"] = True
        j.a_addr = cursor
        cursor += j.M * j.lda
        cursor = ((cursor + 0x3F) & ~0x3F) + 0x40 * self.prng.randint(0, 4)
        j.b_addr = cursor
        cursor += j.K * j.ldb
        chunk = d * j.esize
        cursor = ((cursor + 0xFF) & ~0xFF) + chunk * self.prng.randint(0, 8)
        j.c_addr = cursor
        assert cursor + j.M * j.ldc < MEM_SIZE, "job does not fit in the model memory"

    def load_inputs(self, j: Job):
        for m in range(j.M):
            self.mem.write_bytes(j.a_addr + m * j.lda, j.A[m].tobytes())
        for k in range(j.K):
            self.mem.write_bytes(j.b_addr + k * j.ldb, j.B[k].tobytes())

    async def configure(self, j: Job):
        for reg, v in (("A", j.a_addr), ("B", j.b_addr), ("C", j.c_addr), ("M", j.M), ("K", j.K), ("N", j.N),
                       ("LDA", j.lda), ("LDB", j.ldb), ("LDC", j.ldc), ("SHIFT", j.shift)):
            await self.wr(reg, v)

    async def start_job(self, j: Job):
        await self.wr("CTRL", 1 | (int(j.relu) << 1) | (int(j.out_int8) << 2))

    async def wait_irq(self, timeout: int = 2_000_000) -> int:
        n = 0
        while True:
            await RisingEdge(self.dut.clk)
            n += 1
            await ReadOnly()
            if int(self.dut.irq.value):
                return n
            if n >= timeout:
                raise TimeoutError(f"no interrupt after {timeout} cycles")

    async def run(self, j: Job, check: bool = True, expect_error: int = 0) -> dict:
        self.load_inputs(j)
        before = bytes(self.mem.mem)
        await self.configure(j)
        n_reads, n_writes = len(self.mem.reads), len(self.mem.writes)
        await self.start_job(j)
        cycles = await self.wait_irq()
        status = await self.rd("STATUS")
        perf = {k: await self.rd(k) for k in ("P_BUSY", "P_LOAD", "P_COMPUTE", "P_STORE", "P_RD", "P_WR", "P_MAC")}
        await self.wr("STATUS", 0b110)                     # clear done / error
        res = {"status": status, "busy": status & 1, "done": (status >> 1) & 1, "error": (status >> 2) & 1,
               "code": (status >> 4) & 0xF, "irq_cycles": cycles, **perf,
               "reads": self.mem.reads[n_reads:], "writes": self.mem.writes[n_writes:]}
        assert not self.mem.errors, self.mem.errors[:5]
        assert res["done"] == 1 and res["busy"] == 0, f"status {status:#x}"
        assert res["code"] == expect_error, f"error code {res['code']}, expected {expect_error}"
        if check and not expect_error:
            self.check(j, before)
            self.cov.sample_job(j, self.dim)
            if j.tags.get("cross_4k"):
                assert any((r.addr & 0xFFF) + r.len * self.dim == 0x1000 for r in res["reads"]), \
                    "expected a read burst ending exactly at a 4 KB boundary"
                self.cov.hit("addressing", "read burst crosses 4 KB")
            assert res["P_RD"] == j.M * j.K // self.dim + j.K * j.N // self.dim
            assert res["P_WR"] == j.M * (j.N // self.dim) * (1 if j.out_int8 else 4)
            assert res["P_COMPUTE"] == golden.compute_cycles(j.M, j.K, j.N, self.dim)
        return res

    def check(self, j: Job, before: bytes):
        want = golden.matmul(j.A, j.B, j.relu, j.out_int8, j.shift)
        row_bytes = j.N * j.esize
        dt = np.int8 if j.out_int8 else np.dtype("<i4")
        got = np.stack([np.frombuffer(self.mem.read_bytes(j.c_addr + m * j.ldc, row_bytes), dtype=dt)
                        for m in range(j.M)])
        if not np.array_equal(got, want):
            bad = np.argwhere(got != want)
            m, n = bad[0]
            raise AssertionError(f"{len(bad)} wrong outputs, first C[{m}][{n}] = {got[m, n]}, expected {want[m, n]} "
                                 f"(M={j.M} K={j.K} N={j.N} relu={j.relu} int8={j.out_int8} shift={j.shift})")
        # nothing outside the C tile may have changed
        after = bytearray(self.mem.mem)
        for m in range(j.M):
            a = j.c_addr + m * j.ldc
            after[a:a + row_bytes] = before[a:a + row_bytes]
        if after != before:
            diff = next(i for i in range(len(before)) if after[i] != before[i])
            raise AssertionError(f"stray write at {diff:#x}")
        if j.ldc > row_bytes:
            self.cov.hit("addressing", "C guard bytes checked")

    def finish(self, name: str):
        self.cov.save(self.results_dir / "coverage.json")
