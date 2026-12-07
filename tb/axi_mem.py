"""AXI4 slave memory model (bus functional model) for the accelerator's master port.

Configurable per run:
  latency        cycles from address acceptance to the first R beat / to B
  p_*            probability that the slave drives READY/VALID in a cycle (backpressure)
  max_reads      read bursts the slave will hold before it stops accepting AR
  error ranges   address ranges that answer SLVERR (reads) or SLVERR with no write (writes)

The model also checks the master from the slave's side (R/B ordering, W
before AW, beat counts) and records every burst for bandwidth analysis.

Timing discipline: outputs are driven right after the rising edge; the
handshake inputs are sampled in ReadOnly of the same cycle, i.e. the values
the next rising edge will see. This is simulator-independent (Verilator
evaluates the design before RisingEdge callbacks run).
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

from cocotb.triggers import ReadOnly, RisingEdge

SLVERR = 2


@dataclass
class Burst:
    addr: int
    len: int            # beats
    t_accept: int
    ready_at: int
    beat: int = 0
    resp: int = 0
    t_first: int | None = None
    t_done: int | None = None
    data: list = field(default_factory=list)


class AxiMemory:
    def __init__(self, dut, size: int = 1 << 20, seed: int = 0):
        self.dut = dut
        self.mem = bytearray(size)
        self.bpb = len(dut.m_axi_rdata) // 8
        self.rng = random.Random(seed)
        self.configure()
        self.cycle = 0
        self.reads: list[Burst] = []        # completed, for statistics
        self.writes: list[Burst] = []
        self.errors: list[str] = []
        self._reset_state()
        self._task = None

    def configure(self, latency=(0, 0), p_arready=1.0, p_rvalid=1.0, p_awready=1.0, p_wready=1.0, p_bvalid=1.0,
                  max_reads=8, rd_err=(), wr_err=()):
        self.latency, self.max_reads = latency, max_reads
        self.p = dict(ar=p_arready, r=p_rvalid, aw=p_awready, w=p_wready, b=p_bvalid)
        self.rd_err, self.wr_err = list(rd_err), list(wr_err)

    def _reset_state(self):
        self.rq: deque[Burst] = deque()      # accepted AR, in order
        self.awq: deque[Burst] = deque()     # accepted AW awaiting data
        self.bq: deque[Burst] = deque()      # data complete, awaiting B
        self.out = dict(arready=0, rvalid=0, awready=0, wready=0, bvalid=0)
        self.r_beat_data = 0
        self.r_resp = 0
        self.r_last = 0
        self.b_resp = 0
        self.r_held = False      # VALID was up last cycle and not taken: must stay up, same payload
        self.b_held = False

    # --- memory helpers ---------------------------------------------------------------------------
    def write_bytes(self, addr: int, data: bytes):
        self.mem[addr:addr + len(data)] = data

    def read_bytes(self, addr: int, n: int) -> bytes:
        return bytes(self.mem[addr:addr + n])

    def _in_err(self, ranges, addr, n):
        return any(addr < hi and addr + n > lo for lo, hi in ranges)

    # --- main loop --------------------------------------------------------------------------------
    def start(self):
        import cocotb
        self._task = cocotb.start_soon(self._run())

    async def _run(self):
        d = self.dut
        hs = None
        while True:
            await RisingEdge(d.clk)
            self.cycle += 1
            if hs is not None:
                if hs["rst"]:
                    self._reset_state()
                else:
                    self._handshakes(hs)
            self._drive()
            await ReadOnly()
            hs = self._sample()

    def _sample(self) -> dict:
        d = self.dut
        return {
            "rst": not int(d.rst_n.value),
            "ar": int(d.m_axi_arvalid.value) and self.out["arready"],
            "araddr": int(d.m_axi_araddr.value), "arlen": int(d.m_axi_arlen.value),
            "r": self.out["rvalid"] and int(d.m_axi_rready.value),
            "aw": int(d.m_axi_awvalid.value) and self.out["awready"],
            "awaddr": int(d.m_axi_awaddr.value), "awlen": int(d.m_axi_awlen.value),
            "w": int(d.m_axi_wvalid.value) and self.out["wready"],
            "wdata": int(d.m_axi_wdata.value) if int(d.m_axi_wvalid.value) else 0,
            "wstrb": int(d.m_axi_wstrb.value), "wlast": int(d.m_axi_wlast.value),
            "b": self.out["bvalid"] and int(d.m_axi_bready.value),
        }

    def _handshakes(self, h):
        c = self.cycle
        self.r_held = bool(self.out["rvalid"]) and not h["r"]
        self.b_held = bool(self.out["bvalid"]) and not h["b"]
        if h["ar"]:
            lat = self.rng.randint(*self.latency)
            b = Burst(h["araddr"], h["arlen"] + 1, c, c + lat)
            b.resp = SLVERR if self._in_err(self.rd_err, b.addr, b.len * self.bpb) else 0
            self.rq.append(b)
        if h["r"]:
            b = self.rq[0]
            if b.t_first is None:
                b.t_first = c
            b.beat += 1
            if b.beat == b.len:
                b.t_done = c
                self.reads.append(self.rq.popleft())
        if h["aw"]:
            lat = self.rng.randint(*self.latency)
            b = Burst(h["awaddr"], h["awlen"] + 1, c, c + lat)
            b.resp = SLVERR if self._in_err(self.wr_err, b.addr, b.len * self.bpb) else 0
            self.awq.append(b)
        if h["w"]:
            if not self.awq:
                self.errors.append(f"cycle {c}: W beat with no outstanding AW")
            else:
                b = self.awq[0]
                if h["wstrb"] != (1 << self.bpb) - 1:
                    self.errors.append(f"cycle {c}: partial WSTRB {h['wstrb']:#x}")
                b.data.append(h["wdata"])
                last = len(b.data) == b.len
                if h["wlast"] != last:
                    self.errors.append(f"cycle {c}: WLAST={h['wlast']} on beat {len(b.data)} of {b.len}")
                if last:
                    if not b.resp:
                        for i, word in enumerate(b.data):
                            self.write_bytes(b.addr + i * self.bpb, word.to_bytes(self.bpb, "little"))
                    b.t_done = c
                    b.ready_at = max(b.ready_at, c + 1)
                    self.bq.append(self.awq.popleft())
        if h["b"]:
            self.writes.append(self.bq.popleft())

    def _drive(self):
        d, p, rnd, c = self.dut, self.p, self.rng.random, self.cycle
        o = self.out
        o["arready"] = int(len(self.rq) < self.max_reads and rnd() < p["ar"])
        # R: VALID and payload must hold until the master takes the beat
        if not self.r_held:
            o["rvalid"] = 0
            if self.rq and self.rq[0].ready_at <= c and rnd() < p["r"]:
                b = self.rq[0]
                a = b.addr + b.beat * self.bpb
                o["rvalid"] = 1
                self.r_beat_data = int.from_bytes(self.read_bytes(a, self.bpb), "little")
                self.r_resp = b.resp
                self.r_last = int(b.beat == b.len - 1)
        o["awready"] = int(rnd() < p["aw"])
        o["wready"] = int(rnd() < p["w"])
        if not self.b_held:
            o["bvalid"] = 0
            if self.bq and self.bq[0].ready_at <= c and rnd() < p["b"]:
                o["bvalid"] = 1
                self.b_resp = self.bq[0].resp
        d.m_axi_arready.value = o["arready"]
        d.m_axi_rvalid.value = o["rvalid"]
        d.m_axi_rdata.value = self.r_beat_data
        d.m_axi_rresp.value = self.r_resp
        d.m_axi_rlast.value = self.r_last
        d.m_axi_awready.value = o["awready"]
        d.m_axi_wready.value = o["wready"]
        d.m_axi_bvalid.value = o["bvalid"]
        d.m_axi_bresp.value = self.b_resp

