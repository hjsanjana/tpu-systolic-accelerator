"""cocotb tests for the accelerator. Each test checks every output against the
NumPy golden model, checks that nothing outside C was written, and checks the
performance counters against the analytic cycle model. The AXI protocol is
checked continuously by SVA (sva/axi4_master_checker.sv) and by the memory
model from the slave side."""
from __future__ import annotations

import json
import os

import cocotb
import numpy as np
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge

import golden
from tpu_env import REG, Job, TpuEnv

JOBS = int(os.environ.get("TPU_JOBS", "12"))


async def setup(dut, **mem):
    env = TpuEnv(dut)
    env.mem.configure(**mem)
    await env.start()
    return env


@cocotb.test()
async def test_csrs(dut):
    """Reset values, ID register, write-ignore while idle fields, PSLVERR on a bad address."""
    env = await setup(dut)
    ident = await env.rd("ID")
    assert ident >> 16 == 0x5450 and ident & 0xFF == env.dim and (ident >> 8) & 0xFF == 64, hex(ident)
    assert await env.rd("STATUS") == 0
    await env.wr("M", 17)
    assert await env.rd("M") == 17
    _, err = await env.apb(0x50, 1)
    assert err == 1
    _, err = await env.apb(0x06)
    assert err == 1, "misaligned CSR address must error"
    assert await env.rd("P_BUSY") == 0
    env.finish("csrs")


@cocotb.test()
async def test_identity_and_known_values(dut):
    """B = I gives C = A; a hand-checkable 2-tile case."""
    env = await setup(dut)
    d = env.dim
    A = env.rng.integers(-128, 128, (d, d), dtype=np.int64).astype(np.int8)
    j = Job(d, d, d, A, np.eye(d, dtype=np.int8), lda=d, ldb=d, ldc=4 * d)
    env.place(j)
    await env.run(j)
    # all-extreme operands over the full K: |sum| = 256 * 16384, the largest the accumulators see
    K = 256
    for a, b in ((-128, -128), (127, -128), (-128, 127), (127, 127)):
        j = Job(4, K, d, np.full((4, K), a, np.int8), np.full((K, d), b, np.int8), lda=K, ldb=d, ldc=4 * d)
        env.place(j)
        await env.run(j)
    env.finish("identity")


@cocotb.test()
async def test_random_jobs(dut):
    """Random shapes, strides, addresses (incl. 4 KB-crossing rows), output modes and shifts."""
    env = await setup(dut)
    for _ in range(JOBS):
        await env.run(env.random_job())
    for shape in ((1, env.dim, env.dim), (64, 256, 64), (64, env.dim, 64), (1, 256, env.dim)):
        await env.run(env.random_job(*shape))
    env.cov.hit("sequence", "back-to-back jobs")
    env.cov.hit("memory", "no backpressure")
    env.finish("random")


@cocotb.test()
async def test_requant_rounding_and_saturation(dut):
    """Directed accumulator values at exact .5 rounding points and at the int8 saturation edges."""
    env = await setup(dut)
    d, K = env.dim, 256
    for shift in (1, 3, 7, 8, 12, 15, 16, 20):
        half = 1 << (shift - 1)
        targets = []
        for q in (-129, -128, -127, -1, 0, 1, 126, 127, 128):
            for off in (-half - 1, -half, half - 1, half):
                t = q * (1 << shift) + off
                if abs(t) <= 127 * K:
                    targets.append(t)
        targets = (targets * d)[: d * ((len(targets) + d - 1) // d)]
        cols = [golden.column_with_sum(t, K) for t in targets]
        for i in range(0, len(cols), d):
            chunk = cols[i:i + d]
            chunk += [np.zeros(K, np.int8)] * (d - len(chunk))
            B = np.stack(chunk, axis=1)
            A = np.ones((2, K), np.int8)
            A[1] = -1
            for relu in (False, True):
                j = Job(2, K, d, A, B, lda=K, ldb=d, ldc=d, relu=relu, out_int8=True, shift=shift)
                env.place(j)
                await env.run(j)
    env.finish("requant")


@cocotb.test()
async def test_axi_backpressure_and_latency(dut):
    """Random READY/VALID throttling on every channel and long memory latency."""
    env = await setup(dut)
    for lat, p in (((1, 10), 0.5), ((11, 50), 0.7), ((60, 120), 0.9), ((0, 3), 0.25)):
        env.mem.configure(latency=lat, p_arready=p, p_rvalid=p, p_awready=p, p_wready=p, p_bvalid=p,
                          max_reads=env.prng.choice([1, 2, 8]))
        for _ in range(max(2, JOBS // 4)):
            await env.run(env.random_job())
        env.cov.hit("memory", "backpressure")
        env.cov.hit("memory", {(1, 10): "latency 1-10", (11, 50): "latency 11-50",
                               (60, 120): "latency >50"}.get(lat, "backpressure"))
    env.finish("backpressure")


@cocotb.test()
async def test_bad_configuration(dut):
    """Illegal dimensions and misaligned addresses are rejected with no bus traffic."""
    env = await setup(dut)
    d = env.dim
    good = env.random_job(8, 2 * d, 2 * d, pad=False, mode=(False, False), cross_4k=False)
    cases = [
        (dict(M=0), 1), (dict(M=65), 1), (dict(K=d + 1), 1), (dict(K=264), 1), (dict(N=0), 1), (dict(N=72), 1),
        (dict(a_addr=good.a_addr + 1), 2), (dict(lda=good.lda + 3), 2), (dict(b_addr=good.b_addr + d // 2), 2),
        (dict(c_addr=good.c_addr + d), 2), (dict(ldc=good.ldc + 4), 2),
    ]
    for change, code in cases:
        j = Job(**{**good.__dict__, "tags": {}})
        for k, v in change.items():
            setattr(j, k, v)
        n_r, n_w = len(env.mem.reads), len(env.mem.writes)
        await env.configure(j)
        await env.start_job(j)
        await env.wait_irq(1000)
        st = await env.rd("STATUS")
        assert (st >> 2) & 1 and (st >> 4) & 0xF == code, (change, hex(st))
        assert len(env.mem.reads) == n_r and len(env.mem.writes) == n_w, "rejected job touched the bus"
        await env.wr("STATUS", 0b110)
        env.cov.hit("errors", "bad dimensions" if code == 1 else "misaligned")
    await env.run(good)                      # still works afterwards
    env.cov.hit("sequence", "job after error")
    env.finish("badcfg")


@cocotb.test()
async def test_axi_error_responses(dut):
    """SLVERR on a read stops the job before any write; SLVERR on a write is reported and
    the remaining rows of that tile are still written; the next job runs normally."""
    env = await setup(dut)
    d = env.dim
    j = env.random_job(16, 4 * d, 2 * d, pad=False, mode=(False, False), cross_4k=False)
    env.mem.configure(rd_err=[(j.b_addr + d * j.ldb, j.b_addr + d * j.ldb + 1)])
    res = await env.run(j, expect_error=3)
    assert not res["writes"], "a job with a read error must not write"
    env.cov.hit("errors", "read SLVERR")

    env.mem.configure()
    j = env.random_job(16, 4 * d, 2 * d, pad=False, mode=(False, False), cross_4k=False)
    bad_row = 5
    env.mem.configure(wr_err=[(j.c_addr + bad_row * j.ldc, j.c_addr + bad_row * j.ldc + 1)])
    res = await env.run(j, expect_error=4)
    assert len(res["writes"]) == j.M, "all rows of the failing tile are still written"
    assert sum(w.resp != 0 for w in res["writes"]) == 1
    env.cov.hit("errors", "write SLVERR")

    env.mem.configure()
    await env.run(env.random_job())
    env.cov.hit("sequence", "job after error")
    env.finish("axierr")


async def _wait_for(env, pred, limit=200_000):
    for _ in range(limit):
        await RisingEdge(env.dut.clk)
        await ReadOnly()
        if pred():
            return
    raise TimeoutError("condition never reached")


@cocotb.test()
async def test_reset_recovery(dut):
    """Reset while a read address and a write beat are waiting for READY (AXI requires every
    VALID to drop during reset), in the middle of compute, and while idle. Afterwards status,
    counters and configuration are back to reset values and the next job is correct."""
    env = await setup(dut, latency=(5, 20), p_arready=0.5, p_rvalid=0.7, p_wready=0.5)
    d = env.dut
    phases = {
        # VALID up, READY down: the next edge cannot complete the handshake, so reset lands on it
        "load": (lambda: int(d.m_axi_arvalid.value) and not int(d.m_axi_arready.value), 0),
        "store": (lambda: int(d.m_axi_wvalid.value) and not int(d.m_axi_wready.value), 0),
        "compute": (lambda: int(d.u_dut.state.value) in (3, 4, 5), 3),
        "idle": (lambda: True, 0),
    }
    for phase, (pred, max_delay) in phases.items():
        for _ in range(3):
            j = env.random_job(env.prng.randint(16, 64), env.dim * env.prng.randint(4, 16), env.dim * 4,
                               cross_4k=False)
            env.load_inputs(j)
            await env.configure(j)
            await env.start_job(j)
            if phase != "idle":
                await _wait_for(env, pred)
            await RisingEdge(d.clk)                       # leave ReadOnly; the VALID is still up
            if max_delay:
                await ClockCycles(d.clk, env.prng.randint(0, max_delay))
            await env.reset(env.prng.randint(1, 6))
            assert await env.rd("STATUS") == 0
            assert await env.rd("P_BUSY") == 0
            assert await env.rd("M") == 0, "configuration registers return to reset values"
            env.cov.hit("reset during", phase)
            await env.run(env.random_job())               # fully usable again
            env.cov.hit("sequence", "job after reset")
    env.finish("reset")


@cocotb.test()
async def test_start_clears_status(dut):
    """Software may start the next job without clearing DONE/ERROR first: START must clear them."""
    env = await setup(dut)
    d = env.dim
    bad = env.random_job(8, 2 * d, d, pad=False, mode=(False, False), cross_4k=False)
    bad.M = 0
    await env.configure(bad)
    await env.start_job(bad)
    await env.wait_irq(1000)
    assert (await env.rd("STATUS")) >> 4 == 1
    for _ in range(2):                                    # no W1C in between
        j = env.random_job()
        env.load_inputs(j)
        before = bytes(env.mem.mem)
        await env.configure(j)
        await env.start_job(j)
        await RisingEdge(env.dut.clk)
        st = await env.rd("STATUS")
        assert st & 1 and not (st >> 1) & 0x7, f"START did not clear DONE/ERROR: {st:#x}"
        await env.wait_irq()
        st = await env.rd("STATUS")
        assert st == 0b10, f"{st:#x}"
        env.check(j, before)
    env.cov.hit("sequence", "job after error")
    env.finish("start")


@cocotb.test()
async def test_performance(dut):
    """Cycle counts against the analytic model, and bandwidth/utilization for the report."""
    env = await setup(dut)
    rows = []
    shapes = [(64, 256, 64), (64, 64, 64), (32, 128, 32), (16, 256, 16), (8, 64, 8), (64, 256, env.dim)]
    for lat in (0, 20, 60):
        env.mem.configure(latency=(lat, lat))
        for M, K, N in shapes:
            j = env.random_job(M, K, N, pad=False, mode=(False, False), cross_4k=False)
            r = await env.run(j)
            rd_bytes = r["P_RD"] * env.dim
            n_out = int(os.environ.get("TPU_MAX_OUT_RD", "4"))
            model = golden.load_cycles(M, K, N, env.dim, lat, n_out)
            assert abs(r["P_LOAD"] - model) <= 0.03 * model + 8, (M, K, N, lat, n_out, r["P_LOAD"], model)
            rows.append({
                "dim": env.dim, "max_out_rd": int(os.environ.get("TPU_MAX_OUT_RD", "4")), "latency": lat,
                "M": M, "K": K, "N": N, "busy": r["P_BUSY"], "load": r["P_LOAD"], "compute": r["P_COMPUTE"],
                "store": r["P_STORE"], "model_compute": golden.compute_cycles(M, K, N, env.dim),
                "model_load": round(model), "model_load_err": round(r["P_LOAD"] / model - 1, 4),
                "mac_util": round(golden.mac_utilization(M, K, N, env.dim, r["P_BUSY"]), 4),
                "compute_util": round(golden.mac_utilization(M, K, N, env.dim, r["P_COMPUTE"]), 4),
                "rd_bytes_per_cycle_load": round(rd_bytes / r["P_LOAD"], 3),
                "first_beat_latency": min(b.t_first - b.t_accept for b in r["reads"]),
            })
    out = env.results_dir / f"perf_dim{env.dim}_out{rows[0]['max_out_rd']}.json"
    out.write_text(json.dumps(rows, indent=1))
    env.finish("perf")
