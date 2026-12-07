#!/usr/bin/env python3
"""Build the accelerator with Verilator and run the cocotb tests.

  scripts/sim.py run [--dim 8] [--max-out-rd 4] [--tests a,b] [--jobs N] [--seed S]
  scripts/sim.py regress            all tests at DIM=8, a DIM=4 build, perf sweeps; writes results/
  scripts/sim.py perf               only the performance sweep (MAX_OUT_RD = 1, 2, 4)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RTL = ["pe.sv", "mxu.sv", "requant.sv", "axi_rd_dma.sv", "axi_wr_dma.sv", "tpu_top.sv"]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "tb"))      # the runner passes sys.path to the simulator as PYTHONPATH


def sources(rtl_dir: Path) -> list[Path]:
    return [rtl_dir / f for f in RTL] + [ROOT / "sva" / "axi4_master_checker.sv", ROOT / "tb" / "tb_top.sv"]


def build(dim: int = 8, max_out_rd: int = 4, rtl_dir: Path | None = None, build_dir: Path | None = None,
          quiet: bool = False):
    from cocotb_tools.runner import get_runner
    rtl_dir = rtl_dir or ROOT / "rtl"
    build_dir = build_dir or ROOT / "sim_build" / f"dim{dim}_out{max_out_rd}"
    runner = get_runner("verilator")
    runner.build(
        sources=sources(rtl_dir), hdl_toplevel="tb_top",
        parameters={"DIM": dim, "MAX_OUT_RD": max_out_rd},
        build_args=["--assert", "--x-assign", "unique", "--x-initial", "unique", "-Wno-fatal",
                    "-Wno-UNUSEDSIGNAL", "-Wno-UNUSEDPARAM", "-O2", "--build-jobs", "1"],
        build_dir=build_dir, always=False,
        log_file=build_dir / "build.log" if quiet else None,
    )
    return runner, build_dir


def run(runner, build_dir: Path, tests: list[str] | None = None, jobs: int = 12, seed: int = 1,
        results: Path = RESULTS, max_out_rd: int = 4, quiet: bool = False) -> dict:
    results.mkdir(parents=True, exist_ok=True)
    xml = build_dir / "results.xml"
    if xml.exists():
        xml.unlink()
    env = {"TPU_JOBS": str(jobs), "TPU_SEED": str(seed), "TPU_RESULTS": str(results),
           "TPU_MAX_OUT_RD": str(max_out_rd)}
    try:
        runner.test(test_module="test_tpu", hdl_toplevel="tb_top", testcase=tests, build_dir=build_dir,
                    test_dir=build_dir, extra_env=env, results_xml=str(xml), seed=seed,
                    log_file=build_dir / "sim.log" if quiet else None)
    except (SystemExit, RuntimeError):
        pass          # a failing assertion stops the simulator; results.xml (or its absence) tells the story
    return parse(xml)


def parse(xml: Path) -> dict:
    out = {"passed": [], "failed": []}
    if not xml.exists():
        out["failed"].append("simulation crashed (no results.xml)")
        return out
    for tc in ET.parse(xml).getroot().iter("testcase"):
        bad = tc.find("failure") is not None or tc.find("error") is not None
        (out["failed"] if bad else out["passed"]).append(tc.get("name"))
    return out


def regress(args) -> int:
    if RESULTS.exists():
        for f in RESULTS.glob("coverage.json"):
            f.unlink()
    summary = {}
    r8, b8 = build(8, 4)
    summary["dim8"] = run(r8, b8, jobs=args.jobs, seed=args.seed)
    smoke = ["test_csrs", "test_identity_and_known_values", "test_random_jobs",
             "test_axi_backpressure_and_latency", "test_reset_recovery"]
    for dim in (4, 16):
        r, b = build(dim, 4)
        summary[f"dim{dim}"] = run(r, b, smoke, jobs=max(4, args.jobs // 2), seed=args.seed + dim)
    summary["perf"] = perf(args)
    (RESULTS / "regression.json").write_text(json.dumps(summary, indent=1))
    failed = [f"{k}: {t}" for k, v in summary.items() for t in v["failed"]]
    print(json.dumps(summary, indent=1))
    return 1 if failed else 0


def perf(args) -> dict:
    out = {"passed": [], "failed": []}
    for n in (1, 2, 4):
        r, b = build(8, n)
        res = run(r, b, ["test_performance"], seed=args.seed, max_out_rd=n)
        out["passed"] += [f"{t} (MAX_OUT_RD={n})" for t in res["passed"]]
        out["failed"] += [f"{t} (MAX_OUT_RD={n})" for t in res["failed"]]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "regress", "perf"])
    ap.add_argument("--dim", type=int, default=8)
    ap.add_argument("--max-out-rd", type=int, default=4)
    ap.add_argument("--tests")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "regress":
        return regress(a)
    if a.cmd == "perf":
        res = perf(a)
        print(res)
        return 1 if res["failed"] else 0
    r, b = build(a.dim, a.max_out_rd)
    res = run(r, b, a.tests.split(",") if a.tests else None, a.jobs, a.seed, max_out_rd=a.max_out_rd)
    print(json.dumps(res, indent=1))
    return 1 if res["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
