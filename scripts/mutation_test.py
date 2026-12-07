#!/usr/bin/env python3
"""Seeded-bug campaign: apply each mutation in bugs/mutations.json to a copy of
rtl/, build it, run the regression, and record what caught it.

A mutant is KILLED if any test fails. The detector is recorded from the logs:
SVA (an AXI protocol property fired), RTL assertion (an internal check fired),
or the testbench check that raised (golden model, stray write, status, perf
counter). The unmutated design must pass first.

  scripts/mutation_test.py [--only id1,id2] [--jobs N]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import sim  # noqa: E402


def detector(log: str) -> str:
    m = re.search(r"Assertion failed in [\w.]*u_axi_chk\.(\w+)", log)
    if m:
        return f"SVA {m.group(1)}"
    m = re.search(r"%Error: [\w/.]+:\d+: (?:Assertion failed in )?([\w.]+)?.*?(tpu: [^\n]+|axi_\w+: [^\n]+)", log)
    if m:
        return f"RTL assertion ({m.group(2).strip()})"
    for pat, name in (("stray write", "stray-write check"), ("wrong outputs", "golden model"),
                      ("error code", "status check"), ("P_RD|P_WR|P_COMPUTE", "perf-counter check"),
                      ("rejected job|touched the bus", "status check"), ("WLAST|W beat", "AXI memory model"),
                      ("status 0x|did not clear", "status check"), ("TimeoutError|no interrupt", "hang (timeout)")):
        if re.search(pat, log):
            return name
    return "test failure"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    muts = json.loads((ROOT / "bugs" / "mutations.json").read_text())
    if a.only:
        keep = set(a.only.split(","))
        muts = [m for m in muts if m["id"] in keep]
    work = ROOT / "sim_build" / "mutants"
    work.mkdir(parents=True, exist_ok=True)
    results = []

    t0 = time.time()
    r, b = sim.build(8, 4, build_dir=work / "golden", quiet=True)
    base = sim.run(r, b, jobs=a.jobs, results=work / "golden_results", quiet=True)
    print(f"{'unmutated':22s} {'PASS' if not base['failed'] else 'FAIL'} {base['failed']}", flush=True)
    if base["failed"]:
        return 1

    for m in muts:
        rtl = work / m["id"] / "rtl"
        if rtl.exists():
            shutil.rmtree(rtl)
        shutil.copytree(ROOT / "rtl", rtl)
        src = (rtl / m["file"]).read_text()
        if src.count(m["find"]) != 1:
            print(f"{m['id']:22s} PATCH DOES NOT APPLY", flush=True)
            results.append({**m, "verdict": "NOT APPLIED"})
            continue
        (rtl / m["file"]).write_text(src.replace(m["find"], m["replace"]))
        try:
            r, b = sim.build(8, 4, rtl_dir=rtl, build_dir=work / m["id"] / "build", quiet=True)
        except Exception as e:  # noqa: BLE001
            results.append({**m, "verdict": "BUILD FAILED", "detail": str(e)[:200]})
            print(f"{m['id']:22s} BUILD FAILED", flush=True)
            continue
        res = sim.run(r, b, jobs=a.jobs, results=work / m["id"] / "results", quiet=True)
        log = (b / "sim.log").read_text(errors="replace") if (b / "sim.log").exists() else ""
        killed = bool(res["failed"])
        det = detector(log) if killed else "-"
        results.append({"id": m["id"], "file": m["file"], "bug": m["bug"], "expect": m["expect"],
                        "verdict": "KILLED" if killed else "SURVIVED", "detected_by": det,
                        "failing_tests": res["failed"]})
        print(f"{m['id']:22s} {'KILLED' if killed else 'SURVIVED':9s} {det:45s} {len(res['failed'])} tests failed",
              flush=True)
    out = ROOT / "results" / "mutations.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    k = sum(x["verdict"] == "KILLED" for x in results)
    print(f"{k}/{len(results)} killed in {time.time() - t0:.0f} s -> {out}")
    return 0 if k == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
