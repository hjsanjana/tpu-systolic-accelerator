#!/usr/bin/env python3
"""Generic-gate synthesis with Yosys (no technology library): proves the RTL is
synthesizable and gives relative size. Writes results/synthesis.json."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RTL = ["pe.sv", "mxu.sv", "requant.sv", "axi_rd_dma.sv", "axi_wr_dma.sv", "tpu_top.sv"]

JOBS = [
    ("mxu", {"DIM": 4}, "systolic array 4x4"),
    ("mxu", {"DIM": 8}, "systolic array 8x8"),
    ("mxu", {"DIM": 16}, "systolic array 16x16"),
    ("tpu_top", {"DIM": 4, "M_MAX": 16, "K_MAX": 32, "N_MAX": 16},
     "whole accelerator, DIM=4, small buffers (buffers become flops; SRAM macros in a real flow)"),
]


def synth(top: str, params: dict) -> dict:
    files = " ".join(str(ROOT / "rtl" / f) for f in RTL)
    chparam = " ".join(f"-set {k} {v}" for k, v in params.items())
    script = f"read_verilog -sv -DSYNTHESIS {files}\nchparam {chparam} {top}\nsynth -top {top} -flatten\nstat\n"
    with tempfile.TemporaryDirectory() as d:
        ys = Path(d) / "s.ys"
        ys.write_text(script)
        log = Path(d) / "y.log"
        subprocess.run(["yosys", "-q", "-l", str(log), str(ys)], check=True, capture_output=True)
        text = log.read_text()
    stat = text[text.rindex("Printing statistics"):]
    cells = int(re.search(r"Number of cells:\s+(\d+)", stat).group(1))
    flops = sum(int(n) for n in re.findall(r"\$_\w*DFF\w*\s+(\d+)", stat))
    mems = int(re.search(r"Number of memories:\s+(\d+)", stat).group(1))
    return {"cells": cells, "flops": flops, "memories": mems}


def main() -> int:
    out = []
    for top, params, note in JOBS:
        s = synth(top, params)
        out.append({"design": f"{top} {params}", "note": note, **s})
        print(out[-1], flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "synthesis.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
