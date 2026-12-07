"""pytest entry points: build the RTL with Verilator and run the cocotb regression.

    pytest -q                      DIM=8 full regression + DIM=4 and DIM=16 smoke
    TPU_JOBS=40 pytest -q          more random jobs per test
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import sim  # noqa: E402

JOBS = int(os.environ.get("TPU_JOBS", "12"))
SEED = int(os.environ.get("TPU_SEED", "1"))
SMOKE = ["test_csrs", "test_identity_and_known_values", "test_random_jobs", "test_reset_recovery"]


def _run(dim, tests=None, jobs=JOBS, out=4):
    runner, build_dir = sim.build(dim, out, quiet=True)
    # coverage and perf files go next to the build, not into results/
    res = sim.run(runner, build_dir, tests, jobs=jobs, seed=SEED, max_out_rd=out, quiet=True,
                  results=build_dir / "results")
    assert not res["failed"], f"failed: {res['failed']} (log: {build_dir / 'sim.log'})"
    return res


def test_dim8_full_regression():
    res = _run(8)
    assert len(res["passed"]) >= 10


@pytest.mark.parametrize("dim", [4, 16])
def test_other_array_sizes(dim):
    _run(dim, SMOKE, jobs=max(4, JOBS // 2))


def test_single_outstanding_read():
    """MAX_OUT_RD = 1 once hid a [-1:0] pointer bug; keep it in the regression."""
    _run(8, ["test_random_jobs", "test_axi_backpressure_and_latency"], jobs=4, out=1)
