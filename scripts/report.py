#!/usr/bin/env python3
"""Charts and a Markdown summary from results/*.json (performance, coverage, mutations)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tb"))
import golden  # noqa: E402

RES = ROOT / "results"
FIG = RES / "figures"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlesize": 10, "axes.titlelocation": "left",
                     "axes.titlecolor": TEXT, "legend.frameon": False})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def load_perf() -> list[dict]:
    rows = []
    for f in sorted(RES.glob("perf_dim*_out*.json")):
        rows += json.loads(f.read_text())
    return rows


def fig_time_split(rows):
    """Where the cycles go for each shape (MAX_OUT_RD=4), at zero and 60-cycle memory latency."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for ax, lat in zip(axes, (0, 60)):
        sel = [r for r in rows if r["max_out_rd"] == 4 and r["latency"] == lat]
        x = list(range(len(sel)))
        bottom = [0.0] * len(sel)
        for i, (k, name) in enumerate((("load", "load A and B (read DMA)"), ("compute", "systolic array"),
                                       ("store", "write C (write DMA)"))):
            v = [r[k] / r["busy"] * 100 for r in sel]
            ax.bar(x, v, bottom=bottom, color=SERIES[i], width=0.7, label=name, edgecolor="white", linewidth=1)
            bottom = [b + vv for b, vv in zip(bottom, v)]
        for xi, r in zip(x, sel):
            ax.text(xi, 101.5, f"{r['mac_util'] * 100:.0f}%", ha="center", fontsize=7, color=TEXT)
        ax.set_xticks(x, [f"M{r['M']}\nK{r['K']}\nN{r['N']}" for r in sel], fontsize=7)
        ax.set_title(f"memory latency {lat} cycles", fontsize=9)
        ax.set_ylim(0, 110)
        style(ax)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("% of job cycles")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.3), ncol=3, fontsize=8)
    fig.suptitle("Where the cycles go (number on top: overall MAC utilization)", x=0.01, y=1.04, ha="left", fontsize=10,
                 color=TEXT)
    fig.savefig(FIG / "time_split.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_dma(rows):
    """Load-phase read bandwidth vs memory latency, per number of outstanding reads (64x256x64)."""
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for i, n in enumerate((1, 2, 4)):
        pts = sorted((r["latency"], r["rd_bytes_per_cycle_load"]) for r in rows
                     if r["max_out_rd"] == n and (r["M"], r["K"], r["N"]) == (64, 256, 64))
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, color=SERIES[i], s=40, edgecolor="white", linewidth=1.5, zorder=3)
        lat = np.arange(0, 71)
        mb = [2 * 64 * 256 / golden.load_cycles(64, 256, 64, 8, int(l), n) for l in lat]
        ax.plot(lat, mb, color=SERIES[i], linewidth=1.2, linestyle="--", zorder=2)
        ax.annotate(f"{n} outstanding", (70, mb[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    ax.axhline(8, color=MUTED, linestyle="--", linewidth=1)
    ax.annotate("bus limit: 8 B/cycle", (0, 8), xytext=(2, 4), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xlabel("memory latency (cycles)")
    ax.set_ylabel("read bytes per cycle")
    ax.set_ylim(0, 9)
    ax.set_xlim(-2, 88)
    ax.set_title("Read DMA bandwidth vs. memory latency (64 x 256 x 64 job)\n"
                 "dots: RTL simulation; dashed: Little's-law model", fontsize=9)
    style(ax)
    fig.savefig(FIG / "dma_latency.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def table(rows, cols, heads=None):
    heads = heads or cols
    out = "| " + " | ".join(heads) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        out += "| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n"
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    md = ["# Results\n"]
    rows = load_perf()
    if rows:
        fig_time_split(rows)
        fig_dma(rows)
        md.append("## Performance (DIM = 8, cycle counts from the RTL's counters)\n")
        md.append("Compute cycles match the model `N/8 * K/8 * (8 + M + 15)` exactly on every job "
                  "(asserted by the testbench).\n")
        md.append("![time split](figures/time_split.png)\n\n![dma](figures/dma_latency.png)\n")
        md.append(table([r for r in rows if r["max_out_rd"] == 4],
                        ["latency", "M", "K", "N", "busy", "load", "compute", "store", "mac_util", "compute_util",
                         "rd_bytes_per_cycle_load"],
                        ["mem latency", "M", "K", "N", "cycles", "load", "compute", "store", "MAC util",
                         "MAC util (compute phase)", "read B/cycle (load)"]))
    cov = RES / "coverage.json"
    if cov.exists():
        c = json.loads(cov.read_text())
        total = sum(len(b) for b in c.values())
        hit = sum(1 for b in c.values() for n in b.values() if n)
        md.append(f"\n## Functional coverage: {hit}/{total} bins hit\n")
        md.append(table([{"group": g, "bins": ", ".join(f"{k} ({v})" for k, v in b.items())} for g, b in c.items()],
                        ["group", "bins"], ["group", "bins (hits)"]))
    mut = RES / "mutations.json"
    if mut.exists():
        m = json.loads(mut.read_text())
        k = sum(x["verdict"] == "KILLED" for x in m)
        md.append(f"\n## Seeded bugs: {k}/{len(m)} killed\n")
        md.append(table(m, ["id", "file", "bug", "verdict", "detected_by"]))
    syn = RES / "synthesis.json"
    if syn.exists():
        s = json.loads(syn.read_text())
        md.append("\n## Synthesis (Yosys, generic gates)\n")
        md.append(table(s, ["design", "cells", "flops", "note"]))
    (RES / "summary.md").write_text("\n".join(md))
    print(f"wrote {RES / 'summary.md'}")


if __name__ == "__main__":
    main()
