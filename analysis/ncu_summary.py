"""Compact per-kernel table from an Nsight Compute CSV (`ncu --csv ... > ncu.csv`), short enough to paste.

    python analysis/ncu_summary.py analysis/results/ncu_t4_w3.csv [names printed by `sim2real.py once`]

ncu's CSV has one row per (launch, metric). We keep the metrics that say where cycles go: duration and
SM frequency, elapsed cycles, registers, achieved occupancy, how often a warp issues, and compute/memory
throughput as a share of peak.
"""
import csv
import sys
from collections import defaultdict

KEEP = ("Duration", "SM Frequency", "Elapsed Cycles", "Registers Per Thread", "Achieved Occupancy",
        "Theoretical Occupancy", "Warp Cycles Per Issued Instruction", "Issued Warp Per Scheduler",
        "Compute (SM) Throughput", "Memory Throughput", "L1/TEX Cache Throughput", "L2 Cache Throughput",
        "DRAM Throughput", "Local Memory Spilling Requests", "Block Limit Registers", "Block Limit Shared Mem")


def main(path: str) -> None:
    rows: dict[str, dict[str, str]] = defaultdict(dict)
    with open(path, newline="") as f:
        lines = [line for line in f if line.startswith('"')]  # skip ncu's own log lines
    for r in csv.DictReader(lines):
        name = r.get("Metric Name", "")
        if any(name.startswith(k) for k in KEEP):
            rows[r["ID"]][name] = f"{r.get('Metric Value', '')} {r.get('Metric Unit', '')}".strip()
    for i, (launch, metrics) in enumerate(sorted(rows.items(), key=lambda kv: int(kv[0]))):
        print(f"--- launch {i} (ncu id {launch})")
        for k in KEEP:
            for name, v in metrics.items():
                if name.startswith(k):
                    print(f"  {name}: {v}")


if __name__ == "__main__":
    main(sys.argv[1])
