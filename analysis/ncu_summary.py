"""Compact per-kernel table from an Nsight Compute CSV (`ncu --csv ... > ncu.csv`), short enough to paste.

    python analysis/ncu_summary.py analysis/results/ncu_t4_w3.csv [names printed by `sim2real.py once`]

ncu's CSV has one row per (launch, metric). We keep the metrics that say where cycles go: duration and
SM frequency, elapsed cycles, registers, achieved occupancy, how often a warp issues, and compute/memory
throughput as a share of peak. With `--metrics` it prints the extra counters to collect (stall reasons,
shared-memory wavefronts and bank conflicts, spill bytes):

    ncu --csv --section SpeedOfLight --section Occupancy --section LaunchStats --section SchedulerStats \
        --metrics "$(python analysis/ncu_summary.py --metrics)" python analysis/sim2real.py once --task w3 > ncu.csv
"""
import csv
import sys
from collections import defaultdict

# Raw counters collected with --metrics (see RAW): stall reasons per issued instruction, shared-memory
# wavefronts and bank conflicts, local-memory (spill) traffic, instructions and elapsed cycles.
RAW = ("smsp__average_warps_issue_stalled_", "l1tex__data_pipe_lsu_wavefronts_mem_shared",
       "l1tex__data_bank_conflicts_pipe_lsu_mem_shared", "l1tex__t_bytes_pipe_lsu_mem_local", "smsp__inst_executed.sum",
       "sm__cycles_elapsed.avg", "launch__registers_per_thread")
METRICS = ",".join([
    "regex:smsp__average_warps_issue_stalled_.*_per_issue_active\\.ratio",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum", "l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum",
    "smsp__inst_executed.sum", "sm__cycles_elapsed.avg", "launch__registers_per_thread"])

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
        if any(name.startswith(k) for k in KEEP + RAW):
            rows[r["ID"]][name] = f"{r.get('Metric Value', '')} {r.get('Metric Unit', '')}".strip()
    for i, (launch, metrics) in enumerate(sorted(rows.items(), key=lambda kv: int(kv[0]))):
        print(f"--- launch {i} (ncu id {launch})")
        for k in KEEP + RAW:
            for name, v in metrics.items():
                if not name.startswith(k):
                    continue
                if k == RAW[0]:  # stall reasons: print only the ones that matter (>= 0.5 cycles per instruction)
                    try:
                        if float(v.split()[0].replace(",", "")) < 0.5:
                            continue
                    except ValueError:
                        continue
                    name = "stall " + name[len(k):].replace("_per_issue_active.ratio", "")
                print(f"  {name}: {v}")


if __name__ == "__main__":
    if sys.argv[1] == "--metrics":
        print(METRICS)  # for: ncu --metrics "$(python analysis/ncu_summary.py --metrics)" ...
    else:
        main(sys.argv[1])
