"""Zero-parameter cycle model from Nsight Compute counters (run 5, T4, W3 attention).

    python analysis/counter_model.py [analysis/results/ncu_t4_w3_run5.json]

cycles ≈ 2 · shared-memory wavefronts per SM  +  spill (local) bytes / DRAM bytes per cycle

Both constants come from the hardware, not from fitting these 7 kernels: 2 cycles per wavefront is ncu's own
L1/TEX peak (its L1/TEX % is exactly 2x its memory % on the shared-bound kernels), and DRAM bytes per cycle is
the T4's 320 GB/s at the 585 MHz clock ncu locks. This explains measured cycles from measured counters; it is
the target that cost model v2 must reach by *predicting* the counters from the IR and the compiled kernel.
"""
import json
import sys

from analysis.sim2real import spearman

SMS = 40
DRAM_B_PER_CLK = 320e9 / 585e6
CYCLES_PER_WAVEFRONT = 2.0


def main(path: str) -> None:
    data = json.load(open(path))
    col = {c: i for i, c in enumerate(data["columns"])}
    real, pred = [], []
    print(f"{'kernel':9} {'cycles':>11} {'smem':>11} {'spill':>11} {'pred':>11} {'err':>6} {'conflict%':>9}")
    for name, row in data["kernels"].items():
        smem = CYCLES_PER_WAVEFRONT * row[col["smem_wavefronts"]] / SMS
        spill = (row[col["local_ld_bytes"]] + row[col["local_st_bytes"]]) / DRAM_B_PER_CLK
        p, r = smem + spill, row[col["elapsed_cycles"]]
        conflict = 100 * row[col["smem_bank_conflicts"]] / row[col["smem_wavefronts"]]
        real.append(r)
        pred.append(p)
        print(f"{name:9} {r:11,.0f} {smem:11,.0f} {spill:11,.0f} {p:11,.0f} "
              f"{100 * (p / r - 1):+5.0f}% {conflict:8.0f}%")
    mape = sum(abs(p / r - 1) for p, r in zip(pred, real, strict=True)) / len(real)
    print(f"spearman {spearman(pred, real):.3f}   mean abs error {100 * mape:.1f}%")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "analysis/results/ncu_t4_w3_run5.json")
