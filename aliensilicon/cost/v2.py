"""Cost model v2: cycles from the compiled kernel's dynamic counts (compiler in the loop).

    from backends.triton.lower import counters
    est = estimate_compiled(counters(kernel, dims, arch=chip["ptx_arch"]), chip, compulsory_bytes)

v1 predicts what a kernel does from the IR alone. On a real T4 that missed the two things that set the time of
every W3 attention kernel: shared-memory bank conflicts (61-79% of shared accesses) and register spills. Both
depend on the compiler, so v2 reads them from the compiled code (backends/triton/sass.py) and only turns counts
into time here. Every rate is a chip parameter; nothing is fitted to the kernels it is scored on.

    issue  = instructions / (4 schedulers x SMs)               one warp instruction per scheduler per cycle
    fma    = FP32/FP16 pipe warp instructions x warp size / FMA lanes per SM / SMs
    smem   = shared wavefronts x 128 bytes / shared bandwidth per SM / SMs
    core   = max(issue, fma, smem)                              the busiest on-SM pipe
    dram   = (spill bytes to DRAM + compulsory bytes) / DRAM bandwidth
    l2     = spill bytes kept in L2 / L2 bandwidth
    cycles = core + l2 + dram

Spill traffic is added, not overlapped: a spilled value is reloaded right before it is used, so the warp
waits for it. Where spills go (v2.1, `spill_rule="cache"`, written down on 2026-12-17 before the fresh T4 test):
the spill footprint is stack bytes per thread x resident threads per SM x SMs; the part that fits in L2 stays
there and the rest goes to DRAM (share to DRAM = 1 - L2 bytes / footprint). v2 (`spill_rule="dram"`) sent every
spill to DRAM and predicted W1 kernels with small spills 1.4-2.6x too slow.
Compulsory bytes are the kernel's inputs and outputs read or written once. The formula was fixed
on 2026-12-16 from Nsight Compute counters of the W3 kernels, then tested on the held-out W1 GEMMs and W2
softmaxes (analysis/cost_v2.py).

It applies only where the chip is a real GPU the compiler targets (`ptx_arch`); procedurally generated chips
keep v1.
"""
from __future__ import annotations

import math
from typing import Any

MODEL = "v2.1-compiled"
SCHEDULERS_PER_SM = 4  # NVIDIA SMs since Maxwell
WAVEFRONT_BYTES = 128  # 32 banks x 4 bytes
FP32_PIPE = ("FFMA", "FADD", "FMUL")
FP16_PIPE = ("HFMA2", "HADD2", "HMUL2")


def resident_ctas(c: dict[str, Any], chip: dict[str, Any]) -> int:
    """CTAs per SM, limited by threads, registers, shared memory, the CTA cap and the grid itself."""
    threads = c["threads_per_cta"]
    lim = [chip["max_ctas_per_sm"], chip["max_threads_per_sm"] // threads,
           chip["regs_per_sm"] // max(1, c["regs"] * threads), math.ceil(c["ctas"] / chip["num_sm"])]
    if c["smem_bytes"]:
        lim.append(chip["smem_per_sm_bytes"] // c["smem_bytes"])
    return max(1, min(lim))


def dram_share_of_spills(c: dict[str, Any], chip: dict[str, Any]) -> float:
    footprint = c["stack_bytes"] * c["threads_per_cta"] * resident_ctas(c, chip) * chip["num_sm"]
    return 0.0 if footprint <= chip["l2_bytes"] else 1.0 - chip["l2_bytes"] / footprint


def estimate_compiled(c: dict[str, Any], chip: dict[str, Any], compulsory_bytes: float = 0.0,
                      clock_ghz: float | None = None, spill_rule: str = "cache") -> dict[str, Any]:
    """Cycles at `clock_ghz` (default: the chip's clock) for whole-launch counts `c` (lower.counters).
    DRAM bandwidth is fixed in bytes per second, so its share of the cycles grows with the SM clock."""
    sms = chip["num_sm"]
    ws = chip["warp_size"]
    inst = c["inst"]
    issue = c["inst_total"] / (SCHEDULERS_PER_SM * sms)
    fma = (sum(inst.get(o, 0) for o in FP32_PIPE) * ws / chip["fma"]["f32_ops_per_clk_per_sm"]
           + sum(inst.get(o, 0) for o in FP16_PIPE) * 2 * ws / chip["fma"]["f16_ops_per_clk_per_sm"]) / sms
    smem = c["smem_wavefronts"] * WAVEFRONT_BYTES / chip["smem_read_bw_bytes_per_clk_per_sm"] / sms
    clock = clock_ghz or chip["clock_ghz"]
    share = dram_share_of_spills(c, chip) if spill_rule == "cache" and "stack_bytes" in c else 1.0
    dram_bytes = c["local_bytes"] * share + compulsory_bytes
    dram = dram_bytes / (chip["gmem_bw_bytes_per_clk"] * chip["clock_ghz"] / clock)
    l2 = c["local_bytes"] * (1 - share) / chip["l2_bw_bytes_per_clk"]
    terms = {"issue": issue, "fma": fma, "smem": smem}
    core = max(terms.values())
    cycles = core + l2 + dram
    return {"model": MODEL, "cycles": cycles, "us": cycles / (clock * 1e3), "clock_ghz": clock,
            "terms": terms | {"l2": l2, "dram": dram}, "spill_rule": spill_rule, "spill_dram_share": share,
            "bottleneck": max(terms, key=terms.get) if core >= max(l2, dram) else "l2" if l2 > dram else "dram",
            "dram_bytes": dram_bytes, "spill_bytes": c["local_bytes"],
            "bank_conflict_share": 1 - c["smem_ideal"] / c["smem_wavefronts"] if c["smem_wavefronts"] else 0.0}
