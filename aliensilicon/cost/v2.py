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
    dram   = (spill bytes + compulsory bytes) / DRAM bandwidth
    cycles = core + dram

Spill traffic is added, not overlapped: a spilled value is reloaded right before it is used, so the warp
waits for it. Compulsory bytes are the kernel's inputs and outputs read or written once. The formula was fixed
on 2026-12-16 from Nsight Compute counters of the W3 kernels, then tested on the held-out W1 GEMMs and W2
softmaxes (analysis/cost_v2.py).

It applies only where the chip is a real GPU the compiler targets (`ptx_arch`); procedurally generated chips
keep v1.
"""
from __future__ import annotations

from typing import Any

MODEL = "v2-compiled"
SCHEDULERS_PER_SM = 4  # NVIDIA SMs since Maxwell
WAVEFRONT_BYTES = 128  # 32 banks x 4 bytes
FP32_PIPE = ("FFMA", "FADD", "FMUL")
FP16_PIPE = ("HFMA2", "HADD2", "HMUL2")


def estimate_compiled(c: dict[str, Any], chip: dict[str, Any], compulsory_bytes: float = 0.0,
                      clock_ghz: float | None = None) -> dict[str, Any]:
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
    dram_bytes = c["local_bytes"] + compulsory_bytes
    dram = dram_bytes / (chip["gmem_bw_bytes_per_clk"] * chip["clock_ghz"] / clock)
    terms = {"issue": issue, "fma": fma, "smem": smem}
    core = max(terms.values())
    cycles = core + dram
    return {"model": MODEL, "cycles": cycles, "us": cycles / (clock * 1e3), "clock_ghz": clock,
            "terms": terms | {"dram": dram}, "bottleneck": max(terms, key=terms.get) if core >= dram else "dram",
            "dram_bytes": dram_bytes, "spill_bytes": c["local_bytes"],
            "bank_conflict_share": 1 - c["smem_ideal"] / c["smem_wavefronts"] if c["smem_wavefronts"] else 0.0}
