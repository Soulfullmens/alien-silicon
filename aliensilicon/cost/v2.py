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
v2.2 (`spill_rule="l1"`, the default, written down on 2026-12-19 before its own pre-registered test): spills
whose per-SM footprint fits in the L1 left beside the shared-memory carve-out cost nothing beyond their
instructions; the rest go to L2 at a fixed 573 GB/s (measured), so their per-cycle cost grows with the clock.
v2.1 charged L2 per clock at a rate measured at 585 MHz and predicted the W1 baseline 36% too fast.
v2.3 (2026-12-21, before its own pre-registered test): the on-SM terms are spread over min(grid, SMs) SMs, not
all of them; v2.2 treated a 16-CTA attention grid as if it used all 40 SMs.
Compulsory bytes are the kernel's inputs and outputs read or written once. The formula was fixed
on 2026-12-16 from Nsight Compute counters of the W3 kernels, then tested on the held-out W1 GEMMs and W2
softmaxes (analysis/cost_v2.py).

It applies only where the chip is a real GPU the compiler targets (`ptx_arch`); procedurally generated chips
keep v1.
"""
from __future__ import annotations

import math
from typing import Any

MODEL = "v2.3-compiled"
VALIDATED_ARCHS = frozenset({75})  # sm_75 (T4): pre-registered fresh test passed 2026-12-19. sm_80+ adds tensor
# cores (HMMA), which v2 has no term for yet, so those chips stay on v1 until one is measured.


def supports(chip: dict[str, Any]) -> bool:
    return chip.get("ptx_arch") in VALIDATED_ARCHS


def compulsory_bytes(task: Any, shape: dict[str, int]) -> int:
    """Bytes every correct kernel must move at least once: all inputs read and all outputs written (f16)."""
    total = 0
    for dims in (*task.inputs.values(), *task.outputs.values()):
        n = 1
        for d in dims:
            n *= shape[d] if isinstance(d, str) else d
        total += 2 * n
    return total


def max_regs_for(chip: dict[str, Any]) -> int | None:
    """Register cap to compile with: None when the chip allows the hardware maximum, so the offline compile is
    the one a real launch makes (passing maxnreg=255 changes Triton's choices)."""
    return None if chip["max_regs_per_thread"] >= 255 else chip["max_regs_per_thread"]


def estimate_kernel(kernel: Any, chip: dict[str, Any], task: Any, shape: dict[str, int]) -> dict[str, Any]:
    """v2.1 cost record for an IR kernel at `shape` (compiles it; needs Triton). Raises on kernels the lowering
    does not support (backends.triton.lower.NotLowerable) or compiler failures; callers decide what that means."""
    from backends.triton.lower import counters

    dims = task.dims(shape) | shape
    c = counters(kernel, dims, arch=chip["ptx_arch"], max_regs=max_regs_for(chip))
    e = estimate_compiled(c, chip, compulsory_bytes(task, shape))
    return {"model": MODEL, "kernel_cycles": e["cycles"], "cycles": e["cycles"] + chip["launch_overhead_clk"],
            "bottleneck": e["bottleneck"], "terms_clk": e["terms"], "bank_conflict_share": e["bank_conflict_share"],
            "spill_bytes": e["spill_bytes"], "spill_dram_share": e["spill_dram_share"],
            "resources": {"regs_per_thread": c["regs"], "stack_bytes_per_thread": c["stack_bytes"],
                          "smem_bytes_per_cta": c["smem_bytes"]},
            "resident_ctas": resident_ctas(c, chip), "unknown_smem_accesses": c["unknown_smem"]}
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


# v2.2 (`spill_rule="l1"`), written down on 2026-12-19 before its pre-registered T4 test. Per arch: the unified
# L1/shared array and its shared-memory carve-outs (Turing tuning guide: 96 KB, 32 or 64 KB shared), and the L2
# bandwidth in bytes per second, measured on the T4 (analysis/results/real_t4_fresh.json: 573 GB/s).
L1_UNIFIED = {75: (98304, (32768, 65536))}
L2_GB_S = {75: 573.0}


def l1_free_bytes(c: dict[str, Any], chip: dict[str, Any]) -> int:
    """L1 left after the smallest shared-memory carve-out that holds the resident CTAs' shared memory."""
    total, carveouts = L1_UNIFIED[chip["ptx_arch"]]
    need = c["smem_bytes"] * resident_ctas(c, chip)
    return total - next((x for x in carveouts if x >= need), carveouts[-1])


def spills_fit_l1(c: dict[str, Any], chip: dict[str, Any]) -> bool:
    return c["stack_bytes"] * c["threads_per_cta"] * resident_ctas(c, chip) <= l1_free_bytes(c, chip)


def estimate_compiled(c: dict[str, Any], chip: dict[str, Any], compulsory_bytes: float = 0.0,
                      clock_ghz: float | None = None, spill_rule: str = "l1",
                      l2_gb_s: float | None = None) -> dict[str, Any]:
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
    cached = spill_rule in ("cache", "l1") and "stack_bytes" in c
    share = dram_share_of_spills(c, chip) if cached else 1.0
    spill = c["local_bytes"]
    if spill_rule == "l1" and cached and spills_fit_l1(c, chip):
        spill = 0.0  # served by L1; the reload instructions are already in `issue`
    dram_bytes = spill * share + compulsory_bytes
    dram = dram_bytes / (chip["gmem_bw_bytes_per_clk"] * chip["clock_ghz"] / clock)
    if spill_rule == "l1":  # L2 bandwidth is fixed in bytes per second, like DRAM
        l2 = spill * (1 - share) / ((l2_gb_s or L2_GB_S[chip["ptx_arch"]]) / clock)
    else:
        l2 = spill * (1 - share) / chip["l2_bw_bytes_per_clk"]
    # v2.3: a grid smaller than the SM count leaves SMs idle; the on-SM work runs on min(grid, SMs) of them
    busy = max(1.0, sms / c["ctas"]) if c.get("ctas") else 1.0
    terms = {"issue": issue * busy, "fma": fma * busy, "smem": smem * busy}
    core = max(terms.values())
    cycles = core + l2 + dram
    return {"model": MODEL, "cycles": cycles, "us": cycles / (clock * 1e3), "clock_ghz": clock,
            "terms": terms | {"l2": l2, "dram": dram}, "spill_rule": spill_rule, "spill_dram_share": share,
            "spills_in_l1": spill == 0.0 and c["local_bytes"] > 0,
            "bottleneck": max(terms, key=terms.get) if core >= max(l2, dram) else "l2" if l2 > dram else "dram",
            "dram_bytes": dram_bytes, "spill_bytes": c["local_bytes"],
            "bank_conflict_share": 1 - c["smem_ideal"] / c["smem_wavefronts"] if c["smem_wavefronts"] else 0.0}
