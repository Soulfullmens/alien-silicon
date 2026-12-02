# aliensilicon/cost

**Track:** Shared core · **v1 built:** Week 3 · **v2:** Weeks 4–5

Cost model v1, analytical (§11.1): `estimate(kernel_or_program, chip, dims)` returns cycles plus a
breakdown (per-unit and per-memory-level clocks on the slowest SM, work and bytes, occupancy,
registers, SMEM, flags). The exact counting rules are in the module docstring. In short:

- scalar index math is evaluated exactly with the interpreter's own functions, so copy sizes and
  per-CTA differences are exact; values that depend on data are treated conservatively;
- tile ops are issued in whole warps; `mma` is padded to the chip's best MMA shape, or falls back to
  the FMA pipe (flag `mma_fallback`) when the chip's MMA does not take the dtypes;
- GMEM traffic is counted in 32-byte sectors; DRAM sees unique bytes when the footprint fits in L2;
- `T = T_overlap + (1 − overlap)·(T_serial − T_overlap) + launch overhead + one GMEM latency`.

`check_fits` raises `CostError` when a kernel cannot launch on the chip (SMEM, TMEM, threads, dtypes,
MUFU ops, async copy). The judge runs it before the hidden tests.

v1 ignores bank conflicts, latency chains, async pipelining and barrier cost. v2 (list scheduler with
per-unit queues, §11.2) adds them.

CLI: `aliensilicon profile kernel.py --task w1 --chip t4-guess`.
