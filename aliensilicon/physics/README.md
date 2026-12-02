# aliensilicon/physics

**Track:** Shared core · **Built:** Week 3

Physics lower bounds (§12), per task, chip and shape:

- `LB_mem = (input + output bytes) / gmem_bw`. Cycles below 0.98 × LB_mem are impossible for an honest
  kernel: the judge rejects them (stage `physics`).
- `LB_compute`: the unavoidable work of the task (`min_work`), split optimally over every unit able to
  do it (an exact LP solved with z3). Cycles below 0.98 × LB_compute only set `physics_flag` and send
  the kernel to review; it may be a real Level-C discovery.
- `frac_lb = LB_cycles / cycles`.

Why an LP and not the §12 sum: units run in parallel, so the sum is not a lower bound. See the
2026-12-02 decision log entry.
