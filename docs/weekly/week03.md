# Week 3 report: chips, cost model v1, physics bounds

Plan sections: §10 (chip schema and profiles), §11.1 (analytical cost model), §12 (physics bounds), §14.1 steps 2, 4 and 5. Decisions and open questions: [`decision_log.md`](../decision_log.md), 2026-12-02 entry.

## Done

| Item | Where | Check |
|---|---|---|
| Chip schema v1 (JSON Schema) and the §10.3 sanity rules | `aliensilicon/chips/schema.json`, `chips/__init__.py` | `tests/test_chips.py` (10 broken chips rejected) |
| Profiles `t4-guess`, `blackwell-like-guess`, `balanced-guess` | `aliensilicon/chips/profiles/` | balanced differs from blackwell-like only in MUFU and SMEM bandwidth |
| Chip-driven numerics (`mufu.ulp_error`, `mma.k_chunk`) | `chips.numerics`, `judge.evaluate(chip=…)` | all baselines pass on every chip |
| Cost model v1 | `aliensilicon/cost/` | `tests/test_cost.py`: exact GEMM flops and bytes, L2 rule, occupancy, register live ranges, spills, MMA fallback, branches, programs |
| Physics bounds (memory: hard; compute: exact LP, soft) | `aliensilicon/physics/` | `tests/test_physics.py`; no baseline violates or is flagged on any chip or shape |
| Judge steps: resources → tests → timing → physics | `judge/__init__.py` | `tests/test_judge_chip.py` |
| Timing shape per task, plus one correctness test there | `aliensilicon/tasks/` | a kernel that cheats only at the timing shape is caught |
| CLI `run`, `profile`, `chips list/show/validate`, `judge --chip` | `aliensilicon/cli.py` | `tests/test_cli.py` |
| §9 done-check: layernorm vs float64 (the one missing item) | `tests/test_interp.py` | passes with 2-ulp MUFU error |

211 tests pass (140 last week). Judge mutation score: 71/71.

## Findings

1. **The W3 naive baseline could not launch on a T4.** K and V in separate SMEM buffers need 66 KB at seq 256; a T4 CTA gets 48 KB. Fixed by reusing one buffer (with the barrier the race checker requires).
2. **At the test shapes, timing is all launch overhead.** Every baseline came out at 4,700–7,200 cycles, ~90% fixed cost. Hence the separate timing shape.
3. **The cost model's own scalar evaluator was an attack surface** (red team C2), now closed by reusing the interpreter's functions.

## Baselines at the timing shape

| Task (timing shape) | Chip | Cycles | µs | Bottleneck | Lower bound | frac_lb |
|---|---|---|---|---|---|---|
| W1 (M=768,N=768,K=512) | t4-guess | 39,058 | 26.0 | L2 | 12,923 (memory) | 0.331 |
| W1 (M=768,N=768,K=512) | blackwell-like-guess | 8,254 | 4.5 | L2 | 637 (memory) | 0.077 |
| W1 (M=768,N=768,K=512) | balanced-guess | 7,534 | 4.1 | L2 | 637 (memory) | 0.084 |
| W2 (rows=512,cols=2048) | t4-guess | 24,642 | 16.4 | GMEM | 19,692 (memory) | 0.799 |
| W2 (rows=512,cols=2048) | blackwell-like-guess | 6,407 | 3.5 | GMEM | 970 (memory) | 0.151 |
| W2 (rows=512,cols=2048) | balanced-guess | 6,178 | 3.3 | GMEM | 970 (memory) | 0.157 |
| W3 (seq=256) | t4-guess | 8,989 | 6.0 | REDUCE | 615 (memory) | 0.068 |
| W3 (seq=256) | blackwell-like-guess | 7,207 | 3.9 | REDUCE | 30 (memory) | 0.004 |
| W3 (seq=256) | balanced-guess | 6,697 | 3.6 | REDUCE | 30 (memory) | 0.005 |

These are v1 numbers on guessed profiles. They show the model behaves sensibly (W2 is memory-bound, the
naive W3 pays for its CTA-wide reductions, balanced is never slower than blackwell-like), not what real
chips do. Calibration comes in Weeks 8–10.

## Needs your decision

See decision log 2026-12-02 item 9: (a) fixed launch cost in `frac_lb`/`frac_opt`, (b) which W3 baseline
allows larger timing shapes, (c) the softmax small-probability question, still open from round 1.

## Next (Weeks 4–5)

Cost model v2 (§11.2): per-CTA dependency graph, per-unit queues with latency and throughput, async copy
engine, barriers, bank conflicts for any bank count, interleaved resident CTAs, and a per-unit trace for
the agent. v1 stays as the fast first-pass estimate.
