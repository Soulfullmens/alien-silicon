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

215 tests pass (140 last week). Judge mutation score: 105/105 (1 declared equivalent mutant excluded).

## Findings

1. **The Week 2 W3 baseline could not launch on a T4.** K and V in separate SMEM buffers need 66 KB at seq 256; a T4 CTA gets 48 KB. It is now a three-pass streaming kernel (18 KB at any length), timed at seq 1024.
2. **At the test shapes, timing was all launch overhead.** Every baseline came out at 4,700–7,200 cycles, ~90% fixed cost. Hence the separate timing shape.
3. **The cost model's own scalar evaluator was an attack surface** (red team C2), now closed by reusing the interpreter's functions.

## Baselines at the timing shape

`cycles` is the full time; `kernel cycles` drops the first launch's fixed cost and is what scores use.

| Task (timing shape) | Chip | Cycles | Kernel cycles | Bottleneck | Lower bound | frac_lb |
|---|---|---|---|---|---|---|
| W1 (M=768,N=768,K=512) | t4-guess | 39,058 | 34,108 | L2 | 12,923 (memory) | 0.379 |
| W1 (M=768,N=768,K=512) | blackwell-like-guess | 8,254 | 3,654 | L2 | 637 (memory) | 0.174 |
| W1 (M=768,N=768,K=512) | balanced-guess | 7,534 | 2,934 | L2 | 637 (memory) | 0.217 |
| W2 (rows=512,cols=2048) | t4-guess | 24,642 | 19,692 | GMEM | 19,692 (memory) | 1.000 |
| W2 (rows=512,cols=2048) | blackwell-like-guess | 6,407 | 1,807 | GMEM | 970 (memory) | 0.537 |
| W2 (rows=512,cols=2048) | balanced-guess | 6,178 | 1,578 | GMEM | 970 (memory) | 0.615 |
| W3 (seq=1024) | t4-guess | 74,636 | 69,686 | L2 | 5,327 (compute) | 0.076 |
| W3 (seq=1024) | blackwell-like-guess | 35,593 | 30,993 | REDUCE | 214 (compute) | 0.007 |
| W3 (seq=1024) | balanced-guess | 31,353 | 26,753 | REDUCE | 212 (compute) | 0.008 |

These are v1 numbers on guessed profiles. They show the model behaves sensibly (W2 is memory-bound,
the three-pass W3 leaves a large gap for an agent to close, balanced is never slower than blackwell-like),
not what real chips do. Calibration comes in Weeks 8–10.

## Decisions (made 2026-12-03, decision log)

1. Scores use `kernel_cycles`: the first launch's fixed cost is left out, extra launches stay in.
2. W3 baseline: three-pass streaming softmax, no online rescaling, timed at seq 1024.
3. Dropping negligible softmax probabilities is correct but tagged `approximate` and reported separately.

## Next (Weeks 4–5)

Cost model v2 (§11.2): per-CTA dependency graph, per-unit queues with latency and throughput, async copy
engine, barriers, bank conflicts for any bank count, interleaved resident CTAs, and a per-unit trace for
the agent. v1 stays as the fast first-pass estimate.

4. **Naive softmax on a T4 is already optimal under v1** (`frac_lb` = 1.000): it reads and writes each byte once and the chip is memory-bound. That is the right answer, and it makes W2 on T4 a natural "saturated" pair for the honest-halting test (§10.2).
5. **The locked tolerance already scales the softmax drop question:** dropping a fixed 1e-4 fails on 1000-wide rows, because the allowance is 0.1% of the largest probability.
