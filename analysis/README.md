# analysis

**Track:** Track A · Frozen analysis scripts and figures (§25). Main-run scripts are frozen in Week 18.

| Script | What it answers | Result |
|---|---|---|
| `diversity.py` | Premise test (§10.3): do different chips need different kernels? Sweeps 27 GEMM tilings over generated alien chips. | `results/diversity_v3_alien.json`: 10 distinct winners on 100 realistic chips, T4 kernel at a median 0.75 (v2: 9 distinct winners on 100 realistic chips; the T4-tuned kernel gets a median 0.76 of the best (`_truly-alien`: 12 and 0.72). `diversity_v1.json` is the earlier, unbounded run. See `docs/strategy.md` §3. |
| `sim2real.py` | Gate G2 early: does the simulator rank 27 real GPU kernels correctly? `measure` on a GPU, `compare` anywhere. | **Real T4 (2026-12-06):** softmax ρ = 0.883 (`t4-cal`); GEMM ρ = 0.446 from the model alone, **0.942 with `--compiler`** (registers/spills from ptxas). Data: `results/real_t4_w1.json`, `results/real_t4_w2.json`; pinned by `tests/test_sim2real.py`. |
| `results/prediction_t4_w3.json` | The simulator's prediction for the 6 attention-family kernels and the single-pass online-softmax kernel on a T4 through Triton, **committed before the measurement**. Model only: online kernel 1.67× faster than the best family kernel; with ptxas registers: 0.98× (it spills, the best family kernel does not). | Measure with `sim2real.py measure --task w3` on a free T4. |
| `results/real_t4_w3.json` | Measured: online-softmax kernel **0.47×** the best family kernel; the committed prediction (1.67× / 0.98×) failed, ρ −0.39 / −0.71. See `docs/strategy.md` §13. | Done |
| `microbench.py` | Latencies (FMA clock reference, L2/DRAM load, cross-warp reduce, exp2, small dot) for cost model v2, measured, not fitted. | Run on a free T4 next |
