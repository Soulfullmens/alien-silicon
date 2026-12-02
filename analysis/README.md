# analysis

**Track:** Track A · Frozen analysis scripts and figures (§25). Main-run scripts are frozen in Week 18.

| Script | What it answers | Result |
|---|---|---|
| `diversity.py` | Premise test (§10.3): do different chips need different kernels? Sweeps 27 GEMM tilings over generated alien chips. | `results/diversity_v1.json`: 13 distinct winners on 100 chips; the T4-tuned kernel gets a median 0.70 of the best. See `docs/strategy.md` §3. |
| `sim2real.py` | Gate G2 early: does the simulator rank 27 real GPU kernels correctly? `measure` on a GPU, `compare` anywhere. | Not run yet: needs an sm_80+ GPU. |
