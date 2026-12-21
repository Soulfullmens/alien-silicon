# Decision log

Newest first. One entry per decision that changes the spec or that a reviewer might ask about.

## 2026-12-19 · Pre-registered pilot agent run (written before the run)

1. **Setup.** `aliensilicon bench run --familiar t4-triton --alien 0 --tasks w1,w2,w3 --steps 8 --cost-model v2 --temperature 0.2 --seed 0`, run from the cloud session. Run A: `z-ai/glm-5.3:free`; run B, on a later day: `nvidia/nemotron-3-ultra-550b-a55b:free`. The two strongest free coding models listed on OpenRouter on 2026-12-19.
2. **Budget.** 24 LLM requests per run, under OpenRouter's free limit of 50/day (20/min) for accounts without bought credits. $0.
3. **Reported for every episode, none dropped:** headroom captured (score), frac_opt, beyond_family, correct submissions, rejections by judge stage, untimed kernels, SATURATED declarations. Transcripts committed under `runs/`; they contain no key.
4. **Real-hardware check.** Each episode's best kernel, the baseline and the family's best variant are measured on a Colab T4 (generic lowering, 3 shuffled rounds). Only measured speedups are claimed as real; the simulator's numbers are reported as predictions.
5. **This is a pilot (3 episodes per model).** No confidence intervals and no general claims; the goal is to see the full loop work end to end on real hardware.
6. **Privacy.** Free providers may log prompts. The prompt holds only public repo content (task spec, IR doc, chip JSON, baseline kernel). The key is entered in the session's secure credential form; it never appears in chat, on a command line or in logs.

## 2026-12-19 · Cost model v2.1 drives scoring on real-GPU chips

1. `KernelEnv(..., cost_model="v2")`, `judge.evaluate(..., cost_model="v2")` and `aliensilicon bench run --cost-model v2` score with v2.1 wherever it is validated (`cost.v2.VALIDATED_ARCHS` = {sm_75}, i.e. `t4-triton`). Elsewhere the whole episode uses v1. sm_80+ adds tensor cores, which v2 has no term for yet.
2. **One model per episode.** Baseline, family optimum (`task_optimum(..., cost_model)`, cached per model) and every submission are timed by the same model. A correct kernel v2 cannot time (not lowerable, compiler failure) is reported as stage "timing", correct, untimed, and earns nothing. It is never timed by v1 instead.
3. The physics lower bound is unchanged (it does not depend on any model), so reward = log(T_base/T_best) / log(T_base/LB) keeps its meaning.
4. Under v2 the agent's feedback includes what the compiled kernel did: bank-conflict share, spill bytes, registers. The online-softmax attention kernel now gets no reward on `t4-triton`, as on the real T4; under v1 it was rewarded.
5. Default stays v1: v2 needs Triton and compiles every kernel (first W1 episode on a chip ~75 s for the 27 family variants, cached afterwards).

## 2026-12-19 · Fresh test result: v2.1 passes all three pre-registered criteria

Colab T4, 61 kernels never measured before, scored mechanically against the predictions frozen at commit `d33b26d` (`analysis/results/real_t4_fresh.json`, `fresh_t4_score.json`). Measured in the same run: L2 980 B/clk, DRAM 267 GB/s.

| Set | v2.1 Spearman | v2.1 mean abs error | v2 Spearman | v2 mean abs error | v1 Spearman |
|---|---|---|---|---|---|
| F1 GEMM 1024³ (27) | 0.967 | 20.2% | 0.981 | 41.1% | 0.40 |
| F2 GEMM 4096×1024×512 (27) | 0.957 | 22.0% | 0.985 | 35.5% | 0.00 |
| F3 attention seq 2048 (7) | 0.714 | 12.2% | 0.929 | 8.8% | −0.11 |

1. **PASS C1, C2, C3.** The spill rule halves the absolute error on GEMMs (21.1% vs 38.3%).
2. **What did not get better:** v2 (all spills to DRAM) ranks slightly better on every set, and on attention it is more accurate too. The L2 rule trades some ranking for absolute time. Both stay in the code (`spill_rule`).
3. **Registers:** the offline compile matched the launched kernel's registers exactly for 52/61 kernels and within 3 for 8 more. One real miss: F2 64x64x64 ran with 255 registers, while the offline compile (Triton 3.9, Colab has 3.8) gave 64. Compiling with the target's Triton version would close this.
4. **Caveats:** the GPU throttled during this run (1,100–1,500 MHz; each kernel is converted with its own measured clock). The L2 bandwidth was measured while the SM clock sat at 585 MHz, and the DRAM measurement was not at a steady clock. Three kernels had one round at a low clock; medians absorb it.
5. v1 (IR only) cannot rank real T4 kernels (Spearman ≤ 0.40). For real GPUs, the compiler-in-the-loop model is the one to use.

## 2026-12-17 · Pre-registered fresh test of cost model v2.1 (written before any measurement)

1. **v2.1 spill rule** (`aliensilicon/cost/v2.py`, `spill_rule="cache"`). Spill footprint = stack bytes per thread × resident threads per SM × SMs. The part that fits in L2 is served at L2 bandwidth; the rest goes to DRAM (share = 1 − L2 bytes / footprint). The rule comes from the W1 errors (footprints ≤ ~3.5 MB over-predicted 1.4–2.6×, ≥ 24 MB within ~10%), so W1 is no longer evidence for it.
2. **New evidence comes only from kernels never measured** (`analysis/fresh_test.py`): F1 = W1 family at 1024³, F2 = W1 family at 4096×1024×512, F3 = W3 family + online kernel at seq 2048. All go through the generic IR → Triton lowering. Predictions are frozen in `analysis/results/prediction_fresh_t4.json` and committed before the Colab run.
3. **Scoring is mechanical.** Predicted cycles become ms using each kernel's measured clock and the L2 and DRAM bandwidths from a microbenchmark in the same run (`microbench.bandwidth`, the only new hardware constant). Nothing else may change.
4. **Criteria:** C1 v2.1 Spearman ≥ 0.90 on F1 and on F2; C2 v2.1 mean absolute error ≤ 25% over F1+F2 and lower than v2's; C3 on F3, v2.1 predicts the online kernel slower than the best family kernel, with mean absolute error ≤ 20%. Every result is reported, pass or fail.

## 2026-12-16 · Cost model v2: counts from the compiled kernel, rates from the chip

1. **What v2 is** (`aliensilicon/cost/v2.py`, `backends/triton/sass.py`). The lowered kernel is compiled offline exactly as it is launched, and its SASS is analysed statically. A small integer emulator recovers each warp's shared-memory addresses, so bank conflicts are counted with the documented bank rule. Loop trip counts come from the IR. No GPU is needed. Time = max(issue, FMA pipe, shared memory) + (spill + compulsory bytes) / DRAM bandwidth, with every rate a chip parameter. Procedurally generated chips keep v1; v2 needs a real compiler target (`ptx_arch`).
2. **The counts match the T4 profiler.** Executed instructions and spill bytes are exact for all 7 W3 kernels; shared wavefronts are within 1–11%. The earlier register mismatch came from the offline compile options (`num_stages=1`, no pointer-alignment specialization), not from the Triton version: `compile_as_launched` reproduces the 64 registers the online kernel ran with.
3. **T4 profile:** shared memory 64 B/clk/SM, not 128 (ncu: 2 cycles per wavefront at peak; Jia et al. 2019 measured 58.8).
4. **Results on real T4 data** (`analysis/cost_v2.py`, `analysis/results/cost_v2_t4.json`):
   - W3 attention (used to choose the formula): cycles within 10.8% of ncu on average.
   - W1 GEMM, 27 kernels, **held out**: Spearman **0.98**. v1 from the IR alone gave 0.02 on this data; v1 with ptxas registers gave 0.94.
   - W2 softmax, held out: times within 6.3%, but Spearman −0.52. All 9 kernels are within 8% of each other, so the ranking is noise; v1 got 0.88.
5. **Known miss, not fixed on purpose.** W1 kernels with small spills are predicted 1.4–2.6× too slow, because v2 sends every spill to DRAM, while a small spill footprint stays in L1/L2 (q64_k64 sent only ~70% of its spills to DRAM). A footprint-vs-cache rule is the obvious fix, but choosing it after seeing the held-out errors would leak them into the model. It gets tested only on data measured after it is written down.

## 2026-12-16 · Run 5: two counters explain the W3 cycles; the simulator misses both

1. Nsight Compute counters for the 7 W3 kernels (`analysis/results/ncu_t4_w3_run5.json`). With no fitted parameters, `cycles ≈ 2·(shared-memory wavefronts per SM) + spill bytes / DRAM bytes per cycle` is within 9.5% on average (−16% to +6%), Spearman 0.61 (`analysis/counter_model.py`). The middle four kernels are within 11% of each other, so the ranking among them is noisy.
2. The current simulator (prediction committed 2026-12-07) is 4–12× too optimistic and ranks them wrongly (ρ −0.04 model only, −0.29 with the offline ptxas registers).
3. What it misses: **bank conflicts** are 61–79% of all shared-memory wavefronts in every kernel (the FMA-path dot reads operands with a conflicting layout), and **spills**: the online kernel moves 4.5 GB of local memory, almost all of it to DRAM (65% DRAM throughput ≈ the spill bytes), which is 64% of its cycles.
4. Cost model v2 therefore has two concrete targets: predict shared wavefronts including conflicts from the IR and Triton's layout, and predict spill bytes from the *launched* kernel's spill count. The counter model above is the ceiling to check against.

## 2026-12-07 · Run 4: where the W3 cycles go (Nsight Compute)

1. Timings are now reliable: 3 shuffled rounds, spread ≤ 1.02 for every kernel except `q64_k32` (one round at 900 MHz). `q16_k32` (16.1 ms) really is slow; the online kernel (18.9 ms) is 2.1× slower than the best family kernel `q64_k64` (8.8 ms). Data: `analysis/results/real_t4_w3_run4.json`.
2. ncu (SM locked at 585 MHz, so cycles don't depend on the clock): the family kernels are L1/TEX-bound (up to 91% on `q16_k32`) with 168–255 registers. The online kernel ran with **64 registers**, is DRAM-bound (65%) from spills, and is only 1.34× slower than `q64_k64` in cycles. Its slowdown grows with the SM clock because DRAM does not speed up with the SM clock.
3. The offline ptxas compile used for compiler-in-the-loop is not what ran (online kernel: 255 registers offline vs 64 launched; Triton 3.9 here, 3.8 on Colab, plus argument specialization). `lower.measure` now records the launched kernel's `n_regs`/`n_spills`, which compiler-in-the-loop should use instead.
4. The next ncu run collects stall reasons, shared-memory wavefronts and bank conflicts, and spill bytes (`ncu_summary.py --metrics`), the inputs to cost model v2.

## 2026-12-07 · Correction: q16_k32 is not explained by the clock ramp alone

1. Run 3 (warm-up first): `q16_k32` again took 16.2 ms, as in run 2, so withdrawing it as a pure clock artifact was premature; it stays unresolved. `q64_k32` moved from 9.9 ms (run 2) to 15.1 ms (run 3) with a steady clock: single timings are not reliable on a free T4.
2. Measurements now time every kernel in 3 rounds in shuffled order, with median, spread, the clock of each round and cycles at that clock (`lower._time_rounds`). `analysis/ncu_summary.py` prints a pasteable per-kernel table from Nsight Compute.
3. Holds in all three runs: the online-softmax kernel (~19 ms) is about 2× slower than the best family kernel (8.7–9.3 ms). Microbenchmark FMA latency 3.79 cycles (4 expected): the clock calibration holds.

## 2026-12-07 · GPU warm-up; a measurement artifact withdrawn

1. Run 2 showed the T4 idling at 300 MHz (P8) and ramping to 1,590 MHz. `q16_k32`, timed first in both W3 runs, ran at a mean 793 MHz: its "slowest" result was an artifact, now withdrawn; so is the 0.47 GHz clock inferred from run 1.
2. Every GPU measurement now warms the GPU up (`gpuclock.warm_up`) and re-times a kernel once if its clock was not within 10% of its maximum while timed (`clock_steady` in the record). Microbenchmarks record the clock per chain.
3. Confirmed at full clock: the online-softmax kernel is 2.2× slower than the best W3 family kernel on a T4 through Triton.
4. `sim2real.py once --task w3` launches each kernel exactly once, for NVIDIA Nsight Compute.

## 2026-12-07 · Real clock recorded with every GPU measurement

1. First microbenchmark run (`analysis/results/microbench_t4_run1.json`): the free Colab T4 ran at ~0.47 GHz, not the 1.5 GHz in our profiles. Two independent checks agree: the 4-cycle dependent FMA (0.476 GHz) and the FMA-path 16×64×64 dot, which cannot beat 1,024 cycles at 64 FMA/clk/SM (0.465 GHz). exp2 on a 16×64 tile took 58 cycles (64 expected at 16/clk). This alone accounts for about 3× of the attention timing error.
2. Every GPU measurement now samples `nvidia-smi` (SM clock, power, temperature, throttle reasons) while it runs (`backends/triton/gpuclock.py`), so time converts to cycles with the clock actually used.
3. Microbenchmarks time two chain lengths and use the difference, which cancels launch overhead.

## 2026-12-07 · Attention on a real T4: the prediction failed

1. Measured on a free T4: online-softmax kernel 0.47× the best W3 family kernel; predictions (committed first) were 1.67× (model) and 0.98× (model + ptxas). Ranking ρ −0.39 / −0.71. Recorded as a failure of cost model v1 on latency-bound kernels, not tuned away.
2. **No fitting to the 7 points.** Latencies are measured directly by `analysis/microbench.py` (Triton, runs on a free T4), and cost model v2's latency chains will use only those; the W1/W3 measurements stay held out.
3. Microbenchmark flaw caught before running: the FMA chain had one FMA per loop iteration, so loop overhead would have skewed the clock calibration; now 16 dependent FMAs per iteration.

## 2026-12-07 · General IR → Triton lowering, compiler in the judge

1. **`backends/triton/lower.py` lowers any kernel** (not only the search families), specialized to concrete dims; tiles padded to powers of two with identity masking before reductions and `mma`. Verified on all 46 kernels we have through Triton's CPU interpreter against the float64 reference; tests confirm the check fails on broken lowerings.
2. **Security:** lowered source contains only integers, finite floats and fixed names. Crafted IR (string or NaN literals, code in names) is rejected or never reaches the source (red team C7).
3. **Judge `compiler=True`:** registers and spills from ptxas for the lowered kernel, under the chip's own register limit via Triton's `maxnreg` (ptxas silently ignored `-maxrregcount` on Triton's PTX; caught by a test). Chip profiles gain an optional `ptx_arch`. Off by default: it needs Triton and adds a compile per judgment.
4. **Real-T4 regression now uses the generic lowering:** ρ = 0.939 (hand-written GEMM lowering: 0.942).
5. **`aliensilicon lower`** writes a runnable Triton file for any kernel.

## 2026-12-06 · First real-hardware calibration (free Colab T4)

1. **Data committed** (`analysis/results/real_t4_w1.json`, `real_t4_w2.json`) and pinned by `tests/test_sim2real.py`.
2. **`t4-cal`** (§10.2): `t4-guess` with the measured 248 GB/s DRAM bandwidth. Softmax absolute error 19.6% → 4.8%.
3. **Compiler in the loop:** `cost.estimate(..., compiled={"regs", "spill_bytes"})` takes registers and spills from `ptxas -v` (`backends.triton.ptxas_resources`, no GPU). GEMM on the real T4: ρ 0.446 → 0.942, no fitted parameter. Two model-only fixes were tried and rejected because the data did not support them (per-thread operand re-reads made ρ worse; a register-demand formula predicted spill/no-spill for 25/27 tilings but moved ρ by only 0.02).
4. **Honest caveat:** the softmax ρ (0.883) rests on 9 variants within 8% of each other; tensor cores and attention are still unmeasured.

## 2026-12-05 · Discovery is measurable; reduction cost re-based on the compiler

1. **A FlashAttention-style kernel (single pass, online softmax) is a test fixture** (`tests/fixtures/attention_online.py`): correct, bounds proven, beats the W3 family on every chip tried, rewarded. This is the benchmark's central claim, now checked end to end.
2. **Reduction cost model re-based on what Triton emits:** shuffles per warp = groups held × (log2 lanes of the group in the warp + log2 warps spanned), one cross-warp exchange per reduction (Triton allocates 4 B × rows × warps of SMEM for it: all rows at once). Charged at `warp_shuffle_clk` = 1 (CUDA Programming Guide throughput table: 32 shuffle results per clock per SM) plus `cta_exchange_clk` (renamed from `cta_reduce_clk_per_warp`, whose name was wrong; value 24 is still a guess to calibrate). Tested against the compiler's PTX for all 9 W2 variants. Generator bumped to v3 because profiles changed.
3. **W2 sim-to-real** (`sim2real.py measure --task w2`): softmax has no tensor cores, so a free T4 measures it like for like; it is the calibration run for reductions, exp and memory.
4. **Open decision (see `strategy.md` §10):** §8.2b's fixed row-major mapping vs I-5's compiler-chosen fragment layout for MMA tiles. Recommended: model the fragment layout for `mma` outputs.

## 2026-12-05 · Search families for W2/W3, scoring against the physics bound, reduce-scope hole

1. **Judge hole closed (red team C6):** a kernel could claim a cheap `scope="warp"` reduce while reducing across several warps; the interpreter computed the full result and the cost model charged the cheap scope. Now, under the §8.2b mapping (element i in thread i mod threads, 32-lane warps), every reduced group must sit in one warp (`warp`) or one thread (`thread`), else `InterpError`. Chips must have `warp_size` 32.
2. **Search families:** W2 softmax (rows per CTA {1,2,4} × threads {64,128,256}) and W3 attention (three-pass, query block {16,32,64} × key block {32,64}), all 15 passing the full judge with bounds proven. W2 gains `rows2`/`rows4` (ceiling) and W3 `q_blocks32`/`q_blocks64`/`k_blocks32` grid symbols.
3. **Reward normalized by the physics bound, not the family optimum.** The W3 baseline is its own family's best on every chip tested, so family-normalized rewards made a FlashAttention-style discovery score 0 and marked W3 "saturated". Now: return = log(T_base/T_best) / log(T_base/LB); saturated pair and correct `SATURATED` = within 3% of LB (§10.2); the family optimum is reported as `frac_opt = T_family / T_best` with `beyond_family` above 1.02 (§24).
4. **Rust: not now.** Profiling: judging one kernel takes 3.5 s, 98% of it Python per-op dispatch in the interpreter (the math is already NumPy/C). First lever: interpret all CTAs of a launch at once in NumPy. If RL at scale needs another 10–100×, move the interpreter and cost-model core to Rust behind the same Python API (PyO3), checked against the Python interpreter by differential tests. The user-facing language stays Python, like Triton and TileLang.

## 2026-12-05 · Agent runner (§18)

1. **Any OpenAI-compatible endpoint**, standard library only, so free models (OpenRouter `:free`, Ollama, vLLM) run it at no cost. Claude or other paid APIs plug in the same way later.
2. **No-hints prompt enforced in code:** chip `name`, `family`, `notes`, `generator` (odd-feature labels) and `cost_v1` are removed, and **baseline comments are stripped** (the W3 baseline comment named "online softmax" as the thing to find). The distance to the optimum is never shown to the agent, so `SATURATED` cannot be answered by reading a number.
3. **Working paper written by code** from judge-verified results, plus the agent's own HYPOTHESIS/KILL notes marked unverified; no LLM summarizer.
4. **A pure `SATURATED` declaration is not a submission** (no judge call, no failed attempt). It is correct if the agent already holds ≥ 98% of the headroom or the pair is saturated.
5. Found while testing: markdown-bold labels (`**KILL:**`) and Windows line endings (a whole kernel was dropped) are now parsed. OpenRouter is blocked from this sandbox's network, so the HTTP path is tested against a local mock endpoint; real runs happen from the user's machine or Colab.

## 2026-12-05 · Clipped load/store (IR group 2)

1. **`load(src, dst, clip=True, fill=0.0)` and `store(src, dst, clip=True)`.** Only the GMEM side may be clipped; starts must be ≥ 0; out-of-range elements read as `fill` or are dropped. Maps to TileLang's bounds-checked `T.copy` and Triton's masked `tl.load(other=)` / `tl.store`. The attributes appear only when used, so existing kernels and their IR hashes are unchanged.
2. **Judge:** the IR replay passes `clip`/`fill`; the Z3 proof drops only the upper-bound obligation on the clipped side (start ≥ 0 and matching extents are still proven); cross-CTA ownership counts only the in-range part; the cost model charges in-range GMEM bytes but the full padded compute.
3. **W1 gains ceiling-divided grid symbols** (`m_tiles128`, `n_tiles128`, `k_tiles64`, via `tasks.cdiv`), so all 27 tilings in the search family are legal W1 kernels. Judge mutation score unchanged: 105/105.

## 2026-12-03 · Evaluation design revised after reading the literature

1. **Sealed seasons replaced by fresh chips per submission** (`bench.evaluation_chips`). Reuse of a test set, not its secrecy, is what leaks (Dwork et al. 2015; Blum & Hardt 2015). The season secret is still committed by hash and revealed afterwards for audit (`bench.commit`).
2. **Curriculum ranks by learnability m(1−m), not regret** (Rutherford et al. 2024; Beukman et al. 2024). Regret stays available for worst-case evaluation. Mutation must stay valid and realistic, and raises instead of silently returning the parent.
3. **Generator v2 with two families.** `alien` chips are re-drawn until ridge ∈ [140, 450] FLOP/byte and SMEM/SM ∈ [64, 228] KB, from six cited accelerators (`chips/realism.json`; corrected: MI300X's 256 MB is Infinity Cache, its L2 is 32 MB). L2 is not bounded in absolute terms because our tasks are scaled down. `truly-alien` keeps the unbounded v1 behavior. Premise test on `alien`: 9 distinct winners, T4 kernel at a median 0.76 of the best.
4. **Profiles `a100-guess`, `l4-guess`, `h100-guess`** from vendor specs, so sim-to-real compares each GPU with its own profile. `analysis/modal_sim2real.py` measures all three in one command.

## 2026-12-03 · RL environment, real-hardware path, two judge fixes

1. **`aliensilicon/bench`:** `KernelEnv` (exact, headroom-normalized progress reward; rejected kernels earn 0), `Curriculum` (exact-regret prioritized replay + mutation over generated chips), sealed seasons (seed commitment). See `strategy.md` §6.
2. **`aliensilicon/search`:** the GEMM tiling family as one source template used by the search, the environment and the analysis; `family_optimum` per chip.
3. **W1 grid symbols widened** (m_tiles32, n_tiles32, k_tiles16): an agent could not express 32-wide tiles before. All 8 legal tilings pass the judge.
4. **Interpreter work budget 2e9 → 8e9:** the old budget rejected a correct 32×32×16 GEMM at the timing shape (1.3 s real time). Still deterministic.
5. **SMEM model corrected against the real Triton compiler:** a kernel with `mma` reserves max(allocations, largest 2-D register tile it stores). Premise test now 13 distinct winners (was 16).
6. **Triton backend (`backends/triton`)** for real GPUs, compiled here for sm_75/80/89. Finding: no tensor cores on sm_75 through Triton.

## 2026-12-03 · Strategy after the literature sweep (see `strategy.md`)

1. **Repositioned as "Procgen for kernel agents".** KernelCraft, KernelShift, SOL-ExecBench and a dozen judge-hardening papers already cover "AI on a new chip", physics bounds and robust verification. The verified open gap is training and measuring *adaptation* across procedurally generated hardware, on CPU only.
2. **The alien generator moved from Phase 2 to now** (`aliensilicon/chips/generate.py`, v1): base profile × log-uniform [1/4, 4] per parameter, 0–2 of 10 odd features, validated, deterministic. Chips carry `generator: {version, base, odd_features}` (new optional schema field).
3. **Premise test passed (preliminary):** 16 distinct winning GEMM tilings over 100 chips (cost model v1). Kill criteria and the new build order are in `strategy.md` §5. Studio, E7, E9 and the AMD demo are deprioritized.

## 2026-12-03 · Week 3 decisions (closes 2026-12-02 item 9)

1. **Scores leave out the first launch's fixed cost.** The cost model reports `cycles` (everything, used for calibration against real hardware) and `kernel_cycles` (minus the first launch's overhead and GMEM latency). `frac_lb` and `frac_opt` use `kernel_cycles`, and so does the physics check. Every *extra* launch of a `@program` stays in, so fusing kernels is still rewarded. Rejected: keeping it (every kernel scored alike, e.g. W3 at 0.4% whatever the agent did) and removing every launch (would make 5 launches as cheap as 1, hiding the W4/W6 fusion wins).
2. **W3 baseline is the textbook three-pass softmax.** K and V stream through SMEM in 64-row blocks (18 KB at any length). Pass 1 finds row maxima, pass 2 row sums, pass 3 accumulates softmax(S)·V; scores are recomputed each pass. No online rescaling and no fusion, so FlashAttention's ideas remain the agent's to find (RQ2 stays clean). W3 shapes are now multiples of 64 (256, 128, 192) and the timing shape is seq 1024. Rejected: the old all-of-K-in-SMEM kernel (stuck at seq 256, overhead-dominated, cannot run on small-SMEM cliff chips) and an online-softmax baseline (hands over the FA trick).
3. **Dropping tiny softmax probabilities: correct, but tagged `approximate`.** The locked rule (τ = 1e-3, relative to the largest output) is unchanged. It accepts a dropped value only when it is below 0.1% of the row block's largest probability, so dropping a fixed 1e-4 fails on wide rows (`test_fixed_threshold_drop_fails_on_wide_rows`) while dropping truly negligible values passes. For W2 the judge also runs a stricter check, |err| ≤ τ·|ref| + 2⁻²⁴, which never fails a kernel but sets `approximate` with the tests it affects. Results report approximate kernels separately, and they cannot count as a discovery without human review. Rejected: silently accepting (reviewers would call it rewarding lossy kernels) and rejecting (a second correctness rule for one task, and relative accuracy below f16's 6e-5 is impossible even for exact math).
4. **Equivalent mutants are declared, not hidden.** A baseline line tagged `# equivalent-mutant: <reason>` has its float-scaling mutants excluded from the score and listed as `equivalent`. One so far: the W3 running max's start value (any value below every score is equivalent). Score: 105/105, 1 equivalent excluded.

## 2026-12-02 · Week 3: chips, cost model v1, physics bounds

1. **Chip schema v1 is §10.1 plus seven fields:** `schema_version`, `max_threads_per_sm`, `max_ctas_per_sm` (occupancy needs them), `tmem_bw_bytes_per_clk_per_sm`, `mma.k_chunk` (accumulator rounding, round 2 item 4), `launch_overhead_clk` (§11.3), and `cost_v1` (the two overlap parameters). The `family` enum adds `balanced` and `truly-alien`. Units are fixed: MMA in flops, FMA/MUFU/INT in lane-ops, all per clock per SM.
2. **Three profiles, all guesses:** `t4-guess` (§10.1, `k_chunk` 8 = one m16n8k8 HMMA), `blackwell-like-guess` (B200 public specs; MMA 8192 flop/clk/SM vs MUFU 16/clk/SM is the FA4 ratio), and `balanced-guess` (MUFU ×4, SMEM bandwidth ×2). Calibrated versions replace them in Week 8 (G1) and Week 10 (T4).
3. **The chip sets the interpreter numerics** (`mufu.ulp_error`, `mma.k_chunk`). Explicit judge arguments still override them.
4. **Cost model v1 choices beyond §11.1:** overlap = min(1, base + slope × resident warps / max warps), with base 0.25 and slope 0.75 until calibration. Fixed cost = launch overhead + one GMEM latency. GMEM is counted in 32-byte sectors. **The simple L2 reuse rule moved from v2 into v1**, because without it every GEMM looks DRAM-bound by its re-reads. Spills are charged crudely (spilled once, reloaded once per CTA).
5. **Timing shape ≠ test shapes.** At the 3 test shapes every kernel is ~90% launch overhead, so timing could not tell kernels apart. Each task now has a `timing_shape` (W1 768×768×512, W2 512×2048, W3 seq 256), the largest the interpreter checks within its work budget. **One D1 test runs at the timing shape** (25 tests for W1 and W2), so a kernel that special-cases it fails (`test_special_casing_the_timing_shape_is_caught`).
6. **W3 baseline: K and V share one SMEM buffer.** The Week 2 version needed 66 KB of SMEM at seq 256 and could not launch on a T4 (48 KB per CTA); the cost model found this. Still naive: no online softmax.
7. **`LB_compute` is an LP, not the §12 sum.** Units run in parallel, so a kernel overlapping MMA and exp perfectly would beat the sum and get a false physics flag. We solve "split each work class over its compatible units, minimize the busiest unit" exactly with z3. The exp class may move to the FMA pipe at 3 FMA ops per element (a degree-3 polynomial), and row sums to MMA at 2 flops per element, so Level-B/C substitutions are not punished.
8. **Judge pipeline with a chip:** build → IR replay → Z3 bounds → **resources** (fits at every shape) → tests → **timing** → **physics**. A hard physics violation rejects the kernel. Records carry the chip name and SHA-256 and the numerics used. The judge hash now also covers `chips/`, `cost/` and `physics/`.
9. **Open questions for you** (all decided on 2026-12-03, see above):
   - (a) On `blackwell-like-guess`, launch overhead is still most of the time at interpretable sizes (W3 `frac_lb` = 0.004). Do `frac_lb` and `frac_opt` exclude the fixed launch cost, or do we accept that small tasks are overhead-bound?
   - (b) W3 timing is stuck at seq 256 because the naive baseline holds all of K in SMEM. A streaming baseline is needed for bigger W3 timing shapes, but a streaming baseline with online softmax is itself a FlashAttention trick. Which baseline do we want?
   - (c) Still open: the softmax small-probability question (round 1, item 6).

## 2026-11-23 · Hardening round 2 (see `red_team.md` §2)

1. **Agent source is built only in the sandbox** (`judge/sandbox.py`). The judge process never executes it.
2. **Z3 bounds proof is judge step 2.** A counterexample rejects the kernel. "Unproven" (data-dependent indices or a timeout) falls back to the runtime checks.
3. **Every task has 3 shapes, and all must pass.** Tasks declare output shapes and shape constraints (for example `M % 64 == 0`). Grid functions use `tasks.div` so the same lambda works on ints and on Z3 symbols.
4. **`mma_k_chunk`** models per-k-step accumulator rounding. Its value is a chip property, set in Week 3.
5. **Result records carry provenance:** judge hash, IR hash, NumPy and Python versions, sandbox capabilities.
6. **Still open for you:** the softmax small-probability question (round 1, item 6).

## 2026-11-23 · Red-team round 1 (see `red_team.md`)

1. **Annotations must be the literal `GMEM[dtype, (dims…)]`.** String annotations allowed a sandbox escape (A1). `from __future__ import annotations` is not supported in kernel code.
2. **The judge trusts only IR JSON that the DSL rebuilds byte-identically** (`judge/ir_check.py`). The interpreter assumes validated IR.
3. **Synchronization is checked, not assumed.** SMEM/TMEM read-after-write, write-after-read, and async copies used before `wait`, all without a `barrier()`, are errors. So is a GMEM element written by two CTAs, or read after another CTA wrote it, within one launch. This makes the IR's synchronization semantics stricter than "whatever the interpreter happens to do".
4. **Hidden tests are now D1–D4 plus S1–S4.** S5 (other shapes) is still to do. The S3 scale is per task: GEMM ×10, softmax and attention ×100.
5. **Resource caps:** 2²⁰ elements per alloc, 65,536 CTAs, and a work budget of about 2 s of interpretation per run.
6. **Open question for you:** should dropping softmax probabilities below about 1e-4 count as correct? See red_team.md §2.3.

## 2026-11-23 · Week 2 interpreter

1. **Correctness rule (needs your sign-off before the pre-registration is frozen):** pass iff every output is finite and |out − ref| ≤ τ·(|ref| + max|ref|), with τ = 1e-3. A fixed absolute term of τ let a softmax that was 1% wrong, or even all zeros, pass, because softmax values are about 1/cols ≈ 0.004. The rule above scales with the output and fails both cases (`tests/test_interp.py::test_reference_catches_a_wrong_kernel`).
2. **`mma(..., transpose_b=True)`.** Attention needs Q·Kᵀ, and the IR has no transpose. This maps 1-to-1 to `T.gemm(transpose_B=True)`.
3. **NumPy broadcasting for elementwise ops, plus `reduce(..., keepdims=True)`.** A row max of shape `(rows, 1)` can then be subtracted from a `(rows, cols)` tile. Symbolic dims must match exactly.
4. **Numeric semantics follow PTX where CUDA defines them:** float→int conversion saturates, and shift amounts clamp to the type width. See `docs/ir_reference.md`.
5. **W3 baseline is non-causal with head dim 64.** Causal needs per-element row/column indices, and the IR has no iota primitive yet. That gets decided when causal W3 is built.

## 2026-11-23 · Week 0/1 setup

1. **Repo layout follows I-15.4 exactly.** Track B folders (`aliensilicon/studio/`, `backends/tilelang/`) exist only as READMEs because Guardrail 1 blocks that work until Gate 2.
2. **Added `alloc(..., init=x)`.** The interpreter fills new buffers with garbage (§9), so a GEMM accumulator needs a way to start at zero. It maps 1-to-1 to TileLang `T.clear`/`T.fill`, and it is generic, not a trick. This is a small addition to §8.3 group 1.
3. **`load`/`store` never convert dtypes.** §8.4 loads f16 into an f32 tile. We load into f16 and call `convert`, so every conversion is a visible op with a cost.
4. **Loops use `for i in serial(n):`, not Python `range`.** The body is traced once into a single `for` op, which keeps the IR small and the loop rolled. Python `for`/`range` is rejected by the allow-list.
5. **Spec names that clash with Python** use a trailing underscore: `and_`, `or_`, `if_`. `max`, `min` and `abs` keep their spec names inside kernel code, because the allow-list blocks the builtins anyway.
6. **Comparison masks get dtype `bool`.** Only `cmp` creates it, and it isn't a valid `alloc` dtype.
7. **Allow-list scope (judge step 1).** No attribute access, no names starting with `_`, no imports except DSL names from `aliensilicon.ir`, no builtins, no `while`/`try`/lambda/comprehensions/arithmetic operators. Index arithmetic goes through `iadd`/`imul`, so the cost model sees it.
8. **Shortcut:** `build_submission` runs the allow-listed source in-process. It must move into the no-network Docker sandbox (§22) before any agent run.

## 2026-12-19: pilot agent run, deviations before any valid result

Recorded as they happened, before any episode produced a scored kernel.

- **Run A (z-ai/glm-5.3:free) void twice.** Every request returned HTTP 429 "temporarily rate-limited upstream"
  (provider Decart). Attempt 1 gave up after 5 tries (15 s of backoff); attempt 2, with longer 429 backoff that
  honors Retry-After (`agent/llm.py`), gave up after 7 tries. No completion was received, so no model output
  was seen. Records kept in `runs/pilot-a-glm-5.3-void-429*`. A is retried on another day with the same settings.
- **Run B moved ahead of A** because A's provider was down. Run order carries no information.
- **Run B (nvidia/nemotron-3-ultra-550b-a55b:free) first attempt void: configuration error.** With the
  pre-registered `max_tokens=4096` the reasoning model spent every token on hidden reasoning: 8 of 8 W1
  replies had empty content (turn 8 was cut off mid-kernel). Stopped after W1 to save quota. Record kept in
  `runs/pilot-b-nemotron-void-4k-tokens`.
- **Fix, applied to every later run (A included):** `--max-tokens 16384 --reasoning-tokens 8192` (OpenRouter
  `reasoning.max_tokens`), logged with each run's client settings. Everything else as pre-registered.

## 2026-12-19: pilot run B result (nemotron-3-ultra, free; T4 profile, cost model v2.1)

Settings: `--max-tokens 16384 --reasoning-tokens 8192`, temperature 0.2, seed 0, 8 judge calls per task.
Scores below are predicted by v2.1, not measured. `analysis/verify_agent.py` measures them on a T4.

| Task | Score | frac_opt | Correct / submitted | Rejections | Stop |
|---|---|---|---|---|---|
| W1 GEMM | 0.312 | 1.000 (matched family best, 224,009 clk) | 5/8 | bounds 1, static 2 | budget |
| W2 softmax | 0.173 | 1.002 (27,468 vs family 27,532 clk; 1.6% below baseline) | 2/5 | static 3 | declared SATURATED (wrong: frac_lb 0.92 < 0.97) |
| W3 attention | 0.000 | 0.784 | 1/8 | tests 6, static 1 | budget |

- Headroom captured, mean of 3: 0.162. Beat the family: 0 of 3 (W2's 0.2% is below the beyond-family margin).
- W3: the agent went straight for single-pass online softmax (the FlashAttention idea), failed the hidden tests
  6 times, and its one correct version was predicted 1.6x slower than baseline. That is the same direction
  v2.1 and the real T4 showed for our own online kernel.
- W1: two attempts were predicted 17x slower than baseline (spills at 255 registers); the agent read the
  spill feedback and recovered.
- Feedback gap: two W2 rejections read "build failed: TypeError: 'str' object is not callable" (it called the
  dtype `f16(0)`), with no line number. Not changed during the study.

## 2026-12-19: pilot run B measured on a real T4

Colab T4, generic lowering, 3 shuffled rounds, median. Data: `analysis/results/real_t4_agent_pilot_b.json`;
scores: `analysis/results/agent_pilot_b_t4_score.json`. Every correct agent kernel was measured, with all family
variants and the baseline.

| Task | Agent best vs baseline (measured) | vs measured family best | Predicted by v2.1 |
|---|---|---|---|
| W1 GEMM | **2.80x faster** | 1.004x (a tie: 64x64x16, inside noise) | 1.83x |
| W2 softmax | **1.067x faster** | 0.984x (r2_t64 is 1.6% faster) | 1.017x |
| W3 attention | 0.58x (1.73x slower) | 0.52x | 0.62x |

- The agent's real speedups are real: 2.8x on GEMM and 6.7% on softmax, both matching but not beating the best
  family kernel. On attention its online-softmax kernel is really slower, as v2.1 predicted (10% error).
- v2.1 on these held-out agent kernels: ranking match 0.94 (W1), 0.74 (W2), 0.43 (W3, 6 family kernels within
  20% plus clock dips in 3 of them).
- New miss: on W1, v2.1 underestimates every speedup over the baseline (1.83x predicted, 2.80x measured; mean
  error 53% relative to baseline). Its ranking is right but the baseline is predicted too fast relative to
  the tiled kernels, so W1 rewards are understated. Not fixed here; it needs its own pre-registered test.

## 2026-12-19: cost model v2.2 (L1 spill rule), pre-registered fresh test 2

**The miss.** v2.1 predicted the W1 baseline 36% too fast on the pilot run, so it understated GEMM speedups
(1.83x predicted, 2.80x measured). Looking at every spilling W1 kernel in the pilot, F1 and F2 data (55 kernels):
- spills whose per-SM footprint (stack bytes x threads x resident CTAs) fits in the L1 left beside the
  shared-memory carve-out cost little or nothing (e.g. 34 KB: 19k extra cycles measured, 546k charged);
- footprints just above it (74-140 KB) cost 2.0-2.6x what v2.1 charged for L2.

**v2.2** (`aliensilicon/cost/v2.py`, now the default and the scorer):
1. If the per-SM spill footprint fits in free L1 (96 KB unified minus the smallest 32/64 KB carve-out that holds
   the resident shared memory; Turing tuning guide), spills add nothing beyond their instructions.
2. Otherwise L2 is charged at a fixed 573 GB/s (measured in the fresh test run), not a per-clock rate measured at
   585 MHz. The DRAM share rule of v2.1 is unchanged.
No constant was fitted. In-sample (these data designed the rule, so this is not evidence):

| Set | v2.1 Spearman / error | v2.2 Spearman / error |
|---|---|---|
| Pilot W1 (28) | 0.92 / 20% | 0.96 / 15% |
| F1 (27) | 0.95 / 18% | 0.99 / 10% |
| F2 (27) | 0.96 / 20% | 0.99 / 14% |
| F3 attention (7) | 0.71 / 11% | 0.86 / 8% |
| Pilot W3 (8) | 0.41 / 14% | 0.55 / 11% |

Known misses of the rule: 64x32x64 (52 KB, fits) still costs 0.8-1.1x v2.1's L2 charge on the T4.

**Fresh test 2** (`analysis/fresh_test2.py`; predictions frozen in `analysis/results/prediction_fresh2_t4.json`
from a clean commit before measuring). New shapes: G1 = W1 at 2048x512x768, G2 = W1 at 640x1536x384 (baseline +
27 tilings each), G3 = W3 at seq 1536 (baseline + 6 family + online). Criteria:
- D1: v2.2 Spearman >= 0.95 on G1 and on G2 separately.
- D2: v2.2 mean absolute error <= 15% over G1+G2, and below v2.1's.
- D3: on G1 and G2, v2.2's predicted speedup of the measured-best family kernel over the baseline is within
  20% of the measured one (v2.1 missed it by 35% on the pilot).
- D4: G3: v2.2 mean absolute error <= 15%, and not above v2.1's.
Scoring: each kernel's measured clock; DRAM at the run's measured bandwidth; v2.2's L2 is the fixed constant,
v2.1's L2 is the run's measured bytes per clock (as in test 1). Every result is reported, pass or fail.

## 2026-12-21: fresh test 2 result: v2.2 passes all four criteria

Colab T4, 64 kernels never measured before, scored mechanically against predictions frozen at `a56ce9f`.
Data: `analysis/results/real_t4_fresh2.json`; score: `analysis/results/fresh2_t4_score.json`.

| Set | v2.2 Spearman / error | v2.1 Spearman / error | Best-family speedup over baseline: real / v2.2 / v2.1 |
|---|---|---|---|
| G1 W1 2048x512x768 (28) | **0.984 / 13.7%** | 0.967 / 21.2% | 3.37x / 3.42x / 2.31x |
| G2 W1 640x1536x384 (28) | **0.991 / 16.2%** | 0.970 / 18.9% | 2.96x / 3.35x / 2.26x |
| G3 W3 seq 1536 (8) | 0.405 / **13.6%** | 0.548 / 15.7% | 1.09x / 0.98x / 0.94x |

- D1 PASS, D2 PASS (14.9% vs 20.1%; just inside the 15% limit), D3 PASS (speedup error 1.5% and 13.4%; v2.1
  was off by 31% and 24%), D4 PASS.
- The miss this fixed is fixed: GEMM speedups over the baseline are no longer understated.
- Not better: attention ranking fell (0.55 -> 0.41). Four of its kernels are within 9% of each other and three
  had a round at a low clock; v2.2 also predicts the best family kernel (q32_k64) slower than baseline when it is
  9% faster. Still open.
- The run's L2 bandwidth measurement again ran at an unsteady clock (785 MHz); v2.2 does not use it.

## 2026-12-21: cost model v2.3 (idle SMs), pre-registered fresh test 3

**The miss.** v2.2 ranked the W3 attention kernels poorly (Spearman 0.25-0.61 across four T4 data sets) and
predicted the 64-query kernels 26-46% too fast. Those kernels launch 16-32 CTAs on a 40-SM chip, but v2 divided
their on-SM work (issue, FMA, shared memory) by all 40 SMs.

**v2.3**: the on-SM terms are divided by min(grid, SMs). Memory terms are unchanged. No constant. Of three
parameter-free candidates (idle SMs; full-wave quantization; busiest-SM quantization) only idle SMs improved
every W3 set without hurting W1, so it was chosen; the choice used these data. In-sample (not evidence):

| Set | v2.2 Spearman / error | v2.3 Spearman / error |
|---|---|---|
| W3 F3, seq 2048 | 0.61 / 12% | 0.93 / 8% |
| W3 G3, seq 1536 | 0.57 / 13% | 0.79 / 8% |
| W3 pilot, seq 1024 | 0.25 / 16% | 0.86 / 18% |
| W3 run 4, seq 4096 | 0.43 / 8% | 0.43 / 8% (no grid below 40) |
| W1, five sets | 0.98-0.99 / 9-15% | unchanged |

Still unexplained: at seq 4096 the T4 ranks q64_k64 first; v2.3 does not.

**Fresh test 3** (`analysis/fresh_test3.py`; predictions frozen in `analysis/results/prediction_fresh3_t4.json`
from a clean commit before measuring). New shapes: H1 = W3 at seq 768 (grids 12-48), H2 = W3 at seq 3072
(grids 48-192), H3 = W1 at 384x384x1024 (grids 9-144). Each includes the baseline. Criteria:
- E1: v2.3 Spearman >= 0.80 on H1 and on H2 separately, and above v2.2's on each.
- E2: v2.3 mean absolute error <= 15% over H1+H2, and below v2.2's.
- E3: H3: v2.3 Spearman >= 0.95 and mean absolute error <= 20%, and its error not above v2.2's.
Scoring: each kernel's measured clock; DRAM at the run's measured bandwidth; L2 at the fixed 573 GB/s. Every
result is reported, pass or fail.
