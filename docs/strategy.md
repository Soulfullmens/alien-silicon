# Strategy: where Alien Silicon fits, and what we build next

Written 2026-12-03 after a literature and industry sweep. Re-check every 2 weeks (master plan I-18). §6–§9 added the same day after review.

## 1. What the field already has (late 2026)

LLM kernel generation is crowded: the [awesome-kernel-agent](https://github.com/youyve/awesome-kernel-agent) map lists 280+ agents and benchmarks, and a companion list catalogs 150+ benchmarks. Several of our original "firsts" are already published:

| Our original claim | Already done by |
|---|---|
| AI writes kernels for a never-programmed accelerator | **KernelCraft** (Cambridge/AMD, ICML 2026, arXiv 2603.08721): 3 emerging NPUs with new ISAs; agents match compiler baselines. Also the MICRO 2026 NPU competition (arXiv 2610.38329, FuriosaAI RNGD), Qwen on T-Head PPU, AWS NKI-Agent (2607.04395), Google MaxKernel/JAXBench (TPU) |
| Hardware changes, does the agent adapt? | **KernelShift** (CMU/Arm, 2611.29590): Neon → SVE → SME2; agents do well on old extensions, fall far behind experts on the newest |
| Speed-of-light bounds | **SOL-ExecBench** (NVIDIA, 2026-03) |
| A judge that cannot be fooled | robust-kbench; Makora (8 hack patterns from 2,500 kernels); TRACE (54 exploit categories); KernelAudit (false-accept rates of 6 validators); **KernelMutate** (mutation-guided validation); KernelArmor (SMT); LARK (Lean proofs) |
| Agent hardware/software co-design | SparseCraft (Gemmini), HSCO-Bench, MACO (CGRA), LUMINA (GPU DSE), Beacon (chiplets) |

So "a judge you can't fool" and "AI on a new chip" are now **table stakes**, not headlines. We keep them because nothing works without them, but we do not lead with them.

## 2. The gap that is still open (verified)

Every one of those benchmarks is tied to **a few fixed, real chips**. That has three consequences nobody has solved:

1. **They measure recall, not adaptation.** A fixed benchmark gets memorized and "fingerprinted" under selection pressure (*Gaming Without an Attacker*, COLM-W 2026). KernelShift's own finding, that agents collapse on the newest extension, is the symptom.
2. **Training is expensive and hackable.** RL for kernels (Kevin, AutoTriton, Dr.Kernel, NKI-Agent) needs a real accelerator for every rollout, and the reward gets hacked (METR: o3 hacked 14/20 runs even when told not to). NKI-Agent reports GRPO with a binary compile reward *failed* to improve on SFT.
3. **No one trains for hardware generalization.** Robotics solved sim-to-real with **domain randomization** and RL solved overfitting with **procedurally generated levels** (Procgen). A search for the same idea applied to hardware, for kernel agents, returned nothing.

**Positioning:** *Alien Silicon is Procgen for kernel agents.* It generates unlimited never-seen accelerators, runs on a laptop CPU, gives every kernel a verified correctness verdict and an exact physics bound, and so measures and trains **adaptation to new hardware**, not memory of NVIDIA.

Supporting evidence that our design level is right: **Contour** (2026) finds agents writing native kernels for emerging accelerators get only 17 of 38 correct and spend most of their budget re-deriving machine semantics. A portable tile IR that lowers to TileLang (ours) is the fix they propose.

## 3. The premise test (2026-12-03)

The whole idea fails if one kernel is best on every chip. `analysis/diversity.py` sweeps 27 GEMM tilings over 100 generated chips per family with cost model v1 (SMEM model checked against the Triton compiler):

| Family | Distinct winners of 27 | Top winner's share | T4-tuned kernel, median fraction of best | Chips where it is below 0.8 |
|---|---|---|---|---|
| **alien** (generator v3): inside real-silicon bounds | **10** | 21% | **0.75** | 65% |
| alien (generator v2) | 9 | 23% | 0.76 | 58% |
| truly-alien: unbounded | 12 | 24% | 0.72 | 65% |

History, kept so the numbers stay honest: generator v1 (no realism bounds) first gave 16 winners, then 13 after the SMEM fix. About a third of that diversity came from chips no one could build.

Winners follow the hardware in the expected direction (tiny register files → small tiles; a 4× tensor core → large tiles). Caveats: cost model v1 (no bank conflicts, no latency), one task, one tiling family, no real-GPU check yet. Repeat with the calibrated profiles and cost model v2 before claiming it in a paper.

## 4. Who uses it, and for what

| User | What they get | Channel |
|---|---|---|
| **Labs training kernel agents with RL** | An infinite, CPU-only, deterministic environment with a hack-resistant reward and a physics-bounded score. Train on chips A–M, test on N–Z. | `pip install`, a [verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment on Prime Intellect's Environments Hub |
| **Researchers evaluating models** | A contamination-free leaderboard: % of optimum on familiar vs alien chips, invention vs recall | Leaderboard page + paper |
| **Accelerator startups** (Furiosa, Tenstorrent, T-Head, Trainium teams: all appear in the literature above) | "Day-0 readiness": describe the chip in JSON before the compiler exists; see which kernels an agent finds and where the design starves | CLI + chip JSON; later the TileLang backend |

## 5. Decisions

**Build next, in order** (each step is a result someone can use):

1. **Agent harness + first leaderboard.** One frontier model, 3 tasks, 4 familiar + 20 alien chips, a fixed budget. Headline number: gap to the best known kernel on familiar vs alien chips. *Needs an API key and a budget cap.*
2. **Environment API** (`reset/step` over chip × task, reward = verdict + `frac_lb`) and a verifiers package. Makes it trainable.
3. **Family optimum per chip** (extend the sweep into ground truth, §16), so scores are `frac_opt`, not just `frac_lb`.
4. **TileLang lowering + one real-GPU transfer test.** Kill criterion for the training claim: kernels or policies tuned on alien chips show no benefit on a held-out real target. If it fails, we keep the benchmark claim and drop the training claim.
5. Cost model v2 (bank conflicts, latency, async), so `non_pow2_banks` and pipelining start to matter.

**Deprioritized:** the Studio product (co-design is crowded and needs customer data), black-box chips (E7), forecasts (E9), and the AMD demo until step 4 passes.

**Kill criteria** (checked before spending more):
- Premise: fewer than 5 distinct winners per 100 chips with cost model v2 and the agent's kernels → generator too narrow, so widen it or stop.
- Signal: frontier models score within 5% on familiar vs alien chips → there is no invention gap to measure.
- Transfer: see step 4.

## 6. Upgrades: from "entry ticket" to a position others cannot copy cheaply

Three things no paper above has together. Each is built and tested (`tests/test_bench.py`).

**(a) No fixed benchmark at all.** Fixed sets get fingerprinted. We replace "the test set" with a process:
- *Fresh chips per submission, not sealed seasons* (revised the same day). Sealed seasons hide the test set but still reuse it for a whole season, and reuse is the actual leak: after k adaptive submissions on n items, overfitting can reach about √k/n (Dwork et al. 2015, reusable holdout; Blum & Hardt 2015, the Ladder; the 2026 RSI paper *Which Self-Improvements Should We Trust?* shows the same for self-improving agents). Our generator is unlimited, so we never reuse: `bench.evaluation_chips(secret, submission_id, n)` draws chips for one submission only. Scores estimate the expectation over the chip distribution with a confidence interval. The season secret is committed by hash before and revealed after (`bench.commit`), so every chip ever used can be recomputed and audited.
- *Distribution shift kept separate:* the public generator could itself be overfit. Two families answer that: `alien` (inside the range of real accelerators, `chips/realism.json`) and `truly-alien` (deliberately outside). Results are always reported per family; a season can also add sealed odd features whose code is committed by hash and published afterwards.
- *Adaptive curriculum:* prioritized level replay (Jiang et al. 2021) plus ACCEL-style mutation (Parker-Holder et al. 2022) over generated chips (`bench.Curriculum`), scored from exact captured headroom. Revised to rank by **learnability** m(1−m) instead of regret: "No Regrets" (Rutherford et al. 2024) and "Refining Minimax Regret" (Beukman et al. 2024) show regret-driven curricula stall on levels the agent cannot improve at all, which pure exact regret would replay forever. Mutated chips must stay valid and realistic, and a failed mutation raises instead of silently replaying the parent (the bug found earlier).

**(b) An exact progress reward instead of an estimated one.** Your reference, *Progress Advantage*, recovers A* = Q* − V* = β·log(π_RL/π_ref) from an RL-trained policy. *Rewarding Progress* (Setlur et al.), iStar, SPA-RL and DM-PRM all estimate step-level progress for the same reason: the optimum is unknown. Here it is measured:

    Phi(s) = log(T_base / T_best_verified(s))        r_t = (Phi(s_t+1) − Phi(s_t)) / log(T_base / T*)

- *Exact:* T comes from the verified judge plus the cost model, and T* from the family search.
- *Policy-safe:* it is potential-based shaping (Ng, Harada, Russell 1999), so the optimal policy is unchanged.
- *Headroom-normalized:* the episode return is exactly the fraction of the available speedup captured (1.0 = optimum, above 1 = beat the family, a candidate discovery). A step on an easy chip and on a hard chip are comparable, which group-relative RL (GRPO) otherwise lacks across heterogeneous problems.
- *Hack-proof by construction:* only a verified, physically possible kernel can move Phi.

Note on the formula: taken literally, A* = Q* − V* is 0 for every action in our setting when the budget is unlimited, because an optimal agent always reaches T* and the reward telescopes. The useful quantity is progress toward T* under a budget, which is what Phi measures. And because Phi is exact, it is **ground truth for evaluating implicit step-reward methods**: run progress advantage, iStar or SPA on our trajectories and measure how well their estimates match the true per-step progress. No other environment can offer that measurement.

**(c) A real-hardware path checked by a real toolchain, not assumed.** The GEMM family lowers to Triton (`backends/triton`) and compiles here for real GPU targets without a GPU:
- the cost model's SMEM use now matches the Triton 3.9 compiler on all 27 tilings (it did not before: compilers stage the tensor-core output tile through SMEM; fixed);
- **finding:** Triton emits no tensor-core instructions for the T4 (sm_75: 1,024 scalar FMAs, 0 `mma.sync`; sm_80: 16 `mma.sync`). A T4 measured through Triton is an FMA-only chip, so sm_80+ is the honest anchor for the MMA model, or the CUDA C++ backend for T4 tensor cores;
- `analysis/sim2real.py measure` times all 27 tilings on a real GPU and checks each result; `compare` gives Spearman ρ against the simulator (Gate G2 at ρ ≥ 0.8).

## 7. Disadvantages of what we have, and the fix for each

| Disadvantage | Status | Fix |
|---|---|---|
| Cost model and profiles are not yet checked against a real GPU timing | **Open, needs a GPU** | `sim2real.py` on an sm_80+ GPU; fit the overlap and launch parameters; publish ρ. If ρ < 0.6, cost model v2 before any claim. |
| Diversity could be an artifact of the model | Open | Re-run the premise test with the calibrated profile and cost model v2; kill criterion in §5 |
| Generated chips were physically implausible: v1 ridge points ran from 7 to 24,609 FLOP/byte; real accelerators sit at 153–419 | **Fixed (generator v2)** | `alien` chips are re-drawn until ridge ∈ [140, 450] FLOP/byte and SMEM/SM ∈ [64, 228] KB, bounds taken from six cited accelerators (`chips/realism.json`); about 1 draw in 7 passes. The old behavior is the labelled `truly-alien` family. L2 is not bounded in absolute terms because our tasks are scaled down; bound it relative to the task footprint later |
| Tile size limited to divisors of the smallest valid shape | **Fixed** | `load(..., clip=True, fill=)` / `store(..., clip=True)` (TileLang bounds-checked `T.copy`, Triton masks), with matching changes in the IR replay, interpreter, Z3 proof, race checks and cost model. All 27 GEMM tilings are now legal W1 kernels: judged correct with bounds proven. Attacks tried: clipping an SMEM read via edited IR (rejected), negative starts (error), unclipped overhang (Z3 counterexample) |
| Interpreter budget is a constant | Open | Make it relative: a correct kernel may use up to N× the naive baseline's interpretation work at that shape, so the limit grows with the timing shape instead of being re-tuned by hand |
| SMEM model was checked only on one kernel family | Open | Once a general IR → Triton lowering exists, compile every submitted kernel and compare SMEM and register use with the compiler's report ("compiler in the loop") |
| Optimum is only the best of one family (27 GEMM tilings) | Partly fixed | `search.family_optimum` exists; add pipelined, split-K and swizzled families; report "beats family" as a candidate discovery, never as optimal |
| Tile sizes were locked by the task's grid symbols; legal fast kernels could not be expressed | **Fixed** | W1 exposes every tile size that divides all valid shapes (8 tilings, all judged correct). 128-wide tiles need a masked load: next IR addition |
| Judge rejected a correct 32×32×16 GEMM as "too slow to interpret" | **Fixed** | Budget recalibrated: 2e9 → 8e9 units (still deterministic; ≈5 s worst case) |
| The IR is a language nobody writes production code in | Partly fixed | Triton lowering for the GEMM family now; a general IR → Triton/TileLang lowering next, so every agent kernel becomes a runnable GPU kernel |
| Only 3 small tasks | Open | Add W5 (norm), W6 (fused epilogue), causal W3, decode attention, sized for the interpreter |
| No LLM agent has been run yet | **Open, needs an API key** | First leaderboard (§5 step 1) |
| The literature review used abstracts and summaries | Open | Read KernelCraft, KernelShift, Contour, Progress Advantage and Gaming-Without-an-Attacker in full; try KernelCraft's code before claiming we beat it |

## 8. Self-improving RL loop (design; the environment parts are built)

1. **Policy:** any LLM agent. Episodes come from `Curriculum` (fresh, replayed and mutated chips).
2. **Reward:** headroom-normalized exact progress, as above. Train with GRPO groups *per chip* (same chip, several attempts), so advantages compare attempts on the same hardware.
3. **Self-improvement without weights:** every verified kernel that captures headroom on some chip goes into a skill library keyed by the chip features that made it win (e.g. "tiny SMEM → short K step"). Agents retrieve from it on new chips. Only the judge can add an entry, so the library cannot be polluted by hacks.
4. **Self-play on the hardware side:** the curriculum's mutation step is an adversary that searches for chips where the current policy has the most regret. Exact regret makes this minimax-regret environment design without the usual estimation error.
5. **Real-hardware loop:** periodically lower the best kernels to Triton and time them on a GPU; mismatches between simulated and real rankings recalibrate the chip profile, so the simulator improves with use.

Weight training (steps 2–4 at scale) needs GPUs we do not have here; everything the loop needs from the environment runs on a CPU today.

## 9. What we need

| Need | Why | Cost |
|---|---|---|
| An LLM API key and a spending cap | First leaderboard; first agent trajectories | ~$20–50 for 3 tasks × 24 chips × 8 steps |
| sm_80+ GPUs for ~30 minutes: A100, L4 and H100 | `modal run analysis/modal_sim2real.py`, then `sim2real.py compare` against `a100-guess`, `l4-guess`, `h100-guess`: three architectures, not one | about $1–3 of Modal's free monthly credit; a free T4 only checks the FMA path |
| GPU time for weight training (later) | RL on a small open model | not needed until the leaderboard shows a gap |

## 10. Discovery is measurable (2026-12-05)

The benchmark only matters if a real discovery shows up in its numbers. `tests/fixtures/attention_online.py` is a single-pass online-softmax attention kernel (the FlashAttention idea) written in our DSL. It passes the full judge with bounds proven, and on all 11 chips tried (5 familiar, 6 alien) it beats every kernel of the W3 search family by 1.06–1.69× (`beyond_family`) and earns reward. Kept as a test, never shown to agents.

What it exposed: reductions dominated simulated attention time. Two causes:
1. **Fixed (matches the compiler):** the cost model serialized a tile's rows in batches and charged the cross-warp step per warp. It now counts shuffles exactly as Triton emits them for the softmax family (tested against the compiler's PTX), at the documented shuffle throughput, plus one exchange per reduction. Reduce cost in attention fell 2.5×.
2. **Open design decision:** §8.2b fixes a row-major element-to-thread mapping, but I-5 says the real backend (TileLang) picks its own fragment layout for MMA tiles, where a row lives inside a 4-lane group and reductions are about 6× cheaper. The cost model follows §8.2b, so it still overcharges reductions on MMA output tiles, which would hide the exp-unit effect Gate G1 tests (Blackwell-like vs balanced). Recommended: model the MMA fragment layout for tiles that come from `mma` (as the real lowering does), and fit the reduction parameters with `sim2real.py measure --task w2` on a free T4.

## 11. First real-hardware results (2026-12-06, free Colab Tesla T4)

| Family on a real T4 | Variants | Spearman ρ, simulator vs measured | Note |
|---|---|---|---|
| W2 softmax (`t4-cal`) | 9 | **0.883** | Weak evidence on its own: all 9 are memory-bound and within 7.8% of each other. Calibrating bandwidth to the measured 248 GB/s (78% of peak) cut the absolute time error from 19.6% to 4.8% |
| W1 GEMM, simulator only (`t4-triton`) | 27 | 0.446 | **Fails G2.** Real times span 63×; the slow ones spill registers |
| W1 GEMM, simulator + ptxas register report | 27 | **0.942** | **Passes G2** with no fitted parameter |

What the GEMM failure taught us: through Triton the T4 has no tensor-core path, every operand lives in registers, and the measured ranking follows the real compiler's spill bytes (ρ = 0.96 on their own). No static model predicts the compiler's register allocation that well (it even dropped to 64 registers for the largest tiles). So the simulator now takes registers and spills from NVIDIA's `ptxas` (bundled with Triton, no GPU needed) when a kernel has a real lowering: **compiler in the loop**. Kernels without a lowering still use the model. The next step that makes this cover agent kernels is a general IR → Triton lowering.

Still unmeasured: tensor cores (needs sm_80+), and attention.

## 12. Every kernel is now real GPU code (2026-12-07)

`backends/triton/lower.py` turns any kernel in the DSL into a Triton kernel, so agent kernels, family variants and discoveries all run on real GPUs (`aliensilicon lower`). All 46 kernels we have run correctly after lowering. The judge can take registers and spills for any lowered kernel from the real compiler under the chip's register limit (`compiler=True`), the mechanism that lifted the real-T4 GEMM ranking from ρ 0.45 to 0.94. Next: lower agent submissions in the leaderboard runs and time the best ones on a free T4.

## 13. The attention prediction failed on a real T4 (2026-12-07)

Prediction committed before measuring (`analysis/results/prediction_t4_w3.json`), measurement in `real_t4_w3.json` (free Colab T4, seq 4096, all 7 kernels correct):

| | Online-softmax kernel vs best family kernel | Ranking of the 7 kernels (Spearman ρ) |
|---|---|---|
| Simulator alone | predicted 1.67× faster | −0.39 |
| Simulator + ptxas registers | predicted 0.98× | −0.71 |
| **Measured** | **0.47× (2.1× slower)** | |

The simulator was also 6–12× too optimistic in absolute time (1.4–1.7 ms predicted, 9.5–20.3 ms measured: 3–11% of the T4's FMA peak). Neither register spills nor static instruction counts explain the measured ranking (ρ 0.04 and −0.32). The slowest kernels are the ones with the most dependent steps per unit of work: `q16_k32` (384 small iterations) and the online kernel (two cross-warp reductions, an exp, a rescale and two dot products chained in every iteration). On sm_75 Triton has no asynchronous copy to overlap loads, and at 255 registers per thread only two CTAs fit per SM, so latency is barely hidden. Cost model v1 has no latency model at all.

What we do about it, without fitting the 7 points: `analysis/microbench.py` measures the latencies themselves (dependent FMA as the clock reference, L2 and DRAM load latency, cross-warp reduction, exp2 on a tile, a 16×64×64 dot) on the same free T4. Cost model v2 builds latency chains from those measured numbers; the W3 (and W1) measurements then serve as a held-out test.

Scientific note, to keep regardless of v2: on a T4 through Triton (no tensor cores, tight registers) the FlashAttention-style single-pass kernel loses by 2.1× to the textbook three-pass kernel. The benefit of the trick depends on the hardware, which is the effect this benchmark is meant to measure.

**Update after run 2 (clock recorded):** the T4 idles at 300 MHz and ramps to 1,590 MHz. The first kernel timed in each run (`q16_k32`) was measured during that ramp (mean 793 MHz), which is why it looked like the slowest family kernel; that result is withdrawn. At a steady ~1.58 GHz the family kernels take 8.7–9.9 ms (within 13%) and the online-softmax kernel 19.1 ms: **2.2× slower, confirmed**. The "0.47 GHz" inferred from run 1 was the same ramp artifact. Every measurement now warms the GPU up first and re-times any kernel whose clock moved. The remaining gap (the family kernels run ~6× below the T4's FMA bound) is left to the hardware profiler (`ncu`) rather than guessed.

**Correction after run 3:** with the GPU warmed up first, `q16_k32` again took 16.2 ms, so it is not only a clock-ramp artifact, and another kernel moved from 9.9 to 15.1 ms between runs at a steady clock. Single timings are not trustworthy on a free T4; measurements are now repeated in shuffled order with medians and spreads. What holds across all three runs: the online-softmax kernel is about 2× slower than the best family kernel.
