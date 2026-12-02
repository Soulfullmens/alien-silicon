# Strategy: where Alien Silicon fits, and what we build next

Written 2026-12-03 after a literature and industry sweep. Re-check every 2 weeks (master plan I-18).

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

## 3. The premise test (done, 2026-12-03)

The whole idea fails if one kernel is best on every chip. `analysis/diversity.py` sweeps 27 GEMM tilings over 100 generated chips with cost model v1:

| Result | Value |
|---|---|
| Distinct winning tilings | **16** of 27 |
| Share of chips won by the most common tiling | 26% |
| T4-tuned kernel on alien chips, median fraction of the best | **0.70** |
| Chips where the T4-tuned kernel is below 0.8 of the best | 69% |

Winners follow the hardware in the expected direction (tiny register files → 32×32 tiles; 4× tensor core → large tiles; tiny SMEM → large output tile with a short K step). Caveat: cost model v1 (no bank conflicts, no latency), one task, one tiling family. Repeat with v2 and the agent's own kernels before claiming it in a paper.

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
