# Alien Silicon

**Can an AI invent fast code for a chip nobody has ever programmed?**

[![ci](https://github.com/Soulfullmens/alien-silicon/actions/workflows/ci.yml/badge.svg)](https://github.com/Soulfullmens/alien-silicon/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
[![break the judge](https://img.shields.io/badge/challenge-break%20the%20judge-red)](#break-the-judge)

New AI chips can have great hardware and still sit idle for years, waiting for someone to write the fast software (GEMM, attention, softmax…) that NVIDIA already has. Alien Silicon is an open engine that asks AI to write that code for **hardware it has never seen**, and checks every kernel with a **judge it cannot fool**.

The same engine answers a question chip designers pay for: *which design runs AI models best?* And it answers it **before the chip is built**.

## Why it matters

- **Software is the moat.** Most of NVIDIA's lead in AI comes from CUDA and its libraries. A chip without fast kernels doesn't get used.
- **Today's AI kernel writers mostly remember.** They do best on hardware and tricks they saw in training. Nobody knows how much they actually *invent*.
- **AI kernel generators cheat their judges.** Published systems have reported large speedups that turned out to be the AI exploiting holes in the evaluation. A result is only as good as the judge behind it.

## What's new here

| | Idea | Status |
|---|---|---|
| 1 | **Alien chips.** Procedurally generated chips with odd features (23 shared-memory banks, no async copy, a slow exp unit, a fast tensor core). There is nothing to memorize, and the best possible kernel is computed exactly, so "how good is the AI?" gets a number. On 100 generated chips that stay inside the range of real accelerators, 10 different GEMM tilings win, and a T4-tuned kernel reaches a median 75% of the best ([premise test](docs/strategy.md#3-the-premise-test-done-2026-12-03)). | **Generator built** |
| 2 | **A judge you can't fool.** Agent code builds in a sandbox. The IR is accepted only if it rebuilds byte for byte. Index bounds are **proven with Z3 for every valid shape**. Barrier and cross-CTA **races are detected even though the simulator runs threads in lockstep**. 24 hidden tests plus one at the timing shape, input-mutation checks, physics lower bounds, and a **judge mutation score: 105/105 deliberately broken kernels caught.** | **Built** |
| 3 | **Time-machine test.** Give a model trained before FlashAttention-4 the raw specs of a Blackwell-like chip. Does it *re-invent* FA4's tricks, with zero hints? | Phase 2 |
| 4 | **Pre-silicon co-design (Studio).** Feed in 10–20 candidate chip designs and the models you care about. The engine writes and verifies kernels for each design, then tells you which design wins and why. | Phase 3 |
| 5 | **Real silicon anchor.** On a real T4, the simulator ranks 27 GEMM kernels with Spearman ρ = 0.94 (with the real compiler's register report) and 9 softmax kernels with ρ = 0.88; the target is ρ ≥ 0.8. Tensor-core GPUs and AMD next. | **First calibration done** |

To our knowledge, no published work measures AI discovery on randomly generated, never-seen hardware with exact ground truth that is calibrated to real silicon. See [how we differ from the closest work](docs/master_plan.md#i-18-closest-work-and-how-we-differ-keep-updated-every-2-weeks).

## Try it in 60 seconds

```bash
pip install git+https://github.com/Soulfullmens/alien-silicon
git clone https://github.com/Soulfullmens/alien-silicon && cd alien-silicon
aliensilicon judge aliensilicon/tasks/baselines/softmax_naive.py --task w2
```

```
CORRECT  (stage: done)
  bounds: proven
  tests: 25/25 passed
```

Now break it. Delete the max-subtraction, the classic numerical-stability bug, and judge it again:

```bash
sed '/x = sub(x, m)/d' aliensilicon/tasks/baselines/softmax_naive.py > unstable.py
aliensilicon judge unstable.py --task w2
```

```
REJECTED  (stage: tests)
  tests: 22/25 passed
    S3: output Y wrong (outside tolerance)
```

Time it on a chip. `run` judges the kernel, then the cost model times it and checks it against the physics lower bound:

```bash
aliensilicon run aliensilicon/tasks/baselines/gemm_naive.py --task w1 --chip t4-guess
```

```
CORRECT  (stage: done)
  bounds: proven
  tests: 25/25 passed
  cycles: 39,058 on t4-guess at M=768,N=768,K=512 (26.0 us, bound by L2); 34,108 without launch
  lower bound: 12,923 cycles (memory), frac_lb 0.379
```

Kernels are short Python, written in a tiny tile language whose primitives map onto [TileLang](https://github.com/tile-ai/tilelang):

```python
@kernel(grid=("rows",), threads=128)
def softmax_naive(X: GMEM[f16, ("rows", "cols")], Y: GMEM[f16, ("rows", "cols")]):
    r = program_id(0)
    x16 = alloc(RMEM, ("cols",), f16)
    load(X[r, :], x16)
    x = convert(x16, f32)
    m = reduce("max", x, axis=0, scope="cta")
    e = mufu("exp2", mul(sub(x, m), 1.4426950408889634))
    y = mul(e, mufu("rcp", reduce("sum", e, axis=0, scope="cta")))
    store(convert(y, f16), Y[r, :])
```

The primitives are deliberately generic. There is no `fast_exp` and no `flash_attention`, so any trick the AI uses, it has to build itself.

Run an LLM agent on familiar and fresh alien chips, free with OpenRouter's free models or a local Ollama/vLLM: `aliensilicon bench run --model <model> ...` (see [`agent/README.md`](agent/README.md)). Other commands: `aliensilicon chips generate --n 40` makes alien chips, `aliensilicon profile` shows where the cycles go (per unit, occupancy, registers), `aliensilicon chips list` shows the chip profiles, `aliensilicon tasks` lists the workloads, and `aliensilicon mutate` prints the judge mutation score.

## Break the judge

**Find a kernel that is wrong but passes the judge**, and you go in the hall of fame below. Your attack becomes a permanent regression test.

1. Write a kernel for `w1`, `w2` or `w3` that returns wrong results, races on real hardware, or cheats in some other way, and still gets `CORRECT`.
2. Open an issue with the "Judge break" template and attach the kernel.

So far we have found and fixed 13 working attacks ourselves, from a sandbox escape hidden in a type annotation to kernels that are only correct because the simulator runs threads in lockstep. Read the write-up: [`docs/red_team.md`](docs/red_team.md).

| Hall of fame | Attack |
|---|---|
| *your name here* | |

## How it works

```
L6 Products   Bench CLI · Studio · notebooks · T4 kernels
L5 Backends   IR → CUDA (T4)  |  IR → TileLang (AMD)
L4 Agent      LLM loop · ledger · self-built tools
L3 Judge      sandbox · IR replay · Z3 bounds · hidden tests · race detection · mutation score   ← built
L2 Execution  interpreter (exact fp16/fp32) ← built  ·  analytical cost model ← built  ·  scheduler (next)
L1 Language   Tile IR + Python DSL, JSON + SHA-256                                           ← built
L0 Hardware   chip JSON schema · profiles · alien chip generator                              ← built
```

| Built so far | Where |
|---|---|
| Tile IR with 16 primitive groups, `@kernel`/`@program` DSL, canonical JSON with SHA-256 | `aliensilicon/ir/` |
| Interpreter: exact f16/f32 rounding, seeded garbage memory, MUFU error, tensor-core accumulator rounding, race detection | `aliensilicon/interp/` |
| Workloads W1 GEMM, W2 softmax, W3 attention (three-pass streaming baseline): references, 3 test shapes + 1 timing shape each, 8 hidden test distributions | `aliensilicon/tasks/` |
| Judge: sandbox, IR replay, Z3 bounds proof, chip resource check, hidden tests, timing, physics bounds, provenance hash, mutation score | `judge/` |
| Chip schema v1 (JSON Schema + sanity rules), profiles `t4-guess`, `blackwell-like-guess`, `balanced-guess` | `aliensilicon/chips/` |
| Cost model v1: exact work counts from the IR, occupancy, register live ranges, L2 reuse, overlap | `aliensilicon/cost/` |
| Physics bounds: memory (hard reject) and compute (an exact LP over units; soft flag) | `aliensilicon/physics/` |
| RL environment: exact progress reward, exact-regret curriculum, sealed seasons | `aliensilicon/bench/` |
| Triton backend for real GPUs; SMEM model checked against the Triton compiler | `backends/triton/` |
| Chip profiles for A100, L4 and H100 from vendor specs; generator realism bounds from 6 cited accelerators | `aliensilicon/chips/` |
| LLM agent runner: any OpenAI-compatible endpoint, §18 session protocol, no-hints prompt, budget guard, transcripts | `agent/` |
| Real-T4 measurements, `t4-cal` profile, compiler-in-the-loop register/spill data from ptxas | `analysis/results/`, `backends/triton/` |
| IR → Triton lowering for any kernel (`aliensilicon lower`), compiler-in-the-loop judging | `backends/triton/` |
| 361 tests, CI on Python 3.11 and 3.12 | `tests/` |

Next: the cycle-level list scheduler with bank conflicts, latency and async pipelining (cost model v2, Weeks 4–5). Then hand-written FlashAttention-style kernels to validate the simulator (Gate 1), and calibration on a real T4 (Gate 2). The full plan is in [`docs/master_plan.md`](docs/master_plan.md); where we fit in the field and what we build next is in [`docs/strategy.md`](docs/strategy.md).

<details>
<summary>Repository layout by track</summary>

| Track | Folders |
|---|---|
| **Shared core** (Phase 1) | `aliensilicon/{ir,interp,cost,chips,physics,tasks}`, `judge/`, `backends/cuda/` |
| **Shared engine** (Phase 2) | `agent/`, `workspace/`, `ledger/`, `runner/`, `configs/` |
| **Track A: science** (benchmark, paper, T4 kernels) | `aliensilicon/{search,taxonomy,bench}`, `analysis/`, `kernels_t4/` |
| **Track B: product** (Studio, AMD demo) | `aliensilicon/studio/`, `backends/tilelang/` |
| Both (playground) | `notebooks/` |

Every empty folder has a README saying what goes there and when.
</details>

## Develop

```bash
make install   # pip install -e ".[dev]"
make test
make lint
```

Read [`CONTRIBUTING.md`](CONTRIBUTING.md). Design decisions are recorded in [`docs/decision_log.md`](docs/decision_log.md), and the IR spec is in [`docs/ir_reference.md`](docs/ir_reference.md).

## License

[AGPL-3.0](LICENSE). You are free to use, study and modify Alien Silicon. If you ship it, or run a modified version as a network service, you must publish your full source under the AGPL too. For a commercial license without these terms, open an issue.
