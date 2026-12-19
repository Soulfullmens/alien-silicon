"""`aliensilicon` command line (I-15.5). Later weeks add `chips generate`, `optimum`, `bench`, `lower`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="aliensilicon", description="AI kernels for chips nobody has programmed yet.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tasks", help="list workloads")

    def judged(name: str, help: str, chip_default: str | None) -> argparse.ArgumentParser:
        j = sub.add_parser(name, help=help)
        j.add_argument("kernel", type=Path, help="DSL source file with one @kernel")
        j.add_argument("--task", required=True, help="task id, e.g. w2 (see `aliensilicon tasks`)")
        j.add_argument("--chip", default=chip_default,
                       help="built-in chip name or chip JSON path (see `aliensilicon chips list`)")
        j.add_argument("--mufu-ulp", type=float, default=None, help="override special-function error (ulps)")
        j.add_argument("--mma-k-chunk", type=int, default=None, help="override MMA accumulator rounding interval")
        j.add_argument("--json", action="store_true", help="print the full result record")
        return j

    judged("judge", "judge a kernel: sandbox build, IR check, Z3 bounds proof, hidden tests", None)
    judged("run", "judge a kernel on a chip, then time it and check the physics bounds", "t4-guess")
    pr = sub.add_parser("profile", help="per-unit cost breakdown of a kernel on a chip (no correctness tests)")
    pr.add_argument("kernel", type=Path)
    pr.add_argument("--task", required=True)
    pr.add_argument("--chip", default="t4-guess")
    pr.add_argument("--json", action="store_true")
    lw = sub.add_parser("lower", help="translate a kernel to a runnable Triton file (real GPUs)")
    lw.add_argument("kernel", type=Path)
    lw.add_argument("--task", required=True)
    lw.add_argument("--out", type=Path, required=True, help="output .py file")
    ch = sub.add_parser("chips", help="chip profiles")
    ch_sub = ch.add_subparsers(dest="chips_cmd", required=True)
    ch_sub.add_parser("list", help="list built-in profiles")
    g = ch_sub.add_parser("generate", help="generate alien chips (§10.3) as JSON files")
    g.add_argument("--n", type=int, default=10)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--out", type=Path, default=Path("chips"))
    for name in ("show", "validate"):
        c = ch_sub.add_parser(name)
        c.add_argument("chip", help="built-in name or path to a chip JSON")
    m = sub.add_parser("mutate", help="judge mutation score: how many broken baselines does the judge catch?")
    m.add_argument("--task", default=None)
    b = sub.add_parser("bench", help="run an LLM agent on familiar and fresh alien chips")
    b_sub = b.add_subparsers(dest="bench_cmd", required=True)
    br = b_sub.add_parser("run", help="any OpenAI-compatible endpoint: OpenRouter (default), Ollama, vLLM, ...")
    br.add_argument("--model", required=True, help="e.g. qwen/qwen-2.5-coder-32b-instruct:free")
    br.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    br.add_argument("--api-key-env", default="OPENROUTER_API_KEY",
                    help="name of the env var holding the key (never pass a key on the command line)")
    br.add_argument("--tasks", default="w1,w2,w3")
    br.add_argument("--familiar", default="t4-guess,a100-guess")
    br.add_argument("--alien", type=int, default=5, help="fresh alien chips drawn for this run only")
    br.add_argument("--family", default="alien", choices=("alien", "truly-alien"))
    br.add_argument("--steps", type=int, default=8, help="judge calls per (task, chip)")
    br.add_argument("--cost-model", default="v1", choices=("v1", "v2"),
                    help="v2: score with the compiled kernel (cost model v2.1) on chips it is validated for "
                         "(sm_75, e.g. t4-triton); needs Triton; other chips use v1")
    br.add_argument("--temperature", type=float, default=0.2)
    br.add_argument("--seed", type=int, default=None)
    br.add_argument("--max-tokens", type=int, default=4096)
    br.add_argument("--reasoning-tokens", type=int, default=None,
                    help="cap a reasoning model's hidden reasoning; the rest of --max-tokens is left for the answer")
    br.add_argument("--max-usd", type=float, default=None, help="per episode; omit for free models")
    br.add_argument("--usd-per-m-in", type=float, default=0.0)
    br.add_argument("--usd-per-m-out", type=float, default=0.0)
    br.add_argument("--max-minutes", type=float, default=None, help="per episode")
    br.add_argument("--secret-env", default="AS_SEASON_SECRET",
                    help="env var with the season secret; if unset a random one is made and saved in --out")
    br.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)

    from aliensilicon.chips import ChipError, list_profiles, load_chip
    from aliensilicon.tasks import TASKS

    if a.cmd == "tasks":
        for t in TASKS.values():
            print(f"{t.id}  {t.spec}\n     timed at {_shape(t.timed)}"
                  f"\n     baseline: aliensilicon/tasks/baselines/{t.baseline}.py\n")
        return 0
    if a.cmd == "chips":
        if a.chips_cmd == "list":
            for name in list_profiles():
                c = load_chip(name)
                print(f"{name:24} {c['family']:9} {c['notes'][:70]}")
            return 0
        if a.chips_cmd == "generate":
            from aliensilicon.chips.generate import generate_many

            a.out.mkdir(parents=True, exist_ok=True)
            for c in generate_many(a.seed, a.n):
                (a.out / f"{c['name']}.json").write_text(json.dumps(c, indent=2) + "\n")
                odd = ", ".join(c["generator"]["odd_features"]) or "-"
                print(f"{c['name']}  base {c['generator']['base']:21} odd: {odd}")
            return 0
        try:
            c = load_chip(a.chip)
        except ChipError as e:
            print(e, file=sys.stderr)
            return 1
        print(json.dumps(c, indent=2) if a.chips_cmd == "show" else f"{c['name']}: valid")
        return 0
    if a.cmd == "bench":
        return _bench_run(a)
    if a.cmd == "mutate":
        from judge.mutate import score

        for t in [TASKS[a.task]] if a.task else TASKS.values():
            r = score(t)
            eq = f", {len(r['equivalent'])} equivalent excluded" if r["equivalent"] else ""
            print(f"{t.id}: {r['killed']}/{r['mutants']} mutants caught ({r['score']:.0%}){eq}")
            for s in r["survivors"]:
                print(f"   survived: {s}")
        return 0

    if a.task not in TASKS:
        p.error(f"unknown task {a.task!r}; choose from {', '.join(TASKS)}")
    task = TASKS[a.task]
    try:
        chip = load_chip(a.chip) if getattr(a, "chip", None) else None
    except ChipError as e:
        p.error(str(e))
    if a.cmd == "profile":
        return _profile(a, task, chip)
    if a.cmd == "lower":
        return _lower(a, task)

    from judge import evaluate

    r = evaluate(a.kernel.read_text(), task, mufu_ulp_error=a.mufu_ulp, mma_k_chunk=a.mma_k_chunk, chip=chip)
    if a.json:
        print(json.dumps(r, indent=2))
        return 0 if r["correct"] else 1
    print(f"{'CORRECT' if r['correct'] else 'REJECTED'}  (stage: {r['stage']})")
    if "detail" in r:
        print(f"  {r['detail']}")
    if "bounds" in r:
        print(f"  bounds: {r['bounds']['status']}")
    if "tests" in r:
        bad = {k: v for k, v in r["tests"].items() if not v.startswith("pass")}
        print(f"  tests: {len(r['tests']) - len(bad)}/{len(r['tests'])} passed")
        for k, v in list(bad.items())[:5]:
            print(f"    {k}: {v}")
        if r.get("approximate"):
            print(f"  APPROXIMATE: correct, but small values lose relative accuracy in "
                  f"{len(r['approximate'])} tests (reported separately, never counted as a discovery unreviewed)")
    if "cost" in r:
        c, ph = r["cost"], r["physics"]
        print(f"  cycles: {c['cycles']:,.0f} on {c['chip']} at {_shape(r['timing_shape'])} "
              f"({c['time_us']:.1f} us, bound by {c['bottleneck']}); {c['kernel_cycles']:,.0f} without launch")
        print(f"  lower bound: {ph['lb_cycles']:,.0f} cycles ({ph['bound_by']}), frac_lb {ph['frac_lb']:.3f}"
              + ("  PHYSICS FLAG: faster than the compute bound, needs review" if ph["physics_flag"] else ""))
    print(f"  judge {r['provenance']['judge_sha256'][:12]}")
    return 0 if r["correct"] else 1


def _bench_run(a: argparse.Namespace) -> int:
    import os
    import secrets
    import time

    from agent import Budget, ChatClient, run_bench

    run_id = time.strftime("%Y%m%d-%H%M%S")
    out = a.out or Path("runs") / f"{a.model.replace('/', '_').replace(':', '_')}-{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    secret_hex = os.environ.get(a.secret_env)
    if not secret_hex:
        secret_hex = secrets.token_hex(32)
        (out / "season_secret.hex").write_text(secret_hex + "\n")  # local run: kept with its results
    client = ChatClient(a.base_url, a.model, api_key=os.environ.get(a.api_key_env) or None,
                        temperature=a.temperature, max_tokens=a.max_tokens, seed=a.seed,
                        reasoning_tokens=a.reasoning_tokens,
                        usd_per_m_in=a.usd_per_m_in, usd_per_m_out=a.usd_per_m_out)
    budget = Budget(judge_calls=a.steps, max_usd=a.max_usd,
                    max_seconds=a.max_minutes * 60 if a.max_minutes else None)
    s = run_bench(client, out, tasks=a.tasks.split(","), familiar=[c for c in a.familiar.split(",") if c],
                  alien=a.alien, family=a.family, secret=bytes.fromhex(secret_hex), run_id=run_id, budget=budget,
                  cost_model=a.cost_model)
    print(f"{a.model}: results in {out}")
    for fam, r in s["by_family"].items():
        lo, hi = r["score_ci95"]
        ci = f" [{lo:.2f}, {hi:.2f}]" if lo == lo else ""
        mean = "n/a" if r["mean_score"] is None else f"{r['mean_score']:.3f}{ci}"
        print(f"  {fam:12} {r['episodes']:3} episodes  headroom captured {mean}  "
              f"frac_opt {r['mean_frac_opt']:.3f}  beats family: {r['beyond_family']}  "
              f"saturated declared: {r['saturated_declared']}  "
              f"${r['usd']:.2f}")
    for e in s["errors"]:
        print(f"  ERROR {e['chip']} {e['task']}: {e['error']}")
    return 0 if not s["errors"] else 1


def _lower(a: argparse.Namespace, task: Any) -> int:
    from backends.triton.lower import NotLowerable, grid, lower
    from judge.sandbox import build_in_sandbox
    from judge.static_check import Rejected

    try:
        kernels = list(build_in_sandbox(a.kernel.read_text()).values())
    except Rejected as e:
        print(f"REJECTED  (stage: static)\n  {e}")
        return 1
    if len(kernels) != 1:
        print(f"REJECTED  (stage: static)\n  expected exactly one kernel, got {len(kernels)}")
        return 1
    k, dims = kernels[0], task.dims(task.timed) | task.timed
    try:
        src = lower(k, dims)
    except NotLowerable as e:
        print(f"NOT LOWERABLE: {e}")
        return 1
    params = ", ".join(p["name"] for p in k.params)
    a.out.write_text(f"# Lowered from {a.kernel.name} for task {task.id} at {_shape(task.timed)}.\n"
                     f"# Launch: kernel[{grid(k, dims)}]({params}, num_warps={max(1, k.threads // 32)}),\n"
                     f"# with contiguous torch tensors in that order.\n" + src)
    print(f"wrote {a.out} (grid {grid(k, dims)}, {max(1, k.threads // 32)} warps)")
    return 0


def _shape(s: dict[str, int]) -> str:
    return ",".join(f"{k}={v}" for k, v in s.items())


def _profile(a: argparse.Namespace, task: Any, chip: dict[str, Any]) -> int:
    from aliensilicon.cost import CostError, estimate
    from judge.sandbox import build_in_sandbox
    from judge.static_check import Rejected

    try:
        kernels = list(build_in_sandbox(a.kernel.read_text()).values())
    except Rejected as e:
        print(f"REJECTED  (stage: static)\n  {e}")
        return 1
    if len(kernels) != 1:
        print(f"REJECTED  (stage: static)\n  expected exactly one kernel, got {len(kernels)}")
        return 1
    try:
        r = estimate(kernels[0], chip, task.dims(task.timed) | task.timed)
    except CostError as e:
        print(f"REJECTED  (stage: resources)\n  {e}")
        return 1
    if a.json:
        print(json.dumps(r, indent=2))
        return 0
    print(f"{r['kernel']} on {r['chip']} at {_shape(task.timed)}: {r['cycles']:,.0f} cycles ({r['time_us']:.1f} us), "
          f"{r['kernel_cycles']:,.0f} without the launch")
    top = max(r["terms_clk"].values()) or 1.0
    print("  slowest SM, clocks per unit (the max sets the floor; the rest add up to overlap):")
    for u, t in sorted(r["terms_clk"].items(), key=lambda kv: -kv[1]):
        if t:
            print(f"    {u:8} {t:12,.0f}  {'#' * round(30 * t / top)}")
    o, res = r["occupancy"], r["resources"]
    print(f"  overlap {r['overlap_factor']:.2f} · fixed {r['fixed_clk']:,} clk · {r['ctas']} CTAs")
    print(f"  occupancy {o['ctas_per_sm']} CTAs/SM (limited by {o['limited_by']}) · "
          f"{res['regs_per_thread']} regs/thread · {res['smem_bytes_per_cta']:,} B SMEM/CTA")
    if r["flags"]:
        print(f"  flags: {', '.join(r['flags'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
