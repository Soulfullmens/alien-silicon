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
        chip = load_chip(a.chip) if a.chip else None
    except ChipError as e:
        p.error(str(e))
    if a.cmd == "profile":
        return _profile(a, task, chip)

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
