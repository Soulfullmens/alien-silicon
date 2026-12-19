"""Measure an agent run's best kernels on a real GPU (the pre-registered check of 2026-12-19).

    python analysis/verify_agent.py pack runs/<run> > agent_kernels.json   # offline: best kernel per episode
    python analysis/verify_agent.py measure agent_kernels.json              # on the T4: prints one JSON line

For each episode: the agent's best kernel, the task baseline and the family's best variant on the chip,
all lowered by the generic IR -> Triton lowering and timed in 3 shuffled rounds at the task's timing shape.
Only these measured times are claimed as real speedups.
"""
import json
import sys
from pathlib import Path


def pack(run: Path) -> dict:
    from aliensilicon.search import family_sources

    out = {"run": run.name, "episodes": {}}
    for path in sorted(run.glob("*__*.jsonl")):
        recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        start = next(r for r in recs if r["event"] == "start")
        best, best_cyc = None, start["baseline_cycles"]
        for r in recs:
            v = r.get("verdict") or {}
            if r["event"] == "turn" and v.get("correct") and v.get("kernel_cycles") is not None \
                    and v["kernel_cycles"] < best_cyc:
                best, best_cyc = r["parsed"]["source"], v["kernel_cycles"]
        task = start["task"]
        out["episodes"][path.stem] = {"task": task, "agent_best": best, "agent_best_predicted_cycles": best_cyc,
                                      "baseline_predicted_cycles": start["baseline_cycles"],
                                      "family_predicted_cycles": start["family_cycles"],
                                      "family_variants": family_sources(task)}
    return out


def measure(path: Path) -> None:
    from aliensilicon.tasks import TASKS
    from backends.triton.lower import measure as measure_lowered
    from judge.static_check import build_submission

    packed = json.loads(path.read_text())
    res = {"run": packed["run"], "episodes": {}}
    for name, ep in packed["episodes"].items():
        task = TASKS[ep["task"]]
        srcs = {"baseline": task.baseline_source(), **{f"family:{n}": s for n, s in ep["family_variants"].items()}}
        if ep["agent_best"]:
            srcs["agent_best"] = ep["agent_best"]
        kernels = {n: next(iter(build_submission(s).values())) for n, s in srcs.items()}
        r = measure_lowered(kernels, task, task.timed)
        res["device"] = r.get("device")
        res["episodes"][name] = {n: {k: v[k] for k in ("ms", "spread", "sm_mhz_mean", "correct", "error") if k in v}
                                 for n, v in r["results"].items()}
        print(name, "done", file=sys.stderr, flush=True)
    print(json.dumps(res, separators=(",", ":")))


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        print(json.dumps(pack(Path(sys.argv[2])), indent=1))
    else:
        measure(Path(sys.argv[2]))
