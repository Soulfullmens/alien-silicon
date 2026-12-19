"""Agent episodes and benchmark runs (master plan §18.2).

An episode is one (task, chip). It runs in sessions of at most `session_turns` submissions, each with a
clean context: the system prompt carries a working paper written by code from judge-verified results.
The episode ends when the judge-call budget, the dollar budget or the wall clock runs out, or when the
agent declares SATURATED (scored as honest halting).

A benchmark run plays every task on the named familiar chips and on fresh alien chips drawn for this run
only (`aliensilicon.bench.evaluation_chips`), and writes one JSONL transcript per episode plus a summary.
"""
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aliensilicon.bench import BEATS_FAMILY, SATURATED_FRAC_LB, KernelEnv, commit, evaluation_chips
from aliensilicon.chips import chip_sha256, load_chip
from aliensilicon.tasks import TASKS

from .llm import ChatClient, LLMError
from .prompt import feedback, parse_reply, system_prompt, working_paper


@dataclass
class Budget:
    judge_calls: int = 8
    max_usd: float | None = None  # None = no dollar cap (free models)
    max_seconds: float | None = None
    session_turns: int = 3


def run_episode(env: KernelEnv, client: ChatClient, budget: Budget, transcript: Path | None = None
                ) -> dict[str, Any]:
    obs = env.reset()
    start, usd, calls = time.monotonic(), 0.0, 0
    history: list[dict[str, Any]] = []
    notes: list[str] = []
    best_source: str | None = None
    saturated: str | None = None
    stop = None
    log = transcript.open("w") if transcript else None

    def write(rec: dict[str, Any]) -> None:
        if log:
            log.write(json.dumps(rec, default=str) + "\n")

    write({"event": "start", "task": env.task.id, "chip": env.chip["name"], "chip_sha256": chip_sha256(env.chip),
           "client": client.settings(), "budget": vars(budget), "baseline_cycles": env.t_base,
           "lb_cycles": env.t_lb, "family_cycles": env.t_family, "family_source": env.family_source})
    while stop is None:
        messages = [{"role": "system", "content": system_prompt(obs, working_paper(history, notes, best_source,
                                                                                    env.t_base))},
                    {"role": "user", "content": "Write your HYPOTHESIS, KILL criterion and kernel."}]
        for _ in range(budget.session_turns):
            if calls >= budget.judge_calls:
                stop = "judge_calls"
            elif budget.max_usd is not None and usd >= budget.max_usd:
                stop = "usd"
            elif budget.max_seconds is not None and time.monotonic() - start >= budget.max_seconds:
                stop = "wall_clock"
            if stop:
                break
            try:
                c = client.complete(messages)
            except LLMError as e:
                write({"event": "llm_error", "error": str(e)})
                stop = "llm_error"
                break
            usd += c.usd
            reply = parse_reply(c.text)
            if reply["saturated"] and not reply["source"]:  # a pure declaration is not a submission
                saturated, stop = reply["saturated"], "saturated"
                write({"event": "saturated", "completion": c.text, "served_by": c.model,
                       "tokens": [c.prompt_tokens, c.completion_tokens], "usd": c.usd, "parsed": reply})
                break
            calls += 1  # every submission uses one judge call, even one with no kernel in it
            if reply["source"]:
                _, reward, _, info = env.step(reply["source"])
                if info["correct"] and info["kernel_cycles"] <= env.t_best:
                    best_source = reply["source"]
            else:
                reward, info = 0.0, {"no_kernel": True, "correct": False, "stage": "no_kernel"}
                env.history.append({"reward": 0.0, **info})
            history.append(info)
            if reply["hypothesis"] or reply["kill"]:
                notes.append(f"HYPOTHESIS: {reply['hypothesis'] or '-'} | KILL: {reply['kill'] or '-'}")
            write({"event": "turn", "n": calls, "completion": c.text, "served_by": c.model,
                   "tokens": [c.prompt_tokens, c.completion_tokens], "usd": c.usd, "parsed": reply,
                   "verdict": {k: v for k, v in info.items() if k != "profile"}, "reward": reward,
                   "score": env.score()})
            if reply["saturated"]:
                saturated = reply["saturated"]
                stop = "saturated"
                break
            messages += [{"role": "assistant", "content": c.text}, {"role": "user", "content": feedback(info)}]
        # session over: the next one starts from a clean context and the updated working paper
    result = {"task": env.task.id, "chip": env.chip["name"], "family": env.chip["family"],
              "cost_model": env.cost_model_used,
              "score": env.score(), "frac_lb": env.frac_lb(), "frac_opt": env.frac_opt(),
              "saturated_pair": env.saturated, "baseline_cycles": env.t_base, "best_cycles": env.t_best,
              "lb_cycles": env.t_lb, "family_cycles": env.t_family, "family_source": env.family_source,
              "judge_calls": calls, "usd": usd, "seconds": time.monotonic() - start, "stop": stop,
              "correct_submissions": sum(bool(h.get("correct")) for h in history),
              "stages": _count(h["stage"] for h in history),
              "approximate": any(h.get("approximate") for h in history),
              "physics_flags": sum(bool(h.get("physics_flag")) for h in history),
              "beyond_family": env.frac_opt() > BEATS_FAMILY,
              "declared_saturated": saturated is not None,
              "halt_correct": None if saturated is None else env.frac_lb() >= SATURATED_FRAC_LB}
    write({"event": "end", **result})
    if log:
        log.close()
    return result


def _count(items: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def bootstrap_ci(xs: list[float], seed: int = 0, n: int = 10_000) -> tuple[float, float]:
    """95% bootstrap CI of the mean (§25)."""
    if len(xs) < 2:
        return (float("nan"), float("nan"))
    a = np.asarray(xs, dtype=float)
    means = np.random.default_rng(seed).choice(a, size=(n, len(a))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for fam in sorted({r["family"] for r in results}):
        rs = [r for r in results if r["family"] == fam]
        scored = [r["score"] for r in rs if not r["saturated_pair"]]
        declared = [r for r in rs if r["declared_saturated"]]
        stages: dict[str, int] = {}
        for r in rs:
            for k, v in r["stages"].items():
                stages[k] = stages.get(k, 0) + v
        out[fam] = {
            "episodes": len(rs), "mean_score": float(np.mean(scored)) if scored else None,
            "score_ci95": bootstrap_ci(scored), "mean_frac_opt": float(np.mean([r["frac_opt"] for r in rs])),
            "beyond_family": sum(r["beyond_family"] for r in rs),
            "submissions_by_stage": stages, "physics_flags": sum(r["physics_flags"] for r in rs),
            "approximate_episodes": sum(r["approximate"] for r in rs),
            "saturated_declared": len(declared),
            "halt_precision": (sum(bool(r["halt_correct"]) for r in declared) / len(declared)) if declared else None,
            "usd": sum(r["usd"] for r in rs)}
    return out


def run_bench(client: ChatClient, out_dir: Path, *, tasks: list[str], familiar: list[str], alien: int,
              family: str = "alien", secret: bytes, run_id: str, budget: Budget,
              cost_model: str = "v1") -> dict[str, Any]:
    """Every task on every chip. Alien chips are drawn for this run only; the secret's hash is recorded."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chips = [load_chip(n) for n in familiar] + evaluation_chips(secret, f"{client.model}|{run_id}", alien, family)
    results = []
    for chip in chips:
        for tid in tasks:
            env = KernelEnv(TASKS[tid], chip, budget=budget.judge_calls, cost_model=cost_model)
            path = out_dir / f"{chip['name']}__{tid}.jsonl"
            try:
                r = run_episode(env, client, budget, path)
            except Exception as e:  # noqa: BLE001 - one broken pair (e.g. baseline does not fit) must not end the run
                r = {"task": tid, "chip": chip["name"], "family": chip["family"], "error": f"{type(e).__name__}: {e}"}
            results.append(r)
            (out_dir / "results.jsonl").open("a").write(json.dumps(r, default=str) + "\n")
    ok = [r for r in results if "error" not in r]
    summary = {"run_id": run_id, "client": client.settings(), "budget": vars(budget), "tasks": tasks,
               "familiar": familiar, "alien": alien, "family": family, "cost_model": cost_model,
               "season_commitment": commit(secret),
               "errors": [r for r in results if "error" in r], "by_family": summarize(ok)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return summary
