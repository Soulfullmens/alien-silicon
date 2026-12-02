"""Deterministic judge (§14). Read-only for agents. No LLM ever decides pass/fail.

`evaluate(source, task)` is the full pipeline for one submission:
  1. build in the sandbox, AST allow-list inside it   (judge.sandbox, judge.static_check)
  2. re-validate the returned IR by replaying it       (judge.ir_check)
  3. prove index bounds for every valid shape          (judge.bounds)
  4. hidden tests over every task shape                (judge.correctness)
With a chip (Week 3), the chip also sets the interpreter numerics (MUFU error, MMA rounding), and:
  2b. resources: the kernel must fit the chip at every shape (SMEM, TMEM, threads, dtypes, units)
  5.  timing: cost model at the task's timing shape     (aliensilicon.cost)
  6.  physics: cycles below the memory lower bound reject the kernel; below the compute
      bound only set `physics_flag` for review        (aliensilicon.physics)
Every result carries the judge hash, so a number can always be traced to the code that made it.
"""
from __future__ import annotations

import hashlib
import platform
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
# Everything that can change a verdict.
_HASHED = ("judge", "aliensilicon/ir", "aliensilicon/interp", "aliensilicon/tasks", "aliensilicon/chips",
           "aliensilicon/cost", "aliensilicon/physics")


def judge_hash() -> str:
    h = hashlib.sha256()
    for d in _HASHED:
        for f in sorted((_ROOT / d).rglob("*.py")):
            h.update(str(f.relative_to(_ROOT)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def provenance() -> dict[str, Any]:
    import numpy as np  # lazy: the sandbox child imports this package without site-packages

    from .sandbox import isolation

    return {"judge_sha256": judge_hash(), "numpy": np.__version__, "python": platform.python_version(),
            "sandbox": isolation()}


def evaluate(source: str, task: Any, *, seed: int = 0, mufu_ulp_error: float | None = None,
             mma_k_chunk: int | None = None, chip: dict[str, Any] | None = None) -> dict[str, Any]:
    """Judge one submission (DSL source with exactly one kernel). Never raises on bad input.

    Explicit `mufu_ulp_error` / `mma_k_chunk` override the chip's values.
    """
    from aliensilicon.chips import chip_sha256, numerics
    from aliensilicon.cost import CostError, check_fits, estimate
    from aliensilicon.physics import check as physics_check

    from .bounds import prove_bounds
    from .correctness import approximate, passed, run_tests
    from .sandbox import build_in_sandbox
    from .static_check import Rejected

    num = numerics(chip) if chip else {"mufu_ulp_error": 0.0, "mma_k_chunk": None}
    if mufu_ulp_error is not None:
        num["mufu_ulp_error"] = mufu_ulp_error
    if mma_k_chunk is not None:
        num["mma_k_chunk"] = mma_k_chunk
    record: dict[str, Any] = {"task": task.id, "seed": seed, "provenance": provenance(), "correct": False,
                              "numerics": num}
    if chip:
        record["chip"] = {"name": chip["name"], "sha256": chip_sha256(chip)}
    try:
        built = build_in_sandbox(source)
    except Rejected as e:
        return {**record, "stage": "static", "detail": str(e)}
    kernels = list(built.values())
    if len(kernels) != 1:
        return {**record, "stage": "static", "detail": f"expected exactly one kernel, got {len(kernels)}"}
    kernel = kernels[0]
    record["ir_sha256"] = kernel.sha256()
    bounds = prove_bounds(kernel, task)
    record["bounds"] = bounds
    if bounds["status"] == "failed":
        return {**record, "stage": "bounds", "detail": bounds["detail"]}
    if chip:
        try:
            for shape in (*task.shapes, task.timed):
                check_fits(kernel, chip, task.dims(shape) | shape)
        except CostError as e:
            return {**record, "stage": "resources", "detail": str(e)}
    tests = run_tests(task, kernel, seed=seed, **num)
    record["tests"] = tests
    record["approximate"] = approximate(tests)  # correct, but small values lost relative accuracy
    if not passed(tests):
        return {**record, "stage": "tests"}
    if chip:
        cost = estimate(kernel, chip, task.dims(task.timed) | task.timed)
        phys = physics_check(cost["kernel_cycles"], task, chip, task.timed)
        record.update(cycles=cost["cycles"], kernel_cycles=cost["kernel_cycles"], timing_shape=task.timed,
                      cost=cost, physics=phys)
        if phys["hard_violation"]:
            return {**record, "stage": "physics", "detail": f"{cost['kernel_cycles']:.0f} kernel cycles is below "
                                                            f"the memory lower bound {phys['lb_mem']:.0f}"}
    return {**record, "stage": "done", "correct": True}
