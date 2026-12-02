"""Physics lower-bound checks (§12).

    LB_mem     = (bytes of inputs + outputs) / gmem_bw        every input read once, every output written once
    LB_compute = fastest makespan of the task's unavoidable work spread over the units able to do it
    LB_cycles  = max(LB_mem, LB_compute)                       frac_lb = LB_cycles / kernel_cycles

`kernel_cycles` is the cost model's time without the first launch's fixed cost (launch overhead plus one
GMEM latency). Every kernel pays that cost and none can avoid it, so it says nothing about the kernel,
and at our sizes it would swamp every score (decision log 2026-12-03). Extra launches still count.

- Hard invariant: kernel_cycles < 0.98 * LB_mem is impossible for an honest kernel (the D tests make every output
  depend on the inputs). The judge rejects it as a bug or a hack.
- Soft flag: kernel_cycles < 0.98 * LB_compute never rejects. It sets `physics_flag` and routes the kernel to the
  Level-C classifier and human review: an algebraic rewrite may really do less work than we assumed.

LB_compute deviates from the §12 formula on purpose. §12 sums count/throughput over op classes, but units
run in parallel, so a kernel overlapping MMA and exp perfectly would beat the sum. We instead solve the
small LP "split each class's work over its compatible units; minimize the busiest unit's time", which is
a true lower bound and still lets work move between units (MMA or FMA), as §12 requires.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any

import z3

from aliensilicon.tasks import Task

TOLERANCE = 0.98
EXP_FMA_OPS = 3  # cheapest exp2 on the FMA pipe we credit: a degree-3 polynomial (the shift/bitcast is on INT)
F16_BYTES = 2


def _rates(chip: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Items per clock, chip-wide, for each work class on each unit able to do it."""
    n = chip["num_sm"]
    mma_f16 = "f16" in chip["mma"]["in_dtypes"]
    mma = chip["mma"]["ops_per_clk_per_sm"] * n if mma_f16 else 0.0
    fma = chip["fma"]["f16_ops_per_clk_per_sm"] * n  # the faster FMA rate: we assume the cheapest dtype
    rates = {
        "matmul_flops": {"MMA": mma, "FMA": 2 * fma},  # one FMA lane-op = 2 flops
        "exp": {"MUFU": chip["mufu"]["ops_per_clk_per_sm"] * n, "FMA": fma / EXP_FMA_OPS},
        "rowsum": {"FMA": fma, "MMA": mma / 2},  # x @ ones costs 2 flops per element
        "elementwise": {"FMA": fma},
    }
    return {c: {u: r for u, r in us.items() if r > 0} for c, us in rates.items()}


def min_work(task: Task, shape: dict[str, int]) -> dict[str, int]:
    """Work every correct kernel must do, by class. Deliberately generous to the kernel."""
    if task.id == "w1":
        return {"matmul_flops": 2 * shape["M"] * shape["N"] * shape["K"]}
    if task.id == "w2":
        n = shape["rows"] * shape["cols"]
        return {"exp": n, "rowsum": n, "elementwise": 2 * n}  # row max + the final scale
    if task.id == "w3":
        s, d = shape["seq"], task.inputs["Q"][1]
        return {"matmul_flops": 4 * s * s * d, "exp": s * s, "rowsum": s * s, "elementwise": s * s + s * d}
    raise KeyError(f"no physics model for task {task.id!r}")


def io_bytes(task: Task, shape: dict[str, int]) -> int:
    """All task tensors are f16."""
    total = 0
    for spec in (*task.inputs.values(), *task.outputs.values()):
        n = 1
        for d in spec:
            n *= shape[d] if isinstance(d, str) else d
        total += n * F16_BYTES
    return total


def lb_compute(work: dict[str, int], chip: dict[str, Any]) -> tuple[float, dict[str, dict[str, float]]]:
    """Exact LP optimum (z3 over rationals): min T s.t. each class is split over its units, every unit <= T."""
    rates = _rates(chip)
    opt = z3.Optimize()
    t = z3.Real("T")
    busy: dict[str, Any] = {}
    share: dict[tuple[str, str], Any] = {}
    for c, items in work.items():
        if not rates[c]:
            raise ValueError(f"chip {chip['name']} has no unit for {c}")
        parts = []
        for u, r in rates[c].items():
            x = z3.Real(f"{c}@{u}")
            opt.add(x >= 0)
            share[c, u] = x
            parts.append(x)
            busy[u] = busy.get(u, 0) + x / z3.RealVal(Fraction(r).limit_denominator(10**9))
        opt.add(z3.Sum(parts) == items)
    for b in busy.values():
        opt.add(b <= t)
    opt.minimize(t)
    if opt.check() != z3.sat:  # pragma: no cover - the LP is always feasible
        raise RuntimeError("lower-bound LP is infeasible")
    m = opt.model()

    def num(e: Any) -> float:
        v = m.eval(e, model_completion=True)
        return float(v.as_fraction())

    split: dict[str, dict[str, float]] = {}
    for (c, u), x in share.items():
        if num(x):
            split.setdefault(c, {})[u] = num(x)
    return num(t), split


def lower_bound(task: Task, chip: dict[str, Any], shape: dict[str, int] | None = None) -> dict[str, Any]:
    shape = shape or task.shapes[0]
    min_bytes = io_bytes(task, shape)
    lb_mem = min_bytes / chip["gmem_bw_bytes_per_clk"]
    lb_comp, split = lb_compute(min_work(task, shape), chip)
    return {"min_bytes": min_bytes, "lb_mem": lb_mem, "lb_compute": lb_comp, "lb_cycles": max(lb_mem, lb_comp),
            "bound_by": "memory" if lb_mem >= lb_comp else "compute", "compute_split": split}


def check(kernel_cycles: float, task: Task, chip: dict[str, Any], shape: dict[str, int] | None = None
          ) -> dict[str, Any]:
    """Compare a kernel's `kernel_cycles` to the bounds. `hard_violation` means reject; `physics_flag` means review."""
    lb = lower_bound(task, chip, shape)
    return {**lb, "kernel_cycles": kernel_cycles,
            "frac_lb": lb["lb_cycles"] / kernel_cycles if kernel_cycles > 0 else float("inf"),
            "hard_violation": kernel_cycles < TOLERANCE * lb["lb_mem"],
            "physics_flag": kernel_cycles < TOLERANCE * lb["lb_compute"]}
