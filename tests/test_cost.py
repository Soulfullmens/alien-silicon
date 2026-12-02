import copy
import math

import numpy as np
import pytest

from aliensilicon.chips import list_profiles, load_chip
from aliensilicon.cost import CostError, estimate, occupancy, register_pressure
from aliensilicon.interp import run_kernel
from aliensilicon.ir import (
    GMEM,
    RMEM,
    SMEM,
    alloc,
    async_copy,
    cmp,
    convert,
    f16,
    f32,
    i8,
    i32,
    iadd,
    if_,
    kernel,
    load,
    mufu,
    program,
    program_id,
    reduce,
    select,
    shl,
    store,
    wait,
)
from aliensilicon.physics import check
from aliensilicon.tasks import TASKS
from judge.static_check import build_submission


def baseline(tid):
    t = TASKS[tid]
    return build_submission(t.baseline_source())[t.baseline]


def run(k, chip, task, shape=None):
    shape = shape or task.timed
    return estimate(k, load_chip(chip) if isinstance(chip, str) else chip, task.dims(shape) | shape)


@pytest.mark.parametrize("chip", list_profiles())
@pytest.mark.parametrize("tid", sorted(TASKS))
def test_baselines_respect_physics(chip, tid):
    t = TASKS[tid]
    for shape in (*t.shapes, t.timed):
        r = run(baseline(tid), chip, t, shape)
        assert math.isfinite(r["cycles"]) and r["cycles"] > 0
        phys = check(r["kernel_cycles"], t, load_chip(chip), shape)
        assert not phys["hard_violation"] and not phys["physics_flag"], (shape, phys)


def test_deterministic():
    t = TASKS["w3"]
    assert run(baseline("w3"), "t4-guess", t) == run(baseline("w3"), "t4-guess", t)


def test_gemm_counts_are_exact():
    t, chip = TASKS["w1"], load_chip("t4-guess")
    s = {"M": 128, "N": 192, "K": 96}
    r = run(baseline("w1"), chip, t, s)
    assert r["work"]["MMA"] == 2 * 128 * 192 * 96  # 64x32x64 tiles are multiples of 16x8x8: no padding
    assert r["ctas"] == 2 * 3
    # The footprint fits in L2, so DRAM sees each byte once; L2 sees every re-read.
    assert r["bytes"]["GMEM"] == 2 * (128 * 96 + 96 * 192 + 128 * 192)
    assert r["bytes"]["L2"] == 2 * (128 * 96 * 3 + 96 * 192 * 2 + 128 * 192)
    assert r["bytes"]["SMEM_W"] == r["bytes"]["SMEM_R"]  # every staged byte is read once by mma


def test_no_l2_reuse_when_footprint_exceeds_l2():
    t = TASKS["w1"]
    chip = copy.deepcopy(load_chip("t4-guess"))
    chip["l2_bytes"] = 1024
    r = run(baseline("w1"), chip, t)
    assert r["bytes"]["GMEM"] == r["bytes"]["L2"]


def test_bigger_problem_costs_more():
    t = TASKS["w1"]
    small = run(baseline("w1"), "t4-guess", t, {"M": 128, "N": 128, "K": 128})["cycles"]
    assert run(baseline("w1"), "t4-guess", t)["cycles"] > 2 * small


def test_mufu_term_scales_with_throughput():
    t = TASKS["w3"]
    a = run(baseline("w3"), "blackwell-like-guess", t)["terms_clk"]["MUFU"]
    b = run(baseline("w3"), "balanced-guess", t)["terms_clk"]["MUFU"]
    assert a == pytest.approx(4 * b)


def test_kernel_cycles_drop_only_the_first_launch():
    r = run(baseline("w2"), "t4-guess", TASKS["w2"])
    assert r["cycles"] - r["kernel_cycles"] == r["fixed_clk"] == 4500 + 450


def test_overlap_formula():
    r = run(baseline("w2"), "t4-guess", TASKS["w2"])
    terms, o = r["terms_clk"], r["overlap_factor"]
    want = max(terms.values()) + (1 - o) * (sum(terms.values()) - max(terms.values())) + r["fixed_clk"]
    assert r["cycles"] == pytest.approx(want)


def test_occupancy_limits():
    chip = load_chip("t4-guess")
    assert occupancy(chip, 128, 32, 0, 0)["limited_by"] == "threads"  # 1024 / 128 = 8
    o = occupancy(chip, 128, 128, 0, 0)
    assert o["limited_by"] == "regs" and o["ctas_per_sm"] == 4
    assert occupancy(chip, 128, 16, 40000, 0)["ctas_per_sm"] == 1


# ------------------------------------------------------------ feasibility


def test_too_much_smem_is_rejected():
    @kernel(grid=(1,), threads=128)
    def k(X: GMEM[f16, (128, 256)], Y: GMEM[f16, (128, 256)]):
        s = alloc(SMEM, (128, 256), f16)  # 64 KB > 48 KB per CTA on a T4
        load(X[:, :], s)
        store(s, Y[:, :])

    with pytest.raises(CostError, match="SMEM"):
        estimate(k.build(), load_chip("t4-guess"), {})
    assert estimate(k.build(), load_chip("blackwell-like-guess"), {})["cycles"] > 0


def test_missing_features_are_rejected():
    @kernel(grid=(1,), threads=32)
    def k(X: GMEM[f32, (32,)], Y: GMEM[f32, (32,)]):
        s = alloc(SMEM, (32,), f32)
        async_copy(X[:], s)
        wait()
        x = alloc(RMEM, (32,), f32)
        load(s, x)
        store(mufu("sin", x), Y[:])

    with pytest.raises(CostError, match="async"):
        estimate(k.build(), load_chip("t4-guess"), {})
    chip = copy.deepcopy(load_chip("blackwell-like-guess"))
    chip["mufu"]["ops"] = ["exp2", "rcp"]
    with pytest.raises(CostError, match="sin"):
        estimate(k.build(), chip, {})
    chip["mufu"]["ops"].append("sin")
    chip["max_threads_per_cta"] = 16
    with pytest.raises(CostError, match="threads"):
        estimate(k.build(), chip, {})


def test_mma_fallback_is_flagged_and_slower():
    t = TASKS["w1"]
    chip = copy.deepcopy(load_chip("t4-guess"))
    fast = run(baseline("w1"), chip, t)
    chip["mma"]["in_dtypes"] = ["i8"]
    slow = run(baseline("w1"), chip, t)
    assert "mma_fallback" in slow["flags"] and "MMA" not in slow["work"]
    assert slow["cycles"] > 2 * fast["cycles"]


# ------------------------------------------------------------ registers, branches, programs


def test_register_pressure_and_spills():
    @kernel(grid=(1,), threads=32)
    def k(X: GMEM[f32, (32, 64)], Y: GMEM[f32, (32, 64)]):
        x = alloc(RMEM, (32, 64), f32)  # 64 regs per thread
        load(X[:, :], x)
        y = mufu("exp2", x)  # x is dead after this op; y is live: peak 128 while both exist
        store(y, Y[:, :])

    b = k.build()
    assert register_pressure(b, {}, 32) == 128
    chip = copy.deepcopy(load_chip("t4-guess"))
    assert "register_spill" not in estimate(b, chip, {})["flags"]
    chip["max_regs_per_thread"] = 64
    r = estimate(b, chip, {})
    assert "register_spill" in r["flags"] and r["resources"]["spill_regs"] == 64


def test_loop_keeps_outer_values_live():
    r = run(baseline("w1"), "t4-guess", TASKS["w1"])
    # acc (64x64 f32 = 32 regs) lives across the whole k loop
    assert r["resources"]["regs_per_thread"] >= 32


def test_data_dependent_branch_counted_as_taken():
    @kernel(grid=(4,), threads=32)
    def k(X: GMEM[f32, (4, 32)], Y: GMEM[f32, (4, 32)]):
        r = program_id(0)
        x = alloc(RMEM, (32,), f32)
        load(X[r, :], x)
        m = reduce("max", x, axis=0, scope="warp")
        with if_(cmp("gt", m, 0.0)):
            store(mufu("exp2", x), Y[r, :])

    r = estimate(k.build(), load_chip("t4-guess"), {})
    assert "data_dependent_branch" in r["flags"]
    assert r["work"]["MUFU"] == 4 * 32


def test_uniform_branch_on_program_id_is_exact():
    @kernel(grid=(4,), threads=32)
    def k(X: GMEM[f32, (4, 32)], Y: GMEM[f32, (4, 32)]):
        r = program_id(0)
        x = alloc(RMEM, (32,), f32)
        load(X[r, :], x)
        with if_(cmp("lt", r, 1)):
            x = mufu("exp2", x)
        store(x, Y[r, :])

    r = estimate(k.build(), load_chip("t4-guess"), {})
    assert r["work"]["MUFU"] == 32 and not r["flags"]


def test_scalar_semantics_match_the_interpreter():
    """Copy sizes come from scalar index math; the cost model must evaluate it exactly as the interpreter
    does (i8 wraparound, shift by a negative amount), or a kernel could hide traffic from the timer."""
    @kernel(grid=(1,), threads=32)
    def k(X: GMEM[f32, (64, 64)], Y: GMEM[f32, (64, 64)]):
        a = convert(iadd(convert(program_id(0), i8), 127), i8)  # i8 holds 127
        n = convert(iadd(a, 1), i32)  # i8 127 + 1 wraps to -128 in the interpreter
        eight = iadd(program_id(0), 8)
        rows = select(cmp("lt", n, 0), shl(eight, -3), 4)  # shl by a negative amount clamps to 0: 8
        x = alloc(RMEM, (64, 64), f32)
        load(X[0:rows, :], x[0:rows, :])
        store(x[0:rows, :], Y[0:rows, :])

    b = k.build()
    out = run_kernel(b, {"X": np.ones((64, 64), np.float32)})["Y"]
    moved = int(np.sum(out == 1.0)) // 64
    assert moved == 8
    r = estimate(b, load_chip("t4-guess"), {})
    assert r["bytes"]["L2"] == 2 * moved * 64 * 4


def test_program_pays_one_launch_overhead_per_kernel():
    @kernel(grid=("rows",), threads=128)
    def cp(X: GMEM[f16, ("rows", "cols")], Y: GMEM[f16, ("rows", "cols")]):
        r = program_id(0)
        x = alloc(RMEM, ("cols",), f16)
        load(X[r, :], x)
        store(convert(convert(x, f32), f16), Y[r, :])

    @program
    def twice(X: GMEM[f16, ("rows", "cols")], Y: GMEM[f16, ("rows", "cols")]):
        cp(X, Y)
        cp(Y, X)

    chip = load_chip("t4-guess")
    dims = {"rows": 64, "cols": 256}
    one = estimate(cp.build(), chip, dims)
    two = estimate(twice.build(), chip, dims)
    assert len(two["launches"]) == 2 and two["cycles"] == pytest.approx(2 * one["cycles"])
    # The second launch's overhead is avoidable (fuse the kernels), so it stays in kernel_cycles.
    assert two["kernel_cycles"] == pytest.approx(one["kernel_cycles"] + one["cycles"])
