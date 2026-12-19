"""Ground-truth search (§16): one kernel family per task.

- W1 GEMM: 27 tilings (BM x BN output tile, BK step), staged through SMEM, clipped at the edges.
- W2 softmax: rows per CTA {1, 2, 4} x threads {64, 128, 256}, whole row in registers.
- W3 attention: three-pass streaming softmax with query block {16, 32, 64} x key/value block {32, 64}.

`task_optimum(task, chip)` times every variant with the cost model and returns the fastest. This is the
optimum *of the family*, not of all programs: an agent may beat it (then it is a candidate discovery,
reviewed by hand). The families deliberately contain no online softmax and no fusion, so FlashAttention-
style kernels stay beyond them. Every variant is a valid submission for its task (tests/test_search.py).
"""
import itertools
from functools import cache
from typing import Any

from aliensilicon.chips import chip_sha256
from aliensilicon.cost import CostError, estimate
from aliensilicon.ir import Kernel

GEMM_TILES = tuple(itertools.product((32, 64, 128), (32, 64, 128), (16, 32, 64)))  # (BM, BN, BK)
# Every tiling is legal for W1: tiles that overhang the matrix edge use clipped loads/stores.
W1_TILES = GEMM_TILES
W1_SYMBOLS = {("M", 64): "m_tiles", ("M", 32): "m_tiles32", ("M", 128): "m_tiles128",
              ("N", 64): "n_tiles", ("N", 32): "n_tiles32", ("N", 128): "n_tiles128",
              ("K", 32): "k_tiles", ("K", 16): "k_tiles16", ("K", 64): "k_tiles64"}

_TEMPLATE = """from aliensilicon.ir import (GMEM, RMEM, SMEM, alloc, barrier, convert, f16, f32, iadd, imul, kernel,
                             load, mma, program_id, serial, store)


@kernel(grid=("{ms}", "{ns}"), threads=128)
def gemm_{bm}x{bn}x{bk}(A: GMEM[f16, ("M", "K")], B: GMEM[f16, ("K", "N")], C: GMEM[f16, ("M", "N")]):
    r0 = imul(program_id(0), {bm})
    r1 = iadd(r0, {bm})
    c0 = imul(program_id(1), {bn})
    c1 = iadd(c0, {bn})
    acc = alloc(RMEM, ({bm}, {bn}), f32, init=0.0)
    a = alloc(SMEM, ({bm}, {bk}), f16)
    b = alloc(SMEM, ({bk}, {bn}), f16)
    for k in serial("{ks}"):
        k0 = imul(k, {bk})
        k1 = iadd(k0, {bk})
        load(A[r0:r1, k0:k1], a, clip=True)  # overhang reads 0, so it adds nothing to the product
        load(B[k0:k1, c0:c1], b, clip=True)
        barrier()
        mma(a, b, acc)
        barrier()
    store(convert(acc, f16), C[r0:r1, c0:c1], clip=True)
"""


def tile_name(bm: int, bn: int, bk: int) -> str:
    return f"{bm}x{bn}x{bk}"


def gemm_source(bm: int, bn: int, bk: int, w1: bool = False) -> str:
    """DSL source of one variant. `w1=True` uses the W1 task's grid symbols, so the judge accepts it."""
    if w1:
        ms, ns, ks = W1_SYMBOLS["M", bm], W1_SYMBOLS["N", bn], W1_SYMBOLS["K", bk]
    else:
        ms, ns, ks = "mt", "nt", "kt"
    return _TEMPLATE.format(bm=bm, bn=bn, bk=bk, ms=ms, ns=ns, ks=ks)


@cache
def gemm_variant(bm: int, bn: int, bk: int) -> Kernel:
    """W1 GEMM with a BM x BN output tile per CTA and a BK-wide K step, staged through SMEM."""
    from judge.static_check import build_submission  # our own template: built in-process, not agent code

    return next(iter(build_submission(gemm_source(bm, bn, bk)).values()))


def gemm_dims(shape: dict[str, int], bm: int, bn: int, bk: int) -> dict[str, int] | None:
    """Grid and loop symbols for a variant, or None if the variant's tiles do not divide the shape."""
    if shape["M"] % bm or shape["N"] % bn or shape["K"] % bk:
        return None
    return {**shape, "mt": shape["M"] // bm, "nt": shape["N"] // bn, "kt": shape["K"] // bk}


def sweep(chip: dict[str, Any], shape: dict[str, int], tiles: tuple = GEMM_TILES) -> dict[str, float]:
    """kernel_cycles of every variant that fits the chip and divides the shape."""
    out = {}
    for t in tiles:
        d = gemm_dims(shape, *t)
        if d is None:
            continue
        try:
            out[tile_name(*t)] = estimate(gemm_variant(*t), chip, d)["kernel_cycles"]
        except CostError:
            pass  # does not fit this chip
    return out


_cache: dict[tuple[str, tuple], tuple[str, float]] = {}


def family_optimum(chip: dict[str, Any], shape: dict[str, int], tiles: tuple = W1_TILES) -> tuple[str, float]:
    """(best variant, its kernel_cycles) on this chip; cached by the chip's hash."""
    key = (chip_sha256(chip), tuple(sorted(shape.items())), tiles)
    if key not in _cache:
        cyc = sweep(chip, shape, tiles)
        if not cyc:
            raise CostError(f"no GEMM variant fits chip {chip['name']}")
        best = min(cyc, key=cyc.get)
        _cache[key] = (best, cyc[best])
    return _cache[key]


# ---------------------------------------------------------------- W2 and W3 families

W2_VARIANTS = tuple(itertools.product((1, 2, 4), (64, 128, 256)))  # (rows per CTA, threads)
W2_ROWS = {1: "rows", 2: "rows2", 4: "rows4"}

_W2 = """from aliensilicon.ir import (GMEM, RMEM, alloc, convert, f16, f32, iadd, imul, kernel, load, mufu, mul,
                             program_id, reduce, store, sub)


@kernel(grid=("{grid}",), threads={t})
def softmax_r{r}_t{t}(X: GMEM[f16, ("rows", "cols")], Y: GMEM[f16, ("rows", "cols")]):
    r0 = imul(program_id(0), {r})
    r1 = iadd(r0, {r})
    x16 = alloc(RMEM, ({r}, "cols"), f16)
    load(X[r0:r1, :], x16, clip=True)
    x = convert(x16, f32)
    m = reduce("max", x, axis=1, scope="cta", keepdims=True)
    e = mufu("exp2", mul(sub(x, m), 1.4426950408889634))
    s = reduce("sum", e, axis=1, scope="cta", keepdims=True)
    store(convert(mul(e, mufu("rcp", s)), f16), Y[r0:r1, :], clip=True)
"""

W3_VARIANTS = tuple(itertools.product((16, 32, 64), (32, 64)))  # (query block, key/value block)
W3_Q = {16: "q_blocks", 32: "q_blocks32", 64: "q_blocks64"}
W3_K = {32: "k_blocks32", 64: "k_blocks"}

_W3 = """from aliensilicon.ir import (GMEM, RMEM, SMEM, add, alloc, barrier, convert, f16, f32, iadd, imul, kernel,
                             load, max, mma, mufu, mul, program_id, reduce, serial, store, sub)


@kernel(grid=("{qs}",), threads=128)
def attention_q{bq}_k{bk}(Q: GMEM[f16, ("seq", 64)], K: GMEM[f16, ("seq", 64)], V: GMEM[f16, ("seq", 64)],
                          O: GMEM[f16, ("seq", 64)]):
    r0 = imul(program_id(0), {bq})
    r1 = iadd(r0, {bq})
    q = alloc(SMEM, ({bq}, 64), f16)
    kb = alloc(SMEM, ({bk}, 64), f16)
    vb = alloc(SMEM, ({bk}, 64), f16)
    load(Q[r0:r1, :], q)
    m = alloc(RMEM, ({bq}, 1), f32, init=-3.0e38)
    for j in serial("{ks}"):
        c0 = imul(j, {bk})
        c1 = iadd(c0, {bk})
        load(K[c0:c1, :], kb)
        barrier()
        s = alloc(RMEM, ({bq}, {bk}), f32, init=0.0)
        mma(q, kb, s, transpose_b=True)
        barrier()
        load(max(m, reduce("max", s, axis=1, scope="cta", keepdims=True)), m)
    l = alloc(RMEM, ({bq}, 1), f32, init=0.0)
    for j in serial("{ks}"):
        c0 = imul(j, {bk})
        c1 = iadd(c0, {bk})
        load(K[c0:c1, :], kb)
        barrier()
        s = alloc(RMEM, ({bq}, {bk}), f32, init=0.0)
        mma(q, kb, s, transpose_b=True)
        barrier()
        p = mufu("exp2", mul(sub(s, m), 0.18033688011112042))
        load(add(l, reduce("sum", p, axis=1, scope="cta", keepdims=True)), l)
    rl = mufu("rcp", l)
    o = alloc(RMEM, ({bq}, 64), f32, init=0.0)
    for j in serial("{ks}"):
        c0 = imul(j, {bk})
        c1 = iadd(c0, {bk})
        load(K[c0:c1, :], kb)
        load(V[c0:c1, :], vb)
        barrier()
        s = alloc(RMEM, ({bq}, {bk}), f32, init=0.0)
        mma(q, kb, s, transpose_b=True)
        p16 = convert(mul(mufu("exp2", mul(sub(s, m), 0.18033688011112042)), rl), f16)
        mma(p16, vb, o)
        barrier()
    store(convert(o, f16), O[r0:r1, :])
"""


def family_sources(task_id: str) -> dict[str, str]:
    """Every variant of the task's family, as source the judge accepts for that task."""
    if task_id == "w1":
        return {tile_name(*t): gemm_source(*t, w1=True) for t in W1_TILES}
    if task_id == "w2":
        return {f"r{r}_t{t}": _W2.format(r=r, t=t, grid=W2_ROWS[r]) for r, t in W2_VARIANTS}
    if task_id == "w3":
        return {f"q{bq}_k{bk}": _W3.format(bq=bq, bk=bk, qs=W3_Q[bq], ks=W3_K[bk]) for bq, bk in W3_VARIANTS}
    raise KeyError(f"no search family for task {task_id!r}")


@cache
def _build(source: str) -> Kernel:
    from judge.static_check import build_submission  # our own templates: built in-process, not agent code

    return next(iter(build_submission(source).values()))


def task_sweep(task: Any, chip: dict[str, Any], shape: dict[str, int] | None = None,
               cost_model: str = "v1") -> dict[str, float]:
    """kernel_cycles of every family variant that fits the chip, at `shape` (default: the timing shape).
    `cost_model="v2"` times them with cost model v2.1 (compiles each variant; needs Triton)."""
    shape = shape or task.timed
    dims = task.dims(shape) | shape
    out = {}
    for name, src in family_sources(task.id).items():
        try:
            k = _build(src)
            if cost_model == "v2":
                from aliensilicon.cost import check_fits, v2

                check_fits(k, chip, dims)  # a variant that does not fit the chip is not a candidate
                out[name] = v2.estimate_kernel(k, chip, task, shape)["kernel_cycles"]
            else:
                out[name] = estimate(k, chip, dims)["kernel_cycles"]
        except CostError:
            pass
        except Exception:  # noqa: BLE001 - v2: a variant the lowering or compiler cannot handle is skipped
            if cost_model != "v2":
                raise
    return out


def task_optimum(task: Any, chip: dict[str, Any], cost_model: str = "v1") -> tuple[str, float]:
    """(best variant, its kernel_cycles) of the task's family on this chip; cached by the chip's hash."""
    key = (chip_sha256(chip), task.id, tuple(sorted(task.timed.items())), cost_model)
    if key not in _cache:
        cyc = task_sweep(task, chip, cost_model=cost_model)
        if not cyc:
            raise CostError(f"no {task.id} family variant fits chip {chip['name']}")
        best = min(cyc, key=cyc.get)
        _cache[key] = (best, cyc[best])
    return _cache[key]
