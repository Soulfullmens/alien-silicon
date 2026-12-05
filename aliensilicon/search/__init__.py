"""Ground-truth search (§16), first family: tiled GEMM for W1.

`family_optimum(chip)` times every variant in the family on the chip with the cost model and returns
the fastest. This is the optimum *of the family*, not of all programs: an agent may beat it (which is
then a candidate discovery, reviewed by hand). Later families add staging, swizzles and split-K.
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
