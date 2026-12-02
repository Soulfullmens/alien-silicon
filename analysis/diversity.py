"""Premise test (§10.3 diversity check): do different chips need different kernels?

Sweeps a family of tiled GEMM kernels (output tile BM x BN, K step BK) over generated alien chips with
cost model v1 and asks: how often does each variant win, and how much does a kernel tuned for a
familiar chip lose on alien ones? If one tiling won everywhere, chips would be interchangeable and
there would be nothing to invent: the benchmark's premise would fail.

    python analysis/diversity.py --chips 100 --seed 1      # writes analysis/results/diversity_v1.json
"""

import argparse
import itertools
import json
import statistics
from collections import Counter
from pathlib import Path

from aliensilicon.chips import load_chip
from aliensilicon.chips.generate import GENERATOR_VERSION, generate_many
from aliensilicon.cost import CostError, estimate
from aliensilicon.ir import (
    GMEM,
    RMEM,
    SMEM,
    alloc,
    barrier,
    convert,
    f16,
    f32,
    iadd,
    imul,
    kernel,
    load,
    mma,
    program_id,
    serial,
    store,
)

SHAPE = {"M": 512, "N": 512, "K": 512}
TILES = list(itertools.product((32, 64, 128), (32, 64, 128), (16, 32, 64)))  # BM, BN, BK


def gemm(bm: int, bn: int, bk: int):
    @kernel(grid=("mt", "nt"), threads=128)
    def tiled(A: GMEM[f16, ("M", "K")], B: GMEM[f16, ("K", "N")], C: GMEM[f16, ("M", "N")]):
        r0 = imul(program_id(0), bm)
        r1 = iadd(r0, bm)
        c0 = imul(program_id(1), bn)
        c1 = iadd(c0, bn)
        acc = alloc(RMEM, (bm, bn), f32, init=0.0)
        a = alloc(SMEM, (bm, bk), f16)
        b = alloc(SMEM, (bk, bn), f16)
        for k in serial("kt"):
            k0 = imul(k, bk)
            k1 = iadd(k0, bk)
            load(A[r0:r1, k0:k1], a)
            load(B[k0:k1, c0:c1], b)
            barrier()
            mma(a, b, acc)
            barrier()
        store(convert(acc, f16), C[r0:r1, c0:c1])

    return tiled.build()


def dims(bm: int, bn: int, bk: int) -> dict[str, int]:
    return {**SHAPE, "mt": SHAPE["M"] // bm, "nt": SHAPE["N"] // bn, "kt": SHAPE["K"] // bk}


def sweep(chip: dict, kernels: dict) -> dict[str, float]:
    out = {}
    for t, k in kernels.items():
        try:
            out[t] = estimate(k, chip, dims(*map(int, t.split("x"))))["kernel_cycles"]
        except CostError:
            pass  # does not fit this chip
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chips", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "diversity_v1.json")
    a = ap.parse_args()
    kernels = {f"{bm}x{bn}x{bk}": gemm(bm, bn, bk) for bm, bn, bk in TILES}
    familiar = {n: sweep(load_chip(n), kernels) for n in ("t4-guess", "blackwell-like-guess")}
    t4_best = min(familiar["t4-guess"], key=familiar["t4-guess"].get)
    rows = []
    for chip in generate_many(a.seed, a.chips):
        cyc = sweep(chip, kernels)
        best = min(cyc, key=cyc.get)
        # How good is the T4-tuned kernel here? 0 if it cannot even launch.
        rows.append({"chip": chip["name"], "odd": chip["generator"]["odd_features"], "best": best,
                     "feasible": len(cyc), "t4_kernel_frac": cyc[best] / cyc[t4_best] if t4_best in cyc else 0.0})
    wins = Counter(r["best"] for r in rows)
    fracs = [r["t4_kernel_frac"] for r in rows]
    summary = {
        "generator_version": GENERATOR_VERSION, "seed": a.seed, "chips": a.chips, "shape": SHAPE,
        "variants": len(kernels), "familiar_best": {n: min(c, key=c.get) for n, c in familiar.items()},
        "distinct_winners": len(wins), "top_winner_share": wins.most_common(1)[0][1] / a.chips,
        "winners": dict(wins.most_common()),
        "t4_kernel_on_aliens": {"median_frac_of_best": statistics.median(fracs),
                                "share_below_0.8": sum(f < 0.8 for f in fracs) / a.chips,
                                "share_cannot_launch": sum(f == 0 for f in fracs) / a.chips},
        "rows": rows,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
