"""Premise test (§10.3 diversity check): do different chips need different kernels?

Sweeps a family of tiled GEMM kernels (output tile BM x BN, K step BK) over generated alien chips with
cost model v1 and asks: how often does each variant win, and how much does a kernel tuned for a
familiar chip lose on alien ones? If one tiling won everywhere, chips would be interchangeable and
there would be nothing to invent: the benchmark's premise would fail.

    python analysis/diversity.py --chips 100 --family alien         # writes analysis/results/diversity_v2_alien.json
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from aliensilicon.chips import load_chip
from aliensilicon.chips.generate import GENERATOR_VERSION, generate_many
from aliensilicon.search import GEMM_TILES, sweep

SHAPE = {"M": 512, "N": 512, "K": 512}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chips", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--family", default="alien", choices=("alien", "truly-alien"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    a.out = a.out or Path(__file__).parent / "results" / f"diversity_v{GENERATOR_VERSION}_{a.family}.json"
    familiar = {n: sweep(load_chip(n), SHAPE) for n in ("t4-guess", "blackwell-like-guess")}
    t4_best = min(familiar["t4-guess"], key=familiar["t4-guess"].get)
    rows = []
    for chip in generate_many(a.seed, a.chips, a.family):
        cyc = sweep(chip, SHAPE)
        best = min(cyc, key=cyc.get)
        # How good is the T4-tuned kernel here? 0 if it cannot even launch.
        rows.append({"chip": chip["name"], "odd": chip["generator"]["odd_features"], "best": best,
                     "feasible": len(cyc), "t4_kernel_frac": cyc[best] / cyc[t4_best] if t4_best in cyc else 0.0})
    wins = Counter(r["best"] for r in rows)
    fracs = [r["t4_kernel_frac"] for r in rows]
    summary = {
        "generator_version": GENERATOR_VERSION, "family": a.family, "seed": a.seed, "chips": a.chips, "shape": SHAPE,
        "variants": len(GEMM_TILES), "familiar_best": {n: min(c, key=c.get) for n, c in familiar.items()},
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
