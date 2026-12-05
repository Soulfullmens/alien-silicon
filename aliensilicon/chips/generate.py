"""Alien chip generator (§10.3): seeded, validated chips nobody has programmed.

Each chip starts from a familiar base profile, scales every throughput, bandwidth, capacity and
latency by an independent log-uniform factor in [1/4, 4], then adds 0-2 odd features. Two families:

- "alien": must look like real silicon. Its roofline ridge point (FLOPs per DRAM byte) and SMEM per SM
  must lie inside the range of six real accelerators (realism.json, vendor sources). Out-of-range draws
  are re-drawn, not clamped, so chips do not pile up on the bounds.
- "truly-alien": no realism bounds, plus features no real chip has (e.g. tiny SMEM). This is §10.2's
  "bottlenecks with no textbook precedent" family, kept separate so results never mix the two.

Same (seed, index, family, GENERATOR_VERSION) -> same chip, byte for byte. v1 (no realism bounds)
produced analysis/results/diversity_v1.json; it is reproducible from git history.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import ChipError, load_chip, validate

GENERATOR_VERSION = 3  # v3: reduce parameters renamed and re-based (2026-12-05)
BASES = ("t4-guess", "blackwell-like-guess")
REALISM = json.loads((Path(__file__).parent / "realism.json").read_text())["bounds"]
FAMILIES = ("alien", "truly-alien")
_UNREAL = {"tiny_smem"}  # odd features outside every real chip: truly-alien only

# (path, integer?) of every parameter scaled by the log-uniform factor.
_SCALED = [
    ("clock_ghz", False), ("num_sm", True), ("regs_per_sm", True), ("smem_per_sm_bytes", True),
    ("smem_read_bw_bytes_per_clk_per_sm", False), ("smem_write_bw_bytes_per_clk_per_sm", False),
    ("l2_bytes", True), ("l2_bw_bytes_per_clk", False), ("gmem_bw_bytes_per_clk", False),
    ("gmem_latency_clk", False), ("launch_overhead_clk", False),
    ("mma.ops_per_clk_per_sm", False), ("mma.latency_clk", False),
    ("fma.f32_ops_per_clk_per_sm", False), ("fma.latency_clk", False),
    ("mufu.ops_per_clk_per_sm", False), ("mufu.latency_clk", False),
    ("int.ops_per_clk_per_sm", False), ("int.imul_ops_per_clk_per_sm", False),
    ("reduce.warp_shuffle_clk", False), ("reduce.cta_exchange_clk", False),
]


def _odd_non_pow2_banks(c: dict, rng: np.random.Generator) -> None:
    c["smem_banks"] = int(rng.choice([23, 24, 29, 31, 48]))


def _odd_slow_smem_writes(c: dict, rng: np.random.Generator) -> None:
    c["smem_write_bw_bytes_per_clk_per_sm"] = c["smem_read_bw_bytes_per_clk_per_sm"] / rng.uniform(6, 8)


def _odd_slow_imul(c: dict, rng: np.random.Generator) -> None:
    c["int"]["imul_ops_per_clk_per_sm"] = c["int"]["ops_per_clk_per_sm"] / 16


def _odd_no_async(c: dict, rng: np.random.Generator) -> None:
    c["async_copy"], c["max_pipeline_stages"], c["mma"]["async"] = False, 1, False


def _odd_tmem(c: dict, rng: np.random.Generator) -> None:
    c["tmem_bytes_per_sm"], c["tmem_bw_bytes_per_clk_per_sm"] = 262144, float(rng.choice([512, 1024, 2048]))


def _odd_tiny_regs(c: dict, rng: np.random.Generator) -> None:
    c["max_regs_per_thread"] = int(rng.choice([32, 40, 48, 64]))


def _odd_tiny_smem(c: dict, rng: np.random.Generator) -> None:
    c["smem_per_sm_bytes"] = int(rng.choice([8192, 12288, 16384]))
    c["max_regs_per_thread"] = 255


def _odd_mma_shape(c: dict, rng: np.random.Generator) -> None:
    c["mma"]["shapes"] = [[int(rng.choice([12, 24, 48])), int(rng.choice([8, 12, 24])), int(rng.choice([12, 24]))]]


def _odd_slow_mufu(c: dict, rng: np.random.Generator) -> None:
    c["mufu"]["ops_per_clk_per_sm"] = max(1.0, c["mufu"]["ops_per_clk_per_sm"] / 8)


def _odd_fast_mma(c: dict, rng: np.random.Generator) -> None:
    c["mma"]["ops_per_clk_per_sm"] *= 4


ODD_FEATURES = {f.__name__.removeprefix("_odd_"): f for f in (
    _odd_non_pow2_banks, _odd_slow_smem_writes, _odd_slow_imul, _odd_no_async, _odd_tmem, _odd_tiny_regs,
    _odd_tiny_smem, _odd_mma_shape, _odd_slow_mufu, _odd_fast_mma)}


def _get(c: dict, path: str) -> Any:
    *head, last = path.split(".")
    for k in head:
        c = c[k]
    return c, last


def _repair(c: dict) -> None:
    """Fix the sanity rules a random scale can break, keeping the chip's character."""
    c["smem_per_cta_max_bytes"] = min(c["smem_per_cta_max_bytes"], c["smem_per_sm_bytes"])
    c["max_threads_per_cta"] = min(c["max_threads_per_cta"], c["max_threads_per_sm"])
    c["max_regs_per_thread"] = min(c["max_regs_per_thread"], c["regs_per_sm"] // c["warp_size"])
    c["int"]["imul_ops_per_clk_per_sm"] = min(c["int"]["imul_ops_per_clk_per_sm"], c["int"]["ops_per_clk_per_sm"])
    c["mma"]["ops_per_clk_per_sm"] = max(c["mma"]["ops_per_clk_per_sm"], 2 * c["fma"]["f16_ops_per_clk_per_sm"])


def ridge(c: dict[str, Any]) -> float:
    """Roofline ridge point: peak MMA FLOPs per byte of DRAM bandwidth (clock cancels)."""
    return c["mma"]["ops_per_clk_per_sm"] * c["num_sm"] / c["gmem_bw_bytes_per_clk"]


def realistic(c: dict[str, Any]) -> bool:
    lo, hi = REALISM["ridge_flops_per_byte"]
    s_lo, s_hi = REALISM["smem_per_sm_bytes"]
    return lo <= ridge(c) <= hi and s_lo <= c["smem_per_sm_bytes"] <= s_hi


def _draw(rng: np.random.Generator, family: str) -> tuple[dict[str, Any], str, list[str]]:
    base = str(rng.choice(BASES))
    c = copy.deepcopy(load_chip(base))
    for path, is_int in _SCALED:
        obj, key = _get(c, path)
        v = obj[key] * math.exp(rng.uniform(math.log(0.25), math.log(4.0)))
        obj[key] = max(1, round(v)) if is_int else round(v, 4)
    c["fma"]["f16_ops_per_clk_per_sm"] = 2 * c["fma"]["f32_ops_per_clk_per_sm"]
    c["smem_per_cta_max_bytes"] = c["smem_per_sm_bytes"]
    c["l2_bytes"] = max(c["l2_bytes"], 65536)
    pool = sorted(ODD_FEATURES) if family == "truly-alien" else sorted(set(ODD_FEATURES) - _UNREAL)
    odd = sorted(rng.choice(pool, size=int(rng.integers(0, 3)), replace=False).tolist())
    for name in odd:
        ODD_FEATURES[name](c, rng)
    c["smem_per_cta_max_bytes"] = min(c["smem_per_cta_max_bytes"], c["smem_per_sm_bytes"])
    c["mma"]["k_chunk"] = int(rng.choice([4, 8, 16, 32]))
    c["mufu"]["ulp_error"] = int(rng.choice([1, 2, 4]))
    _repair(c)
    return c, base, odd


def generate(seed: int, index: int, family: str = "alien") -> dict[str, Any]:
    """Chip number `index` of generator run `seed` in `family` ("alien" or "truly-alien")."""
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")
    for attempt in range(10_000):
        rng = np.random.default_rng([GENERATOR_VERSION, FAMILIES.index(family), seed, index, attempt])
        c, base, odd = _draw(rng, family)
        if family == "truly-alien" or realistic(c):
            break
    else:  # pragma: no cover - acceptance is ~1 in 4; 10k misses means the bounds are inconsistent
        raise ChipError("realism bounds reject every draw; check realism.json")
    prefix = "alien" if family == "alien" else "talien"
    c.update(name=f"{prefix}-s{seed}-{index:04d}", family=family, seed=seed,
             generator={"version": GENERATOR_VERSION, "base": base, "odd_features": odd},
             notes=f"Generated (v{GENERATOR_VERSION}, {family}) from {base}, odd features: {', '.join(odd) or 'none'}; "
                   f"ridge {ridge(c):.0f} FLOP/B.")
    return validate(c)


def generate_many(seed: int, n: int, family: str = "alien") -> list[dict[str, Any]]:
    return [generate(seed, i, family) for i in range(n)]
