"""Chip profiles (§10): JSON schema v1, sanity rules, and the built-in profiles.

A chip is a plain dict that passed `validate`. Units used everywhere:
- MMA throughput is in flops (one multiply-add = 2) per clock per SM.
- FMA, MUFU and INT throughputs are in lane-ops (one element op) per clock per SM.
- Bandwidths are bytes per clock: per SM for SMEM/TMEM, chip-wide for L2/GMEM.
"""
from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import jsonschema

from aliensilicon.ir.core import canonical_json, sha256_hex

HERE = Path(__file__).parent
PROFILES = HERE / "profiles"
SCHEMA_VERSION = 1


class ChipError(ValueError):
    """The chip JSON breaks the schema or a sanity rule."""


@cache
def schema() -> dict[str, Any]:
    return json.loads((HERE / "schema.json").read_text())


def sanity_errors(c: dict[str, Any]) -> list[str]:
    """§10.3 rules that JSON Schema cannot express. Empty list = sane."""
    errs = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            errs.append(msg)

    need(c["smem_per_cta_max_bytes"] <= c["smem_per_sm_bytes"], "smem_per_cta_max_bytes > smem_per_sm_bytes")
    need(c["warp_size"] == 32, "warp_size must be 32 (the thread mapping and reduce-scope check assume it)")
    need(c["max_threads_per_cta"] <= c["max_threads_per_sm"], "max_threads_per_cta > max_threads_per_sm")
    need(c["max_threads_per_cta"] % c["warp_size"] == 0, "max_threads_per_cta is not a multiple of warp_size")
    need(c["max_regs_per_thread"] * c["warp_size"] <= c["regs_per_sm"], "one warp at max regs does not fit regs_per_sm")
    # MMA flops vs FMA flops (an FMA lane-op is 2 flops): a tensor core slower than the FMA pipe is not a chip.
    need(c["mma"]["ops_per_clk_per_sm"] >= 2 * c["fma"]["f16_ops_per_clk_per_sm"],
         "MMA throughput is below FMA throughput")
    need(c["int"]["imul_ops_per_clk_per_sm"] <= c["int"]["ops_per_clk_per_sm"], "imul faster than other int ops")
    need((c["tmem_bytes_per_sm"] == 0) == (c["tmem_bw_bytes_per_clk_per_sm"] == 0),
         "tmem_bytes_per_sm and tmem_bw_bytes_per_clk_per_sm must be both zero or both positive")
    need(c["async_copy"] or c["max_pipeline_stages"] == 1, "max_pipeline_stages > 1 needs async_copy")
    need(set(c["mma"]["in_dtypes"]) <= set(c["dtypes"]) and set(c["mma"]["acc_dtypes"]) <= set(c["dtypes"]),
         "mma dtypes not in chip dtypes")
    # At least one path for every workload: f16 in, f32 math, and exp2/rcp for softmax and attention.
    need({"f16", "f32"} <= set(c["dtypes"]), "chip must support f16 and f32")
    need({"exp2", "rcp"} <= set(c["mufu"]["ops"]), "mufu must support exp2 and rcp")
    return errs


def validate(chip: dict[str, Any]) -> dict[str, Any]:
    """Return `chip` if it is a valid v1 profile, else raise ChipError with every problem found."""
    errs = sorted(f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
                  for e in jsonschema.Draft202012Validator(schema()).iter_errors(chip))
    if not errs:
        errs = sanity_errors(chip)
    if errs:
        raise ChipError(f"chip {chip.get('name', '?')!r} is invalid:\n  " + "\n  ".join(errs))
    return chip


def list_profiles() -> list[str]:
    return sorted(p.stem for p in PROFILES.glob("*.json"))


def load_chip(name_or_path: str | Path) -> dict[str, Any]:
    """Load a built-in profile by name (`t4-guess`) or any chip JSON file by path."""
    p = Path(name_or_path)
    if not p.suffix:
        p = PROFILES / f"{name_or_path}.json"
        if not p.exists():
            raise ChipError(f"unknown chip {name_or_path!r}; built-in: {', '.join(list_profiles())}")
    try:
        chip = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ChipError(f"cannot read chip {p}: {e}") from None
    return validate(chip)


def chip_sha256(chip: dict[str, Any]) -> str:
    """Hash of the canonical JSON: results record the exact chip they were measured on."""
    return sha256_hex(canonical_json(chip))


def numerics(chip: dict[str, Any]) -> dict[str, Any]:
    """Interpreter settings implied by the chip (§9): MUFU error and accumulator rounding."""
    return {"mufu_ulp_error": float(chip["mufu"]["ulp_error"]), "mma_k_chunk": chip["mma"]["k_chunk"]}
