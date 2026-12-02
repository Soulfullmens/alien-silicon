"""Run the sim-to-real measurement on real cloud GPUs with one command (Modal, per-second billing).

    pip install modal && modal setup          # once; the free Starter plan includes monthly credits
    modal run analysis/modal_sim2real.py      # A100 (sm_80), L4 (sm_89), H100 (sm_90)
    modal run analysis/modal_sim2real.py --gpus L4

Writes analysis/results/real_<gpu>.json, then compare locally:

    python analysis/sim2real.py compare analysis/results/real_a100.json --chip a100-guess

Each GPU runs 27 GEMM tilings at 2048^3, checks every output, and takes a few minutes.
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "triton", "numpy", "jsonschema", "z3-solver")
         .add_local_dir(ROOT, "/repo", ignore=[".git", "**/__pycache__", "build", "*.egg-info"]))
app = modal.App("alien-silicon-sim2real", image=image)


@app.function(gpu="A100", timeout=1800)
def measure(stages: int) -> dict:
    import sys

    sys.path.insert(0, "/repo")
    from aliensilicon.search import GEMM_TILES
    from analysis.sim2real import SHAPE
    from backends.triton import measure as run

    return run(SHAPE, list(GEMM_TILES), num_stages=stages)


@app.local_entrypoint()
def main(gpus: str = "A100,L4,H100", stages: int = 1):
    out = ROOT / "analysis" / "results"
    out.mkdir(parents=True, exist_ok=True)
    for gpu in gpus.split(","):
        r = measure.with_options(gpu=gpu).remote(stages)
        path = out / f"real_{gpu.lower()}{'' if stages == 1 else f'_stages{stages}'}.json"
        path.write_text(json.dumps(r, indent=1) + "\n")
        bad = [t for t, v in r["results"].items() if v.get("correct") is False]
        print(f"{gpu}: {r['device']} -> {path.name}" + (f"  WRONG: {bad}" if bad else ""))
