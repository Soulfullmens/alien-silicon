"""Measure latencies on a GPU for cost model v2 (master plan §21.1):

    python analysis/microbench.py --out analysis/results/microbench_<gpu>.json
"""
import argparse
import json
from pathlib import Path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from backends.triton.microbench import run_all

    r = run_all()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
