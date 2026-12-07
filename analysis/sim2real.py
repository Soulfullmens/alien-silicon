"""Sim-to-real check (Gate G2, early): does the cost model rank real GPU kernels correctly?

Step 1, on a machine with an NVIDIA GPU (sm_80+ for tensor cores; a free Colab/Kaggle T4 measures the
FMA path, since Triton has no T4 tensor-core support):

    pip install -e ".[gpu]"
    python analysis/sim2real.py measure --out analysis/results/real_<gpu>.json

Free option: a Colab or Kaggle T4 runs step 1 directly (no Modal). Triton has no T4 tensor-core path,
so compare it with the profile that models that: `--chip t4-triton`.

Step 2, anywhere (CPU is fine):

    python analysis/sim2real.py compare analysis/results/real_<gpu>.json --chip <profile>

Prints Spearman rho between simulated kernel_cycles and measured time over a kernel family:
`--task w1` (27 GEMM tilings, the default), `--task w2` (9 softmax variants: reductions, exp and memory
traffic, no tensor cores, so a free T4 measures it like for like) or `--task w3` (6 attention variants plus
the single-pass online-softmax kernel, through the generic lowering: does the discovery win on real
hardware?). Gate G2 passes at rho >= 0.8; 0.6-0.8 is moderate fidelity (master plan I-9).
"""
import argparse
import json
from pathlib import Path

import numpy as np

SHAPE = {"M": 2048, "N": 2048, "K": 2048}
W2_SHAPE = {"rows": 8192, "cols": 2048}
W3_SHAPE = {"seq": 4096}
ROOT = Path(__file__).resolve().parent.parent


def w3_kernels() -> dict:
    """The 6 W3 family variants plus the single-pass online-softmax kernel (the FlashAttention idea),
    all built from DSL source and lowered by the generic IR -> Triton lowering."""
    from aliensilicon.search import family_sources
    from judge.static_check import build_submission

    srcs = dict(family_sources("w3"))
    srcs["online"] = (ROOT / "tests" / "fixtures" / "attention_online.py").read_text()
    return {n: next(iter(build_submission(s).values())) for n, s in srcs.items()}


def spearman(a: list[float], b: list[float]) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--task", default="w1", choices=("w1", "w2", "w3"))
    m.add_argument("--num-stages", type=int, default=1, help="1 matches the IR kernels (no pipelining)")
    o = sub.add_parser("once", help="warm up, then launch each kernel exactly once (for Nsight Compute: ncu)")
    o.add_argument("--task", default="w3", choices=("w3",))
    c = sub.add_parser("compare")
    c.add_argument("real", type=Path)
    c.add_argument("--chip", required=True)
    c.add_argument("--compiler", action="store_true",
                   help="take registers and spills from ptxas (W1, W3; no GPU needed) instead of the model")
    a = ap.parse_args()

    from aliensilicon.search import GEMM_TILES

    if a.cmd == "once":
        import numpy as np
        import torch

        from aliensilicon.tasks import TASKS
        from backends.triton.gpuclock import warm_up
        from backends.triton.lower import NP_DTYPE, compile_lowered, grid

        t = TASKS["w3"]
        dims, x = t.dims(W3_SHAPE) | W3_SHAPE, t.make_inputs("D1", 0, W3_SHAPE)
        warm_up()
        for i, (name, k) in enumerate(w3_kernels().items()):
            args = []
            for p in k.params:
                v = k.values[p["value"]]
                arr = x.get(p["name"], np.zeros(tuple(dims[d] if isinstance(d, str) else d for d in v.shape),
                                                NP_DTYPE[v.dtype]))
                args.append(torch.from_numpy(np.ascontiguousarray(arr)).cuda())
            compile_lowered(k, dims)[grid(k, dims)](*args, num_warps=max(1, k.threads // 32))
            torch.cuda.synchronize()
            print(f"launch {i}: {name}", flush=True)
        return

    if a.cmd == "measure":
        from backends.triton import measure, measure_softmax

        if a.task == "w3":
            from aliensilicon.tasks import TASKS
            from backends.triton.lower import measure as measure_lowered

            r = measure_lowered(w3_kernels(), TASKS["w3"], W3_SHAPE)
        elif a.task == "w2":
            from aliensilicon.search import W2_VARIANTS

            r = measure_softmax(W2_SHAPE, list(W2_VARIANTS))
        else:
            r = measure(SHAPE, list(GEMM_TILES), num_stages=a.num_stages)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps(r, indent=1))
        return

    from aliensilicon.chips import load_chip
    from aliensilicon.search import sweep

    real = json.loads(a.real.read_text())
    shape = real["shape"]
    if real.get("task") == "w3":
        from aliensilicon.cost import estimate
        from aliensilicon.tasks import TASKS

        chip, dims = load_chip(a.chip), TASKS["w3"].dims(shape) | shape
        arch = int("".join(map(str, real["capability"])))
        sim = {}
        for n, k in w3_kernels().items():
            compiled = None
            if a.compiler:
                from backends.triton.lower import ptxas_resources

                compiled = ptxas_resources(k, dims, arch=arch)
            sim[n] = estimate(k, chip, dims, compiled=compiled)["kernel_cycles"]
    elif real.get("task") == "w2":
        from aliensilicon.search import task_sweep
        from aliensilicon.tasks import TASKS

        sim = task_sweep(TASKS["w2"], load_chip(a.chip), shape)
    elif a.compiler:
        from aliensilicon.cost import estimate
        from aliensilicon.search import GEMM_TILES, gemm_dims, gemm_variant, tile_name
        from backends.triton.lower import ptxas_resources

        arch = int("".join(map(str, real["capability"])))
        chip = load_chip(a.chip)
        sim = {}
        for t in GEMM_TILES:
            k, d = gemm_variant(*t), gemm_dims(shape, *t)
            sim[tile_name(*t)] = estimate(k, chip, d, compiled=ptxas_resources(k, d, arch=arch))["kernel_cycles"]
    else:
        sim = sweep(load_chip(a.chip), shape)
    ok = {t: v["ms"] for t, v in real["results"].items() if v.get("correct")}
    wrong = [t for t, v in real["results"].items() if "correct" in v and not v["correct"]]
    common = sorted(set(sim) & set(ok))
    rho = spearman([sim[t] for t in common], [ok[t] for t in common])
    print(f"{real['device']} (sm_{''.join(map(str, real['capability']))}), {len(common)} variants, "
          f"chip profile {a.chip}")
    print(f"Spearman rho = {rho:.3f}  ->  G2 {'PASS' if rho >= 0.8 else 'moderate' if rho >= 0.6 else 'FAIL'}")
    print(f"real best {min(ok, key=ok.get)}, simulated best {min(sim, key=sim.get)}")
    if "online" in ok and "online" in sim:
        fam_r = min(v for t, v in ok.items() if t != "online")
        fam_s = min(v for t, v in sim.items() if t != "online")
        print(f"online-softmax kernel vs best family kernel: real {fam_r / ok['online']:.2f}x, "
              f"simulated {fam_s / sim['online']:.2f}x faster")
    errors = {t: v["error"] for t, v in real["results"].items() if "error" in v}
    if errors:
        print(f"FAILED TO RUN on GPU: {errors}")
    if wrong:
        print(f"WRONG RESULTS on GPU (must be fixed before any claim): {wrong}")


if __name__ == "__main__":
    main()
