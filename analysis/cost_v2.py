"""Cost model v2 against real T4 data (no GPU needed: every kernel is compiled offline for sm_75).

    python analysis/cost_v2.py [--out analysis/results/cost_v2_t4.json]

W3 (attention) was used to choose v2's formula: its Nsight Compute counters (run 5) showed which terms matter.
W1 (27 GEMM tilings) and W2 (9 softmax variants) are held out: they were measured on 2026-12-06 and never used
to build v2. v1 numbers on the same data are printed for comparison.

Caveats, stated up front: the W1/W2 runs predate clock sampling, so their clock is assumed to be the 1,590 MHz
the T4 held in every later run; W2 kernels are all within 8% of each other, so its ranking is weak evidence.
"""
import argparse
import json
import math
from pathlib import Path

from aliensilicon.chips import load_chip
from aliensilicon.cost.v2 import estimate_compiled
from analysis.sim2real import W3_SHAPE, spearman, w3_kernels

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "analysis" / "results"
T4_MHZ = 1590


def _stats(pred: dict[str, float], real: dict[str, float]) -> dict[str, float]:
    names = sorted(real)
    p, r = [pred[n] for n in names], [real[n] for n in names]
    err = [abs(a / b - 1) for a, b in zip(p, r, strict=True)]
    return {"spearman": spearman(p, r), "mean_abs_error": sum(err) / len(err), "n": len(r)}


def _rank(pred: dict[str, float], real: dict[str, float]) -> float:
    names = sorted(real)
    return spearman([pred[n] for n in names], [real[n] for n in names])


def w3(chip: dict) -> dict:
    from aliensilicon.tasks import TASKS
    from backends.triton.lower import counters

    dims = TASKS["w3"].dims(W3_SHAPE) | W3_SHAPE
    compulsory = 4 * W3_SHAPE["seq"] * 64 * 2  # Q, K, V read once, O written once (f16)
    ncu = json.loads((RES / "ncu_t4_w3_run5.json").read_text())["kernels"]
    run4 = json.loads((RES / "real_t4_w3_run4.json").read_text())["results"]
    cyc, ms, detail = {}, {}, {}
    for name, k in w3_kernels().items():
        c = counters(k, dims, arch=75)
        at_ncu = estimate_compiled(c, chip, compulsory, clock_ghz=0.585)  # ncu locks the SM clock at 585 MHz
        mhz = sum(run4[name]["sm_mhz_mean"]) / len(run4[name]["sm_mhz_mean"])
        ms[name] = estimate_compiled(c, chip, compulsory, clock_ghz=mhz / 1e3)["us"] / 1e3
        cyc[name] = at_ncu["cycles"]
        detail[name] = {"pred_cycles_585": at_ncu["cycles"], "ncu_cycles": ncu[name][0], "pred_ms": ms[name],
                        "real_ms": run4[name]["ms"], "bottleneck": at_ncu["bottleneck"],
                        "bank_conflict_share": at_ncu["bank_conflict_share"], "spill_bytes": c["local_bytes"],
                        "smem_wavefronts": c["smem_wavefronts"], "ncu_smem_wavefronts": ncu[name][2]}
    return {"cycles_vs_ncu": _stats(cyc, {n: v[0] for n, v in ncu.items()}),
            "ms_vs_run4": _stats(ms, {n: run4[n]["ms"] for n in run4}), "kernels": detail}


def _hand_compiled(fn, sig, constexprs, warps, stages=None):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(sig.values()) if t != "constexpr"}
    opts = {"num_warps": warps} | ({"num_stages": stages} if stages else {})
    return triton.compile(ASTSource(fn, sig, constexprs=constexprs, attrs=attrs), target=GPUTarget("cuda", 75, 32),
                          options=opts)


def w1(chip: dict) -> dict:
    from aliensilicon.cost import estimate
    from aliensilicon.search import _build, gemm_source
    from aliensilicon.tasks import TASKS
    from backends.triton import NUM_WARPS, gemm_kernel
    from backends.triton.sass import analyze, per_launch, sass_of

    data = json.loads((RES / "real_t4_w1.json").read_text())
    M, N, K = (data["shape"][x] for x in "MNK")
    sig = {"A": "*fp16", "B": "*fp16", "C": "*fp16", "M": "i32", "N": "i32", "K": "i32",
           "BM": "constexpr", "BN": "constexpr", "BK": "constexpr"}
    dims = TASKS["w1"].dims(data["shape"]) | data["shape"]
    from backends.triton.lower import _ptxas_report

    v2, v21, v1, real = {}, {}, {}, {}
    for name, r in data["results"].items():
        if "ms" not in r:
            continue
        bm, bn, bk = map(int, name.split("x"))
        comp = _hand_compiled(gemm_kernel, sig, {"BM": bm, "BN": bn, "BK": bk}, NUM_WARPS, data["num_stages"])
        c = per_launch(analyze(sass_of(comp), [K // bk], NUM_WARPS), (M // bm) * (N // bn))
        rep = _ptxas_report(comp, 75)
        c |= {"threads_per_cta": 32 * NUM_WARPS, "regs": rep["regs"], "stack_bytes": rep["stack_bytes"],
              "smem_bytes": comp.metadata.shared}
        comp_bytes = 2 * (M * K + K * N + M * N)
        v2[name] = estimate_compiled(c, chip, comp_bytes, clock_ghz=T4_MHZ / 1e3, spill_rule="dram")["us"] / 1e3
        v21[name] = estimate_compiled(c, chip, comp_bytes, clock_ghz=T4_MHZ / 1e3)["us"] / 1e3
        v1[name] = estimate(_build(gemm_source(bm, bn, bk, w1=True)), chip, dims)["kernel_cycles"]
        real[name] = r["ms"]
    return {"v2": _stats(v2, real), "v2.1_in_sample": _stats(v21, real), "v1_ranking": _rank(v1, real),
            "kernels": {n: {"pred_ms": v2[n], "pred_ms_v2.1": v21[n], "real_ms": real[n]} for n in real}}


def w2(chip: dict) -> dict:
    from aliensilicon.cost import estimate
    from aliensilicon.search import _build, family_sources
    from aliensilicon.tasks import TASKS
    from backends.triton import softmax_kernel
    from backends.triton.sass import analyze, per_launch, sass_of

    data = json.loads((RES / "real_t4_w2.json").read_text())
    rows, cols = data["shape"]["rows"], data["shape"]["cols"]
    sig = {"X": "*fp16", "Y": "*fp16", "rows": "i32", "cols": "i32", "R": "constexpr", "BLOCK": "constexpr"}
    dims = TASKS["w2"].dims(data["shape"]) | data["shape"]
    srcs = family_sources("w2")
    v2, v1, real = {}, {}, {}
    for name, r in data["results"].items():
        rr, t = (int(x[1:]) for x in name.split("_"))
        comp = _hand_compiled(softmax_kernel, sig, {"R": rr, "BLOCK": cols}, t // 32)
        c = per_launch(analyze(sass_of(comp), [], t // 32), math.ceil(rows / rr))
        v2[name] = estimate_compiled(c, chip, 2 * rows * cols * 2, clock_ghz=T4_MHZ / 1e3)["us"] / 1e3
        v1[name] = estimate(_build(srcs[name]), chip, dims)["kernel_cycles"]
        real[name] = r["ms"]
    return {"v2": _stats(v2, real), "v1_ranking": _rank(v1, real),
            "kernels": {n: {"pred_ms": v2[n], "real_ms": real[n]} for n in real}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "cost_v2_t4.json"))
    args = ap.parse_args()
    chip = load_chip("t4-triton")
    out = {"chip": "t4-triton", "w3_fit_data": w3(chip), "w1_held_out": w1(chip), "w2_held_out": w2(chip)}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for task, r in out.items():
        if isinstance(r, dict):
            print(task, {k: v for k, v in r.items() if k != "kernels"})


if __name__ == "__main__":
    main()
