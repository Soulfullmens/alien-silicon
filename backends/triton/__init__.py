"""Tile IR GEMM family -> Triton, for real GPUs (NVIDIA sm_80+, AMD via ROCm Triton).

shortcut: lowers the W1 tiling family from its parameters (same algorithm as
aliensilicon.search.gemm_source: one BM x BN tile per CTA, BK-wide K steps, f32 accumulate,
128 threads, no pipelining). A general IR -> Triton lowering replaces it once agents submit
other shapes of kernel.

Verified finding (2026-12-03, Triton 3.9): for sm_75 (T4) Triton emits scalar FMAs for tl.dot,
no tensor-core mma.sync. A T4 measured through Triton is an FMA-only chip; use sm_80+ to
anchor the MMA model, or the CUDA C++ backend (§21) for T4 tensor cores.
"""
from typing import Any

import triton
import triton.language as tl

from .gpuclock import sampled, steady, warm_up

NUM_WARPS = 4  # 128 threads, as in the IR kernels


@triton.jit
def gemm_kernel(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(A + rm[:, None] * K + (k0 + rk)[None, :])
        b = tl.load(B + (k0 + rk)[:, None] * N + rn[None, :])
        acc += tl.dot(a, b)
    tl.store(C + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


@triton.jit
def softmax_kernel(X, Y, rows, cols, R: tl.constexpr, BLOCK: tl.constexpr):
    """W2 family variant: R rows per program, whole row in registers (as aliensilicon.search's W2 family)."""
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, BLOCK)
    mask = (r[:, None] < rows) & (c[None, :] < cols)
    x = tl.load(X + r[:, None] * cols + c[None, :], mask=mask, other=-float("inf")).to(tl.float32)
    m = tl.max(x, axis=1)
    e = tl.exp2((x - m[:, None]) * 1.4426950408889634)
    s = tl.sum(e, axis=1)
    tl.store(Y + r[:, None] * cols + c[None, :], (e / s[:, None]).to(tl.float16), mask=mask)


def softmax_compile_report(r: int, threads: int, cols: int, arch: int = 75) -> dict[str, Any]:
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    sig = {"X": "*fp16", "Y": "*fp16", "rows": "i32", "cols": "i32", "R": "constexpr", "BLOCK": "constexpr"}
    src = ASTSource(softmax_kernel, sig, constexprs={"R": r, "BLOCK": triton.next_power_of_2(cols)})
    k = triton.compile(src, target=GPUTarget("cuda", arch, 32), options={"num_warps": threads // 32})
    return {"arch": arch, "smem_bytes": k.metadata.shared, "ptx_lines": k.asm["ptx"].count("\n")}


def measure_softmax(shape: dict[str, int], variants: list[tuple[int, int]]) -> dict[str, Any]:
    """On a GPU: time and check every W2 family variant (rows per program, threads)."""
    import numpy as np
    import torch

    from aliensilicon.tasks import check

    rows, cols = shape["rows"], shape["cols"]
    g = torch.Generator(device="cpu").manual_seed(0)
    x = (torch.rand(rows, cols, generator=g) * 3).half().cuda()
    xd = x.double().cpu().numpy()
    ref = np.exp(xd - xd.max(1, keepdims=True))
    ref /= ref.sum(1, keepdims=True)
    warm = warm_up()
    out = {"task": "w2", "warm_up": warm, "device": torch.cuda.get_device_name(),
           "capability": list(torch.cuda.get_device_capability()), "triton": triton.__version__,
           "torch": torch.__version__, "shape": shape, "results": {}}
    for r, t in variants:
        y = torch.empty_like(x)

        def run(r=r, t=t, y=y):
            softmax_kernel[(triton.cdiv(rows, r),)](x, y, rows, cols, R=r, BLOCK=triton.next_power_of_2(cols),
                                                     num_warps=t // 32)

        try:
            run()
            torch.cuda.synchronize()
            ok = check(y.cpu().numpy(), ref)
            for _attempt in range(2):  # re-time once if the clock moved while timing
                clock: dict[str, Any] = {}
                with sampled(clock):
                    ms = triton.testing.do_bench(run, warmup=25, rep=100)
                if steady(clock) is not False:
                    break
        except Exception as e:  # noqa: BLE001 - a variant that does not fit the GPU is a result, not a crash
            out["results"][f"r{r}_t{t}"] = {"error": f"{type(e).__name__}: {e}"[:200]}
            continue
        out["results"][f"r{r}_t{t}"] = {"ms": float(ms), "correct": bool(ok),
                                        "gb_s": 4 * rows * cols / (ms * 1e-3) / 1e9, "gpu_clock": clock,
                                        "clock_steady": steady(clock)}
    return out


def ptxas_resources(bm: int, bn: int, bk: int, arch: int = 75, num_stages: int = 1) -> dict[str, int]:
    """Registers and spill bytes per thread for one GEMM variant, from NVIDIA's ptxas (bundled with Triton,
    no GPU needed). Feed to aliensilicon.cost.estimate(..., compiled=...)."""
    import os
    import re
    import subprocess
    import tempfile

    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    sig = {"A": "*fp16", "B": "*fp16", "C": "*fp16", "M": "i32", "N": "i32", "K": "i32",
           "BM": "constexpr", "BN": "constexpr", "BK": "constexpr"}
    k = triton.compile(ASTSource(gemm_kernel, sig, constexprs={"BM": bm, "BN": bn, "BK": bk}),
                       target=GPUTarget("cuda", arch, 32), options={"num_warps": NUM_WARPS, "num_stages": num_stages})
    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "k.ptx")
        with open(path, "w") as f:
            f.write(k.asm["ptx"])
        out = subprocess.run([ptxas, f"-arch=sm_{arch}", "-v", path, "-o", os.devnull], capture_output=True,
                             text=True, check=True).stderr
    regs = int(re.search(r"Used (\d+) registers", out).group(1))
    spill = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", out)
    return {"regs": regs, "spill_bytes": int(spill.group(1)) + int(spill.group(2))}


def compile_report(bm: int, bn: int, bk: int, arch: int = 80, num_stages: int = 1) -> dict[str, Any]:
    """Compile one variant for an NVIDIA target with the real Triton toolchain; no GPU needed."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    sig = {"A": "*fp16", "B": "*fp16", "C": "*fp16", "M": "i32", "N": "i32", "K": "i32",
           "BM": "constexpr", "BN": "constexpr", "BK": "constexpr"}
    src = ASTSource(gemm_kernel, sig, constexprs={"BM": bm, "BN": bn, "BK": bk})
    k = triton.compile(src, target=GPUTarget("cuda", arch, 32),
                       options={"num_warps": NUM_WARPS, "num_stages": num_stages})
    ptx = k.asm["ptx"]
    return {"arch": arch, "smem_bytes": k.metadata.shared, "mma_sync": ptx.count("mma.sync"),
            "fma_f32": ptx.count("fma.rn.f32")}


def measure(shape: dict[str, int], tiles: list[tuple[int, int, int]], num_stages: int = 1) -> dict[str, Any]:
    """On a GPU: time every variant (median ms, triton.testing.do_bench) and check it with the task rule."""
    import numpy as np
    import torch

    from aliensilicon.tasks import check

    M, N, K = shape["M"], shape["N"], shape["K"]
    g = torch.Generator(device="cpu").manual_seed(0)
    a = torch.rand(M, K, generator=g).half().cuda()
    b = torch.rand(K, N, generator=g).half().cuda()
    ref = a.double().cpu().numpy() @ b.double().cpu().numpy()
    warm = warm_up()
    out = {"warm_up": warm, "device": torch.cuda.get_device_name(),
           "capability": list(torch.cuda.get_device_capability()),
           "triton": triton.__version__, "torch": torch.__version__, "shape": shape, "num_stages": num_stages,
           "results": {}}
    for bm, bn, bk in tiles:
        c = torch.empty(M, N, dtype=torch.float16, device="cuda")

        def run(bm=bm, bn=bn, bk=bk, c=c):
            gemm_kernel[(M // bm, N // bn)](a, b, c, M, N, K, BM=bm, BN=bn, BK=bk,
                                             num_warps=NUM_WARPS, num_stages=num_stages)

        try:
            run()
            torch.cuda.synchronize()
            ok = check(c.cpu().numpy(), ref)
            for _attempt in range(2):  # re-time once if the clock moved while timing
                clock: dict[str, Any] = {}
                with sampled(clock):
                    ms = triton.testing.do_bench(run, warmup=25, rep=100)
                if steady(clock) is not False:
                    break
        except Exception as e:  # noqa: BLE001 - a variant that does not fit the GPU is a result, not a crash
            out["results"][f"{bm}x{bn}x{bk}"] = {"error": f"{type(e).__name__}: {e}"[:200]}
            continue
        out["results"][f"{bm}x{bn}x{bk}"] = {"ms": float(ms), "correct": bool(ok),
                                             "tflops": 2 * M * N * K / (ms * 1e-3) / 1e12, "gpu_clock": clock,
                                             "clock_steady": steady(clock)}
    np.seterr(all="warn")
    return out
