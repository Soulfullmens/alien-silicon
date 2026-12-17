"""Latency microbenchmarks (master plan §21.1), in Triton so they run on a free Colab T4.

Each kernel runs a chain of N *dependent* steps in one CTA, so time / N is the latency of one step.
The FMA chain calibrates the clock: a dependent FFMA takes 4 cycles on Volta/Turing/Ampere (NVIDIA
microbenchmark literature, e.g. Jia et al., "Dissecting the NVIDIA Turing T4 GPU via
Microbenchmarking", 2019), so cycles = ns x (4 / ns per FMA step).

These numbers are measured once per GPU and feed cost model v2's latency chains. They are not fitted to
kernel timings, so the attention and GEMM measurements stay a held-out test of the model.
"""
from typing import Any

import triton
import triton.language as tl

N_STEPS = 4096


@triton.jit
def fma_chain(X, N: tl.constexpr):
    x = tl.load(X)
    for _ in range(N // 16):
        for _ in tl.static_range(16):  # 16 dependent FMAs per iteration: loop overhead is amortized
            x = x * 0.999999 + 1e-7
    tl.store(X, x)


@triton.jit
def load_chain(P, OUT, N: tl.constexpr):
    i = 0
    for _ in range(N):
        i = tl.load(P + i)
    tl.store(OUT, i)


@triton.jit
def reduce_chain(X, N: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    offs = tl.arange(0, R)[:, None] * C + tl.arange(0, C)[None, :]
    x = tl.load(X + offs)
    for _ in range(N):
        x = x - tl.max(x, axis=1, keep_dims=True) * 0.5
    tl.store(X + offs, x)


@triton.jit
def exp_chain(X, N: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    offs = tl.arange(0, R)[:, None] * C + tl.arange(0, C)[None, :]
    x = tl.load(X + offs)
    for _ in range(N):
        x = tl.exp2(x * -0.5)
    tl.store(X + offs, x)


@triton.jit
def dot_chain(A, B, OUT, N: tl.constexpr, M: tl.constexpr, K: tl.constexpr, NN: tl.constexpr):
    a = tl.load(A + tl.arange(0, M)[:, None] * K + tl.arange(0, K)[None, :])
    b = tl.load(B + tl.arange(0, K)[:, None] * NN + tl.arange(0, NN)[None, :])
    acc = tl.zeros((M, NN), dtype=tl.float32)
    for _ in range(N):
        acc = tl.dot(a, b, acc) * 0.5
    tl.store(OUT + tl.arange(0, M)[:, None] * NN + tl.arange(0, NN)[None, :], acc)


@triton.jit
def stream_read(X, OUT, n, REPS: tl.constexpr, BLOCK: tl.constexpr):
    """Every CTA reads its strided share of X, REPS times, bypassing L1 (.cg): bandwidth of where X lives."""
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    acc = tl.zeros((BLOCK,), tl.float32)
    for _ in range(REPS):
        for start in range(pid * BLOCK, n, nprog * BLOCK):
            acc += tl.load(X + start + tl.arange(0, BLOCK), cache_modifier=".cg").to(tl.float32)
    tl.store(OUT + pid * BLOCK + tl.arange(0, BLOCK), acc)


def bandwidth(device: str = "cuda", time_it: bool = True) -> dict[str, Any]:
    """Read bandwidth of L2 (a 3 MB buffer: fits the T4's 4 MB L2) and of DRAM (256 MB), in GB/s and in bytes
    per SM clock at the sampled clock. Cost model v2.1 needs L2 bandwidth; no kernel timing is used to set it."""
    import torch

    from .gpuclock import sampled, steady, warm_up

    out: dict[str, Any] = {}
    if device == "cuda" and time_it:
        out["warm_up"] = warm_up()
    sms = torch.cuda.get_device_properties(0).multi_processor_count if device == "cuda" else 40
    block, ctas = 1024, 8 * sms
    for label, nbytes, reps in (("l2", 3 << 20, 64), ("dram", 256 << 20, 1)):
        n = nbytes // 2
        x = torch.ones(n, dtype=torch.float16, device=device)
        o = torch.empty(ctas * block, dtype=torch.float32, device=device)

        def go(x=x, o=o, n=n, reps=reps):
            stream_read[(ctas,)](x, o, n, REPS=reps, BLOCK=block, num_warps=4)

        go()
        if not time_it:
            out[label] = {"bytes": nbytes * reps}
            continue
        clock: dict[str, Any] = {}
        with sampled(clock):
            ms = triton.testing.do_bench(go, warmup=10, rep=200)
        gbs = nbytes * reps / (ms * 1e-3) / 1e9
        mhz = (clock.get("sm_mhz") or {}).get("mean")
        out[label] = {"ms": ms, "bytes": nbytes * reps, "gb_s": gbs, "sm_mhz": mhz, "steady": steady(clock),
                      "bytes_per_clk": gbs * 1e9 / (mhz * 1e6) if mhz else None}
    return out


def run_all(device: str = "cuda", n: int = N_STEPS, time_it: bool = True) -> dict[str, Any]:
    """ns per dependent step for each chain, plus the clock implied by the FMA chain."""
    import numpy as np
    import torch

    from .gpuclock import sampled, steady, warm_up

    clocks: dict[str, Any] = {}

    def bench(make, name: str) -> float | None:
        """ns per step from two chain lengths (n and 2n): the difference cancels launch overhead. The SM
        clock is sampled per chain, so each latency converts to cycles with its own clock."""
        short, long_ = make(n), make(2 * n)
        short()
        long_()
        if not time_it:
            return None
        torch.cuda.synchronize()
        clock: dict[str, Any] = {}
        with sampled(clock):
            t1 = triton.testing.do_bench(short, warmup=5, rep=50)
            t2 = triton.testing.do_bench(long_, warmup=5, rep=50)
        clocks[name] = {**clock, "steady": steady(clock)}
        return float(t2 - t1) * 1e6 / n  # ms difference over n extra steps, in ns

    out: dict[str, Any] = {"n_steps": n, "triton": triton.__version__, "torch": torch.__version__, "steps_ns": {}}
    if device == "cuda":
        out["device"] = torch.cuda.get_device_name()
        out["capability"] = list(torch.cuda.get_device_capability())

    def record(name: str, make: Any, warps: int) -> None:
        out["steps_ns"][name] = bench(make, name)
        out.setdefault("num_warps", {})[name] = warps

    if device == "cuda" and time_it:
        out["warm_up"] = warm_up()
    x = torch.ones(1, device=device)
    record("fma", lambda m: lambda: fma_chain[(1,)](x, N=m, num_warps=1), 1)
    rng = np.random.default_rng(0)
    for label, elems in (("load_l2", 1 << 16), ("load_dram", 1 << 24)):  # 256 KB fits L2; 64 MB does not
        perm = rng.permutation(elems).astype(np.int32)
        nxt = np.empty(elems, np.int32)
        nxt[perm] = np.roll(perm, -1)  # one random cycle through every element
        p = torch.from_numpy(nxt).to(device)
        o = torch.zeros(1, dtype=torch.int32, device=device)
        record(label, lambda m, p=p, o=o: lambda: load_chain[(1,)](p, o, N=m, num_warps=1), 1)
    tile = torch.rand(16, 64, device=device)
    record("reduce_16x64_4warps", lambda m: lambda: reduce_chain[(1,)](tile, N=m, R=16, C=64, num_warps=4), 4)
    record("exp2_16x64_4warps", lambda m: lambda: exp_chain[(1,)](tile, N=m, R=16, C=64, num_warps=4), 4)
    a = torch.rand(16, 64, device=device).half()
    b = torch.rand(64, 64, device=device).half()
    c = torch.empty(16, 64, device=device)
    record("dot_16x64x64_4warps", lambda m: lambda: dot_chain[(1,)](a, b, c, N=m, M=16, K=64, NN=64,
                                                                       num_warps=4), 4)
    out["gpu_clock"] = clocks
    # cycles per step with each chain's own measured clock (nvidia-smi mean SM MHz)
    out["steps_clk"] = {k: v * clocks[k]["sm_mhz"]["mean"] / 1e3 for k, v in out["steps_ns"].items()
                        if v is not None and clocks.get(k, {}).get("sm_mhz")}
    fma_clk = out["steps_clk"].get("fma")
    if fma_clk:
        out["fma_latency_clk"] = fma_clk  # 4 expected on Volta/Turing/Ampere: a check on the clock reading
    return out
