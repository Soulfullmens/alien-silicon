"""Tile IR -> Triton, for any kernel (not only the search families): agent kernels become real GPU code.

    src = lower(kernel, dims)                       # Triton source, specialized to these dims
    out = run(kernel, inputs, dims, device="cpu")   # TRITON_INTERPRET=1 on CPU, or "cuda" on a GPU
    res = ptxas_resources(kernel, dims, arch=75)    # registers/spills from NVIDIA's ptxas, no GPU
    c = counters(kernel, dims, arch=75)              # dynamic counts from the compiled SASS, no GPU (sass.py)

Security: the IR comes from untrusted agents (already built in the sandbox and replayed by
judge.ir_check). The generated source contains only what this module writes itself: integers,
finite floats via repr, and names and operators from fixed tables. No name or string from the IR
reaches the source; every value is called v<id>, every parameter p<i>. `_int`, `_num` and the
table lookups enforce this, so a crafted IR cannot inject code.

Semantics: tiles are padded to powers of two (Triton block shapes). Padded elements are replaced
by the identity (-inf, +inf, 0) before anything that mixes elements: reductions and mma. Loads and
stores mask to the logical shape and, when clipped, to the tensor's edge. barrier/wait are no-ops
(Triton synchronizes itself) and async_copy is a plain load.

Not lowerable yet (raises NotLowerable): gather_load, multi-kernel programs, views of part of an
SMEM/RMEM tile, mma tiles smaller than 16 in any dimension.
"""
import importlib.util
import math
import os
import tempfile
from typing import Any

import numpy as np

from aliensilicon.ir import Block, Kernel, Op

TL_DTYPE = {"f16": "tl.float16", "f32": "tl.float32", "i32": "tl.int32", "i8": "tl.int8", "bool": "tl.int1"}
NP_DTYPE = {"f16": np.float16, "f32": np.float32, "i32": np.int32, "i8": np.int8}
_BIN = {"add": "({} + {})", "sub": "({} - {})", "mul": "({} * {})", "iadd": "({} + {})", "isub": "({} - {})",
        "imul": "({} * {})", "and": "({} & {})", "or": "({} | {})", "xor": "({} ^ {})", "shl": "({} << {})",
        "shr": "({} >> {})", "max": "tl.maximum({}, {})", "min": "tl.minimum({}, {})"}
_UN = {"neg": "(-{})", "abs": "tl.abs({})"}
_CMP = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}
_MUFU = {"exp2": "tl.exp2({})", "log2": "tl.log2({})", "rcp": "(1.0 / {})", "rsqrt": "tl.rsqrt({})",
         "sin": "tl.sin({})", "cos": "tl.cos({})"}
_REDUCE = {"max": "tl.max", "min": "tl.min", "sum": "tl.sum"}
_IDENTITY = {"max": "float('-inf')", "min": "float('inf')", "sum": "0.0"}
_INT_IDENTITY = {"max": "-2147483648", "min": "2147483647", "sum": "0"}


class NotLowerable(ValueError):
    """The kernel uses something the Triton lowering does not support yet."""


def _int(x: Any) -> int:
    if not isinstance(x, int) or isinstance(x, bool):
        raise NotLowerable(f"expected an int, got {type(x).__name__}")
    return x


def _num(x: Any) -> str:
    if isinstance(x, bool) or not isinstance(x, int | float) or not math.isfinite(x):
        raise NotLowerable(f"expected a finite number, got {x!r}")
    return repr(x) if isinstance(x, int) else repr(float(x))


def _pow2(n: int) -> int:
    return 1 << max(0, (_int(n) - 1).bit_length())


class _Gen:
    def __init__(self, k: Kernel, dims: dict[str, int]):
        self.k, self.dims, self.lines, self.depth = k, dims, [], 1
        self.params = {p["value"]: i for i, p in enumerate(k.params)}

    def emit(self, line: str) -> None:
        self.lines.append("    " * self.depth + line)

    def shape(self, vid: int) -> tuple[int, ...]:
        return tuple(self.dims[d] if isinstance(d, str) else _int(d) for d in self.k.values[_int(vid)].shape)

    def padded(self, vid: int) -> tuple[int, ...]:
        return tuple(_pow2(n) for n in self.shape(vid))

    def ref(self, x: Any) -> str:
        if isinstance(x, str):
            if not x.startswith("%"):
                raise NotLowerable("bad value reference")
            vid = int(x[1:])
            if self.k.values[vid].space == "GMEM":
                raise NotLowerable("a GMEM tensor used directly as an operand")
            return f"v{vid}"
        return _num(x)

    def mask(self, vid: int, axes: tuple[int, ...] | None = None) -> str | None:
        """Mask of a tile's logical elements along `axes` (default: all), or None if nothing is padded."""
        shape, pad = self.shape(vid), self.padded(vid)
        rank = len(shape)
        parts = []
        for ax in range(rank) if axes is None else axes:
            if shape[ax] != pad[ax]:
                idx = ", ".join(":" if i == ax else "None" for i in range(rank))
                parts.append(f"(tl.arange(0, {pad[ax]}) < {shape[ax]})[{idx}]")
        return " & ".join(parts) if parts else None

    # ---------------------------------------------------------------- GMEM addressing

    def gmem_block(self, vid: int, index: list[Any] | None, tile_vid: int, clip: bool) -> tuple[str, str | None]:
        """Pointer block and mask for a GMEM view whose kept axes line up with `tile_vid`'s axes."""
        gshape = self.shape(vid)
        strides = [math.prod(gshape[i + 1:]) for i in range(len(gshape))]
        items = index if index is not None else [{"slice": [None, None]}] * len(gshape)
        tshape, tpad = self.shape(tile_vid), self.padded(tile_vid)
        rank = len(tshape)
        kept = [i for i, it in enumerate(items) if isinstance(it, dict)]
        if len(kept) != rank:
            raise NotLowerable("GMEM view rank does not match the tile")
        offs, masks = [], []
        for ax, (item, size) in enumerate(zip(items, gshape, strict=True)):
            if isinstance(item, dict):
                t = kept.index(ax)
                start = item["slice"][0]
                start = "0" if start is None else self.ref(start)
                bcast = ", ".join(":" if i == t else "None" for i in range(rank))
                pos = f"({start} + tl.arange(0, {tpad[t]}))[{bcast}]"
                offs.append(f"{pos} * {strides[ax]}")
                if tshape[t] != tpad[t]:
                    masks.append(f"(tl.arange(0, {tpad[t]}) < {tshape[t]})[{bcast}]")
                if clip:
                    masks.append(f"({pos} < {size})")
            else:
                i = self.ref(item)
                offs.append(f"{i} * {strides[ax]}")
                if clip:
                    masks.append(f"({i} < {size})")
        ptr = f"p{self.params[vid]} + " + (" + ".join(offs) if offs else "0")
        return ptr, (" & ".join(masks) if masks else None)

    # ---------------------------------------------------------------- ops

    def block(self, b: Block) -> None:
        for op in b.ops:
            getattr(self, "op_" + op.kind, self.op_elementwise)(op)

    def op_program_id(self, op: Op) -> None:
        self.emit(f"v{_int(op.outputs[0])} = tl.program_id({_int(op.attrs['axis'])})")

    def op_num_programs(self, op: Op) -> None:
        g = self.k.grid[_int(op.attrs["axis"])]
        self.emit(f"v{_int(op.outputs[0])} = {_int(self.dims[g] if isinstance(g, str) else g)}")

    def op_alloc(self, op: Op) -> None:
        vid = _int(op.outputs[0])
        v = self.k.values[vid]
        init = _num(op.attrs.get("init", 0))
        self.emit(f"v{vid} = tl.full({self.padded(vid)}, {init}, {TL_DTYPE[v.dtype]})")

    def _whole(self, vid: int, index: list[Any] | None) -> None:
        if index is not None and not all(isinstance(it, dict) and it["slice"] == [None, None] for it in index):
            raise NotLowerable("views of part of an SMEM/RMEM tile")

    def op_load(self, op: Op) -> None:
        src, dst = int(op.inputs[0][1:]), _int(op.outputs[0])
        self._whole(dst, op.attrs.get("dst_index"))
        if self.k.values[src].space == "GMEM":
            ptr, mask = self.gmem_block(src, op.attrs.get("src_index"), dst, bool(op.attrs.get("clip")))
            fill = _num(op.attrs.get("fill", 0.0))
            self.emit(f"v{dst} = tl.load({ptr}" + (f", mask={mask}, other={fill})" if mask else ")"))
        else:
            self._whole(src, op.attrs.get("src_index"))
            self.emit(f"v{dst} = v{src}")

    op_async_copy = op_load

    def op_store(self, op: Op) -> None:
        src, dst = int(op.inputs[0][1:]), _int(op.outputs[0])
        self._whole(src, op.attrs.get("src_index"))
        if self.k.values[dst].space != "GMEM":
            self._whole(dst, op.attrs.get("dst_index"))
            self.emit(f"v{dst} = v{src}")
            return
        ptr, mask = self.gmem_block(dst, op.attrs.get("dst_index"), src, bool(op.attrs.get("clip")))
        self.emit(f"tl.store({ptr}, v{src}" + (f", mask={mask})" if mask else ")"))

    def op_wait(self, op: Op) -> None:
        pass

    op_barrier = op_wait

    def op_mma(self, op: Op) -> None:
        a, b, acc = (int(x[1:]) for x in op.inputs)
        if min(self.padded(a) + self.padded(b)) < 16:
            raise NotLowerable("mma tiles must be at least 16 in every dimension")
        tb = bool(op.attrs.get("transpose_b"))
        k_axis_b = 1 if tb else 0
        am = self.mask(a, (1,))
        bm = self.mask(b, (k_axis_b,))
        av = f"tl.where({am}, v{a}, 0.0)" if am else f"v{a}"
        bv = f"tl.where({bm}, v{b}, 0.0)" if bm else f"v{b}"
        if tb:
            bv = f"tl.trans({bv})"
        out = TL_DTYPE[self.k.values[acc].dtype]
        self.emit(f"v{acc} = tl.dot({av}, {bv}, v{acc}, out_dtype={out})")

    def op_reduce(self, op: Op) -> None:
        x, out = int(op.inputs[0][1:]), _int(op.outputs[0])
        axis = _int(op.attrs["axis"])
        kind = op.attrs["op"]
        is_int = self.k.values[x].dtype in ("i32", "i8")
        m = self.mask(x, (axis,))
        xv = f"tl.where({m}, v{x}, {(_INT_IDENTITY if is_int else _IDENTITY)[kind]})" if m else f"v{x}"
        keep = "True" if op.attrs.get("keepdims") else "False"
        self.emit(f"v{out} = {_REDUCE[kind]}({xv}, axis={axis}, keep_dims={keep})")

    def op_mufu(self, op: Op) -> None:
        self.emit(f"v{_int(op.outputs[0])} = {_MUFU[op.attrs['op']].format(self.ref(op.inputs[0]))}")

    def op_convert(self, op: Op) -> None:
        self.emit(f"v{_int(op.outputs[0])} = {self.ref(op.inputs[0])}.to({TL_DTYPE[op.attrs['dtype']]})")

    def op_bitcast(self, op: Op) -> None:
        self.emit(f"v{_int(op.outputs[0])} = {self.ref(op.inputs[0])}.to({TL_DTYPE[op.attrs['dtype']]}, "
                  "bitcast=True)")

    def op_cmp(self, op: Op) -> None:
        a, b = (self.ref(x) for x in op.inputs)
        self.emit(f"v{_int(op.outputs[0])} = ({a} {_CMP[op.attrs['op']]} {b})")

    def op_select(self, op: Op) -> None:
        m, a, b = (self.ref(x) for x in op.inputs)
        self.emit(f"v{_int(op.outputs[0])} = tl.where({m}, {a}, {b})")

    def op_fma(self, op: Op) -> None:
        a, b, c = (self.ref(x) for x in op.inputs)
        self.emit(f"v{_int(op.outputs[0])} = ({a} * {b} + {c})")

    def op_for(self, op: Op) -> None:
        n = op.attrs["n"]
        n = self.dims[n] if isinstance(n, str) else n
        self.emit(f"for v{_int(op.outputs[0])} in range({_int(n)}):")
        self.depth += 1
        self.emit("pass")
        self.block(op.blocks[0])
        self.depth -= 1

    def op_if(self, op: Op) -> None:
        self.emit(f"if {self.ref(op.inputs[0])}:")
        self.depth += 1
        self.emit("pass")
        self.block(op.blocks[0])
        self.depth -= 1

    def op_gather_load(self, op: Op) -> None:
        raise NotLowerable("gather_load")

    def op_elementwise(self, op: Op) -> None:
        out = _int(op.outputs[0])
        if op.kind in _BIN:
            self.emit(f"v{out} = {_BIN[op.kind].format(*(self.ref(x) for x in op.inputs))}")
        elif op.kind in _UN:
            self.emit(f"v{out} = {_UN[op.kind].format(self.ref(op.inputs[0]))}")
        else:
            raise NotLowerable(f"op {op.kind!r}")


def lower(k: Kernel, dims: dict[str, int]) -> str:
    """Triton source of `k` specialized to `dims` (every symbolic dim and grid/loop symbol bound)."""
    if not isinstance(k, Kernel):
        raise NotLowerable("multi-kernel programs")
    g = _Gen(k, {str(n): _int(v) for n, v in dims.items()})
    g.block(k.body)
    args = ", ".join(f"p{i}" for i in range(len(k.params)))
    return "import triton\nimport triton.language as tl\n\n\n@triton.jit\ndef kernel(" + args + "):\n" + \
        "\n".join(g.lines) + "\n    pass\n"


def grid(k: Kernel, dims: dict[str, int]) -> tuple[int, ...]:
    return tuple(_int(dims[d] if isinstance(d, str) else d) for d in k.grid)


def compile_lowered(k: Kernel, dims: dict[str, int]) -> Any:
    """Import the generated source from a temp file (Triton's JIT reads the function's source)."""
    src = lower(k, dims)
    d = tempfile.mkdtemp(prefix="as_lowered_")
    path = os.path.join(d, "lowered.py")
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(f"as_lowered_{os.path.basename(d)}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.kernel


def run(k: Kernel, inputs: dict[str, np.ndarray], dims: dict[str, int], device: str = "cpu"
        ) -> dict[str, np.ndarray]:
    """Run the lowered kernel. On CPU set TRITON_INTERPRET=1 before importing triton."""
    import torch

    fn = compile_lowered(k, dims)
    tensors = []
    for p in k.params:
        v = k.values[p["value"]]
        shape = tuple(dims[d] if isinstance(d, str) else d for d in v.shape)
        arr = inputs.get(p["name"])
        arr = np.zeros(shape, NP_DTYPE[v.dtype]) if arr is None else np.ascontiguousarray(arr)
        tensors.append(torch.from_numpy(arr.copy()).to(device))
    fn[grid(k, dims)](*tensors, num_warps=max(1, k.threads // 32))
    return {p["name"]: t.cpu().numpy() for p, t in zip(k.params, tensors, strict=True)}


def compile_as_launched(k: Kernel, dims: dict[str, int], arch: int = 75, max_regs: int | None = None) -> Any:
    """Compile for `arch` without a GPU, with the options `measure` launches with: Triton's default pipeline
    stages, and pointer arguments specialized as 16-byte aligned (torch allocations are). Compiling with
    other options gives a different kernel: on a T4 the online-softmax kernel ran with 64 registers, which this
    reproduces, while num_stages=1 without the alignment gave 255. `max_regs` passes a chip's register limit to
    the real allocator (Triton's maxnreg; ptxas ignores -maxrregcount here)."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    ptr = {"f16": "*fp16", "f32": "*fp32", "i32": "*i32", "i8": "*i8"}
    sig = {f"p{i}": ptr[k.values[p["value"]].dtype] for i, p in enumerate(k.params)}
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(sig))}
    opts: dict[str, Any] = {"num_warps": max(1, k.threads // 32)}
    if max_regs is not None:
        opts["maxnreg"] = max(16, _int(max_regs))
    return triton.compile(ASTSource(compile_lowered(k, dims), sig, attrs=attrs),
                          target=GPUTarget("cuda", _int(arch), 32), options=opts)


def _nvidia_tool(name: str) -> str:
    import triton

    return os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", name)


def _ptxas_report(c: Any, arch: int) -> dict[str, int]:
    import re
    import subprocess

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "k.ptx")
        with open(path, "w") as f:
            f.write(c.asm["ptx"])
        out = subprocess.run([_nvidia_tool("ptxas"), f"-arch=sm_{_int(arch)}", "-v", path, "-o", os.devnull],
                             capture_output=True, text=True, check=True).stderr
    spill = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", out)
    stack = re.search(r"(\d+) bytes stack frame", out)
    return {"regs": int(re.search(r"Used (\d+) registers", out).group(1)),
            "spill_bytes": int(spill.group(1)) + int(spill.group(2)),
            "stack_bytes": int(stack.group(1)) if stack else 0}


def ptxas_resources(k: Kernel, dims: dict[str, int], arch: int = 75, max_regs: int | None = None
                    ) -> dict[str, int]:
    """Registers and spill bytes per thread of the lowered kernel, from ptxas (no GPU needed)."""
    r = _ptxas_report(compile_as_launched(k, dims, arch, max_regs), arch)
    return {"regs": r["regs"], "spill_bytes": r["spill_bytes"]}


_COUNTERS: dict[tuple, dict[str, Any]] = {}


def counters(k: Kernel, dims: dict[str, int], arch: int = 75, max_regs: int | None = None) -> dict[str, Any]:
    """Cached by (IR hash, dims, arch, max_regs): the compile and the SASS analysis are deterministic."""
    key = (k.sha256(), tuple(sorted((str(n), _int(v)) for n, v in dims.items())), _int(arch), max_regs)
    if key not in _COUNTERS:
        _COUNTERS[key] = _counters(k, dims, arch, max_regs)
    return dict(_COUNTERS[key])


def _counters(k: Kernel, dims: dict[str, int], arch: int = 75, max_regs: int | None = None) -> dict[str, Any]:
    """Whole-launch dynamic counts of the compiled kernel, from its SASS (backends/triton/sass.py): instructions
    by opcode, shared-memory wavefronts with bank conflicts, and spill (local memory) bytes. No GPU needed.
    On a T4 these match Nsight Compute within 11% (wavefronts) and exactly (instructions, spill bytes) for all
    seven W3 kernels (analysis/results/ncu_t4_w3_run5.json)."""
    import re

    from backends.triton.sass import analyze, per_launch, sass_of

    c = compile_as_launched(k, dims, arch, max_regs)
    sass = sass_of(c)
    trips = [int(n) for n in re.findall(r"in range\((\d+)\):", lower(k, dims)) if int(n) > 1]  # 1-trip loops vanish
    warps = max(1, k.threads // 32)
    res = _ptxas_report(c, arch)
    return per_launch(analyze(sass, trips, warps), math.prod(grid(k, dims))) | {
        "warps_per_cta": warps, "threads_per_cta": 32 * warps, "arch": _int(arch), "regs": res["regs"],
        "stack_bytes": res["stack_bytes"], "smem_bytes": c.metadata.shared}


def _time_rounds(runners: dict[str, Any], results: dict[str, Any], rounds: int) -> None:
    """Time every kernel `rounds` times, in a different shuffled order each round, with the SM clock sampled
    per timing. One timing per kernel proved unreliable on a free T4 (a kernel moved from 9.9 to 15.1 ms
    between runs with a steady clock), so each kernel gets its median, its spread and the clock of each round."""
    import random
    import statistics

    import triton

    from .gpuclock import sampled, steady

    rng = random.Random(0)
    times: dict[str, list[float]] = {n: [] for n in runners}
    clocks: dict[str, list[Any]] = {n: [] for n in runners}
    for _ in range(rounds):
        order = list(runners)
        rng.shuffle(order)
        for name in order:
            clock: dict[str, Any] = {}
            with sampled(clock):
                times[name].append(float(triton.testing.do_bench(runners[name], warmup=25, rep=100)))
            clocks[name].append(clock)
    for name in runners:
        ts = times[name]
        mhz = [c["sm_mhz"]["mean"] for c in clocks[name] if c.get("sm_mhz")]
        results[name].update(ms=statistics.median(ts), ms_all=ts, spread=max(ts) / min(ts),
                             sm_mhz_mean=mhz or None, clock_steady=[steady(c) for c in clocks[name]],
                             mcycles_median=(statistics.median(t * m / 1e3 for t, m in zip(ts, mhz, strict=True))
                                             if len(mhz) == len(ts) else None))


def measure(kernels: dict[str, Kernel], task: Any, shape: dict[str, int], device: str = "cuda",
            time_it: bool = True, rounds: int = 3) -> dict[str, Any]:
    """Lower, run, check (task tolerance, float64 reference) and time each kernel on one shape: `rounds`
    timings in shuffled order, reported as median, spread and cycles at the measured clock.
    `device="cpu", time_it=False` checks the whole path under TRITON_INTERPRET=1 without a GPU."""
    import torch
    import triton

    from aliensilicon.tasks import check

    x = task.make_inputs("D1", 0, shape)
    ref = task.expected(x)
    dims = task.dims(shape) | shape
    out: dict[str, Any] = {"task": task.id, "shape": shape, "triton": triton.__version__, "torch": torch.__version__,
                           "results": {}}
    if device == "cuda":
        from .gpuclock import warm_up

        out["device"] = torch.cuda.get_device_name()
        out["capability"] = list(torch.cuda.get_device_capability())
        if time_it:
            out["warm_up"] = warm_up()
    runners: dict[str, Any] = {}
    for name, k in kernels.items():
        try:
            fn = compile_lowered(k, dims)
            tensors = []
            for p in k.params:
                v = k.values[p["value"]]
                shp = tuple(dims[d] if isinstance(d, str) else d for d in v.shape)
                arr = x.get(p["name"], np.zeros(shp, NP_DTYPE[v.dtype]))
                tensors.append(torch.from_numpy(np.ascontiguousarray(arr).copy()).to(device))
            g, warps = grid(k, dims), max(1, k.threads // 32)

            def go(fn=fn, tensors=tensors, g=g, warps=warps):
                return fn[g](*tensors, num_warps=warps)

            launched = go()
            if device == "cuda":
                torch.cuda.synchronize()
            res = {p["name"]: t.cpu().numpy() for p, t in zip(k.params, tensors, strict=True)}
            out["results"][name] = {"correct": bool(all(check(res[n], ref[n]) for n in task.outputs)),
                                    # what the GPU actually ran: these can differ from an offline compile
                                    # (Triton version, argument specialization); a T4 run showed 64 vs 255
                                    "launched": {"regs": getattr(launched, "n_regs", None),
                                                 "spills": getattr(launched, "n_spills", None)}}
            runners[name] = go
        except Exception as e:  # noqa: BLE001 - one kernel failing to lower or run is a result, not a crash
            out["results"][name] = {"error": f"{type(e).__name__}: {e}"[:300]}
    if time_it and runners:
        _time_rounds(runners, out["results"], rounds)
    return out
