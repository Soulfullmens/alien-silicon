"""Cost model v1: analytical (§11.1). v2 (compiler in the loop, for real GPUs) is in aliensilicon/cost/v2.py.

    t_unit[u] = work_u / throughput_u            u ∈ MMA, FMA_F32, FMA_F16, MUFU, INT, IMUL, REDUCE
    t_mem[m]  = bytes_m / bandwidth_m            m ∈ GMEM, L2, SMEM_R, SMEM_W, TMEM
    T_overlap = max(terms)        T_serial = sum(terms)
    T         = T_overlap + (1 - overlap) * (T_serial - T_overlap) + launch overhead + one GMEM latency

`cycles` is the whole time, what a stopwatch on real hardware sees (used for calibration).
`kernel_cycles` leaves out the first launch's fixed cost, which every kernel pays and no kernel can
avoid; every extra launch of a @program stays in. Scores (frac_lb, frac_opt) use `kernel_cycles`.

How work is counted (all from the IR plus the bound dims, no data):
- Scalar integer ops (index math, `program_id`, loop counters, `cmp` on them) are evaluated exactly, so
  slice sizes and per-CTA differences are exact. A scalar that depends on loaded data is "unknown": an
  `if_` on it is counted as taken (worst case), and a slice with an unknown bound falls back to the
  shape of the other side of the copy.
- A tile op is split evenly over the CTA's threads and issued in whole warps:
  lane-ops = ceil(numel / threads) * (threads rounded up to the warp size). Scalars cost one warp-wide op.
- `mma` costs 2*m*n*k flops after padding to the chip's best MMA shape. Dtypes the chip's MMA does not
  take run on the FMA pipe instead (m*n*k f32 lane-ops) and are flagged `mma_fallback`.
- GMEM traffic is counted in 32-byte sectors per contiguous row. Everything goes through L2; DRAM sees
  the unique bytes when the launch's footprint fits in L2, otherwise all of it.
- SMEM/TMEM operands of any op are charged as reads at that level; `load`/`store` charge both ends.
- CTA i runs on SM i mod num_sm; per-SM terms are summed over its CTAs, and the slowest SM sets T.
- overlap = min(1, overlap_base + overlap_per_occupancy * resident_warps / max_warps), both chip
  parameters (`cost_v1`) to be fitted in calibration (Week 10).

What v1 ignores on purpose (v2 adds it): bank conflicts, latency chains, async pipelining, barriers.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import cache
from typing import Any

import numpy as np

from aliensilicon.interp import _CMP, _ELEMENTWISE, NP_DTYPE
from aliensilicon.ir import Block, Kernel, Op, Program

MODEL = "v1-analytical"
SECTOR = 32  # bytes per GMEM transaction
WIDTH = {"f16": 2, "f32": 4, "i32": 4, "i8": 1, "bool": 1}
UNITS = ("MMA", "FMA_F32", "FMA_F16", "MUFU", "INT", "IMUL", "REDUCE")
MEMS = ("GMEM", "L2", "SMEM_R", "SMEM_W", "TMEM")


class CostError(ValueError):
    """The kernel cannot run on this chip at all (does not fit, or uses a feature the chip lacks)."""


def estimate(ir: Kernel | Program, chip: dict[str, Any], dims: dict[str, int],
             compiled: dict[str, int] | None = None) -> dict[str, Any]:
    """Cycles and a breakdown for one run of `ir` on `chip` with symbolic dims bound by `dims`.

    `compiled` = {"regs", "spill_bytes"} per thread from the real compiler (ptxas -v on the kernel's lowering,
    backends/triton.ptxas_resources) replaces the modeled register use and spills. On a real T4 the measured
    GEMM ranking follows ptxas spill bytes with Spearman 0.96, and no static model predicts the compiler's
    register allocation that well.
    """
    if isinstance(ir, Kernel):
        return _launch(ir, chip, dims, compiled)
    kernels = {k.name: k for k in ir.kernels}
    parts = [_launch(kernels[launch["kernel"]], chip, dims) for launch in ir.launches]
    total = sum(p["cycles"] for p in parts)
    return {"model": MODEL, "chip": chip["name"], "cycles": total, "kernel_cycles": total - parts[0]["fixed_clk"],
            "time_us": _us(total, chip),
            "bottleneck": max(parts, key=lambda p: p["cycles"])["bottleneck"], "launches": parts}


def _us(cycles: float, chip: dict[str, Any]) -> float:
    return cycles / (chip["clock_ghz"] * 1e3)


def _concrete(shape: tuple[Any, ...], dims: dict[str, int]) -> tuple[int, ...]:
    try:
        return tuple(dims[d] if isinstance(d, str) else d for d in shape)
    except KeyError as e:
        raise CostError(f"symbolic dim {e.args[0]!r} is not bound") from None


# ------------------------------------------------------------------ static resources

def _walk(b: Block) -> list[Op]:
    out = []
    for op in b.ops:
        out.append(op)
        for blk in op.blocks:
            out.extend(_walk(blk))
    return out


def _refs(op: Op) -> list[int]:
    """Every value id an op reads: inputs plus scalar refs inside index attrs."""
    found: list[int] = []

    def scan(x: Any) -> None:
        if isinstance(x, str) and x.startswith("%"):
            found.append(int(x[1:]))
        elif isinstance(x, dict):
            for v in x.values():
                scan(v)
        elif isinstance(x, list):
            for v in x:
                scan(v)

    scan(op.inputs)
    scan({k: v for k, v in op.attrs.items() if k.endswith("index")})
    if op.kind == "mma":
        found.append(op.outputs[0])  # accumulates in place: reads the old acc
    return found


def _regs_of(k: Kernel, vid: int, dims: dict[str, int], lanes: int) -> int:
    v = k.values[vid]
    if v.space != "RMEM":
        return 0
    numel = math.prod(_concrete(v.shape, dims))
    return max(1, math.ceil(math.ceil(numel / k.threads) * WIDTH[v.dtype] / 4))


def register_pressure(k: Kernel, dims: dict[str, int], lanes: int) -> int:
    """Peak live registers per thread, from SSA live ranges (§11.3). Loops extend the range of any value
    defined outside the loop and used inside it to the end of the loop."""
    pos: dict[int, int] = {}  # value -> def position
    last: dict[int, int] = {}
    counter = 0

    def visit(b: Block, loops: list[tuple[int, int]]) -> None:
        nonlocal counter
        for op in b.ops:
            here = counter
            counter += 1
            for vid in _refs(op):
                end = here
                for start, stop in loops:  # used in a loop but defined before it: live for the whole loop
                    if pos.get(vid, -1) < start:
                        end = max(end, stop)
                last[vid] = max(last.get(vid, -1), end)
            for vid in op.outputs:
                pos.setdefault(vid, here)
            for blk in op.blocks:
                start = counter
                size = len(_walk(blk))
                visit(blk, [*loops, (start, start + size - 1)] if op.kind == "for" else loops)

    visit(k.body, [])
    events: dict[int, int] = defaultdict(int)
    for vid, p in pos.items():
        r = _regs_of(k, vid, dims, lanes)
        if r:
            events[p] += r
            events[max(p, last.get(vid, p)) + 1] -= r
    live = peak = 0
    for p in sorted(events):
        live += events[p]
        peak = max(peak, live)
    return peak


def check_fits(k: Kernel, chip: dict[str, Any], dims: dict[str, int]) -> dict[str, int]:
    """Raise CostError unless the kernel can launch on the chip; returns its SMEM/TMEM bytes per CTA.

    A kernel that uses `mma` also needs SMEM to re-layout each 2-D register tile it stores to GMEM
    (tensor-core fragments are not in a coalesced order). Real compilers reuse the staging buffers for
    it, so SMEM = max(allocations, largest such store). Checked against Triton 3.9 for sm_80 on all 27
    GEMM tilings (tests/test_triton_backend.py).
    """
    smem = tmem = epilogue = 0
    ops = _walk(k.body)
    has_mma = any(op.kind == "mma" for op in ops)
    for op in ops:
        for vid in op.outputs:
            v = k.values[vid]
            if v.dtype not in chip["dtypes"] and v.dtype != "bool":
                raise CostError(f"{k.name}: dtype {v.dtype} is not supported by chip {chip['name']}")
        if op.kind == "alloc":
            v = k.values[op.outputs[0]]
            size = math.prod(_concrete(v.shape, dims)) * WIDTH[v.dtype]
            smem += size if v.space == "SMEM" else 0
            tmem += size if v.space == "TMEM" else 0
        elif op.kind == "store" and has_mma:
            src = k.values[int(op.inputs[0][1:])]
            if src.space == "RMEM" and len(src.shape) == 2:
                epilogue = max(epilogue, math.prod(_concrete(src.shape, dims)) * WIDTH[src.dtype])
        elif op.kind == "mufu" and op.attrs["op"] not in chip["mufu"]["ops"]:
            raise CostError(f"{k.name}: mufu {op.attrs['op']} is not supported by chip {chip['name']}")
        elif op.kind in ("async_copy", "wait") and not chip["async_copy"]:
            raise CostError(f"{k.name}: chip {chip['name']} has no async copy")
    smem = max(smem, epilogue)
    if k.threads > chip["max_threads_per_cta"]:
        raise CostError(f"{k.name}: {k.threads} threads > max_threads_per_cta {chip['max_threads_per_cta']}")
    if smem > chip["smem_per_cta_max_bytes"]:
        raise CostError(f"{k.name}: {smem} B of SMEM > smem_per_cta_max_bytes {chip['smem_per_cta_max_bytes']}")
    if tmem > chip["tmem_bytes_per_sm"]:
        raise CostError(f"{k.name}: {tmem} B of TMEM > tmem_bytes_per_sm {chip['tmem_bytes_per_sm']}")
    return {"smem": smem, "tmem": tmem}


def occupancy(chip: dict[str, Any], threads: int, regs: int, smem: int, tmem: int) -> dict[str, Any]:
    """Resident CTAs per SM: the tightest of the register, SMEM, TMEM, thread and CTA limits."""
    ws = chip["warp_size"]
    lanes = math.ceil(threads / ws) * ws
    regs = min(regs, chip["max_regs_per_thread"])
    limits = {
        "ctas": chip["max_ctas_per_sm"],
        "threads": chip["max_threads_per_sm"] // lanes,
        "regs": chip["regs_per_sm"] // max(1, regs * lanes),
        "smem": chip["smem_per_sm_bytes"] // smem if smem else chip["max_ctas_per_sm"],
        "tmem": chip["tmem_bytes_per_sm"] // tmem if tmem else chip["max_ctas_per_sm"],
    }
    limit = min(limits, key=limits.get)
    return {"ctas_per_sm": limits[limit], "limited_by": limit, "limits": limits}


# ------------------------------------------------------------------ per-CTA counting

_SCALAR_KINDS = frozenset({"iadd", "isub", "imul", "and", "or", "xor", "shl", "shr", "cmp", "select", "convert"})


class _CTA:
    def __init__(self, k: Kernel, chip: dict[str, Any], dims: dict[str, int], pid: tuple[int, ...],
                 grid: tuple[int, ...], footprint: dict[int, dict[str, np.ndarray]], flags: set[str]):
        self.k, self.chip, self.dims, self.pid, self.grid = k, chip, dims, pid, grid
        self.ws = chip["warp_size"]
        self.lanes = math.ceil(k.threads / self.ws) * self.ws
        self.scalars: dict[int, Any] = {}
        self.work: Counter[str] = Counter()
        self.footprint, self.flags = footprint, flags

    def shape(self, vid: int) -> tuple[int, ...]:
        return _concrete(self.k.values[vid].shape, self.dims)

    def numel(self, vid: int) -> int:
        return math.prod(self.shape(vid))

    def lane_ops(self, numel: int) -> int:
        return math.ceil(numel / self.k.threads) * self.lanes

    def val(self, x: Any) -> Any:
        if isinstance(x, str):
            return self.scalars.get(int(x[1:]))
        return x

    def fma_unit(self, dtype: str) -> str:
        return "FMA_F16" if dtype == "f16" else "FMA_F32"

    def operand_reads(self, op: Op) -> None:
        for x in op.inputs:
            if isinstance(x, str):
                vid = int(x[1:])
                space = self.k.values[vid].space
                if space in ("SMEM", "TMEM"):
                    n = self.numel(vid) * WIDTH[self.k.values[vid].dtype]
                    self.work["SMEM_R" if space == "SMEM" else "TMEM"] += n

    def block(self, b: Block) -> None:
        for op in b.ops:
            getattr(self, "op_" + op.kind, self.op_elementwise)(op)

    # -------------------------------------------------------------- ops

    def op_alloc(self, op: Op) -> None:
        if "init" in op.attrs:
            vid = op.outputs[0]
            v = self.k.values[vid]
            if v.space == "RMEM":
                self.work[self.fma_unit(v.dtype)] += self.lane_ops(self.numel(vid))
            else:
                self.work["SMEM_W" if v.space == "SMEM" else "TMEM"] += self.numel(vid) * WIDTH[v.dtype]

    def region(self, vid: int, idx: list[Any] | None) -> tuple[tuple[Any, ...], tuple[int, ...]] | None:
        """(NumPy index, region shape) of a tile region, or None when a bound depends on data."""
        shape = self.shape(vid)
        if idx is None:
            return (), shape
        out, sub = [], []
        for item, size in zip(idx, shape, strict=True):
            if isinstance(item, dict):
                start, stop = item["slice"]
                s = 0 if start is None else self.val(start)
                e = size if stop is None else self.val(stop)
                if s is None or e is None:
                    return None
                s, e = max(0, min(s, size)), max(0, min(e, size))
                out.append(slice(s, e))
                sub.append(max(0, e - s))
            else:
                i = self.val(item)
                if i is None:
                    return None
                out.append(min(max(i, 0), size - 1))
        return tuple(out), tuple(sub)

    def gmem(self, vid: int, reg: tuple[tuple[Any, ...], tuple[int, ...]] | None, numel: int,
             write: bool) -> None:
        width = WIDTH[self.k.values[vid].dtype]
        if reg is None:  # data-dependent region: cannot dedupe, count every byte as DRAM traffic
            self.work["L2"] += numel * width
            self.work["GMEM_UNTRACKED"] += numel * width
            return
        np_idx, sub = reg
        row = sub[-1] if sub else 1
        rows = math.prod(sub[:-1])
        self.work["L2"] += rows * math.ceil(row * width / SECTOR) * SECTOR
        self.footprint[vid]["w" if write else "r"][np_idx] = True

    def _move(self, op: Op) -> None:
        s_vid, d_vid = int(op.inputs[0][1:]), op.outputs[0]
        s_reg = self.region(s_vid, op.attrs.get("src_index"))
        d_reg = self.region(d_vid, op.attrs.get("dst_index"))
        known = s_reg or d_reg
        n = math.prod(known[1]) if known else min(self.numel(s_vid), self.numel(d_vid))
        width = WIDTH[self.k.values[s_vid].dtype]
        s_space, d_space = self.k.values[s_vid].space, self.k.values[d_vid].space
        for vid, space, reg, write in ((s_vid, s_space, s_reg, False), (d_vid, d_space, d_reg, True)):
            # A clipped GMEM side moves only its in-range part (region() clamps to the edge); the other side
            # is still written/read in full.
            side_n = math.prod(reg[1]) if reg and op.attrs.get("clip") else n
            if space == "GMEM":
                self.gmem(vid, reg, side_n, write)
            elif space == "SMEM":
                self.work["SMEM_W" if write else "SMEM_R"] += self._full(vid, reg, n) * width
            elif space == "TMEM":
                self.work["TMEM"] += self._full(vid, reg, n) * width
        if s_space == d_space == "RMEM":
            self.work["FMA_F32"] += self.lane_ops(n)

    op_load = op_store = op_async_copy = _move

    def _full(self, vid: int, reg: Any, n: int) -> int:
        return math.prod(reg[1]) if reg else n

    def op_gather_load(self, op: Op) -> None:
        dst = op.outputs[0]
        shape = self.shape(dst)
        width = WIDTH[self.k.values[dst].dtype]
        row_bytes = math.prod(shape[1:]) * width
        moved = shape[0] * math.ceil(row_bytes / SECTOR) * SECTOR  # each gathered row starts a new sector
        self.work["L2"] += moved
        self.work["GMEM_UNTRACKED"] += moved
        space = self.k.values[dst].space
        if space in ("SMEM", "TMEM"):
            self.work["SMEM_W" if space == "SMEM" else "TMEM"] += math.prod(shape) * width
        self.flags.add("uncoalesced_gather")

    def op_mma(self, op: Op) -> None:
        a, b, acc = (int(x[1:]) for x in op.inputs)
        self.operand_reads(op)
        m, kk = self.shape(a)
        n = self.shape(acc)[1]
        mma = self.chip["mma"]
        ok = (self.k.values[a].dtype in mma["in_dtypes"] and self.k.values[b].dtype in mma["in_dtypes"]
              and self.k.values[acc].dtype in mma["acc_dtypes"])
        if not ok:
            self.flags.add("mma_fallback")
            self.work["FMA_F32"] += self.lane_ops(m * n * kk)
            return
        self.work["MMA"] += min(2 * _up(m, sm) * _up(n, sn) * _up(kk, sk) for sm, sn, sk in mma["shapes"])

    def op_mufu(self, op: Op) -> None:
        self.operand_reads(op)
        self.work["MUFU"] += self.lane_ops(self.numel(op.outputs[0]))

    def op_reduce(self, op: Op) -> None:
        self.operand_reads(op)
        x = int(op.inputs[0][1:])
        dtype = self.k.values[x].dtype
        self.work[self.fma_unit(dtype)] += self.lane_ops(self.numel(x))
        if op.attrs["scope"] == "thread":
            return
        shuffles, cross_warp = reduce_structure(self.shape(x), op.attrs["axis"], self.k.threads, self.ws)
        red = self.chip["reduce"]
        self.work["REDUCE_SHFL"] += shuffles * red["warp_shuffle_clk"]  # SM shuffle throughput
        if cross_warp:
            self.work["REDUCE_X"] += red["cta_exchange_clk"]  # one SMEM round trip + barrier: latency

    def op_program_id(self, op: Op) -> None:
        self.scalars[op.outputs[0]] = self.pid[op.attrs["axis"]]

    def op_num_programs(self, op: Op) -> None:
        self.scalars[op.outputs[0]] = self.grid[op.attrs["axis"]]

    def op_for(self, op: Op) -> None:
        n = op.attrs["n"]
        n = self.dims[n] if isinstance(n, str) else n
        for i in range(n):
            self.scalars[op.outputs[0]] = i
            self.work["INT"] += self.lanes  # loop counter and branch
            self.work["ITERS"] += 1
            self.block(op.blocks[0])

    def op_if(self, op: Op) -> None:
        cond = self.val(op.inputs[0])
        if cond is None:
            self.flags.add("data_dependent_branch")
        if cond is None or cond:
            self.block(op.blocks[0])

    def op_barrier(self, op: Op) -> None:
        self.work["BARRIERS"] += 1

    def op_wait(self, op: Op) -> None:
        pass

    def op_elementwise(self, op: Op) -> None:
        self.operand_reads(op)
        out = op.outputs[0]
        v = self.k.values[out]
        if v.shape == () and op.kind in _SCALAR_KINDS:
            self.scalar(op)
        tiles = [self.k.values[int(x[1:])].dtype for x in op.inputs if isinstance(x, str)]
        in_dtype = tiles[-1] if tiles else v.dtype
        if op.unit in ("INT", "IMUL"):
            unit = op.unit
        else:
            unit = self.fma_unit(v.dtype if v.dtype in ("f16", "f32") else in_dtype)
        self.work[unit] += self.lane_ops(self.numel(out))

    def scalar(self, op: Op) -> None:
        """Evaluate a scalar integer op with the interpreter's own functions, so the sizes the cost
        model sees are exactly the sizes the interpreter moves (wraparound, shift clamping, i8)."""
        out = op.outputs[0]
        xs = [self.val(x) for x in op.inputs]
        if any(x is None for x in xs):
            return
        tiles = [self.k.values[int(x[1:])].dtype for x in op.inputs if isinstance(x, str)]
        if not tiles or any(t not in ("i32", "i8", "bool") for t in tiles):
            return  # float scalars depend on data in every task; leave them unknown
        dt = NP_DTYPE[next((t for t in tiles if t != "bool"), "bool")]
        with np.errstate(all="ignore"):
            if op.kind == "cmp":
                a, b = (np.asarray(x, dtype=dt) for x in xs)
                r = _CMP[op.attrs["op"]](a, b)
            elif op.kind == "select":
                r = np.where(xs[0], np.asarray(xs[1], dt), np.asarray(xs[2], dt))
            elif op.kind == "convert":
                r = np.asarray(xs[0], dtype=dt).astype(NP_DTYPE[op.attrs["dtype"]])
            else:
                r = _ELEMENTWISE[op.kind](*(np.asarray(x, dtype=dt) for x in xs))
        r = np.asarray(r).astype(NP_DTYPE[self.k.values[out].dtype])
        self.scalars[out] = bool(r) if r.dtype == np.bool_ else int(r)


@cache
def reduce_structure(shape: tuple[int, ...], axis: int, threads: int, ws: int) -> tuple[int, bool]:
    """(warp shuffle instructions per CTA, needs a cross-warp exchange) for one reduce, under the §8.2b
    mapping (element i lives in thread i mod threads). Matches what Triton emits for the W2 family: each
    warp shuffles every group it holds a part of, log2(lanes of the group in that warp) times within the
    warp plus log2(warps the group spans) times after one SMEM exchange shared by all groups
    (tests/test_triton_backend.py)."""
    n = math.prod(shape)
    owner = (np.arange(n, dtype=np.int64) % threads).reshape(shape)
    groups = np.moveaxis(owner, axis, -1).reshape(-1, shape[axis])
    warp = groups // ws
    lanes = max(len(np.unique(g[w == u])) for g, w in ((groups[i], warp[i]) for i in range(min(len(groups), 64)))
                for u in np.unique(w))
    spans = max(len(np.unique(w)) for w in warp[:64])
    rounds = math.ceil(math.log2(lanes)) + math.ceil(math.log2(spans))
    partials = sum(len(np.unique(w)) for w in warp)  # (group, warp) pairs = per-warp partial results, summed
    return partials * rounds, spans > 1


def _up(x: int, m: int) -> int:
    return -(-x // m) * m


# ------------------------------------------------------------------ one launch

def _launch(k: Kernel, chip: dict[str, Any], dims: dict[str, int],
            compiled: dict[str, int] | None = None) -> dict[str, Any]:
    fits = check_fits(k, chip, dims)
    ws = chip["warp_size"]
    lanes = math.ceil(k.threads / ws) * ws
    regs = compiled["regs"] if compiled else register_pressure(k, dims, lanes)
    # Like a real compiler, cap registers so at least one CTA fits; the rest spill.
    reg_cap = min(chip["max_regs_per_thread"], chip["regs_per_sm"] // lanes)
    occ = occupancy(chip, k.threads, min(regs, reg_cap), fits["smem"], fits["tmem"])
    grid = _concrete(k.grid, dims)
    pids = [tuple(int(i) for i in p) for p in np.ndindex(*grid)] if grid else [()]
    footprint = {p["value"]: {"r": np.zeros(_concrete(k.values[p["value"]].shape, dims), bool),
                              "w": np.zeros(_concrete(k.values[p["value"]].shape, dims), bool)}
                 for p in k.params}
    flags: set[str] = set()
    n_sm = chip["num_sm"]
    per_sm: list[Counter[str]] = [Counter() for _ in range(min(n_sm, len(pids)))]
    total: Counter[str] = Counter()
    for i, pid in enumerate(pids):
        cta = _CTA(k, chip, dims, pid, grid, footprint, flags)
        cta.block(k.body)
        per_sm[i % n_sm].update(cta.work)
        total.update(cta.work)

    spill = max(0, regs - reg_cap)
    if compiled and compiled["spill_bytes"]:
        # spill code runs on every loop iteration: static spill bytes per thread x lanes x iterations
        spill_bytes = compiled["spill_bytes"] * lanes * (total["ITERS"] + len(pids))
        spill = max(spill, 1)
    else:
        spill_bytes = spill * 4 * lanes * 2 * len(pids)  # modeled: spilled once and reloaded once per CTA
    if spill:
        flags.add("register_spill")
    unique = sum(int(m.sum()) * WIDTH[k.values[vid].dtype] for vid, fp in footprint.items() for m in fp.values())
    l2_bytes = total["L2"] + (spill_bytes if chip["spill_path"] == "l2" else 0)
    dram = (unique if unique <= chip["l2_bytes"] else total["L2"]) + total["GMEM_UNTRACKED"]
    dram += spill_bytes if chip["spill_path"] == "gmem" else 0

    rate = {
        "MMA": chip["mma"]["ops_per_clk_per_sm"], "FMA_F32": chip["fma"]["f32_ops_per_clk_per_sm"],
        "FMA_F16": chip["fma"]["f16_ops_per_clk_per_sm"], "MUFU": chip["mufu"]["ops_per_clk_per_sm"],
        "INT": chip["int"]["ops_per_clk_per_sm"], "IMUL": chip["int"]["imul_ops_per_clk_per_sm"],
        "SMEM_R": chip["smem_read_bw_bytes_per_clk_per_sm"], "SMEM_W": chip["smem_write_bw_bytes_per_clk_per_sm"],
        "TMEM": chip["tmem_bw_bytes_per_clk_per_sm"] or 1.0,
    }
    resident = max(1, min(occ["ctas_per_sm"], math.ceil(len(pids) / n_sm)))
    chip_wide = {"GMEM": dram / chip["gmem_bw_bytes_per_clk"], "L2": l2_bytes / chip["l2_bw_bytes_per_clk"]}
    worst: dict[str, float] = {}
    worst_t = -1.0
    max_warps = chip["max_threads_per_sm"] // ws
    overlap = min(1.0, chip["cost_v1"]["overlap_base"]
                           + chip["cost_v1"]["overlap_per_occupancy"] * resident * lanes / ws / max_warps)
    for w in per_sm:
        terms = {u: w[u] / rate[u] for u in (*UNITS[:-1], "SMEM_R", "SMEM_W", "TMEM")}
        terms["REDUCE"] = w["REDUCE_SHFL"] + w["REDUCE_X"] / resident  # exchanges' latency overlaps across CTAs
        terms.update(chip_wide)
        t = _combine(terms, overlap)
        if t > worst_t:
            worst, worst_t = terms, t
    fixed = chip["launch_overhead_clk"] + (chip["gmem_latency_clk"] if l2_bytes else 0)
    cycles = worst_t + fixed
    return {
        "model": MODEL, "chip": chip["name"], "kernel": k.name, "cycles": cycles, "kernel_cycles": worst_t,
        "time_us": _us(cycles, chip),
        "bottleneck": max(worst, key=worst.get), "terms_clk": worst, "overlap_factor": overlap,
        "fixed_clk": fixed, "ctas": len(pids),
        "work": {u: total[u] for u in UNITS if total[u]} | ({"REDUCE": total["REDUCE_SHFL"] + total["REDUCE_X"]}
                                                           if total["REDUCE_SHFL"] + total["REDUCE_X"] else {}),
        "bytes": {"GMEM": dram, "L2": l2_bytes, "SMEM_R": total["SMEM_R"], "SMEM_W": total["SMEM_W"],
                  "TMEM": total["TMEM"]},
        "resources": {"regs_per_thread": regs, "spill_regs": spill, "smem_bytes_per_cta": fits["smem"],
                      "tmem_bytes_per_cta": fits["tmem"], "barriers_per_cta": total["BARRIERS"] / len(pids)},
        "occupancy": {**occ, "resident_ctas": resident},
        "flags": sorted(flags),
    }


def _combine(terms: dict[str, float], overlap: float) -> float:
    t_overlap = max(terms.values())
    t_serial = sum(terms.values())
    return t_overlap + (1.0 - overlap) * (t_serial - t_overlap)
