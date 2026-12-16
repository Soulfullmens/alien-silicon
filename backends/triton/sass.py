"""Static SASS analysis: dynamic instruction counts, shared-memory wavefronts (with bank conflicts) and spill
bytes of a compiled kernel, without a GPU.

Every instruction is executed once in address order per warp by a small integer emulator that tracks the
values each lane holds (thread id, constants, shifts, masks, adds). That is enough to recover the
shared-memory addresses Triton computes, because they depend only on the thread id. Each instruction is then
weighted by the trip count of the loops around it. Loops are the backward branches in the SASS, matched in
address order to the kernel's loops in source order (`trips`), which holds for Triton's lowering of our IR:
it does not reorder or fuse loops.

Bank conflicts follow the documented shared-memory rule: 32 banks of 4 bytes; a 64-bit access is served in
two half-warp phases and a 128-bit access in four quarter-warp phases, and each phase costs as many
wavefronts as the most-used bank has distinct words (equal words broadcast). Values the emulator cannot know
(pointers from kernel arguments, CTA ids, loaded data) are None; an access with an unknown address counts as
conflict-free and is reported in `unknown_smem`.
"""
import os
import re
import subprocess
import tempfile
from collections import Counter
from typing import Any

M32 = 0xFFFFFFFF
INS = re.compile(r"/\*([0-9a-f]{4,})\*/\s+((?:@!?U?P[0-9T]\s+)?)([A-Z0-9_]+(?:\.[A-Z0-9_]+)*)\s*([^;]*);")
MEM = re.compile(r"\[(?:(R\d+|RZ)(?:\.64)?)?(?:\s*\+?\s*(UR\d+|URZ))?(?:\s*\+?\s*(-?0x[0-9a-f]+))?\]")
WIDTH = {"128": 16, "64": 8}


def sass_of(compiled: Any) -> str:
    """SASS of a kernel compiled by triton.compile, disassembled with the cuobjdump Triton ships."""
    import triton

    tool = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "cuobjdump")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "k.cubin")
        with open(path, "wb") as f:
            f.write(compiled.asm["cubin"])
        return subprocess.run([tool, "-sass", path], capture_output=True, text=True, check=True).stdout


def per_launch(a: dict[str, Any], ctas: int) -> dict[str, Any]:
    """Scale analyze()'s per-CTA counts to a whole launch of `ctas` CTAs."""
    out = {k: a[k] * ctas for k in ("smem_wavefronts", "smem_ideal", "local_bytes", "unknown_smem", "inst_total")}
    return out | {"inst": {op: n * ctas for op, n in a["inst"].items()}, "ctas": ctas}


def parse(sass: str) -> list[tuple[int, str, str, list[str]]]:
    """(address, opcode, predicate, operands) for every instruction, in address order."""
    out = []
    for m in INS.finditer(sass):
        ops = [o.strip() for o in re.split(r",(?![^\[]*\])", m.group(4)) if o.strip()]
        out.append((int(m.group(1), 16), m.group(3), m.group(2).strip(), ops))
    return out


def loops(code: list[tuple[int, str, str, list[str]]]) -> list[tuple[int, int]]:
    """(start, end) address of every loop: a branch back to an earlier address (not a branch to itself)."""
    out = []
    for addr, op, _, ops in code:
        if op == "BRA" and ops:
            target = int(ops[-1].split()[-1], 16)
            if target < addr:
                out.append((target, addr))
    return sorted(out)


def _width(op: str) -> int:
    return next((WIDTH[p] for p in op.split(".") if p in WIDTH), 4)


class _Lane:
    """Integer state of one thread: general registers, uniform registers, and its local (spill) memory."""

    def __init__(self, tid: int):
        self.tid, self.r, self.ur, self.local = tid, {}, {}, {}

    def get(self, x: str) -> int | None:
        x = x.strip()
        neg = x.startswith("-")
        x = x.lstrip("-~!").split(".")[0] if not x.startswith(("0x", "-0x")) else x.lstrip("-")
        if x in ("RZ", "URZ", "SRZ"):
            v = 0
        elif x.startswith("UR"):
            v = self.ur.get(x)
        elif x.startswith("R"):
            v = self.r.get(x)
        elif x.startswith("0x"):
            v = int(x, 16) & M32
        elif re.fullmatch(r"\d+", x):
            v = int(x)
        else:
            return None  # constant bank c[..][..], predicates, floats
        if v is None:
            return None
        return (-v) & M32 if neg else v

    def put(self, d: str, v: int | None) -> None:
        d = d.split(".")[0]
        if d in ("RZ", "URZ", "PT") or d.startswith(("P", "UP")):
            return
        (self.ur if d.startswith("UR") else self.r)[d] = None if v is None else v & M32

    def put_wide(self, d: str, v: int | None) -> None:
        prefix = "UR" if d.startswith("UR") else "R"
        nxt = prefix + str(int(d[len(prefix):].split(".")[0]) + 1)
        self.put(d, None if v is None else v & M32)
        self.put(nxt, None if v is None else (v >> 32) & M32)


def _lop3(a: int, b: int, c: int, lut: int) -> int:
    out = 0
    for i in range(8):
        if lut >> i & 1:
            out |= (a if i & 4 else ~a) & (b if i & 2 else ~b) & (c if i & 1 else ~c)
    return out & M32


def _step(lane: _Lane, op: str, ops: list[str]) -> None:  # noqa: C901 (one case per opcode)
    base = op.split(".")[0]
    dsts = [o for o in ops if re.fullmatch(r"U?R\d+(\.\w+)?|RZ|URZ", o)][:1]
    if not dsts:
        return
    d = dsts[0]
    src = [o for o in ops[1:] if not re.fullmatch(r"!?U?P[0-9T]", o)]
    g = lane.get
    try:
        if base in ("MOV", "UMOV", "IMAD") and "MOV" in op:
            v = g(src[-1])
        elif base in ("MOV", "UMOV"):
            v = g(src[0])
        elif base in ("S2R", "S2UR", "CS2R"):
            sr = src[0]
            v = lane.tid if "TID.X" in sr else lane.tid & 31 if "LANEID" in sr else 0 if "SRZ" in sr else None
            if base == "CS2R":
                lane.put_wide(d, v)
                return
        elif base in ("LOP3", "ULOP3"):
            a, b, c, lut = (g(x) for x in src[:4])
            v = None if None in (a, b, c, lut) else _lop3(a, b, c, lut)
        elif base in ("SHF", "USHF"):
            lo, s, hi = (g(x) for x in src[:3])
            if s is None:
                v = None
            elif ".L" in op and ".HI" not in op:
                v = None if lo is None else lo << (s & 31)
            elif ".L" in op:
                v = None if lo is None or hi is None else ((hi << 32 | lo) << (s & 31)) >> 32
            elif ".S32" in op:
                v = None if hi is None else (hi - (1 << 32) if hi >> 31 else hi) >> (s & 31)
            else:
                v = None if hi is None else ((hi << 32 | (lo or 0)) >> (s & 31)) >> (32 if ".HI" in op else 0)
        elif base in ("SGXT",):
            a, n = g(src[0]), g(src[1])
            v = None if a is None or n is None else a & ((1 << n) - 1)
            if v is not None and ".U32" not in op and v >> (n - 1) & 1:
                v -= 1 << n
        elif base in ("IADD3", "UIADD3"):
            xs = [g(x) for x in src[:3]]
            v = None if None in xs or ".X" in op else sum(xs)
        elif base == "IMAD" and ".SHL" in op:
            a, s = g(src[0]), g(src[1])
            v = None if None in (a, s) else a * s  # IMAD.SHL encodes the multiplier, not the shift
        elif base in ("IMAD", "UIMAD"):
            a, b, c = (g(x) for x in src[:3])
            v = None if None in (a, b, c) else a * b + c
            if ".WIDE" in op:
                lane.put_wide(d, v)
                return
        elif base == "LEA" and ".HI" not in op:
            a, b, s = g(src[0]), g(src[1]), g(src[2])
            v = None if None in (a, b, s) else (a << s) + b
        elif base == "PRMT":
            a, sel, b = g(src[0]), g(src[1]), g(src[2])
            if None in (a, sel, b):
                v = None
            else:
                bytes_ = (b << 32 | a).to_bytes(8, "little")
                v = int.from_bytes(bytes(bytes_[sel >> (4 * i) & 7] for i in range(4)), "little")
        elif base in ("LDL", "LDS", "LDG", "LD", "SHFL", "LDC", "ULDC"):
            v = None  # data; LDL is handled by the caller
        else:
            v = None
    except (IndexError, TypeError):
        v = None
    if op.startswith(("IMAD.WIDE", "CS2R")) or ".64" in op and base in ("MOV",):
        lane.put_wide(d, v)
    else:
        lane.put(d, v)


def _addr(lane: _Lane, operand: str) -> int | None:
    m = MEM.search(operand)
    if not m:
        return None
    parts = [lane.get(m.group(1) or "RZ"), lane.get(m.group(2) or "URZ"), int(m.group(3), 16) if m.group(3) else 0]
    return None if None in parts else sum(parts)


def wavefronts(addrs: list[int], width: int) -> int:
    """Shared-memory wavefronts one warp access costs (32 banks x 4 bytes, phases by access width)."""
    per_phase = {16: 8, 8: 16}.get(width, 32)
    total = 0
    for p in range(0, len(addrs), per_phase):
        banks: dict[int, set[int]] = {}
        for a in addrs[p:p + per_phase]:
            for w in range(width // 4):
                word = a // 4 + w
                banks.setdefault(word % 32, set()).add(word)
        total += max((len(s) for s in banks.values()), default=0) or 1
    return total


def analyze(sass: str, trips: list[int], warps: int) -> dict[str, Any]:
    """Per-CTA dynamic counts: instructions by opcode, shared-memory wavefronts (actual and ideal), spill bytes."""
    code = parse(sass)
    lp = loops(code)
    if len(lp) != len(trips):
        raise ValueError(f"SASS has {len(lp)} loops, the kernel has {len(trips)}")
    weight = []
    for addr, *_ in code:
        m = 1
        for (lo, hi), t in zip(lp, trips, strict=True):
            if lo <= addr <= hi:
                m *= t
        weight.append(m)
    inst: Counter[str] = Counter()
    out = {"smem_wavefronts": 0, "smem_ideal": 0, "local_bytes": 0, "unknown_smem": 0}
    for w in range(warps):
        lanes = [_Lane(w * 32 + i) for i in range(32)]
        for (_, op, pred, ops), m in zip(code, weight, strict=True):
            if w == 0:
                inst[op.split(".")[0]] += m * warps
            width = _width(op)
            if op.startswith(("LDS", "STS")):
                operand = next(o for o in ops if o.startswith("["))
                addrs = [_addr(ln, operand) for ln in lanes]
                ideal = max(1, width * 32 // 128)
                out["smem_ideal"] += ideal * m
                if None in addrs:
                    out["unknown_smem"] += m
                    out["smem_wavefronts"] += ideal * m
                else:
                    out["smem_wavefronts"] += wavefronts(addrs, width) * m
            if op.startswith(("LDL", "STL")):
                out["local_bytes"] += width * 32 * m
                operand = next(o for o in ops if o.startswith("["))
                for ln in lanes:
                    a = _addr(ln, operand.replace("R1", "RZ", 1)) if "[R1" in operand else None
                    if op.startswith("STL"):
                        ln.local[a] = [ln.get(ops[1])] + ([ln.get(f"R{int(ops[1][1:]) + 1}")] if width == 8 else [])
                    else:
                        vals = ln.local.get(a, [None, None])
                        ln.put(ops[0], vals[0])
                        if width == 8:
                            ln.put(f"R{int(ops[0].split('.')[0][1:]) + 1}", vals[1] if len(vals) > 1 else None)
                continue
            if op.startswith(("LDS", "LDG", "LD.")):
                for ln in lanes:
                    ln.put(ops[0], None)
                    if width >= 8:
                        for k in range(1, width // 4):
                            ln.put(f"R{int(ops[0][1:]) + k}", None)
                continue
            if pred:  # predicated integer op: only some lanes write; unknown result
                for ln in lanes:
                    if ops and re.fullmatch(r"U?R\d+", ops[0]):
                        ln.put(ops[0], None)
                continue
            for ln in lanes:
                _step(ln, op, ops)
    out["inst"] = dict(inst)
    out["inst_total"] = sum(inst.values())
    return out
