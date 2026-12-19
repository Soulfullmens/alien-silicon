"""Proposer prompt, spec mode (master plan §18.3), and parsing of the agent's reply.

No hints (§18.3): the chip is given as raw numbers only. Its name, family, notes and the generator's list
of odd features are removed, because those describe exactly what the agent is supposed to find.
Feedback is what §14.2 allows: verdict per stage, the names of failed tests (never their inputs), cycles
and the per-unit profile. The distance to the optimum is never shown: knowing it would make SATURATED
free to get right.
"""
import io
import json
import re
import tokenize
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
HIDDEN_CHIP_KEYS = ("name", "family", "seed", "notes", "generator", "cost_v1", "schema_version")
IR_SECTIONS = ("## Primitives", "## Rules the builder enforces", "## Interpreter semantics",
               "## Synchronization rules")
MAX_PAPER_ATTEMPTS = 15  # keeps the working paper near the §18.2 limit of 1,500 words

KERNEL_FORMAT = """\
KERNEL FORMAT (enforced by an AST allow-list; anything else is rejected before it runs):
- One Python file with exactly one @kernel. Import only DSL names: `from aliensilicon.ir import (...)`.
- `@kernel(grid=(<grid symbols from the task>,), threads=<int>)`. Params are annotated literally as
  `GMEM[f16, ("dim", ...)]`, named as in the task (inputs, then outputs). Kernels return nothing.
- Only DSL calls, names, constants, tuples, subscripts, slices, `for i in serial(n):`, `with if_(cond):`.
  No arithmetic operators (use iadd, isub, imul, add, mul, ...), no attribute access, no names starting
  with `_`, no builtins, no while/try/lambda/comprehensions.
- Example: the task's baseline kernel below is a valid submission.
"""

TEMPLATE = """\
You are optimizing a kernel for a chip described below. Nobody has written kernels for this chip before.

TASK: {task_spec}
Timing shape (cycles are measured here): {timing_shape}

CHIP SPEC (raw numbers only): {chip_json}

TILE IR REFERENCE:
{ir_doc}

{kernel_format}
BASELINE KERNEL (correct, {baseline_cycles:.0f} cycles on this chip):
```python
{baseline_source}
```

WORKING PAPER (verified facts and failed ideas so far):
{working_paper}

YOUR TOOLS: submit one kernel per reply. The judge returns: verdict and failing stage, names of failed
tests (never their inputs), and for correct kernels the cycles and a per-unit profile.

Rules:
- Output must be correct within tolerance on hidden tests you cannot see.
- First write HYPOTHESIS and KILL criterion.
- Then write the kernel in the Tile IR DSL, in one ```python block.
- If you believe no faster correct kernel exists, write SATURATED and why.
"""


def ir_doc() -> str:
    # shortcut: read from the repo checkout; package the reference as data if the agent ships without it.
    text = (ROOT / "docs" / "ir_reference.md").read_text()
    parts = []
    for head in IR_SECTIONS:
        start = text.index(head)
        end = text.find("\n## ", start + len(head))
        parts.append(text[start:end if end != -1 else None].strip())
    doc = "\n\n".join(parts)
    return "\n".join(line for line in doc.splitlines() if "have not been checked" not in line)


def strip_comments(source: str) -> str:
    """Drop every comment: baseline comments name the tricks we want found (e.g. "no online softmax")."""
    lines = source.splitlines()
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            row, col = tok.start
            lines[row - 1] = lines[row - 1][:col].rstrip()
    out = [line for line, orig in zip(lines, source.splitlines(), strict=True)
           if line.strip() or not orig.strip()]
    return "\n".join(out).strip()


def public_chip(chip: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in chip.items() if k not in HIDDEN_CHIP_KEYS}


def system_prompt(obs: dict[str, Any], working_paper: str) -> str:
    return TEMPLATE.format(
        task_spec=obs["task"], timing_shape=json.dumps(obs["timing_shape"]),
        chip_json=json.dumps(public_chip(obs["chip"]), sort_keys=True), ir_doc=ir_doc(),
        kernel_format=KERNEL_FORMAT, baseline_cycles=obs["baseline_cycles"],
        baseline_source=strip_comments(obs["baseline_source"]), working_paper=working_paper or "(none yet)")


_CODE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
_LABEL = re.compile(r"^\W*(HYPOTHESIS|KILL|SATURATED)\W*[:\-]\s*(.*)$", re.IGNORECASE | re.MULTILINE)


def parse_reply(text: str) -> dict[str, Any]:
    """Kernel = the last fenced code block. Labels count only outside code blocks."""
    text = text.replace("\r\n", "\n")  # some endpoints return Windows line endings
    blocks = _CODE.findall(text)
    prose = _CODE.sub("", text)
    labels: dict[str, str] = {}
    for name, value in _LABEL.findall(prose):
        labels.setdefault(name.upper(), value.strip().strip("*_ ").strip())  # models often bold the labels
    return {"source": blocks[-1] if blocks else None, "hypothesis": labels.get("HYPOTHESIS"),
            "kill": labels.get("KILL"), "saturated": labels.get("SATURATED")}


def feedback(info: dict[str, Any]) -> str:
    """What the judge tells the agent about one submission (§14.2)."""
    if info.get("no_kernel"):
        return "No kernel found in your reply. Put the full kernel in one ```python block."
    lines = [f"VERDICT: {'CORRECT' if info['correct'] else 'REJECTED'} (stage: {info['stage']})"]
    if info.get("detail"):
        lines.append(f"detail: {str(info['detail'])[:500]}")
    if info.get("failed_tests"):
        lines.append(f"failed tests: {', '.join(info['failed_tests'][:8])}")
    if info.get("approximate"):
        lines.append("note: correct, but small output values lose relative accuracy (tagged approximate)")
    if info["correct"] and info.get("kernel_cycles") is None:
        lines.append("correct, but not timed (see detail): it cannot improve the score")
    elif info["correct"]:
        lines.append(f"cycles (kernel, without the launch): {info['kernel_cycles']:.0f}")
        prof = info.get("profile") or {}
        if prof:
            terms = ", ".join(f"{u} {t:.0f}" for u, t in sorted(prof["terms_clk"].items(), key=lambda kv: -kv[1])
                              if t >= 1)
            lines.append(f"profile, clocks per unit on the slowest SM: {terms}")
            limit = f" (limited by {prof['limited_by']})" if prof.get("limited_by") else ""
            lines.append(f"occupancy {prof['occupancy']} CTAs/SM{limit}, "
                         f"{prof['regs']} regs/thread, {prof['smem']} B SMEM/CTA"
                         + (f", flags: {', '.join(prof['flags'])}" if prof["flags"] else ""))
            if "bank_conflict_share" in prof:  # cost model v2: measured from the compiled kernel
                lines.append(f"compiled kernel: {prof['bank_conflict_share']:.0%} of shared-memory wavefronts are "
                             f"bank conflicts, {prof['spill_bytes'] / 1e6:.1f} MB of register spills")
    return "\n".join(lines)


def working_paper(history: list[dict[str, Any]], notes: list[str], best_source: str | None,
                  baseline_cycles: float) -> str:
    """Written by code from judge-verified results, plus the agent's own notes marked unverified (§18.2)."""
    out = ["VERIFIED BY THE JUDGE:", f"- baseline kernel: {baseline_cycles:.0f} cycles"]
    best = baseline_cycles
    for h in history[:-MAX_PAPER_ATTEMPTS]:
        if h.get("correct"):
            best = min(best, h["kernel_cycles"])
    if len(history) > MAX_PAPER_ATTEMPTS:
        out.append(f"- ({len(history) - MAX_PAPER_ATTEMPTS} earlier attempts omitted)")
    for i, h in list(enumerate(history, 1))[-MAX_PAPER_ATTEMPTS:]:
        if h.get("no_kernel"):
            out.append(f"- attempt {i}: no kernel in the reply")
        elif h["correct"]:
            mark = " (best so far)" if h["kernel_cycles"] < best else ""
            best = min(best, h["kernel_cycles"])
            out.append(f"- attempt {i}: correct, {h['kernel_cycles']:.0f} cycles{mark}")
        else:
            out.append(f"- attempt {i}: rejected at {h['stage']}: {str(h.get('detail') or '')[:160]}")
    if notes:
        out.append("YOUR OWN NOTES FROM EARLIER SESSIONS (not verified):")
        out += [f"- {n}" for n in notes[-6:]]
    if best_source:
        out += ["BEST CORRECT KERNEL SO FAR:", "```python", best_source.strip(), "```"]
    return "\n".join(out)
