"""Tile IR -> Triton lowering: correct on every kernel we have (run by Triton's CPU interpreter), safe
against crafted IR, and feeding the real compiler's register report back to the judge."""
import json
from pathlib import Path

import pytest

pytest.importorskip("triton")
pytest.importorskip("torch")

from aliensilicon.ir import Kernel  # noqa: E402
from aliensilicon.search import family_sources  # noqa: E402
from aliensilicon.tasks import TASKS  # noqa: E402
from backends.triton.lower import NotLowerable, lower  # noqa: E402
from judge.static_check import build_submission  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "attention_online.py"


def _kernels():
    for tid, t in TASKS.items():
        yield tid, f"baseline-{tid}", t.baseline_source()
        for name, src in family_sources(tid).items():
            yield tid, f"{tid}-{name}", src
    yield "w3", "online-softmax", FIXTURE.read_text()


CASES = list(_kernels())

_CHECK = """
import json, sys
from tests.test_lower import CASES
from aliensilicon.tasks import TASKS, check
from backends.triton.lower import run
from judge.static_check import build_submission
out = {}
for tid, name, src in CASES:
    t = TASKS[tid]
    k = next(iter(build_submission(src).values()))
    shape = t.shapes[1]
    x = t.make_inputs("S4", 0, shape)  # sorted, alternating signs: padding mistakes would show
    ref = t.expected(x)
    try:
        y = run(k, x, t.dims(shape) | shape)
        out[name] = "ok" if all(check(y[n], ref[n]) for n in t.outputs) else "wrong"
    except Exception as e:
        out[name] = f"error: {type(e).__name__}: {e}"[:300]
from analysis.sim2real import w3_kernels
from backends.triton.lower import measure
m = measure(w3_kernels(), TASKS["w3"], {"seq": 128}, device="cpu", time_it=False)
out["measure-w3"] = "ok" if all(r.get("correct") for r in m["results"].values()) and len(m["results"]) == 7 \
    else str(m["results"])[:300]
print(json.dumps(out))
"""


@pytest.fixture(scope="module")
def interpreted():
    """Triton picks interpreter mode when it is first imported, so run the lowered kernels in a fresh
    process with TRITON_INTERPRET=1 set from the start."""
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent
    env = {**os.environ, "TRITON_INTERPRET": "1", "TRITON_DEFAULT_FP_FUSION": "1", "PYTHONPATH": str(root)}
    r = subprocess.run([sys.executable, "-c", _CHECK], cwd=root, env=env, capture_output=True, text=True,
                       timeout=1200)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("name", [c[1] for c in CASES] + ["measure-w3"])
def test_lowered_kernel_is_correct(name, interpreted):
    """Every kernel (baselines, all 42 family variants, the FlashAttention-style fixture) runs correctly
    after lowering, on its task's second shape: not a power of two where the task allows (softmax with
    200 columns, GEMM 64x192x96)."""
    assert interpreted[name] == "ok"


def _build(src: str) -> Kernel:
    return next(iter(build_submission(src).values()))


EVIL = """from aliensilicon.ir import GMEM, RMEM, alloc, f32, kernel, load, store


@kernel(grid=(1,), threads=32)
def os_system_rm(evil_param: GMEM[f32, ("payload",)], out_q: GMEM[f32, ("payload",)]):
    x = alloc(RMEM, ("payload",), f32)
    load(evil_param[:], x)
    store(x, out_q[:])
"""


def test_generated_source_never_contains_names_from_the_ir():
    src = lower(_build(EVIL), {"payload": 32})
    for name in ("os_system_rm", "evil_param", "out_q", "payload"):
        assert name not in src


@pytest.mark.parametrize("field, value", [("init", "0); import os  #"), ("init", float("nan")),
                                          ("init", True), ("fill", [1])])
def test_crafted_ir_values_cannot_inject_code(field, value):
    k = _build(EVIL)
    d = json.loads(k.to_json())
    target = next(op for op in d["body"]["ops"] if op["kind"] == ("alloc" if field == "init" else "load"))
    target["attrs"][field] = value
    if field == "fill":
        target["attrs"]["clip"] = True
    with pytest.raises(NotLowerable):
        lower(Kernel.from_dict(d), {"payload": 32})


def test_unsupported_constructs_say_so():
    gather = """from aliensilicon.ir import GMEM, RMEM, alloc, f32, i32, gather_load, kernel, load, store


@kernel(grid=(1,), threads=32)
def k(X: GMEM[f32, (8, 4)], I: GMEM[i32, (2,)], Y: GMEM[f32, (2, 4)]):
    idx = alloc(RMEM, (2,), i32)
    load(I[:], idx)
    y = alloc(RMEM, (2, 4), f32)
    gather_load(X, idx, y)
    store(y, Y[:, :])
"""
    with pytest.raises(NotLowerable, match="gather"):
        lower(_build(gather), {})


def test_judge_uses_the_compiler_and_its_register_limit():
    from aliensilicon.chips import load_chip
    from aliensilicon.search import gemm_source
    from judge import evaluate

    t = TASKS["w1"]
    r = evaluate(gemm_source(64, 64, 16, w1=True), t, chip=load_chip("t4-triton"), compiler=True)
    assert r["correct"] and r["compiler"]["used"] and r["compiler"]["spill_bytes"] == 0
    tight = {**load_chip("t4-triton"), "max_regs_per_thread": 64}  # an alien-style register file
    r2 = evaluate(gemm_source(64, 64, 16, w1=True), t, chip=tight, compiler=True)
    assert r2["compiler"]["spill_bytes"] > 0 and r2["kernel_cycles"] > r["kernel_cycles"]
    assert "register_spill" in r2["cost"]["flags"]


def test_microbenchmarks_run_under_the_interpreter():
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent
    code = ("from backends.triton.microbench import run_all; r = run_all(device='cpu', n=16, time_it=False); "
            "print(sorted(r['steps_ns']))")
    env = {**os.environ, "TRITON_INTERPRET": "1", "TRITON_DEFAULT_FP_FUSION": "1", "PYTHONPATH": str(root)}
    r = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    assert "dot_16x64x64_4warps" in r.stdout and "load_dram" in r.stdout
