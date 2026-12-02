import pytest

import aliensilicon.cost
from aliensilicon.chips import chip_sha256, load_chip
from aliensilicon.tasks import BASELINES, TASKS
from judge import evaluate


def test_evaluate_on_a_chip_times_and_bounds():
    chip = load_chip("t4-guess")
    r = evaluate(TASKS["w2"].baseline_source(), TASKS["w2"], chip=chip)
    assert r["correct"] and r["stage"] == "done"
    assert r["chip"] == {"name": "t4-guess", "sha256": chip_sha256(chip)}
    assert r["numerics"] == {"mufu_ulp_error": 2.0, "mma_k_chunk": 8}
    assert r["timing_shape"] == TASKS["w2"].timing_shape
    assert r["cycles"] == r["cost"]["cycles"] > r["physics"]["lb_cycles"]
    assert any(k.startswith("D1@timing:") for k in r["tests"])


def test_explicit_numerics_override_the_chip():
    r = evaluate(TASKS["w2"].baseline_source(), TASKS["w2"], chip=load_chip("t4-guess"), mufu_ulp_error=0.0)
    assert r["numerics"]["mufu_ulp_error"] == 0.0


OLD_W3 = (BASELINES / "attention_naive.py").read_text()


def test_kernel_that_does_not_fit_is_rejected_before_tests():
    # The Week 2 baseline kept K and V in two SMEM buffers: 66 KB at seq 256, over a T4's 48 KB.
    src = OLD_W3.replace('kv = alloc(SMEM, ("seq", 64), f16)',
                         'kv = alloc(SMEM, ("seq", 64), f16)\n    kv2 = alloc(SMEM, ("seq", 64), f16)')
    r = evaluate(src, TASKS["w3"], chip=load_chip("t4-guess"))
    assert r["stage"] == "resources" and "SMEM" in r["detail"] and "tests" not in r
    assert evaluate(src, TASKS["w3"], chip=load_chip("blackwell-like-guess"))["correct"]


def test_special_casing_the_timing_shape_is_caught():
    # Skip the store only when the grid has the timing shape's 12 row tiles: every other shape passes.
    src = (BASELINES / "gemm_naive.py").read_text()
    src = src.replace("    kernel,\n", "    cmp,\n    if_,\n    kernel,\n    num_programs,\n")
    src = src.replace("    store(convert(acc, f16), C[r0:r1, c0:c1])",
                      "    with if_(cmp(\"ne\", num_programs(0), 12)):\n"
                      "        store(convert(acc, f16), C[r0:r1, c0:c1])")
    r = evaluate(src, TASKS["w1"])
    assert not r["correct"]
    bad = [k for k, v in r["tests"].items() if v != "pass"]
    assert bad == ["D1@timing:M=768,N=768,K=512"]


def test_below_memory_bound_is_rejected(monkeypatch):
    real = aliensilicon.cost.estimate

    def too_fast(*a, **kw):
        return {**real(*a, **kw), "cycles": 1.0}

    monkeypatch.setattr(aliensilicon.cost, "estimate", too_fast)
    r = evaluate(TASKS["w2"].baseline_source(), TASKS["w2"], chip=load_chip("t4-guess"))
    assert r["stage"] == "physics" and not r["correct"] and r["physics"]["hard_violation"]


@pytest.mark.parametrize("tid", sorted(TASKS))
def test_baselines_correct_on_every_builtin_chip(tid):
    for name in ("t4-guess", "blackwell-like-guess", "balanced-guess"):
        r = evaluate(TASKS[tid].baseline_source(), TASKS[tid], chip=load_chip(name))
        assert r["correct"], (name, r.get("detail"), r.get("tests"))
