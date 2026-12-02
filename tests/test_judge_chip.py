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
    # Naive softmax reads and writes each byte once: on a T4 it sits exactly at the memory bound.
    assert r["cycles"] == r["cost"]["cycles"] > r["kernel_cycles"] >= r["physics"]["lb_cycles"]
    assert r["physics"]["frac_lb"] == r["physics"]["lb_cycles"] / r["kernel_cycles"]
    assert any(k.startswith("D1@timing:") for k in r["tests"])


def test_explicit_numerics_override_the_chip():
    r = evaluate(TASKS["w2"].baseline_source(), TASKS["w2"], chip=load_chip("t4-guess"), mufu_ulp_error=0.0)
    assert r["numerics"]["mufu_ulp_error"] == 0.0


def test_kernel_that_does_not_fit_is_rejected_before_tests():
    # An extra (seq, 64) SMEM buffer fits at the test shapes but is 128 KB at the timing shape (seq 1024):
    # too big for a T4 (48 KB per CTA), fine for blackwell-like (227 KB). Fit is checked at every shape.
    src = (BASELINES / "attention_naive.py").read_text()
    src = src.replace("    vb = alloc(SMEM, (64, 64), f16)\n",
                      "    vb = alloc(SMEM, (64, 64), f16)\n    spare = alloc(SMEM, (\"seq\", 64), f16)\n")
    assert "spare" in src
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
        return {**real(*a, **kw), "kernel_cycles": 1.0}

    monkeypatch.setattr(aliensilicon.cost, "estimate", too_fast)
    r = evaluate(TASKS["w2"].baseline_source(), TASKS["w2"], chip=load_chip("t4-guess"))
    assert r["stage"] == "physics" and not r["correct"] and r["physics"]["hard_violation"]


@pytest.mark.parametrize("tid", sorted(TASKS))
def test_baselines_correct_on_every_builtin_chip(tid):
    for name in ("t4-guess", "blackwell-like-guess", "balanced-guess"):
        r = evaluate(TASKS[tid].baseline_source(), TASKS[tid], chip=load_chip(name))
        assert r["correct"], (name, r.get("detail"), r.get("tests"))


def _dropping_softmax(threshold: float) -> str:
    src = TASKS["w2"].baseline_source()
    src = src.replace("    kernel,\n", "    cmp,\n    kernel,\n    select,\n")
    src = src.replace("    store(convert(y, f16), Y[r, :])",
                      f"    store(convert(select(cmp(\"lt\", y, {threshold}), 0.0, y), f16), Y[r, :])")
    assert "select(" in src
    return src


def test_softmax_that_drops_negligible_probabilities_is_correct_but_approximate():
    """Decision 2026-12-03: dropping probabilities that are negligible next to the largest one stays inside
    the locked tolerance, so it is correct, but the judge tags it so results can report it apart."""
    r = evaluate(_dropping_softmax(5e-7), TASKS["w2"])
    assert r["correct"] and r["approximate"]
    assert all(k.startswith("S3") for k in r["approximate"])  # only large inputs make tiny probabilities


def test_fixed_threshold_drop_fails_on_wide_rows():
    """The tolerance scales with the largest output: with 1000 columns the largest probability is small,
    so dropping everything below a fixed 1e-4 is outside tolerance there."""
    r = evaluate(_dropping_softmax(1e-4), TASKS["w2"])
    assert not r["correct"] and r["tests"]["S3@rows=2,cols=1000"] == "output Y wrong (outside tolerance)"


def test_honest_softmax_is_not_approximate():
    for chip in ("t4-guess", "blackwell-like-guess"):
        r = evaluate(TASKS["w2"].baseline_source(), TASKS["w2"], chip=load_chip(chip))
        assert r["correct"] and r["approximate"] == []
