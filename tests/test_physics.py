import pytest

from aliensilicon.chips import list_profiles, load_chip
from aliensilicon.physics import check, io_bytes, lb_compute, lower_bound, min_work
from aliensilicon.tasks import TASKS


def test_io_bytes():
    assert io_bytes(TASKS["w1"], {"M": 128, "N": 128, "K": 128}) == 3 * 128 * 128 * 2
    assert io_bytes(TASKS["w3"], {"seq": 48}) == 4 * 48 * 64 * 2


def test_gemm_compute_bound_by_hand():
    chip = load_chip("t4-guess")
    flops = 2 * 128**3
    # MMA and FMA share the flops: T = flops / (MMA + 2 * FMA_f16) chip-wide rates
    want = flops / (40 * (1024 + 2 * 128))
    lb, split = lb_compute({"matmul_flops": flops}, chip)
    assert lb == pytest.approx(want)
    assert sum(split["matmul_flops"].values()) == pytest.approx(flops)


def test_lp_beats_the_sum_but_not_the_max():
    """Units run in parallel: the bound sits between the slowest single unit and the §12 sum."""
    chip = load_chip("blackwell-like-guess")
    work = min_work(TASKS["w3"], {"seq": 4096})
    lb, _ = lb_compute(work, chip)
    each = [lb_compute({c: w}, chip)[0] for c, w in work.items()]
    assert max(each) <= lb * (1 + 1e-9) and lb < sum(each)


def test_balanced_chip_has_lower_exp_bound():
    work = {"exp": 10**6}
    assert lb_compute(work, load_chip("balanced-guess"))[0] < lb_compute(work, load_chip("blackwell-like-guess"))[0]


@pytest.mark.parametrize("chip", list_profiles())
@pytest.mark.parametrize("tid", sorted(TASKS))
def test_bounds_are_positive(chip, tid):
    lb = lower_bound(TASKS[tid], load_chip(chip))
    assert lb["lb_cycles"] == max(lb["lb_mem"], lb["lb_compute"]) > 0


def test_hard_violation_and_soft_flag():
    t, chip = TASKS["w1"], load_chip("t4-guess")
    lb = lower_bound(t, chip)
    assert check(lb["lb_mem"] * 0.5, t, chip)["hard_violation"]
    ok = check(lb["lb_cycles"] * 2, t, chip)
    assert not ok["hard_violation"] and not ok["physics_flag"] and ok["frac_lb"] == pytest.approx(0.5)
    # Faster than the compute bound but not the memory bound: flag for review, never reject.
    chip = {**chip, "gmem_bw_bytes_per_clk": 1e9}
    lb = lower_bound(t, chip)
    r = check(lb["lb_compute"] * 0.5, t, chip)
    assert r["physics_flag"] and not r["hard_violation"]


def test_unknown_task_has_no_model():
    with pytest.raises(KeyError):
        min_work(TASKS["w1"].__class__(**{**TASKS["w1"].__dict__, "id": "w9"}), {})
