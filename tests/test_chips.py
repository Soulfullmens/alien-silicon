import copy
import json

import pytest

from aliensilicon.chips import ChipError, chip_sha256, list_profiles, load_chip, numerics, validate
from aliensilicon.tasks import TASKS
from judge.correctness import passed, run_tests
from judge.static_check import build_submission


def t4():
    return load_chip("t4-guess")


def test_builtin_profiles_validate():
    assert {"t4-guess", "blackwell-like-guess", "balanced-guess"} <= set(list_profiles())
    for name in list_profiles():
        assert load_chip(name)["name"] == name


def test_balanced_control_differs_only_in_mufu_and_smem():
    bw, bal = load_chip("blackwell-like-guess"), load_chip("balanced-guess")
    diff = {k for k in bw if bw[k] != bal[k]}
    assert diff == {"name", "family", "notes", "mufu", "smem_read_bw_bytes_per_clk_per_sm",
                    "smem_write_bw_bytes_per_clk_per_sm"}
    assert bal["mufu"]["ops_per_clk_per_sm"] == 4 * bw["mufu"]["ops_per_clk_per_sm"]


@pytest.mark.parametrize("edit, msg", [
    (lambda c: c.pop("num_sm"), "num_sm"),
    (lambda c: c.update(extra=1), "Additional properties"),
    (lambda c: c.update(clock_ghz=0), "clock_ghz"),
    (lambda c: c["mma"].update(k_chunk=0), "k_chunk"),
    (lambda c: c.update(family="martian"), "family"),
    (lambda c: c.update(smem_per_cta_max_bytes=c["smem_per_sm_bytes"] + 1), "smem_per_cta_max_bytes"),
    (lambda c: c.update(max_pipeline_stages=3), "async_copy"),
    (lambda c: c["mma"].update(ops_per_clk_per_sm=16), "MMA throughput"),
    (lambda c: c["mufu"].update(ops=["sin"]), "exp2"),
    (lambda c: c.update(tmem_bytes_per_sm=1024), "tmem"),
])
def test_bad_chips_rejected(edit, msg):
    c = copy.deepcopy(t4())
    edit(c)
    with pytest.raises(ChipError, match=msg):
        validate(c)


def test_load_by_path_and_unknown(tmp_path):
    p = tmp_path / "mine.json"
    p.write_text(json.dumps({**t4(), "name": "mine"}))
    assert load_chip(p)["name"] == "mine"
    with pytest.raises(ChipError, match="unknown chip"):
        load_chip("no-such-chip")
    (tmp_path / "broken.json").write_text("{")
    with pytest.raises(ChipError, match="cannot read"):
        load_chip(tmp_path / "broken.json")


def test_sha_is_stable_and_sensitive():
    a, b = t4(), t4()
    assert chip_sha256(a) == chip_sha256(b)
    b["mufu"]["ulp_error"] = 3
    assert chip_sha256(a) != chip_sha256(b)


def test_numerics_come_from_the_chip():
    assert numerics(t4()) == {"mufu_ulp_error": 2.0, "mma_k_chunk": 8}


@pytest.mark.parametrize("chip", ["t4-guess", "blackwell-like-guess"])
@pytest.mark.parametrize("tid", sorted(TASKS))
def test_baselines_pass_with_chip_numerics(chip, tid):
    t = TASKS[tid]
    k = build_submission(t.baseline_source())[t.baseline]
    assert passed(run_tests(t, k, **numerics(load_chip(chip))))


# ------------------------------------------------------------ alien generator (§10.3)

from aliensilicon.chips.generate import GENERATOR_VERSION, ODD_FEATURES, generate, generate_many  # noqa: E402


def test_generator_is_deterministic_and_valid():
    chips = generate_many(7, 200)
    assert all(c["family"] == "alien" and c["generator"]["version"] == GENERATOR_VERSION for c in chips)
    assert chip_sha256(generate(7, 5)) == chip_sha256(chips[5])
    assert len({chip_sha256(c) for c in chips}) == 200
    assert all(c["name"] == f"alien-s7-{i:04d}" for i, c in enumerate(chips))  # no resample fallback was needed


def test_generator_covers_every_odd_feature_and_wide_ranges():
    chips = generate_many(3, 300)
    seen = {f for c in chips for f in c["generator"]["odd_features"]}
    assert seen == set(ODD_FEATURES)
    ratio = [c["mma"]["ops_per_clk_per_sm"] / c["mufu"]["ops_per_clk_per_sm"] for c in chips]
    assert max(ratio) / min(ratio) > 100  # MMA-vs-exp balance varies by orders of magnitude


def test_odd_features_do_what_they_say():
    for i in range(300):
        c = generate(11, i)
        odd = c["generator"]["odd_features"]
        if "no_async" in odd:
            assert not c["async_copy"]
        if "slow_imul" in odd:
            assert c["int"]["imul_ops_per_clk_per_sm"] * 16 <= c["int"]["ops_per_clk_per_sm"] * 1.0001
        if "tiny_smem" in odd:
            assert c["smem_per_sm_bytes"] <= 16384


def test_baseline_kernels_run_on_alien_chips():
    """Every baseline is judged correct with an alien chip's numerics, or rejected only for not fitting."""
    from judge import evaluate

    for c in generate_many(5, 3):
        for t in TASKS.values():
            r = evaluate(t.baseline_source(), t, chip=c)
            assert r["correct"] or r["stage"] == "resources", (c["name"], t.id, r.get("detail"), r.get("tests"))
