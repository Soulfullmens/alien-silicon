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
