"""The simulator against real hardware: measurements from a Colab Tesla T4 (analysis/results/real_t4_*.json,
run by the project owner on 2026-12-06). These pin the simulator's fidelity so a change cannot quietly break it."""
import json
from pathlib import Path

import pytest

from aliensilicon.chips import load_chip
from aliensilicon.search import task_sweep
from aliensilicon.tasks import TASKS
from analysis.sim2real import spearman

RESULTS = Path(__file__).resolve().parent.parent / "analysis" / "results"


def _real(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def test_softmax_on_a_real_t4_ranking_and_absolute_time():
    real = _real("real_t4_w2.json")
    chip = load_chip("t4-cal")
    sim = task_sweep(TASKS["w2"], chip, real["shape"])
    names = sorted(real["results"])
    assert spearman([sim[n] for n in names], [real["results"][n]["ms"] for n in names]) >= 0.8
    err = [abs(sim[n] / chip["clock_ghz"] / 1e3 - real["results"][n]["ms"] * 1e3) / (real["results"][n]["ms"] * 1e3)
           for n in names]
    assert sum(err) / len(err) < 0.10  # 4.8% after calibrating bandwidth; t4-guess was 19.6%


def test_gemm_on_a_real_t4_with_compiler_register_reports():
    """27 GEMM tilings through Triton on a T4 (FMA path): with ptxas's register/spill report for the
    *generic* IR -> Triton lowering, the simulator's ranking matches the measured one (rho 0.94, Gate G2).
    Without it, rho was 0.45: spills decide this GPU."""
    pytest.importorskip("triton")
    from aliensilicon.cost import estimate
    from aliensilicon.search import GEMM_TILES, gemm_dims, gemm_variant, tile_name
    from backends.triton.lower import ptxas_resources

    real = _real("real_t4_w1.json")
    chip, shape = load_chip("t4-triton"), real["shape"]
    names, sim, ms = [], [], []
    for t in GEMM_TILES:
        k, d = gemm_variant(*t), gemm_dims(shape, *t)
        r = estimate(k, chip, d, compiled=ptxas_resources(k, d, arch=75))
        names.append(tile_name(*t))
        sim.append(r["kernel_cycles"])
        ms.append(real["results"][tile_name(*t)]["ms"])
    assert spearman(sim, ms) >= 0.9


def test_ptxas_reports_spills_where_the_t4_was_slow():
    pytest.importorskip("triton")
    from backends.triton import ptxas_resources

    fast, slow = ptxas_resources(64, 64, 16, arch=75), ptxas_resources(128, 128, 16, arch=75)
    assert fast["spill_bytes"] == 0 and fast["regs"] <= 255  # 4.8 ms on the T4
    assert slow["spill_bytes"] > 10_000  # 330 ms on the T4


def test_cost_v2_ranks_held_out_gemms_on_a_real_t4():
    """Cost model v2 (counts from the compiled SASS, rates from the chip) was built from W3 attention counters
    only. On the 27 held-out GEMM tilings it ranks the measured T4 times with rho 0.98."""
    pytest.importorskip("triton")
    from analysis.cost_v2 import w1

    assert w1(load_chip("t4-triton"))["v2"]["spearman"] >= 0.95


def test_preregistered_fresh_test_passes(tmp_path, monkeypatch):
    """Predictions frozen at commit d33b26d (analysis/results/prediction_fresh_t4.json), scored against the
    Colab T4 run of 2026-12-19 on 61 kernels never measured before. Re-scoring must keep every criterion."""
    import analysis.fresh_test as ft

    monkeypatch.setattr(ft, "RES", tmp_path)  # write the score file elsewhere
    ft.score(RESULTS / "real_t4_fresh.json")
    verdict = json.loads((tmp_path / "fresh_t4_score.json").read_text())["verdict"]
    assert all(verdict.values()), verdict


def test_preregistered_fresh_test_2_passes(tmp_path, monkeypatch):
    """v2.2 predictions frozen at commit a56ce9f (analysis/results/prediction_fresh2_t4.json), scored against
    the Colab T4 run on 64 kernels at new shapes. Re-scoring must keep every criterion."""
    import analysis.fresh_test2 as ft

    monkeypatch.setattr(ft, "RES", tmp_path)
    assert all(ft.score(RESULTS / "real_t4_fresh2.json")["verdict"].values())
