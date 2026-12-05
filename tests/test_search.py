"""Every search-family variant is a valid submission for its task: the 'best known kernel' must be real."""
import pytest

from aliensilicon.chips import load_chip
from aliensilicon.search import family_sources, task_optimum, task_sweep
from aliensilicon.tasks import TASKS
from judge import evaluate


@pytest.mark.parametrize("tid", ["w2", "w3"])  # W1's 27 tilings: tests/test_bench.py
def test_family_variants_pass_the_full_judge(tid):
    for name, src in family_sources(tid).items():
        r = evaluate(src, TASKS[tid], chip=load_chip("t4-guess"))
        assert r["correct"] and r["bounds"]["status"] == "proven", (name, r.get("detail"), r.get("tests"))


@pytest.mark.parametrize("tid", sorted(TASKS))
def test_family_optimum_is_the_fastest_variant(tid):
    chip = load_chip("a100-guess")
    cyc = task_sweep(TASKS[tid], chip)
    assert len(cyc) == len(family_sources(tid))
    assert task_optimum(TASKS[tid], chip) == (min(cyc, key=cyc.get), min(cyc.values()))


def test_families_differ_across_chips():
    """If one variant won everywhere the family would carry no information about the chip."""
    from aliensilicon.chips.generate import generate_many

    for tid in ("w1", "w2"):
        winners = {task_optimum(TASKS[tid], c)[0] for c in generate_many(9, 12)}
        assert len(winners) > 1, tid


def test_a_flashattention_style_discovery_is_verified_and_rewarded():
    """The benchmark's central claim: if an agent finds the online-softmax trick (single pass, running max
    and sum), the judge accepts it, it beats every kernel of the W3 family, and the reward reflects it."""
    from pathlib import Path

    from aliensilicon.bench import KernelEnv
    from aliensilicon.chips.generate import generate

    src = (Path(__file__).parent / "fixtures" / "attention_online.py").read_text()
    for chip in (load_chip("t4-guess"), load_chip("blackwell-like-guess"), generate(1, 0)):
        env = KernelEnv(TASKS["w3"], chip, budget=1)
        env.reset()
        _, reward, _, info = env.step(src)
        assert info["correct"] and info["beyond_family"], (chip["name"], info["stage"], info["detail"])
        assert reward > 0 and env.frac_opt() > 1.1
