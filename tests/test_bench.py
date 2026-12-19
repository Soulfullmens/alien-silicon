import math

import pytest

from aliensilicon.bench import Curriculum, KernelEnv, commit, evaluation_chips
from aliensilicon.chips import chip_sha256, load_chip, validate
from aliensilicon.search import W1_TILES, family_optimum, gemm_source
from aliensilicon.tasks import TASKS
from judge import evaluate


def test_every_legal_w1_tiling_passes_the_judge():
    """The agent's action space is real: every tiling the task allows is correct and timed."""
    for t in W1_TILES:
        r = evaluate(gemm_source(*t, w1=True), TASKS["w1"], chip=load_chip("t4-guess"))
        assert r["correct"], (t, r.get("detail"), r.get("tests"))


def test_rewards_telescope_to_the_fraction_of_physical_speedup():
    env = KernelEnv(TASKS["w1"], load_chip("t4-guess"), budget=4)
    env.reset()
    best, best_cycles = family_optimum(env.chip, TASKS["w1"].timed)
    rewards = []
    for src in ("import os\n",  # rejected: no progress
                gemm_source(64, 64, 16, w1=True),  # slower than the baseline's 64x64x32: no progress either
                gemm_source(*map(int, best.split("x")), w1=True),
                gemm_source(*map(int, best.split("x")), w1=True)):  # resubmitting the best earns nothing
        _, r, _, info = env.step(src)
        rewards.append(r)
    assert rewards[0] == 0 and rewards[1] == 0 and rewards[3] == 0
    want = math.log(env.t_base / best_cycles) / math.log(env.t_base / env.t_lb)
    assert sum(rewards) == pytest.approx(want) == pytest.approx(env.score())
    assert 0 < env.score() < 1 and env.frac_opt() == pytest.approx(1.0)  # matches the family, not the bound
    assert env.history[0]["stage"] == "static" and env.history[2]["correct"]
    with pytest.raises(RuntimeError):
        env.step(gemm_source(64, 64, 32, w1=True))


def test_reward_is_normalized_by_physics_headroom():
    """One climb all the way to the bound is worth 1.0 on any chip, however many cycles it saves."""
    env = KernelEnv(TASKS["w1"], load_chip("t4-guess"))
    env.reset()
    assert env.headroom == pytest.approx(math.log(env.t_base / env.t_lb))
    env.t_best = env.t_base * math.exp(-env.headroom / 2)  # halfway in log space
    assert env.score() == pytest.approx(0.5)


def test_w3_is_not_saturated_even_where_its_family_has_no_headroom():
    """The W3 family has no fusion or online softmax, so its best is at or near the baseline while the
    physics bound is far below. A discovery beyond the family must still be rewarded, and SATURATED must
    not be 'correct' here."""
    env = KernelEnv(TASKS["w3"], load_chip("a100-guess"), budget=1)
    env.reset()
    assert env.t_family > 0.95 * env.t_base and not env.saturated and env.headroom > 1
    env.t_best = env.t_family / 2  # pretend a fused kernel halved the time
    assert env.score() > 0 and env.frac_opt() == pytest.approx(2.0)


def test_saturated_pair_is_flagged():
    """Naive softmax on a T4 already sits on the memory bound: no headroom, so no reward to chase."""
    env = KernelEnv(TASKS["w2"], load_chip("t4-guess"), budget=1)
    env.reset()
    assert env.saturated and env.score() == 0.0


def _curriculum_with(captured: list[float], **kw) -> tuple[Curriculum, list[dict]]:
    from aliensilicon.chips.generate import generate

    cur = Curriculum(seed=3, replay_prob=1.0, mutate_prob=0.0, staleness=0.0, **kw)
    chips = [generate(3, i) for i in range(len(captured))]
    for c, m in zip(chips, captured, strict=True):
        cur.record(c, m)
    return cur, chips


def test_learnability_replays_the_frontier_not_the_hopeless():
    cur, chips = _curriculum_with([0.0, 0.5, 1.0, 0.05])  # hopeless, frontier, solved, nearly hopeless
    picks = [chip_sha256(cur.next_chip()) for _ in range(200)]
    assert picks.count(chip_sha256(chips[1])) > 150


def test_regret_mode_replays_the_hopeless():
    cur, chips = _curriculum_with([0.0, 0.5, 1.0, 0.05], priority="regret")
    picks = [chip_sha256(cur.next_chip()) for _ in range(200)]
    assert picks.count(chip_sha256(chips[0])) > 150


def test_mutation_always_makes_a_new_realistic_chip():
    from aliensilicon.chips.generate import realistic

    cur, chips = _curriculum_with([0.5])
    cur.mutate_prob = 1.0
    kids = [cur.next_chip() for _ in range(30)]
    parent = chip_sha256(chips[0])
    assert all(validate(k) and realistic(k) and ".m" in k["name"] and chip_sha256(k) != parent for k in kids)
    assert cur.mutations == 30


def test_curriculum_keeps_generating_fresh_chips():
    cur = Curriculum(seed=4, replay_prob=0.5)
    cur.record(cur.next_chip(), 0.5)
    names = {cur.next_chip()["name"] for _ in range(40)}
    assert sum(n.startswith("alien-s4-") and ".m" not in n for n in names) > 10


def test_every_submission_gets_its_own_chips():
    a = evaluation_chips(b"season-secret", "team-a/run-1", 5)
    again = evaluation_chips(b"season-secret", "team-a/run-1", 5)
    assert [chip_sha256(c) for c in a] == [chip_sha256(c) for c in again]
    b = evaluation_chips(b"season-secret", "team-a/run-2", 5)
    assert not {chip_sha256(c) for c in a} & {chip_sha256(c) for c in b}
    assert commit(b"season-secret") != commit(b"other") and len(commit(b"x")) == 64


def test_cost_model_v2_scores_a_t4_episode_like_the_real_t4():
    """With cost_model="v2" on a validated chip, baseline, family and submissions are all timed by v2.1. On a
    real T4 the online-softmax attention kernel is ~2x slower than the best family kernel (runs 1-5, fresh
    test); v2 agrees (no reward), where v1 called it faster."""
    pytest.importorskip("triton")
    from pathlib import Path

    from agent.prompt import feedback

    env = KernelEnv(TASKS["w3"], load_chip("t4-triton"), budget=2, cost_model="v2")
    obs = env.reset()
    assert env.cost_model_used == "v2" and obs["cost_model"] == "v2"
    online = (Path(__file__).parent / "fixtures" / "attention_online.py").read_text()
    _, reward, _, info = env.step(online)
    assert info["correct"] and info["kernel_cycles"] > env.t_family and reward == 0
    assert info["profile"]["regs"] == 64 and info["profile"]["spill_bytes"] > 0  # what ran on the T4
    assert "bank conflicts" in feedback(info)


def test_cost_model_v2_never_mixes_models(monkeypatch):
    from aliensilicon.cost import v2

    env = KernelEnv(TASKS["w2"], load_chip("a100-guess"), budget=1, cost_model="v2")
    env.reset()
    assert env.cost_model_used == "v1"  # sm_80 is not validated for v2: the whole episode stays on v1

    def cannot(*a, **k):
        raise ValueError("not lowerable")

    monkeypatch.setattr(v2, "estimate_kernel", cannot)
    r = evaluate(TASKS["w2"].baseline_source(), TASKS["w2"], chip=load_chip("t4-triton"), cost_model="v2")
    assert r["correct"] and r["stage"] == "timing" and r["kernel_cycles"] is None  # correct, untimed, no v1
