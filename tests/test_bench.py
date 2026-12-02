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


def test_rewards_telescope_to_captured_headroom():
    env = KernelEnv(TASKS["w1"], load_chip("t4-guess"), budget=4)
    env.reset()
    best, _ = family_optimum(env.chip, TASKS["w1"].timed)
    rewards = []
    for src in ("import os\n",  # rejected: no progress
                gemm_source(64, 64, 16, w1=True),  # slower than the baseline's 64x64x32: no progress either
                gemm_source(*map(int, best.split("x")), w1=True),
                gemm_source(*map(int, best.split("x")), w1=True)):  # resubmitting the best earns nothing
        _, r, _, info = env.step(src)
        rewards.append(r)
    assert rewards[0] == 0 and rewards[1] == 0 and rewards[3] == 0
    assert sum(rewards) == pytest.approx(1.0) == pytest.approx(env.score())
    assert env.history[0]["stage"] == "static" and env.history[2]["correct"]
    with pytest.raises(RuntimeError):
        env.step(gemm_source(64, 64, 32, w1=True))


def test_reward_is_headroom_normalized():
    """One full climb is worth 1.0 on any chip, however many cycles it saves."""
    env = KernelEnv(TASKS["w1"], load_chip("t4-guess"))
    env.reset()
    assert env.headroom == pytest.approx(math.log(env.t_base / env.t_star))
    env.t_best = env.t_base * math.exp(-env.headroom / 2)  # halfway in log space
    assert env.score() == pytest.approx(0.5)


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
