import math

import numpy as np
import pytest

from aliensilicon.bench import Curriculum, KernelEnv, commitment, season_seed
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
    from aliensilicon.chips.generate import generate

    env = KernelEnv(TASKS["w1"], generate(1, 0), budget=1)  # the baseline tiling is already optimal here
    env.reset()
    assert env.saturated and env.score() == 0.0


def test_curriculum_replays_high_regret_and_mutates_validly():
    cur = Curriculum(seed=3, replay_prob=1.0, mutate_prob=0.0, staleness=0.0)
    chips = [cur.next_chip() for _ in range(1)]  # first call always generates
    from aliensilicon.chips.generate import generate

    chips += [generate(3, i) for i in range(1, 4)]
    for c, captured in zip(chips, (0.9, 0.1, 0.8, 0.95), strict=True):
        cur.record(c, captured)
    picks = [chip_sha256(cur.next_chip()) for _ in range(200)]
    hardest = chip_sha256(chips[1])
    assert picks.count(hardest) > 150  # regret 0.9 dominates at temperature 0.3
    cur.mutate_prob = 1.0
    kids = [cur.next_chip() for _ in range(20)]
    assert all(validate(k) and ".m" in k["name"] for k in kids)
    assert len({chip_sha256(k) for k in kids}) > 10


def test_curriculum_keeps_generating_fresh_chips():
    cur = Curriculum(seed=4, replay_prob=0.5)
    cur.record(cur.next_chip(), 0.5)
    names = {cur.next_chip()["name"] for _ in range(40)}
    assert sum(n.startswith("alien-s4-") and ".m" not in n for n in names) > 10


def test_season_commitment():
    s = season_seed(b"secret", "2027-Q1")
    assert s == season_seed(b"secret", "2027-Q1") != season_seed(b"secret", "2027-Q2")
    assert commitment(s) != commitment(s + 1) and len(commitment(s)) == 64
    assert np.issubdtype(type(s), np.integer) or isinstance(s, int)
