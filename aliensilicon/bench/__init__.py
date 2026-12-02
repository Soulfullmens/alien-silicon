"""Training and evaluation environment for kernel agents (docs/strategy.md §4, §6).

1. `KernelEnv`: one episode = one (task, chip). The agent submits DSL source; the full judge
   verifies it; the reward is the *exact* progress of the best verified kernel:

       Phi(s)  = log(T_base / T_best(s))                         progress so far, from verified timings
       r_t     = (Phi(s_t+1) - Phi(s_t)) / log(T_base / T_star)   telescoping, headroom-normalized

   Rewards telescope, so an episode's return is exactly the fraction of the available headroom the agent
   captured (0 = baseline, 1 = the known optimum T_star; above 1 = beat the family optimum, a candidate
   discovery). Normalizing by headroom makes one step worth the same on an easy chip and a hard one, so a
   multi-chip batch is not dominated by the chips with the most slack. Wrong, racy, too-slow-to-check or
   physically impossible kernels earn 0 and never move the potential: the reward cannot be hacked without
   fooling the judge itself.

   Why not A = Q* - V* (progress advantage, Setlur et al.'s "rewarding progress")? Those estimate the
   advantage because the optimum is unknown. Here the potential is measured, so no estimate is needed,
   and potential-based shaping (Ng, Harada, Russell 1999) provably keeps the optimal policy unchanged.
   The exact signal is also ground truth for testing such estimators (strategy.md §6).

2. `Curriculum`: no fixed chip set. Prioritized level replay (Jiang et al. 2021) with ACCEL-style
   mutation (Parker-Holder et al. 2022), but scored by *exact* regret = 1 - captured headroom instead of
   a value-loss proxy. Chips the agent is worst at are replayed and mutated; fresh chips keep coming.

3. `season_seed` / `commitment`: the public leaderboard is drawn from a secret seed per season, committed
   by hash in advance and revealed after, so nobody can tune on the test chips and anyone can audit them.
"""
import copy
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from aliensilicon.chips import ChipError, chip_sha256, validate
from aliensilicon.chips.generate import _SCALED, _get, _repair, generate
from aliensilicon.physics import lower_bound
from aliensilicon.tasks import Task

SATURATED = 1e-3  # headroom (log units) below which a pair counts as already optimal


def star_cycles(task: Task, chip: dict[str, Any]) -> tuple[float, str]:
    """Best known kernel_cycles for (task, chip) and where it comes from: a family optimum, else the bound."""
    if task.id == "w1":
        from aliensilicon.search import family_optimum

        return family_optimum(chip, task.timed)[1], "family_optimum"
    return lower_bound(task, chip, task.timed)["lb_cycles"], "lower_bound"


@dataclass
class KernelEnv:
    task: Task
    chip: dict[str, Any]
    budget: int = 8  # submissions per episode
    history: list[dict[str, Any]] = field(default_factory=list)

    def reset(self) -> dict[str, Any]:
        from judge import evaluate

        base = evaluate(self.task.baseline_source(), self.task, chip=self.chip)
        if not base["correct"]:
            raise ChipError(f"baseline does not run on {self.chip['name']}: {base.get('detail')}")
        self.t_base = base["kernel_cycles"]
        self.t_best = self.t_base
        self.t_star, self.star_source = star_cycles(self.task, self.chip)
        self.t_star = min(self.t_star, self.t_base)
        self.headroom = math.log(self.t_base / self.t_star)
        self.history = []
        return self._obs()

    def _obs(self) -> dict[str, Any]:
        return {"task": self.task.spec, "timing_shape": self.task.timed, "chip": self.chip,
                "baseline_source": self.task.baseline_source(), "baseline_cycles": self.t_base,
                "best_cycles": self.t_best, "steps_left": self.budget - len(self.history)}

    @property
    def saturated(self) -> bool:
        return self.headroom < SATURATED

    def score(self) -> float:
        """Fraction of headroom captured so far (the episode return)."""
        return 0.0 if self.saturated else math.log(self.t_base / self.t_best) / self.headroom

    def step(self, source: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        from judge import evaluate

        if len(self.history) >= self.budget:
            raise RuntimeError("episode is over; call reset()")
        r = evaluate(source, self.task, chip=self.chip)
        before = self.score()
        if r["correct"] and r["kernel_cycles"] < self.t_best:
            self.t_best = r["kernel_cycles"]
        reward = self.score() - before
        # What the agent may see (§14.2): verdict per stage and cycles, never the hidden inputs.
        info = {"correct": r["correct"], "stage": r["stage"], "detail": r.get("detail"),
                "kernel_cycles": r.get("kernel_cycles"), "approximate": r.get("approximate", []),
                "bottleneck": r.get("cost", {}).get("bottleneck"), "beyond_star": self.score() > 1 + 1e-9}
        self.history.append({"reward": reward, **info})
        return self._obs(), reward, len(self.history) >= self.budget, info


@dataclass
class Curriculum:
    """Exact-regret prioritized replay over generated chips, with mutation of the hardest ones."""
    seed: int
    replay_prob: float = 0.5
    mutate_prob: float = 0.5  # of replays, how many become a mutated child instead
    temperature: float = 0.3
    staleness: float = 0.3
    levels: dict[str, dict[str, Any]] = field(default_factory=dict)  # sha -> {"chip", "regret", "seen"}

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng([self.seed, 0xC0])
        self.fresh = 0
        self.clock = 0

    def next_chip(self) -> dict[str, Any]:
        self.clock += 1
        if not self.levels or self.rng.random() >= self.replay_prob:
            self.fresh += 1
            return generate(self.seed, self.fresh - 1)
        chip = self._pick()
        return self._mutate(chip) if self.rng.random() < self.mutate_prob else chip

    def _pick(self) -> dict[str, Any]:
        keys = list(self.levels)
        regret = np.array([self.levels[k]["regret"] for k in keys])
        ranks = np.empty(len(keys))
        ranks[np.argsort(-regret)] = np.arange(1, len(keys) + 1)
        score = ranks ** (-1 / self.temperature)
        stale = np.array([self.clock - self.levels[k]["seen"] for k in keys], dtype=float)
        p = (1 - self.staleness) * score / score.sum() + self.staleness * (stale + 1) / (stale + 1).sum()
        return self.levels[keys[self.rng.choice(len(keys), p=p)]]["chip"]

    def _mutate(self, chip: dict[str, Any]) -> dict[str, Any]:
        """Rescale one hardware parameter by [1/2, 2]: a nearby chip of similar difficulty (ACCEL)."""
        for _ in range(10):
            c = copy.deepcopy(chip)
            path, is_int = _SCALED[int(self.rng.integers(len(_SCALED)))]
            obj, key = _get(c, path)
            v = obj[key] * math.exp(self.rng.uniform(math.log(0.5), math.log(2.0)))
            obj[key] = max(1, round(v)) if is_int else round(v, 4)
            _repair(c)
            c["name"] = f"{chip['name'].split('.m')[0]}.m{self.clock}"
            c["notes"] = f"{chip['notes']} Mutated: {path}."
            try:
                return validate(c)
            except ChipError:
                continue
        return chip

    def record(self, chip: dict[str, Any], captured: float) -> None:
        """Exact regret = 1 - captured headroom fraction (clipped to [0, 1])."""
        self.levels[chip_sha256(chip)] = {"chip": chip, "regret": float(np.clip(1 - captured, 0, 1)),
                                          "seen": self.clock}


def season_seed(secret: bytes, season: str) -> int:
    return int.from_bytes(hashlib.sha256(secret + b"|" + season.encode()).digest()[:8], "big")


def commitment(seed: int) -> str:
    """Publish this before the season; reveal `seed` after. `commitment(seed)` lets anyone check it."""
    return hashlib.sha256(f"alien-silicon-season:{seed}".encode()).hexdigest()
