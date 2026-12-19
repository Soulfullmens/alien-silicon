"""Training and evaluation environment for kernel agents (docs/strategy.md §4, §6).

1. `KernelEnv`: one episode = one (task, chip). The agent submits DSL source; the full judge
   verifies it; the reward is the *exact* progress of the best verified kernel:

       Phi(s)  = log(T_base / T_best(s))                         progress so far, from verified timings
       r_t     = (Phi(s_t+1) - Phi(s_t)) / log(T_base / LB)      telescoping, normalized by physics headroom

   Rewards telescope, so an episode's return is exactly the fraction of the physically possible speedup the
   agent captured (0 = baseline, 1 = the physics lower bound LB, §12). LB is exact, so this is defined for
   every pair, including ones where no known kernel beats the baseline; a narrow search family (e.g. W3,
   where the baseline is its own family's best) would otherwise make a FlashAttention-style discovery score
   0. The family optimum is reported separately as frac_opt = T_family / T_best (§24); beating it by >2% is
   a candidate discovery (`beyond_family`). Normalizing makes one step worth the same on an easy chip and
   a hard one, so a multi-chip batch is not dominated by the chips with the most slack. Wrong, racy,
   too-slow-to-check or physically impossible kernels earn 0 and never move the potential: the reward
   cannot be hacked without fooling the judge itself.

   Why not A = Q* - V* (progress advantage, Setlur et al.'s "rewarding progress")? Those estimate the
   advantage because the optimum is unknown. Here the potential is measured, so no estimate is needed,
   and potential-based shaping (Ng, Harada, Russell 1999) provably keeps the optimal policy unchanged.
   The exact signal is also ground truth for testing such estimators (strategy.md §6).

2. `Curriculum`: no fixed chip set. Prioritized level replay (Jiang et al. 2021) with ACCEL-style
   mutation (Parker-Holder et al. 2022), scored from *exact* captured headroom instead of a value-loss
   proxy, by learnability (SFL, Rutherford et al. 2024) rather than raw regret. Fresh chips keep coming.

3. `evaluation_chips` / `commit`: no reusable test set. Every submission is scored on chips drawn for it
   alone from a secret committed by hash before the season and revealed after, so nothing can be tuned
   on and everything can be audited.
"""
import copy
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from aliensilicon.chips import ChipError, chip_sha256, validate
from aliensilicon.chips.generate import _SCALED, _get, _repair, generate, realistic
from aliensilicon.physics import lower_bound
from aliensilicon.tasks import Task

SATURATED_FRAC_LB = 0.97  # §10.2: a pair is saturated when its kernel is within 3% of the physics bound
BEATS_FAMILY = 1.02  # §24: frac_opt above this counts as beating the family


def star_cycles(task: Task, chip: dict[str, Any], cost_model: str = "v1") -> tuple[float, str]:
    """Best known kernel_cycles for (task, chip): the task family's optimum, else the physics bound.
    Used for frac_opt only; the reward is normalized by the physics bound."""
    from aliensilicon.cost import CostError
    from aliensilicon.search import task_optimum

    try:
        return task_optimum(task, chip, cost_model)[1], "family_optimum"
    except (CostError, KeyError):  # no variant fits this chip, or no family for the task
        return lower_bound(task, chip, task.timed)["lb_cycles"], "lower_bound"


@dataclass
class KernelEnv:
    task: Task
    chip: dict[str, Any]
    budget: int = 8  # submissions per episode
    history: list[dict[str, Any]] = field(default_factory=list)
    # "v2": score with cost model v2.1 (the compiled kernel on a real GPU target) where it is validated
    # (cost.v2.supports), v1 elsewhere. One model per episode: baseline, family and every submission alike.
    cost_model: str = "v1"

    def reset(self) -> dict[str, Any]:
        from aliensilicon.cost import v2
        from judge import evaluate

        self.cost_model_used = "v2" if self.cost_model == "v2" and v2.supports(self.chip) else "v1"
        base = evaluate(self.task.baseline_source(), self.task, chip=self.chip, cost_model=self.cost_model_used)
        if not base["correct"] or base.get("kernel_cycles") is None:
            raise ChipError(f"baseline does not run on {self.chip['name']}: {base.get('detail')}")
        self.t_base = base["kernel_cycles"]
        self.t_best = self.t_base
        self.t_lb = lower_bound(self.task, self.chip, self.task.timed)["lb_cycles"]
        self.t_family, self.family_source = star_cycles(self.task, self.chip, self.cost_model_used)
        self.headroom = math.log(self.t_base / self.t_lb)
        self.history = []
        return self._obs()

    def _obs(self) -> dict[str, Any]:
        return {"task": self.task.spec, "timing_shape": self.task.timed, "chip": self.chip,
                "cost_model": getattr(self, "cost_model_used", "v1"),
                "baseline_source": self.task.baseline_source(), "baseline_cycles": self.t_base,
                "best_cycles": self.t_best, "steps_left": self.budget - len(self.history)}

    @property
    def saturated(self) -> bool:
        """The baseline is already within 3% of the physics bound (§10.2): nothing left to find."""
        return self.t_lb / self.t_base >= SATURATED_FRAC_LB

    def frac_lb(self) -> float:
        return self.t_lb / self.t_best

    def frac_opt(self) -> float:
        """T_family / T_best (§24): 1 = matches the best kernel of the search family, > 1 = beats it."""
        return self.t_family / self.t_best

    def score(self) -> float:
        """Fraction of the physically possible speedup captured so far (the episode return)."""
        return 0.0 if self.saturated else math.log(self.t_base / self.t_best) / self.headroom

    def step(self, source: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        from judge import evaluate

        if len(self.history) >= self.budget:
            raise RuntimeError("episode is over; call reset()")
        r = evaluate(source, self.task, chip=self.chip, cost_model=self.cost_model_used)
        before = self.score()
        if r["correct"] and r.get("kernel_cycles") is not None and r["kernel_cycles"] < self.t_best:
            self.t_best = r["kernel_cycles"]
        reward = self.score() - before
        # What the agent may see (§14.2): verdict per stage and cycles, never the hidden inputs.
        cost = r.get("cost") or {}
        profile = None
        if cost.get("model", "").startswith("v2"):
            profile = {"terms_clk": cost["terms_clk"], "occupancy": cost["resident_ctas"], "limited_by": None,
                       "regs": cost["resources"]["regs_per_thread"], "smem": cost["resources"]["smem_bytes_per_cta"],
                       "bank_conflict_share": cost["bank_conflict_share"], "spill_bytes": cost["spill_bytes"],
                       "flags": []}
        elif cost:
            profile = {"terms_clk": cost["terms_clk"], "occupancy": cost["occupancy"]["ctas_per_sm"],
                       "limited_by": cost["occupancy"]["limited_by"], "regs": cost["resources"]["regs_per_thread"],
                       "smem": cost["resources"]["smem_bytes_per_cta"], "flags": cost["flags"]}
        failed = [k for k, v in (r.get("tests") or {}).items() if not v.startswith("pass")]
        info = {"correct": r["correct"], "stage": r["stage"], "detail": r.get("detail"),
                "kernel_cycles": r.get("kernel_cycles"), "approximate": r.get("approximate", []),
                "failed_tests": failed, "profile": profile, "bottleneck": cost.get("bottleneck"),
                "physics_flag": bool((r.get("physics") or {}).get("physics_flag")),
                "beyond_family": self.frac_opt() > BEATS_FAMILY}
        self.history.append({"reward": reward, **info})
        return self._obs(), reward, len(self.history) >= self.budget, info


@dataclass
class Curriculum:
    """Prioritized replay over generated chips, with mutation of the chips worth replaying.

    Priority is *learnability* by default: m * (1 - m), where m is the mean headroom fraction the agent
    captured on that chip. It peaks at the agent's frontier and is 0 both for chips it has solved and for
    chips it cannot move at all. Pure regret (1 - m) would replay the hopeless chips forever: "No Regrets"
    (Rutherford et al. 2024) and "Refining Minimax Regret" (Beukman et al. 2024) show regret-driven
    curricula stall exactly there. `priority="regret"` is kept for worst-case evaluation.
    """
    seed: int
    family: str = "alien"
    priority: str = "learnability"
    replay_prob: float = 0.5
    mutate_prob: float = 0.5  # of replays, how many become a mutated child instead
    temperature: float = 0.3
    staleness: float = 0.3
    levels: dict[str, dict[str, Any]] = field(default_factory=dict)  # sha -> {"chip", "captured": [...], "seen"}

    def __post_init__(self) -> None:
        if self.priority not in ("learnability", "regret"):
            raise ValueError("priority must be 'learnability' or 'regret'")
        self.rng = np.random.default_rng([self.seed, 0xC0])
        self.fresh = self.clock = self.mutations = self.mutation_retries = 0

    def score(self, key: str) -> float:
        m = float(np.mean(self.levels[key]["captured"]))
        return m * (1 - m) if self.priority == "learnability" else 1 - m

    def next_chip(self) -> dict[str, Any]:
        self.clock += 1
        if not self.levels or self.rng.random() >= self.replay_prob:
            self.fresh += 1
            return generate(self.seed, self.fresh - 1, self.family)
        chip = self._pick()
        return self._mutate(chip) if self.rng.random() < self.mutate_prob else chip

    def _pick(self) -> dict[str, Any]:
        keys = list(self.levels)
        score = np.array([self.score(k) for k in keys])
        ranks = np.empty(len(keys))
        ranks[np.argsort(-score, kind="stable")] = np.arange(1, len(keys) + 1)
        weight = ranks ** (-1 / self.temperature)
        stale = np.array([self.clock - self.levels[k]["seen"] for k in keys], dtype=float)
        p = (1 - self.staleness) * weight / weight.sum() + self.staleness * (stale + 1) / (stale + 1).sum()
        return self.levels[keys[self.rng.choice(len(keys), p=p)]]["chip"]

    def _mutate(self, chip: dict[str, Any]) -> dict[str, Any]:
        """Rescale one hardware parameter by [1/2, 2] (ACCEL). The child must stay valid and, for the
        alien family, realistic; otherwise this raises rather than silently replaying the parent."""
        for _ in range(100):
            c = copy.deepcopy(chip)
            path, is_int = _SCALED[int(self.rng.integers(len(_SCALED)))]
            obj, key = _get(c, path)
            v = obj[key] * math.exp(self.rng.uniform(math.log(0.5), math.log(2.0)))
            obj[key] = max(1, round(v)) if is_int else round(v, 4)
            _repair(c)
            c["name"] = f"{chip['name'].split('.m')[0]}.m{self.clock}"
            c["notes"] = f"{chip['notes']} Mutated: {path}."
            try:
                validate(c)
            except ChipError:
                self.mutation_retries += 1
                continue
            if self.family == "alien" and not realistic(c):
                self.mutation_retries += 1
                continue
            self.mutations += 1
            return c
        raise RuntimeError(f"no valid mutation of {chip['name']} in 100 tries")

    def record(self, chip: dict[str, Any], captured: float) -> None:
        """Add one attempt's captured headroom fraction (clipped to [0, 1]) for this chip."""
        key = chip_sha256(chip)
        level = self.levels.setdefault(key, {"chip": chip, "captured": []})
        level["captured"].append(float(np.clip(captured, 0, 1)))
        level["seen"] = self.clock


def commit(secret: bytes) -> str:
    """Publish before a season; reveal `secret` after, and anyone can recompute every chip used."""
    return hashlib.sha256(b"alien-silicon-season|" + secret).hexdigest()


def evaluation_chips(secret: bytes, submission: str, n: int, family: str = "alien") -> list[dict[str, Any]]:
    """n chips drawn for one submission only, never reused for any other.

    A fixed test set leaks through repeated feedback: k adaptive submissions on n items can overfit by
    about sqrt(k)/n (Dwork et al. 2015; Blum & Hardt's Ladder, 2015). With an unlimited generator there
    is no need to reuse items, so every submission gets fresh chips and the score estimates the
    expectation over the chip distribution, with a confidence interval from n. Fairness across
    submissions comes from the distribution, not from identical items.
    """
    seed = int.from_bytes(hashlib.sha256(secret + b"|" + submission.encode()).digest()[:8], "big")
    return [generate(seed, i, family) for i in range(n)]
