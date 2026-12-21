"""Pre-registered test of cost model v2.3 (idle SMs when the grid is smaller than the SM count), free Colab T4.

    python analysis/fresh_test3.py predict       # offline, no GPU: freezes predictions (commit before measuring)
    python analysis/fresh_test3.py measure       # on the T4: prints one JSON line to paste back
    python analysis/fresh_test3.py score FILE    # offline: scores the frozen predictions against FILE

Why: v2.2 ranked the W3 attention kernels poorly (Spearman 0.25-0.61). Its on-SM terms divide the work by all 40
SMs, but the 64-query kernels launch 16-32 CTAs. v2.3 spreads it over min(grid, SMs). Designed on the F3, G3,
pilot and run-4 data, so only new shapes test it; H1 and H3 put many grids below 40:
    H1  W3 baseline + 6 family + online, seq = 768    (grids 12-48)
    H2  W3 baseline + 6 family + online, seq = 3072   (grids 48-192)
    H3  W1 baseline + 27 tilings, M = N = 384, K = 1024   (grids 9-144)
Scoring is mechanical: each kernel's measured clock (mean of its rounds); DRAM at the bandwidth measured in the
same run; L2 at the fixed 573 GB/s. v2.2 is the same prediction without the idle-SM factor.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.fresh_test2 import _kernels, compulsory  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "analysis" / "results"
PRED = RES / "prediction_fresh3_t4.json"
SETS = {"H1": ("w3", {"seq": 768}), "H2": ("w3", {"seq": 3072}), "H3": ("w1", {"M": 384, "N": 384, "K": 1024})}
CRITERIA = [
    "E1: v2.3 Spearman >= 0.80 on H1 and on H2 separately, and above v2.2's on each",
    "E2: v2.3 mean absolute error <= 15% over H1+H2, and below v2.2's",
    "E3: H3: v2.3 Spearman >= 0.95 and mean absolute error <= 20%, and its error not above v2.2's",
]


def predict() -> None:
    from aliensilicon.chips import load_chip
    from aliensilicon.cost.v2 import L2_GB_S, dram_share_of_spills, estimate_compiled, spills_fit_l1
    from aliensilicon.tasks import TASKS
    from backends.triton.lower import counters

    chip = load_chip("t4-triton")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "aliensilicon", "backends"],
                                capture_output=True, text=True, cwd=ROOT).stdout.strip())
    out = {"made_before_measurement": True, "date": "2026-12-21", "git_commit_of_model": commit,
           "model_code_dirty": dirty, "chip": "t4-triton", "l2_gb_s": L2_GB_S[75], "criteria": CRITERIA, "sets": {}}
    for set_name, (task_id, shape) in SETS.items():
        dims = TASKS[task_id].dims(shape) | shape
        rows = {}
        for name, k in _kernels(task_id).items():
            c = counters(k, dims, arch=75)
            e = estimate_compiled(c, chip)
            busy = max(1.0, chip["num_sm"] / c["ctas"])
            core = max(e["terms"][t] for t in ("issue", "fma", "smem")) / busy  # v2.2's core: all SMs busy
            rows[name] = {"core_cycles": core, "busy_factor": busy,
                          "ctas": c["ctas"], "spill_bytes": c["local_bytes"],
                          "spill_dram_share": dram_share_of_spills(c, chip),
                          "spills_fit_l1": bool(c["local_bytes"]) and spills_fit_l1(c, chip),
                          "compulsory_bytes": compulsory(task_id, shape), "regs": c["regs"]}
            print(set_name, name, rows[name], flush=True)
        out["sets"][set_name] = {"task": task_id, "shape": shape, "kernels": rows}
    PRED.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", PRED)


def measure() -> None:
    from aliensilicon.tasks import TASKS
    from backends.triton.lower import measure as measure_lowered
    from backends.triton.microbench import bandwidth

    out = {"bandwidth": bandwidth(), "sets": {}}
    for set_name, (task_id, shape) in SETS.items():
        r = measure_lowered(_kernels(task_id), TASKS[task_id], shape)
        out["device"], out["triton"] = r.get("device"), r.get("triton")
        out["sets"][set_name] = {n: {k: v[k] for k in ("ms", "spread", "sm_mhz_mean", "correct", "launched", "error")
                                     if k in v} for n, v in r["results"].items()}
        print(set_name, "done", file=sys.stderr, flush=True)
    print(json.dumps(out, separators=(",", ":")))


def _ms(p: dict, mhz: float, dram_gbs: float, l2_gbs: float, idle_sms: bool) -> float:
    f, share = mhz * 1e6, p["spill_dram_share"]
    spill = 0.0 if p["spills_fit_l1"] else p["spill_bytes"]
    core = p["core_cycles"] * (p["busy_factor"] if idle_sms else 1.0)
    return 1e3 * (core / f + spill * (1 - share) / (l2_gbs * 1e9)
                  + (spill * share + p["compulsory_bytes"]) / (dram_gbs * 1e9))


def score(path: Path) -> dict:
    from analysis.sim2real import spearman

    pred, real = json.loads(PRED.read_text()), json.loads(path.read_text())
    dram_gbs = real["bandwidth"]["dram"]["gb_s"]
    print(f"DRAM {dram_gbs:.0f} GB/s, L2 {pred['l2_gb_s']} GB/s; predictions from commit {pred['git_commit_of_model']}")
    rep = {}
    for set_name, s in pred["sets"].items():
        meas = {n: v for n, v in real["sets"][set_name].items() if "ms" in v and v.get("correct")}
        names = sorted(meas)
        r = [meas[n]["ms"] for n in names]
        mhz = [sum(m) / len(m) if (m := meas[n].get("sm_mhz_mean")) else 1590 for n in names]
        row = {"n": len(names), "real_ms": dict(zip(names, r, strict=True))}
        for label, idle in (("v2.3", True), ("v2.2", False)):
            p = [_ms(s["kernels"][n], f, dram_gbs, pred["l2_gb_s"], idle) for n, f in zip(names, mhz, strict=True)]
            row[label] = {"spearman": spearman(p, r), "mae": sum(abs(a / b - 1) for a, b in zip(p, r, strict=True))
                          / len(r), "ms": dict(zip(names, p, strict=True))}
        rep[set_name] = row
        print(set_name, {k: (round(row[k]["spearman"], 3), round(row[k]["mae"], 3)) for k in ("v2.3", "v2.2")})
    h12 = [(rep[s]["v2.3"]["ms"][n], rep[s]["v2.2"]["ms"][n], rep[s]["real_ms"][n]) for s in ("H1", "H2")
           for n in rep[s]["real_ms"]]
    mae23, mae22 = (sum(abs(t[i] / t[2] - 1) for t in h12) / len(h12) for i in (0, 1))
    h3 = rep["H3"]
    verdict = {CRITERIA[0]: all(rep[s]["v2.3"]["spearman"] >= 0.80 and rep[s]["v2.3"]["spearman"]
                                > rep[s]["v2.2"]["spearman"] for s in ("H1", "H2")),
               CRITERIA[1]: mae23 <= 0.15 and mae23 < mae22,
               CRITERIA[2]: h3["v2.3"]["spearman"] >= 0.95 and h3["v2.3"]["mae"] <= 0.20
               and h3["v2.3"]["mae"] <= h3["v2.2"]["mae"]}
    for c, ok in verdict.items():
        print("PASS" if ok else "FAIL", c)
    print(f"H1+H2 mean abs error: v2.3 {mae23:.1%}, v2.2 {mae22:.1%}")
    out = {"verdict": verdict, "mae_h12": {"v2.3": mae23, "v2.2": mae22}, "report": rep}
    (RES / "fresh3_t4_score.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("predict")
    sub.add_parser("measure")
    sub.add_parser("score").add_argument("real", type=Path)
    a = ap.parse_args()
    {"predict": predict, "measure": measure}.get(a.cmd, lambda: score(a.real))()
